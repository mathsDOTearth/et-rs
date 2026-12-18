//! f16 conversion: the diagnostic probe and the matrix-vector product.
//!
//! # Matrix-vector product
//!
//! Row group `g` (rows `16 g .. 16 g + 16`) is one worker's unit of work.
//! Its weights are a contiguous stream of `cols` 32-byte blocks, block `c`
//! holding column `c` of the group: word `i` carries row `16 g + i` in its
//! low half and row `16 g + 8 + i` in its high half. For each column the
//! kernel
//!
//! ```text
//! w   = FLQ2 block c                    eight words
//! x_c = FBC.PS input[c]                 broadcast
//! lo  = f16_to_f32(low half of w)       rows 16 g + 0 .. 7
//! hi  = f16_to_f32(high half of w)      rows 16 g + 8 .. 15
//! acc_lo += lo x_c;  acc_hi += hi x_c   FMADD.PS
//! ```
//!
//! with each half first copied into both halves of its lane, so that the
//! conversion is correct whichever half FCVT.PS.F16 reads. Four accumulator
//! pairs, one per column modulo 4, separate the dependency chains of
//! consecutive FMADD.PS; they are summed at the end. Each lane accumulates one
//! row, so the result needs no reduction across lanes: the pair is the output
//! line of the group.
//!
//! Registers of one block of four columns, `k = 0..3`: accumulators
//! `f(2k)`, `f(2k+1)`; weights `f(8+5k)`; temporary `f(9+5k)`; low and high
//! conversions `f(10+5k)`, `f(11+5k)`; broadcast input `f(12+5k)`.

use et_kernel::cache::{cache_invalidate, cache_writeback};
use et_kernel::simd::{broadcast_ps_bits, fadd_ps, load_ps, store_ps};
use et_llm::abi::{ConvertF16Args, MatvecF16Args};

use crate::isa::{convert_f16_ps, fp_asm, replicate_high_pi, replicate_low_pi};
use crate::{HIGH_HALF, LINE, STATUS_BAD_ARGUMENTS, Worker, line_aligned, whole_lines};

/// Columns of one inner block.
const COLUMNS_PER_BLOCK: usize = 4;
/// Bytes of the weights of one column of a row group.
const COLUMN_BYTES: usize = 32;

/// `DECODE_OPERATOR_CONVERT_F16`: for each line of 16 input words, writes
/// the direct, low-replicated and high-replicated conversions.
pub fn convert_f16(args: &ConvertF16Args, worker: Worker) -> i64 {
    let valid = whole_lines(args.words)
        && line_aligned(args.input)
        && line_aligned(args.direct)
        && line_aligned(args.low)
        && line_aligned(args.high);
    if !valid {
        return STATUS_BAD_ARGUMENTS;
    }
    for line in worker.items(args.words as usize / 16) {
        let offset = line * LINE;
        let input = args.input as usize + offset;
        let outputs = [
            args.direct as usize + offset,
            args.low as usize + offset,
            args.high as usize + offset,
        ];
        // SAFETY: the launcher validated the buffers for `words` words; each
        // output line belongs to this worker alone.
        unsafe {
            cache_invalidate(input, LINE);
            for half in [0, HIGH_HALF] {
                load_ps(0, input + half);
                convert_f16_ps::<1, 0>();
                replicate_low_pi::<2, 0, 4>();
                convert_f16_ps::<2, 2>();
                replicate_high_pi::<3, 0, 4>();
                convert_f16_ps::<3, 3>();
                store_ps(1, outputs[0] + half);
                store_ps(2, outputs[1] + half);
                store_ps(3, outputs[2] + half);
            }
            for output in outputs {
                cache_writeback(output, LINE);
            }
        }
    }
    0
}

/// `DECODE_OPERATOR_MATVEC_F16`: `output = W input (+ addend)`, one row
/// group of 16 at a time.
pub fn matvec_f16(args: &MatvecF16Args, worker: Worker) -> i64 {
    let valid = whole_lines(args.rows)
        && whole_lines(args.cols)
        && line_aligned(args.weights)
        && line_aligned(args.input)
        && line_aligned(args.output)
        && (args.addend == 0 || line_aligned(args.addend));
    if !valid {
        return STATUS_BAD_ARGUMENTS;
    }
    let cols = args.cols as usize;
    let groups = args.rows as usize / 16;
    let mut groups_of_worker = worker.items(groups).peekable();
    if groups_of_worker.peek().is_none() {
        return 0;
    }
    // SAFETY: the input vector has `cols` f32.
    unsafe { cache_invalidate(args.input as usize, cols * 4) };

    for group in groups_of_worker {
        let output = args.output as usize + group * LINE;
        let addend = (args.addend != 0).then(|| args.addend as usize + group * LINE);
        let mut weights = args.weights as usize + group * cols * COLUMN_BYTES;
        let mut input = args.input as usize;
        // SAFETY: the launcher validated every buffer for the shape; the
        // output line of the group belongs to this worker alone, and the
        // code between the PS instructions uses no floating point.
        unsafe {
            if let Some(addend) = addend {
                cache_invalidate(addend, LINE);
            }
            for register in 0..8 {
                broadcast_ps_bits(0, register);
            }
            for _ in 0..cols / COLUMNS_PER_BLOCK {
                accumulate_four_columns(weights, input);
                weights += COLUMNS_PER_BLOCK * COLUMN_BYTES;
                input += COLUMNS_PER_BLOCK * 4;
            }
            fadd_ps::<0, 0, 2>();
            fadd_ps::<4, 4, 6>();
            fadd_ps::<0, 0, 4>();
            fadd_ps::<1, 1, 3>();
            fadd_ps::<5, 5, 7>();
            fadd_ps::<1, 1, 5>();
            if let Some(addend) = addend {
                load_ps(8, addend);
                load_ps(9, addend + HIGH_HALF);
                fadd_ps::<0, 0, 8>();
                fadd_ps::<1, 1, 9>();
            }
            store_ps(0, output);
            store_ps(1, output + HIGH_HALF);
            cache_writeback(output, LINE);
        }
    }
    0
}

/// Accumulates four columns of one row group into f0..f7 (see the module
/// documentation for the register assignment). The shift amount of
/// FSLLI.PI/FSRLI.PI and the rs2 selector of FCVT.PS.F16 are encoded as
/// `f16` and `f10`.
///
/// # Safety
/// `weights` must address four readable, 32-byte aligned column blocks and
/// `input` four readable f32; f0..f7 hold the accumulators and f8..f27 no
/// live values.
#[inline(always)]
unsafe fn accumulate_four_columns(weights: usize, input: usize) {
    // SAFETY: as stated by the caller.
    unsafe {
        fp_asm!(
            // Weights of columns c .. c + 3, then the broadcast inputs.
            ".insn i 0x07, 5, f8, 0({weights})",
            ".insn i 0x07, 5, f13, 32({weights})",
            ".insn i 0x07, 5, f18, 64({weights})",
            ".insn i 0x07, 5, f23, 96({weights})",
            ".insn i 0x0b, 0, f12, 0({input})",
            ".insn i 0x0b, 0, f17, 4({input})",
            ".insn i 0x0b, 0, f22, 8({input})",
            ".insn i 0x0b, 0, f27, 12({input})",
            // Low halves into both halves: t = w << 16; lo = t >> 16 | t.
            ".insn r 0x7b, 1, 39, f9, f8, f16",
            ".insn r 0x7b, 1, 39, f14, f13, f16",
            ".insn r 0x7b, 1, 39, f19, f18, f16",
            ".insn r 0x7b, 1, 39, f24, f23, f16",
            ".insn r 0x7b, 5, 39, f10, f9, f16",
            ".insn r 0x7b, 5, 39, f15, f14, f16",
            ".insn r 0x7b, 5, 39, f20, f19, f16",
            ".insn r 0x7b, 5, 39, f25, f24, f16",
            ".insn r 0x7b, 6, 3, f10, f10, f9",
            ".insn r 0x7b, 6, 3, f15, f15, f14",
            ".insn r 0x7b, 6, 3, f20, f20, f19",
            ".insn r 0x7b, 6, 3, f25, f25, f24",
            // High halves into both halves: hi = w >> 16; hi = hi | hi << 16.
            ".insn r 0x7b, 5, 39, f11, f8, f16",
            ".insn r 0x7b, 5, 39, f16, f13, f16",
            ".insn r 0x7b, 5, 39, f21, f18, f16",
            ".insn r 0x7b, 5, 39, f26, f23, f16",
            ".insn r 0x7b, 1, 39, f9, f11, f16",
            ".insn r 0x7b, 1, 39, f14, f16, f16",
            ".insn r 0x7b, 1, 39, f19, f21, f16",
            ".insn r 0x7b, 1, 39, f24, f26, f16",
            ".insn r 0x7b, 6, 3, f11, f11, f9",
            ".insn r 0x7b, 6, 3, f16, f16, f14",
            ".insn r 0x7b, 6, 3, f21, f21, f19",
            ".insn r 0x7b, 6, 3, f26, f26, f24",
            // FCVT.PS.F16 of every low and high register.
            ".insn r 0x7b, 0, 104, f10, f10, f10",
            ".insn r 0x7b, 0, 104, f15, f15, f10",
            ".insn r 0x7b, 0, 104, f20, f20, f10",
            ".insn r 0x7b, 0, 104, f25, f25, f10",
            ".insn r 0x7b, 0, 104, f11, f11, f10",
            ".insn r 0x7b, 0, 104, f16, f16, f10",
            ".insn r 0x7b, 0, 104, f21, f21, f10",
            ".insn r 0x7b, 0, 104, f26, f26, f10",
            // acc_lo(k) += lo(k) x(k); acc_hi(k) += hi(k) x(k).
            ".insn r4 0x5b, 0, 0, f0, f10, f12, f0",
            ".insn r4 0x5b, 0, 0, f2, f15, f17, f2",
            ".insn r4 0x5b, 0, 0, f4, f20, f22, f4",
            ".insn r4 0x5b, 0, 0, f6, f25, f27, f6",
            ".insn r4 0x5b, 0, 0, f1, f11, f12, f1",
            ".insn r4 0x5b, 0, 0, f3, f16, f17, f3",
            ".insn r4 0x5b, 0, 0, f5, f21, f22, f5",
            ".insn r4 0x5b, 0, 0, f7, f26, f27, f7",
            weights = in(reg) weights,
            input = in(reg) input,
            options(nostack),
        )
    }
}
