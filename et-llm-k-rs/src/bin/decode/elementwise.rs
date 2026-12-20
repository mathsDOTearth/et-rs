//! RMS normalisation and the SwiGLU gate.
//!
//! # Reciprocal square root
//!
//! FSQRT.PS and FDIV.PS trap to emulation, so `r = (m + epsilon)^(-1/2)` is
//! formed as `y = 2^(-log2(m + epsilon) / 2)` with FLOG.PS and FEXP.PS and
//! refined by one Newton step, `r = y (3/2 - (m + epsilon) y^2 / 2)`. The
//! initial estimate is within a few units of the last place (FLOG.PS 2.4 ULP
//! and FEXP.PS 1.3 ULP of error, measured); the step squares the relative
//! error, leaving the result limited by f32 rounding.
//!
//! # Sigmoid linear unit
//!
//! `silu(g) = g / (1 + e^-g)` is computed as `g FRCP(1 + 2^(-g log2 e))`. For
//! large negative `g` the power overflows to infinity and the reciprocal to
//! zero; for large positive `g` it underflows to zero and the result is `g`.

use et_kernel::cache::{cache_invalidate, cache_writeback};
use et_kernel::simd::{
    broadcast_ps_bits, fadd_ps, fexp_ps, flog_ps, fmadd_ps, fmul_ps, frcp_ps, load_ps, store_ps,
};
use et_llm::abi::{RmsNormArgs, SwigluArgs};

use crate::isa::{LineBuffer, copy_ps, reduce_lanes_ps};
use crate::{HIGH_HALF, LINE, STATUS_BAD_ARGUMENTS, Worker, line_aligned, whole_lines};

/// Bit pattern of f32 -0.5.
const NEGATIVE_HALF_BITS: u32 = 0xBF00_0000;
/// Bit pattern of f32 1.5.
const THREE_HALVES_BITS: u32 = 0x3FC0_0000;
/// Bit pattern of f32 1.0.
const ONE_BITS: u32 = 0x3F80_0000;
/// Bit pattern of the f32 nearest `-log2(e)`.
const NEGATIVE_LOG2_E_BITS: u32 = (-core::f32::consts::LOG2_E).to_bits();

/// The output lines that one worker of `DECODE_OPERATOR_RMS_NORM` scales:
/// `first, first + step, ..` below `lines`.
#[derive(Clone, Copy)]
struct LineShare {
    first: usize,
    step: usize,
    lines: usize,
}

impl LineShare {
    /// Indices of the lines of the share.
    fn lines(self) -> impl Iterator<Item = usize> {
        (self.first..self.lines).step_by(self.step)
    }

    /// Applies the cache operation `operation` to the lines of the share in
    /// the vector at `base`: as one range when the share is contiguous, and
    /// line by line otherwise.
    ///
    /// # Safety
    /// As `operation`, for every line of the share.
    unsafe fn maintain(self, base: usize, operation: unsafe fn(usize, usize)) {
        if self.step == 1 {
            // SAFETY: forwarded from the caller.
            unsafe { operation(base + self.first * LINE, (self.lines - self.first) * LINE) };
        } else {
            for line in self.lines() {
                // SAFETY: forwarded from the caller.
                unsafe { operation(base + line * LINE, LINE) };
            }
        }
    }
}

/// `DECODE_OPERATOR_RMS_NORM`.
///
/// A single vector is divided by lines. When `output` is disjoint from
/// `input`, the output lines are dealt to the workers in turn, and every
/// worker with a line computes the reciprocal square root from the whole
/// input itself: the workers perform identical operations in an identical
/// order, so they obtain identical factors and no worker waits for another.
/// Each worker therefore makes one pass over the whole input, whose misses
/// are serialised at about 150 cycles per line, in place of the four passes
/// over every line (input twice, weight and output) that one worker makes
/// alone. When `output` equals `input`, a line written by one worker could
/// be read by another that has not finished its sum, so worker 0 computes
/// every line alone.
///
/// Several vectors are dealt whole to the workers in turn; each worker
/// reads all of a vector before it writes any of it, and no other worker
/// reads it, so `output` may equal `input`.
pub fn rms_norm(args: &RmsNormArgs, worker: Worker) -> i64 {
    let valid = whole_lines(args.length)
        && args.vectors != 0
        && line_aligned(args.input)
        && line_aligned(args.weight)
        && line_aligned(args.output);
    if !valid {
        return STATUS_BAD_ARGUMENTS;
    }
    let lines = args.length as usize / 16;
    let bytes = args.length as usize * 4;
    let (input, weight, output) = (
        args.input as usize,
        args.weight as usize,
        args.output as usize,
    );
    let mut line_buffer = LineBuffer::new();

    if args.vectors > 1 {
        let mut vectors = worker.items(args.vectors as usize).peekable();
        if vectors.peek().is_none() {
            return 0;
        }
        let share = LineShare {
            first: 0,
            step: 1,
            lines,
        };
        // SAFETY: the launcher validated the input and output for `vectors`
        // vectors and the weight for one, with `output` equal to or
        // disjoint from `input`; this worker alone reads and writes the
        // vectors dealt to it. The code between the PS instructions uses no
        // floating point.
        unsafe {
            cache_invalidate(weight, bytes);
            for vector in vectors {
                let offset = vector * bytes;
                cache_invalidate(input + offset, bytes);
                normalise(
                    args,
                    input + offset,
                    weight,
                    output + offset,
                    share,
                    &mut line_buffer,
                );
                cache_writeback(output + offset, bytes);
            }
        }
        return 0;
    }

    let in_place = args.output == args.input;
    if (in_place && worker.index != 0) || worker.index >= lines {
        return 0;
    }
    let share = if in_place {
        LineShare {
            first: 0,
            step: 1,
            lines,
        }
    } else {
        LineShare {
            first: worker.index,
            step: worker.count,
            lines,
        }
    };
    // SAFETY: the launcher validated the three vectors for `length`
    // elements, with `output` equal to or disjoint from `input`; this worker
    // alone writes the lines of its share, and when `output` equals `input`
    // the share is every line and the worker is worker 0 alone. The code
    // between the PS instructions uses no floating point.
    unsafe {
        cache_invalidate(input, bytes);
        share.maintain(weight, cache_invalidate);
        normalise(args, input, weight, output, share, &mut line_buffer);
        share.maintain(output, cache_writeback);
    }
    0
}

/// Writes the lines of `share` of the normalisation of the vector at
/// `input` (of `share.lines` lines, scaled by the weight at `weight`) to
/// `output`, with the epsilon and `1 / length` of `args`.
///
/// Registers: f0, f1 sum of squares; f2, f3 input; f4 mean square plus
/// epsilon; f5 the reciprocal square root; f6..f9 constants and
/// temporaries; f10..f13 the scaling pass.
///
/// # Safety
/// The input lines and the weight and output lines of the share must be
/// valid and current in this hart's caches, and the output lines belong to
/// this hart alone; no FP register may hold a live value.
#[inline(always)]
unsafe fn normalise(
    args: &RmsNormArgs,
    input: usize,
    weight: usize,
    output: usize,
    share: LineShare,
    line_buffer: &mut LineBuffer,
) {
    // SAFETY: per the caller; the code between the PS instructions uses no
    // floating point.
    unsafe {
        broadcast_ps_bits(0, 0);
        broadcast_ps_bits(0, 1);
        for line in 0..share.lines {
            let address = input + line * LINE;
            load_ps(2, address);
            load_ps(3, address + HIGH_HALF);
            fmadd_ps::<0, 2, 2, 0>();
            fmadd_ps::<1, 3, 3, 1>();
        }
        fadd_ps::<0, 0, 1>();
        reduce_lanes_ps::<4, 0, 1, true>(line_buffer);

        // f4 = sum / length + epsilon.
        broadcast_ps_bits(args.inverse_length_bits, 6);
        broadcast_ps_bits(args.epsilon_bits, 7);
        fmadd_ps::<4, 4, 6, 7>();

        // f5 = 2^(-log2(f4) / 2).
        copy_ps::<5, 4>();
        flog_ps(5);
        broadcast_ps_bits(NEGATIVE_HALF_BITS, 6);
        fmul_ps::<5, 5, 6>();
        fexp_ps(5);

        // f5 = f5 (3/2 - f4 f5^2 / 2).
        broadcast_ps_bits(THREE_HALVES_BITS, 7);
        fmul_ps::<8, 5, 5>();
        fmul_ps::<8, 8, 4>();
        fmadd_ps::<8, 8, 6, 7>();
        fmul_ps::<5, 5, 8>();

        // output = (input r) weight, in the order of the host reference.
        for line in share.lines() {
            let offset = line * LINE;
            load_ps(10, input + offset);
            load_ps(11, input + offset + HIGH_HALF);
            load_ps(12, weight + offset);
            load_ps(13, weight + offset + HIGH_HALF);
            fmul_ps::<10, 10, 5>();
            fmul_ps::<11, 11, 5>();
            fmul_ps::<10, 10, 12>();
            fmul_ps::<11, 11, 13>();
            store_ps(10, output + offset);
            store_ps(11, output + offset + HIGH_HALF);
        }
    }
}

/// `DECODE_OPERATOR_SWIGLU`: one output line at a time, dealt to the
/// workers in turn.
///
/// Registers: f0, f1 gate; f2, f3 up; f4, f5 the result; f8 `-log2 e`;
/// f9 one.
pub fn swiglu(args: &SwigluArgs, worker: Worker) -> i64 {
    let valid = whole_lines(args.length) && line_aligned(args.gate_up) && line_aligned(args.output);
    if !valid {
        return STATUS_BAD_ARGUMENTS;
    }
    let up_offset = args.length as usize * 4;
    for line in worker.items(args.length as usize / 16) {
        let offset = line * LINE;
        let gate = args.gate_up as usize + offset;
        let up = gate + up_offset;
        let output = args.output as usize + offset;
        // SAFETY: the launcher validated the buffers for `length` elements;
        // the output line belongs to this worker alone.
        unsafe {
            cache_invalidate(gate, LINE);
            cache_invalidate(up, LINE);
            broadcast_ps_bits(NEGATIVE_LOG2_E_BITS, 8);
            broadcast_ps_bits(ONE_BITS, 9);
            load_ps(0, gate);
            load_ps(1, gate + HIGH_HALF);
            load_ps(2, up);
            load_ps(3, up + HIGH_HALF);
            fmul_ps::<4, 0, 8>();
            fmul_ps::<5, 1, 8>();
            fexp_ps(4);
            fexp_ps(5);
            fadd_ps::<4, 4, 9>();
            fadd_ps::<5, 5, 9>();
            frcp_ps(4);
            frcp_ps(5);
            fmul_ps::<4, 4, 0>();
            fmul_ps::<5, 5, 1>();
            fmul_ps::<4, 4, 2>();
            fmul_ps::<5, 5, 3>();
            store_ps(4, output);
            store_ps(5, output + HIGH_HALF);
            cache_writeback(output, LINE);
        }
    }
    0
}
