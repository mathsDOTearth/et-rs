//! RMS normalisation, the SwiGLU gate, alone or scaled for the experts of a
//! mixture, and the output gates.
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
//! [`sigmoid_line`] forms the reciprocal, the sigmoid, for every operator
//! that applies either function.

use et_abi::MINIONS_PER_SHIRE;
use et_kernel::cache::{CacheDest, cache_invalidate, cache_invalidate_to, cache_writeback};
use et_kernel::fence;
use et_kernel::simd::{
    broadcast_ps_bits, fadd_ps, fexp_ps, flog_ps, fmadd_ps, fmul_ps, frcp_ps, load_ps, store_ps,
};
use et_kernel::tensor::tensor_wait;
use et_kernel::tensor_encoding::TensorEvent;
use et_llm::abi::{
    DECODE_GATE_SIGMOID, DECODE_GATE_SILU, GateArgs, RmsNormArgs, ScaledSwigluArgs, SwigluArgs,
    rms_norm_partial_offset,
};

use crate::barrier::wait_shire;
use crate::isa::{
    CSR_EVICT_VA, CSR_FLUSH_VA, CSR_PREFETCH_VA, LineBuffer, broadcast_load_ps,
    cache_operation_strided, copy_ps, reduce_lanes_ps,
};
use crate::{
    HIGH_HALF, LINE, STATUS_BAD_ARGUMENTS, STATUS_BARRIER_TIMEOUT, Worker, line_aligned,
    line_strides, whole_lines,
};

/// Bit pattern of f32 -0.5.
pub(crate) const NEGATIVE_HALF_BITS: u32 = 0xBF00_0000;
/// Bit pattern of f32 1.5.
pub(crate) const THREE_HALVES_BITS: u32 = 0x3FC0_0000;
/// Bit pattern of f32 1.0.
pub(crate) const ONE_BITS: u32 = 0x3F80_0000;
/// Bit pattern of the f32 nearest `-log2(e)`.
pub(crate) const NEGATIVE_LOG2_E_BITS: u32 = (-core::f32::consts::LOG2_E).to_bits();

/// The lines of a vector that one worker of a normalisation sums or scales:
/// `first, first + step, ..` below `lines`.
#[derive(Clone, Copy)]
pub(crate) struct LineShare {
    pub(crate) first: usize,
    pub(crate) step: usize,
    pub(crate) lines: usize,
}

impl LineShare {
    /// The first `lines` lines of a vector.
    pub(crate) const fn whole(lines: usize) -> Self {
        Self {
            first: 0,
            step: 1,
            lines,
        }
    }

    /// Indices of the lines of the share.
    pub(crate) fn lines(self) -> impl Iterator<Item = usize> {
        (self.first..self.lines).step_by(self.step)
    }

    /// Issues the cache operation of CSR `CSR` for the lines of the share in
    /// each vector of `bases`, with one strided operation per 16 lines.
    ///
    /// # Safety
    /// As [`cache_operation_strided`], for every line of the share.
    #[inline(always)]
    unsafe fn issue<const CSR: u16>(self, destination: CacheDest, bases: &[usize]) {
        let lines = self.lines.saturating_sub(self.first).div_ceil(self.step);
        for base in bases {
            // SAFETY: forwarded from the caller.
            unsafe {
                cache_operation_strided::<CSR>(
                    destination,
                    base + self.first * LINE,
                    self.step * LINE,
                    lines,
                );
            }
        }
    }

    /// Evicts the lines of the share in the vectors at `bases` to memory, as
    /// `cache_invalidate`, and waits once for all of them.
    ///
    /// # Safety
    /// As `et_kernel::cache::cache_invalidate`, for every line of the share.
    pub(crate) unsafe fn invalidate(self, bases: &[usize]) {
        fence();
        // SAFETY: forwarded from the caller; the fence precedes.
        unsafe { self.issue::<CSR_EVICT_VA>(CacheDest::Mem, bases) };
        tensor_wait(TensorEvent::CacheOp);
    }

    /// Writes the lines of the share in the vectors at `bases` back to
    /// memory, as `cache_writeback`, and waits once for all of them.
    ///
    /// # Safety
    /// As `et_kernel::cache::cache_writeback`, for every line of the share.
    pub(crate) unsafe fn write_back(self, bases: &[usize]) {
        fence();
        // SAFETY: forwarded from the caller; the fence precedes.
        unsafe { self.issue::<CSR_FLUSH_VA>(CacheDest::Mem, bases) };
        tensor_wait(TensorEvent::CacheOp);
    }

    /// Requests the lines of the share in the vectors at `bases` from L2, so
    /// that their misses overlap. [`await_prefetch`] is to be called before
    /// any of the lines is written.
    ///
    /// # Safety
    /// The lines must lie in cacheable memory that the hart may read, and no
    /// other hart may write them meanwhile.
    pub(crate) unsafe fn prefetch(self, bases: &[usize]) {
        // SAFETY: forwarded from the caller.
        unsafe { self.issue::<CSR_PREFETCH_VA>(CacheDest::L2, bases) };
    }
}

/// Waits for the prefetches to L2 that this hart has issued with ID 0.
pub(crate) fn await_prefetch() {
    tensor_wait(TensorEvent::Prefetch0);
}

/// `DECODE_OPERATOR_RMS_NORM`.
///
/// A single vector is divided by lines, which are dealt to the workers in
/// turn when `output` is disjoint from `input`. With a workspace the
/// shires that hold an output line cooperate ([`rms_norm_cooperative`]):
/// each Minion of such a shire reads one line in 32 of the input. Without
/// one, every worker with a line computes the reciprocal square root from
/// the whole input itself: the workers perform identical operations in an
/// identical order, so they obtain identical factors and no worker waits
/// for another, but each makes one pass over the whole input, whose misses
/// are serialised at about 150 cycles per line. When `output` equals
/// `input`, a line written by one worker could be read by another that has
/// not finished its sum, so worker 0 computes every line alone.
///
/// Several vectors, of one token or of several, are dealt whole to the
/// workers in turn; each worker
/// reads all of a vector before it writes any of it, and no other worker
/// reads it, so `output` may equal `input`.
pub fn rms_norm(args: &RmsNormArgs, worker: Worker) -> i64 {
    let valid = whole_lines(args.length)
        && args.vectors != 0
        && args.tokens != 0
        && line_aligned(args.input)
        && line_aligned(args.weight)
        && line_aligned(args.output)
        && line_strides(&[args.input_stride_bytes, args.output_stride_bytes]);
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

    let token_vectors = args.vectors as usize;
    let vectors = args.tokens as usize * token_vectors;
    if vectors > 1 {
        let mut items = worker.items(vectors).peekable();
        if items.peek().is_none() {
            return 0;
        }
        let share = LineShare {
            first: 0,
            step: 1,
            lines,
        };
        // SAFETY: the launcher validated the input and output for `vectors`
        // vectors of every token and the weight for one, with `output` equal to or
        // disjoint from `input`; this worker alone reads and writes the
        // vectors dealt to it. The code between the PS instructions uses no
        // floating point.
        unsafe {
            cache_invalidate(weight, bytes);
            for item in items {
                let (token, vector) = (item / token_vectors, item % token_vectors);
                let offset = vector * bytes;
                let input = input + token * args.input_stride_bytes as usize + offset;
                let output = output + token * args.output_stride_bytes as usize + offset;
                cache_invalidate(input, bytes);
                normalise(args, input, weight, output, share, &mut line_buffer);
                cache_writeback(output, bytes);
            }
        }
        return 0;
    }

    let in_place = args.output == args.input;
    if args.workspace != 0 && !in_place {
        if !line_aligned(args.workspace) {
            return STATUS_BAD_ARGUMENTS;
        }
        // SAFETY: the launcher validated the three vectors for `length`
        // elements, disjoint from one another, and the workspace for
        // `n_shires` shires, disjoint from them.
        return unsafe { rms_norm_cooperative(args, worker, &mut line_buffer) };
    }
    if (in_place && worker.index != 0) || worker.index >= lines {
        return 0;
    }
    let share = if in_place {
        LineShare::whole(lines)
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
        share.invalidate(&[weight]);
        normalise(args, input, weight, output, share, &mut line_buffer);
        share.write_back(&[output]);
    }
    0
}

/// The cooperative normalisation of one vector, out of place, through the
/// workspace of `args` (`et_llm::abi::RmsNormArgs`).
///
/// Only the shires that hold an output line take part; output line `l`
/// belongs to worker `l % (32 n_shires)`. Minion `m` of such a shire
/// invalidates and sums the squares of input lines `m, m + 32, ..`, stores
/// the eight lanes of its partial sum in its line of the workspace, writes
/// that line back and joins the shire-local barrier ([`wait_shire`]). A
/// Minion that holds output lines then invalidates the shire's 32
/// workspace lines in its L1 alone, since the shire's L2, through which
/// every write of them passed, holds no stale copy; it adds them in Minion
/// order and reduces the lanes, so that every Minion of every active shire
/// forms the same factor, and scales its lines, which are among the input
/// lines it summed. The write-back reaches memory, not only the shire's L2,
/// so that no dirty copy of the workspace outlives the launcher that owns
/// it.
///
/// Each Minion thus incurs `lines / 32` input misses, rounded up, in place
/// of `lines`, for the cost of a shire-local barrier. A worker that skips
/// the operator in a program, after an earlier phase failed, leaves the
/// others of its shire to time out; the launch fails in either case.
///
/// Registers: f0, f1 sum of squares; f2, f3 input and partial sums; f4
/// mean square plus epsilon; f5 the reciprocal square root; f6..f9
/// constants and temporaries; f10..f13 the scaling pass.
///
/// # Safety
/// The input, weight and output must be valid for `args.length` elements
/// and disjoint, and the workspace valid for `args.n_shires` shires and
/// disjoint from them; every worker of each shire must call this function
/// with the same `args`; no FP register may hold a live value.
unsafe fn rms_norm_cooperative(
    args: &RmsNormArgs,
    worker: Worker,
    line_buffer: &mut LineBuffer,
) -> i64 {
    let lines = args.length as usize / 16;
    let shire_minions = MINIONS_PER_SHIRE as usize;
    if worker.shire as usize * shire_minions >= lines {
        return 0;
    }
    let (input, weight, output, workspace) = (
        args.input as usize,
        args.weight as usize,
        args.output as usize,
        args.workspace as usize,
    );
    let summed = LineShare {
        first: worker.minion as usize,
        step: shire_minions,
        lines,
    };
    let partial = workspace + rms_norm_partial_offset(worker.shire, worker.minion) as usize;
    // SAFETY: per the caller; this worker alone writes its workspace line.
    // The code between the PS instructions uses no floating point.
    unsafe {
        summed.invalidate(&[input]);
        summed.prefetch(&[input]);
        broadcast_ps_bits(0, 0);
        broadcast_ps_bits(0, 1);
        for line in summed.lines() {
            let address = input + line * LINE;
            load_ps(2, address);
            load_ps(3, address + HIGH_HALF);
            fmadd_ps::<0, 2, 2, 0>();
            fmadd_ps::<1, 3, 3, 1>();
        }
        fadd_ps::<0, 0, 1>();
        store_ps(0, partial);
        cache_writeback(partial, LINE);
        if !wait_shire(worker.shire) {
            return STATUS_BARRIER_TIMEOUT;
        }
    }
    if worker.index >= lines {
        return 0;
    }
    let share = LineShare {
        first: worker.index,
        step: worker.count,
        lines,
    };
    let partials = workspace + rms_norm_partial_offset(worker.shire, 0) as usize;
    // SAFETY: per the caller; every Minion of the shire wrote back its
    // workspace line to L2 before the barrier, and none writes it again in
    // this operator; this worker alone writes the output lines of its
    // share, whose input lines it read above. The code between the PS
    // instructions uses no floating point.
    unsafe {
        cache_invalidate_to(CacheDest::L2, partials, shire_minions * LINE);
        load_ps(0, partials);
        for minion in 1..shire_minions {
            load_ps(2, partials + minion * LINE);
            fadd_ps::<0, 0, 2>();
        }
        reciprocal_root(args.epsilon_bits, args.inverse_length_bits, line_buffer);
        share.invalidate(&[weight]);
        scale(input, weight, output, share);
        share.write_back(&[output]);
    }
    0
}

/// Writes the lines of `share` of the normalisation of the vector at
/// `input` (of `share.lines` lines, scaled by the weight at `weight`) to
/// `output`, with the epsilon and `1 / length` of `args`.
///
/// Registers: f0, f1 sum of squares; f2, f3 input; f4..f13 as
/// [`reciprocal_root`] and [`scale`].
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
        sum_squares(input, share.lines);
        reciprocal_root(args.epsilon_bits, args.inverse_length_bits, line_buffer);
        scale(input, weight, output, share);
    }
}

/// Sums the squares of the `lines` lines at `input` into the eight lanes of
/// f0, whose total is the sum.
///
/// Registers: f0, f1 sums; f2, f3 input.
///
/// # Safety
/// The lines must be valid and current in this hart's caches; f0..f3 may
/// hold no live value.
#[inline(always)]
unsafe fn sum_squares(input: usize, lines: usize) {
    // SAFETY: per the caller; the code between the PS instructions uses no
    // floating point.
    unsafe {
        broadcast_ps_bits(0, 0);
        broadcast_ps_bits(0, 1);
        for line in 0..lines {
            let address = input + line * LINE;
            load_ps(2, address);
            load_ps(3, address + HIGH_HALF);
            fmadd_ps::<0, 2, 2, 0>();
            fmadd_ps::<1, 3, 3, 1>();
        }
        fadd_ps::<0, 0, 1>();
    }
}

/// Forms in every lane of f5 the reciprocal square root of the mean square
/// plus epsilon, from the eight lanes of the sum of squares in f0, with the
/// bit patterns of epsilon and of `1 / length`.
///
/// Registers: f0 the sum of squares; f1 temporary; f4 mean square plus
/// epsilon; f5 the result; f6..f8 constants and temporaries.
///
/// # Safety
/// f1 and f4..f8 may hold no live value.
#[inline(always)]
pub(crate) unsafe fn reciprocal_root(
    epsilon_bits: u32,
    inverse_length_bits: u32,
    line_buffer: &mut LineBuffer,
) {
    // SAFETY: per the caller; the code between the PS instructions uses no
    // floating point.
    unsafe {
        reduce_lanes_ps::<4, 0, 1, true>(line_buffer);

        // f4 = sum / length + epsilon.
        broadcast_ps_bits(inverse_length_bits, 6);
        broadcast_ps_bits(epsilon_bits, 7);
        fmadd_ps::<4, 4, 6, 7>();
        inverse_square_root();
    }
}

/// `f5 = f4^(-1/2)` in each lane, for positive normal values.
///
/// Registers: f4 the operand, preserved; f5 the result; f6..f8 constants and
/// temporaries.
///
/// # Safety
/// f5..f8 may hold no live value.
#[inline(always)]
pub(crate) unsafe fn inverse_square_root() {
    // SAFETY: per the caller.
    unsafe {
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
    }
}

/// Writes to `output` the lines of `share` of the vector at `input`,
/// multiplied by the factor in f5 and then by the weight at `weight`, in
/// the order of the host reference.
///
/// Registers: f5 the factor; f10..f13 input, weight and products.
///
/// # Safety
/// The input, weight and output lines of the share must be valid and
/// current in this hart's caches, and the output lines belong to this hart
/// alone; f10..f13 may hold no live value.
#[inline(always)]
pub(crate) unsafe fn scale(input: usize, weight: usize, output: usize, share: LineShare) {
    // SAFETY: per the caller.
    unsafe {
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

/// `f4, f5 = sigmoid(f0, f1)`: the sigmoid of the 16 elements of one line.
///
/// Registers: f8 `-log2 e`; f9 one.
///
/// # Safety
/// f4, f5, f8 and f9 may hold no live value.
#[inline(always)]
pub(crate) unsafe fn sigmoid_line() {
    // SAFETY: per the caller.
    unsafe {
        broadcast_ps_bits(NEGATIVE_LOG2_E_BITS, 8);
        broadcast_ps_bits(ONE_BITS, 9);
        fmul_ps::<4, 0, 8>();
        fmul_ps::<5, 1, 8>();
        fexp_ps(4);
        fexp_ps(5);
        fadd_ps::<4, 4, 9>();
        fadd_ps::<5, 5, 9>();
        frcp_ps(4);
        frcp_ps(5);
    }
}

/// `DECODE_OPERATOR_SWIGLU`: one output line at a time over all the vectors,
/// dealt to the workers in turn.
///
/// Registers: as [`gated_line`].
pub fn swiglu(args: &SwigluArgs, worker: Worker) -> i64 {
    let valid = whole_lines(args.length)
        && args.vectors != 0
        && line_aligned(args.gate_up)
        && line_aligned(args.output);
    if !valid {
        return STATUS_BAD_ARGUMENTS;
    }
    let vector_bytes = args.length as usize * 4;
    let lines = args.length as usize / 16;
    for item in worker.items(args.vectors as usize * lines) {
        // The gate halves of the preceding vectors lie before this line, and
        // so do their up halves.
        let gate = args.gate_up as usize + item * LINE + item / lines * vector_bytes;
        let output = args.output as usize + item * LINE;
        // SAFETY: the launcher validated the buffers for `vectors` vectors of
        // `length` elements; the output line belongs to this worker alone.
        unsafe {
            gated_line(gate, gate + vector_bytes);
            store_ps(4, output);
            store_ps(5, output + HIGH_HALF);
            cache_writeback(output, LINE);
        }
    }
    0
}

/// `DECODE_OPERATOR_SCALED_SWIGLU`: one output line at a time over all the
/// vectors of all the tokens, dealt to the workers in turn, each multiplied by
/// the scale of its vector.
///
/// Registers: as [`gated_line`]; f6 the scale.
pub fn scaled_swiglu(args: &ScaledSwigluArgs, worker: Worker) -> i64 {
    let valid = whole_lines(args.length)
        && args.vectors != 0
        && line_aligned(args.gate_up)
        && line_aligned(args.output)
        && args.scales != 0
        && args.scales.is_multiple_of(4)
        && args.tokens != 0
        && line_strides(&[
            args.gate_up_stride_bytes,
            args.output_stride_bytes,
            args.scales_stride_bytes,
        ]);
    if !valid {
        return STATUS_BAD_ARGUMENTS;
    }
    let vector_bytes = args.length as usize * 4;
    let lines = args.length as usize / 16;
    let token_lines = args.vectors as usize * lines;
    for item in worker.items(args.tokens as usize * token_lines) {
        let (token, token_line) = (item / token_lines, item % token_lines);
        let (vector, line) = (token_line / lines, token_line % lines);
        let gate = args.gate_up as usize
            + token * args.gate_up_stride_bytes as usize
            + 2 * vector * vector_bytes
            + line * LINE;
        let scale = args.scales as usize + token * args.scales_stride_bytes as usize + 4 * vector;
        let output =
            args.output as usize + token * args.output_stride_bytes as usize + token_line * LINE;
        // SAFETY: the launcher validated the buffers for `vectors` vectors
        // and scales of every token, the output being disjoint from both; the output line
        // belongs to this worker alone.
        unsafe {
            gated_line(gate, gate + vector_bytes);
            cache_invalidate(scale & !(LINE - 1), LINE);
            broadcast_load_ps::<6>(scale);
            fmul_ps::<4, 4, 6>();
            fmul_ps::<5, 5, 6>();
            store_ps(4, output);
            store_ps(5, output + HIGH_HALF);
            cache_writeback(output, LINE);
        }
    }
    0
}

/// Leaves in f4 and f5 `silu(gate) up` for the lines at `gate` and `up`,
/// read from memory.
///
/// Registers: f0, f1 gate; f2, f3 up; f4, f5 the result; f8, f9 as
/// [`sigmoid_line`].
///
/// # Safety
/// Both lines must be valid, 64-byte aligned and hold no data written by
/// this hart and not yet written back; f0..f5, f8 and f9 may hold no live
/// value.
#[inline(always)]
unsafe fn gated_line(gate: usize, up: usize) {
    // SAFETY: per the caller.
    unsafe {
        LineShare::whole(1).invalidate(&[gate, up]);
        LineShare::whole(1).prefetch(&[gate, up]);
        load_ps(0, gate);
        load_ps(1, gate + HIGH_HALF);
        load_ps(2, up);
        load_ps(3, up + HIGH_HALF);
        sigmoid_line();
        fmul_ps::<4, 4, 0>();
        fmul_ps::<5, 5, 1>();
        fmul_ps::<4, 4, 2>();
        fmul_ps::<5, 5, 3>();
    }
}

/// `DECODE_OPERATOR_GATE`: one output line at a time without a
/// normalisation, and one vector at a time with one, over the vectors of all
/// the tokens, dealt to the workers in turn. Each worker reads all that it needs of a line or vector before it
/// writes any of it, and no other worker reads it, so `output` may equal
/// `value` or `gate`.
///
/// Registers: f0..f8 the factor of the normalisation ([`sum_squares`],
/// [`reciprocal_root`]), then as [`gate_lines`]; f14 the factor.
pub fn gate(args: &GateArgs, worker: Worker) -> i64 {
    let valid = whole_lines(args.length)
        && args.vectors != 0
        && matches!(args.activation, DECODE_GATE_SILU | DECODE_GATE_SIGMOID)
        && line_aligned(args.value)
        && line_aligned(args.gate)
        && (args.weight == 0 || line_aligned(args.weight))
        && line_aligned(args.output)
        && args.tokens != 0
        && line_strides(&[
            args.value_stride_bytes,
            args.gate_stride_bytes,
            args.output_stride_bytes,
        ]);
    if !valid {
        return STATUS_BAD_ARGUMENTS;
    }
    let lines = args.length as usize / 16;
    let vectors = args.vectors as usize;
    let tokens = args.tokens as usize;
    if args.weight == 0 {
        let token_lines = vectors * lines;
        for item in worker.items(tokens * token_lines) {
            let line = GateLines::new(args, item / token_lines, item % token_lines * LINE);
            // SAFETY: the launcher validated the buffers for `vectors`
            // vectors of every token; the output line belongs to this worker
            // alone.
            unsafe { gate_lines(args, &line, 1) };
        }
        return 0;
    }
    let bytes = lines * LINE;
    let mut line_buffer = LineBuffer::new();
    for item in worker.items(tokens * vectors) {
        let vector = GateLines::new(args, item / vectors, item % vectors * bytes);
        // SAFETY: as above, for whole vectors and with the weight valid for
        // one. The code between the PS instructions uses no floating point.
        unsafe {
            cache_invalidate(vector.value, bytes);
            sum_squares(vector.value, lines);
            reciprocal_root(
                args.epsilon_bits,
                args.inverse_length_bits,
                &mut line_buffer,
            );
            copy_ps::<14, 5>();
            gate_lines(args, &vector, lines);
        }
    }
    0
}

/// Addresses of consecutive lines of the three buffers of a gate.
struct GateLines {
    value: usize,
    gate: usize,
    output: usize,
}

impl GateLines {
    /// The lines from byte `offset` of the vectors of token `token`.
    fn new(args: &GateArgs, token: usize, offset: usize) -> Self {
        let address =
            |base: u64, stride_bytes: u32| base as usize + token * stride_bytes as usize + offset;
        Self {
            value: address(args.value, args.value_stride_bytes),
            gate: address(args.gate, args.gate_stride_bytes),
            output: address(args.output, args.output_stride_bytes),
        }
    }
}

/// Writes the `lines` output lines from those of `first`: the values, multiplied with a normalisation by the factor in f14
/// and the weight, times the activation of the gates.
///
/// Registers: f0, f1 gate; f2, f3 value; f4, f5, f8, f9 as
/// [`sigmoid_line`]; f6, f7 weight; f14 the factor.
///
/// # Safety
/// The lines must be valid in every buffer of `args`, begin a vector when a
/// weight is given, and belong in the output to this hart alone; f0..f9 may
/// hold no live value.
#[inline(always)]
unsafe fn gate_lines(args: &GateArgs, first: &GateLines, lines: usize) {
    let bytes = lines * LINE;
    let &GateLines {
        value,
        gate,
        output,
    } = first;
    // SAFETY: per the caller. The code between the PS instructions uses no
    // floating point.
    unsafe {
        // With a normalisation the values have been read already.
        let vectors = [gate, value];
        let read = &vectors[..if args.weight == 0 { 2 } else { 1 }];
        LineShare::whole(lines).invalidate(read);
        LineShare::whole(lines).prefetch(read);
        // The output may be one of the vectors.
        await_prefetch();
        for line in 0..lines {
            let line_offset = line * LINE;
            load_ps(0, gate + line_offset);
            load_ps(1, gate + line_offset + HIGH_HALF);
            load_ps(2, value + line_offset);
            load_ps(3, value + line_offset + HIGH_HALF);
            if args.weight != 0 {
                let weight = args.weight as usize + line_offset;
                load_ps(6, weight);
                load_ps(7, weight + HIGH_HALF);
                fmul_ps::<2, 2, 14>();
                fmul_ps::<3, 3, 14>();
                fmul_ps::<2, 2, 6>();
                fmul_ps::<3, 3, 7>();
            }
            sigmoid_line();
            if args.activation == DECODE_GATE_SILU {
                fmul_ps::<4, 4, 0>();
                fmul_ps::<5, 5, 1>();
            }
            fmul_ps::<4, 4, 2>();
            fmul_ps::<5, 5, 3>();
            store_ps(4, output + line_offset);
            store_ps(5, output + line_offset + HIGH_HALF);
        }
        cache_writeback(output, bytes);
    }
}
