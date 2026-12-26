//! The injection of an n-gram embedding into a residual of several streams:
//! the gate of each stream, with the normalised gated value that the
//! convolution reads, and the addition of the gated value and of its
//! convolution to the streams.
//!
//! # Gate
//!
//! The gate is the sigmoid of the signed square root of a score. As FSQRT.PS
//! traps to emulation, the root of a magnitude `m` is formed as
//! `m m^(-1/2)`, with the reciprocal root of [`crate::elementwise`]. The sign
//! is transferred, and a score of zero recognised, in integer registers.

use core::ptr::{read_volatile, write_volatile};

use et_abi::MINIONS_PER_SHIRE;
use et_kernel::cache::{CacheDest, cache_invalidate, cache_invalidate_to, cache_writeback};
use et_kernel::simd::{broadcast_ps_bits, fadd_ps, fmadd_ps, fmax_ps, fmul_ps, load_ps, store_ps};
use et_llm::abi::{
    NgramGateArgs, NgramInjectArgs, convolution_ring_row_offset, ngram_gate_offset,
    rms_norm_partial_offset,
};

use crate::barrier::wait_shire;
use crate::elementwise::{LineShare, inverse_square_root, sigmoid_line};
use crate::isa::{LineBuffer, broadcast_load_ps, copy_ps, reduce_lanes_ps};
use crate::{
    HIGH_HALF, LINE, STATUS_BAD_ARGUMENTS, STATUS_BARRIER_TIMEOUT, Worker, line_aligned,
    whole_lines,
};

/// Bit pattern of f32 0.5, the gate of a score of zero.
const HALF_BITS: u32 = 0x3F00_0000;
/// Bit pattern of the f32 nearest `1e-6`, the least magnitude of which the
/// root is taken.
const SMALLEST_SCORE_BITS: u32 = 1e-6_f32.to_bits();
/// The sign bit of an f32.
const SIGN_BIT: u32 = 1 << 31;

/// Element of a workspace line that holds the sum of the squares of the key.
const KEY_SQUARES: usize = 0;
/// Element that holds the product of the weighted key and the query.
const SCORE: usize = 1;
/// Element that holds the sum of the squares of the value.
const VALUE_SQUARES: usize = 2;

/// `DECODE_OPERATOR_NGRAM_GATE`: stream `s` is evaluated by the Minions of
/// shire `s % n_shires`, which divide its lines as in
/// `DECODE_OPERATOR_STREAM_NORM`. A shire that holds several streams
/// evaluates them in ascending order.
pub fn ngram_gate(args: &NgramGateArgs, worker: Worker) -> i64 {
    let valid = whole_lines(args.length)
        && args.n_streams != 0
        && args.n_shires != 0
        && line_aligned(args.projections)
        && line_aligned(args.queries)
        && line_aligned(args.key_norm)
        && line_aligned(args.convolution_norm)
        && line_aligned(args.gates)
        && line_aligned(args.output)
        && line_aligned(args.workspace);
    if !valid {
        return STATUS_BAD_ARGUMENTS;
    }
    let mut line_buffer = LineBuffer::new();
    for stream in (worker.shire..args.n_streams).step_by(args.n_shires as usize) {
        // The workspace holds the partial sums of one stream: none may be
        // replaced until every Minion of the shire has read those of the
        // preceding stream.
        // SAFETY: every Minion of this shire evaluates the same streams in
        // the same order, and so joins the same barriers.
        if stream >= args.n_shires && !unsafe { wait_shire(worker.shire) } {
            return STATUS_BARRIER_TIMEOUT;
        }
        // SAFETY: the launcher validated the buffers for `n_streams` streams
        // and the workspace for `n_shires` shires, those written disjoint
        // from all others; every Minion of this shire evaluates the same
        // streams in the same order, no other shire writes what it reads,
        // and the barrier above separates the uses of the workspace.
        if !unsafe { gate_and_normalise(args, worker, stream, &mut line_buffer) } {
            return STATUS_BARRIER_TIMEOUT;
        }
    }
    0
}

/// The share of Minion `worker.minion` in the evaluation of stream `stream`.
/// Returns `false` if the shire-local barrier timed out.
///
/// The three partial sums are reduced across their lanes before they are
/// stored, so that they fill one line of the workspace, whose handling is
/// that of `DECODE_OPERATOR_STREAM_NORM`. A Minion without lines contributes
/// sums of zero.
///
/// Registers, before the barrier: f0, f1 key; f2, f3 key weights, then the
/// products; f10, f11 value; f12, f13 queries; f14, f15 sum of the squares of
/// the key; f16, f17 score; f18, f19 sum of the squares of the value; f20,
/// f21 the reductions. After it: f0..f9 as the helpers; f10..f13 the scaling
/// pass; f14 the gate; f15 the factor of the normalisation.
///
/// # Safety
/// The buffers of `args` must be valid, those written disjoint from all
/// others; every Minion of the shire must call this function for the same
/// streams in the same order, with a barrier of the shire between two
/// streams, and no worker of another shire may write them or access the
/// workspace lines of this shire meanwhile; no FP register may hold a live
/// value.
unsafe fn gate_and_normalise(
    args: &NgramGateArgs,
    worker: Worker,
    stream: u32,
    line_buffer: &mut LineBuffer,
) -> bool {
    let shire_minions = MINIONS_PER_SHIRE as usize;
    let stream_bytes = args.length as usize * 4;
    let offset = stream as usize * stream_bytes;
    let (key, query, key_norm, convolution_norm, output) = (
        args.projections as usize + offset,
        args.queries as usize + offset,
        args.key_norm as usize + offset,
        args.convolution_norm as usize + offset,
        args.output as usize + offset,
    );
    let value = args.projections as usize + args.n_streams as usize * stream_bytes;
    let share = LineShare {
        first: worker.minion as usize,
        step: shire_minions,
        lines: args.length as usize / 16,
    };
    let partials = args.workspace as usize + rms_norm_partial_offset(worker.shire, 0) as usize;
    let partial = partials + worker.minion as usize * LINE;
    // SAFETY: per the caller; this worker alone writes its lines of the
    // output and its workspace line, and Minion 0 alone the gate. The code
    // between the PS instructions uses no floating point.
    unsafe {
        for vector in [key, value, query, key_norm] {
            share.maintain(vector, cache_invalidate);
        }
        for register in 14..20 {
            broadcast_ps_bits(0, register);
        }
        for line in share.lines() {
            let line_offset = line * LINE;
            load_ps(0, key + line_offset);
            load_ps(1, key + line_offset + HIGH_HALF);
            load_ps(2, key_norm + line_offset);
            load_ps(3, key_norm + line_offset + HIGH_HALF);
            load_ps(10, value + line_offset);
            load_ps(11, value + line_offset + HIGH_HALF);
            load_ps(12, query + line_offset);
            load_ps(13, query + line_offset + HIGH_HALF);
            fmadd_ps::<14, 0, 0, 14>();
            fmadd_ps::<15, 1, 1, 15>();
            fmul_ps::<2, 0, 2>();
            fmul_ps::<3, 1, 3>();
            fmadd_ps::<16, 2, 12, 16>();
            fmadd_ps::<17, 3, 13, 17>();
            fmadd_ps::<18, 10, 10, 18>();
            fmadd_ps::<19, 11, 11, 19>();
        }
        fadd_ps::<14, 14, 15>();
        fadd_ps::<16, 16, 17>();
        fadd_ps::<18, 18, 19>();
        let mut sums = [0; 16];
        reduce_lanes_ps::<20, 14, 21, true>(line_buffer);
        sums[KEY_SQUARES] = first_lane::<20>(line_buffer);
        reduce_lanes_ps::<20, 16, 21, true>(line_buffer);
        sums[SCORE] = first_lane::<20>(line_buffer);
        reduce_lanes_ps::<20, 18, 21, true>(line_buffer);
        sums[VALUE_SQUARES] = first_lane::<20>(line_buffer);
        for (element, bits) in sums.into_iter().enumerate() {
            write_volatile((partial + 4 * element) as *mut u32, bits);
        }
        cache_writeback(partial, LINE);
        if !wait_shire(worker.shire) {
            return false;
        }

        cache_invalidate_to(CacheDest::L2, partials, shire_minions * LINE);
        load_ps(0, partials);
        for minion in 1..shire_minions {
            load_ps(2, partials + minion * LINE);
            fadd_ps::<0, 0, 2>();
        }
        let totals = line_buffer.address();
        store_ps(0, totals);

        // f0 = score_scale (sum of products) / sqrt(mean square of the key + epsilon).
        broadcast_load_ps::<4>(totals + 4 * KEY_SQUARES);
        broadcast_load_ps::<10>(totals + 4 * SCORE);
        broadcast_load_ps::<11>(totals + 4 * VALUE_SQUARES);
        broadcast_ps_bits(args.inverse_length_bits, 12);
        broadcast_ps_bits(args.epsilon_bits, 13);
        fmadd_ps::<4, 4, 12, 13>();
        inverse_square_root();
        broadcast_ps_bits(args.score_scale_bits, 0);
        fmul_ps::<0, 0, 5>();
        fmul_ps::<0, 0, 10>();
        gate_of_score(line_buffer);

        // f15 = 1 / sqrt(gate^2 (mean square of the value) + epsilon).
        fmul_ps::<4, 14, 14>();
        fmul_ps::<4, 4, 11>();
        fmadd_ps::<4, 4, 12, 13>();
        inverse_square_root();
        copy_ps::<15, 5>();

        share.maintain(convolution_norm, cache_invalidate);
        for line in share.lines() {
            let line_offset = line * LINE;
            load_ps(10, value + line_offset);
            load_ps(11, value + line_offset + HIGH_HALF);
            load_ps(12, convolution_norm + line_offset);
            load_ps(13, convolution_norm + line_offset + HIGH_HALF);
            fmul_ps::<10, 10, 14>();
            fmul_ps::<11, 11, 14>();
            fmul_ps::<10, 10, 15>();
            fmul_ps::<11, 11, 15>();
            fmul_ps::<10, 10, 12>();
            fmul_ps::<11, 11, 13>();
            store_ps(10, output + line_offset);
            store_ps(11, output + line_offset + HIGH_HALF);
        }
        share.maintain(output, cache_writeback);
        if worker.minion == 0 {
            let gate = args.gates as usize + ngram_gate_offset(stream) as usize;
            store_ps(14, gate);
            cache_writeback(gate, LINE);
        }
    }
    true
}

/// Lane 0 of `f{SOURCE}` as a bit pattern.
///
/// # Safety
/// `f{SOURCE}` must hold a defined value.
#[inline(always)]
unsafe fn first_lane<const SOURCE: u8>(line_buffer: &mut LineBuffer) -> u32 {
    let address = line_buffer.address();
    // SAFETY: the line is 64-byte aligned and private to this hart.
    unsafe {
        store_ps(SOURCE, address);
        read_volatile(address as *const u32)
    }
}

/// `f14 = sigmoid(sign(f0) sqrt(max(|f0|, 1e-6)))` in every lane, and one
/// half if f0 is zero, for a score that all lanes of f0 hold.
///
/// Registers: f0, f1 the signed root; f4 the magnitude and its root; f4..f9
/// as [`inverse_square_root`] and [`sigmoid_line`].
///
/// # Safety
/// f1, f4..f9 and f14 may hold no live value.
#[inline(always)]
unsafe fn gate_of_score(line_buffer: &mut LineBuffer) {
    // SAFETY: per the caller; the code between the PS instructions uses no
    // floating point.
    unsafe {
        let score = first_lane::<0>(line_buffer);
        let magnitude = score & !SIGN_BIT;
        if magnitude == 0 {
            broadcast_ps_bits(HALF_BITS, 14);
            return;
        }
        broadcast_ps_bits(magnitude, 4);
        broadcast_ps_bits(SMALLEST_SCORE_BITS, 6);
        fmax_ps::<4, 4, 6>();
        inverse_square_root();
        fmul_ps::<4, 4, 5>();
        let root = first_lane::<4>(line_buffer);
        broadcast_ps_bits(root | (score & SIGN_BIT), 0);
        copy_ps::<1, 0>();
        sigmoid_line();
        copy_ps::<14, 4>();
    }
}

/// `DECODE_OPERATOR_NGRAM_INJECT`: one line of the residual at a time, dealt
/// to the workers in turn.
///
/// Registers: f0, f1 the convolution; f2, f3 a row of the ring, then the
/// residual; f4, f5 the weights, then the output of the unit; f6 the gate;
/// f8, f9 as [`sigmoid_line`]; f10, f11 the value.
pub fn ngram_inject(args: &NgramInjectArgs, worker: Worker) -> i64 {
    let valid = whole_lines(args.length)
        && args.n_streams != 0
        && args.kernel_length != 0
        && args.dilation != 0
        && u64::from(args.ring_rows) > u64::from(args.kernel_length - 1) * u64::from(args.dilation)
        && line_aligned(args.residual)
        && line_aligned(args.value)
        && line_aligned(args.gates)
        && line_aligned(args.ring)
        && line_aligned(args.weights);
    if !valid {
        return STATUS_BAD_ARGUMENTS;
    }
    let stream_lines = args.length as usize / 16;
    let channels = args.length * args.n_streams;
    let row_bytes = channels as usize * 4;
    // Taps that apply to tokens before the first of the sequence.
    let absent = (args.kernel_length - 1).saturating_sub(args.position / args.dilation);
    for line in worker.items(stream_lines * args.n_streams as usize) {
        let offset = line * LINE;
        let stream = (line / stream_lines) as u32;
        let residual = args.residual as usize + offset;
        let value = args.value as usize + (line % stream_lines) * LINE;
        let gate = args.gates as usize + ngram_gate_offset(stream) as usize;
        // SAFETY: the launcher validated the residual for `n_streams`
        // streams of `length` elements, the value for one, the gates for
        // `n_streams` lines, and the ring and the weights for `ring_rows`
        // and `kernel_length` rows of all the streams, the residual disjoint
        // from the rest; the residual line belongs to this worker alone.
        unsafe {
            broadcast_ps_bits(0, 0);
            broadcast_ps_bits(0, 1);
            for tap in absent..args.kernel_length {
                let position = args.position - (args.kernel_length - 1 - tap) * args.dilation;
                let row = convolution_ring_row_offset(position, args.ring_rows, channels);
                let history = args.ring as usize + row as usize + offset;
                let weight = args.weights as usize + tap as usize * row_bytes + offset;
                cache_invalidate(history, LINE);
                load_ps(2, history);
                load_ps(3, history + HIGH_HALF);
                load_ps(4, weight);
                load_ps(5, weight + HIGH_HALF);
                fmadd_ps::<0, 2, 4, 0>();
                fmadd_ps::<1, 3, 5, 1>();
            }
            sigmoid_line();
            fmul_ps::<4, 4, 0>();
            fmul_ps::<5, 5, 1>();
            cache_invalidate(gate, LINE);
            cache_invalidate(value, LINE);
            cache_invalidate(residual, LINE);
            load_ps(6, gate);
            load_ps(10, value);
            load_ps(11, value + HIGH_HALF);
            load_ps(2, residual);
            load_ps(3, residual + HIGH_HALF);
            fmadd_ps::<4, 10, 6, 4>();
            fmadd_ps::<5, 11, 6, 5>();
            fadd_ps::<2, 2, 4>();
            fadd_ps::<3, 3, 5>();
            store_ps(2, residual);
            store_ps(3, residual + HIGH_HALF);
            cache_writeback(residual, LINE);
        }
    }
    0
}
