//! The residual of several streams (hyper-connections): normalisation of
//! each stream after the weighted addition of the output of the preceding
//! part of a layer, the activation of the gating bottleneck, and the gated
//! sum of the streams.
//!
//! The addition and the normalisation read the same lines, and form one
//! operator so that a program issues one phase, and each line of the residual
//! is read from memory once, for the two.

use et_abi::MINIONS_PER_SHIRE;
use et_kernel::cache::{CacheDest, cache_invalidate, cache_invalidate_to, cache_writeback};
use et_kernel::simd::{broadcast_ps_bits, fadd_ps, fmadd_ps, fmul_ps, load_ps, store_ps};
use et_llm::abi::{ScaledSiluArgs, StreamNormArgs, StreamSumArgs, rms_norm_partial_offset};

use crate::barrier::wait_shire;
use crate::elementwise::{LineShare, await_prefetch, reciprocal_root, scale, sigmoid_line};
use crate::isa::{LineBuffer, broadcast_load_ps};
use crate::{
    HIGH_HALF, LINE, STATUS_BAD_ARGUMENTS, STATUS_BARRIER_TIMEOUT, Worker, line_aligned,
    line_strides, whole_lines,
};

/// `DECODE_OPERATOR_STREAM_NORM`: stream `s`, counted over the streams of all
/// the tokens, is evaluated by the Minions of shire `s % n_shires`, which divide its lines as in the cooperative
/// normalisation of one vector (`et_llm::abi::StreamNormArgs`). A shire that
/// holds several streams evaluates them in ascending order.
pub fn stream_norm(args: &StreamNormArgs, worker: Worker) -> i64 {
    let valid = whole_lines(args.length)
        && args.n_streams != 0
        && args.n_shires != 0
        && args.tokens != 0
        && line_strides(&[args.addend_stride_bytes, args.logits_stride_bytes])
        && line_aligned(args.residual)
        && line_aligned(args.weight)
        && line_aligned(args.output)
        && line_aligned(args.workspace)
        && (args.addend == 0
            || (line_aligned(args.addend)
                && args.addend_logits != 0
                && args.addend_logits.is_multiple_of(4)));
    if !valid {
        return STATUS_BAD_ARGUMENTS;
    }
    let mut line_buffer = LineBuffer::new();
    let streams = args.tokens as usize * args.n_streams as usize;
    for stream in (worker.shire as usize..streams).step_by(args.n_shires as usize) {
        // The workspace holds the partial sums of one stream: none may be
        // replaced until every Minion of the shire has read those of the
        // preceding stream.
        // SAFETY: every Minion of this shire evaluates the same streams in
        // the same order, and so joins the same barriers.
        if stream >= args.n_shires as usize && !unsafe { wait_shire(worker.shire) } {
            return STATUS_BARRIER_TIMEOUT;
        }
        // SAFETY: the launcher validated the buffers for `n_streams` streams
        // of every token and the workspace for `n_shires` shires, all disjoint; every Minion
        // of this shire evaluates the same streams in the same order, no
        // other shire accesses them, and the barrier above separates the uses
        // of the workspace.
        if !unsafe { update_and_normalise(args, worker, stream, &mut line_buffer) } {
            return STATUS_BARRIER_TIMEOUT;
        }
    }
    0
}

/// The share of Minion `worker.minion` in the evaluation of stream `stream`
/// of those of all the tokens.
/// Returns `false` if the shire-local barrier timed out.
///
/// The Minion updates its lines of the stream, writes them back, and sums
/// their squares into its line of the workspace, whose handling is that of
/// the cooperative `DECODE_OPERATOR_RMS_NORM`: a write-back to memory before
/// the barrier, and an invalidation in L1 alone after it. A Minion without
/// lines contributes a partial sum of zero.
///
/// Registers: f0, f1 sum of squares; f2, f3 stream; f4..f9 constants and
/// temporaries; f10..f13 addend, then the scaling pass; f14 the weight of the
/// addend.
///
/// # Safety
/// The buffers of `args` must be valid and disjoint; every Minion of the
/// shire must call this function for the same streams in the same order, with
/// a barrier of the shire between two streams, and no worker of another
/// shire may access them or the workspace lines of this shire meanwhile; no
/// FP register may hold a live value.
unsafe fn update_and_normalise(
    args: &StreamNormArgs,
    worker: Worker,
    stream: usize,
    line_buffer: &mut LineBuffer,
) -> bool {
    let shire_minions = MINIONS_PER_SHIRE as usize;
    let stream_bytes = args.length as usize * 4;
    let (token, token_stream) = (
        stream / args.n_streams as usize,
        stream % args.n_streams as usize,
    );
    let (residual, weight, output) = (
        args.residual as usize + stream * stream_bytes,
        args.weight as usize + token_stream * stream_bytes,
        args.output as usize + stream * stream_bytes,
    );
    let adds = args.addend != 0;
    let addend = args.addend as usize + token * args.addend_stride_bytes as usize;
    let share = LineShare {
        first: worker.minion as usize,
        step: shire_minions,
        lines: args.length as usize / 16,
    };
    let partials = args.workspace as usize + rms_norm_partial_offset(worker.shire, 0) as usize;
    let partial = partials + worker.minion as usize * LINE;
    // SAFETY: per the caller; this worker alone writes its lines of the
    // stream and of the output, and its workspace line. The code between the
    // PS instructions uses no floating point.
    unsafe {
        // The misses of the share overlap one another and that of the logit.
        let vectors = [residual, weight, output, addend];
        let vectors = &vectors[..if adds { 4 } else { 3 }];
        share.invalidate(vectors);
        share.prefetch(vectors);
        if adds {
            let logit = args.addend_logits as usize
                + token * args.logits_stride_bytes as usize
                + 4 * token_stream;
            cache_invalidate(logit & !(LINE - 1), LINE);
            broadcast_load_ps::<0>(logit);
            broadcast_ps_bits(args.addend_scale_bits, 2);
            fmul_ps::<0, 0, 2>();
            fmul_ps::<1, 0, 2>();
            sigmoid_line();
            fadd_ps::<14, 4, 4>();
        }
        // The loop below writes lines that the prefetch reads.
        await_prefetch();
        broadcast_ps_bits(0, 0);
        broadcast_ps_bits(0, 1);
        for line in share.lines() {
            let address = residual + line * LINE;
            load_ps(2, address);
            load_ps(3, address + HIGH_HALF);
            if adds {
                load_ps(10, addend + line * LINE);
                load_ps(11, addend + line * LINE + HIGH_HALF);
                fmadd_ps::<2, 10, 14, 2>();
                fmadd_ps::<3, 11, 14, 3>();
                store_ps(2, address);
                store_ps(3, address + HIGH_HALF);
            }
            fmadd_ps::<0, 2, 2, 0>();
            fmadd_ps::<1, 3, 3, 1>();
        }
        fadd_ps::<0, 0, 1>();
        store_ps(0, partial);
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
        reciprocal_root(args.epsilon_bits, args.inverse_length_bits, line_buffer);
        scale(residual, weight, output, share);
        let written = [output, residual];
        share.write_back(&written[..if adds { 2 } else { 1 }]);
    }
    true
}

/// `DECODE_OPERATOR_SCALED_SILU`: one output line at a time over all the
/// tokens, dealt to the workers in turn.
///
/// Registers: f0, f1 the scaled input; f4, f5, f8, f9 as [`sigmoid_line`];
/// f6 the scale.
pub fn scaled_silu(args: &ScaledSiluArgs, worker: Worker) -> i64 {
    let valid = whole_lines(args.length)
        && args.tokens != 0
        && line_aligned(args.input)
        && line_aligned(args.output)
        && line_strides(&[args.input_stride_bytes, args.output_stride_bytes]);
    if !valid {
        return STATUS_BAD_ARGUMENTS;
    }
    let lines = args.length as usize / 16;
    for item in worker.items(args.tokens as usize * lines) {
        let (token, line) = (item / lines, item % lines);
        let input = args.input as usize + token * args.input_stride_bytes as usize + line * LINE;
        let output = args.output as usize + token * args.output_stride_bytes as usize + line * LINE;
        // SAFETY: the launcher validated the buffers for every token,
        // the output being the input or disjoint from it; no other worker
        // accesses either line.
        unsafe {
            cache_invalidate(input, LINE);
            broadcast_ps_bits(args.scale_bits, 6);
            load_ps(0, input);
            load_ps(1, input + HIGH_HALF);
            fmul_ps::<0, 0, 6>();
            fmul_ps::<1, 1, 6>();
            sigmoid_line();
            fmul_ps::<4, 4, 0>();
            fmul_ps::<5, 5, 1>();
            store_ps(4, output);
            store_ps(5, output + HIGH_HALF);
            cache_writeback(output, LINE);
        }
    }
    0
}

/// `DECODE_OPERATOR_STREAM_SUM`: one output line at a time over all the
/// tokens, dealt to the workers in turn.
///
/// Registers: f0, f1 gates; f2, f3 stream; f4, f5, f8, f9 as
/// [`sigmoid_line`]; f6 the scale; f10, f11 the sum.
pub fn stream_sum(args: &StreamSumArgs, worker: Worker) -> i64 {
    let valid = whole_lines(args.length)
        && args.n_streams != 0
        && args.tokens != 0
        && line_aligned(args.streams)
        && line_aligned(args.gates)
        && line_aligned(args.output);
    if !valid {
        return STATUS_BAD_ARGUMENTS;
    }
    let stream_bytes = args.length as usize * 4;
    let lines = args.length as usize / 16;
    let n_streams = args.n_streams as usize;
    for item in worker.items(args.tokens as usize * lines) {
        let (token, line) = (item / lines, item % lines);
        let output = args.output as usize + item * LINE;
        // SAFETY: the launcher validated the inputs for `n_streams` streams
        // of every token and the output for one, disjoint from them; the output line belongs
        // to this worker alone.
        unsafe {
            // One line of every stream of the token, and its gates.
            let share = LineShare {
                first: token * n_streams * lines + line,
                step: lines,
                lines: (token + 1) * n_streams * lines,
            };
            let vectors = [args.streams as usize, args.gates as usize];
            share.invalidate(&vectors);
            share.prefetch(&vectors);
            broadcast_ps_bits(0, 10);
            broadcast_ps_bits(0, 11);
            for stream in token * n_streams..(token + 1) * n_streams {
                let offset = stream * stream_bytes + line * LINE;
                let values = args.streams as usize + offset;
                let gates = args.gates as usize + offset;
                load_ps(0, gates);
                load_ps(1, gates + HIGH_HALF);
                load_ps(2, values);
                load_ps(3, values + HIGH_HALF);
                sigmoid_line();
                fmadd_ps::<10, 4, 2, 10>();
                fmadd_ps::<11, 5, 3, 11>();
            }
            broadcast_ps_bits(args.scale_bits, 6);
            fmul_ps::<10, 10, 6>();
            fmul_ps::<11, 11, 6>();
            store_ps(10, output);
            store_ps(11, output + HIGH_HALF);
            cache_writeback(output, LINE);
        }
    }
    0
}
