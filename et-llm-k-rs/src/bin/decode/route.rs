//! The router of a mixture of experts: selection of the experts of largest
//! logit and computation of their weights.
//!
//! The selection compares the bit patterns of the logits as integers
//! ([`select_experts`]). The weights are the softmax of the selected logits
//! alone, which equals the softmax over every expert divided by its sum over
//! the selected ones, since the partition function cancels:
//!
//! ```text
//! p_s = 2^((l_s - l_0) log2 e)      l_0 the largest logit, so p_0 = 1
//! weight_s = p_s FRCP(sum_t p_t)
//! ```
//!
//! The exponents are at most zero and the sum lies in `[1, 16]`, so nothing
//! overflows. One worker computes the record of a token: 256 logits occupy
//! 16 lines, and the passes over them take less time than the division of the
//! work among workers and the combination of its parts would.

use core::ptr::{read_volatile, write_volatile};

use et_kernel::cache::{CacheDest, cache_invalidate, cache_writeback};
use et_kernel::simd::{
    broadcast_ps_bits, fadd_ps, fexp_ps, fmul_ps, frcp_ps, fsub_ps, load_ps, store_ps,
};
use et_llm::abi::{ROUTING_BYTES, ROUTING_SCALES_OFFSET, ROUTING_SLOTS, RouteArgs, select_experts};

use crate::elementwise::sigmoid_line;
use crate::isa::{
    CSR_PREFETCH_VA, LineBuffer, broadcast_load_ps, cache_operation_strided, reduce_lanes_ps,
};
use crate::{HIGH_HALF, LINE, STATUS_BAD_ARGUMENTS, Worker, line_aligned, line_strides};

/// Bit pattern of the f32 nearest `log2(e)`.
const LOG2_E_BITS: u32 = core::f32::consts::LOG2_E.to_bits();

/// `DECODE_OPERATOR_ROUTE`: the routing records of the tokens, dealt to the
/// workers in the order of [`Worker::spread_items`].
pub fn route(args: &RouteArgs, worker: Worker) -> i64 {
    let valid = line_aligned(args.logits)
        && line_aligned(args.routing)
        && args.used != 0
        && args.used <= args.experts
        && args.shared_gate <= 1
        && args.used <= ROUTING_SLOTS as u32 - args.shared_gate
        && args.tokens != 0
        && line_strides(&[args.logits_stride_bytes]);
    if !valid {
        return STATUS_BAD_ARGUMENTS;
    }
    for token in worker.spread_items(args.tokens as usize) {
        let logits = args.logits as usize + token * args.logits_stride_bytes as usize;
        let routing = args.routing as usize + token * ROUTING_BYTES as usize;
        // SAFETY: the launcher validated the logits and the routing records
        // for every token; the record belongs to this worker alone, and no FP
        // register holds a live value.
        unsafe { route_token(args, logits, routing) };
    }
    0
}

/// Writes the routing record at `routing` from the logits at `logits`.
///
/// Registers: f0, f1 the weights; f2..f6 constants and temporaries; f4, f5,
/// f8, f9 also as [`sigmoid_line`].
///
/// # Safety
/// The logits must be valid for the experts and the shared gate of `args`
/// and the record for `ROUTING_BYTES`, written by this hart alone; `args`
/// must satisfy the conditions of [`route`]; no FP register may hold a live
/// value.
unsafe fn route_token(args: &RouteArgs, logits: usize, routing: usize) {
    let used = args.used as usize;
    let experts = args.experts as usize;
    let elements = experts + args.shared_gate as usize;
    // SAFETY: the launcher validated the logits for `elements` f32; the
    // preceding operator wrote them back, and none writes them now.
    let logit_bits = unsafe {
        let lines = elements.div_ceil(16);
        cache_invalidate(logits, lines * LINE);
        // The misses overlap in place of following one another.
        cache_operation_strided::<CSR_PREFETCH_VA>(CacheDest::L2, logits, LINE, lines);
        core::slice::from_raw_parts(logits as *const u32, experts)
    };
    let mut indices = [0_u32; ROUTING_SLOTS];
    select_experts(logit_bits, &mut indices[..used]);

    // The unused lanes hold the largest logit until the exponentials are
    // formed, so that they raise no exceptional value, and then zero.
    let largest = logit_bits[indices[0] as usize];
    let mut selected = LineBuffer::new();
    for (slot, bits) in selected.0.iter_mut().enumerate() {
        *bits = if slot < used {
            logit_bits[indices[slot] as usize]
        } else {
            largest
        };
    }
    let mut reduction = LineBuffer::new();
    let line = selected.address();
    // SAFETY: the buffers are lines private to this hart, and the launcher
    // validated the routing record, which this worker alone writes. The code
    // between the PS instructions uses no floating point.
    unsafe {
        load_ps(0, line);
        load_ps(1, line + HIGH_HALF);
        broadcast_ps_bits(largest, 2);
        broadcast_ps_bits(LOG2_E_BITS, 3);
        fsub_ps::<0, 0, 2>();
        fsub_ps::<1, 1, 2>();
        fmul_ps::<0, 0, 3>();
        fmul_ps::<1, 1, 3>();
        fexp_ps(0);
        fexp_ps(1);
        store_ps(0, line);
        store_ps(1, line + HIGH_HALF);
        for slot in used..ROUTING_SLOTS {
            write_volatile((line + 4 * slot) as *mut u32, 0);
        }
        load_ps(0, line);
        load_ps(1, line + HIGH_HALF);
        fadd_ps::<4, 0, 1>();
        reduce_lanes_ps::<5, 4, 6, true>(&mut reduction);
        frcp_ps(5);
        fmul_ps::<0, 0, 5>();
        fmul_ps::<1, 1, 5>();

        let scales = routing + ROUTING_SCALES_OFFSET as usize;
        for (slot, &index) in indices.iter().enumerate() {
            write_volatile((routing + 4 * slot) as *mut u32, index);
        }
        store_ps(0, scales);
        store_ps(1, scales + HIGH_HALF);
        if args.shared_gate != 0 {
            broadcast_load_ps::<0>(logits + 4 * experts);
            broadcast_load_ps::<1>(logits + 4 * experts);
            sigmoid_line();
            store_ps(4, line);
            let shared_scale = read_volatile(line as *const u32);
            write_volatile((scales + 4 * used) as *mut u32, shared_scale);
        }
        cache_writeback(routing, ROUTING_BYTES as usize);
    }
}
