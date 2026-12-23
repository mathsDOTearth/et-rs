//! The recurrence of a Gated DeltaNet layer: the short convolution of the
//! projections and the gated delta rule.
//!
//! # Scalars of the delta rule
//!
//! Every scalar of a head is held in all eight lanes of an FP register, so
//! that no value crosses to the integer registers and no compiled floating
//! point is needed. The exponentials are powers of two of a scaled argument
//! (FEXP.PS), and the reciprocal norms are formed as in [`crate::elementwise`],
//! by a power refined with one Newton step.
//!
//! `softplus(y) = ln(1 + e^y)` is evaluated as `max(y, 0) + ln(1 + u)` with
//! `u = e^-|y|`, which neither overflows nor cancels. For small `u` the
//! rounding of `w = 1 + u` would dominate the logarithm; the quotient
//! `ln(w) u / (w - 1)` compensates it, since `ln(w) / (w - 1)` varies slowly
//! near one. Where `w` rounds to one the quotient is `0 u / 0`, a NaN, for
//! which FMIN.PS returns its other operand, `u`; elsewhere the minimum only
//! enforces the bound `ln(1 + u) <= u`.
//!
//! # State
//!
//! The state is stored by groups of 16 rows, one line per column
//! (`et_llm::abi::delta_rule_state_index`). A product of a group with a
//! vector is then a sum of columns scaled by broadcast elements, whose 16
//! results occupy two registers.

use et_kernel::cache::{cache_invalidate, cache_writeback};
use et_kernel::simd::{
    broadcast_ps_bits, fadd_ps, fexp_ps, flog_ps, fmadd_ps, fmax_ps, fmin_ps, fmul_ps, frcp_ps,
    fsub_ps, load_ps, store_ps,
};
use et_llm::abi::{
    DECODE_BLOCK, DeltaRuleArgs, ShortConvolutionArgs, convolution_ring_row_offset,
    delta_rule_state_index,
};

use crate::elementwise::{
    NEGATIVE_HALF_BITS, NEGATIVE_LOG2_E_BITS, ONE_BITS, THREE_HALVES_BITS, sigmoid_line,
};
use crate::isa::{LineBuffer, broadcast_load_ps, copy_ps, reduce_lanes_ps};
use crate::prefetch::RollingPrefetch;
use crate::{HIGH_HALF, LINE, STATUS_BAD_ARGUMENTS, Worker, line_aligned, whole_lines};

/// Bit pattern of the f32 nearest `log2(e)`.
const LOG2_E_BITS: u32 = core::f32::consts::LOG2_E.to_bits();
/// Bit pattern of the f32 nearest `ln(2)`.
const LN_2_BITS: u32 = core::f32::consts::LN_2.to_bits();

/// Columns of the state between two advances of its prefetch.
const PREFETCH_COLUMNS: usize = 16;

/// `DECODE_OPERATOR_SHORT_CONVOLUTION`: one output line at a time, dealt to
/// the workers in turn.
///
/// Registers: f0, f1 the convolution; f2, f3 projections; f4, f5 weights,
/// then the sigmoid; f8, f9 as [`sigmoid_line`].
pub fn short_convolution(args: &ShortConvolutionArgs, worker: Worker) -> i64 {
    let valid = whole_lines(args.channels)
        && whole_lines(args.stride)
        && args.stride >= args.channels
        && args.kernel_length != 0
        && args.ring_rows >= args.kernel_length
        && args.tokens == 1
        && line_aligned(args.projections)
        && line_aligned(args.weights)
        && line_aligned(args.output);
    if !valid {
        return STATUS_BAD_ARGUMENTS;
    }
    let weight_row_bytes = args.channels as usize * 4;
    // Taps that apply to tokens before the first of the sequence.
    let absent = (args.kernel_length - 1).saturating_sub(args.position);
    for line in worker.items(args.channels as usize / 16) {
        let offset = line * LINE;
        let output = args.output as usize + offset;
        // SAFETY: the launcher validated the ring for `ring_rows` rows of
        // `stride` elements, the weights for `kernel_length` rows of
        // `channels` and the output for `channels`, mutually disjoint; the
        // output line belongs to this worker alone.
        unsafe {
            broadcast_ps_bits(0, 0);
            broadcast_ps_bits(0, 1);
            for tap in absent..args.kernel_length {
                let position = args.position - (args.kernel_length - 1 - tap);
                let row = convolution_ring_row_offset(position, args.ring_rows, args.stride);
                let projection = args.projections as usize + row as usize + offset;
                let weight = args.weights as usize + tap as usize * weight_row_bytes + offset;
                cache_invalidate(projection, LINE);
                load_ps(2, projection);
                load_ps(3, projection + HIGH_HALF);
                load_ps(4, weight);
                load_ps(5, weight + HIGH_HALF);
                fmadd_ps::<0, 2, 4, 0>();
                fmadd_ps::<1, 3, 5, 1>();
            }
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

/// Addresses of the operands of one unit of the delta rule: a group of 16
/// rows of one value head.
struct Unit {
    query: usize,
    key: usize,
    /// The 16 values of the group.
    value: usize,
    alpha: usize,
    beta: usize,
    decay_rate: usize,
    decay_offset: usize,
    /// The 16 rows of the state, `64 head_length` bytes.
    state: usize,
    /// The 16 outputs of the group.
    output: usize,
}

impl Unit {
    /// The operands of unit `index` of `args`.
    fn new(args: &DeltaRuleArgs, index: usize) -> Self {
        let head_length = args.head_length as usize;
        let groups = head_length / DECODE_BLOCK as usize;
        let value_head = index / groups;
        let row = (index % groups) * DECODE_BLOCK as usize;
        let key_heads = args.key_heads as usize;
        let key_head = value_head % key_heads;
        let qkv = args.qkv as usize;
        let head_bytes = head_length * 4;
        let state = delta_rule_state_index(value_head as u32, row as u32, 0, args.head_length);
        Self {
            query: qkv + key_head * head_bytes,
            key: qkv + (key_heads + key_head) * head_bytes,
            value: qkv + (2 * key_heads + value_head) * head_bytes + row * 4,
            alpha: args.alpha as usize + value_head * 4,
            beta: args.beta as usize + value_head * 4,
            decay_rate: args.decay_rate as usize + value_head * 4,
            decay_offset: args.decay_offset as usize + value_head * 4,
            state: args.state as usize + state as usize * 4,
            output: args.output as usize + value_head * head_bytes + row * 4,
        }
    }
}

/// `DECODE_OPERATOR_DELTA_RULE`: one unit of 16 state rows at a time, dealt
/// to the workers in the order that visits every shire before a second
/// Minion of any, so that the reads of the state are spread over the L2
/// caches.
///
/// The workers of one head each form its scalars from the whole query and
/// key: they perform identical operations in an identical order, so that
/// they obtain identical scalars and none waits for another.
pub fn delta_rule(args: &DeltaRuleArgs, worker: Worker) -> i64 {
    let valid = whole_lines(args.head_length)
        && args.key_heads != 0
        && args.value_heads != 0
        && args.value_heads.is_multiple_of(args.key_heads)
        && args.tokens == 1
        && [
            args.qkv,
            args.alpha,
            args.beta,
            args.decay_rate,
            args.decay_offset,
            args.state,
            args.output,
        ]
        .into_iter()
        .all(line_aligned);
    if !valid {
        return STATUS_BAD_ARGUMENTS;
    }
    let units = args.value_heads as usize * (args.head_length / DECODE_BLOCK) as usize;
    let spread = worker.minion as usize * args.n_shires as usize + worker.shire as usize;
    let mut line_buffer = LineBuffer::new();
    for index in (spread..units).step_by(worker.count) {
        // SAFETY: the launcher validated every buffer for the shape of
        // `args`, with the state and the output disjoint from each other and
        // from the inputs; the state rows and the output line of the unit
        // belong to this worker alone.
        unsafe { delta_rule_unit(args, &Unit::new(args, index), &mut line_buffer) };
    }
    0
}

/// Evaluates one unit of the delta rule: the scalars of its head, the
/// products of its 16 state rows with the key and the query, the output,
/// and the updated state.
///
/// Registers held across the stages: f20, f21 the reciprocal norms of the
/// key and the query; f22 the unnormalised product of key and query; f23
/// the decay; f24 the update rate; f18, f19 the update of the 16 rows. The
/// stages use f0..f17 and f25..f27.
///
/// # Safety
/// The addresses of `unit` must be valid for the shape of `args`, and its
/// state rows and output line belong to this hart alone; no FP register may
/// hold a live value.
unsafe fn delta_rule_unit(args: &DeltaRuleArgs, unit: &Unit, line_buffer: &mut LineBuffer) {
    let head_bytes = args.head_length as usize * 4;
    let state_bytes = args.head_length as usize * LINE;
    let first = args.position == 0;
    // SAFETY: per the caller. The code between the PS instructions uses no
    // floating point.
    unsafe {
        cache_invalidate(unit.query, head_bytes);
        cache_invalidate(unit.key, head_bytes);
        cache_invalidate(unit.value, LINE);
        cache_invalidate(unit.alpha & !(LINE - 1), LINE);
        cache_invalidate(unit.beta & !(LINE - 1), LINE);
        let mut prefetch = if first {
            None
        } else {
            cache_invalidate(unit.state, state_bytes);
            Some(RollingPrefetch::start(
                unit.state,
                unit.state + state_bytes,
                args.prefetch_lead_bytes as usize,
            ))
        };

        key_query_scalars(args, unit, line_buffer);
        gate_scalars(unit);

        // f0, f1 = S_0 k; f2, f3 = S_0 q, unnormalised.
        zero_accumulators();
        if let Some(prefetch) = &mut prefetch {
            state_products(args, unit, prefetch);
        }

        // f18, f19 = d = beta' (v - decay rk (S_0 k)).
        fmul_ps::<25, 23, 20>();
        load_ps(16, unit.value);
        load_ps(17, unit.value + HIGH_HALF);
        fmul_ps::<0, 0, 25>();
        fmul_ps::<1, 1, 25>();
        fsub_ps::<18, 16, 0>();
        fsub_ps::<19, 17, 1>();
        fmul_ps::<18, 18, 24>();
        fmul_ps::<19, 19, 24>();

        // output = (decay rq (S_0 q) + d (rk rq k.q)) scale.
        fmul_ps::<26, 23, 21>();
        fmul_ps::<27, 20, 21>();
        fmul_ps::<27, 27, 22>();
        fmul_ps::<2, 2, 26>();
        fmul_ps::<3, 3, 26>();
        fmadd_ps::<2, 18, 27, 2>();
        fmadd_ps::<3, 19, 27, 3>();
        broadcast_ps_bits(args.scale_bits, 25);
        fmul_ps::<2, 2, 25>();
        fmul_ps::<3, 3, 25>();
        store_ps(2, unit.output);
        store_ps(3, unit.output + HIGH_HALF);
        cache_writeback(unit.output, LINE);

        // S = decay S_0 + (d rk) k^T.
        fmul_ps::<18, 18, 20>();
        fmul_ps::<19, 19, 20>();
        for column in 0..args.head_length as usize {
            let address = unit.state + column * LINE;
            broadcast_load_ps::<8>(unit.key + column * 4);
            fmul_ps::<10, 18, 8>();
            fmul_ps::<11, 19, 8>();
            if !first {
                load_ps(12, address);
                load_ps(13, address + HIGH_HALF);
                fmadd_ps::<10, 12, 23, 10>();
                fmadd_ps::<11, 13, 23, 11>();
            }
            store_ps(10, address);
            store_ps(11, address + HIGH_HALF);
        }
        cache_writeback(unit.state, state_bytes);
    }
}

/// Zeroes f0..f7, the accumulators of [`key_query_scalars`] and
/// [`state_products`].
///
/// # Safety
/// f0..f7 may hold no live value.
#[inline(always)]
unsafe fn zero_accumulators() {
    // SAFETY: per the caller.
    unsafe {
        broadcast_ps_bits(0, 0);
        broadcast_ps_bits(0, 1);
        broadcast_ps_bits(0, 2);
        broadcast_ps_bits(0, 3);
        broadcast_ps_bits(0, 4);
        broadcast_ps_bits(0, 5);
        broadcast_ps_bits(0, 6);
        broadcast_ps_bits(0, 7);
    }
}

/// Forms, in every lane, the reciprocal norms of the key and the query of
/// `unit` in f20 and f21, and the product of the two in f22.
///
/// Registers: f0..f5 sums; f6..f9 key and query; f10 temporary; f12..f16
/// as [`reciprocal_norm`].
///
/// # Safety
/// The query and key must be current in this hart's caches; f0..f22 may
/// hold no live value.
#[inline(always)]
unsafe fn key_query_scalars(args: &DeltaRuleArgs, unit: &Unit, line_buffer: &mut LineBuffer) {
    // SAFETY: per the caller; the code between the PS instructions uses no
    // floating point.
    unsafe {
        zero_accumulators();
        for line in 0..args.head_length as usize / 16 {
            let (key, query) = (unit.key + line * LINE, unit.query + line * LINE);
            load_ps(6, key);
            load_ps(7, key + HIGH_HALF);
            load_ps(8, query);
            load_ps(9, query + HIGH_HALF);
            fmadd_ps::<0, 6, 6, 0>();
            fmadd_ps::<1, 7, 7, 1>();
            fmadd_ps::<2, 8, 8, 2>();
            fmadd_ps::<3, 9, 9, 3>();
            fmadd_ps::<4, 6, 8, 4>();
            fmadd_ps::<5, 7, 9, 5>();
        }
        fadd_ps::<0, 0, 1>();
        fadd_ps::<2, 2, 3>();
        fadd_ps::<4, 4, 5>();
        reduce_lanes_ps::<12, 0, 10, true>(line_buffer);
        reciprocal_norm::<20>(args.epsilon_bits);
        reduce_lanes_ps::<12, 2, 10, true>(line_buffer);
        reciprocal_norm::<21>(args.epsilon_bits);
        reduce_lanes_ps::<22, 4, 10, true>(line_buffer);
    }
}

/// `f{DEST} = (f12 + epsilon)^(-1/2)` in each lane, by a power of two
/// refined with one Newton step.
///
/// Registers: f12 the sum of squares, overwritten; f13..f16 constants and
/// temporaries.
///
/// # Safety
/// `f{DEST}` must be distinct from f12..f16 and, as f13..f16, hold no live
/// value.
#[inline(always)]
unsafe fn reciprocal_norm<const DEST: u8>(epsilon_bits: u32) {
    // SAFETY: per the caller.
    unsafe {
        broadcast_ps_bits(epsilon_bits, 13);
        fadd_ps::<12, 12, 13>();
        copy_ps::<14, 12>();
        flog_ps(14);
        broadcast_ps_bits(NEGATIVE_HALF_BITS, 15);
        fmul_ps::<14, 14, 15>();
        fexp_ps(14);
        broadcast_ps_bits(THREE_HALVES_BITS, 16);
        fmul_ps::<13, 14, 14>();
        fmul_ps::<13, 13, 12>();
        fmadd_ps::<13, 13, 15, 16>();
        fmul_ps::<DEST, 14, 13>();
    }
}

/// Forms, in every lane, the decay `exp(decay_rate softplus(alpha +
/// decay_offset))` of the head of `unit` in f23 and its update rate
/// `sigmoid(beta)` in f24; the module documentation derives the softplus.
///
/// Registers: f0..f9 temporaries; f10, f11 one and `-log2 e`.
///
/// # Safety
/// The lines of alpha and beta must be current in this hart's caches;
/// f0..f11, f23 and f24 may hold no live value.
#[inline(always)]
unsafe fn gate_scalars(unit: &Unit) {
    // SAFETY: per the caller.
    unsafe {
        broadcast_ps_bits(ONE_BITS, 10);
        broadcast_ps_bits(NEGATIVE_LOG2_E_BITS, 11);

        // f0 = y; f2 = |y|; f3 = max(y, 0).
        broadcast_load_ps::<0>(unit.alpha);
        broadcast_load_ps::<1>(unit.decay_offset);
        fadd_ps::<0, 0, 1>();
        broadcast_ps_bits(0, 9);
        fsub_ps::<1, 9, 0>();
        fmax_ps::<2, 0, 1>();
        fmax_ps::<3, 0, 9>();

        // f4 = u = e^-|y|; f5 = w = 1 + u.
        fmul_ps::<4, 2, 11>();
        fexp_ps(4);
        fadd_ps::<5, 4, 10>();

        // f6 = ln(w) u / (w - 1), NaN when w = 1; f8 = ln(1 + u).
        copy_ps::<6, 5>();
        flog_ps(6);
        broadcast_ps_bits(LN_2_BITS, 7);
        fmul_ps::<6, 6, 7>();
        fsub_ps::<7, 5, 10>();
        frcp_ps(7);
        fmul_ps::<6, 6, 4>();
        fmul_ps::<6, 6, 7>();
        fmin_ps::<8, 6, 4>();

        // f23 = 2^(decay_rate softplus(y) log2 e).
        fadd_ps::<3, 3, 8>();
        broadcast_load_ps::<1>(unit.decay_rate);
        fmul_ps::<3, 3, 1>();
        broadcast_ps_bits(LOG2_E_BITS, 2);
        fmul_ps::<23, 3, 2>();
        fexp_ps(23);

        // f24 = 1 / (1 + 2^(-beta log2 e)).
        broadcast_load_ps::<24>(unit.beta);
        fmul_ps::<24, 24, 11>();
        fexp_ps(24);
        fadd_ps::<24, 24, 10>();
        frcp_ps(24);
    }
}

/// Adds the products of the 16 state rows of `unit` with the key to f0, f1
/// and with the query to f2, f3, two columns at a time with separate
/// accumulators.
///
/// Registers: f4..f7 the accumulators of the odd columns, zero on entry;
/// f8..f15 elements and columns.
///
/// # Safety
/// The state rows must be current in memory and valid in this hart's
/// caches, and lie within the range of `prefetch`; f8..f15 may hold no live
/// value.
#[inline(always)]
unsafe fn state_products(args: &DeltaRuleArgs, unit: &Unit, prefetch: &mut RollingPrefetch) {
    // SAFETY: per the caller; `head_length` is a multiple of 16, so that the
    // columns are taken in whole pairs. The code between the PS instructions
    // uses no floating point.
    unsafe {
        for column in (0..args.head_length as usize).step_by(2) {
            let even = unit.state + column * LINE;
            let odd = even + LINE;
            if column.is_multiple_of(PREFETCH_COLUMNS) {
                prefetch.advance(even);
            }
            broadcast_load_ps::<8>(unit.key + column * 4);
            broadcast_load_ps::<9>(unit.query + column * 4);
            broadcast_load_ps::<12>(unit.key + column * 4 + 4);
            broadcast_load_ps::<13>(unit.query + column * 4 + 4);
            load_ps(10, even);
            load_ps(11, even + HIGH_HALF);
            load_ps(14, odd);
            load_ps(15, odd + HIGH_HALF);
            fmadd_ps::<0, 10, 8, 0>();
            fmadd_ps::<1, 11, 8, 1>();
            fmadd_ps::<2, 10, 9, 2>();
            fmadd_ps::<3, 11, 9, 3>();
            fmadd_ps::<4, 14, 12, 4>();
            fmadd_ps::<5, 15, 12, 5>();
            fmadd_ps::<6, 14, 13, 6>();
            fmadd_ps::<7, 15, 13, 7>();
        }
        fadd_ps::<0, 0, 4>();
        fadd_ps::<1, 1, 5>();
        fadd_ps::<2, 2, 6>();
        fadd_ps::<3, 3, 7>();
    }
}
