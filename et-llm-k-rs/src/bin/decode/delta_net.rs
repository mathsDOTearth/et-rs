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
//!
//! An update of the state consists of the 16 elements of the update vector of
//! the group, the decay and the key. It is applied either as it is formed or, in
//! a later evaluation, from the record of a provisional token ([`Record`]). The
//! pass that applies it reads one copy of the unit and
//! writes the same or another, so that provisional updates leave the state in
//! memory unchanged.

use et_kernel::cache::{cache_invalidate, cache_writeback};
use et_kernel::simd::{
    broadcast_ps_bits, fadd_ps, fexp_ps, flog_ps, fmadd_ps, fmax_ps, fmin_ps, fmul_ps, frcp_ps,
    fsub_ps, load_ps, store_ps,
};
use et_llm::abi::{
    DECODE_BLOCK, DeltaRuleArgs, ShortConvolutionArgs, convolution_ring_row_offset,
    delta_rule_record_bytes, delta_rule_record_decay_offset, delta_rule_record_key_offset,
    delta_rule_state_index,
};

use crate::elementwise::{
    NEGATIVE_HALF_BITS, NEGATIVE_LOG2_E_BITS, ONE_BITS, THREE_HALVES_BITS, sigmoid_line,
};
use crate::isa::{LineBuffer, broadcast_load_ps, copy_ps, reduce_lanes_ps};
use crate::prefetch::RollingPrefetch;
use crate::{
    HIGH_HALF, LINE, STATUS_BAD_ARGUMENTS, Worker, line_aligned, line_strides, whole_lines,
};

/// Bit pattern of the f32 nearest `log2(e)`.
const LOG2_E_BITS: u32 = core::f32::consts::LOG2_E.to_bits();
/// Bit pattern of the f32 nearest `ln(2)`.
const LN_2_BITS: u32 = core::f32::consts::LN_2.to_bits();

/// Columns of the state between two advances of its prefetch.
const PREFETCH_COLUMNS: usize = 16;

/// `DECODE_OPERATOR_SHORT_CONVOLUTION`: one output line at a time over all
/// the tokens, dealt to the workers in turn.
///
/// Registers: f0, f1 the convolution; f2, f3 projections; f4, f5 weights,
/// then the sigmoid; f8, f9 as [`sigmoid_line`].
pub fn short_convolution(args: &ShortConvolutionArgs, worker: Worker) -> i64 {
    let valid = whole_lines(args.channels)
        && whole_lines(args.stride)
        && args.stride >= args.channels
        && args.kernel_length != 0
        && args.tokens != 0
        && args.ring_rows >= args.kernel_length
        && args.ring_rows - args.kernel_length >= args.tokens - 1
        && line_aligned(args.projections)
        && line_aligned(args.weights)
        && line_aligned(args.output);
    if !valid {
        return STATUS_BAD_ARGUMENTS;
    }
    let weight_row_bytes = args.channels as usize * 4;
    let lines = args.channels as usize / 16;
    for item in worker.items(args.tokens as usize * lines) {
        let (token, line) = (item / lines, item % lines);
        let token_position = args.position + token as u32;
        // Taps that apply to tokens before the first of the sequence.
        let absent = (args.kernel_length - 1).saturating_sub(token_position);
        let offset = line * LINE;
        let output = args.output as usize + item * LINE;
        // SAFETY: the launcher validated the ring for `ring_rows` rows of
        // `stride` elements, the weights for `kernel_length` rows of
        // `channels` and the output for `channels` of every token, mutually disjoint; the
        // output line belongs to this worker alone.
        unsafe {
            broadcast_ps_bits(0, 0);
            broadcast_ps_bits(0, 1);
            for tap in absent..args.kernel_length {
                let position = token_position - (args.kernel_length - 1 - tap);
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

/// Addresses of the operands of one unit of the delta rule, a group of 16
/// rows of one value head, for one token.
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
    /// The operands of unit `index` of `args` for token `token`.
    fn new(args: &DeltaRuleArgs, index: usize, token: usize) -> Self {
        let head_length = args.head_length as usize;
        let groups = head_length / DECODE_BLOCK as usize;
        let value_head = index / groups;
        let row = (index % groups) * DECODE_BLOCK as usize;
        let key_heads = args.key_heads as usize;
        let key_head = value_head % key_heads;
        let head_bytes = head_length * 4;
        let value_heads = args.value_heads as usize;
        let qkv = args.qkv as usize + token * (2 * key_heads + value_heads) * head_bytes;
        let gate = token * args.gate_stride_bytes as usize + value_head * 4;
        let state = delta_rule_state_index(value_head as u32, row as u32, 0, args.head_length);
        Self {
            query: qkv + key_head * head_bytes,
            key: qkv + (key_heads + key_head) * head_bytes,
            value: qkv + (2 * key_heads + value_head) * head_bytes + row * 4,
            alpha: args.alpha as usize + gate,
            beta: args.beta as usize + gate,
            decay_rate: args.decay_rate as usize + value_head * 4,
            decay_offset: args.decay_offset as usize + value_head * 4,
            state: args.state as usize + state as usize * 4,
            output: args.output as usize
                + (token * value_heads + value_head) * head_bytes
                + row * 4,
        }
    }

    /// Invalidates the lines of the inputs that vary from token to token.
    ///
    /// # Safety
    /// The addresses must be valid for the shape of `args`, and hold no data
    /// written by this hart and not yet written back.
    unsafe fn invalidate_inputs(&self, args: &DeltaRuleArgs) {
        let head_bytes = args.head_length as usize * 4;
        // SAFETY: per the caller.
        unsafe {
            cache_invalidate(self.query, head_bytes);
            cache_invalidate(self.key, head_bytes);
            cache_invalidate(self.value, LINE);
            cache_invalidate(self.alpha & !(LINE - 1), LINE);
            cache_invalidate(self.beta & !(LINE - 1), LINE);
        }
    }
}

/// `DECODE_OPERATOR_DELTA_RULE`: one unit of 16 state rows at a time, for all
/// the tokens, dealt to the workers in the order of [`Worker::spread_items`],
/// so that the reads of the state are spread over the L2 caches.
///
/// The workers of one head each form its scalars from the whole query and
/// key: they perform identical operations in an identical order, so that
/// they obtain identical scalars and none waits for another.
pub fn delta_rule(args: &DeltaRuleArgs, worker: Worker) -> i64 {
    let valid = whole_lines(args.head_length)
        && args.key_heads != 0
        && args.value_heads != 0
        && args.value_heads.is_multiple_of(args.key_heads)
        && valid_deferral(args)
        && line_strides(&[args.gate_stride_bytes])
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
    let mut line_buffer = LineBuffer::new();
    let scratch = args.workspace as usize + worker.index * args.head_length as usize * LINE;
    for index in worker.spread_items(units) {
        // SAFETY: the launcher validated every buffer for the shape of
        // `args`, with the state, the output, the records and the workspace
        // disjoint from one another and from the inputs; the state rows, the
        // output lines and the record lines of the unit, and its part of the
        // workspace, belong to this worker alone.
        unsafe { delta_rule_unit(args, index, scratch, &mut line_buffer) };
    }
    0
}

/// Whether the records, the workspace and the counts of the pending and of the
/// evaluated tokens of `args` are consistent.
fn valid_deferral(args: &DeltaRuleArgs) -> bool {
    if args.records == 0 {
        return args.tokens != 0 && args.pending == 0 && args.settled == 0;
    }
    line_aligned(args.records)
        && line_aligned(args.workspace)
        && args.settled <= args.pending
        && args.pending <= args.position
        && (args.tokens != 0 || args.settled != 0)
        && args.record_rows >= args.pending
        && args.record_rows - args.pending >= args.tokens
}

/// Addresses of the parts of the record of one token that one unit reads or
/// writes.
struct Record {
    /// The 16 elements of the update vector of the rows of the unit.
    update: usize,
    /// The key of the head, `head_length` elements.
    key: usize,
    /// The line of the decay of the head.
    decay: usize,
    /// Whether the unit writes the decay of its head: the first of the head.
    writes_decay: bool,
    /// Whether the unit writes the key: the first of the first value head that
    /// has it.
    writes_key: bool,
}

impl Record {
    /// The parts of unit `index` of `args` in the record of the token at
    /// `position`.
    fn new(args: &DeltaRuleArgs, index: usize, position: u32) -> Self {
        let (key_heads, value_heads, head_length) =
            (args.key_heads, args.value_heads, args.head_length);
        let groups = (head_length / DECODE_BLOCK) as usize;
        let value_head = index / groups;
        let key_head = value_head % key_heads as usize;
        let record = args.records as usize
            + (position % args.record_rows) as usize
                * delta_rule_record_bytes(key_heads, value_heads, head_length) as usize;
        let keys = delta_rule_record_key_offset(value_heads, head_length) as usize;
        let decays = delta_rule_record_decay_offset(key_heads, value_heads, head_length) as usize;
        let first = index.is_multiple_of(groups);
        Self {
            update: record + index * LINE,
            key: record + keys + key_head * head_length as usize * 4,
            decay: record + decays + value_head * LINE,
            writes_decay: first,
            writes_key: first && value_head < key_heads as usize,
        }
    }

    /// Loads the update vector to f18, f19 and the decay to f23, and makes the
    /// key current in the caches of this hart.
    ///
    /// # Safety
    /// The record must be valid for `head_length`, and written in an earlier
    /// phase; f18, f19 and f23 may hold no live value.
    #[inline(always)]
    unsafe fn load(&self, head_length: u32) {
        // SAFETY: per the caller.
        unsafe {
            cache_invalidate(self.update, LINE);
            cache_invalidate(self.decay, LINE);
            cache_invalidate(self.key, head_length as usize * 4);
            load_ps(18, self.update);
            load_ps(19, self.update + HIGH_HALF);
            load_ps(23, self.decay);
        }
    }

    /// Stores the update vector in f18, f19 and, where this unit is to write
    /// them, the decay in f23 and the key at `key`.
    ///
    /// Registers: f25, f26 temporaries.
    ///
    /// # Safety
    /// The record must be valid for `head_length` and its lines written by no
    /// other hart; the key must be current in the caches of this hart; f25 and
    /// f26 may hold no live value.
    #[inline(always)]
    unsafe fn store(&self, key: usize, head_length: u32) {
        // SAFETY: per the caller.
        unsafe {
            store_ps(18, self.update);
            store_ps(19, self.update + HIGH_HALF);
            cache_writeback(self.update, LINE);
            if self.writes_decay {
                store_ps(23, self.decay);
                store_ps(23, self.decay + HIGH_HALF);
                cache_writeback(self.decay, LINE);
            }
            if self.writes_key {
                let key_bytes = head_length as usize * 4;
                for offset in (0..key_bytes).step_by(LINE) {
                    load_ps(25, key + offset);
                    load_ps(26, key + offset + HIGH_HALF);
                    store_ps(25, self.key + offset);
                    store_ps(26, self.key + offset + HIGH_HALF);
                }
                cache_writeback(self.key, key_bytes);
            }
        }
    }
}

/// Evaluates unit `index` of the delta rule: applies its pending updates, and
/// for every token in order forms the scalars of its head, the products of its
/// 16 state rows with the key and the query, the output, and the updated state
/// or its record.
///
/// The products of a token are formed by the pass that writes the state it
/// applies to ([`update_state`]), and those of a first token without pending
/// updates by a pass over the state ([`state_products`]). The former are
/// spilled whilst the scalars of the token, which use the same registers, are
/// formed.
///
/// `scratch` is the copy of the unit to which provisional updates are applied.
///
/// Registers held across the stages: f20, f21 the reciprocal norms of the
/// key and the query; f22 the unnormalised product of key and query; f23
/// the decay; f24 the update rate; f18, f19 the update of the 16 rows. The
/// stages use f0..f17 and f25..f27.
///
/// # Safety
/// The buffers of `args` must be valid for its shape and `index` be a unit of
/// it, whose state rows, output lines and record lines belong to this hart
/// alone, as the `64 head_length` bytes at `scratch` where there are records;
/// no FP register may hold a live value.
unsafe fn delta_rule_unit(
    args: &DeltaRuleArgs,
    index: usize,
    scratch: usize,
    line_buffer: &mut LineBuffer,
) {
    let state_bytes = args.head_length as usize * LINE;
    let tokens = args.tokens as usize;
    let deferred = args.records != 0;
    let first_position = args.position - args.pending;
    let mut unit = Unit::new(args, index, 0);
    let state = unit.state;
    // SAFETY: per the caller. The code between the PS instructions uses no
    // floating point.
    unsafe {
        if tokens != 0 {
            unit.invalidate_inputs(args);
        }
        // The copy of the unit that holds its latest state; none before the
        // first token of a sequence, whose state is zero.
        let mut current = None;
        let mut prefetch = RollingPrefetch::disabled();
        if first_position != 0 {
            cache_invalidate(state, state_bytes);
            prefetch = RollingPrefetch::start(
                state,
                state + state_bytes,
                args.prefetch_lead_bytes as usize,
            );
            current = Some(state);
        }

        // Without tokens there is no use for a provisional state.
        let applied = if tokens == 0 {
            args.settled
        } else {
            args.pending
        };
        for update in 0..applied {
            let record = Record::new(args, index, first_position + update);
            record.load(args.head_length);
            let target = if update < args.settled {
                state
            } else {
                scratch
            };
            let next = (update + 1 == args.pending && tokens != 0).then_some(&unit);
            let copies = Copies {
                source: current,
                target,
            };
            update_state(args, record.key, &copies, next, &mut prefetch);
            current = Some(target);
            prefetch = RollingPrefetch::disabled();
        }
        if tokens == 0 {
            cache_writeback(state, state_bytes);
            return;
        }

        let mut products = [const { LineBuffer::new() }; 2];
        if args.pending == 0 {
            key_query_scalars(args, &unit, line_buffer);
            gate_scalars(&unit);
            // f0, f1 = S_0 k; f2, f3 = S_0 q, unnormalised.
            zero_accumulators();
            if current.is_some() {
                state_products(args, &unit, &mut prefetch);
                prefetch = RollingPrefetch::disabled();
            }
        } else {
            scalars_beside_products(args, &unit, &mut products, line_buffer);
        }

        for token in 0..tokens {
            token_output(args, &unit);
            if deferred {
                Record::new(args, index, args.position + token as u32)
                    .store(unit.key, args.head_length);
            }
            let last = token + 1 == tokens;
            if last && deferred {
                break;
            }
            let copies = Copies {
                source: current,
                target: if deferred { scratch } else { state },
            };
            current = Some(copies.target);
            if last {
                update_state(args, unit.key, &copies, None, &mut prefetch);
                break;
            }
            let next = Unit::new(args, index, token + 1);
            next.invalidate_inputs(args);
            update_state(args, unit.key, &copies, Some(&next), &mut prefetch);
            scalars_beside_products(args, &next, &mut products, line_buffer);
            unit = next;
        }
        if !deferred || args.settled != 0 {
            cache_writeback(state, state_bytes);
        }
    }
}

/// Forms the scalars of `unit` ([`key_query_scalars`], [`gate_scalars`]) whilst
/// the products of the state in f0..f3 are held in `products`.
///
/// # Safety
/// As for the two functions, f0..f3 excepted.
#[inline(always)]
unsafe fn scalars_beside_products(
    args: &DeltaRuleArgs,
    unit: &Unit,
    products: &mut [LineBuffer; 2],
    line_buffer: &mut LineBuffer,
) {
    let [key_products, query_products] = products.each_mut().map(|line| line.address());
    // SAFETY: per the caller; the lines are private to this hart.
    unsafe {
        store_ps(0, key_products);
        store_ps(1, key_products + HIGH_HALF);
        store_ps(2, query_products);
        store_ps(3, query_products + HIGH_HALF);
        key_query_scalars(args, unit, line_buffer);
        gate_scalars(unit);
        load_ps(0, key_products);
        load_ps(1, key_products + HIGH_HALF);
        load_ps(2, query_products);
        load_ps(3, query_products + HIGH_HALF);
    }
}

/// The copies of the 16 state rows of a unit between which an update passes.
struct Copies {
    /// The rows before the update; `None` where they are zero.
    source: Option<usize>,
    /// The rows after it; may equal `source`.
    target: usize,
}

/// Writes the 16 outputs of `unit` from the products of the state with the
/// key in f0, f1 and with the query in f2, f3, and leaves in f18, f19 the
/// update of the 16 rows, to be multiplied by the elements of the key.
///
/// Registers: f20..f24 as [`delta_rule_unit`]; f0..f3, f16, f17 and f25..f27
/// temporaries.
///
/// # Safety
/// The value of `unit` must be current in this hart's caches and its output
/// line belong to this hart alone; f16..f19 and f25..f27 may hold no live
/// value.
#[inline(always)]
unsafe fn token_output(args: &DeltaRuleArgs, unit: &Unit) {
    // SAFETY: per the caller.
    unsafe {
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

        // f18, f19 = d rk.
        fmul_ps::<18, 18, 20>();
        fmul_ps::<19, 19, 20>();
    }
}

/// Writes the state `decay S_0 + (d rk) k^T` to the target of `copies`, with
/// `S_0` its source and `k` the vector at `key`, and with a token `next` leaves
/// the products of the state written with its key in f0, f1 and with its query
/// in f2, f3, as [`state_products`] would: the columns are taken two at a time,
/// with separate accumulators, in the same order.
///
/// Registers: f0..f7 accumulators; f8, f9 elements of the key; f10..f13 the
/// columns written; f14..f17 the columns read, then elements of the next key
/// and query; f18, f19, f23 as [`delta_rule_unit`].
///
/// # Safety
/// The source must be current in this hart's caches or in memory with no stale
/// line in them, the target belong to this hart alone, and `prefetch` be of
/// the state; the keys, and the query of `next`, must be current in the caches;
/// f0..f17 may hold no live value.
#[inline(always)]
unsafe fn update_state(
    args: &DeltaRuleArgs,
    key: usize,
    copies: &Copies,
    next: Option<&Unit>,
    prefetch: &mut RollingPrefetch,
) {
    // SAFETY: per the caller; `head_length` is a multiple of 16, so that the
    // columns are taken in whole pairs. The code between the PS instructions
    // uses no floating point.
    unsafe {
        zero_accumulators();
        for column in (0..args.head_length as usize).step_by(2) {
            let even = copies.target + column * LINE;
            let odd = even + LINE;
            broadcast_load_ps::<8>(key + column * 4);
            broadcast_load_ps::<9>(key + column * 4 + 4);
            fmul_ps::<10, 18, 8>();
            fmul_ps::<11, 19, 8>();
            fmul_ps::<12, 18, 9>();
            fmul_ps::<13, 19, 9>();
            if let Some(source) = copies.source {
                let even = source + column * LINE;
                let odd = even + LINE;
                if column.is_multiple_of(PREFETCH_COLUMNS) {
                    prefetch.advance(even);
                }
                load_ps(14, even);
                load_ps(15, even + HIGH_HALF);
                load_ps(16, odd);
                load_ps(17, odd + HIGH_HALF);
                fmadd_ps::<10, 14, 23, 10>();
                fmadd_ps::<11, 15, 23, 11>();
                fmadd_ps::<12, 16, 23, 12>();
                fmadd_ps::<13, 17, 23, 13>();
            }
            store_ps(10, even);
            store_ps(11, even + HIGH_HALF);
            store_ps(12, odd);
            store_ps(13, odd + HIGH_HALF);
            if let Some(next) = next {
                broadcast_load_ps::<14>(next.key + column * 4);
                broadcast_load_ps::<15>(next.query + column * 4);
                broadcast_load_ps::<16>(next.key + column * 4 + 4);
                broadcast_load_ps::<17>(next.query + column * 4 + 4);
                fmadd_ps::<0, 10, 14, 0>();
                fmadd_ps::<1, 11, 14, 1>();
                fmadd_ps::<2, 10, 15, 2>();
                fmadd_ps::<3, 11, 15, 3>();
                fmadd_ps::<4, 12, 16, 4>();
                fmadd_ps::<5, 13, 16, 5>();
                fmadd_ps::<6, 12, 17, 6>();
                fmadd_ps::<7, 13, 17, 7>();
            }
        }
        if next.is_some() {
            sum_accumulators();
        }
    }
}

/// Zeroes f0..f7, the accumulators of [`key_query_scalars`] and
/// [`state_products`] and [`update_state`].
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

/// Adds the accumulators of the odd columns, f4..f7, to those of the even
/// columns, f0..f3.
///
/// # Safety
/// f0..f7 must hold the accumulators.
#[inline(always)]
unsafe fn sum_accumulators() {
    // SAFETY: per the caller.
    unsafe {
        fadd_ps::<0, 0, 4>();
        fadd_ps::<1, 1, 5>();
        fadd_ps::<2, 2, 6>();
        fadd_ps::<3, 3, 7>();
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
        sum_accumulators();
    }
}
