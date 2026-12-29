//! f16 conversion and the matrix-vector products: f16, Q8_0, Q4_K and Q6_K
//! weights, the partial sums of the last two being those of [`crate::kquant`].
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
//!
//! # Q8_0 matrix-vector product
//!
//! The weights of row group `g` are a stream of `cols / 32` blocks of 544
//! bytes (see `et_llm::abi`). For each block the kernel converts the scale
//! block to the scales of rows `16 g .. 16 g + 8` (f30) and `16 g + 8 .. 16 g
//! + 16` (f31) as the f16 product converts a column; then, for each of its
//! eight groups of four columns `c + j`, `j = 0..3`,
//!
//! ```text
//! lo, hi = FLQ2 64 bytes                    byte j of lane i: q of column c + j
//! x_j    = FBC.PS input[c + j]
//! t      = (w << (24 - 8 j)) >> 24          FSLLI.PI, FSRAI.PI: signed q
//! t      = f32(t) scale                     FCVT.PS.PW, FMUL.PS: exact
//! acc_j += t x_j                            FMADD.PS
//! ```
//!
//! for the low and the high rows alike. The accumulators and their sum are
//! those of the f16 product; the partial sums are then multiplied by
//! `2^-Q8_0_SCALE_EXPONENT_BIAS`, which is exact.
//!
//! The loads are software-pipelined, one group of four columns ahead: the
//! weights and inputs of each group are loaded into one of two register
//! banks while the arithmetic of the preceding group, in the other bank,
//! executes, so that a miss overlaps that arithmetic. The last group of a
//! block loads the scale block and first group of the following block; that
//! of the last block of a split reloads its own block, whose lines are
//! resident, rather than read beyond the split.
//!
//! Registers: accumulators f0..f7 as above; bank A, weights f8 (rows `16 g +
//! i`) and f9 (rows `16 g + 8 + i`) and broadcast inputs f10..f13; bank B,
//! weights f22, f23 and inputs f24..f27; temporaries `f(14 + 2 j)` (low) and
//! `f(15 + 2 j)` (high); the scale block as loaded, f28; the scales, f30 and
//! f31.
//!
//! # Column splits
//!
//! When the arguments divide the columns into more than one split (see
//! `et_llm::abi::MatvecArgs`), the first `W = whole_groups` items are row
//! groups `0 .. W` over every column, and item `i >= W` is row group `W +
//! (i - W) / splits` over split `(i - W) % splits`, for every weight
//! format. The worker of a split `s > 0` publishes its partial sums, f0
//! and f1, to the workspace slot of the group (indexed from the first
//! split group), writes the slot back to L3 and then raises the slot's
//! flag (the launch epoch, written in L3). The sums are combined in two
//! levels: the worker of a split that is a nonzero multiple of
//! `MATVEC_COMBINE_FAN_IN` first adds the partial sums of the splits up to
//! the next multiple to its own, and the worker of split 0 those of the
//! splits below the first multiple and then the totals of the multiples. To
//! add a slot, a worker polls its flag in L3, invalidates the slot and loads
//! it. The worker of split 0 finally adds the addend and writes the output
//! line. A worker completes its items in the order of [`Stage`], each of
//! which awaits only items of earlier stages, so no wait is circular.
//! Between polls the worker pauses (see [`polling`](crate::polling)). A flag
//! not seen within the timeout leaves the output line NaN and the launch
//! returns `STATUS_COMBINE_TIMEOUT`.
//!
//! # Claimed chunks
//!
//! With a pool (`et_llm::abi::MatvecArgs`, "Pool") the last columns of every
//! split are chunks that no worker is dealt. A worker that has evaluated the
//! dealt columns of its item claims chunks from the counter of its own shire
//! and then from those of `COUNTERS_VISITED - 1` further ones, evaluates each
//! and publishes its partial sums; only then does it combine or await
//! others. Every chunk is claimed: the workers of a shire leave its counter
//! only once it is exhausted. The parts are combined in the two levels of the
//! column splits.
//!
//! # Joined products
//!
//! A product of a program whose addend is the output of the product joined
//! before it awaits, for each output line, the flag that the other product
//! raises once it has written that line back (`et_llm::abi::ProgramArgs`).
//! The addend is the last term of the sum, so that the wait falls after all
//! other work on the line, and the result is that of separate phases.
//!
//! # Routed products
//!
//! `DECODE_OPERATOR_ROUTED_MATVEC` is a product whose matrix is composed of
//! matrices of an array, those of the experts that a routing record names,
//! stacked by rows or side by side by columns (see
//! `et_llm::abi::RoutedMatvecArgs`). Every item lies within one of them, so
//! the composition changes only the address at which the weights of an item
//! begin ([`Weights::Routed`]); the items, the partial sums and their
//! combination are those of any other product. The routing record is read
//! once by each worker, before its first item.
//!
//! # Prefetch
//!
//! With a nonzero `prefetch_lead_bytes`, a
//! [`RollingPrefetch`] accompanies
//! the loads of each item: before each block of columns (Q4_K chunk, Q6_K
//! quarter) it issues the PrefetchVA to L2, of up to 16 lines each, that
//! bring the requested lines to at least the lead beyond the start of the
//! block, and at the start of the item those of the first lead. The stream probe measured
//! a single stream at about twice the rate of the unprefetched loop with a
//! lead of 1 KB, and a lead of the whole item, prefetched at its start,
//! slower than a rolling one. The hart never waits for a prefetch: the
//! prefetched data are read-only weights, and a prefetch still in flight
//! at the end of the launch moves unchanged data.
//!
//! In a program the first weights of a product may also be requested during
//! the phases that precede it ([`prefetch_matvec`],
//! [`prefetch_routed_matvec`]; see [`crate::program`]).

use core::ptr::read_volatile;

use et_kernel::cache::{
    CacheDest, cache_invalidate, cache_invalidate_to, cache_writeback, cache_writeback_to,
};
use et_kernel::simd::{broadcast_ps_bits, fadd_ps, fmul_ps, load_ps, store_ps};
use et_kernel::timestamp;
use et_llm::abi::{
    ConvertF16Args, DECODE_OPERATOR_MATVEC_F16, DECODE_OPERATOR_MATVEC_Q4_K,
    DECODE_OPERATOR_MATVEC_Q6_K, DECODE_OPERATOR_MATVEC_Q8_0, MATVEC_AWAITS_LINE_FLAGS,
    MATVEC_COMBINE_FAN_IN, MATVEC_POOL_COUNTER_OFFSET, MATVEC_RAISES_LINE_FLAGS, MATVEC_SLOT_BYTES,
    MATVEC_SPREADS_ITEMS, MatvecArgs, Q4_K_BLOCK_COLUMNS, Q4_K_GROUP_BLOCK_BYTES,
    Q6_K_BLOCK_COLUMNS, Q6_K_GROUP_BLOCK_BYTES, Q8_0_BLOCK_COLUMNS, Q8_0_GROUP_BLOCK_BYTES,
    Q8_0_SCALE_EXPONENT_BIAS, ROUTING_SLOTS, RoutedMatvecArgs, matvec_partial_offset, matvec_pool,
    matvec_splits, routed_matvec_slots,
};

use crate::claims::claim;
use crate::isa::{convert_f16_ps, fp_asm, replicate_high_pi, replicate_low_pi};
use crate::kquant::{q4_k_partial_sums, q6_k_partial_sums};
use crate::polling::{pause_before_next_poll, raise_flag};
use crate::prefetch::RollingPrefetch;
use crate::{
    HIGH_HALF, LINE, STATUS_BAD_ARGUMENTS, STATUS_COMBINE_TIMEOUT, Worker, line_aligned,
    whole_lines,
};

/// Columns of one inner block.
pub(crate) const COLUMNS_PER_BLOCK: usize = 4;
/// Bytes of the weights of one column of a row group.
pub(crate) const COLUMN_BYTES: usize = 32;
/// Bit pattern of an f32 quiet NaN.
const QUIET_NAN_BITS: u32 = 0x7FC0_0000;
/// Bit pattern of the f32 `2^-Q8_0_SCALE_EXPONENT_BIAS`, which removes the
/// bias of the Q8_0 scales from a partial sum.
pub(crate) const Q8_0_UNBIAS_BITS: u32 = (127 - Q8_0_SCALE_EXPONENT_BIAS) << 23;
/// Bytes of the weights of one group of four columns of a Q8_0 block: the
/// low and the high rows.
const Q8_0_COLUMNS_BYTES: usize = 64;
/// Bytes of the scale block at the start of a Q8_0 block.
pub(crate) const Q8_0_SCALE_BYTES: usize = 32;

/// Storage format of the weights of a matrix-vector product.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum WeightFormat {
    /// `DECODE_OPERATOR_MATVEC_F16`.
    F16,
    /// `DECODE_OPERATOR_MATVEC_Q8_0`.
    Q8_0,
    /// `DECODE_OPERATOR_MATVEC_Q4_K`.
    #[allow(non_camel_case_types)]
    Q4_K,
    /// `DECODE_OPERATOR_MATVEC_Q6_K`.
    #[allow(non_camel_case_types)]
    Q6_K,
}

impl WeightFormat {
    /// The format of the weights of operator code `operator`, if it is a
    /// matrix-vector product.
    pub(crate) fn of_operator(operator: u32) -> Option<Self> {
        match operator {
            DECODE_OPERATOR_MATVEC_F16 => Some(WeightFormat::F16),
            DECODE_OPERATOR_MATVEC_Q8_0 => Some(WeightFormat::Q8_0),
            DECODE_OPERATOR_MATVEC_Q4_K => Some(WeightFormat::Q4_K),
            DECODE_OPERATOR_MATVEC_Q6_K => Some(WeightFormat::Q6_K),
            _ => None,
        }
    }

    /// Granularity of the columns and of the column splits.
    pub(crate) fn columns_granularity(self) -> u32 {
        match self {
            WeightFormat::F16 => 16,
            WeightFormat::Q8_0 => Q8_0_BLOCK_COLUMNS,
            WeightFormat::Q4_K => Q4_K_BLOCK_COLUMNS,
            WeightFormat::Q6_K => Q6_K_BLOCK_COLUMNS,
        }
    }

    /// Byte offset of column `column` within the weights of row group
    /// `group` of a matrix of `cols` columns; `column` is a multiple of the
    /// granularity.
    pub(crate) fn weights_offset(self, group: usize, column: usize, cols: usize) -> usize {
        match self {
            WeightFormat::F16 => (group * cols + column) * COLUMN_BYTES,
            WeightFormat::Q8_0 => {
                let blocks = cols / Q8_0_BLOCK_COLUMNS as usize;
                (group * blocks + column / Q8_0_BLOCK_COLUMNS as usize)
                    * Q8_0_GROUP_BLOCK_BYTES as usize
            }
            WeightFormat::Q4_K => {
                let blocks = cols / Q4_K_BLOCK_COLUMNS as usize;
                (group * blocks + column / Q4_K_BLOCK_COLUMNS as usize)
                    * Q4_K_GROUP_BLOCK_BYTES as usize
            }
            WeightFormat::Q6_K => {
                let blocks = cols / Q6_K_BLOCK_COLUMNS as usize;
                (group * blocks + column / Q6_K_BLOCK_COLUMNS as usize)
                    * Q6_K_GROUP_BLOCK_BYTES as usize
            }
        }
    }
}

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

/// The matrix-vector product operators (f16, Q8_0, Q4_K and Q6_K weights):
/// `output = W input (+ addend)`, one item (a row group of 16 over every
/// column or over one column split) at a time, with weights in `format`.
pub fn matvec(args: &MatvecArgs, format: WeightFormat, worker: Worker) -> i64 {
    let weights = Weights::Matrix {
        cols: args.cols as usize,
    };
    compute(args, format, weights, worker)
}

/// `DECODE_OPERATOR_ROUTED_MATVEC`: as [`matvec`], for the matrix composed
/// of those that the routing record selects.
pub fn routed_matvec(args: &RoutedMatvecArgs, worker: Worker) -> i64 {
    match routed_weights(args) {
        Some((format, weights)) => compute(&args.product, format, weights, worker),
        None => STATUS_BAD_ARGUMENTS,
    }
}

/// Requests into L2 the first weights that `worker` reads in the product
/// `args`, at most `budget` bytes, in the order of its items; returns the
/// bytes of the budget that remain. Nothing is requested for arguments that
/// the product itself rejects.
pub fn prefetch_matvec(
    args: &MatvecArgs,
    format: WeightFormat,
    worker: Worker,
    budget: usize,
) -> usize {
    let weights = Weights::Matrix {
        cols: args.cols as usize,
    };
    match Product::new(args, format, weights, worker) {
        Some(product) => product.prefetch_first_weights(worker, budget),
        None => budget,
    }
}

/// As [`prefetch_matvec`], for a routed product whose routing record is
/// final.
pub fn prefetch_routed_matvec(args: &RoutedMatvecArgs, worker: Worker, budget: usize) -> usize {
    routed_weights(args)
        .and_then(|(format, weights)| Product::new(&args.product, format, weights, worker))
        .map_or(budget, |product| {
            product.prefetch_first_weights(worker, budget)
        })
}

/// The format and the placement of the weights of a routed product, whose
/// routing record is read; `None` for invalid arguments or indices.
fn routed_weights(args: &RoutedMatvecArgs) -> Option<(WeightFormat, Weights)> {
    let product = &args.product;
    let format = WeightFormat::of_operator(product.operator)?;
    let slots = routed_matvec_slots(
        product.rows,
        product.cols,
        args.matrix_rows,
        args.matrix_columns,
    ) as usize;
    let summed = product.cols != args.matrix_columns;
    let valid = slots != 0
        && whole_lines(args.matrix_rows)
        && args
            .matrix_columns
            .is_multiple_of(format.columns_granularity())
        && args.matrix_stride.is_multiple_of(LINE as u64)
        && line_aligned(args.routing)
        && (!summed
            || (product.whole_groups == 0
                && product.split_columns != 0
                && args.matrix_columns.is_multiple_of(product.split_columns)));
    if !valid {
        return None;
    }
    let mut experts = [0_u32; ROUTING_SLOTS];
    // SAFETY: the launcher validated the routing record, whose first line
    // holds the indices; no worker writes it during this operator.
    unsafe {
        cache_invalidate(args.routing as usize, LINE);
        for (slot, expert) in experts[..slots].iter_mut().enumerate() {
            *expert = read_volatile((args.routing as usize + 4 * slot) as *const u32);
        }
    }
    if experts[..slots]
        .iter()
        .any(|&expert| expert >= args.matrices)
    {
        return None;
    }
    let weights = Weights::Routed {
        experts,
        stride: args.matrix_stride as usize,
        groups: args.matrix_rows as usize / 16,
        cols: args.matrix_columns as usize,
    };
    Some((format, weights))
}

/// The items of `worker` of the product `args`, whose matrix is `weights` in
/// `format`.
fn compute(args: &MatvecArgs, format: WeightFormat, weights: Weights, worker: Worker) -> i64 {
    let Some(product) = Product::new(args, format, weights, worker) else {
        return STATUS_BAD_ARGUMENTS;
    };
    let worker = product.position(worker);
    if product.chunks != 0 {
        return compute_pooled(&product, worker);
    }
    let splits = product.splits;
    let groups = args.rows as usize / 16;
    let whole_groups = args.whole_groups as usize;
    let first_worker = args.first_worker as usize;

    if splits == 1 {
        let mut groups_of_worker = worker.items_from(first_worker, groups).peekable();
        if groups_of_worker.peek().is_none() {
            return 0;
        }
        // SAFETY: the input vector has `cols` f32.
        unsafe { cache_invalidate(args.input as usize, product.cols * 4) };
        let mut status = 0;
        for group in groups_of_worker {
            // SAFETY: the launcher validated every buffer for the shape; the
            // output line of the group belongs to this worker alone.
            unsafe {
                product.partial_sums(group, product.all_columns());
                if !product.finish(group) {
                    status = STATUS_COMBINE_TIMEOUT;
                }
            }
        }
        return status;
    }

    let items = whole_groups + (groups - whole_groups) * splits;
    let mut input_current = false;
    let mut status = 0;
    for group in worker
        .items_from(first_worker, items)
        .take_while(|&item| item < whole_groups)
    {
        // SAFETY: as above; the output line of the group belongs to this
        // worker alone.
        unsafe {
            if !input_current {
                product.invalidate_input(product.all_columns());
                input_current = true;
            }
            product.partial_sums(group, product.all_columns());
            if !product.finish(group) {
                status = STATUS_COMBINE_TIMEOUT;
            }
        }
    }
    for stage in Stage::ORDER {
        for item in worker.items_from(first_worker, items) {
            let Some((split_group, split)) = product.split_item(item) else {
                continue;
            };
            if Stage::of(split) != stage {
                continue;
            }
            let group = whole_groups + split_group;
            // SAFETY: as above; the slot of (split_group, split), or for split
            // 0 the output line of the group, is written by this worker alone,
            // and the slots combined are only read.
            unsafe {
                product.invalidate_input(product.columns(split));
                product.partial_sums(group, product.columns(split));
                if !product.combine(split_group, split) {
                    broadcast_ps_bits(QUIET_NAN_BITS, 0);
                    broadcast_ps_bits(QUIET_NAN_BITS, 1);
                    status = STATUS_COMBINE_TIMEOUT;
                }
                if split != 0 {
                    product.publish(split_group, split);
                } else if !product.finish(group) {
                    status = STATUS_COMBINE_TIMEOUT;
                }
            }
        }
    }
    status
}

/// Counters from which each worker claims: that of its own shire, which its
/// workers exhaust, and those of others, on whose exhaustion nothing depends.
const COUNTERS_VISITED: usize = 4;

/// Memory for the partial sums that a worker retains whilst it claims.
#[repr(C, align(64))]
struct RetainedSums([u32; 16]);

/// As [`compute`], for a product with a pool: the dealt part of `worker`, if
/// it has one, then chunks of the pool until the counters visited are
/// exhausted, and then, if the dealt part combines others, the combination.
///
/// A worker waits only after it has published every part that it owes, and
/// every chunk is claimed by a worker that does not yet wait, since each
/// shire exhausts its own counter: no wait is circular.
fn compute_pooled(product: &Product, worker: Worker) -> i64 {
    let args = product.args;
    let groups = args.rows as usize / 16;
    let parts_per_split = 1 + product.chunks;
    let item = (worker.index + worker.count - args.first_worker as usize) % worker.count;
    let dealt = (item < groups * product.splits).then(|| {
        (
            item / product.splits,
            item % product.splits * parts_per_split,
        )
    });
    let mut retained = RetainedSums([0; 16]);
    let retained = &raw mut retained as usize;

    if let Some((group, part)) = dealt {
        // SAFETY: the launcher validated every buffer for the shape; the slot
        // of the part is written by this worker alone, and `retained` is an
        // aligned line of its stack.
        unsafe {
            product.evaluate_part(group, part);
            if Stage::of(part) == Stage::Independent {
                product.publish(group, part);
            } else {
                store_ps(0, retained);
                store_ps(1, retained + HIGH_HALF);
            }
        }
    }

    let shires = args.n_shires as usize;
    let chunks = groups * product.splits * product.chunks;
    // An odd step visits distinct counters where the shires are a power of two.
    let step = worker.minion as usize | 1;
    for visit in 0..COUNTERS_VISITED.min(shires) {
        let counter = (worker.shire as usize + visit * step) % shires;
        let address = product.pool_counter(groups, counter);
        loop {
            // SAFETY: the counter lies in the workspace and is altered by
            // claims alone.
            let ordinal = unsafe { claim(address, args.epoch) };
            let chunk = counter + ordinal * shires;
            if chunk >= chunks {
                break;
            }
            let split = chunk / product.chunks;
            let part = split % product.splits * parts_per_split + 1 + chunk % product.chunks;
            let group = split / product.splits;
            // SAFETY: as above; the chunk was claimed by this worker alone.
            unsafe {
                product.evaluate_part(group, part);
                product.publish(group, part);
            }
        }
    }

    let Some((group, part)) = dealt.filter(|&(_, part)| Stage::of(part) != Stage::Independent)
    else {
        return 0;
    };
    let mut status = 0;
    // SAFETY: as above; the slots combined are only read, and the output line
    // of the group belongs to the worker of part 0 alone.
    unsafe {
        load_ps(0, retained);
        load_ps(1, retained + HIGH_HALF);
        if !product.combine(group, part) {
            broadcast_ps_bits(QUIET_NAN_BITS, 0);
            broadcast_ps_bits(QUIET_NAN_BITS, 1);
            status = STATUS_COMBINE_TIMEOUT;
        }
        if part != 0 {
            product.publish(group, part);
        } else if !product.finish(group) {
            status = STATUS_COMBINE_TIMEOUT;
        }
    }
    status
}

/// Whether the line flags of `args`, if it raises or awaits them, are
/// aligned and have an epoch. A product does not do both, for which it would
/// need two sets of flags.
fn line_flags_valid(args: &MatvecArgs) -> bool {
    match args.links & (MATVEC_RAISES_LINE_FLAGS | MATVEC_AWAITS_LINE_FLAGS) {
        0 => true,
        MATVEC_RAISES_LINE_FLAGS => line_aligned(args.line_flags) && args.epoch != 0,
        MATVEC_AWAITS_LINE_FLAGS => {
            line_aligned(args.line_flags) && args.epoch != 0 && args.addend != 0
        }
        _ => false,
    }
}

/// Waits until `flag` holds `epoch` in L3. Returns `false` if it does not
/// within the timeout of [`polling`](crate::polling). The polling uses no
/// floating point, so that the vector registers survive it.
///
/// # Safety
/// `flag` must address a line that this hart never leaves modified in its
/// caches, since it is invalidated.
unsafe fn await_flag(flag: usize, epoch: u32) -> bool {
    let start = timestamp();
    loop {
        // SAFETY: per the caller.
        unsafe {
            cache_invalidate_to(CacheDest::L3, flag, LINE);
            if read_volatile(flag as *const u32) == epoch {
                return true;
            }
        }
        if !pause_before_next_poll(start) {
            return false;
        }
    }
}

/// Placement of the weights of a product relative to `MatvecArgs::weights`.
enum Weights {
    /// One matrix of `cols` columns.
    Matrix { cols: usize },
    /// The matrices `experts` of an array of matrices `stride` bytes apart,
    /// each of `groups` row groups and `cols` columns, stacked by rows or by
    /// columns.
    Routed {
        experts: [u32; ROUTING_SLOTS],
        stride: usize,
        groups: usize,
        cols: usize,
    },
}

impl Weights {
    /// Byte offsets of the start and the end of the weights in `format` of
    /// row group `group` over the column range `(first, count)`, which lies
    /// within one matrix.
    fn range(
        &self,
        format: WeightFormat,
        group: usize,
        (first, count): (usize, usize),
    ) -> (usize, usize) {
        let (base, group, first, cols) = match self {
            Weights::Matrix { cols } => (0, group, first, *cols),
            Weights::Routed {
                experts,
                stride,
                groups,
                cols,
            } => {
                // One of the two quotients is zero: the composite repeats
                // the rows or the columns of its matrices, not both.
                let slot = group / groups + first / cols;
                let base = experts[slot % ROUTING_SLOTS] as usize * stride;
                (base, group % groups, first % cols, *cols)
            }
        };
        (
            base + format.weights_offset(group, first, cols),
            base + format.weights_offset(group, first + count, cols),
        )
    }
}

/// Splits combined by one worker at the first level, its own included.
const COMBINE_FAN_IN: usize = MATVEC_COMBINE_FAN_IN as usize;

/// The stage in which a worker evaluates an item of a split row group: every
/// item awaits only items of earlier stages.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    /// A split that combines no other.
    Independent,
    /// A split that combines those up to the next multiple of the fan-in and
    /// publishes the total.
    Intermediate,
    /// Split 0, which combines the remainder and writes the output line.
    Final,
}

impl Stage {
    /// The stages in the order of evaluation.
    const ORDER: [Self; 3] = [Self::Independent, Self::Intermediate, Self::Final];

    /// The stage of split `split`.
    fn of(split: usize) -> Self {
        if split == 0 {
            Self::Final
        } else if split.is_multiple_of(COMBINE_FAN_IN) {
            Self::Intermediate
        } else {
            Self::Independent
        }
    }
}

/// The validated shape of one matrix-vector product.
struct Product<'a> {
    args: &'a MatvecArgs,
    format: WeightFormat,
    weights: Weights,
    cols: usize,
    split_columns: usize,
    splits: usize,
    /// Chunks of each split in the pool, and the columns of each; zero without
    /// a pool.
    chunks: usize,
    chunk_columns: usize,
    /// Partial sums of each split row group: the splits, or with a pool the
    /// dealt part and the chunks of every split.
    parts: usize,
}

impl<'a> Product<'a> {
    /// The product `args`, whose matrix is `weights` in `format`; `None` for
    /// invalid arguments.
    fn new(
        args: &'a MatvecArgs,
        format: WeightFormat,
        weights: Weights,
        worker: Worker,
    ) -> Option<Self> {
        let granularity = format.columns_granularity();
        let valid = whole_lines(args.rows)
            && args.cols != 0
            && args.cols.is_multiple_of(granularity)
            && args.split_columns != 0
            && args.split_columns.is_multiple_of(granularity)
            && args.split_columns <= args.cols
            && line_aligned(args.weights)
            && line_aligned(args.input)
            && line_aligned(args.output)
            && (args.addend == 0 || line_aligned(args.addend))
            && (args.first_worker as usize) < worker.count
            && line_flags_valid(args);
        if !valid {
            return None;
        }
        let splits = matvec_splits(args.cols, args.split_columns);
        if splits > 1
            && (!line_aligned(args.workspace)
                || args.epoch == 0
                || args.whole_groups > args.rows / 16)
        {
            return None;
        }
        let (chunks, chunk_columns) = matvec_pool(args.links);
        if chunks != 0 {
            let items = u64::from(args.rows / 16) * u64::from(splits);
            let valid = matches!(chunks, 1 | 3 | 7)
                && chunk_columns != 0
                && chunk_columns.is_multiple_of(granularity)
                && chunks * chunk_columns < args.split_columns
                && args.cols.is_multiple_of(args.split_columns)
                && args.whole_groups == 0
                && items <= worker.count as u64
                && line_aligned(args.workspace)
                && args.epoch != 0;
            if !valid {
                return None;
            }
        }
        Some(Self {
            args,
            format,
            weights,
            cols: args.cols as usize,
            split_columns: args.split_columns as usize,
            splits: splits as usize,
            chunks: chunks as usize,
            chunk_columns: chunk_columns as usize,
            parts: (splits * (1 + chunks)) as usize,
        })
    }

    /// Requests into L2 the weights of the items of `worker`, in the order in
    /// which [`compute`] evaluates them, up to `budget` bytes; returns the
    /// bytes of the budget that remain.
    /// Nothing is requested for a product with a pool.
    fn prefetch_first_weights(&self, worker: Worker, mut budget: usize) -> usize {
        if self.chunks != 0 {
            return budget;
        }
        let groups = self.args.rows as usize / 16;
        let whole_groups = if self.splits == 1 {
            groups
        } else {
            self.args.whole_groups as usize
        };
        let items = whole_groups + (groups - whole_groups) * self.splits;
        let matrix = self.args.weights as usize;
        let worker = self.position(worker);
        // The whole items have the lowest indices, and so precede the others
        // of the first stage as they do in `compute`.
        for stage in Stage::ORDER {
            for item in worker.items_from(self.args.first_worker as usize, items) {
                let (group, columns, item_stage) = match self.split_item(item) {
                    Some((split_group, split)) if self.splits > 1 => (
                        whole_groups + split_group,
                        self.columns(split),
                        Stage::of(split),
                    ),
                    _ => (item, self.all_columns(), Stage::Independent),
                };
                if item_stage != stage {
                    continue;
                }
                let (start, end) = self.weights.range(self.format, group, columns);
                let bytes = (end - start).min(budget);
                // SAFETY: the launcher validated the matrix for the shape, and
                // the range lies within it; weights are only read.
                unsafe {
                    RollingPrefetch::start(matrix + start, matrix + start + bytes, bytes);
                }
                budget -= bytes;
                if budget == 0 {
                    return 0;
                }
            }
        }
        budget
    }

    /// `worker` in the numbering that the distribution of the items uses.
    fn position(&self, worker: Worker) -> Worker {
        if self.args.links & MATVEC_SPREADS_ITEMS != 0 {
            worker.across_shires()
        } else {
            worker
        }
    }

    /// The split row group, counted from the first, and the split of item
    /// `item` of a product of several splits; `None` for a whole row group.
    fn split_item(&self, item: usize) -> Option<(usize, usize)> {
        let split_item = item.checked_sub(self.args.whole_groups as usize)?;
        Some((split_item / self.splits, split_item % self.splits))
    }

    /// First column and number of columns of split `split`.
    fn columns(&self, split: usize) -> (usize, usize) {
        let first = split * self.split_columns;
        (first, self.split_columns.min(self.cols - first))
    }

    /// First column and number of columns of part `part` of a product with a
    /// pool.
    fn part_columns(&self, part: usize) -> (usize, usize) {
        let first = part / (1 + self.chunks) * self.split_columns;
        let dealt = self.split_columns - self.chunks * self.chunk_columns;
        match part % (1 + self.chunks) {
            0 => (first, dealt),
            chunk => (
                first + dealt + (chunk - 1) * self.chunk_columns,
                self.chunk_columns,
            ),
        }
    }

    /// Leaves in f0 and f1 the partial sums of part `part` of row group
    /// `group` of a product with a pool, having made the input current.
    ///
    /// # Safety
    /// The weights and input must be valid for the shape.
    unsafe fn evaluate_part(&self, group: usize, part: usize) {
        let columns = self.part_columns(part);
        // SAFETY: per the caller.
        unsafe {
            self.invalidate_input(columns);
            self.partial_sums(group, columns);
        }
    }

    /// Address of counter `counter` of the pool of a product of `groups` row
    /// groups.
    fn pool_counter(&self, groups: usize, counter: usize) -> usize {
        let slots = groups * (self.parts - 1) + counter;
        self.args.workspace as usize
            + slots * MATVEC_SLOT_BYTES as usize
            + MATVEC_POOL_COUNTER_OFFSET as usize
    }

    /// First column and number of columns of the whole product.
    fn all_columns(&self) -> (usize, usize) {
        (0, self.cols)
    }

    /// Invalidates the lines of the input in the column range `(first,
    /// count)`.
    ///
    /// # Safety
    /// The input vector must have `cols` f32.
    unsafe fn invalidate_input(&self, (first, count): (usize, usize)) {
        // SAFETY: per the caller; `first` and `count` are multiples of 16.
        unsafe { cache_invalidate(self.args.input as usize + first * 4, count * 4) };
    }

    /// Leaves in f0 and f1 the partial sums of rows `16 group .. 16 group +
    /// 16` over the column range `(first, count)`, whose bounds are
    /// multiples of the format's granularity.
    ///
    /// # Safety
    /// The weights and input must be valid for the shape, and the input lines
    /// of the range current in this hart's caches.
    unsafe fn partial_sums(&self, group: usize, (first, count): (usize, usize)) {
        let matrix = self.args.weights as usize;
        let (start, end) = self.weights.range(self.format, group, (first, count));
        // SAFETY: per the caller.
        unsafe {
            row_group_sums(
                self.format,
                (matrix + start, matrix + end),
                self.args.input as usize + first * 4,
                count,
                self.args.prefetch_lead_bytes as usize,
            );
        }
    }

    /// Address of the workspace slot of split `split` (at least 1) of split
    /// row group `split_group`, counted from the first split row group; its
    /// flag is the following line.
    fn slot(&self, split_group: usize, split: usize) -> usize {
        self.args.workspace as usize
            + matvec_partial_offset(split_group as u32, split as u32, self.parts as u32) as usize
    }

    /// Writes f0 and f1 to the slot of `(split_group, split)` and makes the slot
    /// visible in L3, then raises its flag. The write-back completes before
    /// the flag is raised, so a reader that observes the flag in L3 finds
    /// the partial sums there.
    ///
    /// # Safety
    /// The slot must lie in the workspace and be written by this hart alone.
    unsafe fn publish(&self, split_group: usize, split: usize) {
        let slot = self.slot(split_group, split);
        // SAFETY: per the caller.
        unsafe {
            store_ps(0, slot);
            store_ps(1, slot + HIGH_HALF);
            cache_writeback_to(CacheDest::L3, slot, LINE);
            raise_flag(slot + LINE, self.args.epoch);
        }
    }

    /// Adds to f0 and f1, which hold the partial sums of split `split` of
    /// split row group `split_group`, the partial sums and totals that this
    /// split combines, in the order of the splits, waiting for each flag to
    /// hold the epoch; a split of [`Stage::Independent`] combines none.
    /// Returns `false` if a flag does not arrive within the timeout of
    /// [`polling`](crate::polling).
    ///
    /// # Safety
    /// The slots of the group must lie in the workspace, and are not
    /// written by this hart.
    unsafe fn combine(&self, split_group: usize, split: usize) -> bool {
        let (own, totals) = match Stage::of(split) {
            Stage::Independent => return true,
            Stage::Intermediate => (split + 1..split + COMBINE_FAN_IN, self.parts),
            Stage::Final => (1..COMBINE_FAN_IN, COMBINE_FAN_IN),
        };
        let own = own.start..own.end.min(self.parts);
        for source in own.chain((totals..self.parts).step_by(COMBINE_FAN_IN)) {
            let slot = self.slot(split_group, source);
            // SAFETY: per the caller; this hart never writes the slot, so
            // invalidating it discards no data.
            unsafe {
                if !await_flag(slot + LINE, self.args.epoch) {
                    return false;
                }
                cache_invalidate_to(CacheDest::L3, slot, LINE);
                load_ps(8, slot);
                load_ps(9, slot + HIGH_HALF);
                fadd_ps::<0, 0, 8>();
                fadd_ps::<1, 1, 9>();
            }
        }
        true
    }

    /// Adds the addend, if any, to f0 and f1 and writes them to the output
    /// line of row group `group`, awaiting and raising the line flags that the
    /// arguments request. Returns `false`, the output line being NaN, if the
    /// flag of the addend does not arrive within the timeout.
    ///
    /// # Safety
    /// The output line of the group must belong to this hart alone, from the
    /// arrival of the flag of the addend if one is awaited, and the addend
    /// line, if any, must be valid.
    unsafe fn finish(&self, group: usize) -> bool {
        let output = self.args.output as usize + group * LINE;
        let flag = self.args.line_flags as usize + group * MATVEC_SLOT_BYTES as usize;
        let mut arrived = true;
        // SAFETY: per the caller; a hart that raised the flag itself has
        // written it back.
        unsafe {
            if self.args.links & MATVEC_AWAITS_LINE_FLAGS != 0 {
                arrived = await_flag(flag, self.args.epoch);
            }
            if !arrived {
                broadcast_ps_bits(QUIET_NAN_BITS, 0);
                broadcast_ps_bits(QUIET_NAN_BITS, 1);
            } else if self.args.addend != 0 {
                let addend = self.args.addend as usize + group * LINE;
                cache_invalidate(addend, LINE);
                load_ps(8, addend);
                load_ps(9, addend + HIGH_HALF);
                fadd_ps::<0, 0, 8>();
                fadd_ps::<1, 1, 9>();
            }
            store_ps(0, output);
            store_ps(1, output + HIGH_HALF);
            cache_writeback(output, LINE);
            if self.args.links & MATVEC_RAISES_LINE_FLAGS != 0 {
                raise_flag(flag, self.args.epoch);
            }
        }
        arrived
    }
}

/// Leaves in f0 and f1 the products of a row group with `count` columns of the
/// input at `input`, a multiple of the granularity of `format`. The weights of
/// these columns occupy the range `(start, end)`, whose L2 prefetch has the
/// lead `prefetch_lead`, in bytes.
///
/// # Safety
/// The weights and the input must be readable, the input lines current in this
/// hart's caches, and no FP register may hold a live value.
pub(crate) unsafe fn row_group_sums(
    format: WeightFormat,
    (start, end): (usize, usize),
    input: usize,
    count: usize,
    prefetch_lead: usize,
) {
    let (mut weights, mut input) = (start, input);
    // SAFETY: per the caller; the code between the PS instructions uses
    // no floating point, and the prefetches lie within the matrix.
    unsafe {
        let mut prefetch = RollingPrefetch::start(weights, end, prefetch_lead);
        zero_accumulators();
        match format {
            WeightFormat::F16 => {
                for _ in 0..count / COLUMNS_PER_BLOCK {
                    prefetch.advance(weights);
                    accumulate_four_columns(weights, input);
                    weights += COLUMNS_PER_BLOCK * COLUMN_BYTES;
                    input += COLUMNS_PER_BLOCK * 4;
                }
                sum_accumulators();
            }
            WeightFormat::Q8_0 => {
                let blocks = count / Q8_0_BLOCK_COLUMNS as usize;
                let input_bytes = Q8_0_BLOCK_COLUMNS as usize * 4;
                load_q8_0_scale_block(weights);
                load_q8_0_columns::<8, 9, 10>(weights + Q8_0_SCALE_BYTES, input);
                for block in 0..blocks {
                    let (next_weights, next_input) = if block + 1 < blocks {
                        (
                            weights + Q8_0_GROUP_BLOCK_BYTES as usize,
                            input + input_bytes,
                        )
                    } else {
                        (weights, input)
                    };
                    prefetch.advance(weights);
                    accumulate_q8_0_block(weights, input, next_weights, next_input);
                    weights += Q8_0_GROUP_BLOCK_BYTES as usize;
                    input += input_bytes;
                }
                sum_accumulators();
                broadcast_ps_bits(Q8_0_UNBIAS_BITS, 8);
                fmul_ps::<0, 0, 8>();
                fmul_ps::<1, 1, 8>();
            }
            WeightFormat::Q4_K => q4_k_partial_sums(
                weights,
                input,
                count / Q4_K_BLOCK_COLUMNS as usize,
                &mut prefetch,
            ),
            WeightFormat::Q6_K => q6_k_partial_sums(
                weights,
                input,
                count / Q6_K_BLOCK_COLUMNS as usize,
                &mut prefetch,
            ),
        }
    }
}

/// Sets the accumulators f0..f7 to zero.
///
/// # Safety
/// f0..f7 must hold no live value.
#[inline(always)]
pub(crate) unsafe fn zero_accumulators() {
    for register in 0..8 {
        // SAFETY: per the caller.
        unsafe { broadcast_ps_bits(0, register) };
    }
}

/// Sums the four accumulator pairs, leaving rows `16 g .. 16 g + 8` of the
/// row group in f0 and rows `16 g + 8 .. 16 g + 16` in f1.
///
/// # Safety
/// f0..f7 must hold the accumulators.
#[inline(always)]
pub(crate) unsafe fn sum_accumulators() {
    // SAFETY: per the caller.
    unsafe {
        fadd_ps::<0, 0, 2>();
        fadd_ps::<4, 4, 6>();
        fadd_ps::<0, 0, 4>();
        fadd_ps::<1, 1, 3>();
        fadd_ps::<5, 5, 7>();
        fadd_ps::<1, 1, 5>();
    }
}

/// Accumulates four columns of one row group into f0..f7 (see the module
/// documentation for the register assignment).
///
/// # Safety
/// `weights` must address four readable, 32-byte aligned column blocks and
/// `input` four readable f32; f0..f7 hold the accumulators and f8..f27 no
/// live values.
#[inline(always)]
pub(crate) unsafe fn accumulate_four_columns(weights: usize, input: usize) {
    // SAFETY: as stated by the caller.
    unsafe {
        load_four_columns::<8, 13, 18, 23>(weights);
        accumulate_loaded_columns::<8, 13, 18, 23>(input);
    }
}

/// Loads four 32-byte column blocks at `weights` into `f{W0}` .. `f{W3}`
/// (FLQ2).
///
/// # Safety
/// `weights` must address four readable, 32-byte aligned column blocks, and
/// the four registers hold no live value.
#[inline(always)]
pub(crate) unsafe fn load_four_columns<const W0: u8, const W1: u8, const W2: u8, const W3: u8>(
    weights: usize,
) {
    // SAFETY: as stated by the caller.
    unsafe {
        fp_asm!(
            ".insn i 0x07, 5, f{w0}, 0({weights})",
            ".insn i 0x07, 5, f{w1}, 32({weights})",
            ".insn i 0x07, 5, f{w2}, 64({weights})",
            ".insn i 0x07, 5, f{w3}, 96({weights})",
            w0 = const W0,
            w1 = const W1,
            w2 = const W2,
            w3 = const W3,
            weights = in(reg) weights,
            options(nostack),
        )
    }
}

/// Accumulates into f0..f7 the four columns whose weights
/// [`load_four_columns`] placed in `f{W0}` .. `f{W3}`, with the inputs of
/// the four columns at `input`. The arithmetic registers are those of the
/// module documentation with `k = 0..3`; the shift amount of
/// FSLLI.PI/FSRLI.PI and the rs2 selector of FCVT.PS.F16 are encoded as
/// `f16` and `f10`. No other register is written, so registers outside
/// f0..f27 that are not among the four keep their values, and loads into
/// them may remain in flight.
///
/// # Safety
/// `input` must address four readable f32; f0..f7 hold the accumulators,
/// f8..f27 other than the four weight registers no live values, and the
/// weight registers must be among f8, f13, f18, f23 and f28..f31.
#[inline(always)]
pub(crate) unsafe fn accumulate_loaded_columns<
    const W0: u8,
    const W1: u8,
    const W2: u8,
    const W3: u8,
>(
    input: usize,
) {
    // SAFETY: as stated by the caller.
    unsafe {
        fp_asm!(
            // Broadcast inputs of columns c .. c + 3.
            ".insn i 0x0b, 0, f12, 0({input})",
            ".insn i 0x0b, 0, f17, 4({input})",
            ".insn i 0x0b, 0, f22, 8({input})",
            ".insn i 0x0b, 0, f27, 12({input})",
            // Low halves into both halves: t = w << 16; lo = t >> 16 | t.
            ".insn r 0x7b, 1, 39, f9, f{w0}, f16",
            ".insn r 0x7b, 1, 39, f14, f{w1}, f16",
            ".insn r 0x7b, 1, 39, f19, f{w2}, f16",
            ".insn r 0x7b, 1, 39, f24, f{w3}, f16",
            ".insn r 0x7b, 5, 39, f10, f9, f16",
            ".insn r 0x7b, 5, 39, f15, f14, f16",
            ".insn r 0x7b, 5, 39, f20, f19, f16",
            ".insn r 0x7b, 5, 39, f25, f24, f16",
            ".insn r 0x7b, 6, 3, f10, f10, f9",
            ".insn r 0x7b, 6, 3, f15, f15, f14",
            ".insn r 0x7b, 6, 3, f20, f20, f19",
            ".insn r 0x7b, 6, 3, f25, f25, f24",
            // High halves into both halves: hi = w >> 16; hi = hi | hi << 16.
            ".insn r 0x7b, 5, 39, f11, f{w0}, f16",
            ".insn r 0x7b, 5, 39, f16, f{w1}, f16",
            ".insn r 0x7b, 5, 39, f21, f{w2}, f16",
            ".insn r 0x7b, 5, 39, f26, f{w3}, f16",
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
            w0 = const W0,
            w1 = const W1,
            w2 = const W2,
            w3 = const W3,
            input = in(reg) input,
            options(nostack),
        )
    }
}

/// Accumulates into f0..f7 one Q8_0 block of 32 columns of one row group
/// (see the module documentation), whose scale block is in f28 and first
/// group of four columns in bank A, as loaded. Leaves the scale block of
/// `next_weights` in f28 and its first group, with the inputs at
/// `next_input`, in bank A.
///
/// # Safety
/// `weights` and `next_weights` must each address a readable, 32-byte
/// aligned block of `Q8_0_GROUP_BLOCK_BYTES`, and `input` and `next_input`
/// 32 readable f32; f0..f7 hold the accumulators, and f8..f31 no live values
/// other than f28 and bank A as stated.
#[inline(always)]
unsafe fn accumulate_q8_0_block(
    weights: usize,
    input: usize,
    next_weights: usize,
    next_input: usize,
) {
    let columns = weights + Q8_0_SCALE_BYTES;
    let group_input = COLUMNS_PER_BLOCK * 4;
    // SAFETY: as stated by the caller; between the asm blocks only integer
    // code runs, so the registers named above survive. Every load addresses
    // the block at `weights` or that at `next_weights`.
    unsafe {
        convert_q8_0_scales();
        for pair in 0..Q8_0_BLOCK_COLUMNS as usize / COLUMNS_PER_BLOCK / 2 {
            let odd = 2 * pair + 1;
            load_q8_0_columns::<22, 23, 24>(
                columns + odd * Q8_0_COLUMNS_BYTES,
                input + odd * group_input,
            );
            accumulate_q8_0_columns::<8, 9, 10>();
            let even = odd + 1;
            if even * COLUMNS_PER_BLOCK < Q8_0_BLOCK_COLUMNS as usize {
                load_q8_0_columns::<8, 9, 10>(
                    columns + even * Q8_0_COLUMNS_BYTES,
                    input + even * group_input,
                );
            } else {
                load_q8_0_scale_block(next_weights);
                load_q8_0_columns::<8, 9, 10>(next_weights + Q8_0_SCALE_BYTES, next_input);
            }
            accumulate_q8_0_columns::<22, 23, 24>();
        }
    }
}

/// Loads the scale block at `weights` into f28 (FLQ2).
///
/// # Safety
/// `weights` must address 32 readable, 32-byte aligned bytes, and f28 hold
/// no live value.
#[inline(always)]
pub(crate) unsafe fn load_q8_0_scale_block(weights: usize) {
    // SAFETY: as stated by the caller.
    unsafe {
        fp_asm!(
            ".insn i 0x07, 5, f28, 0({weights})",
            weights = in(reg) weights,
            options(nostack),
        )
    }
}

/// Converts the scale block in f28 into the f32 scales of the low rows
/// (f30) and of the high rows (f31), each half copied into both halves of
/// its lane before FCVT.PS.F16, as in [`accumulate_loaded_columns`].
///
/// # Safety
/// f28 must hold a scale block; f14..f17 and f30, f31 must hold no live
/// values.
#[inline(always)]
pub(crate) unsafe fn convert_q8_0_scales() {
    // SAFETY: as stated by the caller.
    unsafe {
        fp_asm!(
            // Low halves: t = w << 16; lo = t >> 16 | t.
            ".insn r 0x7b, 1, 39, f14, f28, f16",
            ".insn r 0x7b, 5, 39, f15, f14, f16",
            ".insn r 0x7b, 6, 3, f15, f15, f14",
            // High halves: hi = w >> 16; hi = hi | hi << 16.
            ".insn r 0x7b, 5, 39, f16, f28, f16",
            ".insn r 0x7b, 1, 39, f17, f16, f16",
            ".insn r 0x7b, 6, 3, f16, f16, f17",
            // FCVT.PS.F16.
            ".insn r 0x7b, 0, 104, f30, f15, f10",
            ".insn r 0x7b, 0, 104, f31, f16, f10",
            options(nostack),
        )
    }
}

/// Loads the 64 bytes of quantised values of four columns of a Q8_0 block
/// at `columns` into `f{LO}` (rows `16 g + i`) and `f{HI}` (rows `16 g + 8 +
/// i`) (FLQ2), and broadcasts the four inputs at `input` into `f{X0}` ..
/// `f{X0 + 3}` (FBC.PS). No register is read, so the loads may remain in
/// flight whilst other arithmetic executes.
///
/// # Safety
/// `columns` must address 64 readable, 32-byte aligned bytes and `input`
/// four readable f32; the six registers must hold no live values.
#[inline(always)]
unsafe fn load_q8_0_columns<const LO: u8, const HI: u8, const X0: u8>(
    columns: usize,
    input: usize,
) {
    const { assert!(X0 + 3 < 32, "load_q8_0_columns: FP register above f31") };
    // SAFETY: as stated by the caller.
    unsafe {
        fp_asm!(
            ".insn i 0x07, 5, f{lo}, 0({columns})",
            ".insn i 0x07, 5, f{hi}, 32({columns})",
            ".insn i 0x0b, 0, f{x0}, 0({input})",
            ".insn i 0x0b, 0, f{x1}, 4({input})",
            ".insn i 0x0b, 0, f{x2}, 8({input})",
            ".insn i 0x0b, 0, f{x3}, 12({input})",
            lo = const LO,
            hi = const HI,
            x0 = const X0,
            x1 = const X0 + 1,
            x2 = const X0 + 2,
            x3 = const X0 + 3,
            columns = in(reg) columns,
            input = in(reg) input,
            options(nostack),
        )
    }
}

/// Accumulates into f0..f7 the four columns of a Q8_0 block that
/// [`load_q8_0_columns`] placed in `f{LO}`, `f{HI}` and `f{X0}` ..
/// `f{X0 + 3}`, with the scales in f30 and f31. The shift amounts of
/// FSLLI.PI and FSRAI.PI are encoded as `f8`, `f16` and `f24`, and the rs2
/// field of FCVT.PS.PW, zero, as `f0`; FCVT.PS.PW of a value of eight bits
/// and its product with an f16 scale are exact in any rounding mode. Only
/// f0..f7 and the temporaries f14..f21 are written, so loads into the other
/// bank may remain in flight.
///
/// # Safety
/// f0..f7 hold the accumulators, f30 and f31 the scales, the six registers
/// named the loaded values, and f14..f21 no live values.
#[inline(always)]
unsafe fn accumulate_q8_0_columns<const LO: u8, const HI: u8, const X0: u8>() {
    const {
        assert!(
            X0 + 3 < 32,
            "accumulate_q8_0_columns: FP register above f31"
        )
    };
    // SAFETY: as stated by the caller.
    unsafe {
        fp_asm!(
            // Byte j to the top of the lane (no shift for j = 3).
            ".insn r 0x7b, 1, 39, f14, f{lo}, f24",
            ".insn r 0x7b, 1, 39, f15, f{hi}, f24",
            ".insn r 0x7b, 1, 39, f16, f{lo}, f16",
            ".insn r 0x7b, 1, 39, f17, f{hi}, f16",
            ".insn r 0x7b, 1, 39, f18, f{lo}, f8",
            ".insn r 0x7b, 1, 39, f19, f{hi}, f8",
            // Arithmetic shift down by 24: the signed value.
            ".insn r 0x7b, 7, 39, f14, f14, f24",
            ".insn r 0x7b, 7, 39, f15, f15, f24",
            ".insn r 0x7b, 7, 39, f16, f16, f24",
            ".insn r 0x7b, 7, 39, f17, f17, f24",
            ".insn r 0x7b, 7, 39, f18, f18, f24",
            ".insn r 0x7b, 7, 39, f19, f19, f24",
            ".insn r 0x7b, 7, 39, f20, f{lo}, f24",
            ".insn r 0x7b, 7, 39, f21, f{hi}, f24",
            // FCVT.PS.PW.
            ".insn r 0x7b, 0, 104, f14, f14, f0",
            ".insn r 0x7b, 0, 104, f15, f15, f0",
            ".insn r 0x7b, 0, 104, f16, f16, f0",
            ".insn r 0x7b, 0, 104, f17, f17, f0",
            ".insn r 0x7b, 0, 104, f18, f18, f0",
            ".insn r 0x7b, 0, 104, f19, f19, f0",
            ".insn r 0x7b, 0, 104, f20, f20, f0",
            ".insn r 0x7b, 0, 104, f21, f21, f0",
            // FMUL.PS by the scale of the row.
            ".insn r 0x7b, 0, 8, f14, f14, f30",
            ".insn r 0x7b, 0, 8, f15, f15, f31",
            ".insn r 0x7b, 0, 8, f16, f16, f30",
            ".insn r 0x7b, 0, 8, f17, f17, f31",
            ".insn r 0x7b, 0, 8, f18, f18, f30",
            ".insn r 0x7b, 0, 8, f19, f19, f31",
            ".insn r 0x7b, 0, 8, f20, f20, f30",
            ".insn r 0x7b, 0, 8, f21, f21, f31",
            // acc_lo(j) += lo(j) x(j); acc_hi(j) += hi(j) x(j).
            ".insn r4 0x5b, 0, 0, f0, f14, f{x0}, f0",
            ".insn r4 0x5b, 0, 0, f1, f15, f{x0}, f1",
            ".insn r4 0x5b, 0, 0, f2, f16, f{x1}, f2",
            ".insn r4 0x5b, 0, 0, f3, f17, f{x1}, f3",
            ".insn r4 0x5b, 0, 0, f4, f18, f{x2}, f4",
            ".insn r4 0x5b, 0, 0, f5, f19, f{x2}, f5",
            ".insn r4 0x5b, 0, 0, f6, f20, f{x3}, f6",
            ".insn r4 0x5b, 0, 0, f7, f21, f{x3}, f7",
            lo = const LO,
            hi = const HI,
            x0 = const X0,
            x1 = const X0 + 1,
            x2 = const X0 + 2,
            x3 = const X0 + 3,
            options(nostack),
        )
    }
}
