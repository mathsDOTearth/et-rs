//! Block indexer of a sparse attention: the keys of the blocks of tokens,
//! their scores against the present token, and the selection of the blocks
//! that the attention reads.
//!
//! With `L = block_length`, the token at position `p` completes block
//! `p / L` when `p + 1` is a multiple of `L`; `C = (p + 1) / L` blocks are
//! then complete. The indexer has no effect on the attention, and the
//! scores and the query are not formed, while `C <= block_count`.
//!
//! # Appending
//!
//! The work of `DECODE_OPERATOR_INDEX_APPEND` is divided into units that
//! write disjoint lines, dealt to the workers in turn:
//!
//! | Units | Count | Lines written |
//! |---|---|---|
//! | line `l` of the key, if the token completes no block | `key_length / 16` | line `l` of its row of the open keys |
//! | dimension `d` of the block key, otherwise | `key_length` | the block key line of dimension `d` |
//! | line `l` of head `h` of the query, if `C > block_count` | `query_heads key_length / 16` | line `l` of the rotated head |
//!
//! A unit of a block key, or of the query, forms the normalising factor of
//! its vector from all of its elements, so that no unit waits for another.
//! The factor is computed in PS registers and passed through memory; the
//! elements are then formed in scalar f32, in the order of the host
//! reference: `mean = (0 + k_0 + .. + k_(L-1)) / L`, `(mean factor) weight`,
//! and the rotation of [`rope`](crate::rope).
//!
//! # Scores
//!
//! Block keys are transposed as those of the key cache, 16 blocks to a
//! line, and `DECODE_OPERATOR_BLOCK_SCORES` forms one line of scores for
//! each worker in turn, with the arithmetic of the attention.
//!
//! # Selection
//!
//! `DECODE_OPERATOR_BLOCK_SELECT` finds the rank of each complete block:
//! the number of blocks of greater score, or of equal score and lesser
//! index. A block is selected if its rank is below `block_count`, which
//! defines the selection without a sort or an exchange between workers. The
//! scores are not negative, so that their order is that of their bit
//! patterns as signed integers (FLT.PI). One worker finds the ranks of the
//! 16 blocks of one score line, and writes the line of masks that describes
//! the same positions. Every worker reads every score; so that each line is
//! loaded from memory once by each shire, the Minions of a shire first evict
//! a share of the lines each and meet at a barrier.

use core::ptr::write_volatile;

use et_abi::MINIONS_PER_SHIRE;
use et_kernel::cache::{CacheDest, cache_invalidate, cache_invalidate_to, cache_writeback};
use et_kernel::simd::{broadcast_ps_bits, fadd_ps, fmadd_ps, fmax_ps, fmul_ps, load_ps, store_ps};
use et_llm::abi::{
    BlockScoresArgs, BlockSelectArgs, DECODE_BLOCK, DECODE_ROPE_HALVES, DECODE_ROPE_INTERLEAVED,
    IndexAppendArgs, block_key_index, rope_table_index, selection_block_length_allowed,
};

use crate::attention::score_two_dimensions;
use crate::barrier::wait_shire;
use crate::elementwise::reciprocal_root;
use crate::isa::{LineBuffer, flt_pi, sub_pi};
use crate::prefetch::RollingPrefetch;
use crate::rope::{dimension_pair, pair_dimensions};
use crate::{
    HIGH_HALF, LINE, STATUS_BAD_ARGUMENTS, STATUS_BARRIER_TIMEOUT, Worker, line_aligned,
    whole_lines,
};

/// Lanes of one line.
const LANES: usize = DECODE_BLOCK as usize;
/// Bit pattern of f32 1.
const ONE_BITS: u32 = 1.0_f32.to_bits();
/// Bit pattern of the score of an incomplete block, below every score.
const NO_SCORE_BITS: u32 = (-1.0_f32).to_bits();

/// Whether the shape common to the operators of an indexer is valid.
fn valid_blocks(block_length: u32, block_count: u32, position: u32, context: u32) -> bool {
    selection_block_length_allowed(block_length)
        && block_count != 0
        && whole_lines(context)
        && position < context
}

/// A vector of `length` elements that is the mean of several rows: those of
/// `open_rows` consecutive rows at `open`, and then the row at `last`.
struct MeanRow {
    open: usize,
    open_rows: usize,
    last: usize,
    length: usize,
    /// Bit pattern of the reciprocal of the number of rows, a power of two.
    inverse_rows_bits: u32,
}

impl MeanRow {
    /// Addresses of the rows, in the order of their positions.
    fn rows(&self) -> impl Iterator<Item = usize> {
        let (open, row_bytes) = (self.open, self.length * 4);
        (0..self.open_rows)
            .map(move |row| open + row * row_bytes)
            .chain(core::iter::once(self.last))
    }

    /// Bit pattern of the reciprocal root of the mean square of the vector
    /// plus epsilon, after invalidating its rows.
    ///
    /// # Safety
    /// The rows must be readable, line-aligned and written by no hart
    /// during the operator.
    #[inline(never)]
    unsafe fn normalising_factor(&self, epsilon_bits: u32, inverse_length_bits: u32) -> u32 {
        let mut line_buffer = LineBuffer::new();
        // SAFETY: per the caller; the code between the PS instructions uses
        // no floating point.
        unsafe {
            for row in self.rows() {
                cache_invalidate(row, self.length * 4);
            }
            // The squares accumulate in f0, f1, the mean of one line in f2,
            // f3.
            broadcast_ps_bits(0, 0);
            broadcast_ps_bits(0, 1);
            broadcast_ps_bits(self.inverse_rows_bits, 9);
            for offset in (0..self.length * 4).step_by(LINE) {
                broadcast_ps_bits(0, 2);
                broadcast_ps_bits(0, 3);
                for row in self.rows() {
                    load_ps(4, row + offset);
                    load_ps(5, row + offset + HIGH_HALF);
                    fadd_ps::<2, 2, 4>();
                    fadd_ps::<3, 3, 5>();
                }
                fmul_ps::<2, 2, 9>();
                fmul_ps::<3, 3, 9>();
                fmadd_ps::<0, 2, 2, 0>();
                fmadd_ps::<1, 3, 3, 1>();
            }
            fadd_ps::<0, 0, 1>();
            reciprocal_root(epsilon_bits, inverse_length_bits, &mut line_buffer);
            store_ps(5, line_buffer.address());
        }
        line_buffer.0[0]
    }

    /// Element `element` of the vector.
    ///
    /// # Safety
    /// As for [`MeanRow::normalising_factor`], which must precede, and
    /// `element` must be below `length`.
    unsafe fn element(&self, element: usize) -> f32 {
        let mut sum = 0.0;
        for row in self.rows() {
            // SAFETY: per the caller.
            sum += unsafe { *((row + element * 4) as *const f32) };
        }
        sum * f32::from_bits(self.inverse_rows_bits)
    }
}

/// Dimension `dimension` of a normalised vector after its rotation at
/// `position`. The vector is `row` multiplied by `factor` and by the weights
/// at `weights`.
///
/// # Safety
/// As for [`MeanRow::element`]; the weights must be readable, the rotation
/// table valid at `position`, and neither be written during the operator.
unsafe fn rotated_element(
    args: &IndexAppendArgs,
    row: &MeanRow,
    factor: f32,
    weights: u64,
    position: u32,
    dimension: usize,
) -> f32 {
    // SAFETY: per the caller; the dimensions of a pair are below
    // `rotated_dimensions <= key_length`.
    unsafe {
        let value = |dimension: usize| {
            let weight = *((weights as usize + dimension * 4) as *const f32);
            row.element(dimension) * factor * weight
        };
        let pairs = args.rotated_dimensions as usize / 2;
        if dimension >= 2 * pairs {
            return value(dimension);
        }
        let (pair, is_first) = dimension_pair(args.style, dimension, pairs);
        let (first, second) = pair_dimensions(args.style, pair, pairs);
        let factors = args.rope_table as usize
            + rope_table_index(position, pair as u32, args.rotated_dimensions) as usize * 4;
        cache_invalidate(factors, 2 * 4);
        let cosine = *(factors as *const f32);
        let sine = *((factors + 4) as *const f32);
        if is_first {
            value(first) * cosine - value(second) * sine
        } else {
            value(first) * sine + value(second) * cosine
        }
    }
}

/// `DECODE_OPERATOR_INDEX_APPEND`: the units of this worker.
pub fn index_append(args: &IndexAppendArgs, worker: Worker) -> i64 {
    let valid = args.query_heads != 0
        && whole_lines(args.key_length)
        && args.open_blocks != 0
        && valid_blocks(
            args.block_length,
            args.block_count,
            args.position,
            args.context,
        )
        && (args.style == DECODE_ROPE_HALVES || args.style == DECODE_ROPE_INTERLEAVED)
        && args.rotated_dimensions != 0
        && args.rotated_dimensions.is_multiple_of(2)
        && args.rotated_dimensions <= args.key_length
        && args.rope_table != 0
        && args.rope_table.is_multiple_of(4)
        && line_aligned(args.key)
        && line_aligned(args.query)
        && line_aligned(args.key_norm)
        && line_aligned(args.query_norm)
        && line_aligned(args.open_keys)
        && line_aligned(args.block_keys)
        && line_aligned(args.rotated_query);
    if !valid {
        return STATUS_BAD_ARGUMENTS;
    }
    let key_length = args.key_length as usize;
    let key_bytes = key_length * 4;
    let key_lines = key_length / LANES;
    let row = args.position % args.block_length;
    let completes = row + 1 == args.block_length;
    let complete_blocks = (args.position + 1) / args.block_length;
    let key_units = if completes { key_length } else { key_lines };
    let query_units = if complete_blocks > args.block_count {
        args.query_heads as usize * key_lines
    } else {
        0
    };
    for unit in worker.items(key_units + query_units) {
        // SAFETY: the launcher validated every buffer for the shape and the
        // position, those written disjoint from the rest and from one
        // another; the line that a unit writes belongs to it alone.
        unsafe {
            if unit >= key_units {
                let line = unit - key_units;
                rotate_query_line(args, line / key_lines, line % key_lines);
            } else if completes {
                append_block_key(args, unit);
            } else {
                let source = args.key as usize + unit * LINE;
                let destination = open_block_keys(args, args.position / args.block_length)
                    + row as usize * key_bytes
                    + unit * LINE;
                cache_invalidate(source, LINE);
                load_ps(0, source);
                load_ps(1, source + HIGH_HALF);
                store_ps(0, destination);
                store_ps(1, destination + HIGH_HALF);
                cache_writeback(destination, LINE);
            }
        }
    }
    0
}

/// Address of the open keys of block `block`.
fn open_block_keys(args: &IndexAppendArgs, block: u32) -> usize {
    let rows = (block % args.open_blocks) as usize * (args.block_length as usize - 1);
    args.open_keys as usize + rows * args.key_length as usize * 4
}

/// Writes dimension `dimension` of the key of the block that the token
/// completes.
///
/// # Safety
/// The buffers of `args` must be valid for its shape, and the block key line
/// of the dimension be accessed by no other hart.
unsafe fn append_block_key(args: &IndexAppendArgs, dimension: usize) {
    let block = args.position / args.block_length;
    let first_position = block * args.block_length;
    let mean = MeanRow {
        open: open_block_keys(args, block),
        open_rows: args.block_length as usize - 1,
        last: args.key as usize,
        length: args.key_length as usize,
        // 2^(-log2 L).
        inverse_rows_bits: ONE_BITS - (args.block_length.trailing_zeros() << 23),
    };
    let element = args.block_keys as usize
        + block_key_index(block, dimension as u32, args.key_length) as usize * 4;
    // SAFETY: per the caller. The other elements of the line belong to other
    // blocks, and are read from memory before the line is written.
    unsafe {
        let factor = mean.normalising_factor(args.epsilon_bits, args.inverse_length_bits);
        let value = rotated_element(
            args,
            &mean,
            f32::from_bits(factor),
            args.key_norm,
            first_position,
            dimension,
        );
        cache_invalidate(element, 4);
        write_volatile(element as *mut f32, value);
        cache_writeback(element, 4);
    }
}

/// Writes line `line` of head `head` of the rotated query.
///
/// # Safety
/// The buffers of `args` must be valid for its shape, and the line written
/// be accessed by no other hart.
unsafe fn rotate_query_line(args: &IndexAppendArgs, head: usize, line: usize) {
    let head_bytes = head * args.key_length as usize * 4;
    let query = MeanRow {
        open: 0,
        open_rows: 0,
        last: args.query as usize + head_bytes,
        length: args.key_length as usize,
        inverse_rows_bits: ONE_BITS,
    };
    let destination = args.rotated_query as usize + head_bytes + line * LINE;
    // SAFETY: per the caller; the whole line is written.
    unsafe {
        let factor = query.normalising_factor(args.epsilon_bits, args.inverse_length_bits);
        for lane in 0..LANES {
            let value = rotated_element(
                args,
                &query,
                f32::from_bits(factor),
                args.query_norm,
                args.position,
                line * LANES + lane,
            );
            write_volatile((destination + lane * 4) as *mut f32, value);
        }
        cache_writeback(destination, LINE);
    }
}

/// `DECODE_OPERATOR_BLOCK_SCORES`: the score lines of this worker.
///
/// Registers: the accumulators of one head f0..f3, the operands f4..f9 of
/// [`score_two_dimensions`], zero f10, the scores f12, f13.
pub fn block_scores(args: &BlockScoresArgs, worker: Worker) -> i64 {
    let valid = args.query_heads != 0
        && whole_lines(args.key_length)
        && valid_blocks(
            args.block_length,
            args.block_count,
            args.position,
            args.context,
        )
        && line_aligned(args.rotated_query)
        && line_aligned(args.block_keys)
        && line_aligned(args.scores);
    if !valid {
        return STATUS_BAD_ARGUMENTS;
    }
    let complete_blocks = (args.position + 1) / args.block_length;
    if complete_blocks <= args.block_count {
        return 0;
    }
    let complete_blocks = complete_blocks as usize;
    let key_length = args.key_length as usize;
    let key_bytes = key_length * LINE;
    let query_bytes = key_length * 4;
    for line in worker.items(complete_blocks.div_ceil(LANES)) {
        let keys = args.block_keys as usize + line * key_bytes;
        let scores = args.scores as usize + line * LINE;
        // SAFETY: the launcher validated the block keys and the scores for
        // the blocks of `context`, and the query for every head; the score
        // line belongs to this worker alone. The code between the PS
        // instructions uses no floating point.
        unsafe {
            cache_invalidate(keys, key_bytes);
            cache_invalidate(
                args.rotated_query as usize,
                args.query_heads as usize * query_bytes,
            );
            let mut prefetch =
                RollingPrefetch::start(keys, keys + key_bytes, args.prefetch_lead_bytes as usize);
            broadcast_ps_bits(0, 10);
            broadcast_ps_bits(0, 12);
            broadcast_ps_bits(0, 13);
            for head in 0..args.query_heads as usize {
                let query = args.rotated_query as usize + head * query_bytes;
                for register in 0..4 {
                    broadcast_ps_bits(0, register);
                }
                for dimension in (0..key_length).step_by(2) {
                    // The keys of the later heads are in L2.
                    prefetch.advance(keys + dimension * LINE);
                    score_two_dimensions(keys + dimension * LINE, query + dimension * 4);
                }
                fadd_ps::<0, 0, 2>();
                fadd_ps::<1, 1, 3>();
                fmax_ps::<0, 0, 10>();
                fmax_ps::<1, 1, 10>();
                fadd_ps::<12, 12, 0>();
                fadd_ps::<13, 13, 1>();
            }
            store_ps(12, scores);
            store_ps(13, scores + HIGH_HALF);
            for lane in complete_blocks.saturating_sub(line * LANES)..LANES {
                write_volatile((scores + lane * 4) as *mut u32, NO_SCORE_BITS);
            }
            cache_writeback(scores, LINE);
        }
    }
    0
}

/// Adds to the counter `f{COUNTER}` the lanes of f0 and of f1 that are
/// greater, as signed integers, than those of `f{THRESHOLD}`. FLT.PI sets
/// every bit of a lane that satisfies the comparison, which is -1.
///
/// # Safety
/// f2 and f3 may hold no live value.
#[inline(always)]
unsafe fn count_greater<const THRESHOLD: u8, const COUNTER: u8>() {
    // SAFETY: per the caller.
    unsafe {
        flt_pi::<2, THRESHOLD, 0>();
        flt_pi::<3, THRESHOLD, 1>();
        sub_pi::<COUNTER, COUNTER, 2>();
        sub_pi::<COUNTER, COUNTER, 3>();
    }
}

/// The number of scores in the lines `lines` of the scores that are greater,
/// as signed integers, than each of `thresholds`, added to `counts`.
///
/// Registers: the scores f0, f1; the thresholds f8..f15; the counters
/// f16..f23.
///
/// # Safety
/// The score lines must be readable and written by no hart meanwhile.
unsafe fn count_scores_above(
    scores: usize,
    lines: core::ops::Range<usize>,
    thresholds: &[u32; LANES / 2],
    counts: &mut [u32; LANES / 2],
) {
    if lines.is_empty() {
        return;
    }
    let mut line_buffer = LineBuffer::new();
    // SAFETY: per the caller.
    unsafe {
        for (index, &threshold) in thresholds.iter().enumerate() {
            broadcast_ps_bits(threshold, 8 + index as u8);
            broadcast_ps_bits(0, 16 + index as u8);
        }
        for line in lines {
            load_ps(0, scores + line * LINE);
            load_ps(1, scores + line * LINE + HIGH_HALF);
            count_greater::<8, 16>();
            count_greater::<9, 17>();
            count_greater::<10, 18>();
            count_greater::<11, 19>();
            count_greater::<12, 20>();
            count_greater::<13, 21>();
            count_greater::<14, 22>();
            count_greater::<15, 23>();
        }
        for (index, count) in counts.iter_mut().enumerate() {
            let address = line_buffer.address();
            store_ps(16 + index as u8, address);
            for lane in 0..8 {
                *count += core::ptr::read_volatile((address + lane * 4) as *const u32);
            }
        }
    }
}

/// The complete blocks among the 16 of score line `own_line` whose rank is
/// below `block_count`, one bit each. `score_lines` lines hold the scores of
/// the complete blocks; the remaining lanes hold a negative number.
///
/// # Safety
/// As for [`count_scores_above`], for `score_lines` lines, of which
/// `own_line` is one.
unsafe fn blocks_of_least_rank(
    scores: usize,
    score_lines: usize,
    own_line: usize,
    block_count: u32,
) -> u32 {
    let mut own = [0_u32; LANES];
    for (lane, score) in own.iter_mut().enumerate() {
        // SAFETY: per the caller.
        *score = unsafe { *((scores + own_line * LINE + lane * 4) as *const u32) };
    }
    let mut selected = 0;
    for half in 0..2 {
        let first = half * LANES / 2;
        let mut counts = [0_u32; LANES / 2];
        // An earlier block precedes at an equal score: `other >= own` is
        // `other > own - 1`.
        let mut thresholds = [0_u32; LANES / 2];
        for (threshold, &score) in thresholds.iter_mut().zip(&own[first..]) {
            *threshold = score.wrapping_sub(1);
        }
        // SAFETY: per the caller.
        unsafe { count_scores_above(scores, 0..own_line, &thresholds, &mut counts) };
        thresholds.copy_from_slice(&own[first..first + LANES / 2]);
        // SAFETY: per the caller.
        unsafe { count_scores_above(scores, own_line + 1..score_lines, &thresholds, &mut counts) };
        for (index, count) in counts.iter().enumerate() {
            let lane = first + index;
            let score = own[lane] as i32;
            let mut rank = *count;
            for (other_lane, &other) in own.iter().enumerate() {
                let other = other as i32;
                rank += u32::from(other > score || (other == score && other_lane < lane));
            }
            if score >= 0 && rank < block_count {
                selected |= 1 << lane;
            }
        }
    }
    selected
}

/// `DECODE_OPERATOR_BLOCK_SELECT`: the mask lines of this worker.
pub fn block_select(args: &BlockSelectArgs, worker: Worker) -> i64 {
    let valid = valid_blocks(
        args.block_length,
        args.block_count,
        args.position,
        args.context,
    ) && line_aligned(args.scores)
        && line_aligned(args.selection);
    if !valid {
        return STATUS_BAD_ARGUMENTS;
    }
    let block_length = args.block_length as usize;
    let tokens = args.position as usize + 1;
    let complete_blocks = tokens / block_length;
    let mask_lines = tokens.div_ceil(LANES * block_length);
    let score_lines = complete_blocks.div_ceil(LANES);
    let ranked = complete_blocks > args.block_count as usize;
    let scores = args.scores as usize;
    if worker.shire as usize * MINIONS_PER_SHIRE as usize >= mask_lines {
        return 0;
    }
    if ranked {
        // SAFETY: the launcher validated the scores for the blocks of
        // `context`. No hart writes them during the operator, so that no
        // line is dirty. Every worker of a shire with a mask line reaches
        // the barrier once, and those of the other shires never.
        unsafe {
            for line in (worker.minion as usize..score_lines).step_by(MINIONS_PER_SHIRE as usize) {
                cache_invalidate(scores + line * LINE, LINE);
            }
            if !wait_shire(worker.shire) {
                return STATUS_BARRIER_TIMEOUT;
            }
            // Only the L1 of this hart may still hold an earlier copy.
            cache_invalidate_to(CacheDest::L2, scores, score_lines * LINE);
        }
    }
    for line in worker.items(mask_lines) {
        // The selected blocks among those of this line.
        let own_complete = complete_blocks.saturating_sub(line * LANES).min(LANES);
        let selected = if !ranked {
            (1_u32 << own_complete) - 1
        } else if own_complete == 0 {
            0
        } else {
            // SAFETY: as above; the line holds a complete block, so it is
            // below `score_lines`.
            unsafe { blocks_of_least_rank(scores, score_lines, line, args.block_count) }
        };
        let mut masks = [0_u16; LINE / 2];
        let mut mark = |block: usize, members: u32| {
            let offset = block * block_length;
            masks[offset / LANES] |= (members << (offset % LANES)) as u16;
        };
        for block in 0..LANES {
            if selected & 1 << block != 0 {
                mark(block, (1 << block_length) - 1);
            }
        }
        // The tokens of the incomplete last block.
        if complete_blocks / LANES == line {
            mark(complete_blocks % LANES, (1 << (tokens % block_length)) - 1);
        }
        let destination = args.selection as usize + line * LINE;
        // SAFETY: the launcher validated the selection for `context`, and
        // the line belongs to this worker alone; the whole line is written.
        unsafe {
            for (index, &mask) in masks.iter().enumerate() {
                write_volatile((destination + index * 2) as *mut u16, mask);
            }
            cache_writeback(destination, LINE);
        }
    }
    0
}
