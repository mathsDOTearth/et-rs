//! Attention of one query per head over the key/value cache, for decoding.
//!
//! The positions `0 .. n` are taken in blocks of 16, and the blocks in
//! chunks of `chunk_blocks` (one chunk of every block when it is zero); there
//! are `S` chunks (`et_llm::abi::decode_attention_chunks`). Each pair of a
//! query head `h` and a chunk `c`, over positions `t0 .. t1`, is one item,
//! computed by the worker that `et_llm::abi::decode_attention_worker` names,
//! from key/value head `k = h / (query_heads / kv_heads)`:
//!
//! ```text
//! s[t]    = (q_h . K_k[t]) scale log2(e)             16 positions per block
//! s[t]    = -inf                  for t1 <= t < t0 + 16 (blocks of c)
//! m       = max_t s[t]
//! p[t]    = 2^(s[t] - m);  l = sum_t p[t]            FEXP.PS
//! o       = sum_t p[t] V_k[t]
//! ```
//!
//! The scores and probabilities occupy the chunk's lines of the head's score
//! region. Keys are stored transposed in blocks of 16 positions, so that
//! block `b` contributes, for each dimension `j`, the product of the
//! broadcast `q[j]` with line `(b, j)`: the 16 scores of the block
//! accumulate in the lanes of one register pair, with no reduction across
//! lanes. Values are stored by position; output line `r` accumulates `p[t]`
//! (broadcast) times line `r` of value row `t`. The output lines are
//! accumulated four at a time (64 dimensions, two lines of an f16 value row
//! or four of an f32 row), and the remainder one at a time, in one pass over
//! the positions each, so that each line of a value row is loaded once per
//! item.
//!
//! In an f16 cache (`cache_format` `DECODE_CACHE_F16`) a key dimension of a
//! block, and a group of 16 dimensions of a value row, occupy 32 bytes, word
//! `i` holding element `i` in its low half and element `8 + i` in its high
//! half. One load, a shift of the words right by 16 and two conversions
//! (FCVT.PS.F16 converts the low half of each word) give the two registers
//! of the f32 layout, so the arithmetic is that of the f32 cache. The
//! queries, scores, records and output are f32 in either format.
//!
//! With one chunk the item writes `o FRCP(l)` to the output. Otherwise it
//! publishes `m`, `l` and `o` in its record, writes the record back to L3
//! and then raises the record's flag (the launch epoch, written in
//! L3). When every item of the worker has been published, the worker of item
//! `(h, c)` combines output lines `r = c, c + S, ..` of head `h`: it polls
//! the flags of the `S` records of the head in L3, invalidates the lines it
//! reads, and accumulates over `c'`, with running maximum `M`, sum `L` and
//! output line `O`,
//!
//! ```text
//! M' = max(M, m_c');  L = L 2^(M - M') + l_c' 2^(m_c' - M');
//! O = O 2^(M - M') + o_c',r 2^(m_c' - M');  M = M'
//! ```
//!
//! starting from the record of chunk 0, and writes `O FRCP(L)`. No worker
//! waits before it has published all of its items, so no wait is circular.
//! Between polls the worker pauses (see [`polling`](crate::polling)), since
//! continuous polling can stall the shire that computes a late chunk. A
//! flag not seen within the timeout leaves the worker's remaining output
//! lines unwritten and the launch returns `STATUS_COMBINE_TIMEOUT`.
//!
//! With a nonzero `prefetch_lead_bytes`, each item of the scope
//! `prefetch_scope` (that of every query head, or with
//! `DECODE_ATTENTION_PREFETCH_FIRST_HEAD` only that of the first head of
//! each group, whose other heads read the same lines on the same shire),
//! after invalidating its keys and values, requests them by PrefetchVA to
//! L2 in prefetches of 16 lines ([`RollingPrefetch`]): before each group of
//! 16 dimensions of a key block, the keys to at least the lead beyond the
//! group. With `value_prefetch` `DECODE_ATTENTION_VALUES_WITH_SCORES` the
//! values are requested at the same points, to the same offset from the
//! item's first value row; the key and value bytes of an item are equal but
//! for a final partial block, in either format, so the value requests keep
//! pace with the keys, and the remaining value rows are requested when the
//! scores are complete. With `DECODE_ATTENTION_VALUES_WITH_OUTPUT` they are
//! requested during the first pass over the positions of the output, before
//! each pair of positions to at least the lead beyond the pair's rows. No
//! prefetch is awaited, and the caches are not written during the operator,
//! so a line prefetched by one hart and invalidated by another is reloaded
//! on demand.
//!
//! With a `selection`, the positions attended to are those of its mask, and
//! `0 .. n` above is replaced by them ([`Attended`]). The chunks remain
//! ranges of the cache, so that an item reads the masks of its own chunk
//! alone. The scores are computed for the cache blocks that hold a position
//! of the selection, in runs of consecutive blocks, and the output is
//! accumulated over runs of consecutive positions; the lines of the caches
//! and scores outside these runs are not read. Each run is prefetched by a
//! prefetch of its own, begun before the preceding run is processed, and
//! the values always during the first pass of the output. A chunk without a
//! position of the selection publishes `m = -1e30` and zeros for `l` and
//! `o`, whose weight in the combination is zero; a minimum of `-inf` would
//! give the difference of two infinities there.
//!
//! # Batches of tokens
//!
//! `DECODE_OPERATOR_ATTENTION_BATCH` ([`attention_batch`]) computes these
//! attentions for each token `t` of a batch, over `n_t = first_positions + t`
//! positions, in one phase. An item is then a query head, a chunk and a
//! token, dealt in contiguous ranges of the order (key/value head, chunk,
//! token, query head of the group) by `et_llm::abi::AttentionBatchItems`, so
//! that a shire reads the keys and values of few chunks and holds them in L2
//! for the items of many tokens. Items, records and combinations are computed
//! by the same functions as those of one token, with a score region and
//! records for each query head of each token. Without a selection, a worker
//! invalidates the keys and values of a chunk once, to the positions of the
//! last token, before the first of its items that read them, and not for each
//! item.
//!
//! # Registers
//!
//! Registers of an item: scores f0..f3 (two accumulator pairs, for even and
//! odd dimensions), keys f4..f7, broadcast queries f8, f9; output of four
//! lines f0..f7 (a pair per line), or of one line f0..f3 (two pairs, for even
//! and odd positions), broadcast probabilities f10, f11, values f12..f19 and
//! f22..f29 (of one line f12..f15); the scale f31; the maximum f20; the sum
//! f21, or its reciprocal. Registers of a combination: `O` f0, f1; `M` f20; `L` f21;
//! `m_c'` f2; `l_c'` f3; `M'` f4; the factors `2^(M - M')` f5 and
//! `2^(m_c' - M')` f6; `o_c',r` f7, f8.

use core::ops::Range;
use core::ptr::{read_volatile, write_volatile};

use et_kernel::cache::{
    CacheDest, cache_invalidate, cache_invalidate_to, cache_writeback, cache_writeback_to,
};
use et_kernel::simd::{
    broadcast_ps_bits, fadd_ps, fexp_ps, fmax_ps, fmul_ps, frcp_ps, fsub_ps, load_ps, store_ps,
};
use et_kernel::timestamp;
use et_llm::abi::{
    ATTENTION_BATCH_RECORDS, AttentionBatchArgs, AttentionBatchItems,
    DECODE_ATTENTION_PREFETCH_EVERY_HEAD, DECODE_ATTENTION_PREFETCH_FIRST_HEAD,
    DECODE_ATTENTION_VALUES_WITH_OUTPUT, DECODE_ATTENTION_VALUES_WITH_SCORES, DECODE_BLOCK,
    DECODE_CACHE_F16, DECODE_CACHE_F32, DECODE_OPERATOR_ATTENTION, DecodeAttentionArgs,
    DecodeAttentionItems, MATMUL_MAX_TOKENS, attention_batch_record_offset,
    attention_batch_scores_offset, decode_attention_chunks, decode_attention_record_lines,
    decode_attention_record_offset, decode_attention_scores_offset, selection_block_length_allowed,
    selection_mask_offset,
};

use crate::isa::{LineBuffer, fp_asm, reduce_lanes_ps};
#[cfg(not(feature = "attention-timing"))]
use crate::polling::pause_before_next_poll;
use crate::polling::raise_flag;
use crate::prefetch::RollingPrefetch;
use crate::{
    HIGH_HALF, LINE, STATUS_BAD_ARGUMENTS, STATUS_COMBINE_TIMEOUT, Worker, line_aligned,
    line_strides, whole_lines,
};

/// Bit pattern of f32 negative infinity.
const NEGATIVE_INFINITY_BITS: u32 = 0xFF80_0000;
/// Bit pattern of the f32 `-1e30`: the maximum of a chunk without a position
/// attended to, below every score.
const EMPTY_MAXIMUM_BITS: u32 = (-1e30_f32).to_bits();
/// Positions of one block, and lanes of one line.
const BLOCK: usize = DECODE_BLOCK as usize;
/// Output lines accumulated together in one pass over the positions of an
/// item: 64 dimensions, two lines of an f16 value row or four of an f32
/// row.
const TILE_LINES: usize = 4;

/// Whether `args` are such as the launcher issues, but for the epoch.
fn arguments_allowed(args: &DecodeAttentionArgs) -> bool {
    args.n_shires != 0
        && args.kv_heads != 0
        && args.query_heads != 0
        && args.query_heads.is_multiple_of(args.kv_heads)
        && whole_lines(args.head_dim)
        && whole_lines(args.context)
        && args.positions != 0
        && args.positions <= args.context
        && (args.cache_format == DECODE_CACHE_F32 || args.cache_format == DECODE_CACHE_F16)
        && (args.prefetch_scope == DECODE_ATTENTION_PREFETCH_EVERY_HEAD
            || args.prefetch_scope == DECODE_ATTENTION_PREFETCH_FIRST_HEAD)
        && (args.value_prefetch == DECODE_ATTENTION_VALUES_WITH_SCORES
            || args.value_prefetch == DECODE_ATTENTION_VALUES_WITH_OUTPUT)
        && line_aligned(args.query)
        && line_aligned(args.key_cache)
        && line_aligned(args.value_cache)
        && line_aligned(args.output)
        && line_aligned(args.workspace)
        && (args.selection == 0
            || (line_aligned(args.selection)
                && selection_block_length_allowed(args.selection_block_length)))
}

/// The workspace of the items of one query head, of one token.
#[derive(Clone, Copy)]
struct HeadWorkspace {
    /// Address of the head's score region: that of the score of position 0.
    scores: usize,
    /// Address of the record of chunk 0, which those of the further chunks
    /// follow.
    records: usize,
}

impl HeadWorkspace {
    /// Address of the record of chunk `chunk`.
    #[inline(always)]
    fn record(&self, chunk: u32, head_dim: u32) -> usize {
        self.records + chunk as usize * decode_attention_record_lines(head_dim) as usize * LINE
    }
}

/// `DECODE_OPERATOR_ATTENTION`: the items of this worker, then, when the
/// positions form more than one chunk, the output lines it combines.
pub fn decode_attention(args: &DecodeAttentionArgs, worker: Worker) -> i64 {
    let chunks = decode_attention_chunks(args.positions, args.chunk_blocks);
    if !arguments_allowed(args) || (chunks > 1 && args.epoch == 0) {
        return STATUS_BAD_ARGUMENTS;
    }
    if worker.shire >= args.n_shires {
        return 0;
    }
    let items = DecodeAttentionItems::new(
        worker.shire,
        worker.minion,
        chunks,
        args.query_heads,
        args.kv_heads,
        args.n_shires,
    );
    let workspace = |head| HeadWorkspace {
        scores: args.workspace as usize
            + decode_attention_scores_offset(head, args.head_dim, args.context) as usize,
        records: args.workspace as usize
            + decode_attention_record_offset(head, 0, args.head_dim, args.context) as usize,
    };
    for (head, chunk) in items.clone() {
        // SAFETY: the launcher validated the buffers for the shape and
        // format; the item's lines of the score region, its record and, with
        // one chunk, the head's output belong to this worker alone.
        unsafe {
            if args.cache_format == DECODE_CACHE_F16 {
                attend_one_chunk::<true>(args, workspace(head), head, chunk, chunks, false);
            } else {
                attend_one_chunk::<false>(args, workspace(head), head, chunk, chunks, false);
            }
        }
    }
    if chunks == 1 {
        return 0;
    }
    let output_lines = args.head_dim / DECODE_BLOCK;
    for (head, chunk) in items {
        if chunk < output_lines {
            // SAFETY: as above; the output lines `chunk, chunk + chunks, ..`
            // of the head are combined by this worker alone, and every record
            // is published by its own worker without waiting.
            if !unsafe { combine_output_lines(args, workspace(head), head, chunk, chunks) } {
                return STATUS_COMBINE_TIMEOUT;
            }
        }
    }
    0
}

/// The arguments of the attention of token `token` of a batch alone. The
/// offsets of its workspace are not those of `DecodeAttentionArgs`.
fn token_arguments(args: &AttentionBatchArgs, token: u32) -> DecodeAttentionArgs {
    let selection = if args.selection == 0 {
        0
    } else {
        args.selection + u64::from(token) * u64::from(args.selection_stride)
    };
    DecodeAttentionArgs {
        operator: DECODE_OPERATOR_ATTENTION,
        n_shires: args.n_shires,
        query: args.query + u64::from(token) * u64::from(args.query_stride),
        key_cache: args.key_cache,
        value_cache: args.value_cache,
        output: args.output + u64::from(token) * u64::from(args.output_stride),
        workspace: args.workspace,
        query_heads: args.query_heads,
        kv_heads: args.kv_heads,
        head_dim: args.head_dim,
        positions: args.first_positions + token,
        context: args.context,
        scale_log2_bits: args.scale_log2_bits,
        chunk_blocks: args.chunk_blocks,
        epoch: args.epoch,
        prefetch_lead_bytes: args.prefetch_lead_bytes,
        cache_format: args.cache_format,
        prefetch_scope: args.prefetch_scope,
        value_prefetch: args.value_prefetch,
        selection,
        selection_block_length: args.selection_block_length,
        reserved: 0,
    }
}

/// `DECODE_OPERATOR_ATTENTION_BATCH`: the items of this worker, of every
/// token, then the output lines it combines of the tokens whose positions
/// form more than one chunk.
pub fn attention_batch(args: &AttentionBatchArgs, worker: Worker) -> i64 {
    if args.tokens == 0
        || args.tokens > MATMUL_MAX_TOKENS
        || args.first_positions.checked_add(args.tokens - 1).is_none()
        || !line_strides(&[args.query_stride, args.output_stride, args.selection_stride])
        || u64::from(args.output_stride)
            < u64::from(args.query_heads) * u64::from(args.head_dim) * 4
        || args.first_positions == 0
        || !arguments_allowed(&token_arguments(args, args.tokens - 1))
    {
        return STATUS_BAD_ARGUMENTS;
    }
    let last_positions = args.first_positions + args.tokens - 1;
    let chunks = decode_attention_chunks(last_positions, args.chunk_blocks);
    let records = u64::from(args.tokens) * u64::from(args.query_heads) * u64::from(chunks);
    if records > u64::from(u32::MAX)
        || (chunks > 1 && (args.epoch == 0 || records > u64::from(ATTENTION_BATCH_RECORDS)))
    {
        return STATUS_BAD_ARGUMENTS;
    }
    if worker.shire >= args.n_shires {
        return 0;
    }
    let items = AttentionBatchItems::new(
        worker.shire,
        worker.minion,
        chunks,
        args.tokens,
        args.query_heads,
        args.kv_heads,
        args.n_shires,
    );
    let workspace = |token: u32, head: u32| {
        let region = token * args.query_heads + head;
        // Without a split no record is used, and `region` may exceed them.
        let record = if chunks == 1 { 0 } else { region * chunks };
        HeadWorkspace {
            scores: args.workspace as usize
                + attention_batch_scores_offset(region, args.head_dim, last_positions) as usize,
            records: args.workspace as usize
                + attention_batch_record_offset(record, args.head_dim) as usize,
        }
    };
    let group = args.query_heads / args.kv_heads;
    // The key/value head and chunk whose keys and values this worker has
    // invalidated, those of the positions of every token.
    let mut invalidated = None;
    for item in items.clone() {
        let token_args = token_arguments(args, item.token);
        let token_chunks = decode_attention_chunks(token_args.positions, args.chunk_blocks);
        if item.chunk >= token_chunks {
            continue;
        }
        let pair = (item.query_head / group, item.chunk);
        let whole_chunks = args.selection == 0;
        if whole_chunks && invalidated != Some(pair) {
            // SAFETY: the launcher validated the caches, which no hart writes
            // during the operator.
            unsafe { invalidate_chunk(args, pair.0, pair.1, last_positions, chunks) };
            invalidated = Some(pair);
        }
        let head_workspace = workspace(item.token, item.query_head);
        // SAFETY: as in `decode_attention`: the item's scores, record and,
        // with one chunk, output belong to this worker alone.
        unsafe {
            if args.cache_format == DECODE_CACHE_F16 {
                attend_one_chunk::<true>(
                    &token_args,
                    head_workspace,
                    item.query_head,
                    item.chunk,
                    token_chunks,
                    whole_chunks,
                );
            } else {
                attend_one_chunk::<false>(
                    &token_args,
                    head_workspace,
                    item.query_head,
                    item.chunk,
                    token_chunks,
                    whole_chunks,
                );
            }
        }
    }
    if chunks == 1 {
        return 0;
    }
    let output_lines = args.head_dim / DECODE_BLOCK;
    for item in items {
        let token_args = token_arguments(args, item.token);
        let token_chunks = decode_attention_chunks(token_args.positions, args.chunk_blocks);
        if token_chunks > 1 && item.chunk < token_chunks && item.chunk < output_lines {
            let head_workspace = workspace(item.token, item.query_head);
            // SAFETY: as in `decode_attention`.
            let combined = unsafe {
                combine_output_lines(
                    &token_args,
                    head_workspace,
                    item.query_head,
                    item.chunk,
                    token_chunks,
                )
            };
            if !combined {
                return STATUS_COMBINE_TIMEOUT;
            }
        }
    }
    0
}

/// Invalidates the keys and values of chunk `chunk`, of `chunks` chunks of
/// `positions` positions, of key/value head `kv_head`.
///
/// # Safety
/// The caches of `args` must be valid for its shape and format, and hold no
/// line written by this shire and not written back.
unsafe fn invalidate_chunk(
    args: &AttentionBatchArgs,
    kv_head: u32,
    chunk: u32,
    positions: u32,
    chunks: u32,
) {
    let element_bytes = if args.cache_format == DECODE_CACHE_F16 {
        2
    } else {
        4
    };
    let row_bytes = args.head_dim as usize * element_bytes;
    let all_blocks = (positions as usize).div_ceil(BLOCK);
    let chunk_blocks = if chunks == 1 {
        all_blocks
    } else {
        args.chunk_blocks as usize
    };
    let first = chunk as usize * chunk_blocks * BLOCK;
    let end = first + chunk_blocks * BLOCK;
    let cache_row = kv_head as usize * args.context as usize + first;
    // SAFETY: per the caller. The keys lie in whole blocks, the values in
    // rows, both of `row_bytes` for each position.
    unsafe {
        cache_invalidate(
            args.key_cache as usize + cache_row * row_bytes,
            (end.min(all_blocks * BLOCK) - first) * row_bytes,
        );
        cache_invalidate(
            args.value_cache as usize + cache_row * row_bytes,
            (end.min(positions as usize) - first) * row_bytes,
        );
    }
}

/// The positions of one chunk that an item attends to, relative to the first
/// position of the chunk: all of them, or those of a selection.
struct Attended {
    /// Address of the masks of the selection; zero for every position.
    masks: usize,
    /// Tokens of a block of the selection; one without a selection.
    block_length: usize,
    /// Binary logarithm of `block_length`.
    block_shift: u32,
    /// First cache block of the chunk.
    first_block: usize,
    /// Cache blocks of the chunk; nonzero.
    blocks: usize,
    /// Positions of the chunk, the last of them in the last block.
    positions: usize,
}

impl Attended {
    /// Every bit of a mask.
    const FULL: u32 = 0xFFFF;

    /// Address of the mask of block `block` of the chunk:
    /// `et_llm::abi::selection_mask_offset`, with the division replaced by
    /// a shift.
    #[inline(always)]
    fn mask_address(&self, block: usize) -> usize {
        let cache_block = self.first_block + block;
        self.masks
            + (cache_block >> self.block_shift) * LINE
            + (cache_block & (self.block_length - 1)) * 2
    }

    /// Invalidates the lines of the chunk's masks, if there is a selection.
    ///
    /// # Safety
    /// The selection must be valid for the chunk, and written by no hart
    /// during the operator.
    unsafe fn invalidate(&self) {
        if self.masks != 0 {
            let first = self.mask_address(0);
            let last = self.mask_address(self.blocks - 1);
            // SAFETY: per the caller.
            unsafe { cache_invalidate(first, last + 2 - first) };
        }
    }

    /// The positions of block `block`, below `blocks`, that are attended to,
    /// one bit each.
    ///
    /// # Safety
    /// As for [`Attended::invalidate`], which must precede.
    #[inline(always)]
    unsafe fn mask(&self, block: usize) -> u32 {
        let remaining = self.positions - block * BLOCK;
        let present = if remaining >= BLOCK {
            Self::FULL
        } else {
            (1 << remaining) - 1
        };
        if self.masks == 0 {
            present
        } else {
            // SAFETY: per the caller.
            present & u32::from(unsafe { *(self.mask_address(block) as *const u16) })
        }
    }

    /// The first run of consecutive blocks, at or after `from`, that each
    /// hold a position attended to.
    ///
    /// # Safety
    /// As for [`Attended::mask`].
    unsafe fn block_run(&self, from: usize) -> Option<Range<usize>> {
        if self.masks == 0 {
            return (from < self.blocks).then_some(from..self.blocks);
        }
        // SAFETY: per the caller; every block is below `blocks`.
        unsafe {
            let start = (from..self.blocks).find(|&block| self.mask(block) != 0)?;
            let end = (start..self.blocks)
                .find(|&block| self.mask(block) == 0)
                .unwrap_or(self.blocks);
            Some(start..end)
        }
    }

    /// The first run of consecutive positions attended to, at or after
    /// `from`.
    ///
    /// # Safety
    /// As for [`Attended::mask`].
    unsafe fn position_run(&self, from: usize) -> Option<Range<usize>> {
        if from >= self.positions {
            return None;
        }
        if self.masks == 0 {
            return Some(from..self.positions);
        }
        // SAFETY: per the caller; every block is below `blocks`.
        unsafe {
            let mut block = from / BLOCK;
            let mut members = self.mask(block) & (Self::FULL << (from % BLOCK));
            while members == 0 {
                block += 1;
                if block >= self.blocks {
                    return None;
                }
                members = self.mask(block);
            }
            let first = members.trailing_zeros() as usize;
            let start = block * BLOCK + first;
            let mut gaps = !self.mask(block) & Self::FULL & (Self::FULL << first);
            while gaps == 0 {
                block += 1;
                if block >= self.blocks {
                    return Some(start..self.positions);
                }
                gaps = !self.mask(block) & Self::FULL;
            }
            Some(start..block * BLOCK + gaps.trailing_zeros() as usize)
        }
    }
}

/// Computes chunk `chunk` of query head `head`, of `chunks` chunks: with
/// one chunk, the head's output; otherwise the chunk's record, published
/// under the launch epoch. The scores and record lie in `workspace`, not at
/// offsets from that of `args`. The caches hold f16 elements if `F16`, f32
/// otherwise; their lines are invalidated unless `caches_invalidated`.
///
/// # Safety
/// The buffers of `args` and `workspace` must be valid for the shape and
/// format, and no other hart may access the chunk's lines of the head's score
/// region, its record or, with one chunk, the head's output. With
/// `caches_invalidated`, this hart must have invalidated the chunk's keys and
/// values during the operator.
unsafe fn attend_one_chunk<const F16: bool>(
    args: &DecodeAttentionArgs,
    workspace: HeadWorkspace,
    head: u32,
    chunk: u32,
    chunks: u32,
    caches_invalidated: bool,
) {
    let head_dim = args.head_dim as usize;
    let context = args.context as usize;
    let all_blocks = (args.positions as usize).div_ceil(BLOCK);
    let chunk_blocks = if chunks == 1 {
        all_blocks
    } else {
        args.chunk_blocks as usize
    };
    let first_block = chunk as usize * chunk_blocks;
    let blocks = chunk_blocks.min(all_blocks - first_block);
    let first_position = first_block * BLOCK;
    let positions = (args.positions as usize).min(first_position + blocks * BLOCK) - first_position;
    let group = args.query_heads / args.kv_heads;
    let kv_head = (head / group) as usize;

    let element_bytes = if F16 { 2 } else { 4 };
    // A query or output row (f32), a value row, and one dimension of a key
    // block, which is also one group of 16 dimensions of a value row.
    let row_bytes = head_dim * 4;
    let value_row_bytes = head_dim * element_bytes;
    let dimension_bytes = BLOCK * element_bytes;
    let query = args.query as usize + head as usize * row_bytes;
    let keys = args.key_cache as usize
        + kv_head * context * value_row_bytes
        + first_block * head_dim * dimension_bytes;
    let values = args.value_cache as usize + (kv_head * context + first_position) * value_row_bytes;
    let block_key_bytes = head_dim * dimension_bytes;
    let selected = args.selection != 0;
    let block_length = if selected {
        args.selection_block_length
    } else {
        1
    };
    let attended = Attended {
        masks: args.selection as usize,
        block_length: block_length as usize,
        block_shift: block_length.trailing_zeros(),
        first_block,
        blocks,
        positions,
    };
    debug_assert!(
        !selected
            || attended.mask_address(0)
                == args.selection as usize
                    + selection_mask_offset(first_block as u32, block_length) as usize
    );
    let prefetches =
        args.prefetch_scope == DECODE_ATTENTION_PREFETCH_EVERY_HEAD || head.is_multiple_of(group);
    let prefetch_lead = if prefetches {
        args.prefetch_lead_bytes as usize
    } else {
        0
    };
    let scores = workspace.scores + first_position * 4;
    let mut line_buffer = LineBuffer::new();
    #[cfg(feature = "attention-timing")]
    let delay = timing::delay_late_chunk(args.epoch, chunk, chunks);
    #[cfg(feature = "attention-timing")]
    let started = timestamp();

    // SAFETY: the caller guarantees the buffers; the code between the PS
    // instructions uses no floating point.
    unsafe {
        cache_invalidate(query, row_bytes);
        attended.invalidate();
        let first_blocks = attended.block_run(0);
        let first_positions = attended.position_run(0);
        let mut run = first_blocks.clone();
        while let Some(run_blocks) = run {
            if !caches_invalidated {
                cache_invalidate(
                    keys + run_blocks.start * block_key_bytes,
                    run_blocks.len() * block_key_bytes,
                );
            }
            cache_invalidate(scores + run_blocks.start * LINE, run_blocks.len() * LINE);
            run = attended.block_run(run_blocks.end);
        }
        let mut run = if caches_invalidated {
            None
        } else {
            first_positions.clone()
        };
        while let Some(run_positions) = run {
            cache_invalidate(
                values + run_positions.start * value_row_bytes,
                run_positions.len() * value_row_bytes,
            );
            run = attended.position_run(run_positions.end);
        }
        let prefetch_keys = |run: &Option<Range<usize>>| {
            let (start, end, lead) = match run {
                Some(blocks) => (blocks.start, blocks.end, prefetch_lead),
                None => (0, 0, 0),
            };
            RollingPrefetch::start(
                keys + start * block_key_bytes,
                keys + end * block_key_bytes,
                lead,
            )
        };
        let prefetch_values = |run: &Option<Range<usize>>| {
            let (start, end, lead) = match run {
                Some(positions) => (positions.start, positions.end, prefetch_lead),
                None => (0, 0, 0),
            };
            RollingPrefetch::start(
                values + start * value_row_bytes,
                values + end * value_row_bytes,
                lead,
            )
        };
        let mut key_prefetch = prefetch_keys(&first_blocks);
        // Without a selection there is one run, and the offset of a key from
        // `keys` is that of its value request from `values`.
        let values_with_scores =
            args.value_prefetch == DECODE_ATTENTION_VALUES_WITH_SCORES && !selected;
        let mut value_prefetch = prefetch_values(if values_with_scores {
            &first_positions
        } else {
            &None
        });

        // s = (q . K) scale log2(e), 16 positions at a time.
        broadcast_ps_bits(args.scale_log2_bits, 31);
        let mut run = first_blocks.clone();
        while let Some(run_blocks) = run {
            run = attended.block_run(run_blocks.end);
            let next_key_prefetch = prefetch_keys(&run);
            for block in run_blocks {
                for register in 0..4 {
                    broadcast_ps_bits(0, register);
                }
                let block_keys = keys + block * block_key_bytes;
                for group in (0..head_dim).step_by(BLOCK) {
                    let group_keys = block_keys + group * dimension_bytes;
                    key_prefetch.advance(group_keys);
                    value_prefetch.advance(values + (group_keys - keys));
                    for dimension in (group..group + BLOCK).step_by(2) {
                        let dimension_keys = block_keys + dimension * dimension_bytes;
                        if F16 {
                            score_two_dimensions_f16(dimension_keys, query + dimension * 4);
                        } else {
                            score_two_dimensions(dimension_keys, query + dimension * 4);
                        }
                    }
                }
                fadd_ps::<0, 0, 2>();
                fadd_ps::<1, 1, 3>();
                fmul_ps::<0, 0, 31>();
                fmul_ps::<1, 1, 31>();
                store_ps(0, scores + block * LINE);
                store_ps(1, scores + block * LINE + HIGH_HALF);
                // Positions of the block that are not attended to: those
                // beyond the last, and those of blocks not selected.
                let mut excluded = !attended.mask(block) & Attended::FULL;
                while excluded != 0 {
                    let position = block * BLOCK + excluded.trailing_zeros() as usize;
                    write_volatile((scores + position * 4) as *mut u32, NEGATIVE_INFINITY_BITS);
                    excluded &= excluded - 1;
                }
            }
            key_prefetch = next_key_prefetch;
        }
        value_prefetch.finish();
        // Otherwise the value rows are requested from here, ahead of the
        // first pass over the positions.
        if !values_with_scores {
            value_prefetch = prefetch_values(&first_positions);
        }

        // m = max_t s[t], into every lane of f20.
        let maximum_floor = if first_blocks.is_some() {
            NEGATIVE_INFINITY_BITS
        } else {
            EMPTY_MAXIMUM_BITS
        };
        broadcast_ps_bits(maximum_floor, 0);
        broadcast_ps_bits(maximum_floor, 1);
        let mut run = first_blocks.clone();
        while let Some(run_blocks) = run {
            run = attended.block_run(run_blocks.end);
            for block in run_blocks {
                load_ps(2, scores + block * LINE);
                load_ps(3, scores + block * LINE + HIGH_HALF);
                fmax_ps::<0, 0, 2>();
                fmax_ps::<1, 1, 3>();
            }
        }
        fmax_ps::<0, 0, 1>();
        reduce_lanes_ps::<20, 0, 1, false>(&mut line_buffer);

        // p[t] = 2^(s[t] - m), in place; l = sum_t p[t], into every lane of
        // f21.
        broadcast_ps_bits(0, 4);
        broadcast_ps_bits(0, 5);
        let mut run = first_blocks.clone();
        while let Some(run_blocks) = run {
            run = attended.block_run(run_blocks.end);
            for block in run_blocks {
                let line = scores + block * LINE;
                load_ps(2, line);
                load_ps(3, line + HIGH_HALF);
                fsub_ps::<2, 2, 20>();
                fsub_ps::<3, 3, 20>();
                fexp_ps(2);
                fexp_ps(3);
                store_ps(2, line);
                store_ps(3, line + HIGH_HALF);
                fadd_ps::<4, 4, 2>();
                fadd_ps::<5, 5, 3>();
            }
        }
        fadd_ps::<4, 4, 5>();
        reduce_lanes_ps::<21, 4, 5, true>(&mut line_buffer);

        // One chunk: out = o / l, to the output. Several: o, after the
        // statistics line, to the record.
        let (destination, record) = if chunks == 1 {
            frcp_ps(21);
            (args.output as usize + head as usize * row_bytes, 0)
        } else {
            let record = workspace.record(chunk, args.head_dim);
            store_ps(20, record);
            store_ps(21, record + HIGH_HALF);
            (record + LINE, record)
        };
        // o = sum_t p[t] V[t], TILE_LINES output lines at a time while as
        // many remain, then one at a time.
        let output_lines = head_dim / BLOCK;
        let mut line = 0;
        while line < output_lines {
            let tile = if output_lines - line >= TILE_LINES {
                TILE_LINES
            } else {
                1
            };
            for register in 0..8 {
                broadcast_ps_bits(0, register);
            }
            let column = values + line * dimension_bytes;
            let mut run = first_positions.clone();
            while let Some(run_positions) = run {
                run = attended.position_run(run_positions.end);
                // The first pass requests the value rows; the later ones
                // find them in L2.
                let next_value_prefetch = prefetch_values(if line == 0 { &run } else { &None });
                let mut position = run_positions.start;
                while position + 2 <= run_positions.end {
                    let probabilities = scores + position * 4;
                    let row = column + position * value_row_bytes;
                    value_prefetch.advance(values + (position + 2) * value_row_bytes);
                    match (tile, F16) {
                        (TILE_LINES, true) => {
                            accumulate_tile_two_positions_f16(probabilities, row, value_row_bytes);
                        }
                        (TILE_LINES, false) => {
                            accumulate_tile_two_positions(probabilities, row, value_row_bytes);
                        }
                        (_, true) => {
                            accumulate_two_positions_f16(probabilities, row, value_row_bytes);
                        }
                        (_, false) => accumulate_two_positions(probabilities, row, value_row_bytes),
                    }
                    position += 2;
                }
                if position < run_positions.end {
                    let probability = scores + position * 4;
                    let row = column + position * value_row_bytes;
                    match (tile, F16) {
                        (TILE_LINES, true) => accumulate_tile_one_position_f16(probability, row),
                        (TILE_LINES, false) => accumulate_tile_one_position(probability, row),
                        (_, true) => accumulate_one_position_f16(probability, row),
                        (_, false) => accumulate_one_position(probability, row),
                    }
                }
                value_prefetch = next_value_prefetch;
            }
            if tile == 1 {
                // The even and odd positions of the single line.
                fadd_ps::<0, 0, 2>();
                fadd_ps::<1, 1, 3>();
            }
            if chunks == 1 {
                fmul_ps::<0, 0, 21>();
                fmul_ps::<1, 1, 21>();
                if tile == TILE_LINES {
                    fmul_ps::<2, 2, 21>();
                    fmul_ps::<3, 3, 21>();
                    fmul_ps::<4, 4, 21>();
                    fmul_ps::<5, 5, 21>();
                    fmul_ps::<6, 6, 21>();
                    fmul_ps::<7, 7, 21>();
                }
            }
            let output = destination + line * LINE;
            store_ps(0, output);
            store_ps(1, output + HIGH_HALF);
            if tile == TILE_LINES {
                store_ps(2, output + LINE);
                store_ps(3, output + LINE + HIGH_HALF);
                store_ps(4, output + 2 * LINE);
                store_ps(5, output + 2 * LINE + HIGH_HALF);
                store_ps(6, output + 3 * LINE);
                store_ps(7, output + 3 * LINE + HIGH_HALF);
            }
            line += tile;
        }

        #[cfg(feature = "attention-timing")]
        let computed = timestamp();
        let mut run = first_blocks;
        while let Some(run_blocks) = run {
            cache_writeback(scores + run_blocks.start * LINE, run_blocks.len() * LINE);
            run = attended.block_run(run_blocks.end);
        }
        if chunks == 1 {
            cache_writeback(destination, row_bytes);
        } else {
            // The statistics and output lines reach L3 before the flag.
            let flag = record + (decode_attention_record_lines(args.head_dim) as usize - 1) * LINE;
            cache_writeback_to(CacheDest::L3, record, flag - record);
            #[cfg(feature = "attention-timing")]
            let recorded = timestamp();
            raise_flag(flag, args.epoch);
            #[cfg(feature = "attention-timing")]
            {
                let published = timestamp();
                timing::store(
                    scores,
                    [
                        u64::from(args.epoch),
                        computed.saturating_sub(started),
                        recorded.saturating_sub(computed),
                        published.saturating_sub(recorded),
                        started,
                        published,
                        delay,
                        0,
                    ],
                );
            }
        }
    }
}

/// Combines output lines `first_line, first_line + chunks, ..` of query head
/// `head` from the records of its `chunks` chunks in `workspace`, and writes
/// them to the output. Returns `false` if a flag does not hold the launch epoch within
/// the timeout of [`polling`](crate::polling).
///
/// # Safety
/// The buffers of `args` and `workspace` must be valid for the shape, the
/// output lines must
/// be written by no other hart, and every record of the head must be
/// published, without waiting, by its own worker.
unsafe fn combine_output_lines(
    args: &DecodeAttentionArgs,
    workspace: HeadWorkspace,
    head: u32,
    first_line: u32,
    chunks: u32,
) -> bool {
    let output_lines = (args.head_dim / DECODE_BLOCK) as usize;
    let record_lines = decode_attention_record_lines(args.head_dim) as usize;
    let record = |chunk: u32| workspace.record(chunk, args.head_dim);
    let output = args.output as usize + head as usize * args.head_dim as usize * 4;
    let lines = (first_line as usize..output_lines).step_by(chunks as usize);

    #[cfg(feature = "attention-timing")]
    let mut waits = timing::Waits::start(args.epoch);

    // SAFETY: the caller guarantees the buffers. Each record is written
    // back to L3 before its flag is raised, and is invalidated only after
    // the flag is seen, so invalidation discards no data. The code between
    // the PS instructions uses no floating point.
    unsafe {
        for chunk in 0..chunks {
            let flag = record(chunk) + (record_lines - 1) * LINE;
            let start = timestamp();
            loop {
                cache_invalidate_to(CacheDest::L3, flag, LINE);
                let raised = read_volatile(flag as *const u32) == args.epoch;
                #[cfg(feature = "attention-timing")]
                waits.polled(chunk, start, raised);
                if raised {
                    break;
                }
                #[cfg(feature = "attention-timing")]
                let again = waits.before_next_poll(start);
                #[cfg(not(feature = "attention-timing"))]
                let again = pause_before_next_poll(start);
                if !again {
                    return false;
                }
            }
            let base = record(chunk);
            cache_invalidate_to(CacheDest::L3, base, LINE);
            for line in lines.clone() {
                cache_invalidate_to(CacheDest::L3, base + (1 + line) * LINE, LINE);
            }
        }

        for line in lines {
            let base = record(0);
            load_ps(20, base);
            load_ps(21, base + HIGH_HALF);
            load_ps(0, base + (1 + line) * LINE);
            load_ps(1, base + (1 + line) * LINE + HIGH_HALF);
            for chunk in 1..chunks {
                let base = record(chunk);
                load_ps(2, base);
                load_ps(3, base + HIGH_HALF);
                load_ps(7, base + (1 + line) * LINE);
                load_ps(8, base + (1 + line) * LINE + HIGH_HALF);
                // M' = max(M, m_c'); f5 = 2^(M - M'); f6 = 2^(m_c' - M').
                fmax_ps::<4, 20, 2>();
                fsub_ps::<5, 20, 4>();
                fsub_ps::<6, 2, 4>();
                fexp_ps(5);
                fexp_ps(6);
                fmax_ps::<20, 20, 2>();
                // L = L f5 + l_c' f6; O = O f5 + o_c',r f6.
                fmul_ps::<21, 21, 5>();
                fmul_ps::<3, 3, 6>();
                fadd_ps::<21, 21, 3>();
                fmul_ps::<0, 0, 5>();
                fmul_ps::<1, 1, 5>();
                fmul_ps::<7, 7, 6>();
                fmul_ps::<8, 8, 6>();
                fadd_ps::<0, 0, 7>();
                fadd_ps::<1, 1, 8>();
            }
            frcp_ps(21);
            fmul_ps::<0, 0, 21>();
            fmul_ps::<1, 1, 21>();
            let destination = output + line * LINE;
            store_ps(0, destination);
            store_ps(1, destination + HIGH_HALF);
            cache_writeback(destination, LINE);
        }
        #[cfg(feature = "attention-timing")]
        {
            let first_block = first_line as usize * args.chunk_blocks as usize;
            // The second score line of the item, if it has one.
            if args.chunk_blocks >= 2
                && first_block + 2 <= (args.positions as usize).div_ceil(BLOCK)
            {
                let scores = workspace.scores + first_block * LINE;
                timing::store(scores + LINE, waits.finish());
            }
        }
    }
    true
}

/// Durations of the stages of each item and combination, for the
/// `attention_timing` example of et-llm-rs; compiled only with the feature
/// `attention-timing`.
///
/// After its item is published, a worker overwrites the first score line of
/// the item, which no later stage reads, with eight u64: the epoch; the
/// cycles of the computation, of the write-back of the scores and record,
/// and of the write-back of the flag; the times of the start and of the
/// publication; the cycles for which the start was delayed
/// ([`timing::delay_late_chunk`]); and a zero. After its combination it overwrites the
/// second score line, if the item has one, with those of
/// [`Waits::finish`]. Times are those of the hart's own cycle counter.
///
/// In a launch of odd epoch, a combining worker pauses between polls, as
/// without the feature; in a launch of even epoch it polls continuously,
/// for comparison.
#[cfg(feature = "attention-timing")]
mod timing {
    use core::ptr::write_volatile;

    use et_kernel::cache::cache_writeback;
    use et_kernel::timestamp;

    use crate::LINE;
    use crate::polling::{pause_before_next_poll, within_timeout};

    /// The chunk whose workers start late with `attention-late-chunk`.
    const LATE_CHUNK: u32 = 5;
    /// Cycles by which they start late: longer than an undisturbed launch
    /// over 4000 positions, so that every other item is published first.
    const LATE_CYCLES: u64 = 1 << 20;

    /// With the feature `attention-late-chunk`, in launches whose epoch has
    /// bit 1 set, holds a worker of chunk [`LATE_CHUNK`] for
    /// [`LATE_CYCLES`] without accessing memory. Returns the cycles of the
    /// delay, zero if none.
    pub fn delay_late_chunk(epoch: u32, chunk: u32, chunks: u32) -> u64 {
        if !cfg!(feature = "attention-late-chunk")
            || epoch & 2 == 0
            || chunk != LATE_CHUNK
            || chunks == 1
        {
            return 0;
        }
        let start = timestamp();
        loop {
            let elapsed = timestamp().saturating_sub(start);
            if elapsed >= LATE_CYCLES {
                return elapsed;
            }
        }
    }

    /// Writes `words` to the line at `address` and back to memory.
    ///
    /// # Safety
    /// The line must be writable and accessed by no other hart.
    pub unsafe fn store(address: usize, words: [u64; 8]) {
        for (index, word) in words.into_iter().enumerate() {
            // SAFETY: as stated by the caller.
            unsafe { write_volatile((address + index * 8) as *mut u64, word) };
        }
        // SAFETY: as stated by the caller.
        unsafe { cache_writeback(address, LINE) };
    }

    /// The waits of one combination for the flags of its records.
    pub struct Waits {
        epoch: u32,
        started: u64,
        /// End of the previous poll, or of the pause after it.
        resumed: u64,
        /// Time at which the last flag was seen.
        satisfied: u64,
        polls: u64,
        longest_poll: u64,
        longest_wait: u64,
        longest_wait_chunk: u32,
    }

    impl Waits {
        /// The state at the start of a combination of the launch `epoch`.
        pub fn start(epoch: u32) -> Self {
            let started = timestamp();
            Self {
                epoch,
                started,
                resumed: started,
                satisfied: started,
                polls: 0,
                longest_poll: 0,
                longest_wait: 0,
                longest_wait_chunk: 0,
            }
        }

        /// Records a poll of the flag of `chunk`, polled since `start`. The
        /// duration of the first poll of a chunk includes the invalidation
        /// of the record of the preceding chunk.
        pub fn polled(&mut self, chunk: u32, start: u64, raised: bool) {
            let now = timestamp();
            self.polls += 1;
            self.longest_poll = self.longest_poll.max(now.saturating_sub(self.resumed));
            self.resumed = now;
            if raised {
                self.satisfied = now;
                let wait = now.saturating_sub(start);
                if wait > self.longest_wait {
                    self.longest_wait = wait;
                    self.longest_wait_chunk = chunk;
                }
            }
        }

        /// As [`pause_before_next_poll`], but without the pause if the epoch
        /// is even.
        pub fn before_next_poll(&mut self, start: u64) -> bool {
            if self.epoch.is_multiple_of(2) {
                return within_timeout(start);
            }
            let again = pause_before_next_poll(start);
            self.resumed = timestamp();
            again
        }

        /// The epoch; the cycles from the start to the last flag; the
        /// longest wait for one flag and the chunk of that flag; the number
        /// of polls and the cycles of the longest; the cycles from the last
        /// flag to the end; and the time of the start.
        pub fn finish(&self) -> [u64; 8] {
            [
                u64::from(self.epoch),
                self.satisfied.saturating_sub(self.started),
                self.longest_wait,
                u64::from(self.longest_wait_chunk),
                self.polls,
                self.longest_poll,
                timestamp().saturating_sub(self.satisfied),
                self.started,
            ]
        }
    }
}

/// Accumulates dimensions `j` and `j + 1` of a key block into the scores:
/// `f0, f1 += K[j] q[j]`, `f2, f3 += K[j + 1] q[j + 1]`.
///
/// # Safety
/// `keys` must address two readable lines and `query` two readable f32;
/// f0..f3 hold the accumulators and f4..f9 no live values.
#[inline(always)]
pub(crate) unsafe fn score_two_dimensions(keys: usize, query: usize) {
    // SAFETY: as stated by the caller.
    unsafe {
        fp_asm!(
            ".insn i 0x07, 5, f4, 0({keys})",
            ".insn i 0x07, 5, f5, 32({keys})",
            ".insn i 0x07, 5, f6, 64({keys})",
            ".insn i 0x07, 5, f7, 96({keys})",
            ".insn i 0x0b, 0, f8, 0({query})",
            ".insn i 0x0b, 0, f9, 4({query})",
            ".insn r4 0x5b, 0, 0, f0, f4, f8, f0",
            ".insn r4 0x5b, 0, 0, f1, f5, f8, f1",
            ".insn r4 0x5b, 0, 0, f2, f6, f9, f2",
            ".insn r4 0x5b, 0, 0, f3, f7, f9, f3",
            keys = in(reg) keys,
            query = in(reg) query,
            options(nostack),
        )
    }
}

/// Accumulates positions `t` and `t + 1` into one output line:
/// `f0, f1 += p[t] V[t]`, `f2, f3 += p[t + 1] V[t + 1]`, where `values`
/// addresses the line of row `t` and the row of `t + 1` follows at
/// `row_bytes`.
///
/// # Safety
/// `probabilities` must address two readable f32 and `values`, `values +
/// row_bytes` readable lines; f0..f3 hold the accumulators and f10..f15 no
/// live values.
#[inline(always)]
unsafe fn accumulate_two_positions(probabilities: usize, values: usize, row_bytes: usize) {
    // SAFETY: as stated by the caller.
    unsafe {
        fp_asm!(
            ".insn i 0x0b, 0, f10, 0({p})",
            ".insn i 0x0b, 0, f11, 4({p})",
            ".insn i 0x07, 5, f12, 0({v})",
            ".insn i 0x07, 5, f13, 32({v})",
            ".insn i 0x07, 5, f14, 0({w})",
            ".insn i 0x07, 5, f15, 32({w})",
            ".insn r4 0x5b, 0, 0, f0, f12, f10, f0",
            ".insn r4 0x5b, 0, 0, f1, f13, f10, f1",
            ".insn r4 0x5b, 0, 0, f2, f14, f11, f2",
            ".insn r4 0x5b, 0, 0, f3, f15, f11, f3",
            p = in(reg) probabilities,
            v = in(reg) values,
            w = in(reg) values + row_bytes,
            options(nostack),
        )
    }
}

/// Accumulates one position into one output line: `f0, f1 += p[t] V[t]`.
///
/// # Safety
/// As for [`accumulate_two_positions`], for one position.
#[inline(always)]
unsafe fn accumulate_one_position(probability: usize, values: usize) {
    // SAFETY: as stated by the caller.
    unsafe {
        fp_asm!(
            ".insn i 0x0b, 0, f10, 0({p})",
            ".insn i 0x07, 5, f12, 0({v})",
            ".insn i 0x07, 5, f13, 32({v})",
            ".insn r4 0x5b, 0, 0, f0, f12, f10, f0",
            ".insn r4 0x5b, 0, 0, f1, f13, f10, f1",
            p = in(reg) probability,
            v = in(reg) values,
            options(nostack),
        )
    }
}

/// [`score_two_dimensions`] for an f16 key block, whose dimensions `j` and
/// `j + 1` occupy the two halves of the line at `keys`.
///
/// # Safety
/// `keys` must address a readable line and `query` two readable f32; f0..f3
/// hold the accumulators and f4..f9 no live values.
#[inline(always)]
unsafe fn score_two_dimensions_f16(keys: usize, query: usize) {
    // SAFETY: as stated by the caller.
    unsafe {
        fp_asm!(
            ".insn i 0x07, 5, f4, 0({keys})",
            ".insn i 0x07, 5, f6, 32({keys})",
            ".insn i 0x0b, 0, f8, 0({query})",
            ".insn i 0x0b, 0, f9, 4({query})",
            // Positions 8..16 to the low halves; then all four to f32.
            ".insn r 0x7b, 5, 39, f5, f4, f16",
            ".insn r 0x7b, 5, 39, f7, f6, f16",
            ".insn r 0x7b, 0, 104, f4, f4, f10",
            ".insn r 0x7b, 0, 104, f5, f5, f10",
            ".insn r 0x7b, 0, 104, f6, f6, f10",
            ".insn r 0x7b, 0, 104, f7, f7, f10",
            ".insn r4 0x5b, 0, 0, f0, f4, f8, f0",
            ".insn r4 0x5b, 0, 0, f1, f5, f8, f1",
            ".insn r4 0x5b, 0, 0, f2, f6, f9, f2",
            ".insn r4 0x5b, 0, 0, f3, f7, f9, f3",
            keys = in(reg) keys,
            query = in(reg) query,
            options(nostack),
        )
    }
}

/// [`accumulate_two_positions`] for f16 value rows: `values` addresses the
/// 32 bytes of the output line's dimensions in row `t`, and those of row
/// `t + 1` follow at `row_bytes`.
///
/// # Safety
/// `probabilities` must address two readable f32 and `values`, `values +
/// row_bytes` 32 readable bytes each; f0..f3 hold the accumulators and
/// f10..f15 no live values.
#[inline(always)]
unsafe fn accumulate_two_positions_f16(probabilities: usize, values: usize, row_bytes: usize) {
    // SAFETY: as stated by the caller.
    unsafe {
        fp_asm!(
            ".insn i 0x0b, 0, f10, 0({p})",
            ".insn i 0x0b, 0, f11, 4({p})",
            ".insn i 0x07, 5, f12, 0({v})",
            ".insn i 0x07, 5, f14, 0({w})",
            // Dimensions 8..16 of the line to the low halves; then all four
            // to f32.
            ".insn r 0x7b, 5, 39, f13, f12, f16",
            ".insn r 0x7b, 5, 39, f15, f14, f16",
            ".insn r 0x7b, 0, 104, f12, f12, f10",
            ".insn r 0x7b, 0, 104, f13, f13, f10",
            ".insn r 0x7b, 0, 104, f14, f14, f10",
            ".insn r 0x7b, 0, 104, f15, f15, f10",
            ".insn r4 0x5b, 0, 0, f0, f12, f10, f0",
            ".insn r4 0x5b, 0, 0, f1, f13, f10, f1",
            ".insn r4 0x5b, 0, 0, f2, f14, f11, f2",
            ".insn r4 0x5b, 0, 0, f3, f15, f11, f3",
            p = in(reg) probabilities,
            v = in(reg) values,
            w = in(reg) values + row_bytes,
            options(nostack),
        )
    }
}

/// [`accumulate_one_position`] for an f16 value row.
///
/// # Safety
/// As for [`accumulate_two_positions_f16`], for one position.
#[inline(always)]
unsafe fn accumulate_one_position_f16(probability: usize, values: usize) {
    // SAFETY: as stated by the caller.
    unsafe {
        fp_asm!(
            ".insn i 0x0b, 0, f10, 0({p})",
            ".insn i 0x07, 5, f12, 0({v})",
            ".insn r 0x7b, 5, 39, f13, f12, f16",
            ".insn r 0x7b, 0, 104, f12, f12, f10",
            ".insn r 0x7b, 0, 104, f13, f13, f10",
            ".insn r4 0x5b, 0, 0, f0, f12, f10, f0",
            ".insn r4 0x5b, 0, 0, f1, f13, f10, f1",
            p = in(reg) probability,
            v = in(reg) values,
            options(nostack),
        )
    }
}

/// Accumulates positions `t` and `t + 1` into [`TILE_LINES`] output lines:
/// `f(2k), f(2k + 1) += p[t] V[t] + p[t + 1] V[t + 1]` over lines `k` of
/// the tile, where `values` addresses the tile's first line in row `t` and
/// the row of `t + 1` follows at `row_bytes`.
///
/// # Safety
/// `probabilities` must address two readable f32 and `values`, `values +
/// row_bytes` four readable lines each; f0..f7 hold the accumulators and
/// f10..f19, f22..f29 no live values.
#[inline(always)]
unsafe fn accumulate_tile_two_positions(probabilities: usize, values: usize, row_bytes: usize) {
    // SAFETY: as stated by the caller.
    unsafe {
        fp_asm!(
            ".insn i 0x0b, 0, f10, 0({p})",
            ".insn i 0x0b, 0, f11, 4({p})",
            ".insn i 0x07, 5, f12, 0({v})",
            ".insn i 0x07, 5, f13, 32({v})",
            ".insn i 0x07, 5, f14, 64({v})",
            ".insn i 0x07, 5, f15, 96({v})",
            ".insn i 0x07, 5, f16, 128({v})",
            ".insn i 0x07, 5, f17, 160({v})",
            ".insn i 0x07, 5, f18, 192({v})",
            ".insn i 0x07, 5, f19, 224({v})",
            ".insn i 0x07, 5, f22, 0({w})",
            ".insn i 0x07, 5, f23, 32({w})",
            ".insn i 0x07, 5, f24, 64({w})",
            ".insn i 0x07, 5, f25, 96({w})",
            ".insn i 0x07, 5, f26, 128({w})",
            ".insn i 0x07, 5, f27, 160({w})",
            ".insn i 0x07, 5, f28, 192({w})",
            ".insn i 0x07, 5, f29, 224({w})",
            ".insn r4 0x5b, 0, 0, f0, f12, f10, f0",
            ".insn r4 0x5b, 0, 0, f1, f13, f10, f1",
            ".insn r4 0x5b, 0, 0, f2, f14, f10, f2",
            ".insn r4 0x5b, 0, 0, f3, f15, f10, f3",
            ".insn r4 0x5b, 0, 0, f4, f16, f10, f4",
            ".insn r4 0x5b, 0, 0, f5, f17, f10, f5",
            ".insn r4 0x5b, 0, 0, f6, f18, f10, f6",
            ".insn r4 0x5b, 0, 0, f7, f19, f10, f7",
            ".insn r4 0x5b, 0, 0, f0, f22, f11, f0",
            ".insn r4 0x5b, 0, 0, f1, f23, f11, f1",
            ".insn r4 0x5b, 0, 0, f2, f24, f11, f2",
            ".insn r4 0x5b, 0, 0, f3, f25, f11, f3",
            ".insn r4 0x5b, 0, 0, f4, f26, f11, f4",
            ".insn r4 0x5b, 0, 0, f5, f27, f11, f5",
            ".insn r4 0x5b, 0, 0, f6, f28, f11, f6",
            ".insn r4 0x5b, 0, 0, f7, f29, f11, f7",
            p = in(reg) probabilities,
            v = in(reg) values,
            w = in(reg) values + row_bytes,
            options(nostack),
        )
    }
}

/// Accumulates one position into [`TILE_LINES`] output lines:
/// `f(2k), f(2k + 1) += p[t] V[t]`.
///
/// # Safety
/// As for [`accumulate_tile_two_positions`], for one position.
#[inline(always)]
unsafe fn accumulate_tile_one_position(probability: usize, values: usize) {
    // SAFETY: as stated by the caller.
    unsafe {
        fp_asm!(
            ".insn i 0x0b, 0, f10, 0({p})",
            ".insn i 0x07, 5, f12, 0({v})",
            ".insn i 0x07, 5, f13, 32({v})",
            ".insn i 0x07, 5, f14, 64({v})",
            ".insn i 0x07, 5, f15, 96({v})",
            ".insn i 0x07, 5, f16, 128({v})",
            ".insn i 0x07, 5, f17, 160({v})",
            ".insn i 0x07, 5, f18, 192({v})",
            ".insn i 0x07, 5, f19, 224({v})",
            ".insn r4 0x5b, 0, 0, f0, f12, f10, f0",
            ".insn r4 0x5b, 0, 0, f1, f13, f10, f1",
            ".insn r4 0x5b, 0, 0, f2, f14, f10, f2",
            ".insn r4 0x5b, 0, 0, f3, f15, f10, f3",
            ".insn r4 0x5b, 0, 0, f4, f16, f10, f4",
            ".insn r4 0x5b, 0, 0, f5, f17, f10, f5",
            ".insn r4 0x5b, 0, 0, f6, f18, f10, f6",
            ".insn r4 0x5b, 0, 0, f7, f19, f10, f7",
            p = in(reg) probability,
            v = in(reg) values,
            options(nostack),
        )
    }
}

/// [`accumulate_tile_two_positions`] for f16 value rows: `values` addresses
/// the 128 bytes of the tile's dimensions in row `t`, 32 bytes per output
/// line, and those of row `t + 1` follow at `row_bytes`.
///
/// # Safety
/// `probabilities` must address two readable f32 and `values`, `values +
/// row_bytes` 128 readable bytes each; f0..f7 hold the accumulators and
/// f10..f19, f22..f29 no live values.
#[inline(always)]
unsafe fn accumulate_tile_two_positions_f16(probabilities: usize, values: usize, row_bytes: usize) {
    // SAFETY: as stated by the caller.
    unsafe {
        fp_asm!(
            ".insn i 0x0b, 0, f10, 0({p})",
            ".insn i 0x0b, 0, f11, 4({p})",
            ".insn i 0x07, 5, f12, 0({v})",
            ".insn i 0x07, 5, f14, 32({v})",
            ".insn i 0x07, 5, f16, 64({v})",
            ".insn i 0x07, 5, f18, 96({v})",
            ".insn i 0x07, 5, f22, 0({w})",
            ".insn i 0x07, 5, f24, 32({w})",
            ".insn i 0x07, 5, f26, 64({w})",
            ".insn i 0x07, 5, f28, 96({w})",
            // Dimensions 8..16 of each 16 to the low halves; then all to f32.
            ".insn r 0x7b, 5, 39, f13, f12, f16",
            ".insn r 0x7b, 5, 39, f15, f14, f16",
            ".insn r 0x7b, 5, 39, f17, f16, f16",
            ".insn r 0x7b, 5, 39, f19, f18, f16",
            ".insn r 0x7b, 5, 39, f23, f22, f16",
            ".insn r 0x7b, 5, 39, f25, f24, f16",
            ".insn r 0x7b, 5, 39, f27, f26, f16",
            ".insn r 0x7b, 5, 39, f29, f28, f16",
            ".insn r 0x7b, 0, 104, f12, f12, f10",
            ".insn r 0x7b, 0, 104, f13, f13, f10",
            ".insn r 0x7b, 0, 104, f14, f14, f10",
            ".insn r 0x7b, 0, 104, f15, f15, f10",
            ".insn r 0x7b, 0, 104, f16, f16, f10",
            ".insn r 0x7b, 0, 104, f17, f17, f10",
            ".insn r 0x7b, 0, 104, f18, f18, f10",
            ".insn r 0x7b, 0, 104, f19, f19, f10",
            ".insn r 0x7b, 0, 104, f22, f22, f10",
            ".insn r 0x7b, 0, 104, f23, f23, f10",
            ".insn r 0x7b, 0, 104, f24, f24, f10",
            ".insn r 0x7b, 0, 104, f25, f25, f10",
            ".insn r 0x7b, 0, 104, f26, f26, f10",
            ".insn r 0x7b, 0, 104, f27, f27, f10",
            ".insn r 0x7b, 0, 104, f28, f28, f10",
            ".insn r 0x7b, 0, 104, f29, f29, f10",
            ".insn r4 0x5b, 0, 0, f0, f12, f10, f0",
            ".insn r4 0x5b, 0, 0, f1, f13, f10, f1",
            ".insn r4 0x5b, 0, 0, f2, f14, f10, f2",
            ".insn r4 0x5b, 0, 0, f3, f15, f10, f3",
            ".insn r4 0x5b, 0, 0, f4, f16, f10, f4",
            ".insn r4 0x5b, 0, 0, f5, f17, f10, f5",
            ".insn r4 0x5b, 0, 0, f6, f18, f10, f6",
            ".insn r4 0x5b, 0, 0, f7, f19, f10, f7",
            ".insn r4 0x5b, 0, 0, f0, f22, f11, f0",
            ".insn r4 0x5b, 0, 0, f1, f23, f11, f1",
            ".insn r4 0x5b, 0, 0, f2, f24, f11, f2",
            ".insn r4 0x5b, 0, 0, f3, f25, f11, f3",
            ".insn r4 0x5b, 0, 0, f4, f26, f11, f4",
            ".insn r4 0x5b, 0, 0, f5, f27, f11, f5",
            ".insn r4 0x5b, 0, 0, f6, f28, f11, f6",
            ".insn r4 0x5b, 0, 0, f7, f29, f11, f7",
            p = in(reg) probabilities,
            v = in(reg) values,
            w = in(reg) values + row_bytes,
            options(nostack),
        )
    }
}

/// [`accumulate_tile_one_position`] for an f16 value row.
///
/// # Safety
/// As for [`accumulate_tile_two_positions_f16`], for one position.
#[inline(always)]
unsafe fn accumulate_tile_one_position_f16(probability: usize, values: usize) {
    // SAFETY: as stated by the caller.
    unsafe {
        fp_asm!(
            ".insn i 0x0b, 0, f10, 0({p})",
            ".insn i 0x07, 5, f12, 0({v})",
            ".insn i 0x07, 5, f14, 32({v})",
            ".insn i 0x07, 5, f16, 64({v})",
            ".insn i 0x07, 5, f18, 96({v})",
            // Dimensions 8..16 of each 16 to the low halves; then all to f32.
            ".insn r 0x7b, 5, 39, f13, f12, f16",
            ".insn r 0x7b, 5, 39, f15, f14, f16",
            ".insn r 0x7b, 5, 39, f17, f16, f16",
            ".insn r 0x7b, 5, 39, f19, f18, f16",
            ".insn r 0x7b, 0, 104, f12, f12, f10",
            ".insn r 0x7b, 0, 104, f13, f13, f10",
            ".insn r 0x7b, 0, 104, f14, f14, f10",
            ".insn r 0x7b, 0, 104, f15, f15, f10",
            ".insn r 0x7b, 0, 104, f16, f16, f10",
            ".insn r 0x7b, 0, 104, f17, f17, f10",
            ".insn r 0x7b, 0, 104, f18, f18, f10",
            ".insn r 0x7b, 0, 104, f19, f19, f10",
            ".insn r4 0x5b, 0, 0, f0, f12, f10, f0",
            ".insn r4 0x5b, 0, 0, f1, f13, f10, f1",
            ".insn r4 0x5b, 0, 0, f2, f14, f10, f2",
            ".insn r4 0x5b, 0, 0, f3, f15, f10, f3",
            ".insn r4 0x5b, 0, 0, f4, f16, f10, f4",
            ".insn r4 0x5b, 0, 0, f5, f17, f10, f5",
            ".insn r4 0x5b, 0, 0, f6, f18, f10, f6",
            ".insn r4 0x5b, 0, 0, f7, f19, f10, f7",
            p = in(reg) probability,
            v = in(reg) values,
            options(nostack),
        )
    }
}
