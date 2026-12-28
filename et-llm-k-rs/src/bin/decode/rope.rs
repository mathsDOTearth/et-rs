//! Rotary position embedding of tokens at consecutive positions, and the
//! appending of their keys and values to the caches.
//!
//! The work is divided into units that write disjoint lines, dealt to the
//! workers in turn. For one token with an f32 cache (`cache_format`
//! `DECODE_CACHE_F32`):
//!
//! | Units | Count | Lines written |
//! |---|---|---|
//! | query head `h` | `query_heads` | the `head_dim / 16` lines of head `h` in `qkv` |
//! | key pair `p` of head `k` | `kv_heads rotated_dimensions / 2` | the key cache lines of the two dimensions of the pair |
//! | key dimension `d >= rotated_dimensions` of head `k` | `kv_heads (head_dim - rotated_dimensions)` | the key cache line of dimension `d` |
//! | value line `l` of head `k` | `kv_heads head_dim / 16` | line `l` of the value row of head `k` |
//!
//! With an f16 cache (`DECODE_CACHE_F16`), the query units as above and:
//!
//! | Units | Count | Lines written |
//! |---|---|---|
//! | key line `m` of head `k` | `kv_heads head_dim / 2` | the key cache line of dimensions `2m` and `2m + 1` |
//! | value line `l` of head `k`, if `head_dim % 32 == 0` | `kv_heads head_dim / 32` | line `l` of the value row of head `k` |
//! | value row of head `k`, otherwise | `kv_heads` | the lines of the value row of head `k` |
//!
//! A query head is one unit because, in the halves style, a pair spans two
//! lines of the head that other pairs share. A key cache line holds one
//! dimension (f32) or two (f16) of `DECODE_BLOCK` consecutive positions, so
//! the units of the key write distinct lines. Of several tokens, one key unit
//! appends all those whose positions share its line (a [`Segment`]), so that
//! the key units above occur once for each such segment; the query and value
//! units occur once for each token, except that a value row that shares its
//! lines with other positions is appended for all the tokens by one unit. In f16 the two dimensions of
//! a line need not form a pair; each is computed from its own pair, whose
//! factors and projection elements are read and not written. A value row
//! of the position is the only part of its lines written during the
//! operator besides those of the other tokens of its unit; the rest of a
//! line it shares holds other positions, which the unit preserves by invalidating the line before writing. The lines that
//! units read and do not write (the key and value projections and the
//! table) are not written during the operator, so their invalidation by
//! many workers is harmless.
//!
//! The arithmetic is scalar f32, which holds no PS state. Each pair is
//! rotated as
//!
//! ```text
//! x0' = x0 cos - x1 sin
//! x1' = x0 sin + x1 cos
//! ```
//!
//! with the two products of each line rounded separately (the compiler does
//! not contract them into fused multiply-adds), which is the arithmetic of
//! the host reference; with the factors taken from the host's table, the
//! rotated values are identical on both. An f16 element is the rotated or
//! copied f32 value rounded by `f16_bits_flushed_from_f32_bits`, the
//! integer rounding that the host also uses.

use et_kernel::cache::{cache_invalidate, cache_writeback};
use et_llm::abi::{
    DECODE_BLOCK, DECODE_CACHE_F16, DECODE_CACHE_F32, DECODE_ROPE_HALVES, DECODE_ROPE_INTERLEAVED,
    RopeAppendArgs, f16_bits_flushed_from_f32_bits, key_cache_f16_index, key_cache_index,
    rope_table_index, value_cache_f16_index, value_cache_index,
};

use crate::{LINE, STATUS_BAD_ARGUMENTS, Worker, line_aligned, line_strides, whole_lines};

/// Indices of the two dimensions of pair `pair` within a head.
pub(crate) fn pair_dimensions(style: u32, pair: usize, pairs: usize) -> (usize, usize) {
    if style == DECODE_ROPE_HALVES {
        (pair, pair + pairs)
    } else {
        (2 * pair, 2 * pair + 1)
    }
}

/// The pair of dimension `dimension`, below `2 pairs`, and whether the
/// dimension is the first of its pair.
pub(crate) fn dimension_pair(style: u32, dimension: usize, pairs: usize) -> (usize, bool) {
    if style == DECODE_ROPE_HALVES {
        (dimension % pairs, dimension < pairs)
    } else {
        (dimension / 2, dimension.is_multiple_of(2))
    }
}

/// The f16 cache element of `value`, as the host rounds it.
fn f16_element(value: f32) -> u16 {
    f16_bits_flushed_from_f32_bits(value.to_bits())
}

/// Consecutive tokens `first .. end` whose positions lie in one block of
/// `DECODE_BLOCK`, and so in the same key cache lines.
#[derive(Clone, Copy)]
struct Segment {
    first: usize,
    end: usize,
}

/// The tokens of one `DECODE_OPERATOR_ROPE_APPEND`: their shape and buffers.
struct Tokens {
    style: u32,
    /// Position of token 0.
    position: u32,
    /// Number of tokens.
    count: usize,
    context: u32,
    head_dim: usize,
    /// Rotated pairs of each head: `rotated_dimensions / 2`.
    pairs: usize,
    /// Elements of the query projection, `query_heads head_dim`.
    query_elements: usize,
    /// Elements of the key projection, and of the value projection.
    kv_elements: usize,
    /// The projections of token 0.
    qkv: *mut f32,
    /// Elements from the projections of one token to those of the next.
    qkv_stride: usize,
    /// The cosine and sine of pair 0 at `position`.
    table: *const f32,
    /// The caches, of f32 elements; of f16 elements if `cache_format` is
    /// `DECODE_CACHE_F16`.
    key_cache: *mut f32,
    value_cache: *mut f32,
}

impl Tokens {
    /// Position of token `token`.
    fn position(&self, token: usize) -> u32 {
        self.position + token as u32
    }

    /// Segment `index` of the tokens.
    fn segment(&self, index: usize) -> Segment {
        let block = DECODE_BLOCK as usize;
        let lane = self.position as usize % block;
        Segment {
            first: (index * block).saturating_sub(lane),
            end: ((index + 1) * block - lane).min(self.count),
        }
    }

    /// Number of segments of the tokens.
    fn segments(&self) -> usize {
        let block = DECODE_BLOCK as usize;
        (self.position as usize % block + self.count).div_ceil(block)
    }

    /// Address of the cosine and sine of pair 0 at the position of `token`.
    fn token_table(&self, token: usize) -> *const f32 {
        self.table.wrapping_add(token * 2 * self.pairs)
    }

    /// Address of the key projection of head `kv_head` of `token`.
    fn key(&self, token: usize, kv_head: usize) -> *const f32 {
        self.qkv
            .wrapping_add(token * self.qkv_stride + self.query_elements + kv_head * self.head_dim)
    }

    /// Address of the value projection of head `kv_head` of `token`.
    fn value(&self, token: usize, kv_head: usize) -> *const f32 {
        self.key(token, kv_head).wrapping_add(self.kv_elements)
    }

    /// The cosine and sine of pair `pair` for `token`, after invalidating
    /// their line.
    ///
    /// # Safety
    /// `token` must be below `count` and `pair` below `pairs`; the table is
    /// not written during the operator.
    unsafe fn factors(&self, token: usize, pair: usize) -> (f32, f32) {
        // SAFETY: the launcher validated the table for every pair at the
        // position of every token.
        unsafe {
            let cosine = self.token_table(token).add(2 * pair);
            cache_invalidate(cosine as usize, 2 * 4);
            (*cosine, *cosine.add(1))
        }
    }

    /// Element `dimension` of key or value projection `projection` (the
    /// address of its first element), after invalidating its line.
    ///
    /// # Safety
    /// `projection` must address a projection of `head_dim` elements in
    /// `qkv`, which is not written during the operator, and `dimension` be
    /// below `head_dim`.
    unsafe fn projection_element(projection: *const f32, dimension: usize) -> f32 {
        // SAFETY: forwarded from the caller.
        unsafe {
            let element = projection.add(dimension);
            cache_invalidate(element as usize, 4);
            *element
        }
    }

    /// Address in the key cache of dimension `dimension` of head `kv_head`
    /// at the position of `token`.
    fn key_cache_element(&self, token: usize, kv_head: usize, dimension: usize) -> *mut f32 {
        let index = key_cache_index(
            kv_head as u32,
            self.position(token),
            dimension as u32,
            self.head_dim as u32,
            self.context,
        ) as usize;
        self.key_cache.wrapping_add(index)
    }

    /// Dimension `dimension` of the key of head `kv_head` of `token` after
    /// rotation: the rotated element of its pair below `2 pairs`, the
    /// projection element otherwise.
    ///
    /// # Safety
    /// `token` must be below `count`, `kv_head` below `kv_heads` and
    /// `dimension` below `head_dim`; the key projections are not written
    /// during the operator.
    unsafe fn rotated_key_element(&self, token: usize, kv_head: usize, dimension: usize) -> f32 {
        let key = self.key(token, kv_head);
        // SAFETY: forwarded from the caller; the pair is below `pairs`.
        unsafe {
            if dimension >= 2 * self.pairs {
                return Self::projection_element(key, dimension);
            }
            let (pair, is_first) = dimension_pair(self.style, dimension, self.pairs);
            let (first, second) = pair_dimensions(self.style, pair, self.pairs);
            let (cosine, sine) = self.factors(token, pair);
            let x0 = Self::projection_element(key, first);
            let x1 = Self::projection_element(key, second);
            if is_first {
                x0 * cosine - x1 * sine
            } else {
                x0 * sine + x1 * cosine
            }
        }
    }

    /// Rotates query head `head` of `token` in place.
    ///
    /// # Safety
    /// `token` must be below `count` and `head` below `query_heads`, and no
    /// other unit write the lines of the head.
    unsafe fn rotate_query(&self, token: usize, head: usize) {
        // SAFETY: the launcher validated `qkv` for every query head; the
        // head occupies whole lines, since `head_dim` is a multiple of
        // DECODE_BLOCK and `qkv` is aligned.
        unsafe {
            let base = self.qkv.add(token * self.qkv_stride + head * self.head_dim);
            let table = self.token_table(token);
            cache_invalidate(base as usize, self.head_dim * 4);
            cache_invalidate(table as usize, self.pairs * 2 * 4);
            for pair in 0..self.pairs {
                let (first, second) = pair_dimensions(self.style, pair, self.pairs);
                let (cosine, sine) = (*table.add(2 * pair), *table.add(2 * pair + 1));
                let (x0, x1) = (*base.add(first), *base.add(second));
                *base.add(first) = x0 * cosine - x1 * sine;
                *base.add(second) = x0 * sine + x1 * cosine;
            }
            cache_writeback(base as usize, self.head_dim * 4);
        }
    }

    /// Unit `unit` of the keys of head `kv_head` for the tokens of
    /// `segment`: the rotation of pair `unit` below `pairs`, and otherwise
    /// the copy of dimension `unit + pairs`. The lines written are
    /// invalidated first, since their other elements belong to other
    /// positions.
    ///
    /// # Safety
    /// `segment` must be a segment of the tokens, `kv_head` below `kv_heads`
    /// and `unit` below `head_dim - pairs`.
    unsafe fn append_key(&self, segment: Segment, kv_head: usize, unit: usize) {
        // SAFETY: the launcher validated `qkv` and the key cache for the
        // shape and every position; the dimensions of distinct units are
        // distinct, so are the key cache lines they write, and the elements
        // of one dimension over a segment lie in one line.
        unsafe {
            if unit < self.pairs {
                let (first, second) = pair_dimensions(self.style, unit, self.pairs);
                let lines = [first, second].map(|dimension| {
                    self.key_cache_element(segment.first, kv_head, dimension) as usize
                });
                for line in lines {
                    cache_invalidate(line, 4);
                }
                for token in segment.first..segment.end {
                    let key = self.key(token, kv_head);
                    let (cosine, sine) = self.factors(token, unit);
                    let x0 = Self::projection_element(key, first);
                    let x1 = Self::projection_element(key, second);
                    *self.key_cache_element(token, kv_head, first) = x0 * cosine - x1 * sine;
                    *self.key_cache_element(token, kv_head, second) = x0 * sine + x1 * cosine;
                }
                for line in lines {
                    cache_writeback(line, 4);
                }
            } else {
                let dimension = unit + self.pairs;
                let line = self.key_cache_element(segment.first, kv_head, dimension) as usize;
                cache_invalidate(line, 4);
                for token in segment.first..segment.end {
                    *self.key_cache_element(token, kv_head, dimension) =
                        Self::projection_element(self.key(token, kv_head), dimension);
                }
                cache_writeback(line, 4);
            }
        }
    }

    /// Key line `line` of head `kv_head` in an f16 cache for the tokens of
    /// `segment`: dimensions `2 line` and `2 line + 1`, each rotated with its
    /// own pair or copied.
    ///
    /// # Safety
    /// `segment` must be a segment of the tokens, `kv_head` below `kv_heads`
    /// and `line` below `head_dim / 2`.
    unsafe fn append_key_f16(&self, segment: Segment, kv_head: usize, line: usize) {
        let key_cache = self.key_cache as *mut u16;
        let element = |token: usize, dimension: usize| {
            key_cache.wrapping_add(key_cache_f16_index(
                kv_head as u32,
                self.position(token),
                dimension as u32,
                self.head_dim as u32,
                self.context,
            ) as usize)
        };
        // SAFETY: the launcher validated `qkv` and the key cache for the
        // shape and every position. The f16 elements of dimensions `2 line`
        // and `2 line + 1` over a block of positions lie in one line (the
        // first in its lower 32 bytes, as the line of a block begins at an
        // even multiple of 32 bytes), which no other unit writes.
        unsafe {
            let first = 2 * line;
            let cache_line = element(segment.first, first) as usize;
            cache_invalidate(cache_line, 2);
            for token in segment.first..segment.end {
                for dimension in [first, first + 1] {
                    *element(token, dimension) =
                        f16_element(self.rotated_key_element(token, kv_head, dimension));
                }
            }
            cache_writeback(cache_line, 2);
        }
    }

    /// Copies `dimensions` dimensions of the value of head `kv_head` of
    /// `token`, from `unit dimensions`, into its row of an f16 value cache.
    ///
    /// # Safety
    /// `token` must be below `count`, `kv_head` must be below `kv_heads`, `dimensions` a multiple of
    /// DECODE_BLOCK that divides `head_dim`, and `unit` below `head_dim /
    /// dimensions`.
    unsafe fn append_value_f16(
        &self,
        token: usize,
        kv_head: usize,
        unit: usize,
        dimensions: usize,
    ) {
        let first = unit * dimensions;
        let value_cache = self.value_cache as *mut u16;
        let element = |dimension: usize| {
            value_cache.wrapping_add(value_cache_f16_index(
                kv_head as u32,
                self.position(token),
                dimension as u32,
                self.head_dim as u32,
                self.context,
            ) as usize)
        };
        // SAFETY: the launcher validated `qkv` and the value cache for the
        // shape and the position. The dimensions `first ..` occupy the
        // `2 dimensions` bytes from the element of `first`, the first of its
        // group of 16; their lines are written by this unit alone, and the
        // invalidation before writing preserves the elements of other
        // positions that share a line.
        unsafe {
            let source = self.value(token, kv_head).add(first);
            let destination = element(first);
            cache_invalidate(source as usize, dimensions * 4);
            cache_invalidate(destination as usize, dimensions * 2);
            for offset in 0..dimensions {
                *element(first + offset) = f16_element(*source.add(offset));
            }
            cache_writeback(destination as usize, dimensions * 2);
        }
    }

    /// Copies line `line` of the value of head `kv_head` of `token` into its
    /// row of the value cache.
    ///
    /// # Safety
    /// `token` must be below `count`, `kv_head` must be below `kv_heads` and `line` below `head_dim / 16`.
    unsafe fn append_value(&self, token: usize, kv_head: usize, line: usize) {
        let first = line * DECODE_BLOCK as usize;
        // SAFETY: the launcher validated `qkv` and the value cache for the
        // shape and the position; the row of a position is line-aligned,
        // since `head_dim` is a multiple of DECODE_BLOCK, so each unit
        // writes one whole line.
        unsafe {
            let source = self.value(token, kv_head).add(first);
            let destination = self.value_cache.add(value_cache_index(
                kv_head as u32,
                self.position(token),
                first as u32,
                self.head_dim as u32,
                self.context,
            ) as usize);
            cache_invalidate(source as usize, LINE);
            cache_invalidate(destination as usize, LINE);
            for element in 0..DECODE_BLOCK as usize {
                *destination.add(element) = *source.add(element);
            }
            cache_writeback(destination as usize, LINE);
        }
    }
}

/// `DECODE_OPERATOR_ROPE_APPEND`: the units of the module documentation,
/// dealt to the workers in turn, queries first, then keys, then values.
pub fn rope_append(args: &RopeAppendArgs, worker: Worker) -> i64 {
    let valid = whole_lines(args.context)
        && args.tokens != 0
        && args.position < args.context
        && args.tokens <= args.context - args.position
        && whole_lines(args.head_dim)
        && args.rotated_dimensions != 0
        && args.rotated_dimensions.is_multiple_of(2)
        && args.rotated_dimensions <= args.head_dim
        && args.kv_heads != 0
        && args.query_heads.is_multiple_of(args.kv_heads)
        && args.query_heads != 0
        && (args.style == DECODE_ROPE_INTERLEAVED || args.style == DECODE_ROPE_HALVES)
        && (args.cache_format == DECODE_CACHE_F32 || args.cache_format == DECODE_CACHE_F16)
        && line_aligned(args.qkv)
        && line_strides(&[args.qkv_stride_bytes])
        && args.rope_table != 0
        && args.rope_table.is_multiple_of(4)
        && line_aligned(args.key_cache)
        && line_aligned(args.value_cache);
    if !valid {
        return STATUS_BAD_ARGUMENTS;
    }

    let head_dim = args.head_dim as usize;
    let pairs = args.rotated_dimensions as usize / 2;
    let query_heads = args.query_heads as usize;
    let kv_heads = args.kv_heads as usize;
    let table_index = rope_table_index(args.position, 0, args.rotated_dimensions) as usize;
    let tokens = Tokens {
        style: args.style,
        position: args.position,
        count: args.tokens as usize,
        context: args.context,
        head_dim,
        pairs,
        query_elements: query_heads * head_dim,
        kv_elements: kv_heads * head_dim,
        qkv: args.qkv as usize as *mut f32,
        qkv_stride: args.qkv_stride_bytes as usize / 4,
        table: (args.rope_table as usize + table_index * 4) as *const f32,
        key_cache: args.key_cache as usize as *mut f32,
        value_cache: args.value_cache as usize as *mut f32,
    };
    let f16 = args.cache_format == DECODE_CACHE_F16;
    let block = DECODE_BLOCK as usize;
    let key_units_per_head = if f16 { head_dim / 2 } else { head_dim - pairs };
    // Value dimensions of one unit: a line, or in f16 the whole row when a
    // line of 32 dimensions does not divide it.
    let value_unit_dimensions = match (f16, head_dim.is_multiple_of(2 * block)) {
        (false, _) => block,
        (true, true) => 2 * block,
        (true, false) => head_dim,
    };
    // A value row of whole lines is written for each token by its own units;
    // the rows that share lines, for all the tokens by one unit of a head.
    let shared_rows = value_unit_dimensions % (2 * block) != 0 && f16;
    let value_tokens = if shared_rows { 1 } else { tokens.count };
    let value_units_per_head = head_dim / value_unit_dimensions;
    let query_units = tokens.count * query_heads;
    let key_units_per_segment = kv_heads * key_units_per_head;
    let key_units = tokens.segments() * key_units_per_segment;
    let value_units_per_token = kv_heads * value_units_per_head;
    let units = query_units + key_units + value_tokens * value_units_per_token;
    for unit in worker.items(units) {
        // SAFETY: each unit index lies within its kind; units write
        // disjoint lines (module documentation), and each unit is dealt to
        // one worker.
        unsafe {
            if unit < query_units {
                tokens.rotate_query(unit / query_heads, unit % query_heads);
            } else if unit < query_units + key_units {
                let key_unit = unit - query_units;
                let segment = tokens.segment(key_unit / key_units_per_segment);
                let head_unit = key_unit % key_units_per_segment;
                let (kv_head, index) = (
                    head_unit / key_units_per_head,
                    head_unit % key_units_per_head,
                );
                if f16 {
                    tokens.append_key_f16(segment, kv_head, index);
                } else {
                    tokens.append_key(segment, kv_head, index);
                }
            } else {
                let value_unit = unit - query_units - key_units;
                let token = value_unit / value_units_per_token;
                let head_unit = value_unit % value_units_per_token;
                let (kv_head, index) = (
                    head_unit / value_units_per_head,
                    head_unit % value_units_per_head,
                );
                if shared_rows {
                    for token in 0..tokens.count {
                        tokens.append_value_f16(token, kv_head, index, value_unit_dimensions);
                    }
                } else if f16 {
                    tokens.append_value_f16(token, kv_head, index, value_unit_dimensions);
                } else {
                    tokens.append_value(token, kv_head, index);
                }
            }
        }
    }
    0
}
