//! Rotary position embedding of one token, and the appending of its keys and
//! values to the caches.
//!
//! The work is divided into units that write disjoint lines, dealt to the
//! workers in turn. With an f32 cache (`cache_format` `DECODE_CACHE_F32`):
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
//! the units of the key write distinct lines. In f16 the two dimensions of
//! a line need not form a pair; each is computed from its own pair, whose
//! factors and projection elements are read and not written. A value row
//! of the position is the only part of its lines written during the
//! operator; the rest of a line it shares holds other positions, which the
//! unit preserves by invalidating the line before writing. The lines that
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

use crate::{LINE, STATUS_BAD_ARGUMENTS, Worker, line_aligned, whole_lines};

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

/// The token of one `DECODE_OPERATOR_ROPE_APPEND`: its shape and buffers.
struct Token {
    style: u32,
    position: u32,
    context: u32,
    head_dim: usize,
    /// Rotated pairs of each head: `rotated_dimensions / 2`.
    pairs: usize,
    /// Elements of the query projection, `query_heads head_dim`.
    query_elements: usize,
    /// Elements of the key projection, and of the value projection.
    kv_elements: usize,
    qkv: *mut f32,
    /// The cosine and sine of pair 0 at `position`.
    table: *const f32,
    /// The caches, of f32 elements; of f16 elements if `cache_format` is
    /// `DECODE_CACHE_F16`.
    key_cache: *mut f32,
    value_cache: *mut f32,
}

impl Token {
    /// The cosine and sine of pair `pair`, after invalidating their line.
    ///
    /// # Safety
    /// `pair` must be below `pairs`; the table is not written during the
    /// operator.
    unsafe fn factors(&self, pair: usize) -> (f32, f32) {
        // SAFETY: the launcher validated the table for every pair at
        // `position`.
        unsafe {
            let cosine = self.table.add(2 * pair);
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
    /// at `position`.
    fn key_cache_element(&self, kv_head: usize, dimension: usize) -> *mut f32 {
        let index = key_cache_index(
            kv_head as u32,
            self.position,
            dimension as u32,
            self.head_dim as u32,
            self.context,
        ) as usize;
        self.key_cache.wrapping_add(index)
    }

    /// Writes `value` to the key cache element `element` and writes its line
    /// back, after invalidating the line, whose other elements belong to
    /// other positions.
    ///
    /// # Safety
    /// `element` must be a key cache element at `position` whose line no
    /// other unit writes.
    unsafe fn store_key(element: *mut f32, value: f32) {
        // SAFETY: forwarded from the caller.
        unsafe {
            cache_invalidate(element as usize, 4);
            *element = value;
            cache_writeback(element as usize, 4);
        }
    }

    /// Dimension `dimension` of the key `key` (the address of its first
    /// element in `qkv`) after rotation: the rotated element of its pair
    /// below `2 pairs`, the projection element otherwise.
    ///
    /// # Safety
    /// As for [`Token::projection_element`].
    unsafe fn rotated_key_element(&self, key: *const f32, dimension: usize) -> f32 {
        // SAFETY: forwarded from the caller; the pair is below `pairs`.
        unsafe {
            if dimension >= 2 * self.pairs {
                return Self::projection_element(key, dimension);
            }
            let (pair, is_first) = dimension_pair(self.style, dimension, self.pairs);
            let (first, second) = pair_dimensions(self.style, pair, self.pairs);
            let (cosine, sine) = self.factors(pair);
            let x0 = Self::projection_element(key, first);
            let x1 = Self::projection_element(key, second);
            if is_first {
                x0 * cosine - x1 * sine
            } else {
                x0 * sine + x1 * cosine
            }
        }
    }

    /// Rotates query head `head` in place.
    ///
    /// # Safety
    /// `head` must be below `query_heads`, and no other unit write its
    /// lines.
    unsafe fn rotate_query(&self, head: usize) {
        // SAFETY: the launcher validated `qkv` for every query head; the
        // head occupies whole lines, since `head_dim` is a multiple of
        // DECODE_BLOCK and `qkv` is aligned.
        unsafe {
            let base = self.qkv.add(head * self.head_dim);
            cache_invalidate(base as usize, self.head_dim * 4);
            cache_invalidate(self.table as usize, self.pairs * 2 * 4);
            for pair in 0..self.pairs {
                let (first, second) = pair_dimensions(self.style, pair, self.pairs);
                let (cosine, sine) = (*self.table.add(2 * pair), *self.table.add(2 * pair + 1));
                let (x0, x1) = (*base.add(first), *base.add(second));
                *base.add(first) = x0 * cosine - x1 * sine;
                *base.add(second) = x0 * sine + x1 * cosine;
            }
            cache_writeback(base as usize, self.head_dim * 4);
        }
    }

    /// Unit `unit` of the key of head `kv_head`: the rotation of pair
    /// `unit` below `pairs`, and otherwise the copy of dimension `unit +
    /// pairs`.
    ///
    /// # Safety
    /// `kv_head` must be below `kv_heads` and `unit` below `head_dim -
    /// pairs`.
    unsafe fn append_key(&self, kv_head: usize, unit: usize) {
        // SAFETY: the launcher validated `qkv` and the key cache for the
        // shape and the position; the dimensions of distinct units are
        // distinct, so are the key cache lines they write.
        unsafe {
            let key = self.qkv.add(self.query_elements + kv_head * self.head_dim);
            if unit < self.pairs {
                let (first, second) = pair_dimensions(self.style, unit, self.pairs);
                let (cosine, sine) = self.factors(unit);
                let x0 = Self::projection_element(key, first);
                let x1 = Self::projection_element(key, second);
                Self::store_key(
                    self.key_cache_element(kv_head, first),
                    x0 * cosine - x1 * sine,
                );
                Self::store_key(
                    self.key_cache_element(kv_head, second),
                    x0 * sine + x1 * cosine,
                );
            } else {
                let dimension = unit + self.pairs;
                Self::store_key(
                    self.key_cache_element(kv_head, dimension),
                    Self::projection_element(key, dimension),
                );
            }
        }
    }

    /// Key line `line` of head `kv_head` in an f16 cache: dimensions
    /// `2 line` and `2 line + 1`, each rotated with its own pair or copied.
    ///
    /// # Safety
    /// `kv_head` must be below `kv_heads` and `line` below `head_dim / 2`.
    unsafe fn append_key_f16(&self, kv_head: usize, line: usize) {
        let key_cache = self.key_cache as *mut u16;
        let element = |dimension: usize| {
            key_cache.wrapping_add(key_cache_f16_index(
                kv_head as u32,
                self.position,
                dimension as u32,
                self.head_dim as u32,
                self.context,
            ) as usize)
        };
        // SAFETY: the launcher validated `qkv` and the key cache for the
        // shape and the position. The f16 elements of dimensions `2 line`
        // and `2 line + 1` of a position lie in one line (the first in its
        // lower 32 bytes, as the line of a block begins at an even multiple
        // of 32 bytes), which no other unit writes.
        unsafe {
            let key = self.qkv.add(self.query_elements + kv_head * self.head_dim);
            let first = 2 * line;
            let even = self.rotated_key_element(key, first);
            let odd = self.rotated_key_element(key, first + 1);
            let (even_element, odd_element) = (element(first), element(first + 1));
            cache_invalidate(even_element as usize, 2);
            *even_element = f16_element(even);
            *odd_element = f16_element(odd);
            cache_writeback(even_element as usize, 2);
        }
    }

    /// Copies `dimensions` dimensions of the value of head `kv_head`, from
    /// `unit dimensions`, into its row of an f16 value cache.
    ///
    /// # Safety
    /// `kv_head` must be below `kv_heads`, `dimensions` a multiple of
    /// DECODE_BLOCK that divides `head_dim`, and `unit` below `head_dim /
    /// dimensions`.
    unsafe fn append_value_f16(&self, kv_head: usize, unit: usize, dimensions: usize) {
        let first = unit * dimensions;
        let value_cache = self.value_cache as *mut u16;
        let element = |dimension: usize| {
            value_cache.wrapping_add(value_cache_f16_index(
                kv_head as u32,
                self.position,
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
            let source = self
                .qkv
                .add(self.query_elements + self.kv_elements + kv_head * self.head_dim + first);
            let destination = element(first);
            cache_invalidate(source as usize, dimensions * 4);
            cache_invalidate(destination as usize, dimensions * 2);
            for offset in 0..dimensions {
                *element(first + offset) = f16_element(*source.add(offset));
            }
            cache_writeback(destination as usize, dimensions * 2);
        }
    }

    /// Copies line `line` of the value of head `kv_head` into its row of
    /// the value cache.
    ///
    /// # Safety
    /// `kv_head` must be below `kv_heads` and `line` below `head_dim / 16`.
    unsafe fn append_value(&self, kv_head: usize, line: usize) {
        let first = line * DECODE_BLOCK as usize;
        // SAFETY: the launcher validated `qkv` and the value cache for the
        // shape and the position; the row of a position is line-aligned,
        // since `head_dim` is a multiple of DECODE_BLOCK, so each unit
        // writes one whole line.
        unsafe {
            let source = self
                .qkv
                .add(self.query_elements + self.kv_elements + kv_head * self.head_dim + first);
            let destination = self.value_cache.add(value_cache_index(
                kv_head as u32,
                self.position,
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
        && args.position < args.context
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
    let token = Token {
        style: args.style,
        position: args.position,
        context: args.context,
        head_dim,
        pairs,
        query_elements: query_heads * head_dim,
        kv_elements: kv_heads * head_dim,
        qkv: args.qkv as usize as *mut f32,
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
    let value_units_per_head = head_dim / value_unit_dimensions;
    let key_units = kv_heads * key_units_per_head;
    let units = query_heads + key_units + kv_heads * value_units_per_head;
    for unit in worker.items(units) {
        // SAFETY: each unit index lies within its kind; units write
        // disjoint lines (module documentation), and each unit is dealt to
        // one worker.
        unsafe {
            if unit < query_heads {
                token.rotate_query(unit);
            } else if unit < query_heads + key_units {
                let key_unit = unit - query_heads;
                let (kv_head, index) =
                    (key_unit / key_units_per_head, key_unit % key_units_per_head);
                if f16 {
                    token.append_key_f16(kv_head, index);
                } else {
                    token.append_key(kv_head, index);
                }
            } else {
                let value_unit = unit - query_heads - key_units;
                let (kv_head, index) = (
                    value_unit / value_units_per_head,
                    value_unit % value_units_per_head,
                );
                if f16 {
                    token.append_value_f16(kv_head, index, value_unit_dimensions);
                } else {
                    token.append_value(kv_head, index);
                }
            }
        }
    }
    0
}
