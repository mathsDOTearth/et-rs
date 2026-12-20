//! Rotary position embedding of one token, and the appending of its keys and
//! values to the caches.
//!
//! The work is divided into units that write disjoint lines, dealt to the
//! workers in turn:
//!
//! | Units | Count | Lines written |
//! |---|---|---|
//! | query head `h` | `query_heads` | the `head_dim / 16` lines of head `h` in `qkv` |
//! | key pair `p` of head `k` | `kv_heads rotated_dimensions / 2` | the key cache lines of the two dimensions of the pair |
//! | key dimension `d >= rotated_dimensions` of head `k` | `kv_heads (head_dim - rotated_dimensions)` | the key cache line of dimension `d` |
//! | value line `l` of head `k` | `kv_heads head_dim / 16` | line `l` of the value row of head `k` |
//!
//! A query head is one unit because, in the halves style, a pair spans two
//! lines of the head that other pairs share. A key cache line holds one
//! dimension of `DECODE_BLOCK` consecutive positions, so the units of the
//! key write distinct lines. The lines that units read and do not write
//! (the key and value projections and the table) are not written during
//! the operator, so their invalidation by many workers is harmless.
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
//! rotated values are identical on both.

use et_kernel::cache::{cache_invalidate, cache_writeback};
use et_llm::abi::{
    DECODE_BLOCK, DECODE_ROPE_HALVES, DECODE_ROPE_INTERLEAVED, RopeAppendArgs, key_cache_index,
    rope_table_index, value_cache_index,
};

use crate::{LINE, STATUS_BAD_ARGUMENTS, Worker, line_aligned, whole_lines};

/// Indices of the two dimensions of pair `pair` within a head.
fn pair_dimensions(style: u32, pair: usize, pairs: usize) -> (usize, usize) {
    if style == DECODE_ROPE_HALVES {
        (pair, pair + pairs)
    } else {
        (2 * pair, 2 * pair + 1)
    }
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
    let key_units_per_head = head_dim - pairs;
    let value_units_per_head = head_dim / DECODE_BLOCK as usize;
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
                token.append_key(key_unit / key_units_per_head, key_unit % key_units_per_head);
            } else {
                let value_unit = unit - query_heads - key_units;
                token.append_value(
                    value_unit / value_units_per_head,
                    value_unit % value_units_per_head,
                );
            }
        }
    }
    0
}
