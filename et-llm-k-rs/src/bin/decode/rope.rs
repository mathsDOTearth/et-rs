//! Rotary position embedding of one token, and the appending of its keys and
//! values to the caches.
//!
//! The work (a few thousand multiplications) is done by worker 0 in scalar
//! f32 arithmetic, which holds no PS state. Each pair is rotated as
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

/// `DECODE_OPERATOR_ROPE_APPEND`, on worker 0.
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
    if worker.index != 0 {
        return 0;
    }

    let head_dim = args.head_dim as usize;
    let pairs = args.rotated_dimensions as usize / 2;
    let query_elements = args.query_heads as usize * head_dim;
    let kv_elements = args.kv_heads as usize * head_dim;
    let qkv = args.qkv as usize as *mut f32;
    let table_index = rope_table_index(args.position, 0, args.rotated_dimensions) as usize;
    let table = (args.rope_table as usize + table_index * 4) as *const f32;
    let key_cache = args.key_cache as usize as *mut f32;
    let value_cache = args.value_cache as usize as *mut f32;

    // SAFETY: the launcher validated every buffer for the shape and the
    // position; worker 0 alone writes them in this launch.
    unsafe {
        cache_invalidate(qkv as usize, (query_elements + 2 * kv_elements) * 4);
        cache_invalidate(table as usize, pairs * 2 * 4);

        // Queries, in place.
        for head in 0..args.query_heads as usize {
            let base = qkv.add(head * head_dim);
            for pair in 0..pairs {
                let (first, second) = pair_dimensions(args.style, pair, pairs);
                let (cosine, sine) = (*table.add(2 * pair), *table.add(2 * pair + 1));
                let (x0, x1) = (*base.add(first), *base.add(second));
                *base.add(first) = x0 * cosine - x1 * sine;
                *base.add(second) = x0 * sine + x1 * cosine;
            }
        }
        cache_writeback(qkv as usize, query_elements * 4);

        for kv_head in 0..args.kv_heads {
            // Keys: one element in each of `head_dim` consecutive lines.
            let key_index = |dimension: usize| {
                key_cache_index(
                    kv_head,
                    args.position,
                    dimension as u32,
                    args.head_dim,
                    args.context,
                ) as usize
            };
            let key_lines = key_cache.add(key_index(0) & !(DECODE_BLOCK as usize - 1)) as usize;
            cache_invalidate(key_lines, head_dim * LINE);
            let key = qkv.add(query_elements + kv_head as usize * head_dim);
            for pair in 0..pairs {
                let (first, second) = pair_dimensions(args.style, pair, pairs);
                let (cosine, sine) = (*table.add(2 * pair), *table.add(2 * pair + 1));
                let (x0, x1) = (*key.add(first), *key.add(second));
                *key_cache.add(key_index(first)) = x0 * cosine - x1 * sine;
                *key_cache.add(key_index(second)) = x0 * sine + x1 * cosine;
            }
            for dimension in 2 * pairs..head_dim {
                *key_cache.add(key_index(dimension)) = *key.add(dimension);
            }
            cache_writeback(key_lines, head_dim * LINE);

            // Values: one row of `head_dim` elements.
            let value = qkv.add(query_elements + kv_elements + kv_head as usize * head_dim);
            let row = value_cache.add(value_cache_index(
                kv_head,
                args.position,
                0,
                args.head_dim,
                args.context,
            ) as usize);
            cache_invalidate(row as usize, head_dim * 4);
            for dimension in 0..head_dim {
                *row.add(dimension) = *value.add(dimension);
            }
            cache_writeback(row as usize, head_dim * 4);
        }
    }
    0
}
