//! Attention of one query per head over the key/value cache, for decoding.
//!
//! Query head `h` is computed by the worker that
//! `et_llm::abi::decode_attention_worker` names, from key/value head
//! `k = h / (query_heads / kv_heads)`, over positions `0 .. n`:
//!
//! ```text
//! q'      = q_h scale log2(e)                        workspace, head_dim f32
//! s[t]    = q' . K_k[t]                              16 positions per block
//! s[t]    = -inf                  for n <= t < 16 ceil(n / 16)
//! m       = max_t s[t]
//! p[t]    = 2^(s[t] - m);  l = sum_t p[t]            FEXP.PS
//! out_h   = (sum_t p[t] V_k[t]) FRCP(l)
//! ```
//!
//! The scores and probabilities occupy the remainder of the head's
//! workspace region. Keys are stored transposed in blocks of 16 positions,
//! so that block `b` contributes, for each dimension `j`, the product of the
//! broadcast `q'[j]` with line `(b, j)`: the 16 scores of the block
//! accumulate in the lanes of one register pair, with no reduction across
//! lanes. Values are stored by position; output line `r` accumulates
//! `p[t]` (broadcast) times line `r` of value row `t`.
//!
//! Registers: scores f0..f3 (two accumulator pairs, for even and odd
//! dimensions), keys f4..f7, broadcast queries f8, f9; output f0..f3 (two
//! pairs, for even and odd positions), broadcast probabilities f10, f11,
//! values f12..f15; the scale f31; the maximum f20; the reciprocal of the
//! sum f21.

use core::ptr::write_volatile;

use et_kernel::cache::{cache_invalidate, cache_writeback};
use et_kernel::simd::{
    broadcast_ps_bits, fadd_ps, fexp_ps, fmax_ps, fmul_ps, frcp_ps, fsub_ps, load_ps, store_ps,
};
use et_llm::abi::{
    DecodeAttentionArgs, decode_attention_worker, decode_attention_workspace_bytes_per_head,
};

use crate::isa::{LineBuffer, fp_asm, reduce_lanes_ps};
use crate::{HIGH_HALF, LINE, STATUS_BAD_ARGUMENTS, Worker, line_aligned, whole_lines};

/// Bit pattern of f32 negative infinity.
const NEGATIVE_INFINITY_BITS: u32 = 0xFF80_0000;

/// `DECODE_OPERATOR_ATTENTION`: the query heads of this worker, one at a
/// time.
pub fn decode_attention(args: &DecodeAttentionArgs, worker: Worker) -> i64 {
    let valid = args.kv_heads != 0
        && args.query_heads != 0
        && args.query_heads.is_multiple_of(args.kv_heads)
        && whole_lines(args.head_dim)
        && whole_lines(args.context)
        && args.positions != 0
        && args.positions <= args.context
        && line_aligned(args.query)
        && line_aligned(args.key_cache)
        && line_aligned(args.value_cache)
        && line_aligned(args.output)
        && line_aligned(args.workspace);
    if !valid {
        return STATUS_BAD_ARGUMENTS;
    }
    for head in 0..args.query_heads {
        let (shire, minion) =
            decode_attention_worker(head, args.query_heads, args.kv_heads, args.n_shires);
        if (shire, minion) == (worker.shire, worker.minion) {
            // SAFETY: the launcher validated the buffers for the shape; the
            // head's output and workspace belong to this worker alone.
            unsafe { attend_one_head(args, head) };
        }
    }
    0
}

/// Computes the output of query head `head`.
///
/// # Safety
/// The buffers of `args` must be valid for its shape, and no other hart may
/// access the head's output or workspace region.
unsafe fn attend_one_head(args: &DecodeAttentionArgs, head: u32) {
    let head_dim = args.head_dim as usize;
    let context = args.context as usize;
    let positions = args.positions as usize;
    let blocks = positions.div_ceil(16);
    let group = args.query_heads / args.kv_heads;
    let kv_head = (head / group) as usize;

    let query = args.query as usize + head as usize * head_dim * 4;
    let output = args.output as usize + head as usize * head_dim * 4;
    let keys = args.key_cache as usize + kv_head * context * head_dim * 4;
    let values = args.value_cache as usize + kv_head * context * head_dim * 4;
    let region_bytes = decode_attention_workspace_bytes_per_head(args.head_dim, args.context);
    let scaled_query = args.workspace as usize + head as usize * region_bytes as usize;
    let scores = scaled_query + head_dim * 4;
    let workspace_bytes = (head_dim + blocks * 16) * 4;
    let row_bytes = head_dim * 4;
    let mut line_buffer = LineBuffer::new();

    // SAFETY: the caller guarantees the buffers; the code between the PS
    // instructions uses no floating point.
    unsafe {
        cache_invalidate(query, row_bytes);
        cache_invalidate(keys, blocks * head_dim * LINE);
        cache_invalidate(values, positions * row_bytes);
        cache_invalidate(scaled_query, workspace_bytes);

        // q' = q scale log2(e).
        broadcast_ps_bits(args.scale_log2_bits, 31);
        for chunk in 0..head_dim / 8 {
            load_ps(0, query + 32 * chunk);
            fmul_ps::<0, 0, 31>();
            store_ps(0, scaled_query + 32 * chunk);
        }

        // Scores, 16 positions at a time.
        for block in 0..blocks {
            for register in 0..4 {
                broadcast_ps_bits(0, register);
            }
            let block_keys = keys + block * head_dim * LINE;
            for dimension in (0..head_dim).step_by(2) {
                score_two_dimensions(block_keys + dimension * LINE, scaled_query + dimension * 4);
            }
            fadd_ps::<0, 0, 2>();
            fadd_ps::<1, 1, 3>();
            store_ps(0, scores + block * LINE);
            store_ps(1, scores + block * LINE + HIGH_HALF);
        }
        // Positions beyond the last of the final block are excluded.
        for position in positions..blocks * 16 {
            write_volatile((scores + position * 4) as *mut u32, NEGATIVE_INFINITY_BITS);
        }

        // m = max_t s[t], into every lane of f20.
        broadcast_ps_bits(NEGATIVE_INFINITY_BITS, 0);
        broadcast_ps_bits(NEGATIVE_INFINITY_BITS, 1);
        for block in 0..blocks {
            load_ps(2, scores + block * LINE);
            load_ps(3, scores + block * LINE + HIGH_HALF);
            fmax_ps::<0, 0, 2>();
            fmax_ps::<1, 1, 3>();
        }
        fmax_ps::<0, 0, 1>();
        reduce_lanes_ps::<20, 0, 1, false>(&mut line_buffer);

        // p[t] = 2^(s[t] - m), in place; l = sum_t p[t]; f21 = 1 / l.
        broadcast_ps_bits(0, 4);
        broadcast_ps_bits(0, 5);
        for block in 0..blocks {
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
        fadd_ps::<4, 4, 5>();
        reduce_lanes_ps::<21, 4, 5, true>(&mut line_buffer);
        frcp_ps(21);

        // out = (sum_t p[t] V[t]) / l, one output line at a time.
        for line in 0..head_dim / 16 {
            for register in 0..4 {
                broadcast_ps_bits(0, register);
            }
            let column = values + line * LINE;
            let mut position = 0;
            while position + 2 <= positions {
                accumulate_two_positions(
                    scores + position * 4,
                    column + position * row_bytes,
                    row_bytes,
                );
                position += 2;
            }
            if position < positions {
                accumulate_one_position(scores + position * 4, column + position * row_bytes);
            }
            fadd_ps::<0, 0, 2>();
            fadd_ps::<1, 1, 3>();
            fmul_ps::<0, 0, 21>();
            fmul_ps::<1, 1, 21>();
            store_ps(0, output + line * LINE);
            store_ps(1, output + line * LINE + HIGH_HALF);
        }

        cache_writeback(output, row_bytes);
        cache_writeback(scaled_query, workspace_bytes);
    }
}

/// Accumulates dimensions `j` and `j + 1` of a key block into the scores:
/// `f0, f1 += K[j] q'[j]`, `f2, f3 += K[j + 1] q'[j + 1]`.
///
/// # Safety
/// `keys` must address two readable lines and `query` two readable f32;
/// f0..f3 hold the accumulators and f4..f9 no live values.
#[inline(always)]
unsafe fn score_two_dimensions(keys: usize, query: usize) {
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
