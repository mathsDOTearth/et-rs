//! Partial sums of the Q4_K and Q6_K matrix-vector products.
//!
//! Both formats are streams of 64-byte *entries* (see `et_llm::abi`): the
//! first 32 bytes hold word `i` of row `16 g + i`, the second 32 bytes that
//! of row `16 g + 8 + i`, so that one FLQ2 pair loads an entry into a
//! register pair, lane `i` belonging to one row. The loads are pipelined
//! one entry ahead, as in the Q8_0 product: each step loads the following
//! entry into one of two register banks whilst the arithmetic of the
//! current entry, in the other bank, executes. The last entry of a split
//! reloads itself rather than read beyond the split.
//!
//! Fields are extracted from the packed words by FSLLI.PI followed by
//! FSRLI.PI (unsigned) or FSRAI.PI (signed), the 4-bit values of Q4_K by
//! FSRLI.PI and FANDI.PI (see below), and converted by FCVT.PS.PW, which is
//! exact for them. Shift amounts are encoded as the FP register of that
//! number (`f28` for 28), as are the low five bits of the FANDI.PI
//! immediate (`f15` for 15, `f16` for 240), and the rs2 selector of
//! FCVT.PS.PW, zero, as `f0`. FBCX.PS from `x0` clears a register.
//!
//! # Q4_K
//!
//! A super-block of a row group is four chunks of nine entries: eight of
//! 4-bit values, whose byte `b` of word `p` holds column `64 c + 4 p + b` in
//! its low nibble (sub-block `a = 2 c`) and column `64 c + 32 + 4 p + b` in
//! its high nibble (sub-block `b = 2 c + 1`), then the chunk words. With
//! the weight `d sc q - dmin m`, a row's sum over the super-block is
//!
//! ```text
//! d T + (-dmin) U,   T = sum sc_s A_s,   U = sum m_s X_s,
//! A_s = sum q x,     X_s = sum x         over sub-block s
//! ```
//!
//! (the factorisation of llama.cpp's Q4_K dot products). Each value step
//! accumulates `A_a`, `A_b`, `X_a` and `X_b`; the chunk-word step adds the
//! chunk's terms to `T` and `U` and collects byte `c` of the factor word
//! into `D`; the end of the super-block converts `d'` and `n'` from `D` and
//! adds `d' T + n' U` to the partial sum.
//!
//! The two nibbles of a byte are taken by one shift of the word, `w >> 8
//! b`, shared by both, and a FANDI.PI each: with 15 for the low nibble,
//! `q`, and with 240 for the high nibble, which gives `16 q`. `A_b` is thus
//! accumulated as `16 A_b`, and the chunk-word step takes `16 sc_a` from
//! the chunk words (by a right shift four bits shorter, the bits below the
//! field being zero after the left shift) and the other fields as they are,
//! so that `T` is 16 times its value. The end of the super-block multiplies
//! `n'` by 16 to match, so that the partial sums are 16 times their values,
//! a factor removed with that of the f16 factors at the end. The minima are
//! not taken at 16 times their values in the same way, since the four bits
//! below them after the left shift belong to the next lower field. A
//! rounded product or sum scaled by a power of two is the
//! rounding of the scaled operation, so that every intermediate value is
//! that of the unscaled evaluation, scaled, and the result is identical,
//! unless a value lies within a factor of 16 of the f32 subnormal range,
//! which is flushed to zero.
//!
//! Registers: partial sums f0, f1; `A_a` f2, f3; `A_b` f4, f5; `X_a` f6;
//! `X_b` f7; `T` f8, f9; `U` f10, f11; `D` f12, f13; banks f14, f15 and
//! f16, f17; inputs f18..f21; temporaries f22..f31. Pairs hold the low and
//! the high rows; `X` is common to every row.
//!
//! # Q6_K
//!
//! A super-block of a row group is four quarters, each a scale entry and
//! twelve entries of values (three per scale group of 16 columns), then a
//! 32-byte factor block. Word `t` of group `s` holds `v = q - 32` of column
//! `16 s + 5 t + u` in bits `6 u .. 6 u + 6`, extracted with sign by `(w <<
//! (26 - 6 u)) >> 26`, and two bits of `v` of column `16 s + 15` in bits 30
//! and 31, which the three words assemble. A row's sum is `d T` with `T =
//! sum sc_s A_s`, `A_s = sum v x` over group `s`.
//!
//! The scale words are loaded into f10, f11 rather than into a bank, by the
//! last step of the preceding quarter, after its last use of them, so that
//! every quarter holds twelve entries of values in alternating banks.
//!
//! Registers: partial sums f0, f1; `A` of even fields f2, f3 and of odd
//! fields f4, f5 (two chains); `T` f6, f7; the last value of the group, f8,
//! f9; scale words f10, f11; factor block f12; banks f13, f14 and f15, f16;
//! inputs f17..f21; temporaries f22..f31.

use et_kernel::simd::{broadcast_ps_bits, fmul_ps};
use et_llm::abi::{
    Q4_K_BLOCK_COLUMNS, Q4_K_CHUNK_BYTES, Q4_K_FACTOR_EXPONENT_BIAS, Q4_K_GROUP_BLOCK_BYTES,
    Q6_K_BLOCK_COLUMNS, Q6_K_FACTOR_EXPONENT_BIAS, Q6_K_GROUP_BLOCK_BYTES, Q6_K_QUARTER_BYTES,
};

use crate::isa::fp_asm;
use crate::prefetch::RollingPrefetch;

/// Bytes of one entry.
const ENTRY_BYTES: usize = 64;
/// Bytes of the inputs of one super-block.
const SUPER_BLOCK_INPUT_BYTES: usize = Q4_K_BLOCK_COLUMNS as usize * 4;
/// Exponent of the factor 16 by which the Q4_K kernel's sum `T`, factor
/// `n'` and hence partial sums exceed their true values (see the module
/// documentation).
const Q4_K_SUM_SCALE_EXPONENT: u32 = 4;
/// Bit pattern of the f32 `2^-(Q4_K_FACTOR_EXPONENT_BIAS + 4)`, which
/// removes both the factor of the f16 factors and that of the sums.
const Q4_K_UNBIAS_BITS: u32 = (127 - Q4_K_FACTOR_EXPONENT_BIAS - Q4_K_SUM_SCALE_EXPONENT) << 23;
/// Bit pattern of the f32 `2^Q4_K_SUM_SCALE_EXPONENT`, by which `n'` is
/// multiplied.
const Q4_K_SUM_SCALE_BITS: u32 = (127 + Q4_K_SUM_SCALE_EXPONENT) << 23;
/// Bit pattern of the f32 `2^-Q6_K_FACTOR_EXPONENT_BIAS`.
const Q6_K_UNBIAS_BITS: u32 = (127 - Q6_K_FACTOR_EXPONENT_BIAS) << 23;
/// Byte offset of the factor block within a Q6_K super-block.
const Q6_K_FACTOR_OFFSET: usize = 4 * Q6_K_QUARTER_BYTES as usize;
const _: () = assert!(Q4_K_BLOCK_COLUMNS == Q6_K_BLOCK_COLUMNS);

/// Leaves in f0 and f1 the partial sums of a row group of a Q4_K matrix over
/// `super_blocks` consecutive super-blocks, whose weights begin at
/// `weights` and inputs at `input`.
///
/// # Safety
/// `weights` must address `super_blocks` readable, 32-byte aligned Q4_K
/// super-blocks of a row group and `input` `256 super_blocks` readable f32;
/// `super_blocks` must be nonzero, and `prefetch` that of these weights.
/// Every FP register is overwritten.
pub(crate) unsafe fn q4_k_partial_sums(
    weights: usize,
    input: usize,
    super_blocks: usize,
    prefetch: &mut RollingPrefetch,
) {
    let block_bytes = Q4_K_GROUP_BLOCK_BYTES as usize;
    let chunk_bytes = Q4_K_CHUNK_BYTES as usize;
    let last_entry = weights + super_blocks * block_bytes - ENTRY_BYTES;
    // SAFETY: per the caller; between the asm blocks only integer code runs,
    // so the registers of the module documentation survive. Every load
    // addresses an entry of the stream.
    unsafe {
        for register in 0..14 {
            broadcast_ps_bits(0, register);
        }
        load_entry::<14, 15>(weights);
        let (mut block, mut block_input) = (weights, input);
        for _ in 0..super_blocks {
            let chunk_input = |chunk: usize| block_input + chunk * 64 * 4;
            prefetch.advance(block);
            q4_k_chunk::<14, 15, 16, 17, 0>(block, chunk_input(0), last_entry);
            prefetch.advance(block + chunk_bytes);
            q4_k_chunk::<16, 17, 14, 15, 1>(block + chunk_bytes, chunk_input(1), last_entry);
            prefetch.advance(block + 2 * chunk_bytes);
            q4_k_chunk::<14, 15, 16, 17, 2>(block + 2 * chunk_bytes, chunk_input(2), last_entry);
            prefetch.advance(block + 3 * chunk_bytes);
            q4_k_chunk::<16, 17, 14, 15, 3>(block + 3 * chunk_bytes, chunk_input(3), last_entry);
            q4_k_super_block_end();
            block += block_bytes;
            block_input += SUPER_BLOCK_INPUT_BYTES;
        }
        broadcast_ps_bits(Q4_K_UNBIAS_BITS, 2);
        fmul_ps::<0, 0, 2>();
        fmul_ps::<1, 1, 2>();
    }
}

/// Leaves in f0 and f1 the partial sums of a row group of a Q6_K matrix over
/// `super_blocks` consecutive super-blocks, whose weights begin at
/// `weights` and inputs at `input`.
///
/// # Safety
/// As [`q4_k_partial_sums`], for Q6_K super-blocks.
pub(crate) unsafe fn q6_k_partial_sums(
    weights: usize,
    input: usize,
    super_blocks: usize,
    prefetch: &mut RollingPrefetch,
) {
    let block_bytes = Q6_K_GROUP_BLOCK_BYTES as usize;
    let quarter_bytes = Q6_K_QUARTER_BYTES as usize;
    let last_block = weights + (super_blocks - 1) * block_bytes;
    // SAFETY: as for `q4_k_partial_sums`.
    unsafe {
        for register in 0..8 {
            broadcast_ps_bits(0, register);
        }
        load_entry::<10, 11>(weights);
        load_entry::<13, 14>(weights + ENTRY_BYTES);
        let (mut block, mut block_input) = (weights, input);
        for _ in 0..super_blocks {
            for quarter in 0..4 {
                let quarter_weights = block + quarter * quarter_bytes;
                prefetch.advance(quarter_weights);
                if quarter == 3 {
                    load_factor_block(block + Q6_K_FACTOR_OFFSET);
                }
                // The scale words and first entry of values that follow the
                // quarter; the last quarter of a split reloads its own.
                let (next_scales, next_values) = if quarter < 3 {
                    let next = quarter_weights + quarter_bytes;
                    (next, next + ENTRY_BYTES)
                } else if block != last_block {
                    let next = block + block_bytes;
                    (next, next + ENTRY_BYTES)
                } else {
                    (
                        quarter_weights,
                        quarter_weights + quarter_bytes - ENTRY_BYTES,
                    )
                };
                q6_k_quarter(quarter_weights, block_input + quarter * 64 * 4, next_values);
                load_entry::<10, 11>(next_scales);
            }
            q6_k_super_block_end();
            block += block_bytes;
            block_input += SUPER_BLOCK_INPUT_BYTES;
        }
        broadcast_ps_bits(Q6_K_UNBIAS_BITS, 2);
        fmul_ps::<0, 0, 2>();
        fmul_ps::<1, 1, 2>();
    }
}

/// Loads the entry at `entry` into `f{LO}` (rows `16 g + i`) and `f{HI}`
/// (rows `16 g + 8 + i`) (FLQ2).
///
/// # Safety
/// `entry` must address 64 readable, 32-byte aligned bytes, and the two
/// registers hold no live value.
#[inline(always)]
unsafe fn load_entry<const LO: u8, const HI: u8>(entry: usize) {
    // SAFETY: as stated by the caller.
    unsafe {
        fp_asm!(
            ".insn i 0x07, 5, f{lo}, 0({entry})",
            ".insn i 0x07, 5, f{hi}, 32({entry})",
            lo = const LO,
            hi = const HI,
            entry = in(reg) entry,
            options(nostack),
        )
    }
}

// ---------------------------------------------------------------------------
// Q4_K
// ---------------------------------------------------------------------------

/// One chunk of a Q4_K super-block at `chunk`, with the inputs of its 64
/// columns at `input`: its first entry is in bank `(A_LO, A_HI)`, and the
/// following chunk's first entry is left in bank `(B_LO, B_HI)`, unless the
/// chunk words are `last_entry`, which is then reloaded.
///
/// # Safety
/// As [`q4_k_partial_sums`], whose register state is assumed.
#[inline(always)]
unsafe fn q4_k_chunk<
    const A_LO: u8,
    const A_HI: u8,
    const B_LO: u8,
    const B_HI: u8,
    const CHUNK: u8,
>(
    chunk: usize,
    input: usize,
    last_entry: usize,
) {
    let words = chunk + 8 * ENTRY_BYTES;
    // SAFETY: per the caller.
    unsafe {
        for pair in 0..4 {
            let entry = chunk + 2 * pair * ENTRY_BYTES;
            let entry_input = input + 2 * pair * 16;
            q4_k_values::<A_LO, A_HI, B_LO, B_HI>(entry + ENTRY_BYTES, entry_input);
            q4_k_values::<B_LO, B_HI, A_LO, A_HI>(entry + 2 * ENTRY_BYTES, entry_input + 16);
        }
        let next = if words == last_entry {
            words
        } else {
            words + ENTRY_BYTES
        };
        q4_k_chunk_words::<A_LO, A_HI, B_LO, B_HI, CHUNK>(next);
    }
}

/// Accumulates the entry of 4-bit values in `(f{LO}, f{HI})`, entry `p` of
/// chunk `c`, into `A_a`, `A_b`, `X_a` and `X_b`, the inputs of columns `64
/// c + 4 p ..` being at `input` and those of columns `64 c + 32 + 4 p ..` at
/// `input + 128`; first loads the entry at `next` into `(f{NEXT_LO},
/// f{NEXT_HI})`.
///
/// Bytes 0 and 1 of each word are taken from the word and from `w >> 8`,
/// bytes 2 and 3 from `w >> 16` and `w >> 24`: the low nibble of a byte by
/// FANDI.PI with 15 (`q`), the high nibble by FANDI.PI with 240 (`16 q`).
/// The terms of every sub-block are accumulated in ascending byte order.
///
/// # Safety
/// As [`q4_k_partial_sums`], whose register state is assumed.
#[inline(always)]
unsafe fn q4_k_values<const LO: u8, const HI: u8, const NEXT_LO: u8, const NEXT_HI: u8>(
    next: usize,
    input: usize,
) {
    // SAFETY: per the caller.
    unsafe {
        fp_asm!(
            ".insn i 0x07, 5, f{next_lo}, 0({next})",
            ".insn i 0x07, 5, f{next_hi}, 32({next})",
            // Bytes 0 and 1: inputs of sub-blocks a and b.
            ".insn i 0x0b, 0, f18, 0({input})",
            ".insn i 0x0b, 0, f19, 128({input})",
            ".insn i 0x0b, 0, f20, 4({input})",
            ".insn i 0x0b, 0, f21, 132({input})",
            // w >> 8, and w >> 16 for bytes 2 and 3.
            ".insn r 0x7b, 5, 39, f22, f{lo}, f8",
            ".insn r 0x7b, 5, 39, f23, f{hi}, f8",
            ".insn r 0x7b, 5, 39, f30, f{lo}, f16",
            ".insn r 0x7b, 5, 39, f31, f{hi}, f16",
            // q (sub-block a) and 16 q (sub-block b) of bytes 0 and 1.
            ".insn r 0x3f, 1, 2, f24, f{lo}, f15",
            ".insn r 0x3f, 1, 2, f25, f{hi}, f15",
            ".insn r 0x3f, 1, 30, f26, f{lo}, f16",
            ".insn r 0x3f, 1, 30, f27, f{hi}, f16",
            ".insn r 0x3f, 1, 2, f28, f22, f15",
            ".insn r 0x3f, 1, 2, f29, f23, f15",
            ".insn r 0x3f, 1, 30, f22, f22, f16",
            ".insn r 0x3f, 1, 30, f23, f23, f16",
            ".insn r 0x7b, 0, 104, f24, f24, f0",
            ".insn r 0x7b, 0, 104, f25, f25, f0",
            ".insn r 0x7b, 0, 104, f26, f26, f0",
            ".insn r 0x7b, 0, 104, f27, f27, f0",
            ".insn r 0x7b, 0, 104, f28, f28, f0",
            ".insn r 0x7b, 0, 104, f29, f29, f0",
            ".insn r 0x7b, 0, 104, f22, f22, f0",
            ".insn r 0x7b, 0, 104, f23, f23, f0",
            // A_a += q x; A_b += 16 q x; X_a, X_b += x.
            ".insn r4 0x5b, 0, 0, f2, f24, f18, f2",
            ".insn r4 0x5b, 0, 0, f3, f25, f18, f3",
            ".insn r 0x7b, 0, 0, f6, f6, f18",
            ".insn r4 0x5b, 0, 0, f4, f26, f19, f4",
            ".insn r4 0x5b, 0, 0, f5, f27, f19, f5",
            ".insn r 0x7b, 0, 0, f7, f7, f19",
            ".insn r4 0x5b, 0, 0, f2, f28, f20, f2",
            ".insn r4 0x5b, 0, 0, f3, f29, f20, f3",
            ".insn r 0x7b, 0, 0, f6, f6, f20",
            ".insn r4 0x5b, 0, 0, f4, f22, f21, f4",
            ".insn r4 0x5b, 0, 0, f5, f23, f21, f5",
            ".insn r 0x7b, 0, 0, f7, f7, f21",
            // Bytes 2 and 3.
            ".insn i 0x0b, 0, f18, 8({input})",
            ".insn i 0x0b, 0, f19, 136({input})",
            ".insn i 0x0b, 0, f20, 12({input})",
            ".insn i 0x0b, 0, f21, 140({input})",
            ".insn r 0x7b, 5, 39, f22, f{lo}, f24",
            ".insn r 0x7b, 5, 39, f23, f{hi}, f24",
            ".insn r 0x3f, 1, 2, f24, f30, f15",
            ".insn r 0x3f, 1, 2, f25, f31, f15",
            ".insn r 0x3f, 1, 30, f26, f30, f16",
            ".insn r 0x3f, 1, 30, f27, f31, f16",
            ".insn r 0x3f, 1, 2, f28, f22, f15",
            ".insn r 0x3f, 1, 2, f29, f23, f15",
            ".insn r 0x3f, 1, 30, f22, f22, f16",
            ".insn r 0x3f, 1, 30, f23, f23, f16",
            ".insn r 0x7b, 0, 104, f24, f24, f0",
            ".insn r 0x7b, 0, 104, f25, f25, f0",
            ".insn r 0x7b, 0, 104, f26, f26, f0",
            ".insn r 0x7b, 0, 104, f27, f27, f0",
            ".insn r 0x7b, 0, 104, f28, f28, f0",
            ".insn r 0x7b, 0, 104, f29, f29, f0",
            ".insn r 0x7b, 0, 104, f22, f22, f0",
            ".insn r 0x7b, 0, 104, f23, f23, f0",
            ".insn r4 0x5b, 0, 0, f2, f24, f18, f2",
            ".insn r4 0x5b, 0, 0, f3, f25, f18, f3",
            ".insn r 0x7b, 0, 0, f6, f6, f18",
            ".insn r4 0x5b, 0, 0, f4, f26, f19, f4",
            ".insn r4 0x5b, 0, 0, f5, f27, f19, f5",
            ".insn r 0x7b, 0, 0, f7, f7, f19",
            ".insn r4 0x5b, 0, 0, f2, f28, f20, f2",
            ".insn r4 0x5b, 0, 0, f3, f29, f20, f3",
            ".insn r 0x7b, 0, 0, f6, f6, f20",
            ".insn r4 0x5b, 0, 0, f4, f22, f21, f4",
            ".insn r4 0x5b, 0, 0, f5, f23, f21, f5",
            ".insn r 0x7b, 0, 0, f7, f7, f21",
            lo = const LO,
            hi = const HI,
            next_lo = const NEXT_LO,
            next_hi = const NEXT_HI,
            next = in(reg) next,
            input = in(reg) input,
            options(nostack),
        )
    }
}

/// Adds the terms of chunk `CHUNK` to `T` and `U`, its chunk words being in
/// `(f{LO}, f{HI})`, collects byte `CHUNK` of the factor word into `D` and
/// clears `A` and `X`; first loads the entry at `next` into `(f{NEXT_LO},
/// f{NEXT_HI})`.
///
/// # Safety
/// As [`q4_k_partial_sums`], whose register state is assumed.
#[inline(always)]
unsafe fn q4_k_chunk_words<
    const LO: u8,
    const HI: u8,
    const NEXT_LO: u8,
    const NEXT_HI: u8,
    const CHUNK: u8,
>(
    next: usize,
) {
    const { assert!(CHUNK < 4, "q4_k_chunk_words: chunk above 3") };
    // SAFETY: per the caller.
    unsafe {
        fp_asm!(
            ".insn i 0x07, 5, f{next_lo}, 0({next})",
            ".insn i 0x07, 5, f{next_hi}, 32({next})",
            // Field k (sc_a, sc_b, m_a, m_b): w << (26 - 6 k), shifted
            // right by 22 for sc_a, giving 16 sc_a (the bits below it being
            // zero), and by 26 for the others.
            ".insn r 0x7b, 1, 39, f22, f{lo}, f26",
            ".insn r 0x7b, 1, 39, f23, f{hi}, f26",
            ".insn r 0x7b, 1, 39, f24, f{lo}, f20",
            ".insn r 0x7b, 1, 39, f25, f{hi}, f20",
            ".insn r 0x7b, 1, 39, f26, f{lo}, f14",
            ".insn r 0x7b, 1, 39, f27, f{hi}, f14",
            ".insn r 0x7b, 1, 39, f28, f{lo}, f8",
            ".insn r 0x7b, 1, 39, f29, f{hi}, f8",
            ".insn r 0x7b, 5, 39, f22, f22, f22",
            ".insn r 0x7b, 5, 39, f23, f23, f22",
            ".insn r 0x7b, 5, 39, f24, f24, f26",
            ".insn r 0x7b, 5, 39, f25, f25, f26",
            ".insn r 0x7b, 5, 39, f26, f26, f26",
            ".insn r 0x7b, 5, 39, f27, f27, f26",
            ".insn r 0x7b, 5, 39, f28, f28, f26",
            ".insn r 0x7b, 5, 39, f29, f29, f26",
            ".insn r 0x7b, 0, 104, f22, f22, f0",
            ".insn r 0x7b, 0, 104, f23, f23, f0",
            ".insn r 0x7b, 0, 104, f24, f24, f0",
            ".insn r 0x7b, 0, 104, f25, f25, f0",
            ".insn r 0x7b, 0, 104, f26, f26, f0",
            ".insn r 0x7b, 0, 104, f27, f27, f0",
            ".insn r 0x7b, 0, 104, f28, f28, f0",
            ".insn r 0x7b, 0, 104, f29, f29, f0",
            // T += 16 sc_a A_a + sc_b (16 A_b); U += m_a X_a + m_b X_b.
            ".insn r4 0x5b, 0, 0, f8, f22, f2, f8",
            ".insn r4 0x5b, 0, 0, f9, f23, f3, f9",
            ".insn r4 0x5b, 0, 0, f10, f26, f6, f10",
            ".insn r4 0x5b, 0, 0, f11, f27, f6, f11",
            ".insn r4 0x5b, 0, 0, f8, f24, f4, f8",
            ".insn r4 0x5b, 0, 0, f9, f25, f5, f9",
            ".insn r4 0x5b, 0, 0, f10, f28, f7, f10",
            ".insn r4 0x5b, 0, 0, f11, f29, f7, f11",
            // D |= (w >> 24) << 8 c.
            ".insn r 0x7b, 5, 39, f30, f{lo}, f24",
            ".insn r 0x7b, 5, 39, f31, f{hi}, f24",
            ".insn r 0x7b, 1, 39, f30, f30, f{shift}",
            ".insn r 0x7b, 1, 39, f31, f31, f{shift}",
            ".insn r 0x7b, 6, 3, f12, f12, f30",
            ".insn r 0x7b, 6, 3, f13, f13, f31",
            // A = X = 0 for the next chunk.
            ".insn i 0x0b, 3, f2, x0, 0",
            ".insn i 0x0b, 3, f3, x0, 0",
            ".insn i 0x0b, 3, f4, x0, 0",
            ".insn i 0x0b, 3, f5, x0, 0",
            ".insn i 0x0b, 3, f6, x0, 0",
            ".insn i 0x0b, 3, f7, x0, 0",
            lo = const LO,
            hi = const HI,
            next_lo = const NEXT_LO,
            next_hi = const NEXT_HI,
            shift = const 8 * CHUNK,
            next = in(reg) next,
            options(nostack),
        )
    }
}

/// Adds `d' T + 16 n' U` to the partial sums, `d'` and `n'` being the f16
/// halves of the factor words in `D`, and clears `T`, `U` and `D`.
///
/// # Safety
/// As [`q4_k_partial_sums`], whose register state is assumed.
#[inline(always)]
unsafe fn q4_k_super_block_end() {
    // SAFETY: per the caller.
    unsafe {
        fp_asm!(
            // d': low halves into both halves, t = w << 16; t >> 16 | t.
            ".insn r 0x7b, 1, 39, f22, f12, f16",
            ".insn r 0x7b, 5, 39, f23, f22, f16",
            ".insn r 0x7b, 6, 3, f23, f23, f22",
            ".insn r 0x7b, 1, 39, f24, f13, f16",
            ".insn r 0x7b, 5, 39, f25, f24, f16",
            ".insn r 0x7b, 6, 3, f25, f25, f24",
            // n': high halves into both halves, h = w >> 16; h | h << 16.
            ".insn r 0x7b, 5, 39, f26, f12, f16",
            ".insn r 0x7b, 1, 39, f27, f26, f16",
            ".insn r 0x7b, 6, 3, f26, f26, f27",
            ".insn r 0x7b, 5, 39, f28, f13, f16",
            ".insn r 0x7b, 1, 39, f29, f28, f16",
            ".insn r 0x7b, 6, 3, f28, f28, f29",
            // FCVT.PS.F16.
            ".insn r 0x7b, 0, 104, f23, f23, f10",
            ".insn r 0x7b, 0, 104, f25, f25, f10",
            ".insn r 0x7b, 0, 104, f26, f26, f10",
            ".insn r 0x7b, 0, 104, f28, f28, f10",
            // n' *= 16, exactly.
            ".insn i 0x0b, 3, f18, {scale}, 0",
            ".insn r 0x7b, 0, 8, f26, f26, f18",
            ".insn r 0x7b, 0, 8, f28, f28, f18",
            // P += d' T + (16 n') U.
            ".insn r4 0x5b, 0, 0, f0, f23, f8, f0",
            ".insn r4 0x5b, 0, 0, f1, f25, f9, f1",
            ".insn r4 0x5b, 0, 0, f0, f26, f10, f0",
            ".insn r4 0x5b, 0, 0, f1, f28, f11, f1",
            // T = U = D = 0 for the next super-block.
            ".insn i 0x0b, 3, f8, x0, 0",
            ".insn i 0x0b, 3, f9, x0, 0",
            ".insn i 0x0b, 3, f10, x0, 0",
            ".insn i 0x0b, 3, f11, x0, 0",
            ".insn i 0x0b, 3, f12, x0, 0",
            ".insn i 0x0b, 3, f13, x0, 0",
            scale = in(reg) Q4_K_SUM_SCALE_BITS as u64,
            options(nostack),
        )
    }
}

// ---------------------------------------------------------------------------
// Q6_K
// ---------------------------------------------------------------------------

/// One quarter of a Q6_K super-block at `quarter`, with the inputs of its 64
/// columns at `input`: its scale words are in f10, f11 and its first entry
/// of values in bank (f13, f14); the entry at `next` is left in bank (f13,
/// f14). The caller then loads the next scale words.
///
/// # Safety
/// As [`q6_k_partial_sums`], whose register state is assumed.
#[inline(always)]
unsafe fn q6_k_quarter(quarter: usize, input: usize, next: usize) {
    let group = |j: usize| quarter + ENTRY_BYTES + 3 * j * ENTRY_BYTES;
    let group_input = |j: usize| input + 16 * j * 4;
    // SAFETY: per the caller.
    unsafe {
        q6_k_group::<13, 14, 15, 16, 0>(group(0), group_input(0), group(1));
        q6_k_group::<15, 16, 13, 14, 1>(group(1), group_input(1), group(2));
        q6_k_group::<13, 14, 15, 16, 2>(group(2), group_input(2), group(3));
        q6_k_group::<15, 16, 13, 14, 3>(group(3), group_input(3), next);
    }
}

/// Scale group `4 k + J` of quarter `k`, whose three words are at `words`
/// and inputs at `input`: word 0 is in bank `X`, as is word 2, and the entry
/// at `next` is left in bank `Y`.
///
/// # Safety
/// As [`q6_k_partial_sums`], whose register state is assumed.
#[inline(always)]
unsafe fn q6_k_group<
    const X_LO: u8,
    const X_HI: u8,
    const Y_LO: u8,
    const Y_HI: u8,
    const J: u8,
>(
    words: usize,
    input: usize,
    next: usize,
) {
    // SAFETY: per the caller.
    unsafe {
        q6_k_values::<X_LO, X_HI, Y_LO, Y_HI>(words + ENTRY_BYTES, input);
        q6_k_last_value_bits::<X_LO, X_HI, 0>();
        q6_k_values::<Y_LO, Y_HI, X_LO, X_HI>(words + 2 * ENTRY_BYTES, input + 5 * 4);
        q6_k_last_value_bits::<Y_LO, Y_HI, 1>();
        q6_k_values::<X_LO, X_HI, Y_LO, Y_HI>(next, input + 10 * 4);
        q6_k_last_value_bits::<X_LO, X_HI, 2>();
        q6_k_group_end::<J>(input + 15 * 4);
    }
}

/// Accumulates the five values of the word in `(f{LO}, f{HI})`, with the
/// inputs of their columns at `input`, into the even and odd `A`; first
/// loads the entry at `next` into `(f{NEXT_LO}, f{NEXT_HI})`.
///
/// # Safety
/// As [`q6_k_partial_sums`], whose register state is assumed.
#[inline(always)]
unsafe fn q6_k_values<const LO: u8, const HI: u8, const NEXT_LO: u8, const NEXT_HI: u8>(
    next: usize,
    input: usize,
) {
    // SAFETY: per the caller.
    unsafe {
        fp_asm!(
            ".insn i 0x07, 5, f{next_lo}, 0({next})",
            ".insn i 0x07, 5, f{next_hi}, 32({next})",
            ".insn i 0x0b, 0, f17, 0({input})",
            ".insn i 0x0b, 0, f18, 4({input})",
            ".insn i 0x0b, 0, f19, 8({input})",
            ".insn i 0x0b, 0, f20, 12({input})",
            ".insn i 0x0b, 0, f21, 16({input})",
            // Field u: (w << (26 - 6 u)) >> 26, arithmetic.
            ".insn r 0x7b, 1, 39, f22, f{lo}, f26",
            ".insn r 0x7b, 1, 39, f27, f{hi}, f26",
            ".insn r 0x7b, 1, 39, f23, f{lo}, f20",
            ".insn r 0x7b, 1, 39, f28, f{hi}, f20",
            ".insn r 0x7b, 1, 39, f24, f{lo}, f14",
            ".insn r 0x7b, 1, 39, f29, f{hi}, f14",
            ".insn r 0x7b, 1, 39, f25, f{lo}, f8",
            ".insn r 0x7b, 1, 39, f30, f{hi}, f8",
            ".insn r 0x7b, 1, 39, f26, f{lo}, f2",
            ".insn r 0x7b, 1, 39, f31, f{hi}, f2",
            ".insn r 0x7b, 7, 39, f22, f22, f26",
            ".insn r 0x7b, 7, 39, f27, f27, f26",
            ".insn r 0x7b, 7, 39, f23, f23, f26",
            ".insn r 0x7b, 7, 39, f28, f28, f26",
            ".insn r 0x7b, 7, 39, f24, f24, f26",
            ".insn r 0x7b, 7, 39, f29, f29, f26",
            ".insn r 0x7b, 7, 39, f25, f25, f26",
            ".insn r 0x7b, 7, 39, f30, f30, f26",
            ".insn r 0x7b, 7, 39, f26, f26, f26",
            ".insn r 0x7b, 7, 39, f31, f31, f26",
            ".insn r 0x7b, 0, 104, f22, f22, f0",
            ".insn r 0x7b, 0, 104, f27, f27, f0",
            ".insn r 0x7b, 0, 104, f23, f23, f0",
            ".insn r 0x7b, 0, 104, f28, f28, f0",
            ".insn r 0x7b, 0, 104, f24, f24, f0",
            ".insn r 0x7b, 0, 104, f29, f29, f0",
            ".insn r 0x7b, 0, 104, f25, f25, f0",
            ".insn r 0x7b, 0, 104, f30, f30, f0",
            ".insn r 0x7b, 0, 104, f26, f26, f0",
            ".insn r 0x7b, 0, 104, f31, f31, f0",
            // A_even += v x (u = 0, 2, 4); A_odd += v x (u = 1, 3).
            ".insn r4 0x5b, 0, 0, f2, f22, f17, f2",
            ".insn r4 0x5b, 0, 0, f3, f27, f17, f3",
            ".insn r4 0x5b, 0, 0, f4, f23, f18, f4",
            ".insn r4 0x5b, 0, 0, f5, f28, f18, f5",
            ".insn r4 0x5b, 0, 0, f2, f24, f19, f2",
            ".insn r4 0x5b, 0, 0, f3, f29, f19, f3",
            ".insn r4 0x5b, 0, 0, f4, f25, f20, f4",
            ".insn r4 0x5b, 0, 0, f5, f30, f20, f5",
            ".insn r4 0x5b, 0, 0, f2, f26, f21, f2",
            ".insn r4 0x5b, 0, 0, f3, f31, f21, f3",
            lo = const LO,
            hi = const HI,
            next_lo = const NEXT_LO,
            next_hi = const NEXT_HI,
            next = in(reg) next,
            input = in(reg) input,
            options(nostack),
        )
    }
}

/// Collects bits 30 and 31 of word `T` in `(f{LO}, f{HI})` as bits `2 T`
/// and `2 T + 1` of the last value of the group, in f8 and f9; word 2
/// carries its sign.
///
/// # Safety
/// As [`q6_k_partial_sums`], whose register state is assumed.
#[inline(always)]
unsafe fn q6_k_last_value_bits<const LO: u8, const HI: u8, const T: u8>() {
    const { assert!(T < 3, "q6_k_last_value_bits: word above 2") };
    // SAFETY: per the caller.
    unsafe {
        if T == 0 {
            fp_asm!(
                ".insn r 0x7b, 5, 39, f8, f{lo}, f30",
                ".insn r 0x7b, 5, 39, f9, f{hi}, f30",
                lo = const LO,
                hi = const HI,
                options(nostack),
            )
        } else {
            // Logical shift for word 1, arithmetic (funct3 7) for word 2.
            fp_asm!(
                ".insn r 0x7b, {funct3}, 39, f22, f{lo}, f30",
                ".insn r 0x7b, {funct3}, 39, f23, f{hi}, f30",
                ".insn r 0x7b, 1, 39, f22, f22, f{shift}",
                ".insn r 0x7b, 1, 39, f23, f23, f{shift}",
                ".insn r 0x7b, 6, 3, f8, f8, f22",
                ".insn r 0x7b, 6, 3, f9, f9, f23",
                lo = const LO,
                hi = const HI,
                funct3 = const 3 + 2 * T,
                shift = const 2 * T,
                options(nostack),
            )
        }
    }
}

/// Completes scale group `4 k + J`: accumulates its last value, whose input
/// is at `input`, adds `sc (A_even + A_odd)` to `T`, `sc` being byte `J` of
/// the scale words in f10, f11, and clears `A`.
///
/// # Safety
/// As [`q6_k_partial_sums`], whose register state is assumed.
#[inline(always)]
unsafe fn q6_k_group_end<const J: u8>(input: usize) {
    const { assert!(J < 4, "q6_k_group_end: group above 3") };
    // SAFETY: per the caller.
    unsafe {
        fp_asm!(
            ".insn i 0x0b, 0, f17, 0({input})",
            ".insn r 0x7b, 0, 104, f8, f8, f0",
            ".insn r 0x7b, 0, 104, f9, f9, f0",
            ".insn r4 0x5b, 0, 0, f2, f8, f17, f2",
            ".insn r4 0x5b, 0, 0, f3, f9, f17, f3",
            // sc = (s << (24 - 8 J)) >> 24, arithmetic.
            ".insn r 0x7b, 1, 39, f22, f10, f{shift}",
            ".insn r 0x7b, 1, 39, f23, f11, f{shift}",
            ".insn r 0x7b, 7, 39, f22, f22, f24",
            ".insn r 0x7b, 7, 39, f23, f23, f24",
            ".insn r 0x7b, 0, 104, f22, f22, f0",
            ".insn r 0x7b, 0, 104, f23, f23, f0",
            // T += sc (A_even + A_odd).
            ".insn r 0x7b, 0, 0, f2, f2, f4",
            ".insn r 0x7b, 0, 0, f3, f3, f5",
            ".insn r4 0x5b, 0, 0, f6, f22, f2, f6",
            ".insn r4 0x5b, 0, 0, f7, f23, f3, f7",
            // A = 0 for the next group.
            ".insn i 0x0b, 3, f2, x0, 0",
            ".insn i 0x0b, 3, f3, x0, 0",
            ".insn i 0x0b, 3, f4, x0, 0",
            ".insn i 0x0b, 3, f5, x0, 0",
            shift = const 24 - 8 * J,
            input = in(reg) input,
            options(nostack),
        )
    }
}

/// Loads the factor block at `block` into f12 (FLQ2).
///
/// # Safety
/// As [`q6_k_partial_sums`], whose register state is assumed; `block` must
/// address 32 readable, 32-byte aligned bytes.
#[inline(always)]
unsafe fn load_factor_block(block: usize) {
    // SAFETY: per the caller.
    unsafe {
        fp_asm!(
            ".insn i 0x07, 5, f12, 0({block})",
            block = in(reg) block,
            options(nostack),
        )
    }
}

/// Adds `d' T` to the partial sums, `d'` of the low rows being the low
/// halves of the factor block in f12 and that of the high rows its high
/// halves, and clears `T`.
///
/// # Safety
/// As [`q6_k_partial_sums`], whose register state is assumed.
#[inline(always)]
unsafe fn q6_k_super_block_end() {
    // SAFETY: per the caller.
    unsafe {
        fp_asm!(
            // Low halves into both halves: t = w << 16; t >> 16 | t.
            ".insn r 0x7b, 1, 39, f22, f12, f16",
            ".insn r 0x7b, 5, 39, f23, f22, f16",
            ".insn r 0x7b, 6, 3, f23, f23, f22",
            // High halves into both halves: h = w >> 16; h | h << 16.
            ".insn r 0x7b, 5, 39, f24, f12, f16",
            ".insn r 0x7b, 1, 39, f25, f24, f16",
            ".insn r 0x7b, 6, 3, f24, f24, f25",
            ".insn r 0x7b, 0, 104, f23, f23, f10",
            ".insn r 0x7b, 0, 104, f24, f24, f10",
            // P += d' T.
            ".insn r4 0x5b, 0, 0, f0, f23, f6, f0",
            ".insn r4 0x5b, 0, 0, f1, f24, f7, f1",
            ".insn i 0x0b, 3, f6, x0, 0",
            ".insn i 0x0b, 3, f7, x0, 0",
            options(nostack),
        )
    }
}
