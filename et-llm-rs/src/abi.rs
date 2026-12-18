//! Launch arguments and layout constants shared between the host launchers of
//! this crate and the device kernels of `et-llm-k-rs`.
//!
//! The module is `no_std` and depends only on `et_abi`, whose
//! [`DeviceArgs`] trait defines the
//! byte-level contract: each struct is `#[repr(C)]`, contains only integer
//! fields, and has no padding, so that the host serialises it and the kernel
//! reinterprets the same bytes.

use et_abi::{CACHE_LINE, DeviceArgs, MINIONS_PER_SHIRE};

// ---------------------------------------------------------------------------
// Fused attention
// ---------------------------------------------------------------------------

/// Query and key block size of the `attention-rs` kernel: one TensorFMA32
/// tile in each dimension. `seq_q`, `seq_kv` and `head_dim` must be multiples
/// of it.
pub const ATTENTION_BLOCK: u32 = 16;

/// [`AttentionArgs::v_layout`]: V is stored as `[batch_heads][seq_kv][head_dim]`,
/// like Q and K. The kernel transposes each 16 x 16 block of V as it loads it,
/// with TensorLoadTranspose32.
pub const ATTENTION_V_ROW_MAJOR: u32 = 0;

/// [`AttentionArgs::v_layout`]: V is supplied transposed, as
/// `[batch_heads][head_dim][seq_kv]`, and loaded with a plain TensorLoad.
/// Equivalent in result to [`ATTENTION_V_ROW_MAJOR`]; it removes the
/// dependence on TensorLoadTranspose32, and so isolates that instruction when
/// a result is wrong.
pub const ATTENTION_V_TRANSPOSED: u32 = 1;

/// Cache lines of the per-Minion attention workspace that do not depend on
/// `head_dim`: the probability tile, the P V product tile and the causal mask
/// tile (16 lines each), and four lines of row statistics.
pub const ATTENTION_WORKSPACE_FIXED_LINES: u64 = 52;

/// Bytes of workspace required by one Minion of the `attention-rs` kernel:
/// the scaled, transposed query block and the transposed output accumulator
/// (`head_dim` lines each), plus [`ATTENTION_WORKSPACE_FIXED_LINES`].
pub const fn attention_workspace_bytes_per_minion(head_dim: u32) -> u64 {
    (2 * head_dim as u64 + ATTENTION_WORKSPACE_FIXED_LINES) * CACHE_LINE as u64
}

/// Bytes of workspace required by an `attention-rs` launch on `n_shires`
/// shires: one [`attention_workspace_bytes_per_minion`] region for every
/// Minion of shires `0..n_shires`.
pub const fn attention_workspace_bytes(head_dim: u32, n_shires: u32) -> u64 {
    n_shires as u64 * MINIONS_PER_SHIRE as u64 * attention_workspace_bytes_per_minion(head_dim)
}

/// Arguments for the fused scaled-dot-product attention kernel
/// (`attention-rs`).
///
/// For each of `batch_heads` independent heads the kernel computes
///
/// ```text
/// O = softmax(Q K^T * scale) V
/// ```
///
/// with Q `[seq_q x head_dim]`, K and V `[seq_kv x head_dim]` and O
/// `[seq_q x head_dim]`, all f32 and row-major, without forming the
/// `seq_q x seq_kv` score matrix: keys are processed in blocks of
/// [`ATTENTION_BLOCK`] with an online softmax. The exponential is evaluated
/// in base 2, so [`scale_log2_bits`](Self::scale_log2_bits) carries
/// `scale * log2(e)`; for the conventional `scale = 1 / sqrt(head_dim)` it is
/// `log2(e) / sqrt(head_dim)`.
///
/// # Layout
/// Head `h` of Q occupies `seq_q * head_dim` consecutive f32 from
/// `q + h * seq_q * head_dim * 4`, and likewise K, V (row-major mode) and O
/// with their own sequence lengths. With [`ATTENTION_V_TRANSPOSED`], head `h`
/// of V is a `[head_dim x seq_kv]` matrix at `v + h * head_dim * seq_kv * 4`.
///
/// # Constraints
/// `seq_q`, `seq_kv` and `head_dim` are nonzero multiples of
/// [`ATTENTION_BLOCK`]; all addresses are 64-byte aligned; with `causal`
/// set, `seq_q == seq_kv`. The host launcher `et_llm::attention::attention`
/// checks these before launch.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionArgs {
    /// Device address of Q, `[batch_heads][seq_q][head_dim]` f32.
    pub q: u64,
    /// Device address of K, `[batch_heads][seq_kv][head_dim]` f32.
    pub k: u64,
    /// Device address of V, in the layout selected by
    /// [`v_layout`](Self::v_layout).
    pub v: u64,
    /// Device address of the output O, `[batch_heads][seq_q][head_dim]` f32.
    pub o: u64,
    /// Device address of the workspace: [`attention_workspace_bytes`]
    /// `(head_dim, n_shires)` bytes, 64-byte aligned. Its contents on entry
    /// are irrelevant.
    pub workspace: u64,
    /// Number of independent heads (batch size times head count).
    pub batch_heads: u32,
    /// Query sequence length.
    pub seq_q: u32,
    /// Key and value sequence length.
    pub seq_kv: u32,
    /// Head dimension.
    pub head_dim: u32,
    /// Bit pattern of the f32 factor `scale * log2(e)` applied to `Q K^T`.
    /// Carried as bits so that the kernel moves it into a PS register without
    /// compiled floating-point code.
    pub scale_log2_bits: u32,
    /// Nonzero for causal masking: query `i` attends only to keys `j <= i`.
    pub causal: u32,
    /// [`ATTENTION_V_ROW_MAJOR`] or [`ATTENTION_V_TRANSPOSED`].
    pub v_layout: u32,
    /// Participating shires; shires `0..n_shires` must all be launched.
    pub n_shires: u32,
}

// SAFETY: repr(C), five u64 then eight u32 fields, no padding.
unsafe impl DeviceArgs for AttentionArgs {}
const _: () = assert!(core::mem::size_of::<AttentionArgs>() == 72);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_args_roundtrip() {
        let a = AttentionArgs {
            q: 0x0080_0100_0000,
            k: 0x0080_0200_0000,
            v: 0x0080_0300_0000,
            o: 0x0080_0400_0000,
            workspace: 0x0080_0500_0000,
            batch_heads: 32,
            seq_q: 512,
            seq_kv: 512,
            head_dim: 64,
            scale_log2_bits: 0.180_337_4_f32.to_bits(),
            causal: 1,
            v_layout: ATTENTION_V_TRANSPOSED,
            n_shires: 32,
        };
        let bytes = a.as_bytes();
        assert_eq!(bytes.len(), 72);
        // SAFETY: `bytes` is the serialised form of a valid AttentionArgs.
        let b = unsafe { AttentionArgs::from_ptr(bytes.as_ptr()) };
        assert_eq!(*b, a);
    }

    #[test]
    fn attention_workspace_sizes() {
        // head_dim 64: 128 + 52 lines of 64 bytes per Minion.
        assert_eq!(attention_workspace_bytes_per_minion(64), 180 * 64);
        assert_eq!(attention_workspace_bytes(64, 2), 64 * 180 * 64);
        assert_eq!(
            attention_workspace_bytes_per_minion(16) % CACHE_LINE as u64,
            0
        );
    }
}
