//! Host launcher for the fused scaled-dot-product attention kernel
//! `attention-rs` (crate `et-llm-k-rs`).
//!
//! The kernel computes `O = softmax(Q K^T * scale) V` for a batch of
//! independent heads without forming the score matrix: keys are processed in
//! blocks of [`ATTENTION_BLOCK`] with an online softmax, the two matrix
//! products run on TensorFMA32, and the softmax arithmetic runs on the packed
//! single (PS) vector unit. See the kernel source for the algorithm.
//!
//! # Example
//!
//! ```no_run
//! use et_llm::attention::{AttentionBuffers, AttentionShape, alloc_workspace, attention};
//! use et_soc1::{Device, Result};
//!
//! fn main() -> Result<()> {
//!     let dev = Device::open(0)?;
//!     let kernel = dev.load_kernel(&std::fs::read("attention-rs").unwrap())?;
//!
//!     let mut shape = AttentionShape::new(8, 256, 256, 64);
//!     shape.causal = true;
//!     let n_shires = dev.topology()?.num_shires();
//!
//!     let elements = shape.q_elements();
//!     let q = dev.alloc_array::<f32>(elements)?;
//!     let k = dev.alloc_array::<f32>(shape.kv_elements())?;
//!     let v = dev.alloc_array::<f32>(shape.kv_elements())?;
//!     let o = dev.alloc_array::<f32>(elements)?;
//!     // ... upload Q, K and V ...
//!     let buffers = AttentionBuffers {
//!         q: q.addr(),
//!         k: k.addr(),
//!         v: v.addr(),
//!         o: o.addr(),
//!         workspace: alloc_workspace(&dev, shape.head_dim, n_shires)?,
//!     };
//!     attention(&dev, &kernel, &shape, &buffers, n_shires)?;
//!     let output = dev.download(&o)?;
//!     # let _ = output;
//!     Ok(())
//! }
//! ```

use et_abi::TENSOR_ALIGN;
use et_soc1::transport::Transport;
use et_soc1::{Device, DeviceRegion, Error, LaunchResult, LoadedKernel, Result};

use crate::abi::{
    ATTENTION_BLOCK, ATTENTION_V_ROW_MAJOR, ATTENTION_V_TRANSPOSED, AttentionArgs,
    attention_workspace_bytes,
};

/// Memory layout of V.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VLayout {
    /// `[batch_heads][seq_kv][head_dim]`, like K. Each 16 x 16 block is
    /// transposed on load by TensorLoadTranspose32.
    RowMajor,
    /// `[batch_heads][head_dim][seq_kv]`, loaded with a plain TensorLoad.
    Transposed,
}

impl VLayout {
    /// The [`AttentionArgs::v_layout`] code of this layout.
    pub const fn code(self) -> u32 {
        match self {
            VLayout::RowMajor => ATTENTION_V_ROW_MAJOR,
            VLayout::Transposed => ATTENTION_V_TRANSPOSED,
        }
    }
}

/// Problem dimensions and options of one attention launch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionShape {
    /// Number of independent heads (batch size times head count).
    pub batch_heads: u32,
    /// Query sequence length; a nonzero multiple of [`ATTENTION_BLOCK`].
    pub seq_q: u32,
    /// Key and value sequence length; a nonzero multiple of [`ATTENTION_BLOCK`].
    pub seq_kv: u32,
    /// Head dimension; a nonzero multiple of [`ATTENTION_BLOCK`].
    pub head_dim: u32,
    /// Factor applied to `Q K^T` before the softmax; finite and nonzero.
    pub scale: f32,
    /// Causal masking: query `i` attends only to keys `j <= i`. Requires
    /// `seq_q == seq_kv`.
    pub causal: bool,
    /// Memory layout of V.
    pub v_layout: VLayout,
}

impl AttentionShape {
    /// A non-causal shape with the conventional `scale = 1 / sqrt(head_dim)`
    /// and row-major V.
    pub fn new(batch_heads: u32, seq_q: u32, seq_kv: u32, head_dim: u32) -> Self {
        Self {
            batch_heads,
            seq_q,
            seq_kv,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            causal: false,
            v_layout: VLayout::RowMajor,
        }
    }

    /// Number of f32 elements of Q (and of O).
    pub fn q_elements(&self) -> usize {
        self.batch_heads as usize * self.seq_q as usize * self.head_dim as usize
    }

    /// Number of f32 elements of K (and of V, in either layout).
    pub fn kv_elements(&self) -> usize {
        self.batch_heads as usize * self.seq_kv as usize * self.head_dim as usize
    }

    /// Floating-point operations of the two matrix products as the kernel
    /// executes them: `4 * head_dim * 16 * 16` for every (query block, key
    /// block) pair visited. With causal masking only the blocks on or below
    /// the diagonal are visited, and the masked half of each diagonal block
    /// is included in the count.
    pub fn executed_flops(&self) -> u64 {
        let query_blocks = u64::from(self.seq_q / ATTENTION_BLOCK);
        let key_blocks = u64::from(self.seq_kv / ATTENTION_BLOCK);
        let block_pairs = if self.causal {
            query_blocks * (query_blocks + 1) / 2
        } else {
            query_blocks * key_blocks
        };
        let block = u64::from(ATTENTION_BLOCK);
        4 * u64::from(self.head_dim) * block * block * block_pairs * u64::from(self.batch_heads)
    }
}

/// Device buffers of one attention launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionBuffers {
    /// Device address of Q, `[batch_heads][seq_q][head_dim]` f32.
    pub q: u64,
    /// Device address of K, `[batch_heads][seq_kv][head_dim]` f32.
    pub k: u64,
    /// Device address of V, in the layout given by [`AttentionShape::v_layout`].
    pub v: u64,
    /// Device address of the output O, `[batch_heads][seq_q][head_dim]` f32.
    pub o: u64,
    /// Kernel workspace of at least [`attention_workspace_bytes`]`(head_dim,
    /// n_shires)` bytes (see [`alloc_workspace`]). It may be reused across
    /// launches that do not run concurrently.
    pub workspace: DeviceRegion,
}

/// Allocates the kernel workspace for `head_dim` and `n_shires`.
///
/// # Errors
/// Propagates [`Device::alloc`] errors.
pub fn alloc_workspace<Tr: Transport>(
    dev: &Device<Tr>,
    head_dim: u32,
    n_shires: u32,
) -> Result<DeviceRegion> {
    dev.alloc(attention_workspace_bytes(head_dim, n_shires))
}

fn limit(message: String) -> Error {
    Error::Limit(format!("attention: {message}"))
}

/// Validates `shape`, `buffers` and `n_shires` and builds the kernel
/// arguments. Shire presence is not checked here; [`attention`] checks it
/// against the device topology.
///
/// # Errors
/// [`Error::Limit`] when:
/// - a dimension is zero, or a sequence length or `head_dim` is not a
///   multiple of [`ATTENTION_BLOCK`];
/// - `causal` is set and `seq_q != seq_kv`;
/// - `scale` is zero or not finite;
/// - `n_shires` is outside `1..=63`;
/// - an address is not [`TENSOR_ALIGN`]-byte aligned, or a buffer extent
///   overflows the address space;
/// - the workspace is smaller than [`attention_workspace_bytes`].
pub fn attention_args(
    shape: &AttentionShape,
    buffers: &AttentionBuffers,
    n_shires: u32,
) -> Result<AttentionArgs> {
    if shape.batch_heads == 0 {
        return Err(limit("batch_heads must be at least 1".into()));
    }
    for (name, value) in [
        ("seq_q", shape.seq_q),
        ("seq_kv", shape.seq_kv),
        ("head_dim", shape.head_dim),
    ] {
        if value == 0 || !value.is_multiple_of(ATTENTION_BLOCK) {
            return Err(limit(format!(
                "{name} ({value}) must be a nonzero multiple of {ATTENTION_BLOCK}"
            )));
        }
    }
    if shape.causal && shape.seq_q != shape.seq_kv {
        return Err(limit(format!(
            "causal masking requires seq_q == seq_kv (got {} and {})",
            shape.seq_q, shape.seq_kv
        )));
    }
    let scale_log2 = shape.scale * core::f32::consts::LOG2_E;
    if shape.scale == 0.0 || !scale_log2.is_finite() {
        return Err(limit(format!(
            "scale ({}) must be finite and nonzero, also after multiplication by log2(e)",
            shape.scale
        )));
    }
    // n_shires = 0 would launch on no shire and leave O unwritten; 64 or more
    // overflows the shire-mask shift.
    if !(1..=63).contains(&n_shires) {
        return Err(limit(format!("n_shires ({n_shires}) must be in 1..=63")));
    }

    let q_bytes = (shape.q_elements() as u64).checked_mul(4);
    let kv_bytes = (shape.kv_elements() as u64).checked_mul(4);
    for (name, base, bytes) in [
        ("Q", buffers.q, q_bytes),
        ("K", buffers.k, kv_bytes),
        ("V", buffers.v, kv_bytes),
        ("O", buffers.o, q_bytes),
        (
            "workspace",
            buffers.workspace.addr,
            Some(buffers.workspace.size),
        ),
    ] {
        if base % TENSOR_ALIGN as u64 != 0 {
            return Err(limit(format!(
                "{name} at {base:#x} is not {TENSOR_ALIGN}-byte aligned"
            )));
        }
        if bytes.and_then(|bytes| base.checked_add(bytes)).is_none() {
            return Err(limit(format!(
                "{name} at {base:#x} overflows the address space"
            )));
        }
    }
    let required = attention_workspace_bytes(shape.head_dim, n_shires);
    if buffers.workspace.size < required {
        return Err(limit(format!(
            "workspace of {} bytes is smaller than the {required} bytes required for \
             head_dim {} on {n_shires} shires",
            buffers.workspace.size, shape.head_dim
        )));
    }

    Ok(AttentionArgs {
        q: buffers.q,
        k: buffers.k,
        v: buffers.v,
        o: buffers.o,
        workspace: buffers.workspace.addr,
        batch_heads: shape.batch_heads,
        seq_q: shape.seq_q,
        seq_kv: shape.seq_kv,
        head_dim: shape.head_dim,
        scale_log2_bits: scale_log2.to_bits(),
        causal: u32::from(shape.causal),
        v_layout: shape.v_layout.code(),
        n_shires,
    })
}

/// Launches `attention-rs` on shires `0..n_shires` and waits for completion.
///
/// Work is divided into items of one head and 16 queries; each shire takes a
/// contiguous range of items, so that its 32 Minions share the K and V of a
/// head in the shire's L2 cache. Any `n_shires` is valid; more shires than
/// items leaves the surplus idle.
///
/// # Errors
/// As [`attention_args`]; [`Error::Limit`] if shires `0..n_shires` are not
/// all present; otherwise launch and transport errors.
pub fn attention<Tr: Transport>(
    dev: &Device<Tr>,
    kernel: &LoadedKernel,
    shape: &AttentionShape,
    buffers: &AttentionBuffers,
    n_shires: u32,
) -> Result<LaunchResult> {
    let args = attention_args(shape, buffers, n_shires)?;
    // The kernel assigns work by physical shire index, so shires 0..n_shires
    // must all be present.
    let shire_mask = (1_u64 << n_shires) - 1;
    let available = dev.topology()?.shire_mask;
    if shire_mask & !available != 0 {
        return Err(limit(format!(
            "n_shires ({n_shires}) requires shires 0..{n_shires} (mask {shire_mask:#x}), \
             but the device provides mask {available:#x}"
        )));
    }
    dev.launch_spmd(kernel, shire_mask, &args)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0x0080_0000_0000;

    fn buffers(shape: &AttentionShape, n_shires: u32) -> AttentionBuffers {
        let q_bytes = shape.q_elements() as u64 * 4;
        let kv_bytes = shape.kv_elements() as u64 * 4;
        AttentionBuffers {
            q: BASE,
            k: BASE + q_bytes,
            v: BASE + q_bytes + kv_bytes,
            o: BASE + q_bytes + 2 * kv_bytes,
            workspace: DeviceRegion {
                addr: BASE + 2 * q_bytes + 2 * kv_bytes,
                size: attention_workspace_bytes(shape.head_dim, n_shires),
            },
        }
    }

    fn is_limit(result: Result<AttentionArgs>) -> bool {
        matches!(result, Err(Error::Limit(_)))
    }

    #[test]
    fn valid_shape_builds_arguments() {
        let mut shape = AttentionShape::new(4, 64, 64, 64);
        shape.causal = true;
        shape.v_layout = VLayout::Transposed;
        let args = attention_args(&shape, &buffers(&shape, 2), 2).unwrap();
        assert_eq!(args.causal, 1);
        assert_eq!(args.v_layout, ATTENTION_V_TRANSPOSED);
        assert_eq!(args.n_shires, 2);
        let expected = 0.125_f32 * core::f32::consts::LOG2_E;
        assert_eq!(f32::from_bits(args.scale_log2_bits), expected);
    }

    #[test]
    fn rejects_dimensions_off_the_block_grid() {
        for shape in [
            AttentionShape::new(0, 16, 16, 16),
            AttentionShape::new(1, 24, 16, 16),
            AttentionShape::new(1, 16, 0, 16),
            AttentionShape::new(1, 16, 16, 8),
        ] {
            assert!(
                is_limit(attention_args(&shape, &buffers(&shape, 1), 1)),
                "{shape:?}"
            );
        }
    }

    #[test]
    fn rejects_causal_with_unequal_lengths() {
        let mut shape = AttentionShape::new(1, 16, 32, 16);
        shape.causal = true;
        assert!(is_limit(attention_args(&shape, &buffers(&shape, 1), 1)));
    }

    #[test]
    fn rejects_bad_scale_and_shire_count() {
        let mut shape = AttentionShape::new(1, 16, 16, 16);
        let valid = buffers(&shape, 1);
        assert!(is_limit(attention_args(&shape, &valid, 0)));
        assert!(is_limit(attention_args(&shape, &valid, 64)));
        for scale in [0.0, f32::NAN, f32::INFINITY, f32::MAX] {
            shape.scale = scale;
            assert!(is_limit(attention_args(&shape, &valid, 1)), "scale {scale}");
        }
    }

    #[test]
    fn rejects_misaligned_buffer_and_small_workspace() {
        let shape = AttentionShape::new(1, 16, 16, 16);
        let mut misaligned = buffers(&shape, 1);
        misaligned.v += 32;
        assert!(is_limit(attention_args(&shape, &misaligned, 1)));

        let mut small = buffers(&shape, 2);
        small.workspace.size = attention_workspace_bytes(16, 2) - 64;
        assert!(is_limit(attention_args(&shape, &small, 2)));
    }

    #[test]
    fn executed_flops_counts_visited_blocks() {
        let mut shape = AttentionShape::new(2, 64, 64, 32);
        // 4 x 4 block pairs of 4 * 32 * 256 FLOPs, for two heads.
        assert_eq!(shape.executed_flops(), 2 * 16 * 4 * 32 * 256);
        shape.causal = true;
        // 4 + 3 + 2 + 1 = 10 block pairs.
        assert_eq!(shape.executed_flops(), 2 * 10 * 4 * 32 * 256);
    }
}
