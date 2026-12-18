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

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use et_abi::{MINIONS_PER_SHIRE, TENSOR_ALIGN};
use et_soc1::transport::Transport;
use et_soc1::{Device, DeviceRegion, Error, LaunchResult, LoadedKernel, Result};

use crate::abi::{
    ATTENTION_BLOCK, ATTENTION_SCHEDULE_ITEMS, ATTENTION_SCHEDULE_PAIRS,
    ATTENTION_SCHEDULE_SPLIT_PAIRS, ATTENTION_V_ROW_MAJOR, ATTENTION_V_TRANSPOSED, AttentionArgs,
    AttentionSchedule, attention_workspace_bytes,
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

/// Least number of query blocks (`seq_q / 16`) for which
/// [`AttentionShape::resolved_schedule`] chooses a pair schedule under causal
/// masking. On aifoundry3 (32 shires, `head_dim` 64) split pairs took 1.08
/// times as long as items at 8 query blocks per head, 0.92 times at 16 and
/// 0.81 times at 32.
pub const PAIR_SCHEDULE_MIN_QUERY_BLOCKS: u32 = 16;

/// Division of the work of a launch into tasks (see [`AttentionSchedule`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Schedule {
    /// One task per item (a head and 16 queries), as in et-llm 0.1.0:
    /// [`ATTENTION_SCHEDULE_ITEMS`].
    Items,
    /// Causal only: one task per pair of query blocks `p` and `n - 1 - p` of
    /// a head, [`ATTENTION_SCHEDULE_PAIRS`].
    Pairs,
    /// Causal only, at most one task per Minion: each pair of
    /// [`Schedule::Pairs`] is shared by two tasks whose partial results are
    /// combined through L3, [`ATTENTION_SCHEDULE_SPLIT_PAIRS`].
    SplitPairs,
}

impl Schedule {
    /// The [`AttentionArgs::schedule`] code of this schedule.
    pub const fn code(self) -> u32 {
        match self {
            Schedule::Items => ATTENTION_SCHEDULE_ITEMS,
            Schedule::Pairs => ATTENTION_SCHEDULE_PAIRS,
            Schedule::SplitPairs => ATTENTION_SCHEDULE_SPLIT_PAIRS,
        }
    }

    /// A short lower-case name, for reports.
    pub const fn name(self) -> &'static str {
        match self {
            Schedule::Items => "items",
            Schedule::Pairs => "pairs",
            Schedule::SplitPairs => "split pairs",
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
    /// Work schedule; `None` selects one by
    /// [`resolved_schedule`](Self::resolved_schedule).
    pub schedule: Option<Schedule>,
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
            schedule: None,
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
        let block = u64::from(ATTENTION_BLOCK);
        4 * u64::from(self.head_dim) * block * block * self.block_pairs()
    }

    /// Number of (query block, key block) pairs visited over all heads.
    pub fn block_pairs(&self) -> u64 {
        let query_blocks = u64::from(self.seq_q / ATTENTION_BLOCK);
        let key_blocks = u64::from(self.seq_kv / ATTENTION_BLOCK);
        let per_head = if self.causal {
            query_blocks * (query_blocks + 1) / 2
        } else {
            query_blocks * key_blocks
        };
        per_head.saturating_mul(u64::from(self.batch_heads))
    }

    /// The schedule of a launch on `n_shires` shires: [`schedule`](Self::schedule)
    /// if set, otherwise [`Schedule::Items`] without causal masking or with
    /// fewer than [`PAIR_SCHEDULE_MIN_QUERY_BLOCKS`] query blocks per head;
    /// otherwise [`Schedule::SplitPairs`] when it has a Minion for every task
    /// (`batch_heads * seq_q / 16 <= 32 n_shires`), and [`Schedule::Pairs`]
    /// when it has not.
    ///
    /// On 32 shires the causal choice shortens the critical path of a
    /// 512-query head from 32 key blocks (items) to 17 (split pairs) when
    /// there are at most 32 heads, and leaves it at about `seq_q / 16 + 1`
    /// (pairs) for larger batches, where the shorter tasks of
    /// [`Schedule::Items`] would leave Minions idle in proportion. For short
    /// sequences the extra query preparation and the combination of split
    /// pairs outweigh the key blocks saved.
    pub fn resolved_schedule(&self, n_shires: u32) -> Schedule {
        if let Some(schedule) = self.schedule {
            return schedule;
        }
        let query_blocks = self.seq_q / ATTENTION_BLOCK;
        if !self.causal || query_blocks < PAIR_SCHEDULE_MIN_QUERY_BLOCKS {
            return Schedule::Items;
        }
        let minions = u64::from(n_shires) * u64::from(MINIONS_PER_SHIRE);
        let tasks = u64::from(self.batch_heads) * u64::from(query_blocks);
        if tasks <= minions {
            Schedule::SplitPairs
        } else {
            Schedule::Pairs
        }
    }

    /// The task schedule of a launch on `n_shires` shires, or `None` if the
    /// shape, the [`resolved_schedule`](Self::resolved_schedule) and
    /// `n_shires` are incompatible (see [`AttentionSchedule::new`]).
    pub fn attention_schedule(&self, n_shires: u32) -> Option<AttentionSchedule> {
        AttentionSchedule::new(
            self.batch_heads,
            self.seq_q,
            self.seq_kv,
            self.causal,
            self.resolved_schedule(n_shires).code(),
            n_shires,
        )
    }
}

/// Returns a launch epoch (see [`AttentionArgs::epoch`]): nonzero, and
/// distinct from the previous 2^32 - 1 values returned in this process. The
/// sequence starts at a value derived from the clock and the process
/// identifier, so that a flag left in a reused workspace by another process
/// is matched only by coincidence.
pub fn next_launch_epoch() -> u32 {
    static SEED: OnceLock<u32> = OnceLock::new();
    static COUNTER: AtomicU32 = AtomicU32::new(0);
    let seed = *SEED.get_or_init(|| {
        let nanoseconds = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos() as u64);
        (nanoseconds ^ (nanoseconds >> 32)) as u32 ^ std::process::id().rotate_left(16)
    });
    loop {
        let epoch = seed.wrapping_add(COUNTER.fetch_add(1, Ordering::Relaxed));
        if epoch != 0 {
            return epoch;
        }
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
/// arguments for a launch with the given `epoch` (see [`next_launch_epoch`]).
/// Shire presence is not checked here; [`attention`] checks it against the
/// device topology.
///
/// # Errors
/// [`Error::Limit`] when:
/// - a dimension is zero, or a sequence length or `head_dim` is not a
///   multiple of [`ATTENTION_BLOCK`];
/// - `causal` is set and `seq_q != seq_kv`;
/// - `scale` is zero or not finite;
/// - `n_shires` is outside `1..=63`;
/// - `epoch` is zero;
/// - the schedule requires causal masking and `causal` is not set, or is
///   [`Schedule::SplitPairs`] with more than `32 n_shires` tasks;
/// - an address is not [`TENSOR_ALIGN`]-byte aligned, or a buffer extent
///   overflows the address space;
/// - the workspace is smaller than [`attention_workspace_bytes`].
pub fn attention_args(
    shape: &AttentionShape,
    buffers: &AttentionBuffers,
    n_shires: u32,
    epoch: u32,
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
    // A flag of a freshly allocated workspace may read as zero.
    if epoch == 0 {
        return Err(limit("epoch must be nonzero".into()));
    }
    let schedule = shape.resolved_schedule(n_shires);
    if shape.attention_schedule(n_shires).is_none() {
        return Err(limit(format!(
            "the {} schedule does not apply to {} heads of {} queries{} on {n_shires} \
             shires",
            schedule.name(),
            shape.batch_heads,
            shape.seq_q,
            if shape.causal { ", causal" } else { "" }
        )));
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
        schedule: schedule.code(),
        epoch,
    })
}

/// Launches `attention-rs` on shires `0..n_shires` and waits for completion.
///
/// The work is divided into tasks by the schedule of
/// [`AttentionShape::resolved_schedule`] and dealt to the shires in
/// contiguous groups, so that the Minions of a shire share the K and V of
/// one head in the shire's L2 cache, reading the same key block at about the
/// same time (see [`AttentionSchedule`]). With causal masking, where the
/// items of a head differ in cost by a factor of up to `seq_q / 16`, the
/// pair schedules balance the load; under [`Schedule::SplitPairs`] partial
/// results are combined through L3. Each launch uses a fresh
/// [`next_launch_epoch`].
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
    let args = attention_args(shape, buffers, n_shires, next_launch_epoch())?;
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
        let args = attention_args(&shape, &buffers(&shape, 2), 2, 1).unwrap();
        assert_eq!(args.causal, 1);
        assert_eq!(args.v_layout, ATTENTION_V_TRANSPOSED);
        assert_eq!(args.n_shires, 2);
        // 4 query blocks per head are too few for a pair schedule.
        assert_eq!(args.schedule, ATTENTION_SCHEDULE_ITEMS);
        assert_eq!(args.epoch, 1);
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
                is_limit(attention_args(&shape, &buffers(&shape, 1), 1, 1)),
                "{shape:?}"
            );
        }
    }

    #[test]
    fn rejects_causal_with_unequal_lengths() {
        let mut shape = AttentionShape::new(1, 16, 32, 16);
        shape.causal = true;
        assert!(is_limit(attention_args(&shape, &buffers(&shape, 1), 1, 1)));
    }

    #[test]
    fn rejects_bad_scale_and_shire_count() {
        let mut shape = AttentionShape::new(1, 16, 16, 16);
        let valid = buffers(&shape, 1);
        assert!(is_limit(attention_args(&shape, &valid, 0, 1)));
        assert!(is_limit(attention_args(&shape, &valid, 64, 1)));
        for scale in [0.0, f32::NAN, f32::INFINITY, f32::MAX] {
            shape.scale = scale;
            assert!(
                is_limit(attention_args(&shape, &valid, 1, 1)),
                "scale {scale}"
            );
        }
    }

    #[test]
    fn rejects_misaligned_buffer_and_small_workspace() {
        let shape = AttentionShape::new(1, 16, 16, 16);
        let mut misaligned = buffers(&shape, 1);
        misaligned.v += 32;
        assert!(is_limit(attention_args(&shape, &misaligned, 1, 1)));

        let mut small = buffers(&shape, 2);
        small.workspace.size = attention_workspace_bytes(16, 2) - 64;
        assert!(is_limit(attention_args(&shape, &small, 2, 1)));
    }

    #[test]
    fn rejects_zero_epoch_and_inapplicable_schedules() {
        let mut shape = AttentionShape::new(1, 16, 16, 16);
        let valid = buffers(&shape, 1);
        assert!(is_limit(attention_args(&shape, &valid, 1, 0)));
        // The pair schedules require causal masking.
        for schedule in [Schedule::Pairs, Schedule::SplitPairs] {
            shape.schedule = Some(schedule);
            assert!(
                is_limit(attention_args(&shape, &valid, 1, 1)),
                "{schedule:?}"
            );
        }
        // 3 heads of 16 query blocks are 48 tasks, more than one shire has
        // Minions for.
        let mut causal = AttentionShape::new(3, 256, 256, 16);
        causal.causal = true;
        causal.schedule = Some(Schedule::SplitPairs);
        assert!(is_limit(attention_args(
            &causal,
            &buffers(&causal, 1),
            1,
            1
        )));
        assert!(attention_args(&causal, &buffers(&causal, 2), 2, 1).is_ok());
    }

    #[test]
    fn schedule_policy() {
        let mut shape = AttentionShape::new(32, 512, 512, 64);
        assert_eq!(shape.resolved_schedule(32), Schedule::Items);
        shape.causal = true;
        // 32 heads x 32 query blocks on 1,024 Minions.
        assert_eq!(shape.resolved_schedule(32), Schedule::SplitPairs);
        assert_eq!(
            shape.attention_schedule(32).unwrap().critical_key_blocks(),
            17
        );
        // 16 query blocks is the least for a pair schedule.
        let mut short = AttentionShape::new(16, 256, 256, 64);
        short.causal = true;
        assert_eq!(short.resolved_schedule(32), Schedule::SplitPairs);
        short.seq_q = 240;
        short.seq_kv = 240;
        assert_eq!(short.resolved_schedule(32), Schedule::Items);
        // On 16 shires the split tasks no longer fit.
        assert_eq!(shape.resolved_schedule(16), Schedule::Pairs);
        assert_eq!(
            shape.attention_schedule(16).unwrap().critical_key_blocks(),
            33
        );
        // The 0.1.0 schedule, for comparison.
        shape.schedule = Some(Schedule::Items);
        assert_eq!(
            shape.attention_schedule(32).unwrap().critical_key_blocks(),
            32
        );
        assert_eq!(
            shape.attention_schedule(16).unwrap().critical_key_blocks(),
            64
        );
    }

    #[test]
    fn launch_epochs_are_nonzero_and_distinct() {
        let first = next_launch_epoch();
        let second = next_launch_epoch();
        assert_ne!(first, 0);
        assert_ne!(second, 0);
        assert_ne!(first, second);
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
