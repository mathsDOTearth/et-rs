//! Launch arguments and layout constants shared between the host launchers of
//! this crate and the device kernels of `et-llm-k-rs`.
//!
//! The module is `no_std` and depends only on `et_abi`, whose
//! [`DeviceArgs`] trait defines the
//! byte-level contract: each struct is `#[repr(C)]`, contains only integer
//! fields, and has no padding, so that the host serialises it and the kernel
//! reinterprets the same bytes.

use et_abi::{CACHE_LINE, DeviceArgs, MINIONS_PER_SHIRE};

mod decode;
pub use decode::*;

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
/// tile (16 lines each), four lines of private row statistics, and the row
/// maximum, row sum and flag lines of the published partial result.
pub const ATTENTION_WORKSPACE_FIXED_LINES: u64 = 55;

/// Bytes of workspace required by one Minion of the `attention-rs` kernel:
/// the scaled, transposed query block, the transposed output accumulator and
/// the published partial output (`head_dim` lines each), plus
/// [`ATTENTION_WORKSPACE_FIXED_LINES`].
pub const fn attention_workspace_bytes_per_minion(head_dim: u32) -> u64 {
    (3 * head_dim as u64 + ATTENTION_WORKSPACE_FIXED_LINES) * CACHE_LINE as u64
}

/// Bytes of workspace required by an `attention-rs` launch on `n_shires`
/// shires: one [`attention_workspace_bytes_per_minion`] region for every
/// Minion of shires `0..n_shires`. Minion `m` of shire `s` uses region
/// `32 s + m`.
pub const fn attention_workspace_bytes(head_dim: u32, n_shires: u32) -> u64 {
    n_shires as u64 * MINIONS_PER_SHIRE as u64 * attention_workspace_bytes_per_minion(head_dim)
}

// ---------------------------------------------------------------------------
// Work schedule
// ---------------------------------------------------------------------------

/// [`AttentionArgs::schedule`]: one task per item (a head and a query block),
/// visiting the key blocks of the item in ascending order. The only schedule
/// without causal masking. With it, the items of a head differ in cost by a
/// factor of up to `seq_q / 16`, and the longest bounds the launch.
pub const ATTENTION_SCHEDULE_ITEMS: u32 = 0;

/// [`AttentionArgs::schedule`], causal masking only: one task per pair of
/// query blocks `p` and `n - 1 - p` of a head (`n = seq_q / 16`), visiting
/// the `p + 1` key blocks of the first in ascending order and the `n - p` of
/// the second in descending order: `n + 1` in all. When `n` is odd the middle
/// query block forms a task of its own.
pub const ATTENTION_SCHEDULE_PAIRS: u32 = 1;

/// [`AttentionArgs::schedule`], causal masking only: each pair of
/// [`ATTENTION_SCHEDULE_PAIRS`] is shared by two tasks of at most
/// `n / 2 + 1` key blocks, one of which publishes a partial result that the
/// other combines with its own. Every task must have a Minion to itself:
/// `batch_heads * n <= 32 n_shires`.
pub const ATTENTION_SCHEDULE_SPLIT_PAIRS: u32 = 2;

/// Division of an attention launch into tasks, and of the tasks among the
/// Minions.
///
/// # Lockstep
/// The kernel is limited by the latency and bandwidth of its K and V loads.
/// When the Minions of a shire load the same lines at about the same time,
/// the shire's L2 cache serves all but the first request; when each streams
/// different lines, the requests leave the shire separately. On the
/// ET-SoC-1 the difference is a factor of about five (et-llm 0.2.0
/// development measurements). Each schedule is therefore arranged so that,
/// at step `t` of a task, the key block visited is `t` or `n - t`: tasks of
/// one head that start together read at most two key blocks per step
/// between them.
///
/// # Tasks
/// Tasks are numbered head-major; see [`task`](Self::task) for their
/// content under each schedule. The causal schedules exploit the fact that the
/// online softmax may visit the key blocks of a query block in any order:
/// with `n = seq_q / 16` and `c = n / 2 + 1`,
///
/// - [`ATTENTION_SCHEDULE_PAIRS`]: task `p` of a head visits query block `p`
///   over key blocks `0, 1, .., p`, then query block `n - 1 - p` over key
///   blocks `n - 1 - p, .., 1, 0`, so that step `t` of the second part reads
///   key block `n - t`;
/// - [`ATTENTION_SCHEDULE_SPLIT_PAIRS`]: task `j >= c` visits key blocks
///   `0 .. c` of query block `j`, then combines the partial result published
///   by task `n - 1 - j` and writes the output; task `j < c` visits query
///   block `j` whole, then key blocks `n - 1 - j` down to `c` of query block
///   `n - 1 - j`, and publishes that partial result. Every task visits at
///   most `c` key blocks. A publishing task never waits, and every task runs
///   on its own Minion, so no task waits on a task that cannot proceed.
///
/// # Dealing
/// Shire `s` takes the tasks `[s k, (s + 1) k)` (`k = ceil(tasks /
/// n_shires)`), so that consecutive tasks, which share K and V, stay within
/// one shire, and a launch with fewer tasks than Minions still uses every
/// shire. Minion `m` of the shire takes its tasks `m, m + 32, ..`.
///
/// The type is `no_std` and allocation-free, so that the kernel and the host
/// derive the same schedule from the same code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionSchedule {
    kind: u32,
    causal: bool,
    query_blocks: u64,
    key_blocks: u64,
    tasks_per_head: u64,
    tasks: u64,
    tasks_per_shire: u64,
    n_shires: u64,
}

/// What a task does with its state at the end of an [`AttentionSegment`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionSegmentEnd {
    /// Normalise the state and write the output rows of the query block.
    Finish,
    /// Publish the unnormalised state for the task that combines it.
    Publish,
    /// Wait for the state published by task `partner`, combine it with this
    /// state, then finish.
    CombineAndFinish {
        /// Index of the publishing task.
        partner: u64,
    },
}

/// A run of key blocks `[key_begin, key_end)` of one query block of one head,
/// visited in ascending or descending order from a fresh softmax state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionSegment {
    /// Head index.
    pub head: u64,
    /// Query block within the head.
    pub query_block: u64,
    /// First key block of the run.
    pub key_begin: u64,
    /// One past the last key block of the run.
    pub key_end: u64,
    /// Whether the key blocks are visited from `key_end - 1` down to
    /// `key_begin`.
    pub descending: bool,
    /// The action that follows the last key block.
    pub end: AttentionSegmentEnd,
}

impl AttentionSegment {
    /// Number of key blocks visited.
    pub fn key_blocks(&self) -> u64 {
        self.key_end - self.key_begin
    }

    /// The key block visited at position `index` of the segment, for
    /// `index < key_blocks()`.
    pub fn key_block(&self, index: u64) -> u64 {
        if self.descending {
            self.key_end - 1 - index
        } else {
            self.key_begin + index
        }
    }
}

/// The work of one task: one or two segments, performed in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionTask {
    /// The segments; a `None` is skipped.
    pub segments: [Option<AttentionSegment>; 2],
}

impl AttentionTask {
    /// Number of key blocks visited by the task.
    pub fn key_blocks(&self) -> u64 {
        self.segments
            .iter()
            .flatten()
            .map(AttentionSegment::key_blocks)
            .sum()
    }
}

impl AttentionSchedule {
    /// The schedule `kind` of `batch_heads` heads of `seq_q` queries and
    /// `seq_kv` keys on `n_shires` shires.
    ///
    /// Returns `None` if a dimension or `n_shires` is zero, if a sequence
    /// length is not a multiple of [`ATTENTION_BLOCK`], if `causal` is set
    /// with `seq_q != seq_kv`, if `kind` is unknown or names a causal
    /// schedule without `causal`, or if `kind` is
    /// [`ATTENTION_SCHEDULE_SPLIT_PAIRS`] with more tasks than Minions.
    pub fn new(
        batch_heads: u32,
        seq_q: u32,
        seq_kv: u32,
        causal: bool,
        kind: u32,
        n_shires: u32,
    ) -> Option<Self> {
        let on_grid = |value: u32| value != 0 && value.is_multiple_of(ATTENTION_BLOCK);
        if batch_heads == 0 || !on_grid(seq_q) || !on_grid(seq_kv) || n_shires == 0 {
            return None;
        }
        if causal && seq_q != seq_kv {
            return None;
        }
        let query_blocks = u64::from(seq_q / ATTENTION_BLOCK);
        let key_blocks = u64::from(seq_kv / ATTENTION_BLOCK);
        let tasks_per_head = match kind {
            ATTENTION_SCHEDULE_ITEMS => query_blocks,
            ATTENTION_SCHEDULE_PAIRS if causal => query_blocks.div_ceil(2),
            ATTENTION_SCHEDULE_SPLIT_PAIRS if causal => query_blocks,
            _ => return None,
        };
        let tasks = tasks_per_head * u64::from(batch_heads);
        let n_shires = u64::from(n_shires);
        if kind == ATTENTION_SCHEDULE_SPLIT_PAIRS && tasks > n_shires * u64::from(MINIONS_PER_SHIRE)
        {
            return None;
        }
        Some(Self {
            kind,
            causal,
            query_blocks,
            key_blocks,
            tasks_per_head,
            tasks,
            tasks_per_shire: tasks.div_ceil(n_shires),
            n_shires,
        })
    }

    /// The schedule code, an `ATTENTION_SCHEDULE_*` constant.
    pub fn kind(&self) -> u32 {
        self.kind
    }

    /// Number of tasks.
    pub fn tasks(&self) -> u64 {
        self.tasks
    }

    /// Query blocks per head, `seq_q / 16`.
    pub fn query_blocks(&self) -> u64 {
        self.query_blocks
    }

    /// The tasks dealt to `shire`.
    pub fn shire_tasks(&self, shire: u64) -> core::ops::Range<u64> {
        let first = (shire * self.tasks_per_shire).min(self.tasks);
        let end = ((shire + 1) * self.tasks_per_shire).min(self.tasks);
        first..end
    }

    /// The tasks of Minion `minion_in_shire` of `shire`, in the order in
    /// which it performs them; empty for an idle Minion or a shire outside
    /// the launch.
    pub fn minion_tasks(
        &self,
        shire: u32,
        minion_in_shire: u32,
    ) -> core::iter::StepBy<core::ops::Range<u64>> {
        let tasks = if u64::from(shire) < self.n_shires {
            self.shire_tasks(u64::from(shire))
        } else {
            0..0
        };
        (tasks.start + u64::from(minion_in_shire)..tasks.end).step_by(MINIONS_PER_SHIRE as usize)
    }

    /// Global index `32 s + m` of the Minion that performs `task`, which is
    /// also the index of its workspace region.
    pub fn minion_of_task(&self, task: u64) -> u64 {
        let shire = task / self.tasks_per_shire;
        let local = task - shire * self.tasks_per_shire;
        shire * u64::from(MINIONS_PER_SHIRE) + local % u64::from(MINIONS_PER_SHIRE)
    }

    /// The segments of `task`, for `task < tasks()` (see the type
    /// documentation).
    pub fn task(&self, task: u64) -> AttentionTask {
        let head = task / self.tasks_per_head;
        let index = task % self.tasks_per_head;
        let n = self.query_blocks;
        let segment = |query_block, key_begin, key_end, descending, end| AttentionSegment {
            head,
            query_block,
            key_begin,
            key_end,
            descending,
            end,
        };
        let finish = AttentionSegmentEnd::Finish;
        let segments = match self.kind {
            ATTENTION_SCHEDULE_PAIRS => {
                let partner = n - 1 - index;
                [
                    Some(segment(index, 0, index + 1, false, finish)),
                    (partner != index).then(|| segment(partner, 0, partner + 1, true, finish)),
                ]
            }
            ATTENTION_SCHEDULE_SPLIT_PAIRS => {
                let boundary = n / 2 + 1;
                if index >= boundary {
                    let end = AttentionSegmentEnd::CombineAndFinish {
                        partner: head * n + (n - 1 - index),
                    };
                    [Some(segment(index, 0, boundary, false, end)), None]
                } else {
                    let upper = n - 1 - index;
                    [
                        Some(segment(index, 0, index + 1, false, finish)),
                        (upper >= boundary).then(|| {
                            segment(
                                upper,
                                boundary,
                                upper + 1,
                                true,
                                AttentionSegmentEnd::Publish,
                            )
                        }),
                    ]
                }
            }
            _ => {
                let key_end = if self.causal {
                    index + 1
                } else {
                    self.key_blocks
                };
                [Some(segment(index, 0, key_end, false, finish)), None]
            }
        };
        AttentionTask { segments }
    }

    /// The largest number of key blocks visited by one Minion: the length of
    /// the critical path in key-block steps, excluding the cost of
    /// publishing and combining partial results.
    pub fn critical_key_blocks(&self) -> u64 {
        let mut longest = 0;
        for shire in 0..self.n_shires {
            for minion in 0..MINIONS_PER_SHIRE {
                let blocks = self
                    .minion_tasks(shire as u32, minion)
                    .map(|task| self.task(task).key_blocks())
                    .sum();
                longest = longest.max(blocks);
            }
        }
        longest
    }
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
/// [`ATTENTION_BLOCK`]; all addresses are nonzero and 64-byte aligned; O is
/// disjoint from K and V, and either coincides with Q or is disjoint from it;
/// the workspace is disjoint from every other buffer; with `causal` set,
/// `seq_q == seq_kv`; [`schedule`](Self::schedule) is valid for the
/// shape (see [`AttentionSchedule::new`]); `epoch` is nonzero. The host
/// launcher `et_llm::attention::attention` checks these before launch.
///
/// # Distribution
/// The work is divided into tasks by [`AttentionSchedule`]. Under
/// [`ATTENTION_SCHEDULE_SPLIT_PAIRS`] a task that ends with a partial result
/// publishes it in its workspace region, followed by a flag line holding
/// [`epoch`](Self::epoch); the task that combines it polls the flag first.
/// Since the workspace may hold flags from earlier launches, each launch must
/// use an epoch that no earlier launch on the same workspace used.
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
    /// Work schedule: [`ATTENTION_SCHEDULE_ITEMS`],
    /// [`ATTENTION_SCHEDULE_PAIRS`] or [`ATTENTION_SCHEDULE_SPLIT_PAIRS`].
    pub schedule: u32,
    /// Nonzero value, distinct from that of any earlier launch on the same
    /// workspace, written by a task to announce its published partial
    /// result.
    pub epoch: u32,
}

// SAFETY: repr(C), five u64 then ten u32 fields, no padding.
unsafe impl DeviceArgs for AttentionArgs {}
const _: () = assert!(core::mem::size_of::<AttentionArgs>() == 80);

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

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
            schedule: ATTENTION_SCHEDULE_SPLIT_PAIRS,
            epoch: 0x1234_5678,
        };
        let bytes = a.as_bytes();
        assert_eq!(bytes.len(), 80);
        // SAFETY: `bytes` is the serialised form of a valid AttentionArgs.
        let b = unsafe { AttentionArgs::from_ptr(bytes.as_ptr()) };
        assert_eq!(*b, a);
    }

    #[test]
    fn attention_workspace_sizes() {
        // head_dim 64: 192 + 55 lines of 64 bytes per Minion.
        assert_eq!(attention_workspace_bytes_per_minion(64), 247 * 64);
        assert_eq!(attention_workspace_bytes(64, 2), 64 * 247 * 64);
        assert_eq!(
            attention_workspace_bytes_per_minion(16) % CACHE_LINE as u64,
            0
        );
    }

    #[test]
    fn schedule_rejects_invalid_parameters() {
        let new = AttentionSchedule::new;
        assert!(new(0, 16, 16, false, ATTENTION_SCHEDULE_ITEMS, 1).is_none());
        assert!(new(1, 24, 16, false, ATTENTION_SCHEDULE_ITEMS, 1).is_none());
        assert!(new(1, 16, 16, false, ATTENTION_SCHEDULE_ITEMS, 0).is_none());
        assert!(new(1, 16, 32, true, ATTENTION_SCHEDULE_ITEMS, 1).is_none());
        // Pair schedules require causal masking; unknown codes are rejected.
        assert!(new(1, 64, 64, false, ATTENTION_SCHEDULE_PAIRS, 1).is_none());
        assert!(new(1, 64, 64, false, ATTENTION_SCHEDULE_SPLIT_PAIRS, 1).is_none());
        assert!(new(1, 64, 64, true, 3, 1).is_none());
        // Split pairs need a Minion per task: 32 heads of 32 query blocks
        // fit 32 shires but not 31.
        assert!(new(32, 512, 512, true, ATTENTION_SCHEDULE_SPLIT_PAIRS, 32).is_some());
        assert!(new(32, 512, 512, true, ATTENTION_SCHEDULE_SPLIT_PAIRS, 31).is_none());
        let pairs = new(3, 112, 112, true, ATTENTION_SCHEDULE_PAIRS, 2).unwrap();
        // 7 query blocks: three pairs and the middle block.
        assert_eq!(pairs.tasks(), 12);
    }

    /// Every schedule of interest for a head of `n` query blocks, on
    /// `n_shires` shires.
    fn schedules(batch_heads: u32, n: u32, n_shires: u32) -> Vec<AttentionSchedule> {
        let seq = 16 * n;
        let mut result = vec![
            AttentionSchedule::new(
                batch_heads,
                seq,
                seq,
                false,
                ATTENTION_SCHEDULE_ITEMS,
                n_shires,
            )
            .unwrap(),
            AttentionSchedule::new(
                batch_heads,
                seq,
                seq,
                true,
                ATTENTION_SCHEDULE_ITEMS,
                n_shires,
            )
            .unwrap(),
            AttentionSchedule::new(
                batch_heads,
                seq,
                seq,
                true,
                ATTENTION_SCHEDULE_PAIRS,
                n_shires,
            )
            .unwrap(),
        ];
        result.extend(AttentionSchedule::new(
            batch_heads,
            seq,
            seq,
            true,
            ATTENTION_SCHEDULE_SPLIT_PAIRS,
            n_shires,
        ));
        result
    }

    #[test]
    fn tasks_cover_every_block_pair_once() {
        for n in 1..=12 {
            for schedule in schedules(3, n, 2) {
                let n = u64::from(n);
                let causal = schedule.causal;
                let mut visits = HashMap::new();
                let mut finished = HashMap::new();
                let mut published = HashMap::new();
                let mut combined = HashMap::new();
                for task in 0..schedule.tasks() {
                    for segment in schedule.task(task).segments.iter().flatten() {
                        assert!(segment.key_begin < segment.key_end);
                        for key_block in segment.key_begin..segment.key_end {
                            let pair = (segment.head, segment.query_block, key_block);
                            *visits.entry(pair).or_insert(0) += 1;
                        }
                        let item = (segment.head, segment.query_block);
                        match segment.end {
                            AttentionSegmentEnd::Finish => {
                                *finished.entry(item).or_insert(0) += 1;
                            }
                            AttentionSegmentEnd::Publish => {
                                assert!(published.insert(task, *segment).is_none());
                            }
                            AttentionSegmentEnd::CombineAndFinish { partner } => {
                                *finished.entry(item).or_insert(0) += 1;
                                assert!(combined.insert(partner, *segment).is_none());
                            }
                        }
                    }
                }
                let key_blocks = |query_block: u64| if causal { query_block + 1 } else { n };
                let expected: u64 = (0..n).map(key_blocks).sum::<u64>() * 3;
                assert_eq!(visits.len() as u64, expected, "{schedule:?}");
                assert!(visits.values().all(|&count| count == 1), "{schedule:?}");
                for (head, query_block, key_block) in visits.keys() {
                    assert!(*head < 3 && *query_block < n && *key_block < key_blocks(*query_block));
                }
                assert_eq!(finished.len() as u64, 3 * n);
                assert!(finished.values().all(|&count| count == 1));
                // Each published state is combined once, into the same item.
                assert_eq!(published.len(), combined.len());
                for (task, publication) in &published {
                    let combination = combined[task];
                    assert_eq!(publication.head, combination.head);
                    assert_eq!(publication.query_block, combination.query_block);
                }
            }
        }
    }

    #[test]
    fn steps_read_key_block_t_or_n_minus_t() {
        for n in 1..=12 {
            for schedule in schedules(2, n, 1) {
                let n = u64::from(n);
                for task in 0..schedule.tasks() {
                    let mut step = 0;
                    for segment in schedule.task(task).segments.iter().flatten() {
                        for index in 0..segment.key_blocks() {
                            let key_block = segment.key_block(index);
                            assert!(
                                key_block == step || key_block == n - step,
                                "{schedule:?} task {task} step {step}: key block {key_block}"
                            );
                            step += 1;
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn publishing_tasks_never_wait() {
        for n in 1..=12 {
            for schedule in schedules(2, n, 1) {
                for task in 0..schedule.tasks() {
                    let segments = schedule.task(task).segments;
                    let publishes = segments
                        .iter()
                        .flatten()
                        .any(|segment| segment.end == AttentionSegmentEnd::Publish);
                    let waits = segments.iter().flatten().any(|segment| {
                        matches!(segment.end, AttentionSegmentEnd::CombineAndFinish { .. })
                    });
                    assert!(!(publishes && waits));
                }
            }
        }
    }

    #[test]
    fn minions_take_every_task_once() {
        for (batch_heads, seq, n_shires) in [
            (32, 512, 32),
            (8, 128, 32),
            (1, 16, 3),
            (5, 80, 3),
            (70, 512, 2),
        ] {
            for schedule in schedules(batch_heads, seq / 16, n_shires) {
                let mut seen = vec![0_u32; schedule.tasks() as usize];
                for shire in 0..n_shires {
                    for minion in 0..MINIONS_PER_SHIRE {
                        for task in schedule.minion_tasks(shire, minion) {
                            seen[task as usize] += 1;
                            assert_eq!(
                                schedule.minion_of_task(task),
                                u64::from(shire * MINIONS_PER_SHIRE + minion)
                            );
                        }
                    }
                }
                assert!(seen.iter().all(|&count| count == 1), "{schedule:?}");
                assert_eq!(schedule.minion_tasks(n_shires, 0).count(), 0);
                // With split pairs each Minion has at most one task.
                if schedule.kind() == ATTENTION_SCHEDULE_SPLIT_PAIRS {
                    for shire in 0..n_shires {
                        assert!(schedule.shire_tasks(u64::from(shire)).count() <= 32);
                    }
                }
            }
        }
    }

    #[test]
    fn critical_path_of_the_causal_schedules() {
        // 32 heads of 32 query blocks on 32 shires.
        let critical = |kind| {
            AttentionSchedule::new(32, 512, 512, true, kind, 32)
                .unwrap()
                .critical_key_blocks()
        };
        assert_eq!(critical(ATTENTION_SCHEDULE_ITEMS), 32);
        // 512 pairs of 33 key blocks on 1,024 Minions.
        assert_eq!(critical(ATTENTION_SCHEDULE_PAIRS), 33);
        assert_eq!(critical(ATTENTION_SCHEDULE_SPLIT_PAIRS), 17);
        // 32 heads on 16 shires: items take two rounds of up to 32 blocks,
        // pairs one round of 33.
        let half = |kind| {
            AttentionSchedule::new(32, 512, 512, true, kind, 16)
                .unwrap()
                .critical_key_blocks()
        };
        assert_eq!(half(ATTENTION_SCHEDULE_ITEMS), 64);
        assert_eq!(half(ATTENTION_SCHEDULE_PAIRS), 33);
    }

    /// Partial softmax state of 16 queries: running maximum, running sum and
    /// unnormalised output.
    #[derive(Clone)]
    struct Partial {
        maximum: Vec<f64>,
        sum: Vec<f64>,
        output: Vec<Vec<f64>>,
    }

    /// Inputs of the f64 model of the kernel's schedule.
    struct Model {
        seq: usize,
        head_dim: usize,
        causal: bool,
        q: Vec<f64>,
        k: Vec<f64>,
        v: Vec<f64>,
    }

    impl Model {
        fn new(batch_heads: usize, seq: usize, head_dim: usize, causal: bool) -> Self {
            let mut state = 0x9E37_79B9_7F4A_7C15_u64;
            let mut values = |count: usize| -> Vec<f64> {
                (0..count)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        (state >> 11) as f64 / (1_u64 << 53) as f64 * 4.0 - 2.0
                    })
                    .collect()
            };
            let elements = batch_heads * seq * head_dim;
            Self {
                seq,
                head_dim,
                causal,
                q: values(elements),
                k: values(elements),
                v: values(elements),
            }
        }

        fn score(&self, head: usize, query: usize, key: usize) -> f64 {
            if self.causal && key > query {
                return f64::NEG_INFINITY;
            }
            let row = |matrix: &[f64], index: usize| -> Vec<f64> {
                matrix[(head * self.seq + index) * self.head_dim..][..self.head_dim].to_vec()
            };
            row(&self.q, query)
                .iter()
                .zip(row(&self.k, key))
                .map(|(a, b)| a * b)
                .sum()
        }

        /// Online softmax over the key blocks of `segment`, in its order, as
        /// `attend_range` in the kernel.
        fn attend(&self, segment: &AttentionSegment) -> Partial {
            let head = segment.head as usize;
            let query_block = segment.query_block as usize;
            let mut partial = Partial {
                maximum: vec![f64::NEG_INFINITY; 16],
                sum: vec![0.0; 16],
                output: vec![vec![0.0; self.head_dim]; 16],
            };
            for index in 0..segment.key_blocks() {
                let key_block = segment.key_block(index) as usize;
                for lane in 0..16 {
                    let query = query_block * 16 + lane;
                    let scores: Vec<f64> = (0..16)
                        .map(|j| self.score(head, query, key_block * 16 + j))
                        .collect();
                    let block_maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let maximum = partial.maximum[lane].max(block_maximum);
                    let alpha = (partial.maximum[lane] - maximum).exp();
                    partial.sum[lane] *= alpha;
                    for value in &mut partial.output[lane] {
                        *value *= alpha;
                    }
                    for (j, score) in scores.iter().enumerate() {
                        let weight = (score - maximum).exp();
                        partial.sum[lane] += weight;
                        let key = key_block * 16 + j;
                        let v_row = &self.v[(head * self.seq + key) * self.head_dim..];
                        for (value, &v) in partial.output[lane].iter_mut().zip(v_row) {
                            *value += weight * v;
                        }
                    }
                    partial.maximum[lane] = maximum;
                }
            }
            partial
        }

        /// Exact softmax attention output of one query.
        fn reference(&self, head: usize, query: usize) -> Vec<f64> {
            let scores: Vec<f64> = (0..self.seq)
                .map(|key| self.score(head, query, key))
                .collect();
            let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - maximum).exp()).collect();
            let total: f64 = weights.iter().sum();
            (0..self.head_dim)
                .map(|element| {
                    weights
                        .iter()
                        .enumerate()
                        .map(|(key, w)| {
                            w * self.v[(head * self.seq + key) * self.head_dim + element]
                        })
                        .sum::<f64>()
                        / total
                })
                .collect()
        }
    }

    /// Runs every task in the f64 model, combining published partial
    /// results as the kernel does, and checks every output against the exact
    /// softmax.
    fn check_schedule(batch_heads: u32, seq: u32, causal: bool, kind: u32, n_shires: u32) {
        let head_dim = 4;
        let model = Model::new(batch_heads as usize, seq as usize, head_dim, causal);
        let schedule =
            AttentionSchedule::new(batch_heads, seq, seq, causal, kind, n_shires).unwrap();
        let segments = || {
            (0..schedule.tasks()).flat_map(|task| {
                schedule
                    .task(task)
                    .segments
                    .into_iter()
                    .flatten()
                    .map(move |s| (task, s))
            })
        };

        // The published states, which wait for nothing.
        let mut published = HashMap::new();
        for (task, segment) in segments() {
            if segment.end == AttentionSegmentEnd::Publish {
                published.insert(task, model.attend(&segment));
            }
        }

        let mut outputs = HashMap::new();
        for (_, segment) in segments() {
            let mut own = model.attend(&segment);
            match segment.end {
                AttentionSegmentEnd::Publish => continue,
                AttentionSegmentEnd::Finish => {}
                AttentionSegmentEnd::CombineAndFinish { partner } => {
                    let other = &published[&partner];
                    for lane in 0..16 {
                        let maximum = own.maximum[lane].max(other.maximum[lane]);
                        let own_scale = (own.maximum[lane] - maximum).exp();
                        let other_scale = (other.maximum[lane] - maximum).exp();
                        own.sum[lane] = own.sum[lane] * own_scale + other.sum[lane] * other_scale;
                        for (value, &contribution) in
                            own.output[lane].iter_mut().zip(&other.output[lane])
                        {
                            *value = *value * own_scale + contribution * other_scale;
                        }
                        own.maximum[lane] = maximum;
                    }
                }
            }
            let rows: Vec<Vec<f64>> = (0..16)
                .map(|lane| own.output[lane].iter().map(|o| o / own.sum[lane]).collect())
                .collect();
            let item = (segment.head as usize, segment.query_block as usize);
            assert!(outputs.insert(item, rows).is_none());
        }

        assert_eq!(
            outputs.len() as u64,
            u64::from(batch_heads) * schedule.query_blocks()
        );
        for (&(head, query_block), rows) in &outputs {
            for (lane, row) in rows.iter().enumerate() {
                let query = query_block * 16 + lane;
                for (device, exact) in row.iter().zip(model.reference(head, query)) {
                    assert!(
                        (device - exact).abs() < 1e-12,
                        "head {head} query {query}: {device} vs {exact}"
                    );
                }
            }
        }
    }

    #[test]
    fn schedules_match_exact_softmax_causal() {
        // Even and odd numbers of query blocks.
        for seq in [16, 48, 128, 144] {
            for kind in [
                ATTENTION_SCHEDULE_ITEMS,
                ATTENTION_SCHEDULE_PAIRS,
                ATTENTION_SCHEDULE_SPLIT_PAIRS,
            ] {
                check_schedule(2, seq, true, kind, 1);
            }
        }
    }

    #[test]
    fn schedules_match_exact_softmax_non_causal() {
        check_schedule(2, 64, false, ATTENTION_SCHEDULE_ITEMS, 1);
    }
}
