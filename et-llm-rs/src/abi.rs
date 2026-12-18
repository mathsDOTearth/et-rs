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
/// Minion of shires `0..n_shires`. Worker `w` (see [`AttentionPartition`])
/// uses region `w`.
pub const fn attention_workspace_bytes(head_dim: u32, n_shires: u32) -> u64 {
    n_shires as u64 * MINIONS_PER_SHIRE as u64 * attention_workspace_bytes_per_minion(head_dim)
}

// ---------------------------------------------------------------------------
// Work partition
// ---------------------------------------------------------------------------

/// Division of an attention launch into balanced, contiguous ranges of work
/// units, one range per worker.
///
/// A *unit* is one (query block, key block) pair of one head: one 16 x 16
/// score tile and its share of the output. An *item* is one head and one
/// query block, comprising the units of every key block it visits (all
/// `seq_kv / 16` of them, or `query_block + 1` with causal masking). Units
/// are numbered head-major, then by query block, then by ascending key block,
/// so that the units of an item are consecutive and end with its diagonal
/// block when causal.
///
/// Worker `w` of `W` takes units `[floor(w T / W), floor((w + 1) T / W))` of
/// the `T` in total. A range may therefore begin or end part-way through an
/// item; [`plan`](Self::plan) resolves it into at most one *published* piece
/// (the end of the range, an initial part of an item whose remainder belongs
/// to later workers), a run of whole items, and at most one *completed*
/// piece (the start of the range, the final part of an item begun by earlier
/// workers). The worker holding the last unit of an item owns it: it combines
/// the partial results published by the earlier workers that share the item
/// with its own, and writes the output. Since the published piece is computed
/// first and its computation waits for nothing, no worker waits on a worker
/// that is itself waiting.
///
/// The type is `no_std` and allocation-free, so that the kernel and the host
/// derive the same partition from the same code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionPartition {
    query_blocks: u64,
    key_blocks: u64,
    causal: bool,
    units_per_head: u64,
    total_units: u64,
    workers: u64,
}

/// A contiguous run of key blocks of one item: `[key_begin, key_end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionPiece {
    /// Item index, `head * (seq_q / 16) + query_block`.
    pub item: u64,
    /// First key block of the piece.
    pub key_begin: u64,
    /// One past the last key block of the piece.
    pub key_end: u64,
}

/// The work of one worker, in the order in which the kernel performs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionWorkerPlan {
    /// A piece that ends before the last key block of its item. Its
    /// unnormalised partial result is published to the worker's workspace
    /// for the owner of the item to combine. Computed first.
    pub published: Option<AttentionPiece>,
    /// First item computed entirely by this worker.
    pub first_whole_item: u64,
    /// One past the last item computed entirely by this worker.
    pub end_whole_item: u64,
    /// A piece that ends at the last key block of its item but begins after
    /// its first, so that workers `first_contributor..` this worker each
    /// published a partial result of the item. Computed last, then combined
    /// with those partial results and normalised.
    pub completed: Option<AttentionPiece>,
    /// First of the workers whose published partial results complete
    /// [`completed`](Self::completed); meaningful only when that is `Some`.
    pub first_contributor: u64,
}

impl AttentionPartition {
    /// The partition of `batch_heads` heads of `seq_q` queries and `seq_kv`
    /// keys among `workers` workers.
    ///
    /// Returns `None` if a dimension is zero or not a multiple of
    /// [`ATTENTION_BLOCK`], if `causal` is set with `seq_q != seq_kv`, if
    /// `workers` is zero or exceeds the number of units, or if
    /// `units * workers` overflows `u64` (the range arithmetic forms that
    /// product).
    pub fn new(
        batch_heads: u32,
        seq_q: u32,
        seq_kv: u32,
        causal: bool,
        workers: u32,
    ) -> Option<Self> {
        let on_grid = |value: u32| value != 0 && value.is_multiple_of(ATTENTION_BLOCK);
        if batch_heads == 0 || !on_grid(seq_q) || !on_grid(seq_kv) || workers == 0 {
            return None;
        }
        if causal && seq_q != seq_kv {
            return None;
        }
        let query_blocks = u64::from(seq_q / ATTENTION_BLOCK);
        let key_blocks = u64::from(seq_kv / ATTENTION_BLOCK);
        let units_per_head = if causal {
            query_blocks * (query_blocks + 1) / 2
        } else {
            query_blocks * key_blocks
        };
        let total_units = units_per_head.checked_mul(u64::from(batch_heads))?;
        let workers = u64::from(workers);
        if workers > total_units {
            return None;
        }
        total_units.checked_mul(workers)?;
        Some(Self {
            query_blocks,
            key_blocks,
            causal,
            units_per_head,
            total_units,
            workers,
        })
    }

    /// Number of work units, `T`.
    pub fn total_units(&self) -> u64 {
        self.total_units
    }

    /// Number of workers, `W`.
    pub fn workers(&self) -> u64 {
        self.workers
    }

    /// Query blocks per head, `seq_q / 16`.
    pub fn query_blocks(&self) -> u64 {
        self.query_blocks
    }

    /// Number of key blocks visited by `item`.
    pub fn item_key_blocks(&self, item: u64) -> u64 {
        if self.causal {
            item % self.query_blocks + 1
        } else {
            self.key_blocks
        }
    }

    /// Index of the first unit of `item`.
    pub fn item_first_unit(&self, item: u64) -> u64 {
        let head = item / self.query_blocks;
        let query_block = item % self.query_blocks;
        let offset = if self.causal {
            query_block * (query_block + 1) / 2
        } else {
            query_block * self.key_blocks
        };
        head * self.units_per_head + offset
    }

    /// Index of the item containing `unit`.
    pub fn item_of_unit(&self, unit: u64) -> u64 {
        let head = unit / self.units_per_head;
        let offset = unit % self.units_per_head;
        let query_block = if self.causal {
            // The largest q with q (q + 1) / 2 <= offset.
            ((8 * offset + 1).isqrt() - 1) / 2
        } else {
            offset / self.key_blocks
        };
        head * self.query_blocks + query_block
    }

    /// The units `[begin, end)` of `worker`.
    pub fn unit_range(&self, worker: u64) -> (u64, u64) {
        (
            worker * self.total_units / self.workers,
            (worker + 1) * self.total_units / self.workers,
        )
    }

    /// The worker whose range contains `unit`: the largest `w` with
    /// `floor(w T / W) <= unit`, which is `ceil((unit + 1) W / T) - 1`.
    pub fn worker_of_unit(&self, unit: u64) -> u64 {
        ((unit + 1) * self.workers - 1) / self.total_units
    }

    /// The worker run by Minion `minion_in_shire` of `shire`, on a launch of
    /// `n_shires` shires, or `None` if that Minion is idle.
    ///
    /// The workers are dealt to the shires in contiguous groups of
    /// `floor(W / n_shires)` or `ceil(W / n_shires)` (shire `s` takes workers
    /// from `ceil(s W / n_shires)`), so that consecutive work, which mostly
    /// shares K and V, stays within one shire's L2 cache, and a launch with
    /// fewer workers than Minions still uses every shire. Requires
    /// `W <= 32 n_shires`.
    pub fn worker_of_minion(&self, shire: u32, minion_in_shire: u32, n_shires: u32) -> Option<u64> {
        let n_shires = u64::from(n_shires);
        let first_of = |shire: u64| (shire * self.workers).div_ceil(n_shires);
        let shire = u64::from(shire);
        if shire >= n_shires {
            return None;
        }
        let first = first_of(shire);
        let count = first_of(shire + 1) - first;
        let minion_in_shire = u64::from(minion_in_shire);
        (minion_in_shire < count).then_some(first + minion_in_shire)
    }

    /// Resolves the range of `worker` into pieces (see the type
    /// documentation).
    pub fn plan(&self, worker: u64) -> AttentionWorkerPlan {
        let (begin, end) = self.unit_range(worker);
        let first_item = self.item_of_unit(begin);
        let first_item_start = self.item_first_unit(first_item);
        let first_item_end = first_item_start + self.item_key_blocks(first_item);
        let last_item = self.item_of_unit(end - 1);
        let last_item_start = self.item_first_unit(last_item);
        let last_item_end = last_item_start + self.item_key_blocks(last_item);

        let published = (end < last_item_end).then(|| AttentionPiece {
            item: last_item,
            key_begin: begin.max(last_item_start) - last_item_start,
            key_end: end - last_item_start,
        });
        let completed_starts_late = begin > first_item_start && first_item_end <= end;
        let completed = completed_starts_late.then(|| AttentionPiece {
            item: first_item,
            key_begin: begin - first_item_start,
            key_end: first_item_end - first_item_start,
        });
        let first_whole_item = if begin > first_item_start {
            first_item + 1
        } else {
            first_item
        };
        let end_whole_item = if end < last_item_end {
            last_item
        } else {
            last_item + 1
        };
        AttentionWorkerPlan {
            published,
            first_whole_item,
            end_whole_item: end_whole_item.max(first_whole_item),
            completed,
            first_contributor: self.worker_of_unit(first_item_start),
        }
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
/// [`ATTENTION_BLOCK`]; all addresses are 64-byte aligned; with `causal`
/// set, `seq_q == seq_kv`; `workers` is in `1..=min(32 n_shires, units)`
/// (see [`AttentionPartition`]); `epoch` is nonzero. The host launcher
/// `et_llm::attention::attention` checks these before launch.
///
/// # Distribution
/// The work is divided into [`workers`](Self::workers) balanced ranges by
/// [`AttentionPartition`]. A worker whose range ends part-way through an item
/// publishes its partial result in its workspace region, followed by a flag
/// line holding [`epoch`](Self::epoch); the owner of the item polls the flag
/// before combining. Since the workspace may hold flags from earlier launches,
/// each launch must use an epoch that no earlier launch on the same workspace
/// used.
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
    /// Number of workers among which the work units are divided; see
    /// [`AttentionPartition`].
    pub workers: u32,
    /// Nonzero value, distinct from that of any earlier launch on the same
    /// workspace, written by a worker to announce its published partial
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
            workers: 1024,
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
    fn partition_rejects_invalid_parameters() {
        assert!(AttentionPartition::new(0, 16, 16, false, 1).is_none());
        assert!(AttentionPartition::new(1, 24, 16, false, 1).is_none());
        assert!(AttentionPartition::new(1, 16, 32, true, 1).is_none());
        assert!(AttentionPartition::new(1, 16, 16, false, 0).is_none());
        // One unit cannot be shared by two workers.
        assert!(AttentionPartition::new(1, 16, 16, false, 2).is_none());
        // units * workers overflows u64.
        assert!(AttentionPartition::new(u32::MAX, 1 << 20, 1 << 20, false, 1024).is_none());
        let partition = AttentionPartition::new(2, 64, 64, true, 20).unwrap();
        // 4 query blocks: 1 + 2 + 3 + 4 units per head.
        assert_eq!(partition.total_units(), 20);
    }

    #[test]
    fn item_and_unit_indices_are_inverse() {
        for causal in [false, true] {
            let partition = AttentionPartition::new(3, 160, 160, causal, 1).unwrap();
            let items = 3 * partition.query_blocks();
            let mut unit = 0;
            for item in 0..items {
                assert_eq!(partition.item_first_unit(item), unit);
                for _ in 0..partition.item_key_blocks(item) {
                    assert_eq!(partition.item_of_unit(unit), item, "unit {unit}");
                    unit += 1;
                }
            }
            assert_eq!(unit, partition.total_units());
        }
    }

    #[test]
    fn worker_of_unit_inverts_the_ranges() {
        for (total_units, workers) in [(10, 3), (16_896, 1024), (288, 72), (7, 7), (1000, 1)] {
            let partition = AttentionPartition {
                query_blocks: total_units,
                key_blocks: 1,
                causal: false,
                units_per_head: total_units,
                total_units,
                workers,
            };
            for worker in 0..workers {
                let (begin, end) = partition.unit_range(worker);
                assert!(begin < end);
                for unit in begin..end {
                    assert_eq!(partition.worker_of_unit(unit), worker);
                }
            }
            assert_eq!(partition.unit_range(workers - 1).1, total_units);
        }
    }

    #[test]
    fn workers_are_dealt_to_every_shire_once() {
        for (workers, n_shires) in [(1024, 32), (72, 32), (1, 1), (5, 3), (32, 1), (95, 3)] {
            let partition = AttentionPartition::new(1, 16, 16 * workers, false, workers).unwrap();
            let mut seen = vec![0_u32; workers as usize];
            for shire in 0..n_shires {
                let mut previous = None;
                for minion in 0..MINIONS_PER_SHIRE {
                    if let Some(worker) = partition.worker_of_minion(shire, minion, n_shires) {
                        seen[worker as usize] += 1;
                        // Contiguous within the shire.
                        if let Some(previous) = previous {
                            assert_eq!(worker, previous + 1);
                        }
                        previous = Some(worker);
                    }
                }
                // With fewer workers than Minions, every shire is still used.
                if workers >= n_shires {
                    assert!(previous.is_some(), "shire {shire} idle");
                }
            }
            assert!(
                seen.iter().all(|&count| count == 1),
                "{workers} on {n_shires}"
            );
            assert_eq!(partition.worker_of_minion(n_shires, 0, n_shires), None);
        }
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

        /// Online softmax over key blocks `[key_begin, key_end)` of `item`,
        /// as `attend_range` in the kernel.
        fn attend(&self, piece: &AttentionPiece) -> Partial {
            let query_blocks = self.seq / 16;
            let head = piece.item as usize / query_blocks;
            let query_block = piece.item as usize % query_blocks;
            let mut partial = Partial {
                maximum: vec![f64::NEG_INFINITY; 16],
                sum: vec![0.0; 16],
                output: vec![vec![0.0; self.head_dim]; 16],
            };
            for key_block in piece.key_begin as usize..piece.key_end as usize {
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

    /// Runs every worker's plan in the f64 model, combining published
    /// partial results as the kernel does, and checks that each unit is
    /// computed once, each item is written once, and every output matches
    /// the exact softmax.
    fn check_schedule(batch_heads: u32, seq: u32, causal: bool, workers: u32) {
        let head_dim = 4;
        let model = Model::new(batch_heads as usize, seq as usize, head_dim, causal);
        let partition = AttentionPartition::new(batch_heads, seq, seq, causal, workers).unwrap();
        let mut unit_visits = vec![0_u32; partition.total_units() as usize];
        let mut visit = |piece: &AttentionPiece| {
            let first = partition.item_first_unit(piece.item);
            for key_block in piece.key_begin..piece.key_end {
                unit_visits[(first + key_block) as usize] += 1;
            }
        };

        // The published pieces, which wait for nothing.
        let mut published: HashMap<u64, (u64, Partial)> = HashMap::new();
        for worker in 0..partition.workers() {
            if let Some(piece) = partition.plan(worker).published {
                assert!(piece.key_end < partition.item_key_blocks(piece.item));
                visit(&piece);
                published.insert(worker, (piece.item, model.attend(&piece)));
            }
        }

        // Whole items and completed pieces, each written once.
        let mut outputs: HashMap<u64, Vec<Vec<f64>>> = HashMap::new();
        let normalise = |partial: &Partial| -> Vec<Vec<f64>> {
            (0..16)
                .map(|lane| {
                    partial.output[lane]
                        .iter()
                        .map(|o| o / partial.sum[lane])
                        .collect()
                })
                .collect()
        };
        for worker in 0..partition.workers() {
            let plan = partition.plan(worker);
            for item in plan.first_whole_item..plan.end_whole_item {
                let piece = AttentionPiece {
                    item,
                    key_begin: 0,
                    key_end: partition.item_key_blocks(item),
                };
                visit(&piece);
                assert!(
                    outputs
                        .insert(item, normalise(&model.attend(&piece)))
                        .is_none()
                );
            }
            if let Some(piece) = plan.completed {
                assert_eq!(piece.key_end, partition.item_key_blocks(piece.item));
                assert!(piece.key_begin > 0);
                assert!(plan.first_contributor < worker);
                visit(&piece);
                let mut own = model.attend(&piece);
                for contributor in plan.first_contributor..worker {
                    let (item, other) = &published[&contributor];
                    assert_eq!(
                        *item, piece.item,
                        "worker {contributor} published another item"
                    );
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
                assert!(outputs.insert(piece.item, normalise(&own)).is_none());
            }
        }

        assert!(unit_visits.iter().all(|&visits| visits == 1));
        let items = u64::from(batch_heads) * partition.query_blocks();
        assert_eq!(outputs.len() as u64, items);
        for (&item, rows) in &outputs {
            let query_blocks = partition.query_blocks() as usize;
            let head = item as usize / query_blocks;
            for (lane, row) in rows.iter().enumerate() {
                let query = item as usize % query_blocks * 16 + lane;
                for (device, exact) in row.iter().zip(model.reference(head, query)) {
                    assert!(
                        (device - exact).abs() < 1e-12,
                        "item {item} lane {lane}: {device} vs {exact}"
                    );
                }
            }
        }
    }

    #[test]
    fn split_schedule_matches_exact_softmax_causal() {
        // From one worker (no splitting) to one unit per worker.
        for workers in [1, 2, 7, 13, 36, 72] {
            check_schedule(2, 128, true, workers);
        }
    }

    #[test]
    fn split_schedule_matches_exact_softmax_non_causal() {
        for workers in [1, 3, 8, 11, 32] {
            check_schedule(2, 64, false, workers);
        }
    }
}
