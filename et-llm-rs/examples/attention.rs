//! Fused scaled-dot-product attention on the ET-SoC-1.
//!
//! Runs the `attention-rs` kernel (crate `et-llm-k-rs`) over a set of
//! configurations and checks every output element against an f64 reference
//! on the host. The configurations exercise:
//!
//! - both V layouts: row-major V, transposed on load by
//!   TensorLoadTranspose32, and V supplied transposed, loaded by a plain
//!   TensorLoad (a failure confined to the former implicates the transposing
//!   load);
//! - one key block and many (the online-softmax rescaling only acts from the
//!   second key block);
//! - causal masking (the diagonal block and the shortened key range);
//! - a sharp softmax, with scores spanning tens of units, where the running
//!   maximum changes between blocks and the rescaling factor is far from 1;
//! - `head_dim` 16, 64 and 128 (one, four and eight tiles per product);
//! - a single work item on a multi-shire launch (idle Minions and shires);
//! - each causal schedule: items (one task per query block, as in et-llm
//!   0.1.0), pairs (query blocks `p` and `n - 1 - p` in one task, the second
//!   in descending key order) and split pairs (each pair shared by two tasks
//!   and combined through L3), with an even and an odd number of query
//!   blocks; the causal throughput case is run under all three, and a
//!   16-block causal case under items and split pairs, so that their cycle
//!   counts compare directly;
//! - a non-causal launch with more items than Minions;
//! - the effect of K/V sharing within a shire: a non-causal launch with one
//!   query block per head, so that each Minion streams its own K and V, with
//!   the same per-Minion work as the non-causal throughput case, in which the
//!   32 Minions of a shire read the same K and V lines together.
//!
//! O is prefilled with NaN, so an unwritten element fails the check, as does
//! an item whose combination timed out (the kernel writes NaN).
//!
//! Run on hardware:
//!   cargo run --release -p et-llm-rs --example attention -- <attention-rs> [n_shires]
//!
//! `n_shires` defaults to the number of consecutive shires present from shire 0.

use std::env;
use std::time::Instant;

use et_llm::attention::{
    AttentionBuffers, AttentionShape, Schedule, VLayout, alloc_workspace, attention,
};
use et_soc1::{Device, Error, Result};

/// Absolute tolerance on each output element. Every output is a convex
/// combination of V values in [-1, 1). The dominant device errors are f32
/// rounding of the scores (relative 2^-24 per term of a `head_dim`-term dot
/// product) and the 1.3 ULP of FEXP.PS; for the scores used here these perturb
/// the softmax weights by about 1e-5 relative, an order of magnitude inside
/// this bound. An addressing or rescaling error moves outputs by O(0.1).
const ABSOLUTE_TOLERANCE: f64 = 1e-4;

/// One test configuration.
struct Case {
    name: String,
    shape: AttentionShape,
    /// Q and K elements are drawn uniformly from `[-qk_range, qk_range)`.
    qk_range: f32,
}

fn case(
    name: &str,
    (batch_heads, seq_q, seq_kv, head_dim): (u32, u32, u32, u32),
    causal: bool,
    v_layout: VLayout,
) -> Case {
    let mut shape = AttentionShape::new(batch_heads, seq_q, seq_kv, head_dim);
    shape.causal = causal;
    shape.v_layout = v_layout;
    Case {
        name: name.to_string(),
        shape,
        qk_range: 2.0,
    }
}

/// [`case`] with the schedule fixed rather than chosen by the launcher.
fn scheduled_case(
    name: &str,
    dimensions: (u32, u32, u32, u32),
    v_layout: VLayout,
    schedule: Schedule,
) -> Case {
    let mut scheduled = case(name, dimensions, true, v_layout);
    scheduled.shape.schedule = Some(schedule);
    scheduled
}

fn cases(n_shires: u32) -> Vec<Case> {
    use VLayout::{RowMajor, Transposed};
    let mut sharp = case("sharp softmax", (4, 64, 256, 64), false, RowMajor);
    sharp.shape.scale = 1.0;
    // 16 items per head: 32 more items than Minions.
    let excess_heads = 2 * n_shires + 2;
    // One item per head and per Minion.
    let unshared_heads = n_shires * 32;
    vec![
        case("single tile", (1, 16, 16, 16), false, RowMajor),
        case(
            "single tile, V transposed",
            (1, 16, 16, 16),
            false,
            Transposed,
        ),
        case("multi-block", (4, 64, 128, 64), false, RowMajor),
        case(
            "multi-block, V transposed",
            (4, 64, 128, 64),
            false,
            Transposed,
        ),
        case("causal", (8, 128, 128, 64), true, RowMajor),
        case("causal, V transposed", (8, 128, 128, 64), true, Transposed),
        // Eight query blocks are too few for the launcher to choose a pair
        // schedule; these cases force each, for coverage and comparison.
        scheduled_case(
            "causal, split pairs",
            (8, 128, 128, 64),
            RowMajor,
            Schedule::SplitPairs,
        ),
        scheduled_case(
            "causal, pairs",
            (8, 128, 128, 64),
            RowMajor,
            Schedule::Pairs,
        ),
        // Nine query blocks: a singleton middle task under pairs, and an
        // unpaired middle block under split pairs. 27 tasks fit on one shire.
        scheduled_case(
            "causal, odd blocks, split",
            (3, 144, 144, 64),
            RowMajor,
            Schedule::SplitPairs,
        ),
        scheduled_case(
            "causal, odd blocks, pairs",
            (3, 144, 144, 64),
            RowMajor,
            Schedule::Pairs,
        ),
        sharp,
        case("head_dim 128", (4, 128, 256, 128), false, RowMajor),
        case("throughput, causal", (32, 512, 512, 64), true, RowMajor),
        // Sixteen query blocks, the least for which the launcher chooses a
        // pair schedule (`PAIR_SCHEDULE_MIN_QUERY_BLOCKS`).
        case("causal 256", (16, 256, 256, 64), true, RowMajor),
        scheduled_case(
            "causal 256, items",
            (16, 256, 256, 64),
            RowMajor,
            Schedule::Items,
        ),
        scheduled_case(
            "throughput, causal, items",
            (32, 512, 512, 64),
            RowMajor,
            Schedule::Items,
        ),
        scheduled_case(
            "throughput, causal, pairs",
            (32, 512, 512, 64),
            RowMajor,
            Schedule::Pairs,
        ),
        case(
            "throughput, non-causal",
            (32, 512, 512, 64),
            false,
            Transposed,
        ),
        case(
            "non-causal, no K/V sharing",
            (unshared_heads, 16, 512, 64),
            false,
            Transposed,
        ),
        case(
            "non-causal, excess items",
            (excess_heads, 256, 256, 64),
            false,
            RowMajor,
        ),
    ]
}

fn main() -> Result<()> {
    let mut arguments = env::args().skip(1);
    let elf_path = arguments
        .next()
        .expect("usage: attention <attention-rs> [n_shires]");
    let elf = std::fs::read(&elf_path).map_err(|e| Error::io("read attention ELF", e))?;

    let dev = Device::open(0)?;
    let kernel = dev.load_kernel(&elf)?;
    let present = dev.topology()?.shire_mask;
    let n_shires = match arguments.next() {
        Some(text) => text.parse().expect("n_shires must be a u32"),
        None => present.trailing_ones().min(63),
    };
    let clock_mhz = dev.properties()?.minion_boot_freq;
    println!("attention-rs on {n_shires} shires");

    let mut failed_cases = 0_usize;
    // Every configuration has its own allocations: the allocator is not
    // rewound between cases, so that no tensor load can be served a line
    // that an earlier launch left in L2 or L3 at the same address.
    for case in cases(n_shires) {
        // Split pairs needs a Minion for every task.
        if case.shape.attention_schedule(n_shires).is_none() {
            println!(
                "  {:<28} skipped: the {} schedule does not fit on {n_shires} shires",
                case.name,
                case.shape.resolved_schedule(n_shires).name()
            );
            continue;
        }
        if !run_case(&dev, &kernel, &case, n_shires, clock_mhz)? {
            failed_cases += 1;
        }
    }

    if failed_cases == 0 {
        println!("All configurations within tolerance.");
        Ok(())
    } else {
        Err(Error::Protocol(format!(
            "attention: {failed_cases} configuration(s) outside tolerance"
        )))
    }
}

/// Runs and checks one configuration; returns whether every element passed.
fn run_case(
    dev: &Device,
    kernel: &et_soc1::LoadedKernel,
    case: &Case,
    n_shires: u32,
    clock_mhz: Option<u32>,
) -> Result<bool> {
    let shape = &case.shape;
    let (seq_q, seq_kv, head_dim) = (
        shape.seq_q as usize,
        shape.seq_kv as usize,
        shape.head_dim as usize,
    );

    let mut generator = XorShift(0x2545_F491_4F6C_DD1D ^ shape.executed_flops());
    let q_host: Vec<f32> = (0..shape.q_elements())
        .map(|_| generator.uniform() * case.qk_range)
        .collect();
    let k_host: Vec<f32> = (0..shape.kv_elements())
        .map(|_| generator.uniform() * case.qk_range)
        .collect();
    let v_host: Vec<f32> = (0..shape.kv_elements())
        .map(|_| generator.uniform())
        .collect();

    // V on the device, in the layout under test.
    let v_device = match shape.v_layout {
        VLayout::RowMajor => v_host.clone(),
        VLayout::Transposed => {
            let mut transposed = vec![0.0_f32; v_host.len()];
            for head in 0..shape.batch_heads as usize {
                let base = head * seq_kv * head_dim;
                for key in 0..seq_kv {
                    for dimension in 0..head_dim {
                        transposed[base + dimension * seq_kv + key] =
                            v_host[base + key * head_dim + dimension];
                    }
                }
            }
            transposed
        }
    };

    let q = dev.upload(&q_host)?;
    let k = dev.upload(&k_host)?;
    let v = dev.upload(&v_device)?;
    let o = dev.upload(&vec![f32::NAN; shape.q_elements()])?;
    let buffers = AttentionBuffers {
        q: q.addr(),
        k: k.addr(),
        v: v.addr(),
        o: o.addr(),
        workspace: alloc_workspace(dev, shape.head_dim, n_shires)?,
    };

    let started = Instant::now();
    let result = attention(dev, kernel, shape, &buffers, n_shires)?;
    let wall_seconds = started.elapsed().as_secs_f64();
    let o_host = dev.download(&o)?;

    // Reference and comparison.
    let scale = f64::from(shape.scale);
    let mut failures = 0_usize;
    let mut max_error = 0.0_f64;
    let mut scores = vec![0.0_f64; seq_kv];
    let mut accumulator = vec![0.0_f64; head_dim];
    for head in 0..shape.batch_heads as usize {
        let q_head = &q_host[head * seq_q * head_dim..][..seq_q * head_dim];
        let k_head = &k_host[head * seq_kv * head_dim..][..seq_kv * head_dim];
        let v_head = &v_host[head * seq_kv * head_dim..][..seq_kv * head_dim];
        for query in 0..seq_q {
            let keys = if shape.causal { query + 1 } else { seq_kv };
            let q_row = &q_head[query * head_dim..][..head_dim];
            for (key, score) in scores[..keys].iter_mut().enumerate() {
                let k_row = &k_head[key * head_dim..][..head_dim];
                let dot: f64 = q_row
                    .iter()
                    .zip(k_row)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                *score = dot * scale;
            }
            let maximum = scores[..keys]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            accumulator.fill(0.0);
            let mut total = 0.0_f64;
            for (key, &score) in scores[..keys].iter().enumerate() {
                let weight = (score - maximum).exp();
                total += weight;
                let v_row = &v_head[key * head_dim..][..head_dim];
                for (sum, &value) in accumulator.iter_mut().zip(v_row) {
                    *sum += weight * f64::from(value);
                }
            }
            let device_row = &o_host[(head * seq_q + query) * head_dim..][..head_dim];
            for (dimension, (&sum, &device)) in accumulator.iter().zip(device_row).enumerate() {
                let reference = sum / total;
                let error = (reference - f64::from(device)).abs();
                // A NaN (unwritten) element fails the comparison below.
                if error.is_nan() || error > ABSOLUTE_TOLERANCE {
                    if failures < 8 {
                        eprintln!(
                            "  FAIL {}: head {head} query {query} dimension {dimension}: \
                             reference {reference:.6}, device {device}",
                            case.name
                        );
                    }
                    failures += 1;
                } else {
                    max_error = max_error.max(error);
                }
            }
        }
    }

    let flops = shape.executed_flops() as f64;
    let cycles = result.timing.execute_dur;
    let device_rate = clock_mhz
        .filter(|_| cycles > 0)
        .map(|mhz| flops / (cycles as f64 / (f64::from(mhz) * 1e6)) / 1e9);
    let rate_text = device_rate.map_or_else(
        || format!("{:.2} GFLOP/s wall", flops / wall_seconds / 1e9),
        |rate| {
            format!(
                "{rate:.2} GFLOP/s device, {:.2} wall",
                flops / wall_seconds / 1e9
            )
        },
    );
    // The longest run of key blocks on one Minion, a cost model of the
    // schedule to set against the cycle count.
    let critical_key_blocks = shape
        .attention_schedule(n_shires)
        .map_or(0, |schedule| schedule.critical_key_blocks());
    println!(
        "  {:<28} heads {:>4}, seq {:>3} x {:>3}, d {:>3}, {:<11} path {:>3}: {} ({cycles} \
         cycles, {rate_text}), max error {max_error:.2e}",
        case.name,
        shape.batch_heads,
        shape.seq_q,
        shape.seq_kv,
        shape.head_dim,
        shape.resolved_schedule(n_shires).name(),
        critical_key_blocks,
        if failures == 0 {
            "pass".to_string()
        } else {
            format!("FAIL {failures}/{}", shape.q_elements())
        },
    );
    Ok(failures == 0)
}

/// Xorshift64 generator for reproducible inputs.
struct XorShift(u64);

impl XorShift {
    /// Returns the next value in [-1, 1), from the top 24 bits so that every
    /// output is exactly representable as f32.
    fn uniform(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1_u32 << 23) as f32) - 1.0
    }
}
