//! Single-token decoding operators on the ET-SoC-1.
//!
//! Runs each operator of the `decode-rs` kernel image (crate `et-llm-k-rs`)
//! and checks its output against a reference computed on the host:
//!
//! - the f16 conversion probe: every f16 bit pattern converted by
//!   FCVT.PS.F16 directly and after each half of the word is replicated
//!   into both halves; the replicated conversions must be exact (NaN as NaN,
//!   subnormals exact or flushed to a zero of the same sign), and the direct
//!   conversion identifies the half that the instruction reads;
//! - the f16 matrix-vector product, with no addend, with a separate addend
//!   (a bias), and in place (the residual connection), for shapes from one
//!   row group to the 9728-row gate/up projection of a 0.5B-parameter
//!   model, against an f64 product of the f16-rounded weights; the default
//!   column split, an uneven split, a split with two items per worker on 32
//!   shires, a product of more row groups than 32 shires have workers
//!   (whole row groups for the complete rounds, the rest split), and sweeps
//!   of the split width over the shapes of that model (each product
//!   checked; the cycle counts calibrate the split policy);
//! - the Q8_0 matrix-vector product over the same shapes and splits (the
//!   split widths multiples of 32), from GGUF Q8_0 tensors whose rows have
//!   subnormal scales only, the largest admitted scale, or random normal
//!   scales of either sign, against an f64 product of the exact weights;
//! - the Q4_K and Q6_K matrix-vector products over shapes of a
//!   1.5B-parameter and an 8B-parameter model, including the 17920-row
//!   gate/up projection of the former, with sweeps of the split width
//!   (multiples of 256) over the shapes of both, those of the latter (4096
//!   x 4096, 1024 x 4096, 28672 x 4096 and 4096 x 14336) in both formats,
//!   so that their bytes per cycle compare shape for shape; from GGUF
//!   tensors of random quantised values, scales and minima whose rows have
//!   subnormal factors only, the largest admitted factor, or random normal
//!   factors of either sign, against an f64 product of the exact weights;
//!   the Q4_K tolerance accounts for the cancellation of `d sc q` and
//!   `dmin m`;
//! - the rolling L2 prefetch of the matrix-vector weights: products of
//!   each format, among them the four shapes of the 8B-parameter model in
//!   both K-quant formats, under the launcher's split policy without
//!   prefetch and with leads of 512 bytes, 1 KB and 2 KB, interleaved over
//!   three repeats, each run checked, with the minimum, median and maximum
//!   cycle counts of each lead;
//! - eviction: a weight buffer overwritten by the host is read stale or
//!   fresh before eviction (reported) and must be read fresh after it;
//! - RMS normalisation, with more output lines than the workers of one
//!   shire, in place and over an all-zero input;
//! - SwiGLU, including gates of magnitude 100, where `2^(-g log2 e)`
//!   overflows or underflows, and in place over the gate half;
//! - rotary embedding with the key/value cache append, for each pairing
//!   style and with partial rotation, over a sequence of positions, with
//!   f32 and f16 caches (in f16 also a head dimension of 80, whose value
//!   rows do not fill whole lines); the rotated queries and the caches must
//!   equal the host's bit for bit, and cache positions not yet appended
//!   must remain untouched; the attention operator is then run on the
//!   caches so produced;
//! - attention over the cache, for grouped-query ratios 7:1, 6:1, 4:1, 1:1
//!   and 64:1 (two heads per Minion), `head_dim` 64 and 128, and position
//!   counts that do and do not fill the last block of 16, with the unwritten
//!   cache positions holding NaN; each with the positions divided into
//!   chunks by the launcher's policy and unsplit, and some with chosen
//!   chunks of several blocks, a shorter last chunk, and fewer chunks than
//!   output lines, under the launcher's default prefetch lead; and a subset
//!   of the shapes and divisions with f16 caches, against a reference from
//!   the f16 elements;
//! - the L2 prefetch of the key/value cache in attention: shapes of the
//!   0.5B- and 1.5B-parameter models at short and long contexts, and one of
//!   8 key/value heads, under the launcher's policy without prefetch and
//!   with leads of 512 bytes, 1 KB and 2 KB, issued by the item of the first
//!   head of each group with the values requested during the output, and,
//!   at 512 bytes, with the values requested during the scores, by the item
//!   of the first head and by that of every query head,
//!   interleaved over three repeats, each run checked, with the minimum,
//!   median and maximum cycle counts of each configuration;
//! - an unknown operator code, which the kernel must reject with a nonzero
//!   status.
//!
//! Every output buffer is prefilled with NaN, so an unwritten element fails
//! its check.
//!
//! Run on hardware:
//!   cargo run --release -p et-llm-rs --example decode -- <decode-rs> [n_shires]
//!
//! `n_shires` defaults to the number of consecutive shires present from shire 0.

use std::env;

use et_llm::abi::{
    DECODE_BLOCK, DecodeHeader, Q4_K_BLOCK_BYTES, Q4_K_BLOCK_COLUMNS, Q6_K_BLOCK_BYTES,
    Q8_0_BLOCK_BYTES, Q8_0_BLOCK_COLUMNS, decode_attention_chunks, f16_matrix_bytes,
    key_cache_f16_index, key_cache_index, matvec_splits, matvec_workspace_bytes, q8_0_matrix_bytes,
    value_cache_f16_index, value_cache_index,
};
use et_llm::decode::{
    AttentionPrefetchScope, AttentionSplitPolicy, AttentionValuePrefetch, DecodeAttentionBuffers,
    DecodeLauncher, DeviceMatrix, HeadShape, KvCacheFormat, MatrixFormat, MatvecSplitPolicy,
    RopeAppendBuffers, RopeStyle, decode_attention_chunk_blocks, f16_bits_flushed, f16_round,
    f32_from_f16_bits, is_f16_subnormal, matvec_split_workspace_capacity, pack_f16_matrix,
    pack_q4_k_matrix, pack_q6_k_matrix, pack_q8_0_matrix, q4_k_scale_min, q6_k_block_quant,
    q8_0_block_value, rope_table,
};
use et_soc1::{Device, DeviceRegion, Error, LaunchResult, LoadedKernel, Result};

/// Absolute tolerance of each attention output, as in the `attention`
/// example: every output is a convex combination of values in [-1, 1), and
/// the device error (f32 scores, 1.3 ULP of FEXP.PS, FRCP.PS of the sum) is
/// about 1e-5 relative.
const ATTENTION_TOLERANCE: f64 = 1e-4;

/// Relative tolerance of RMS normalisation. The sum of squares accumulates
/// at most `length / 16 + 8` f32 roundings per lane (1.9e-5 for 4864
/// elements), halved by the square root; the reciprocal square root after
/// one Newton step and the two products add a few units of 2^-24.
const RMS_NORM_RELATIVE_TOLERANCE: f64 = 3e-5;

/// Relative tolerance of SwiGLU, on `|g u|`: FEXP.PS (1.3 ULP, plus the
/// rounding of its argument, up to 8 ULP for |g| = 8), FRCP.PS (1 ULP) and
/// three roundings.
const SWIGLU_RELATIVE_TOLERANCE: f64 = 2e-5;

/// Unit roundoff of f32.
const F32_UNIT_ROUNDOFF: f64 = 1.0 / (1u64 << 24) as f64;

/// Element-wise comparison of one operator's output with its reference.
struct Check {
    name: String,
    compared: usize,
    failures: usize,
    max_error: f64,
}

impl Check {
    fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            compared: 0,
            failures: 0,
            max_error: 0.0,
        }
    }

    fn fail(&mut self, message: impl FnOnce() -> String) {
        if self.failures < 8 {
            eprintln!("  FAIL {}: {}", self.name, message());
        }
        self.failures += 1;
    }

    /// Requires `|reference - device| <= tolerance`; a NaN device value
    /// fails.
    fn near(&mut self, what: impl FnOnce() -> String, reference: f64, device: f32, tolerance: f64) {
        self.compared += 1;
        let error = (reference - f64::from(device)).abs();
        if error <= tolerance {
            self.max_error = self.max_error.max(error);
        } else {
            self.fail(|| format!("{}: reference {reference:.7e}, device {device:e}", what()));
        }
    }

    /// Requires identical bit patterns, or NaN for NaN.
    fn exact(&mut self, what: impl FnOnce() -> String, expected: f32, device: f32) {
        self.compared += 1;
        let same = expected.to_bits() == device.to_bits() || (expected.is_nan() && device.is_nan());
        if !same {
            self.fail(|| format!("{}: expected {expected:e}, device {device:e}", what()));
        }
    }

    /// Requires identical words.
    fn exact_word(&mut self, what: impl FnOnce() -> String, expected: u32, device: u32) {
        self.compared += 1;
        if expected != device {
            self.fail(|| {
                format!(
                    "{}: expected {expected:#010x}, device {device:#010x}",
                    what()
                )
            });
        }
    }

    /// Adds the comparisons of `other`, whose failures it has reported.
    fn absorb(&mut self, other: Self) {
        self.compared += other.compared;
        self.failures += other.failures;
        self.max_error = self.max_error.max(other.max_error);
    }

    /// Prints the outcome with `detail`; returns whether every element
    /// passed.
    fn report(&self, detail: &str) -> bool {
        let outcome = if self.failures == 0 {
            "pass".to_string()
        } else {
            format!("FAIL {}/{}", self.failures, self.compared)
        };
        println!(
            "  {:<44} {outcome}: {detail}, max error {:.2e}",
            self.name, self.max_error
        );
        self.failures == 0
    }
}

/// Xorshift64 generator for reproducible inputs.
struct XorShift(u64);

impl XorShift {
    /// Returns the next 64-bit state.
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Returns the next value in [-1, 1), from the top 24 bits so that every
    /// output is exactly representable as f32.
    fn uniform(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1_u32 << 23) as f32) - 1.0
    }

    fn vector(&mut self, length: usize, range: f32) -> Vec<f32> {
        (0..length).map(|_| self.uniform() * range).collect()
    }
}

/// The test context: device, launcher and clock.
struct Bench<'a> {
    dev: &'a Device,
    launcher: DecodeLauncher<'a, et_soc1::transport::IoctlTransport>,
    clock_mhz: Option<u32>,
}

impl Bench<'_> {
    /// The device cycle count of a launch, with the bytes per cycle of
    /// `bytes` moved in that time and, when the clock is known, the rate in
    /// GB/s.
    fn timing(&self, result: &LaunchResult, bytes: Option<u64>) -> String {
        let cycles = result.timing.execute_dur;
        match bytes.filter(|_| cycles > 0) {
            Some(bytes) => format!("{cycles} cycles{}", self.rates(bytes, cycles)),
            None => format!("{cycles} cycles"),
        }
    }

    /// The bytes per cycle of `bytes` moved in `cycles` and, when the clock
    /// is known, the rate in GB/s, each preceded by a comma; empty when
    /// `cycles` is zero.
    fn rates(&self, bytes: u64, cycles: u64) -> String {
        if cycles == 0 {
            return String::new();
        }
        let per_cycle = bytes as f64 / cycles as f64;
        match self.clock_mhz {
            Some(mhz) => {
                let seconds = cycles as f64 / (f64::from(mhz) * 1e6);
                format!(
                    ", {per_cycle:.1} B/cycle, {:.1} GB/s",
                    bytes as f64 / seconds / 1e9
                )
            }
            None => format!(", {per_cycle:.1} B/cycle"),
        }
    }

    fn nan_buffer(&self, elements: usize) -> Result<et_soc1::DeviceBuffer<f32>> {
        self.dev.upload(&vec![f32::NAN; elements])
    }

    /// An attention workspace for `shape`, evicted before its first use as
    /// `DecodeAttentionBuffers::workspace` requires.
    fn attention_workspace(&self, shape: &HeadShape) -> Result<DeviceRegion> {
        let workspace = self.dev.alloc(shape.attention_workspace_bytes())?;
        self.launcher.evict(workspace.addr, workspace.size)?;
        Ok(workspace)
    }
}

fn main() -> Result<()> {
    let mut arguments = env::args().skip(1);
    let elf_path = arguments
        .next()
        .expect("usage: decode <decode-rs> [n_shires]");
    let elf = std::fs::read(&elf_path).map_err(|e| Error::io("read decode ELF", e))?;

    let dev = Device::open(0)?;
    let kernel = dev.load_kernel(&elf)?;
    let present = dev.topology()?.shire_mask;
    let n_shires = match arguments.next() {
        Some(text) => text.parse().expect("n_shires must be a u32"),
        None => present.trailing_ones().min(63),
    };
    let bench = Bench {
        dev: &dev,
        launcher: DecodeLauncher::new(&dev, &kernel, n_shires)?,
        clock_mhz: dev.properties()?.minion_boot_freq,
    };
    println!("decode-rs on {n_shires} shires");

    let mut outcomes = vec![convert_probe(&bench)?];

    use MatrixFormat::{F16, Q4_K, Q6_K, Q8_0};
    use MatvecSplitPolicy::{Auto, Columns, LastRound, Unsplit};
    for (name, format, rows, cols, addend, policy) in [
        ("matvec 48 x 32", F16, 48, 32, Addend::None, Auto),
        (
            "matvec 1152 x 896, bias",
            F16,
            1152,
            896,
            Addend::Separate,
            Auto,
        ),
        (
            "matvec 896 x 896, residual in place",
            F16,
            896,
            896,
            Addend::InPlace,
            Auto,
        ),
        (
            "matvec 896 x 4864, residual in place",
            F16,
            896,
            4864,
            Addend::InPlace,
            Auto,
        ),
        ("matvec 9728 x 896", F16, 9728, 896, Addend::None, Auto),
        (
            "matvec 17920 x 896, whole groups",
            F16,
            17920,
            896,
            Addend::Separate,
            Auto,
        ),
        (
            "matvec 48 x 80, uneven splits",
            F16,
            48,
            80,
            Addend::Separate,
            Columns(32),
        ),
        (
            "matvec 512 x 1024, 2048 items, in place",
            F16,
            512,
            1024,
            Addend::InPlace,
            Columns(16),
        ),
        ("matvec 48 x 32", Q8_0, 48, 32, Addend::None, Auto),
        (
            "matvec 1152 x 896, bias",
            Q8_0,
            1152,
            896,
            Addend::Separate,
            Auto,
        ),
        (
            "matvec 896 x 896, residual in place",
            Q8_0,
            896,
            896,
            Addend::InPlace,
            Auto,
        ),
        (
            "matvec 896 x 4864, residual in place",
            Q8_0,
            896,
            4864,
            Addend::InPlace,
            Auto,
        ),
        ("matvec 9728 x 896", Q8_0, 9728, 896, Addend::None, Auto),
        (
            "matvec 17920 x 1536, whole groups",
            Q8_0,
            17920,
            1536,
            Addend::Separate,
            Auto,
        ),
        (
            "matvec 48 x 160, uneven splits",
            Q8_0,
            48,
            160,
            Addend::Separate,
            Columns(64),
        ),
        (
            "matvec 1024 x 1024, 2048 items, in place",
            Q8_0,
            1024,
            1024,
            Addend::InPlace,
            Columns(32),
        ),
    ] {
        outcomes.push(matvec_case(
            &bench, name, format, rows, cols, addend, policy,
        )?);
    }
    // K-quant products over the shapes of a 1.5B-parameter model (1536 x
    // 1536, 1536 x 8960, 8960 x 1536) and an 8B-parameter one (4096 x 4096).
    for format in [Q4_K, Q6_K] {
        for (name, rows, cols, addend, policy) in [
            ("matvec 48 x 256", 48, 256, Addend::None, Auto),
            (
                "matvec 1536 x 1536, bias",
                1536,
                1536,
                Addend::Separate,
                Auto,
            ),
            (
                "matvec 1536 x 8960, residual in place",
                1536,
                8960,
                Addend::InPlace,
                Auto,
            ),
            ("matvec 8960 x 1536", 8960, 1536, Addend::None, Auto),
            ("matvec 4096 x 4096", 4096, 4096, Addend::Separate, Auto),
            (
                "matvec 17920 x 1536, whole groups, in place",
                17920,
                1536,
                Addend::InPlace,
                Auto,
            ),
            (
                "matvec 48 x 768, uneven splits",
                48,
                768,
                Addend::Separate,
                Columns(512),
            ),
            (
                "matvec 1024 x 8192, 2048 items, in place",
                1024,
                8192,
                Addend::InPlace,
                Columns(256),
            ),
            (
                "matvec 28672 x 1024, last round in 4 splits, in place",
                28672,
                1024,
                Addend::InPlace,
                LastRound(256),
            ),
        ] {
            outcomes.push(matvec_case(
                &bench, name, format, rows, cols, addend, policy,
            )?);
        }
    }
    // Split-width sweeps of the K-quant products; widths are multiples of
    // 256. The 17920 x 1536 product (the gate/up projection of the
    // 1.5B-parameter model) has more row groups (1120) than 32 shires have
    // workers, so that unsplit it takes two rounds, the second on 96
    // workers; 768 and 512 columns spread its 2240 and 3360 items over
    // three and four rounds of shorter items. The 16384 x 1536 product, of
    // exactly one round of row groups, gives the cost of the 96 groups of
    // the second round. The products of the 8B-parameter model (Llama 3.1
    // 8B: query and output projections 4096 x 4096, key and value 1024 x
    // 4096, gate/up 28672 x 4096, down 4096 x 14336) are swept in both
    // formats, so that the rates of Q4_K and Q6_K are compared shape for
    // shape under each split.
    for format in [Q4_K, Q6_K] {
        for (rows, cols, widths) in [
            (1536, 1536, &[0, 768, 512, 256][..]),
            (1536, 8960, &[0, 4608, 2304, 1280, 768, 512, 256][..]),
            (8960, 1536, &[0, 768, 512, 256][..]),
            (16384, 1536, &[0][..]),
            (17920, 1536, &[0, 768, 512][..]),
            (4096, 4096, &[0, 2048, 1024, 512, 256][..]),
            (1024, 4096, &[0, 2048, 1024, 512, 256][..]),
            (28672, 4096, &[0, 2048, 1024][..]),
            (4096, 14336, &[0, 7168, 3584, 2048, 1024][..]),
        ] {
            for &width in widths {
                let policy = if width == 0 { Unsplit } else { Columns(width) };
                let name = format!("matvec {rows} x {cols} sweep");
                outcomes.push(matvec_case(
                    &bench,
                    &name,
                    format,
                    rows,
                    cols,
                    Addend::InPlace,
                    policy,
                )?);
            }
        }
        // The gate/up projection of the 8B-parameter model with the 768 row
        // groups of its last round in 4 splits of 1024 columns: one whole
        // row group and three quarters per worker.
        outcomes.push(matvec_case(
            &bench,
            "matvec 28672 x 4096 sweep, last round",
            format,
            28672,
            4096,
            Addend::InPlace,
            LastRound(1024),
        )?);
    }
    // Split-width sweeps over the products of a 0.5B-parameter model; the
    // Q8_0 widths are multiples of 32.
    for (format, rows, cols, widths) in [
        (F16, 896, 4864, &[0, 1216, 608, 400, 304, 256, 160][..]),
        (F16, 896, 896, &[0, 224, 128, 64, 32][..]),
        (F16, 1152, 896, &[0, 224, 128, 64][..]),
        (F16, 9728, 896, &[0, 448, 304, 224][..]),
        (
            Q8_0,
            896,
            4864,
            &[0, 1216, 608, 448, 416, 320, 288, 256, 192, 160][..],
        ),
        (Q8_0, 896, 896, &[0, 224, 160, 128, 96, 64, 32][..]),
        (Q8_0, 1152, 896, &[0, 224, 128, 96, 64, 32][..]),
        (Q8_0, 9728, 896, &[0, 448, 320, 224, 160][..]),
    ] {
        for &width in widths {
            let policy = if width == 0 { Unsplit } else { Columns(width) };
            let name = format!("matvec {rows} x {cols} sweep");
            outcomes.push(matvec_case(
                &bench,
                &name,
                format,
                rows,
                cols,
                Addend::InPlace,
                policy,
            )?);
        }
    }
    // The rolling L2 prefetch of the weights at each lead, on the products
    // of the 1.5B-parameter model (Q4_K, and Q6_K for the down and value
    // projections), of the 8B-parameter model in both K-quant formats, and
    // of the 0.5B-parameter model (Q8_0 and f16).
    for (format, rows, cols) in [
        (Q4_K, 1536, 1536),
        (Q4_K, 256, 1536),
        (Q4_K, 8960, 1536),
        (Q4_K, 17920, 1536),
        (Q4_K, 1536, 8960),
        (Q6_K, 1536, 8960),
        (Q6_K, 256, 1536),
        (Q4_K, 4096, 4096),
        (Q6_K, 4096, 4096),
        (Q4_K, 1024, 4096),
        (Q6_K, 1024, 4096),
        (Q4_K, 28672, 4096),
        (Q6_K, 28672, 4096),
        (Q4_K, 4096, 14336),
        (Q6_K, 4096, 14336),
        (Q8_0, 896, 4864),
        (Q8_0, 9728, 896),
        (F16, 9728, 896),
        (F16, 896, 896),
    ] {
        outcomes.push(matvec_prefetch_case(&bench, format, rows, cols)?);
    }
    bench.launcher.set_matvec_split_policy(Auto);
    outcomes.push(evict_case(&bench)?);

    // Single vectors out of place in pairs, cooperative and with every
    // worker reading the whole input, for comparison.
    for (name, length, vectors, range, in_place, cooperative) in [
        ("rms norm 896", 896, 1, 1.0, false, true),
        ("rms norm 896, each worker alone", 896, 1, 1.0, false, false),
        ("rms norm 1536", 1536, 1, 1.0, false, true),
        (
            "rms norm 1536, each worker alone",
            1536,
            1,
            1.0,
            false,
            false,
        ),
        ("rms norm 4864", 4864, 1, 100.0, false, true),
        (
            "rms norm 4864, each worker alone",
            4864,
            1,
            100.0,
            false,
            false,
        ),
        (
            "rms norm 18432 (beyond one line a worker)",
            18432,
            1,
            1.0,
            false,
            true,
        ),
        ("rms norm 4864, in place", 4864, 1, 100.0, true, true),
        ("rms norm 64, zero input", 64, 1, 0.0, false, true),
        (
            "rms norm 64, zero input, each worker alone",
            64,
            1,
            0.0,
            false,
            false,
        ),
        (
            "rms norm 16 heads of 128, in place",
            128,
            16,
            1.0,
            true,
            true,
        ),
        ("rms norm 8 heads of 128", 128, 8, 10.0, false, true),
        ("rms norm 40 vectors of 16", 16, 40, 1.0, false, true),
        (
            "rms norm 2500 vectors of 64, in place",
            64,
            2500,
            1.0,
            true,
            true,
        ),
    ] {
        bench.launcher.set_cooperative_rms_norm(cooperative);
        let outcome = rms_norm_case(&bench, name, length, vectors, range, in_place);
        bench.launcher.set_cooperative_rms_norm(true);
        outcomes.push(outcome?);
    }

    for (name, length, in_place) in [
        ("swiglu 4864", 4864, false),
        ("swiglu 4864, in place", 4864, true),
        ("swiglu 16", 16, false),
    ] {
        outcomes.push(swiglu_case(&bench, name, length, in_place)?);
    }

    for case in [
        RopeCase {
            name: "rope halves 14:2 d 64",
            shape: HeadShape {
                query_heads: 14,
                kv_heads: 2,
                head_dim: 64,
                context: 64,
                cache_format: KvCacheFormat::F32,
            },
            style: RopeStyle::Halves,
            rotated_dimensions: 64,
            positions: 37,
        },
        RopeCase {
            name: "rope interleaved 8:4 d 128, 32 rotated",
            shape: HeadShape {
                query_heads: 8,
                kv_heads: 4,
                head_dim: 128,
                context: 32,
                cache_format: KvCacheFormat::F32,
            },
            style: RopeStyle::Interleaved,
            rotated_dimensions: 32,
            positions: 32,
        },
        RopeCase {
            name: "rope halves 14:2 d 64, f16",
            shape: HeadShape {
                query_heads: 14,
                kv_heads: 2,
                head_dim: 64,
                context: 64,
                cache_format: KvCacheFormat::F16,
            },
            style: RopeStyle::Halves,
            rotated_dimensions: 64,
            positions: 37,
        },
        RopeCase {
            name: "rope interleaved 8:4 d 128, 32 rotated, f16",
            shape: HeadShape {
                query_heads: 8,
                kv_heads: 4,
                head_dim: 128,
                context: 32,
                cache_format: KvCacheFormat::F16,
            },
            style: RopeStyle::Interleaved,
            rotated_dimensions: 32,
            positions: 32,
        },
        RopeCase {
            name: "rope halves 8:2 d 80, 48 rotated, f16",
            shape: HeadShape {
                query_heads: 8,
                kv_heads: 2,
                head_dim: 80,
                context: 32,
                cache_format: KvCacheFormat::F16,
            },
            style: RopeStyle::Halves,
            rotated_dimensions: 48,
            positions: 21,
        },
    ] {
        outcomes.extend(rope_case(&bench, &case)?);
    }

    // Each shape with the positions divided by the launcher's policy and
    // unsplit, then chosen divisions: chunks of several blocks, a shorter
    // last chunk, and output lines combined by fewer chunks than there are.
    {
        use AttentionSplitPolicy::{Auto, ChunkBlocks, Unsplit};
        let mut attention_cases = Vec::new();
        for (name, query_heads, kv_heads, head_dim, context, positions) in [
            ("14:2 d 64, 1 position", 14, 2, 64, 64, 1),
            ("14:2 d 64, 37 positions", 14, 2, 64, 64, 37),
            ("32:8 d 128, 16 positions", 32, 8, 128, 128, 16),
            ("32:8 d 128, 100 positions", 32, 8, 128, 128, 100),
            ("16:16 d 64, 64 positions", 16, 16, 64, 64, 64),
            ("64:1 d 64, 33 positions", 64, 1, 64, 64, 33),
            ("14:2 d 64, 1000 of 1024", 14, 2, 64, 1024, 1000),
            ("12:2 d 128, 32 of 1024", 12, 2, 128, 1024, 32),
            ("12:2 d 128, 1000 of 1024", 12, 2, 128, 1024, 1000),
        ] {
            for policy in [Auto, Unsplit] {
                attention_cases.push((
                    name,
                    query_heads,
                    kv_heads,
                    head_dim,
                    context,
                    positions,
                    policy,
                    KvCacheFormat::F32,
                ));
            }
        }
        attention_cases.extend([
            (
                "32:8 d 128, 100 positions",
                32,
                8,
                128,
                128,
                100,
                ChunkBlocks(3),
                KvCacheFormat::F32,
            ),
            (
                "14:2 d 64, 1000 of 1024",
                14,
                2,
                64,
                1024,
                1000,
                ChunkBlocks(2),
                KvCacheFormat::F32,
            ),
            (
                "14:2 d 64, 1000 of 1024",
                14,
                2,
                64,
                1024,
                1000,
                ChunkBlocks(4),
                KvCacheFormat::F32,
            ),
            (
                "12:2 d 128, 1000 of 1024",
                12,
                2,
                128,
                1024,
                1000,
                ChunkBlocks(2),
                KvCacheFormat::F32,
            ),
        ]);
        // f16 caches: shapes with a partial last block, two heads per
        // Minion, a long context, and chosen chunks.
        for (name, query_heads, kv_heads, head_dim, context, positions) in [
            ("14:2 d 64, 37 positions", 14, 2, 64, 64, 37),
            ("32:8 d 128, 100 positions", 32, 8, 128, 128, 100),
            ("64:1 d 64, 33 positions", 64, 1, 64, 64, 33),
            ("12:2 d 128, 1000 of 1024", 12, 2, 128, 1024, 1000),
        ] {
            for policy in [Auto, Unsplit] {
                attention_cases.push((
                    name,
                    query_heads,
                    kv_heads,
                    head_dim,
                    context,
                    positions,
                    policy,
                    KvCacheFormat::F16,
                ));
            }
        }
        attention_cases.push((
            "32:8 d 128, 100 positions",
            32,
            8,
            128,
            128,
            100,
            ChunkBlocks(3),
            KvCacheFormat::F16,
        ));
        for (name, query_heads, kv_heads, head_dim, context, positions, policy, cache_format) in
            attention_cases
        {
            let shape = HeadShape {
                query_heads,
                kv_heads,
                head_dim,
                context,
                cache_format,
            };
            let name = match cache_format {
                KvCacheFormat::F32 => name.to_owned(),
                KvCacheFormat::F16 => format!("{name}, f16"),
                other => format!("{name}, {other:?}"),
            };
            let label = match policy {
                Auto => {
                    let chunk_blocks =
                        decode_attention_chunk_blocks(query_heads, kv_heads, positions, n_shires);
                    let chunks = decode_attention_chunks(positions, chunk_blocks);
                    format!("attention {name}, {chunks} chunks")
                }
                Unsplit => format!("attention {name}, unsplit"),
                ChunkBlocks(chunk_blocks) => {
                    let chunks = decode_attention_chunks(positions, chunk_blocks);
                    format!("attention {name}, {chunks} x {chunk_blocks} blocks")
                }
                other => format!("attention {name}, {other:?}"),
            };
            bench.launcher.set_attention_split_policy(policy);
            outcomes.push(attention_case(&bench, &label, &shape, positions)?);
        }

        // The L2 prefetch of the caches at each lead, under the launcher's
        // policy: the shapes of the 1.5B-parameter model (12:2, d 128) and
        // the 0.5B-parameter model (14:2, d 64) at a short and a long
        // context, and those of 8 key/value heads, among them the 8B-parameter
        // model (32:8, d 128) at a long context; the long contexts also with
        // f16 caches.
        use KvCacheFormat::{F16, F32};
        for (name, query_heads, kv_heads, head_dim, context, positions, cache_format) in [
            ("12:2 d 128, 32 of 1024", 12, 2, 128, 1024, 32, F32),
            ("12:2 d 128, 1000 of 1024", 12, 2, 128, 1024, 1000, F32),
            ("12:2 d 128, 1000 of 1024, f16", 12, 2, 128, 1024, 1000, F16),
            ("14:2 d 64, 37 of 1024", 14, 2, 64, 1024, 37, F32),
            ("14:2 d 64, 1000 of 1024", 14, 2, 64, 1024, 1000, F32),
            ("14:2 d 64, 1000 of 1024, f16", 14, 2, 64, 1024, 1000, F16),
            ("32:8 d 128, 100 of 128", 32, 8, 128, 128, 100, F32),
            ("32:8 d 128, 4000 of 4096", 32, 8, 128, 4096, 4000, F32),
            ("32:8 d 128, 4000 of 4096, f16", 32, 8, 128, 4096, 4000, F16),
        ] {
            let shape = HeadShape {
                query_heads,
                kv_heads,
                head_dim,
                context,
                cache_format,
            };
            outcomes.push(attention_prefetch_case(&bench, name, &shape, positions)?);
        }
        bench.launcher.set_attention_split_policy(Auto);
    }

    outcomes.push(unknown_operator_case(&bench, &kernel, n_shires));

    let failed = outcomes.iter().filter(|&&passed| !passed).count();
    if failed == 0 {
        println!("All operators within tolerance.");
        Ok(())
    } else {
        Err(Error::Protocol(format!(
            "decode: {failed} of {} checks failed",
            outcomes.len()
        )))
    }
}

// ---------------------------------------------------------------------------
// f16 conversion probe
// ---------------------------------------------------------------------------

/// Converts all 65536 f16 patterns. Word `i` holds pattern `i` in its low
/// half and `i ^ 0x5a5a` in its high half, so that every pattern occurs in
/// each half and the halves of a word differ.
fn convert_probe(bench: &Bench) -> Result<bool> {
    const WORDS: u32 = 1 << 16;
    let words: Vec<u32> = (0..WORDS).map(|i| i | ((i ^ 0x5a5a) << 16)).collect();
    let input = bench.dev.upload(&words)?;
    let direct = bench.nan_buffer(WORDS as usize)?;
    let low = bench.nan_buffer(WORDS as usize)?;
    let high = bench.nan_buffer(WORDS as usize)?;
    let result =
        bench
            .launcher
            .convert_f16(input.addr(), direct.addr(), low.addr(), high.addr(), WORDS)?;
    let direct = bench.dev.download(&direct)?;
    let low = bench.dev.download(&low)?;
    let high = bench.dev.download(&high)?;

    let mut check = Check::new("convert f16, every pattern");
    let (mut subnormals_exact, mut subnormals_flushed) = (0_usize, 0_usize);
    let (mut direct_low, mut direct_high) = (0_usize, 0_usize);
    let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
    for (index, &word) in words.iter().enumerate() {
        for (half_name, bits, device) in [
            ("low", word as u16, low[index]),
            ("high", (word >> 16) as u16, high[index]),
        ] {
            let expected = f32_from_f16_bits(bits);
            if is_f16_subnormal(bits) {
                let zero = if bits & 0x8000 == 0 { 0.0 } else { -0.0_f32 };
                if device.to_bits() == expected.to_bits() {
                    subnormals_exact += 1;
                    check.compared += 1;
                } else if device.to_bits() == f32::to_bits(zero) {
                    subnormals_flushed += 1;
                    check.compared += 1;
                } else {
                    check.exact(
                        || format!("{half_name} half of {word:#010x}"),
                        expected,
                        device,
                    );
                }
            } else {
                check.exact(
                    || format!("{half_name} half of {word:#010x}"),
                    expected,
                    device,
                );
            }
        }
        // The direct conversion against the device's own conversions of
        // each half; a word whose halves convert alike tells nothing.
        let (from_low, from_high) = (low[index], high[index]);
        if same(from_low, from_high) {
            continue;
        }
        if same(direct[index], from_low) {
            direct_low += 1;
        } else if same(direct[index], from_high) {
            direct_high += 1;
        } else {
            check.fail(|| {
                format!(
                    "direct conversion of {word:#010x} is {:e}, neither half ({from_low:e}, \
                     {from_high:e})",
                    direct[index]
                )
            });
        }
    }
    let half_read = match (direct_low, direct_high) {
        (_, 0) => "the low half",
        (0, _) => "the high half",
        _ => "either half",
    };
    let subnormals = match (subnormals_exact, subnormals_flushed) {
        (_, 0) => "converted exactly",
        (0, _) => "flushed to zero",
        _ => "partly flushed",
    };
    Ok(check.report(&format!(
        "FCVT.PS.F16 reads {half_read} ({direct_low} low, {direct_high} high), subnormals \
         {subnormals}; {}",
        bench.timing(&result, None)
    )))
}

// ---------------------------------------------------------------------------
// Matrix-vector product and eviction
// ---------------------------------------------------------------------------

/// The addend of a matrix-vector case.
#[derive(Clone, Copy)]
enum Addend {
    None,
    /// A separate vector, as for a bias.
    Separate,
    /// The output vector itself, as for a residual connection.
    InPlace,
}

/// `W x + a` in f64 from the f16-rounded weights, and the tolerance of each
/// row: `(cols / 4 + 4) u` times the sum of the magnitudes of its terms, a
/// bound on the error of the device's four interleaved f32 accumulations.
fn matvec_reference(
    rounded_weights: &[f32],
    input: &[f32],
    addend: Option<&[f32]>,
) -> Vec<(f64, f64)> {
    let weights: Vec<f64> = rounded_weights.iter().map(|&w| f64::from(w)).collect();
    let magnitudes: Vec<f64> = weights.iter().map(|w| w.abs()).collect();
    weighted_reference(
        &weights,
        &magnitudes,
        input,
        addend,
        dense_bound(input.len()),
    )
}

/// `(cols / 4 + 4) u`: the relative error bound of the f16 and Q8_0
/// products' four interleaved f32 accumulations over `cols` columns.
fn dense_bound(cols: usize) -> f64 {
    (cols / 4 + 4) as f64 * F32_UNIT_ROUNDOFF
}

/// `W x + a` in f64 from the exact weights, and the tolerance of each row:
/// `bound` times the sum over its terms of `magnitudes |x|` (and `|a|`).
fn weighted_reference(
    weights: &[f64],
    magnitudes: &[f64],
    input: &[f32],
    addend: Option<&[f32]>,
    bound: f64,
) -> Vec<(f64, f64)> {
    let cols = input.len();
    weights
        .chunks_exact(cols)
        .zip(magnitudes.chunks_exact(cols))
        .enumerate()
        .map(|(row, (weights, magnitudes))| {
            let (mut sum, mut magnitude) = (0.0_f64, 0.0_f64);
            for ((&weight, &weight_magnitude), &value) in weights.iter().zip(magnitudes).zip(input)
            {
                sum += weight * f64::from(value);
                magnitude += weight_magnitude * f64::from(value).abs();
            }
            if let Some(addend) = addend {
                sum += f64::from(addend[row]);
                magnitude += f64::from(addend[row]).abs();
            }
            (sum, bound * magnitude + f64::MIN_POSITIVE)
        })
        .collect()
}

/// A row-major `rows x cols` GGUF Q8_0 tensor and the f32 value of each of
/// its elements (exact: an f16 scale times a signed byte).
///
/// The scales of a row are chosen by its index modulo 4: every scale
/// subnormal (0 included), so that a scale flushed by FCVT.PS.F16 fails the
/// row; one the largest that [`pack_q8_0_matrix`] admits (`2^6 - 2^-4`)
/// with the other scales normal; and the others normal and random, of
/// either sign, between `2^-14` and `2^-7`. Quantised values cover the
/// whole signed byte range.
fn q8_0_tensor(generator: &mut XorShift, rows: u32, cols: u32) -> (Vec<u8>, Vec<f32>) {
    const LARGEST_ADMITTED_SCALE: u16 = 0x53ff;
    let blocks_per_row = cols / Q8_0_BLOCK_COLUMNS;
    let mut tensor = Vec::with_capacity(q8_0_matrix_bytes(rows, cols) as usize);
    let mut values = Vec::with_capacity((rows * cols) as usize);
    for row in 0..rows {
        for block in 0..blocks_per_row {
            let random = generator.next();
            let sign = ((random >> 63) as u16) << 15;
            let scale = match row % 4 {
                0 => sign | (random as u16 & 0x03ff),
                1 if block == 0 => LARGEST_ADMITTED_SCALE,
                // Biased exponent 1..=8: magnitudes in [2^-14, 2^-6).
                _ => sign | ((1 + (random >> 10) as u16 % 8) << 10) | (random as u16 & 0x03ff),
            };
            let mut block_bytes = [0_u8; Q8_0_BLOCK_BYTES as usize];
            block_bytes[..2].copy_from_slice(&scale.to_le_bytes());
            for quant in &mut block_bytes[2..] {
                *quant = (generator.next() >> 56) as u8;
            }
            values.extend(
                (0..Q8_0_BLOCK_COLUMNS as usize).map(|i| q8_0_block_value(&block_bytes, i)),
            );
            tensor.extend_from_slice(&block_bytes);
        }
    }
    (tensor, values)
}

/// A row-major `rows x cols` GGUF Q4_K or Q6_K tensor of random quantised
/// values, scales and minima, with the exact f64 value of each element and
/// the magnitude that bounds the device's rounding of its terms: for Q4_K,
/// whose two terms are accumulated separately, `|d sc q| + |dmin m|`; for
/// Q6_K, the magnitude of the weight.
///
/// The factors `d` and `dmin` of a row are chosen by its index modulo 4, as
/// the scales of [`q8_0_tensor`]: every factor subnormal; the largest that
/// the packing admits (`2^6 - 2^-4`) in the first super-block; random,
/// normal and of either sign, between `2^-14` and `2^-6`.
fn k_quant_tensor(
    generator: &mut XorShift,
    format: MatrixFormat,
    rows: u32,
    cols: u32,
) -> (Vec<u8>, Vec<f64>, Vec<f64>) {
    const LARGEST_ADMITTED_FACTOR: u16 = 0x53ff;
    let block_bytes = match format {
        MatrixFormat::Q4_K => Q4_K_BLOCK_BYTES as usize,
        MatrixFormat::Q6_K => Q6_K_BLOCK_BYTES as usize,
        other => unreachable!("k_quant_tensor generates no {other:?} weights"),
    };
    let blocks_per_row = cols / Q4_K_BLOCK_COLUMNS;
    let elements = (rows * cols) as usize;
    let mut tensor = Vec::with_capacity(format.matrix_bytes(rows, cols) as usize);
    let (mut weights, mut magnitudes) =
        (Vec::with_capacity(elements), Vec::with_capacity(elements));
    for row in 0..rows {
        for block_index in 0..blocks_per_row {
            let mut factor = || {
                let random = generator.next();
                let sign = ((random >> 63) as u16) << 15;
                match row % 4 {
                    0 => sign | (random as u16 & 0x03ff),
                    1 if block_index == 0 => LARGEST_ADMITTED_FACTOR,
                    _ => sign | ((1 + (random >> 10) as u16 % 8) << 10) | (random as u16 & 0x03ff),
                }
            };
            let (d, dmin) = (factor(), factor());
            let mut block: Vec<u8> = (0..block_bytes)
                .map(|_| (generator.next() >> 56) as u8)
                .collect();
            if format == MatrixFormat::Q4_K {
                block[..2].copy_from_slice(&d.to_le_bytes());
                block[2..4].copy_from_slice(&dmin.to_le_bytes());
                let d = f64::from(f32_from_f16_bits(d));
                let dmin = f64::from(f32_from_f16_bits(dmin));
                for index in 0..Q4_K_BLOCK_COLUMNS as usize {
                    let (scale, minimum) = q4_k_scale_min(&block[4..16], index / 32);
                    let byte = block[16 + 32 * (index / 64) + index % 32];
                    let quant = if index % 64 >= 32 {
                        byte >> 4
                    } else {
                        byte & 0xf
                    };
                    let product = d * f64::from(scale) * f64::from(quant);
                    let offset = dmin * f64::from(minimum);
                    weights.push(product - offset);
                    magnitudes.push(product.abs() + offset.abs());
                }
            } else {
                block[208..210].copy_from_slice(&d.to_le_bytes());
                let block_array: &[u8; Q6_K_BLOCK_BYTES as usize] = block
                    .as_slice()
                    .try_into()
                    .expect("Q6_K super-block length");
                let d = f64::from(f32_from_f16_bits(d));
                for index in 0..Q4_K_BLOCK_COLUMNS as usize {
                    let scale = f64::from(block[192 + index / 16] as i8);
                    let quant = f64::from(i32::from(q6_k_block_quant(block_array, index)) - 32);
                    let weight = d * scale * quant;
                    weights.push(weight);
                    magnitudes.push(weight.abs());
                }
            }
            tensor.extend_from_slice(&block);
        }
    }
    (tensor, weights, magnitudes)
}

/// The device weights of a `rows x cols` matrix in `format`, with the
/// exact weights, their magnitudes, the relative error bound of the
/// device product, an input and an addend; reproducible for the shape.
struct MatvecOperands {
    packed: u64,
    exact_weights: Vec<f64>,
    magnitudes: Vec<f64>,
    bound: f64,
    input_host: Vec<f32>,
    addend_host: Vec<f32>,
}

/// Generates and uploads the [`MatvecOperands`] of a `rows x cols` matrix
/// in `format`: the f16-rounded values, or the values of the GGUF tensor
/// given by [`q8_0_tensor`] or [`k_quant_tensor`].
fn matvec_operands(
    bench: &Bench,
    format: MatrixFormat,
    rows: u32,
    cols: u32,
) -> Result<MatvecOperands> {
    let (row_count, col_count) = (rows as usize, cols as usize);
    let mut generator = XorShift(0x9E37_79B9_7F4A_7C15 ^ u64::from(rows * cols));
    let widened = |weights: Vec<f32>| -> (Vec<f64>, Vec<f64>) {
        let exact: Vec<f64> = weights.into_iter().map(f64::from).collect();
        let magnitudes = exact.iter().map(|w| w.abs()).collect();
        (exact, magnitudes)
    };
    // The accumulation chains of the K-quant products: within a sub-block
    // or scale group, across the groups of a super-block, then across the
    // super-blocks; those of the f16 and Q8_0 products as for
    // `matvec_reference`.
    let (packed, (exact_weights, magnitudes), bound) = match format {
        MatrixFormat::F16 => {
            let weights = generator.vector(row_count * col_count, 0.5);
            let packed = bench.dev.upload(&pack_f16_matrix(rows, cols, &weights)?)?;
            let rounded: Vec<f32> = weights.iter().map(|&w| f16_round(w)).collect();
            (packed.addr(), widened(rounded), dense_bound(col_count))
        }
        MatrixFormat::Q8_0 => {
            let (tensor, values) = q8_0_tensor(&mut generator, rows, cols);
            let packed = bench.dev.upload(&pack_q8_0_matrix(rows, cols, &tensor)?)?;
            (packed.addr(), widened(values), dense_bound(col_count))
        }
        MatrixFormat::Q4_K | MatrixFormat::Q6_K => {
            let (tensor, weights, magnitudes) = k_quant_tensor(&mut generator, format, rows, cols);
            let packed = if format == MatrixFormat::Q4_K {
                pack_q4_k_matrix(rows, cols, &tensor)?
            } else {
                pack_q6_k_matrix(rows, cols, &tensor)?
            };
            let packed = bench.dev.upload(&packed)?;
            let bound = (col_count / Q4_K_BLOCK_COLUMNS as usize + 64) as f64 * F32_UNIT_ROUNDOFF;
            (packed.addr(), (weights, magnitudes), bound)
        }
        other => unreachable!("matvec_operands generates no {other:?} weights"),
    };
    let input_host = generator.vector(col_count, 1.0);
    let addend_host = generator.vector(row_count, 1.0);
    Ok(MatvecOperands {
        packed,
        exact_weights,
        magnitudes,
        bound,
        input_host,
        addend_host,
    })
}

/// A matrix-vector product with weights in `format`, against an f64
/// reference from the exact weights: the f16-rounded values, or the values
/// of the GGUF tensor given by [`q8_0_tensor`] or [`k_quant_tensor`].
fn matvec_case(
    bench: &Bench,
    name: &str,
    format: MatrixFormat,
    rows: u32,
    cols: u32,
    addend: Addend,
    policy: MatvecSplitPolicy,
) -> Result<bool> {
    let name = match format {
        MatrixFormat::F16 => name.to_string(),
        other => format!("{name} {other:?}"),
    };
    let name = name.as_str();
    bench.launcher.set_matvec_split_policy(policy);
    let split_columns = bench.launcher.matvec_split_columns(format, rows, cols);
    let splits = matvec_splits(cols, split_columns);
    let whole_groups = bench.launcher.matvec_whole_groups(rows, cols);
    let split_groups = rows / 16 - whole_groups;
    let split = match (splits, whole_groups) {
        (1, _) => "unsplit".to_string(),
        (_, 0) => format!("{splits} splits of {split_columns}"),
        _ => format!("{whole_groups} whole + {split_groups} x {splits} splits of {split_columns}"),
    };
    let capacity = matvec_split_workspace_capacity(bench.launcher.n_shires());
    if splits > 1 && matvec_workspace_bytes(16 * split_groups, splits) > capacity {
        println!("SKIP {name}: {split} needs more than the {capacity}-byte workspace");
        return Ok(true);
    }
    let row_count = rows as usize;
    let MatvecOperands {
        packed,
        exact_weights,
        magnitudes,
        bound,
        input_host,
        addend_host,
    } = matvec_operands(bench, format, rows, cols)?;
    let matrix_bytes = format.matrix_bytes(rows, cols);

    bench.launcher.evict(packed, matrix_bytes)?;
    let input = bench.dev.upload(&input_host)?;
    let (output, addend_address) = match addend {
        Addend::None => (bench.nan_buffer(row_count)?, None),
        Addend::Separate => (
            bench.nan_buffer(row_count)?,
            Some(bench.dev.upload(&addend_host)?.addr()),
        ),
        Addend::InPlace => {
            let output = bench.dev.upload(&addend_host)?;
            (output, Some(output.addr()))
        }
    };
    let result = bench.launcher.matvec(
        DeviceMatrix {
            address: packed,
            format,
        },
        input.addr(),
        addend_address,
        output.addr(),
        rows,
        cols,
    )?;
    let device = bench.dev.download(&output)?;

    let reference = weighted_reference(
        &exact_weights,
        &magnitudes,
        &input_host,
        addend_address.map(|_| addend_host.as_slice()),
        bound,
    );
    let mut check = Check::new(name);
    for (row, (&(expected, tolerance), &value)) in reference.iter().zip(&device).enumerate() {
        check.near(|| format!("row {row}"), expected, value, tolerance);
    }
    Ok(check.report(&format!(
        "{split}, {}",
        bench.timing(&result, Some(matrix_bytes))
    )))
}

/// Leads, in bytes, of the rolling L2 prefetch compared by
/// [`matvec_prefetch_case`]; zero disables the prefetch.
const PREFETCH_LEADS: [u32; 4] = [0, 512, 1024, 2048];

/// Runs of each lead in [`matvec_prefetch_case`]. The leads alternate
/// within each repeat, so that a drift of the clock between runs affects
/// every lead alike.
const PREFETCH_REPEATS: usize = 3;

/// The product of [`matvec_case`] under the launcher's split policy with
/// each of [`PREFETCH_LEADS`], [`PREFETCH_REPEATS`] times, the weights
/// evicted and the output refilled with NaN before every run; each run is
/// checked, and the minimum, median and maximum cycle counts of each lead
/// are reported with the median relative to that without prefetch.
fn matvec_prefetch_case(bench: &Bench, format: MatrixFormat, rows: u32, cols: u32) -> Result<bool> {
    let name = match format {
        MatrixFormat::F16 => format!("matvec {rows} x {cols} prefetch"),
        other => format!("matvec {rows} x {cols} {other:?} prefetch"),
    };
    bench
        .launcher
        .set_matvec_split_policy(MatvecSplitPolicy::Auto);
    let row_count = rows as usize;
    let MatvecOperands {
        packed,
        exact_weights,
        magnitudes,
        bound,
        input_host,
        addend_host,
    } = matvec_operands(bench, format, rows, cols)?;
    let matrix_bytes = format.matrix_bytes(rows, cols);
    let input = bench.dev.upload(&input_host)?;
    let addend = bench.dev.upload(&addend_host)?;
    let output = bench.nan_buffer(row_count)?;
    let unwritten = vec![f32::NAN; row_count];
    let reference = weighted_reference(
        &exact_weights,
        &magnitudes,
        &input_host,
        Some(addend_host.as_slice()),
        bound,
    );

    let mut check = Check::new(&name);
    let mut cycles = vec![Vec::with_capacity(PREFETCH_REPEATS); PREFETCH_LEADS.len()];
    for _ in 0..PREFETCH_REPEATS {
        for (runs, &lead) in cycles.iter_mut().zip(&PREFETCH_LEADS) {
            bench.dev.write_buffer(&output, &unwritten)?;
            bench.launcher.evict(packed, matrix_bytes)?;
            bench.launcher.set_matvec_prefetch_lead_bytes(lead);
            let result = bench.launcher.matvec(
                DeviceMatrix {
                    address: packed,
                    format,
                },
                input.addr(),
                Some(addend.addr()),
                output.addr(),
                rows,
                cols,
            );
            bench.launcher.set_matvec_prefetch_lead_bytes(0);
            let result = result?;
            let device = bench.dev.download(&output)?;
            for (row, (&(expected, tolerance), &value)) in reference.iter().zip(&device).enumerate()
            {
                check.near(
                    || format!("lead {lead}, row {row}"),
                    expected,
                    value,
                    tolerance,
                );
            }
            runs.push(result.timing.execute_dur);
        }
    }

    let passed = check.report(&format!(
        "{} leads x {PREFETCH_REPEATS} runs",
        PREFETCH_LEADS.len()
    ));
    let medians: Vec<u64> = cycles
        .iter_mut()
        .map(|runs| {
            runs.sort_unstable();
            runs[runs.len() / 2]
        })
        .collect();
    for ((runs, &median), &lead) in cycles.iter().zip(&medians).zip(&PREFETCH_LEADS) {
        let rate = bench.rates(matrix_bytes, median);
        println!(
            "    lead {lead:>5}: median {median} cycles{rate}, {:.3} of lead 0 (min {}, max {})",
            median as f64 / medians[0].max(1) as f64,
            runs[0],
            runs[runs.len() - 1],
        );
    }
    Ok(passed)
}

/// A weight buffer is read, overwritten by the host and read again before
/// and after eviction. The read before eviction is reported, not checked:
/// whether it is stale depends on where the earlier read left the lines.
fn evict_case(bench: &Bench) -> Result<bool> {
    let (rows, cols) = (64_u32, 64_u32);
    let mut generator = XorShift(0x0123_4567_89AB_CDEF);
    let first = generator.vector((rows * cols) as usize, 0.5);
    let second = generator.vector((rows * cols) as usize, 0.5);
    let input_host = generator.vector(cols as usize, 1.0);
    let packed_first = pack_f16_matrix(rows, cols, &first)?;
    let packed_second = pack_f16_matrix(rows, cols, &second)?;
    let reference = |weights: &[f32]| {
        let rounded: Vec<f32> = weights.iter().map(|&w| f16_round(w)).collect();
        matvec_reference(&rounded, &input_host, None)
    };
    let (reference_first, reference_second) = (reference(&first), reference(&second));

    let weights = bench.dev.upload(&packed_first)?;
    let bytes = f16_matrix_bytes(rows, cols);
    let input = bench.dev.upload(&input_host)?;
    let output = bench.nan_buffer(rows as usize)?;
    let product = || -> Result<Vec<f32>> {
        bench.launcher.matvec_f16(
            weights.addr(),
            input.addr(),
            None,
            output.addr(),
            rows,
            cols,
        )?;
        bench.dev.download(&output)
    };
    let matches = |device: &[f32], reference: &[(f64, f64)]| {
        device
            .iter()
            .zip(reference)
            .filter(|&(&value, &(expected, tolerance))| {
                (f64::from(value) - expected).abs() <= tolerance
            })
            .count()
    };

    let mut check = Check::new("evict after host overwrite");
    bench.launcher.evict(weights.addr(), bytes)?;
    let before = product()?;
    for (row, (&(expected, tolerance), &value)) in reference_first.iter().zip(&before).enumerate() {
        check.near(
            || format!("first weights, row {row}"),
            expected,
            value,
            tolerance,
        );
    }
    bench.dev.write_buffer(&weights, &packed_second)?;
    let unevicted = product()?;
    let stale_rows = matches(&unevicted, &reference_first);
    let fresh_rows = matches(&unevicted, &reference_second);
    bench.launcher.evict(weights.addr(), bytes)?;
    let after = product()?;
    for (row, (&(expected, tolerance), &value)) in reference_second.iter().zip(&after).enumerate() {
        check.near(
            || format!("second weights, row {row}"),
            expected,
            value,
            tolerance,
        );
    }
    Ok(check.report(&format!(
        "without eviction {stale_rows} of {rows} rows stale, {fresh_rows} fresh"
    )))
}

// ---------------------------------------------------------------------------
// RMS normalisation and SwiGLU
// ---------------------------------------------------------------------------

/// `vectors` vectors of `length` elements normalised with one weight
/// vector; the elements of vector `v` lie within `range (v + 1)`, so that
/// each vector has its own factor.
fn rms_norm_case(
    bench: &Bench,
    name: &str,
    length: u32,
    vectors: u32,
    range: f32,
    in_place: bool,
) -> Result<bool> {
    let elements = length as usize;
    let epsilon = 1e-6_f32;
    let mut generator =
        XorShift(0xD1B5_4A32_D192_ED03 ^ u64::from(length) ^ (u64::from(vectors) << 32));
    let input_host: Vec<f32> = (0..vectors)
        .flat_map(|vector| generator.vector(elements, range * (vector + 1) as f32))
        .collect();
    let weight_host: Vec<f32> = generator
        .vector(elements, 0.5)
        .into_iter()
        .map(|w| w + 1.0)
        .collect();

    let input = bench.dev.upload(&input_host)?;
    let weight = bench.dev.upload(&weight_host)?;
    let output = if in_place {
        input
    } else {
        bench.nan_buffer(input_host.len())?
    };
    let result = bench.launcher.rms_norm_vectors(
        input.addr(),
        weight.addr(),
        output.addr(),
        length,
        vectors,
        epsilon,
    )?;
    let device = bench.dev.download(&output)?;

    let mut check = Check::new(name);
    for (vector, (inputs, values)) in input_host
        .chunks_exact(elements)
        .zip(device.chunks_exact(elements))
        .enumerate()
    {
        let mean_square = inputs
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            / elements as f64;
        let scale = 1.0 / (mean_square + f64::from(epsilon)).sqrt();
        for (index, ((&x, &w), &value)) in inputs.iter().zip(&weight_host).zip(values).enumerate() {
            let expected = f64::from(x) * scale * f64::from(w);
            let tolerance = RMS_NORM_RELATIVE_TOLERANCE * expected.abs();
            check.near(
                || format!("vector {vector}, element {index}"),
                expected,
                value,
                tolerance,
            );
        }
    }
    Ok(check.report(&bench.timing(&result, None)))
}

fn swiglu_case(bench: &Bench, name: &str, length: u32, in_place: bool) -> Result<bool> {
    let elements = length as usize;
    let mut generator = XorShift(0x94D0_49BB_1331_11EB ^ u64::from(length) ^ u64::from(in_place));
    let mut gate_up_host = generator.vector(2 * elements, 8.0);
    // Gates of magnitude 100, where 2^(-g log2 e) overflows (g < 0) or
    // underflows (g > 0).
    gate_up_host[0] = -100.0;
    gate_up_host[1] = 100.0;

    let gate_up = bench.dev.upload(&gate_up_host)?;
    let output = if in_place {
        gate_up
    } else {
        bench.nan_buffer(elements)?
    };
    let result = bench
        .launcher
        .swiglu(gate_up.addr(), output.addr(), length)?;
    let device = bench.dev.download(&output)?;

    let mut check = Check::new(name);
    let (gates, ups) = gate_up_host.split_at(elements);
    for (index, ((&gate, &up), &value)) in gates.iter().zip(ups).zip(&device).enumerate() {
        let (g, u) = (f64::from(gate), f64::from(up));
        let expected = g / (1.0 + (-g).exp()) * u;
        let tolerance = SWIGLU_RELATIVE_TOLERANCE * (g * u).abs() + 1e-30;
        check.near(
            || format!("element {index} (gate {gate})"),
            expected,
            value,
            tolerance,
        );
    }
    Ok(check.report(&bench.timing(&result, None)))
}

// ---------------------------------------------------------------------------
// Rotary embedding, cache append and attention
// ---------------------------------------------------------------------------

/// The key cache or the value cache.
#[derive(Clone, Copy)]
enum Cache {
    Key,
    Value,
}

/// The cache `logical`, held by the host in the f32 layout
/// ([`key_cache_index`], [`value_cache_index`]), as the device stores it in
/// the format of `shape`: the f32 bit patterns, or in f16 the elements
/// rounded by [`f16_bits_flushed`] (NaN to a quiet NaN) at
/// [`key_cache_f16_index`] or [`value_cache_f16_index`], two per word, the
/// lower index in the low half.
fn device_cache_words(shape: &HeadShape, logical: &[f32], cache: Cache) -> Vec<u32> {
    match shape.cache_format {
        KvCacheFormat::F32 => logical.iter().map(|value| value.to_bits()).collect(),
        KvCacheFormat::F16 => {
            let mut halves = vec![0_u16; logical.len()];
            for kv_head in 0..shape.kv_heads {
                for position in 0..shape.context {
                    for dimension in 0..shape.head_dim {
                        let (head_dim, context) = (shape.head_dim, shape.context);
                        let (logical_index, device_index) = match cache {
                            Cache::Key => (
                                key_cache_index(kv_head, position, dimension, head_dim, context),
                                key_cache_f16_index(
                                    kv_head, position, dimension, head_dim, context,
                                ),
                            ),
                            Cache::Value => (
                                value_cache_index(kv_head, position, dimension, head_dim, context),
                                value_cache_f16_index(
                                    kv_head, position, dimension, head_dim, context,
                                ),
                            ),
                        };
                        halves[device_index as usize] =
                            f16_bits_flushed(logical[logical_index as usize]);
                    }
                }
            }
            halves
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[low, high]| u32::from(low) | (u32::from(high) << 16))
                .collect()
        }
        other => unimplemented!("no host layout for the cache format {other:?}"),
    }
}

/// Elements of one layer's key cache, and of its value cache.
fn cache_elements(shape: &HeadShape) -> usize {
    (shape.kv_elements() * u64::from(shape.context)) as usize
}

struct RopeCase {
    name: &'static str,
    shape: HeadShape,
    style: RopeStyle,
    rotated_dimensions: u32,
    /// Tokens appended, at positions `0 .. positions`.
    positions: u32,
}

/// Rotates each head of `heads` in f32, as the kernel does, with the
/// factors of `table` at `position`.
fn rotate_heads(
    heads: &mut [f32],
    head_dim: usize,
    style: RopeStyle,
    rotated_dimensions: usize,
    table: &[f32],
    position: usize,
) {
    let pairs = rotated_dimensions / 2;
    let row = &table[position * pairs * 2..][..pairs * 2];
    for head in heads.chunks_exact_mut(head_dim) {
        for pair in 0..pairs {
            let (first, second) = match style {
                RopeStyle::Interleaved => (2 * pair, 2 * pair + 1),
                RopeStyle::Halves => (pair, pair + pairs),
            };
            let (cosine, sine) = (row[2 * pair], row[2 * pair + 1]);
            let (x0, x1) = (head[first], head[second]);
            head[first] = x0 * cosine - x1 * sine;
            head[second] = x0 * sine + x1 * cosine;
        }
    }
}

/// Appends `positions` tokens with ROPE_APPEND, checking the rotated
/// queries after each and the caches at the end, then runs attention for
/// the last token on the caches so produced. Returns the outcomes of the
/// two checks.
fn rope_case(bench: &Bench, case: &RopeCase) -> Result<[bool; 2]> {
    let shape = &case.shape;
    let head_dim = shape.head_dim as usize;
    let query_elements = shape.query_elements() as usize;
    let kv_elements = shape.kv_elements() as usize;
    let cache_elements = cache_elements(shape);
    let pairs = case.rotated_dimensions / 2;
    let inverse_frequencies: Vec<f32> = (0..pairs)
        .map(|pair| 1.0 / 10_000_f32.powf(2.0 * pair as f32 / case.rotated_dimensions as f32))
        .collect();
    let table_host = rope_table(&inverse_frequencies, shape.context);
    let table = bench.dev.upload(&table_host)?;
    let mut key_cache_host = vec![f32::NAN; cache_elements];
    let mut value_cache_host = vec![f32::NAN; cache_elements];
    let key_cache = bench
        .dev
        .upload(&device_cache_words(shape, &key_cache_host, Cache::Key))?;
    let value_cache =
        bench
            .dev
            .upload(&device_cache_words(shape, &value_cache_host, Cache::Value))?;
    let qkv = bench
        .dev
        .alloc_array::<f32>(shape.qkv_elements() as usize)?;
    let buffers = RopeAppendBuffers {
        qkv: qkv.addr(),
        rope_table: DeviceRegion {
            addr: table.addr(),
            size: table.byte_len() as u64,
        },
        key_cache: key_cache.addr(),
        value_cache: value_cache.addr(),
    };

    let mut rotated_query = Vec::new();
    let mut generator = XorShift(0xBF58_476D_1CE4_E5B9 ^ u64::from(case.rotated_dimensions));
    let mut check = Check::new(case.name);
    let mut cycles = 0_u64;
    for position in 0..case.positions {
        let mut qkv_host = generator.vector(shape.qkv_elements() as usize, 2.0);
        bench.dev.write_buffer(&qkv, &qkv_host)?;
        let result = bench.launcher.rope_append(
            shape,
            case.style,
            case.rotated_dimensions,
            &buffers,
            position,
        )?;
        cycles = cycles.max(result.timing.execute_dur);
        let device = bench.dev.download(&qkv)?;

        // The host model: queries rotated in place; keys rotated into the
        // cache; values copied; cache elements rounded to the format.
        let (queries, keys_and_values) = qkv_host.split_at_mut(query_elements);
        rotate_heads(
            queries,
            head_dim,
            case.style,
            case.rotated_dimensions as usize,
            &table_host,
            position as usize,
        );
        let (keys, values) = keys_and_values.split_at(kv_elements);
        let mut rotated_keys = keys.to_vec();
        rotate_heads(
            &mut rotated_keys,
            head_dim,
            case.style,
            case.rotated_dimensions as usize,
            &table_host,
            position as usize,
        );
        for kv_head in 0..shape.kv_heads {
            for dimension in 0..shape.head_dim {
                let source = kv_head as usize * head_dim + dimension as usize;
                let key_index =
                    key_cache_index(kv_head, position, dimension, shape.head_dim, shape.context);
                let value_index =
                    value_cache_index(kv_head, position, dimension, shape.head_dim, shape.context);
                key_cache_host[key_index as usize] = shape.cache_format.round(rotated_keys[source]);
                value_cache_host[value_index as usize] = shape.cache_format.round(values[source]);
            }
        }
        // The queries are rotated in place; the key and value projections
        // are left as they were.
        for (index, (&expected, &value)) in qkv_host.iter().zip(&device).enumerate() {
            check.exact(
                || format!("position {position}, qkv element {index}"),
                expected,
                value,
            );
        }
        rotated_query = qkv_host[..query_elements].to_vec();
    }

    // Every appended element, and no other, has been written.
    for (cache, buffer, host) in [
        (Cache::Key, &key_cache, &key_cache_host),
        (Cache::Value, &value_cache, &value_cache_host),
    ] {
        let expected = device_cache_words(shape, host, cache);
        let device = bench.dev.download(buffer)?;
        let kind = match cache {
            Cache::Key => "key",
            Cache::Value => "value",
        };
        for (index, (&expected, &word)) in expected.iter().zip(&device).enumerate() {
            check.exact_word(|| format!("{kind} cache word {index}"), expected, word);
        }
    }
    let rope_passed = check.report(&format!(
        "{} positions, {:?}, {} of {} dimensions rotated, {:?} cache; up to {cycles} cycles",
        case.positions, case.style, case.rotated_dimensions, shape.head_dim, shape.cache_format
    ));

    // Attention for the last token, from the caches as appended.
    let attention_name = format!("{} -> attention", case.name);
    let output = bench.nan_buffer(query_elements)?;
    let workspace = bench.attention_workspace(shape)?;
    let scale = 1.0 / (shape.head_dim as f32).sqrt();
    let result = bench.launcher.attention(
        shape,
        case.positions,
        scale,
        &DecodeAttentionBuffers {
            query: qkv.addr(),
            key_cache: key_cache.addr(),
            value_cache: value_cache.addr(),
            output: output.addr(),
            workspace,
        },
    )?;
    let device = bench.dev.download(&output)?;
    let attention_passed = check_attention(
        &attention_name,
        shape,
        case.positions,
        scale,
        &rotated_query,
        &key_cache_host,
        &value_cache_host,
        &device,
    )
    .report(&bench.timing(&result, None));
    Ok([rope_passed, attention_passed])
}

/// Compares the attention output `device` with an f64 reference computed
/// from the host's caches.
#[allow(clippy::too_many_arguments)]
fn check_attention(
    name: &str,
    shape: &HeadShape,
    positions: u32,
    scale: f32,
    query: &[f32],
    key_cache: &[f32],
    value_cache: &[f32],
    device: &[f32],
) -> Check {
    let head_dim = shape.head_dim as usize;
    let group = shape.query_heads / shape.kv_heads;
    let mut check = Check::new(name);
    let mut scores = vec![0.0_f64; positions as usize];
    let mut accumulator = vec![0.0_f64; head_dim];
    for head in 0..shape.query_heads {
        let kv_head = head / group;
        let q = &query[head as usize * head_dim..][..head_dim];
        for (position, score) in scores.iter_mut().enumerate() {
            let dot: f64 = (0..shape.head_dim)
                .map(|dimension| {
                    let index = key_cache_index(
                        kv_head,
                        position as u32,
                        dimension,
                        shape.head_dim,
                        shape.context,
                    );
                    f64::from(q[dimension as usize]) * f64::from(key_cache[index as usize])
                })
                .sum();
            *score = dot * f64::from(scale);
        }
        let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        accumulator.fill(0.0);
        let mut total = 0.0_f64;
        for (position, &score) in scores.iter().enumerate() {
            let weight = (score - maximum).exp();
            total += weight;
            for (dimension, sum) in accumulator.iter_mut().enumerate() {
                let index = value_cache_index(
                    kv_head,
                    position as u32,
                    dimension as u32,
                    shape.head_dim,
                    shape.context,
                );
                *sum += weight * f64::from(value_cache[index as usize]);
            }
        }
        let row = &device[head as usize * head_dim..][..head_dim];
        for (dimension, (&sum, &value)) in accumulator.iter().zip(row).enumerate() {
            check.near(
                || format!("head {head}, dimension {dimension}"),
                sum / total,
                value,
                ATTENTION_TOLERANCE,
            );
        }
    }
    check
}

/// Operands of an attention: a random query and caches written by the host
/// in the format of the shape (the host caches hold the elements as
/// stored), with NaN at every cache position not attended to, so that a
/// score or value read beyond `positions` corrupts the output.
struct AttentionOperands {
    query_host: Vec<f32>,
    key_cache_host: Vec<f32>,
    value_cache_host: Vec<f32>,
    query: et_soc1::DeviceBuffer<f32>,
    key_cache: et_soc1::DeviceBuffer<u32>,
    value_cache: et_soc1::DeviceBuffer<u32>,
    workspace: DeviceRegion,
    scale: f32,
}

impl AttentionOperands {
    fn new(bench: &Bench, shape: &HeadShape, positions: u32) -> Result<Self> {
        let cache_elements = cache_elements(shape);
        let format = shape.cache_format;
        let mut generator =
            XorShift(0x2545_F491_4F6C_DD1D ^ u64::from(positions * shape.query_heads));
        let query_host = generator.vector(shape.query_elements() as usize, 2.0);
        let mut key_cache_host = vec![f32::NAN; cache_elements];
        let mut value_cache_host = vec![f32::NAN; cache_elements];
        for kv_head in 0..shape.kv_heads {
            for position in 0..positions {
                for dimension in 0..shape.head_dim {
                    let key_index = key_cache_index(
                        kv_head,
                        position,
                        dimension,
                        shape.head_dim,
                        shape.context,
                    );
                    let value_index = value_cache_index(
                        kv_head,
                        position,
                        dimension,
                        shape.head_dim,
                        shape.context,
                    );
                    key_cache_host[key_index as usize] = format.round(generator.uniform() * 2.0);
                    value_cache_host[value_index as usize] = format.round(generator.uniform());
                }
            }
        }
        Ok(Self {
            query: bench.dev.upload(&query_host)?,
            key_cache: bench
                .dev
                .upload(&device_cache_words(shape, &key_cache_host, Cache::Key))?,
            value_cache: bench.dev.upload(&device_cache_words(
                shape,
                &value_cache_host,
                Cache::Value,
            ))?,
            workspace: bench.attention_workspace(shape)?,
            scale: 1.0 / (shape.head_dim as f32).sqrt(),
            query_host,
            key_cache_host,
            value_cache_host,
        })
    }

    /// The attention of the operands into `output`.
    fn attend(
        &self,
        bench: &Bench,
        shape: &HeadShape,
        positions: u32,
        output: u64,
    ) -> Result<LaunchResult> {
        bench.launcher.attention(
            shape,
            positions,
            self.scale,
            &DecodeAttentionBuffers {
                query: self.query.addr(),
                key_cache: self.key_cache.addr(),
                value_cache: self.value_cache.addr(),
                output,
                workspace: self.workspace,
            },
        )
    }

    /// [`check_attention`] of `device` against the operands.
    fn check(&self, name: &str, shape: &HeadShape, positions: u32, device: &[f32]) -> Check {
        check_attention(
            name,
            shape,
            positions,
            self.scale,
            &self.query_host,
            &self.key_cache_host,
            &self.value_cache_host,
            device,
        )
    }
}

/// The bytes of the caches that an attention reads: whole key blocks and
/// the attended value rows.
fn attention_read_bytes(shape: &HeadShape, positions: u32) -> u64 {
    let blocks = u64::from(positions.div_ceil(DECODE_BLOCK));
    u64::from(shape.kv_heads)
        * u64::from(shape.head_dim)
        * u64::from(shape.cache_format.element_bytes())
        * (blocks * u64::from(DECODE_BLOCK) + u64::from(positions))
}

/// Attention over the [`AttentionOperands`] of the shape.
fn attention_case(bench: &Bench, name: &str, shape: &HeadShape, positions: u32) -> Result<bool> {
    let operands = AttentionOperands::new(bench, shape, positions)?;
    let output = bench.nan_buffer(shape.query_elements() as usize)?;
    let result = operands.attend(bench, shape, positions, output.addr())?;
    let device = bench.dev.download(&output)?;
    Ok(operands
        .check(name, shape, positions, &device)
        .report(&bench.timing(&result, Some(attention_read_bytes(shape, positions)))))
}

/// Scopes, value prefetches and leads, in bytes, of the L2 prefetch of the
/// caches compared by [`attention_prefetch_case`]; a lead of zero disables
/// the prefetch, and the first configuration is the reference of the
/// others.
const ATTENTION_PREFETCH_CONFIGURATIONS: [(AttentionPrefetchScope, AttentionValuePrefetch, u32);
    6] = {
    use AttentionPrefetchScope::{EveryHead, FirstHead};
    use AttentionValuePrefetch::{WithOutput, WithScores};
    [
        (FirstHead, WithOutput, 0),
        (EveryHead, WithScores, 512),
        (FirstHead, WithScores, 512),
        (FirstHead, WithOutput, 512),
        (FirstHead, WithOutput, 1024),
        (FirstHead, WithOutput, 2048),
    ]
};

/// The attention of [`attention_case`] under the launcher's split policy
/// with each of [`ATTENTION_PREFETCH_CONFIGURATIONS`], [`PREFETCH_REPEATS`]
/// times (the launcher's lead, scope and value prefetch restored after each
/// run), the
/// output refilled with NaN before every run (each item invalidates its
/// keys and values, so every run reads them from memory); each run is
/// checked, and the minimum, median and maximum cycle counts of each
/// configuration are reported with the median relative to that without
/// prefetch.
fn attention_prefetch_case(
    bench: &Bench,
    name: &str,
    shape: &HeadShape,
    positions: u32,
) -> Result<bool> {
    let name = format!("attention {name} prefetch");
    bench
        .launcher
        .set_attention_split_policy(AttentionSplitPolicy::Auto);
    let operands = AttentionOperands::new(bench, shape, positions)?;
    let elements = shape.query_elements() as usize;
    let output = bench.nan_buffer(elements)?;
    let unwritten = vec![f32::NAN; elements];
    let read_bytes = attention_read_bytes(shape, positions);
    let initial_lead = bench.launcher.attention_prefetch_lead_bytes();
    let initial_scope = bench.launcher.attention_prefetch_scope();
    let initial_value_prefetch = bench.launcher.attention_value_prefetch();

    let mut check = Check::new(&name);
    let mut cycles =
        vec![Vec::with_capacity(PREFETCH_REPEATS); ATTENTION_PREFETCH_CONFIGURATIONS.len()];
    for _ in 0..PREFETCH_REPEATS {
        for (runs, &(scope, value_prefetch, lead)) in
            cycles.iter_mut().zip(&ATTENTION_PREFETCH_CONFIGURATIONS)
        {
            bench.dev.write_buffer(&output, &unwritten)?;
            bench.launcher.set_attention_prefetch_lead_bytes(lead);
            bench.launcher.set_attention_prefetch_scope(scope);
            bench.launcher.set_attention_value_prefetch(value_prefetch);
            let result = operands.attend(bench, shape, positions, output.addr());
            bench
                .launcher
                .set_attention_prefetch_lead_bytes(initial_lead);
            bench.launcher.set_attention_prefetch_scope(initial_scope);
            bench
                .launcher
                .set_attention_value_prefetch(initial_value_prefetch);
            let result = result?;
            let device = bench.dev.download(&output)?;
            check.absorb(operands.check(
                &format!("{name}, {scope:?} {value_prefetch:?} lead {lead}"),
                shape,
                positions,
                &device,
            ));
            runs.push(result.timing.execute_dur);
        }
    }

    let passed = check.report(&format!(
        "{} configurations x {PREFETCH_REPEATS} runs",
        ATTENTION_PREFETCH_CONFIGURATIONS.len()
    ));
    let medians: Vec<u64> = cycles
        .iter_mut()
        .map(|runs| {
            runs.sort_unstable();
            runs[runs.len() / 2]
        })
        .collect();
    for ((runs, &median), &(scope, value_prefetch, lead)) in cycles
        .iter()
        .zip(&medians)
        .zip(&ATTENTION_PREFETCH_CONFIGURATIONS)
    {
        let rate = match bench.clock_mhz.filter(|_| median > 0) {
            Some(mhz) => {
                let seconds = median as f64 / (f64::from(mhz) * 1e6);
                format!(", {:.1} GB/s", read_bytes as f64 / seconds / 1e9)
            }
            None => String::new(),
        };
        println!(
            "    {:<21} lead {lead:>5}: median {median} cycles{rate}, {:.3} of lead 0 (min {}, max {})",
            format!("{scope:?} {value_prefetch:?}"),
            median as f64 / medians[0].max(1) as f64,
            runs[0],
            runs[runs.len() - 1],
        );
    }
    Ok(passed)
}

// ---------------------------------------------------------------------------
// Unknown operator
// ---------------------------------------------------------------------------

/// A header with an operator code outside the image's table: the launch
/// must fail.
fn unknown_operator_case(bench: &Bench, kernel: &LoadedKernel, n_shires: u32) -> bool {
    let header = DecodeHeader {
        operator: 99,
        n_shires,
    };
    let outcome = bench
        .dev
        .launch_spmd(kernel, (1_u64 << n_shires) - 1, &header);
    let passed = outcome.is_err();
    println!(
        "  {:<44} {}: {}",
        "unknown operator",
        if passed { "pass" } else { "FAIL" },
        match outcome {
            Err(error) => format!("rejected ({error})"),
            Ok(_) => "accepted; the firmware did not report the kernel's status -2".to_string(),
        }
    );
    passed
}
