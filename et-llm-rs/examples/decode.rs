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
//! - the short convolution of a Gated DeltaNet layer over a sequence of
//!   positions, the rows not yet written holding NaN, and over the start of
//!   a second sequence, which must not read the history of the first;
//! - the delta rule, over sequences as above with a state that initially
//!   holds NaN, the output and the state checked after every token, with one
//!   and two value heads for each key head and with decays and update rates
//!   of zero and one; then without prefetch of the state and with leads of
//!   512 bytes, 1 KB and 2 KB, interleaved over three repeats;
//! - the output gates, SiLU and sigmoid, with and without RMS
//!   normalisation, and in place over the values and over the gates;
//! - the three operators as the phases of one program, over sequences as
//!   above;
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
//! - the router of a mixture of experts, whose indices must equal those of
//!   a stable sort of the logits, among them equal and negative ones;
//! - routed products of matrices selected from an array in no particular
//!   order, stacked by rows and summed by columns, in every weight format,
//!   with an addend, whole row groups and several split widths, among them
//!   the gate/up and down projections of the eight experts of a token of a
//!   35B-parameter model (width 2048, experts of 512), beside the products
//!   by one matrix of the same shape;
//! - SwiGLU of several vectors, each times a scale;
//! - the mixture of that model as one program, with experts selected from
//!   16, over several tokens, every stage checked against the reference from
//!   the device's input of the stage;
//! - the normalisation of the streams of a residual of several streams, with
//!   and without the addition of an output to them, for one stream on a
//!   shire and for several, which share the workspace of their shire;
//! - scaled SiLU, in place and into another buffer, and the gated sum of
//!   streams;
//! - matrix-vector products with the shapes of the stream mixers of a
//!   35B-parameter model (4 streams of 2048, rank 256), and two of those
//!   mixers as one program over several tokens, every stage checked as for
//!   the mixture;
//! - the gate of an n-gram embedding and the normalised gated value, with
//!   scores of zero, whose gate must be exactly one half, and scores at which
//!   the gate saturates at either end, for one stream on a shire and for
//!   several;
//! - the addition of the gated value and of its dilated convolution to the
//!   streams, over sequences as for the short convolution, for several
//!   kernels and dilations;
//! - the injection of the n-gram embedding of that model as one program (the
//!   normalisation of the streams with the addition of an output, a 10240 x
//!   2048 Q8_0 product, the gate and the addition) over sequences as above;
//! - the block indexer of a sparse attention: the keys of completed blocks
//!   and the rotated query over sequences of tokens, for both pairings of the
//!   rotated dimensions; the block scores; and the selection, compared
//!   exactly with that of a sort by the host, among equal scores too;
//! - attention over selected positions, with NaN at every other position of
//!   the caches, for selections that leave chunks empty, in both cache
//!   formats, and with the shape of a 35B-parameter model at a context of
//!   32768 positions;
//! - the indexer and its attention as one program for each token of a
//!   sequence, every stage checked as for the mixture;
//! - matrix-matrix products over batches of 1 to 128 tokens in every weight
//!   format, unsplit, split over columns and with whole row groups for the
//!   complete rounds, with each kind of addend, with gaps between the
//!   vectors, and two as one program; then their cycle counts per token on
//!   shapes of a 0.8B-parameter and an 8B-parameter model at several prefetch
//!   leads, against the matrix-vector product;
//! - the products of batches of 1 to 128 tokens with the matrices that their
//!   routing records select, in every weight format, with few matrices that
//!   the tokens share and with many, concatenated and summed, with each kind
//!   of addend and with gaps between the vectors, and both as one program;
//!   the rejection of a repeated index and of one beyond the array; then
//!   their cycle counts per token on the expert shapes of a 35B-parameter
//!   model against the product of a single token;
//! - the operators over a batch of 1 to 128 tokens in one phase, whose outputs,
//!   caches and states must equal, bit for bit, those of a phase for each
//!   token, with the cycle counts per token of both on the shapes of a
//!   0.8B-parameter and a 35B-parameter model;
//! - the attentions of a batch of 1 to 128 tokens in one phase, whose outputs
//!   must equal, bit for bit, those of a phase for each token, for several
//!   divisions of the positions and prefetches, in both cache formats, with
//!   and without a selection; then the cycle counts per token on the shapes
//!   of three models for several divisions and prefetch leads;
//! - a routing record that names a matrix beyond the array, and an unknown
//!   operator code, both of which the kernel must reject with a nonzero
//!   status.
//!
//! Every output buffer is prefilled with NaN, so an unwritten element fails
//! its check.
//!
//! Run on hardware:
//!   cargo run --release -p et-llm-rs --example decode -- <decode-rs> [n_shires] [matmul | routed [tokens] | batch [tokens] | attention [tokens] | divisions | joined | deferred]
//!
//! `n_shires` defaults to the number of consecutive shires present from shire 0.
//! With `matmul`, only the matrix-matrix products and SwiGLU over several
//! vectors are run; with `routed`, only the products of a batch with the
//! matrices of its routing records; with `batch`, only the operators over a
//! batch of tokens; with `attention`, only the attentions of a batch; with
//! `divisions`, only the timing of attention in chunks of several lengths; with
//! `joined`, only the products that a program runs without a barrier between
//! them; with
//! `deferred`, only the evaluations of tokens that are withdrawn. For
//! `routed`, `batch` and `attention` the small shapes are run for `tokens`
//! tokens alone if that number is given.
//!
//! Run in the software emulator of the SDK (small shapes on few shires; cycle
//! counts are not those of the hardware):
//!   cargo run --release -p et-llm-rs --features emu --example decode -- <decode-rs> 1 matmul

use std::env;
use std::time::Instant;

use et_llm::abi::{
    DECODE_BLOCK, DecodeHeader, Q4_K_BLOCK_BYTES, Q4_K_BLOCK_COLUMNS, Q6_K_BLOCK_BYTES,
    Q8_0_BLOCK_BYTES, Q8_0_BLOCK_COLUMNS, ROUTING_BYTES, ROUTING_SCALES_OFFSET, ROUTING_SLOTS,
    block_key_index, decode_attention_chunks, delta_rule_state_index, f16_matrix_bytes,
    key_cache_f16_index, key_cache_index, matvec_splits, matvec_workspace_bytes, ngram_gate_offset,
    q8_0_matrix_bytes, selection_bytes, selection_mask_offset, value_cache_f16_index,
    value_cache_index,
};
use et_llm::decode::{
    AttentionPrefetchScope, AttentionSplitPolicy, AttentionValuePrefetch, BlockSelectBuffers,
    ConvolutionShape, DecodeAttentionBuffers, DecodeLauncher, DeltaRuleBuffers, DeltaRuleShape,
    DeviceMatrix, GateActivation, GateBuffers, GateNorm, HeadShape, IndexAppendBuffers,
    IndexerShape, KvCacheFormat, MatrixArray, MatrixFormat, MatvecSplitPolicy, NgramConvolution,
    NgramGateBuffers, NgramInjectBuffers, PositionSelection, RopeAppendBuffers, RopeStyle,
    RoutedCombination, RoutedMatvecBuffers, RouterShape, StreamAddend, StreamNormBuffers,
    decode_attention_chunk_blocks, f16_bits_flushed, f16_round, f32_from_f16_bits,
    is_f16_subnormal, matvec_split_workspace_capacity, pack_convolution_kernel, pack_f16_matrix,
    pack_q4_k_matrix, pack_q6_k_matrix, pack_q8_0_matrix, q4_k_scale_min, q6_k_block_quant,
    q8_0_block_value, rope_table,
};
use et_soc1::{Device, DeviceBuffer, DeviceRegion, Error, LaunchResult, LoadedKernel, Result};

#[path = "support/attention_batch.rs"]
mod attention_batch;
use attention_batch::attention_batch_cases;

#[path = "support/attention_stages.rs"]
mod attention_stages;
use attention_stages::{STALL_CYCLES, polling_mode, print_stages, recorded_epoch};

#[path = "support/batch.rs"]
mod batch;
use batch::{TOKEN_COUNTS, batch_cases};

#[path = "support/deferred.rs"]
mod deferred;
use deferred::deferred_cases;

#[path = "support/matmul.rs"]
mod matmul;
use matmul::matmul_cases;

#[path = "support/routed.rs"]
mod routed;
use routed::{ROUTED_TOKEN_COUNTS, routed_cases};

/// The backend of the device: the hardware, or with the feature `emu` the
/// software emulator of the SDK.
#[cfg(not(feature = "emu"))]
type Backend = et_soc1::transport::IoctlTransport;
#[cfg(feature = "emu")]
type Backend = et_soc1::transport::FfiTransport;

/// Opens device 0.
#[cfg(not(feature = "emu"))]
fn open_device() -> Result<Device<Backend>> {
    Device::open(0)
}

/// Boots the emulator of the SDK at `ET_SDK_PREFIX` (`/opt/et` by default),
/// whose log files go to `sysemu-run` in the current directory.
#[cfg(feature = "emu")]
fn open_device() -> Result<Device<Backend>> {
    let sdk_prefix = env::var("ET_SDK_PREFIX").unwrap_or_else(|_| "/opt/et".to_string());
    std::fs::create_dir_all("sysemu-run").map_err(|e| Error::io("create run directory", e))?;
    Device::open_emulator(sdk_prefix, "sysemu-run")
}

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
    /// Largest quotient of an error and its tolerance.
    max_fraction: f64,
}

impl Check {
    fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            compared: 0,
            failures: 0,
            max_error: 0.0,
            max_fraction: 0.0,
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
            if tolerance > 0.0 {
                self.max_fraction = self.max_fraction.max(error / tolerance);
            }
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
        self.max_fraction = self.max_fraction.max(other.max_fraction);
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
            "  {:<44} {outcome}: {detail}, max error {:.2e} ({:.3} of tolerance)",
            self.name, self.max_error, self.max_fraction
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
    dev: &'a Device<Backend>,
    launcher: DecodeLauncher<'a, Backend>,
    clock_mhz: Option<u32>,
    n_shires: u32,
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

    fn nan_buffer(&self, elements: usize) -> Result<DeviceBuffer<f32>> {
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
    let elf_path = arguments.next().expect(
        "usage: decode <decode-rs> [n_shires] \
             [matmul | routed [tokens] | batch [tokens] | attention [tokens] | divisions | joined | deferred]",
    );
    let elf = std::fs::read(&elf_path).map_err(|e| Error::io("read decode ELF", e))?;

    let dev = open_device()?;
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
        n_shires,
    };
    println!("decode-rs on {n_shires} shires");
    match arguments.next().as_deref() {
        None => {}
        Some("matmul") => {
            let mut outcomes = Vec::new();
            swiglu_batch_cases(&bench, &mut outcomes)?;
            matmul_cases(&bench, &mut outcomes, cfg!(not(feature = "emu")))?;
            return summary(&outcomes);
        }
        Some("routed") => {
            let mut outcomes = Vec::new();
            let timing = cfg!(not(feature = "emu"));
            match arguments.next() {
                Some(text) => {
                    let tokens = text.parse().expect("tokens must be a u32");
                    routed_cases(&bench, &mut outcomes, &[tokens], timing)?;
                }
                None => routed_cases(&bench, &mut outcomes, &ROUTED_TOKEN_COUNTS, timing)?,
            }
            return summary(&outcomes);
        }
        Some("batch") => {
            let mut outcomes = Vec::new();
            let models = cfg!(not(feature = "emu"));
            match arguments.next() {
                Some(text) => {
                    let tokens = text.parse().expect("tokens must be a u32");
                    batch_cases(&bench, &mut outcomes, &[tokens], models)?;
                }
                None => batch_cases(&bench, &mut outcomes, &TOKEN_COUNTS, models)?,
            }
            return summary(&outcomes);
        }
        Some("attention") => {
            let mut outcomes = Vec::new();
            let models = cfg!(not(feature = "emu"));
            match arguments.next() {
                Some(text) => {
                    let tokens = text.parse().expect("tokens must be a u32");
                    attention_batch_cases(&bench, &mut outcomes, &[tokens], models)?;
                }
                None => attention_batch_cases(&bench, &mut outcomes, &TOKEN_COUNTS, models)?,
            }
            return summary(&outcomes);
        }
        Some("divisions") => {
            let mut outcomes = Vec::new();
            attention_divisions(&bench, &mut outcomes)?;
            return summary(&outcomes);
        }
        Some("joined") => {
            let mut outcomes = Vec::new();
            joined_product_cases(&bench, &mut outcomes)?;
            return summary(&outcomes);
        }
        Some("deferred") => {
            let mut outcomes = Vec::new();
            deferred_cases(&bench, &mut outcomes)?;
            return summary(&outcomes);
        }
        Some(other) => {
            panic!(
                "unknown group of cases {other:?}: matmul, routed, batch, attention, divisions, \
                 joined or deferred may be selected"
            )
        }
    }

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
        outcomes.push(swiglu_case(&bench, name, length, 1, in_place)?);
    }
    swiglu_batch_cases(&bench, &mut outcomes)?;

    // The recurrent layers of a 0.8B-parameter hybrid model (6144 channels
    // in rows of 8224 projections; 16 heads of 128), and ones with two value
    // heads for each key head.
    for (name, channels, stride, ring_rows, tokens) in [
        ("short convolution 6144 of 8224", 6144, 8224, 4, 7),
        ("short convolution 32, ring of 6", 32, 32, 6, 9),
    ] {
        let shape = ConvolutionShape {
            channels,
            stride,
            kernel_length: 4,
            ring_rows,
        };
        outcomes.push(short_convolution_case(&bench, name, shape, tokens)?);
    }
    let delta_rule_shapes =
        [(16, 16, 128), (16, 32, 128), (2, 4, 32)].map(|(key_heads, value_heads, head_length)| {
            DeltaRuleShape {
                key_heads,
                value_heads,
                head_length,
            }
        });
    for shape in delta_rule_shapes {
        outcomes.push(delta_rule_case(&bench, shape, 6)?);
    }
    deferred_cases(&bench, &mut outcomes)?;
    for (activation, normalised, length, vectors, placement) in [
        (GateActivation::Silu, true, 128, 16, GateOutput::Value),
        (GateActivation::Sigmoid, true, 128, 32, GateOutput::Separate),
        (GateActivation::Sigmoid, false, 2048, 1, GateOutput::Value),
        (GateActivation::Silu, false, 256, 8, GateOutput::Gate),
        (GateActivation::Silu, true, 128, 16, GateOutput::Gate),
    ] {
        outcomes.push(gate_case(
            &bench, activation, normalised, length, vectors, placement,
        )?);
    }
    for (shape, activation) in [
        (delta_rule_shapes[0], GateActivation::Silu),
        (delta_rule_shapes[1], GateActivation::Sigmoid),
    ] {
        outcomes.push(delta_net_program_case(&bench, shape, activation, 6)?);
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

    // Selections of the 256 experts of a 35B-parameter model, and of other
    // counts; logits in steps of a sixteenth hold many equal values.
    for (name, experts, used, shared_gate, range, step) in [
        ("route 8 of 256, shared gate", 256, 8, true, 10.0, None),
        (
            "route 8 of 256, equal logits",
            256,
            8,
            true,
            2.0,
            Some(0.0625),
        ),
        ("route 16 of 100", 100, 16, false, 100.0, None),
        ("route 15 of 15, shared gate", 15, 15, true, 100.0, None),
        ("route 1 of 1", 1, 1, false, 1.0, None),
    ] {
        let shape = RouterShape {
            experts,
            used,
            shared_gate,
        };
        outcomes.push(route_case(&bench, name, &shape, range, step)?);
    }

    // The gate/up (1024 x 2048) and down (2048 x 512) projections of the
    // experts of that model, then small shapes in every format.
    {
        use RoutedCombination::{Concatenate, Sum};
        for (format, rows, columns, combination, addend, policies) in [
            (
                Q4_K,
                1024,
                2048,
                Concatenate,
                Addend::None,
                [Auto, Columns(1024), Unsplit].as_slice(),
            ),
            (
                Q4_K,
                2048,
                512,
                Sum,
                Addend::InPlace,
                [Auto, Columns(256)].as_slice(),
            ),
            (
                F16,
                2048,
                64,
                Concatenate,
                Addend::Separate,
                [Auto, LastRound(32)].as_slice(),
            ),
            (F16, 48, 48, Sum, Addend::Separate, [Auto].as_slice()),
            (Q8_0, 48, 96, Concatenate, Addend::None, &[Columns(64)]),
            (Q8_0, 48, 96, Sum, Addend::InPlace, &[Columns(32)]),
            (Q4_K, 48, 768, Sum, Addend::Separate, &[Auto, Columns(512)]),
            (Q6_K, 48, 768, Concatenate, Addend::None, &[Auto]),
            (Q6_K, 48, 512, Sum, Addend::None, &[Auto]),
        ] {
            let experts = ExpertMatrices::generate(&bench, format, rows, columns, 12)?;
            for &policy in policies {
                outcomes.push(routed_matvec_case(
                    &bench,
                    &experts,
                    &[7, 2, 11, 0, 5, 10, 3, 8],
                    combination,
                    addend,
                    policy,
                )?);
            }
        }
        for (name, rows, cols) in [
            ("matvec 8192 x 2048, as routed", 8192, 2048),
            ("matvec 2048 x 4096, as routed", 2048, 4096),
        ] {
            outcomes.push(matvec_case(
                &bench,
                name,
                Q4_K,
                rows,
                cols,
                Addend::None,
                Auto,
            )?);
        }
        bench.launcher.set_matvec_split_policy(Auto);
    }

    for (length, vectors, first_scale) in [(512, 9, 0), (512, 1, 8), (16, 13, 3)] {
        outcomes.push(scaled_swiglu_case(&bench, length, vectors, first_scale)?);
    }
    outcomes.push(mixture_program_case(&bench, 5)?);

    // Four streams, as in the model; then more streams than shires, so that
    // a shire evaluates several with one workspace.
    for (length, streams) in [
        (2048, 4),
        (48, 4),
        (2048, 2 * n_shires + 1),
        (16, 3 * n_shires),
    ] {
        for with_addend in [false, true] {
            outcomes.push(stream_norm_case(&bench, length, streams, with_addend)?);
        }
    }
    for in_place in [false, true] {
        outcomes.push(scaled_silu_case(&bench, 256, in_place)?);
    }
    for (length, streams) in [(2048, 4), (16, 37)] {
        outcomes.push(stream_sum_case(&bench, length, streams)?);
    }
    for format in [MatrixFormat::F16, MatrixFormat::Q8_0] {
        for (name, rows, cols) in [
            ("matvec 272 x 8192, stream mixer", 272, 8192),
            ("matvec 8192 x 256, stream mixer", 8192, 256),
        ] {
            outcomes.push(matvec_case(
                &bench,
                name,
                format,
                rows,
                cols,
                Addend::None,
                MatvecSplitPolicy::Auto,
            )?);
        }
    }
    outcomes.push(stream_program_case(&bench, 5)?);

    for (length, streams) in [
        (2048, 4),
        (48, 4),
        (2048, 2 * n_shires + 1),
        (16, 3 * n_shires + 1),
    ] {
        outcomes.push(ngram_gate_case(&bench, length, streams)?);
    }
    // The kernel of the model; one on fewer lines than workers; another
    // dilation; and a kernel of one weight, which reads no history.
    for (length, streams, kernel_length, dilation, tokens) in [
        (2048, 4, 4, 3, 23),
        (16, 5, 4, 3, 23),
        (48, 3, 3, 2, 12),
        (48, 3, 1, 1, 3),
    ] {
        let convolution = NgramConvolution::new(kernel_length, dilation);
        outcomes.push(ngram_inject_case(
            &bench,
            length,
            streams,
            convolution,
            tokens,
        )?);
    }
    outcomes.push(ngram_program_case(&bench, 12)?);

    sparse_attention_cases(&bench, &mut outcomes)?;

    matmul_cases(&bench, &mut outcomes, true)?;
    routed_cases(&bench, &mut outcomes, &ROUTED_TOKEN_COUNTS, true)?;
    batch_cases(&bench, &mut outcomes, &TOKEN_COUNTS, true)?;
    attention_batch_cases(&bench, &mut outcomes, &TOKEN_COUNTS, true)?;

    // Launches that must fail, last.
    outcomes.push(routed_index_case(&bench)?);
    outcomes.push(unknown_operator_case(&bench, &kernel, n_shires));

    summary(&outcomes)
}

/// Reports the number of failed cases, an error if there are any.
fn summary(outcomes: &[bool]) -> Result<()> {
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

/// A packed matrix with its exact weights and the magnitudes that bound the
/// device's rounding of their products.
struct HostMatrix {
    packed: Vec<u8>,
    exact_weights: Vec<f64>,
    magnitudes: Vec<f64>,
}

/// Generates a `rows x cols` matrix in `format`: the f16-rounded values, or
/// the values of the GGUF tensor given by [`q8_0_tensor`] or
/// [`k_quant_tensor`].
fn host_matrix(
    generator: &mut XorShift,
    format: MatrixFormat,
    rows: u32,
    cols: u32,
) -> Result<HostMatrix> {
    let widened = |weights: Vec<f32>| -> (Vec<f64>, Vec<f64>) {
        let exact: Vec<f64> = weights.into_iter().map(f64::from).collect();
        let magnitudes = exact.iter().map(|w| w.abs()).collect();
        (exact, magnitudes)
    };
    let (packed, (exact_weights, magnitudes)) = match format {
        MatrixFormat::F16 => {
            let weights = generator.vector(rows as usize * cols as usize, 0.5);
            let packed = pack_f16_matrix(rows, cols, &weights)?;
            let bytes = packed.iter().flat_map(|word| word.to_le_bytes()).collect();
            let rounded = weights.into_iter().map(f16_round).collect();
            (bytes, widened(rounded))
        }
        MatrixFormat::Q8_0 => {
            let (tensor, values) = q8_0_tensor(generator, rows, cols);
            (pack_q8_0_matrix(rows, cols, &tensor)?, widened(values))
        }
        MatrixFormat::Q4_K | MatrixFormat::Q6_K => {
            let (tensor, weights, magnitudes) = k_quant_tensor(generator, format, rows, cols);
            let packed = if format == MatrixFormat::Q4_K {
                pack_q4_k_matrix(rows, cols, &tensor)?
            } else {
                pack_q6_k_matrix(rows, cols, &tensor)?
            };
            (packed, (weights, magnitudes))
        }
        other => unreachable!("host_matrix generates no {other:?} weights"),
    };
    Ok(HostMatrix {
        packed,
        exact_weights,
        magnitudes,
    })
}

/// The relative error bound of a product over `cols` columns in `format`,
/// from its accumulation chains: for the K-quant formats, those within a
/// sub-block or scale group, across the groups of a super-block and across
/// the super-blocks; otherwise [`dense_bound`].
fn product_bound(format: MatrixFormat, cols: usize) -> f64 {
    match format {
        MatrixFormat::Q4_K | MatrixFormat::Q6_K => {
            (cols / Q4_K_BLOCK_COLUMNS as usize + 64) as f64 * F32_UNIT_ROUNDOFF
        }
        _ => dense_bound(cols),
    }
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
/// in `format`, as [`host_matrix`] gives it.
fn matvec_operands(
    bench: &Bench,
    format: MatrixFormat,
    rows: u32,
    cols: u32,
) -> Result<MatvecOperands> {
    let mut generator = XorShift(0x9E37_79B9_7F4A_7C15 ^ u64::from(rows * cols));
    let matrix = host_matrix(&mut generator, format, rows, cols)?;
    let packed = bench.dev.upload(&matrix.packed)?.addr();
    let input_host = generator.vector(cols as usize, 1.0);
    let addend_host = generator.vector(rows as usize, 1.0);
    Ok(MatvecOperands {
        packed,
        exact_weights: matrix.exact_weights,
        magnitudes: matrix.magnitudes,
        bound: product_bound(format, cols as usize),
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

/// Programs of products of one input, run with a barrier after each and with
/// the products joined: the products that precede one another in the layers of
/// Qwen 4, three products of which each is split, and products of more items
/// than workers.
fn joined_product_cases(bench: &Bench, outcomes: &mut Vec<bool>) -> Result<()> {
    use MatrixFormat::{F16, Q4_K, Q8_0};
    for (name, cols, products) in [
        (
            "Gated DeltaNet projections",
            2048,
            &[(Q8_0, 12288), (F16, 64)][..],
        ),
        (
            "attention and indexer projections",
            2048,
            &[(Q8_0, 9216), (F16, 640)],
        ),
        (
            "router and shared expert",
            2048,
            &[(F16, 272), (Q8_0, 1024)],
        ),
        (
            "three split products",
            512,
            &[(F16, 48), (Q4_K, 160), (F16, 16)],
        ),
        (
            "more items than workers",
            512,
            &[(F16, 17920), (Q8_0, 1024)],
        ),
    ] {
        outcomes.push(joined_product_case(bench, name, cols, products)?);
    }
    Ok(())
}

/// Launches of each arrangement in [`joined_product_case`].
const JOINED_RUNS: usize = 5;

/// The products of the matrices `products`, of the given format and rows, and
/// one vector of `cols` elements as one program, separate and joined. The
/// outputs of the separate products are compared with a reference and those of
/// the joined ones with them, bit for bit; the median cycles of both
/// arrangements are reported.
fn joined_product_case(
    bench: &Bench,
    name: &str,
    cols: u32,
    products: &[(MatrixFormat, u32)],
) -> Result<bool> {
    bench
        .launcher
        .set_matvec_split_policy(MatvecSplitPolicy::Auto);
    let operands = products
        .iter()
        .map(|&(format, rows)| matvec_operands(bench, format, rows, cols))
        .collect::<Result<Vec<_>>>()?;
    let input_host = &operands[0].input_host;
    let input = bench.dev.upload(input_host)?;
    for (operand, &(format, rows)) in operands.iter().zip(products) {
        bench
            .launcher
            .evict(operand.packed, format.matrix_bytes(rows, cols))?;
    }
    let mut check = Check::new(name);
    let mut separate_bits: Vec<Vec<f32>> = Vec::new();
    let mut medians = Vec::new();
    for joined in [false, true] {
        bench.launcher.set_joined_products(joined);
        let mut cycles = Vec::new();
        for _ in 0..if cfg!(feature = "emu") {
            1
        } else {
            JOINED_RUNS
        } {
            let mut program = bench.launcher.program();
            let mut outputs = Vec::new();
            for (operand, &(format, rows)) in operands.iter().zip(products) {
                let output = bench.nan_buffer(rows as usize)?;
                let weights = DeviceMatrix {
                    address: operand.packed,
                    format,
                };
                program.matvec(weights, input.addr(), None, output.addr(), rows, cols)?;
                outputs.push(output);
            }
            cycles.push(program.run()?.timing.execute_dur);
            for (index, output) in outputs.iter().enumerate() {
                let device = bench.dev.download(output)?;
                if let Some(expected) = separate_bits.get(index) {
                    for (row, (&expected, &value)) in expected.iter().zip(&device).enumerate() {
                        let context = || format!("joined {joined}, product {index}, row {row}");
                        check.exact(context, expected, value);
                    }
                    continue;
                }
                let operand = &operands[index];
                let reference = weighted_reference(
                    &operand.exact_weights,
                    &operand.magnitudes,
                    input_host,
                    None,
                    operand.bound,
                );
                for (row, (&(expected, tolerance), &value)) in
                    reference.iter().zip(&device).enumerate()
                {
                    let context = || format!("product {index}, row {row}");
                    check.near(context, expected, value, tolerance);
                }
                separate_bits.push(device);
            }
        }
        cycles.sort_unstable();
        medians.push(cycles[cycles.len() / 2]);
    }
    bench.launcher.set_joined_products(true);
    Ok(check.report(&format!(
        "{} cycles separate, {} joined ({:.2})",
        medians[0],
        medians[1],
        medians[1] as f64 / medians[0] as f64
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

/// SwiGLU over the vectors of several tokens.
fn swiglu_batch_cases(bench: &Bench, outcomes: &mut Vec<bool>) -> Result<()> {
    for (name, length, vectors) in [("swiglu 3 x 16", 16, 3), ("swiglu 16 x 3584", 3584, 16)] {
        outcomes.push(swiglu_case(bench, name, length, vectors, false)?);
    }
    Ok(())
}

fn swiglu_case(
    bench: &Bench,
    name: &str,
    length: u32,
    vectors: u32,
    in_place: bool,
) -> Result<bool> {
    let elements = length as usize * vectors as usize;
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
        .swiglu_vectors(gate_up.addr(), output.addr(), length, vectors)?;
    let device = bench.dev.download(&output)?;

    let mut check = Check::new(name);
    // The gate and up halves of each vector are adjacent.
    let pairs = gate_up_host
        .chunks_exact(2 * length as usize)
        .flat_map(|vector| {
            let (gates, ups) = vector.split_at(length as usize);
            gates.iter().zip(ups)
        });
    for (index, ((&gate, &up), &value)) in pairs.zip(&device).enumerate() {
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
// Gated DeltaNet and the output gates
// ---------------------------------------------------------------------------

/// Relative tolerance of the short convolution, on the sum of the magnitudes
/// of its products: at most eight f32 roundings, besides those of SiLU
/// ([`SWIGLU_RELATIVE_TOLERANCE`]), whose slope is at most 1.1.
const CONVOLUTION_RELATIVE_TOLERANCE: f64 = 10.0 * F32_UNIT_ROUNDOFF;

/// Tolerance of the delta rule: of the state, relative to its largest
/// magnitude within the head; of the output, relative to the bound
/// `max |S_row| / sqrt(n)` that a unit query admits, since the output itself
/// vanishes where query and key are nearly orthogonal. An f32 emulation of
/// the kernel, with errors of 1.3 and 2.4 ULP in FEXP.PS and FLOG.PS,
/// reached a fifth of the tolerance for the state and a fourteenth for the
/// output.
const DELTA_RULE_RELATIVE_TOLERANCE: f64 = 5e-6;

/// Factor by which the tolerance of the delta rule is widened for inputs
/// that carry the error of the short convolution.
const CONVOLVED_TOLERANCE_FACTOR: f64 = 4.0;

/// Epsilon of the RMS normalisations and of the norms of the delta rule.
const DELTA_NET_EPSILON: f32 = 1e-6;

/// `1 / (1 + e^-x)`.
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// The largest magnitude in `values`.
fn largest_magnitude(values: &[f64]) -> f64 {
    values
        .iter()
        .fold(0.0, |largest, value| value.abs().max(largest))
}

/// The median of `cycles`, which is sorted.
fn median(cycles: &mut [u64]) -> u64 {
    cycles.sort_unstable();
    cycles[cycles.len() / 2]
}

/// The positions of a sequence of `tokens` tokens followed by the first two
/// of another, which must not depend on the state left by the former.
fn restarted_positions(tokens: u32) -> impl Iterator<Item = u32> {
    (0..tokens).chain(0..2)
}

/// Host reference of a short convolution, with the projections of the tokens
/// of the current sequence.
struct ConvolutionReference {
    shape: ConvolutionShape,
    /// The weights by tap, as on the device.
    weights: Vec<f32>,
    history: Vec<Vec<f32>>,
}

impl ConvolutionReference {
    /// The output for a token of projections `row` at `position`, and for
    /// each element the sum of the magnitudes of its products.
    fn step(&mut self, row: &[f32], position: u32) -> Vec<(f64, f64)> {
        self.history.truncate(position as usize);
        self.history.push(row.to_vec());
        let channels = self.shape.channels as usize;
        let taps = self.weights.chunks_exact(channels).rev();
        let rows = self.history.iter().rev();
        let mut sums = vec![(0.0_f64, 0.0_f64); channels];
        for (weights, projections) in taps.zip(rows) {
            for ((sum, magnitude), (&weight, &projection)) in
                sums.iter_mut().zip(weights.iter().zip(projections))
            {
                let product = f64::from(weight) * f64::from(projection);
                *sum += product;
                *magnitude += product.abs();
            }
        }
        sums.into_iter()
            .map(|(sum, magnitude)| (sum * sigmoid(sum), magnitude))
            .collect()
    }
}

/// The short convolution over a sequence of positions and the start of a
/// second one. The ring initially holds NaN, as do the elements of each row
/// beyond the channels, so that a read of either fails the check.
fn short_convolution_case(
    bench: &Bench,
    name: &str,
    shape: ConvolutionShape,
    tokens: u32,
) -> Result<bool> {
    let channels = shape.channels as usize;
    let mut generator = XorShift(0xA076_1D64_78BD_642F ^ u64::from(shape.channels));
    // The layout of a GGUF file: the taps of each channel consecutive.
    let file_weights = generator.vector(shape.weight_elements() as usize, 1.0);
    let packed = pack_convolution_kernel(&file_weights, shape.kernel_length)?;
    let ring = bench.nan_buffer(shape.ring_elements() as usize)?;
    let weights = bench.dev.upload(&packed)?;
    let output = bench.nan_buffer(channels)?;
    let unwritten = vec![f32::NAN; channels];
    let mut reference = ConvolutionReference {
        shape,
        weights: packed,
        history: Vec::new(),
    };

    let mut check = Check::new(name);
    let mut cycles = Vec::new();
    for position in restarted_positions(tokens) {
        let mut row = generator.vector(channels, 2.0);
        let expected = reference.step(&row, position);
        row.resize(shape.stride as usize, f32::NAN);
        bench
            .dev
            .upload_slice(&row, ring.addr() + shape.row_offset(position))?;
        bench.dev.write_buffer(&output, &unwritten)?;
        let result = bench.launcher.short_convolution(
            &shape,
            ring.addr(),
            weights.addr(),
            output.addr(),
            position,
        )?;
        cycles.push(result.timing.execute_dur);
        let device = bench.dev.download(&output)?;
        for (channel, (&(expected, magnitude), &value)) in expected.iter().zip(&device).enumerate()
        {
            let tolerance = CONVOLUTION_RELATIVE_TOLERANCE * magnitude
                + SWIGLU_RELATIVE_TOLERANCE * expected.abs();
            check.near(
                || format!("position {position}, channel {channel}"),
                expected,
                value,
                tolerance,
            );
        }
    }
    let runs = cycles.len();
    Ok(check.report(&format!(
        "{runs} tokens, median {} cycles",
        median(&mut cycles)
    )))
}

/// Host reference of the delta rule, in f64 and by the definition of
/// `DeltaRuleArgs` rather than by the evaluation order of the kernel.
struct DeltaRuleReference {
    shape: DeltaRuleShape,
    decay_rate: Vec<f32>,
    decay_offset: Vec<f32>,
    /// The state by value head, row and column.
    state: Vec<f64>,
}

impl DeltaRuleReference {
    /// A reference with decay rates in [-16, 0) and offsets in [-7, -2),
    /// the ranges from which the parameters of such layers are initialised.
    fn new(shape: DeltaRuleShape, generator: &mut XorShift) -> Self {
        let heads = shape.value_heads as usize;
        let length = shape.head_length as usize;
        Self {
            shape,
            decay_rate: (0..heads)
                .map(|_| (generator.uniform() - 1.0) * 8.0)
                .collect(),
            decay_offset: (0..heads)
                .map(|_| generator.uniform() * 2.5 - 4.5)
                .collect(),
            state: vec![0.0; heads * length * length],
        }
    }

    /// Advances the state by one token and returns the output of each head
    /// with its tolerance.
    fn step(
        &mut self,
        qkv: &[f64],
        alpha: &[f32],
        beta: &[f32],
        position: u32,
    ) -> Vec<(Vec<f64>, f64)> {
        let length = self.shape.head_length as usize;
        let key_heads = self.shape.key_heads as usize;
        let heads: Vec<&[f64]> = qkv.chunks_exact(length).collect();
        let unit = |vector: &[f64]| -> Vec<f64> {
            let squares: f64 = vector.iter().map(|x| x * x).sum();
            let norm = (squares + f64::from(DELTA_NET_EPSILON)).sqrt();
            vector.iter().map(|x| x / norm).collect()
        };
        if position == 0 {
            self.state.fill(0.0);
        }
        let scale = 1.0 / (length as f64).sqrt();
        let mut outputs = Vec::with_capacity(self.shape.value_heads as usize);
        for (head, state) in self.state.chunks_exact_mut(length * length).enumerate() {
            let query = unit(heads[head % key_heads]);
            let key = unit(heads[key_heads + head % key_heads]);
            let value = heads[2 * key_heads + head];
            let y = f64::from(alpha[head]) + f64::from(self.decay_offset[head]);
            let softplus = y.max(0.0) + (-y.abs()).exp().ln_1p();
            let decay = (f64::from(self.decay_rate[head]) * softplus).exp();
            let rate = sigmoid(f64::from(beta[head]));
            let mut output = Vec::with_capacity(length);
            let mut largest_row_norm = 0.0_f64;
            for (row, &v) in state.chunks_exact_mut(length).zip(value) {
                row.iter_mut().for_each(|element| *element *= decay);
                let retrieved: f64 = row.iter().zip(&key).map(|(s, k)| s * k).sum();
                let update = rate * (v - retrieved);
                for (element, k) in row.iter_mut().zip(&key) {
                    *element += update * k;
                }
                let product: f64 = row.iter().zip(&query).map(|(s, q)| s * q).sum();
                output.push(product * scale);
                let row_norm = row.iter().map(|s| s * s).sum::<f64>().sqrt();
                largest_row_norm = largest_row_norm.max(row_norm);
            }
            let tolerance = DELTA_RULE_RELATIVE_TOLERANCE * largest_row_norm * scale + 1e-30;
            outputs.push((output, tolerance));
        }
        outputs
    }

    /// Checks `device`, in the layout of `delta_rule_state_index`, against
    /// the state.
    fn check_state(&self, check: &mut Check, device: &[f32], position: u32) {
        let length = self.shape.head_length as usize;
        for (head, state) in self.state.chunks_exact(length * length).enumerate() {
            let tolerance = DELTA_RULE_RELATIVE_TOLERANCE * largest_magnitude(state) + 1e-30;
            for (index, &expected) in state.iter().enumerate() {
                let (row, column) = (index / length, index % length);
                let element = delta_rule_state_index(
                    head as u32,
                    row as u32,
                    column as u32,
                    self.shape.head_length,
                );
                check.near(
                    || format!("position {position}, state of head {head}, ({row}, {column})"),
                    expected,
                    device[element as usize],
                    tolerance,
                );
            }
        }
    }
}

/// Runs of [`delta_rule_case`] with one shape: the device buffers, the
/// reference and the generator of the inputs.
struct DeltaRuleRuns {
    reference: DeltaRuleReference,
    generator: XorShift,
    qkv: DeviceBuffer<f32>,
    alpha: DeviceBuffer<f32>,
    beta: DeviceBuffer<f32>,
    decay_rate: DeviceBuffer<f32>,
    decay_offset: DeviceBuffer<f32>,
    state: DeviceBuffer<f32>,
    output: DeviceBuffer<f32>,
}

impl DeltaRuleRuns {
    /// Allocates the buffers, the state holding NaN.
    fn new(bench: &Bench, shape: DeltaRuleShape) -> Result<Self> {
        let mut generator = XorShift(0xE703_7ED1_A0B4_28DB ^ u64::from(shape.value_heads));
        let reference = DeltaRuleReference::new(shape, &mut generator);
        let heads = shape.value_heads as usize;
        Ok(Self {
            qkv: bench.nan_buffer(shape.qkv_elements() as usize)?,
            alpha: bench.nan_buffer(heads)?,
            beta: bench.nan_buffer(heads)?,
            decay_rate: bench.dev.upload(&reference.decay_rate)?,
            decay_offset: bench.dev.upload(&reference.decay_offset)?,
            state: bench.nan_buffer((shape.state_bytes() / 4) as usize)?,
            output: bench.nan_buffer(shape.output_elements() as usize)?,
            reference,
            generator,
        })
    }

    /// Runs and checks the token at `position`, the state evicted first, as
    /// the other layers of a model would displace it; returns the cycles.
    /// With `extremes`, one head has a decay of one and an update rate of
    /// one, and another a decay and an update rate of zero, at which the
    /// exponentials of the kernel overflow or underflow.
    fn token(
        &mut self,
        bench: &Bench,
        check: &mut Check,
        position: u32,
        extremes: bool,
    ) -> Result<u64> {
        let shape = self.reference.shape;
        let heads = shape.value_heads as usize;
        let qkv = self.generator.vector(shape.qkv_elements() as usize, 1.0);
        let mut alpha = self.generator.vector(heads, 4.0);
        let mut beta = self.generator.vector(heads, 4.0);
        if extremes {
            (alpha[0], beta[0]) = (-100.0, 100.0);
            (alpha[1], beta[1]) = (100.0, -100.0);
        }
        let qkv_exact: Vec<f64> = qkv.iter().map(|&x| f64::from(x)).collect();
        let expected = self.reference.step(&qkv_exact, &alpha, &beta, position);

        bench.dev.write_buffer(&self.qkv, &qkv)?;
        bench.dev.write_buffer(&self.alpha, &alpha)?;
        bench.dev.write_buffer(&self.beta, &beta)?;
        bench
            .dev
            .write_buffer(&self.output, &vec![f32::NAN; self.output.len()])?;
        bench
            .launcher
            .evict(self.state.addr(), shape.state_bytes())?;
        let result = bench.launcher.delta_rule(
            &shape,
            DELTA_NET_EPSILON,
            &DeltaRuleBuffers {
                qkv: self.qkv.addr(),
                alpha: self.alpha.addr(),
                beta: self.beta.addr(),
                decay_rate: self.decay_rate.addr(),
                decay_offset: self.decay_offset.addr(),
                state: self.state.addr(),
                output: self.output.addr(),
            },
            position,
        )?;

        let output = bench.dev.download(&self.output)?;
        let length = shape.head_length as usize;
        for (head, ((expected, tolerance), values)) in
            expected.iter().zip(output.chunks_exact(length)).enumerate()
        {
            for (index, (&expected, &value)) in expected.iter().zip(values).enumerate() {
                check.near(
                    || format!("position {position}, head {head}, element {index}"),
                    expected,
                    value,
                    *tolerance,
                );
            }
        }
        let state = bench.dev.download(&self.state)?;
        self.reference.check_state(check, &state, position);
        Ok(result.timing.execute_dur)
    }
}

/// The delta rule over a sequence of positions and the start of a second
/// one, then over further tokens with each of [`PREFETCH_LEADS`],
/// interleaved over [`PREFETCH_REPEATS`] repeats; the output and the state
/// are checked after every token.
fn delta_rule_case(bench: &Bench, shape: DeltaRuleShape, tokens: u32) -> Result<bool> {
    let mut check = Check::new(format!(
        "delta rule {}:{} heads of {}",
        shape.key_heads, shape.value_heads, shape.head_length
    ));
    let mut runs = DeltaRuleRuns::new(bench, shape)?;
    for (index, position) in restarted_positions(tokens).enumerate() {
        runs.token(bench, &mut check, position, index == 2)?;
    }

    let default_lead = bench.launcher.delta_rule_prefetch_lead_bytes();
    let mut cycles = vec![Vec::with_capacity(PREFETCH_REPEATS); PREFETCH_LEADS.len()];
    let mut position = 2;
    for _ in 0..PREFETCH_REPEATS {
        for (lead_cycles, &lead) in cycles.iter_mut().zip(&PREFETCH_LEADS) {
            bench.launcher.set_delta_rule_prefetch_lead_bytes(lead);
            let token = runs.token(bench, &mut check, position, false);
            bench
                .launcher
                .set_delta_rule_prefetch_lead_bytes(default_lead);
            lead_cycles.push(token?);
            position += 1;
        }
    }

    let passed = check.report(&format!(
        "{} tokens, then {} leads x {PREFETCH_REPEATS} tokens",
        restarted_positions(tokens).count(),
        PREFETCH_LEADS.len()
    ));
    let medians: Vec<u64> = cycles.iter_mut().map(|runs| median(runs)).collect();
    for ((runs, &median), &lead) in cycles.iter().zip(&medians).zip(&PREFETCH_LEADS) {
        // The state is read once and written once.
        let rate = bench.rates(2 * shape.state_bytes(), median);
        println!(
            "    lead {lead:>5}: median {median} cycles{rate}, {:.3} of lead 0 (min {}, max {})",
            median as f64 / medians[0].max(1) as f64,
            runs[0],
            runs[runs.len() - 1],
        );
    }
    Ok(passed)
}

/// The buffer that the output of a gate occupies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GateOutput {
    Separate,
    Value,
    Gate,
}

/// The factor by which RMS normalisation multiplies `values`, before the
/// weight.
fn gate_factor(values: &[f64]) -> f64 {
    let mean_square = values.iter().map(|x| x * x).sum::<f64>() / values.len() as f64;
    1.0 / (mean_square + f64::from(DELTA_NET_EPSILON)).sqrt()
}

/// The host reference of `GateArgs` for one vector: for each element the
/// value, normalised with `weight` if given, and the activation of the gate.
fn gate_reference(
    activation: GateActivation,
    weight: Option<&[f32]>,
    values: &[f64],
    gates: &[f32],
) -> Vec<(f64, f64)> {
    let factor = gate_factor(values);
    values
        .iter()
        .zip(gates)
        .enumerate()
        .map(|(index, (&value, &gate))| {
            let gate = f64::from(gate);
            let activated = if activation == GateActivation::Silu {
                gate * sigmoid(gate)
            } else {
                sigmoid(gate)
            };
            let normalised = match weight {
                Some(weight) => value * factor * f64::from(weight[index]),
                None => value,
            };
            (normalised, activated)
        })
        .collect()
}

/// `vectors` vectors of `length` values, those of vector `v` within
/// `2 (v + 1)`, times an activation of their gates, of which two have
/// magnitude 100.
fn gate_case(
    bench: &Bench,
    activation: GateActivation,
    normalised: bool,
    length: u32,
    vectors: u32,
    placement: GateOutput,
) -> Result<bool> {
    let elements = length as usize;
    let mut generator =
        XorShift(0x8EBC_6AF0_9C88_C6E3 ^ u64::from(length) ^ (u64::from(vectors) << 32));
    let values: Vec<f32> = (0..vectors)
        .flat_map(|vector| generator.vector(elements, 2.0 * (vector + 1) as f32))
        .collect();
    let mut gates = generator.vector(values.len(), 8.0);
    (gates[0], gates[1]) = (-100.0, 100.0);
    let weight_host: Option<Vec<f32>> = normalised.then(|| {
        let offsets = generator.vector(elements, 0.5);
        offsets.into_iter().map(|w| w + 1.0).collect()
    });

    let value = bench.dev.upload(&values)?;
    let gate = bench.dev.upload(&gates)?;
    let norm = match &weight_host {
        Some(weight) => Some(GateNorm {
            weight: bench.dev.upload(weight)?.addr(),
            epsilon: DELTA_NET_EPSILON,
        }),
        None => None,
    };
    let output = match placement {
        GateOutput::Separate => bench.nan_buffer(values.len())?,
        GateOutput::Value => value,
        GateOutput::Gate => gate,
    };
    let result = bench.launcher.gate(
        activation,
        norm,
        &GateBuffers {
            value: value.addr(),
            gate: gate.addr(),
            output: output.addr(),
        },
        length,
        vectors,
    )?;
    let device = bench.dev.download(&output)?;

    let mut check = Check::new(format!(
        "gate {activation:?} {vectors} x {length}{}{}",
        if normalised { ", norm" } else { "" },
        match placement {
            GateOutput::Separate => "",
            GateOutput::Value => ", over value",
            GateOutput::Gate => ", over gate",
        }
    ));
    let relative = SWIGLU_RELATIVE_TOLERANCE
        + if normalised {
            RMS_NORM_RELATIVE_TOLERANCE
        } else {
            0.0
        };
    for (vector, ((values, gates), outputs)) in values
        .chunks_exact(elements)
        .zip(gates.chunks_exact(elements))
        .zip(device.chunks_exact(elements))
        .enumerate()
    {
        let values: Vec<f64> = values.iter().map(|&x| f64::from(x)).collect();
        let reference = gate_reference(activation, weight_host.as_deref(), &values, gates);
        for (index, (&(value, activated), &output)) in reference.iter().zip(outputs).enumerate() {
            let expected = value * activated;
            check.near(
                || format!("vector {vector}, element {index}"),
                expected,
                output,
                relative * expected.abs() + 1e-30,
            );
        }
    }
    Ok(check.report(&bench.timing(&result, None)))
}

/// The recurrent mixer after its projections, as `Decoder` issues it: the
/// short convolution, the delta rule and the normalised output gate as the
/// phases of one program, over a sequence of positions and the start of a
/// second one. The gates and the inputs of the decay and of the update rate
/// follow the queries, keys and values in the ring row of the token, so that
/// each operator reads lines written by other workers in the preceding
/// phase.
fn delta_net_program_case(
    bench: &Bench,
    heads: DeltaRuleShape,
    activation: GateActivation,
    tokens: u32,
) -> Result<bool> {
    let channels = heads.qkv_elements() as usize;
    let output_elements = heads.output_elements() as usize;
    let value_heads = heads.value_heads as usize;
    let head_length = heads.head_length as usize;
    let shape = ConvolutionShape {
        channels: channels as u32,
        stride: (channels + output_elements + 2 * value_heads) as u32,
        kernel_length: 4,
        ring_rows: 4,
    };
    let mut generator = XorShift(0x5896_5CC7_5374_CC3F ^ u64::from(heads.value_heads));
    let kernel_weights = pack_convolution_kernel(
        &generator.vector(shape.weight_elements() as usize, 1.0),
        shape.kernel_length,
    )?;
    let norm_weight: Vec<f32> = generator
        .vector(head_length, 0.5)
        .into_iter()
        .map(|w| w + 1.0)
        .collect();
    let mut delta_rule = DeltaRuleReference::new(heads, &mut generator);

    let ring = bench.nan_buffer(shape.ring_elements() as usize)?;
    let weights = bench.dev.upload(&kernel_weights)?;
    let qkv = bench.nan_buffer(channels)?;
    let decay_rate = bench.dev.upload(&delta_rule.decay_rate)?;
    let decay_offset = bench.dev.upload(&delta_rule.decay_offset)?;
    let state = bench.nan_buffer((heads.state_bytes() / 4) as usize)?;
    let norm = bench.dev.upload(&norm_weight)?;
    let output = bench.nan_buffer(output_elements)?;
    bench.launcher.evict(state.addr(), heads.state_bytes())?;
    let mut convolution = ConvolutionReference {
        shape,
        weights: kernel_weights,
        history: Vec::new(),
    };

    let mut check = Check::new(format!(
        "recurrent mixer {}:{} heads of {head_length}, {activation:?}",
        heads.key_heads, heads.value_heads
    ));
    let mut cycles = Vec::new();
    for position in restarted_positions(tokens) {
        let row = generator.vector(shape.stride as usize, 2.0);
        let (projections, rest) = row.split_at(channels);
        let (gates, rest) = rest.split_at(output_elements);
        let (alpha, beta) = rest.split_at(value_heads);
        let convolved: Vec<f64> = convolution
            .step(projections, position)
            .into_iter()
            .map(|(value, _)| value)
            .collect();
        let retrieved = delta_rule.step(&convolved, alpha, beta, position);

        let row_address = ring.addr() + shape.row_offset(position);
        bench.dev.upload_slice(&row, row_address)?;
        let gate_address = row_address + channels as u64 * 4;
        let alpha_address = gate_address + output_elements as u64 * 4;
        let mut program = bench.launcher.program();
        program.short_convolution(&shape, ring.addr(), weights.addr(), qkv.addr(), position)?;
        program.delta_rule(
            &heads,
            DELTA_NET_EPSILON,
            &DeltaRuleBuffers {
                qkv: qkv.addr(),
                alpha: alpha_address,
                beta: alpha_address + value_heads as u64 * 4,
                decay_rate: decay_rate.addr(),
                decay_offset: decay_offset.addr(),
                state: state.addr(),
                output: output.addr(),
            },
            position,
        )?;
        program.gate(
            activation,
            Some(GateNorm {
                weight: norm.addr(),
                epsilon: DELTA_NET_EPSILON,
            }),
            &GateBuffers {
                value: output.addr(),
                gate: gate_address,
                output: output.addr(),
            },
            heads.head_length,
            heads.value_heads,
        )?;
        cycles.push(program.run()?.timing.execute_dur);

        let device = bench.dev.download(&output)?;
        for (head, (((values, tolerance), gates), outputs)) in retrieved
            .iter()
            .zip(gates.chunks_exact(head_length))
            .zip(device.chunks_exact(head_length))
            .enumerate()
        {
            let reference = gate_reference(activation, Some(&norm_weight), values, gates);
            // The normalisation magnifies the error of its input by the
            // same factor as the input.
            let factor = gate_factor(values);
            for (index, (&(value, activated), &output)) in reference.iter().zip(outputs).enumerate()
            {
                let expected = value * activated;
                let weight = f64::from(norm_weight[index]);
                let inherited = CONVOLVED_TOLERANCE_FACTOR * tolerance * factor * weight;
                check.near(
                    || format!("position {position}, head {head}, element {index}"),
                    expected,
                    output,
                    inherited * activated.abs()
                        + (RMS_NORM_RELATIVE_TOLERANCE + SWIGLU_RELATIVE_TOLERANCE)
                            * expected.abs()
                        + 1e-30,
                );
            }
        }
    }
    let runs = cycles.len();
    Ok(check.report(&format!(
        "{runs} tokens, median {} cycles",
        median(&mut cycles)
    )))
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

/// The rotation table of `context` positions for frequencies of base 10000.
fn conventional_rope_table(rotated_dimensions: u32, context: u32) -> Vec<f32> {
    let inverse_frequencies: Vec<f32> = (0..rotated_dimensions / 2)
        .map(|pair| 1.0 / 10_000_f32.powf(2.0 * pair as f32 / rotated_dimensions as f32))
        .collect();
    rope_table(&inverse_frequencies, context)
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
    let table_host = conventional_rope_table(case.rotated_dimensions, shape.context);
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
            selection: None,
        },
    )?;
    let device = bench.dev.download(&output)?;
    let attention_passed = check_attention(
        &attention_name,
        shape,
        &(0..case.positions).collect::<Vec<_>>(),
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
/// from the positions `attended` of the host's caches.
#[allow(clippy::too_many_arguments)]
fn check_attention(
    name: &str,
    shape: &HeadShape,
    attended: &[u32],
    scale: f32,
    query: &[f32],
    key_cache: &[f32],
    value_cache: &[f32],
    device: &[f32],
) -> Check {
    let head_dim = shape.head_dim as usize;
    let group = shape.query_heads / shape.kv_heads;
    let mut check = Check::new(name);
    let mut scores = vec![0.0_f64; attended.len()];
    let mut accumulator = vec![0.0_f64; head_dim];
    for head in 0..shape.query_heads {
        let kv_head = head / group;
        let q = &query[head as usize * head_dim..][..head_dim];
        for (&position, score) in attended.iter().zip(&mut scores) {
            let dot: f64 = (0..shape.head_dim)
                .map(|dimension| {
                    let index = key_cache_index(
                        kv_head,
                        position,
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
        for (&position, &score) in attended.iter().zip(&scores) {
            let weight = (score - maximum).exp();
            total += weight;
            for (dimension, sum) in accumulator.iter_mut().enumerate() {
                let index = value_cache_index(
                    kv_head,
                    position,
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
/// stored), with NaN at every cache position not attended to, so that the
/// use of a score or value of another position corrupts the output.
struct AttentionOperands {
    /// The positions attended to, in ascending order.
    attended: Vec<u32>,
    /// The masks of the positions and the length of their blocks; `None` when
    /// every position is attended to.
    selection: Option<(DeviceBuffer<u32>, u32)>,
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
    /// Operands of an attention over `positions` positions.
    fn new(bench: &Bench, shape: &HeadShape, positions: u32) -> Result<Self> {
        Self::generate(bench, shape, (0..positions).collect(), None)
    }

    /// Operands of an attention over those of the blocks of `block_length`
    /// tokens for which `selects` holds, and over the incomplete last block.
    /// The masks beyond the last position are those of selected positions,
    /// which the attention must not read.
    fn selected(
        bench: &Bench,
        shape: &HeadShape,
        positions: u32,
        block_length: u32,
        selects: impl Fn(u32) -> bool,
    ) -> Result<Self> {
        let complete_blocks = positions / block_length;
        let is_attended = |position: u32| {
            let block = position / block_length;
            position < positions && (block == complete_blocks || selects(block))
        };
        let masks = selection_masks(shape.context, block_length, |position| {
            position >= positions || is_attended(position)
        });
        Self::generate(
            bench,
            shape,
            (0..positions)
                .filter(|&position| is_attended(position))
                .collect(),
            Some((bench.dev.upload(&masks)?, block_length)),
        )
    }

    fn generate(
        bench: &Bench,
        shape: &HeadShape,
        attended: Vec<u32>,
        selection: Option<(DeviceBuffer<u32>, u32)>,
    ) -> Result<Self> {
        let cache_elements = cache_elements(shape);
        let format = shape.cache_format;
        let mut generator = XorShift(
            0x2545_F491_4F6C_DD1D ^ (attended.len() as u64 * u64::from(shape.query_heads)),
        );
        let query_host = generator.vector(shape.query_elements() as usize, 2.0);
        let mut key_cache_host = vec![f32::NAN; cache_elements];
        let mut value_cache_host = vec![f32::NAN; cache_elements];
        for kv_head in 0..shape.kv_heads {
            for &position in &attended {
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
            attended,
            selection,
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
                selection: self
                    .selection
                    .as_ref()
                    .map(|(masks, block_length)| PositionSelection {
                        masks: masks.addr(),
                        block_length: *block_length,
                    }),
            },
        )
    }

    /// [`check_attention`] of `device` against the operands.
    fn check(&self, name: &str, shape: &HeadShape, device: &[f32]) -> Check {
        check_attention(
            name,
            shape,
            &self.attended,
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
        .check(name, shape, &device)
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
/// prefetch. A launch above [`STALL_CYCLES`] is reported separately, with
/// the durations of its stages if the image was built with the feature
/// `attention-timing`.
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
    let mut previous_end: Option<Instant> = None;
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
            let launched = Instant::now();
            let result = operands.attend(bench, shape, positions, output.addr());
            let wall = launched.elapsed();
            let idle = previous_end.map(|end| launched.duration_since(end));
            previous_end = Some(Instant::now());
            bench
                .launcher
                .set_attention_prefetch_lead_bytes(initial_lead);
            bench.launcher.set_attention_prefetch_scope(initial_scope);
            bench
                .launcher
                .set_attention_value_prefetch(initial_value_prefetch);
            let result = result?;
            let device = bench.dev.download(&output)?;
            if result.timing.execute_dur > STALL_CYCLES {
                print!(
                    "    STALLED: {scope:?} {value_prefetch:?} lead {lead}, {} cycles, {:.3} ms \
                     on the host",
                    result.timing.execute_dur,
                    wall.as_secs_f64() * 1e3,
                );
                if let Some(idle) = idle {
                    print!(", {:.1} ms after the last", idle.as_secs_f64() * 1e3);
                }
                match recorded_epoch(bench.dev, operands.workspace)? {
                    Some(epoch) => {
                        println!(", {}", polling_mode(epoch));
                        print_stages(
                            bench.dev,
                            operands.workspace,
                            shape,
                            positions,
                            epoch,
                            bench.n_shires,
                        )?;
                    }
                    None => println!(),
                }
            }
            check.absorb(operands.check(
                &format!("{name}, {scope:?} {value_prefetch:?} lead {lead}"),
                shape,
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
// Mixture of experts
// ---------------------------------------------------------------------------

/// Tolerance of a softmax or sigmoid of `expected` whose exponent has the
/// magnitude `exponent`: the exponent carries three roundings (the
/// difference, log2 e and the product) and FEXP.PS, FRCP.PS, the sum of up
/// to 16 terms and its products the remainder. The absolute part admits the
/// flushing of subnormals.
fn exponential_tolerance(exponent: f64, expected: f64) -> f64 {
    (4.0 * exponent.abs() + 64.0) * F32_UNIT_ROUNDOFF * expected + 1e-37
}

/// Compares `record`, the words of a routing record, with the selection and
/// the weights computed from `logits`; returns the indices selected.
fn check_routing(
    check: &mut Check,
    context: &str,
    shape: &RouterShape,
    logits: &[f32],
    record: &[u32],
) -> Vec<u32> {
    let (experts, used) = (shape.experts as usize, shape.used as usize);
    let mut order: Vec<u32> = (0..shape.experts).collect();
    order.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
    order.truncate(used);
    let largest = f64::from(logits[order[0] as usize]);
    let differences: Vec<f64> = order
        .iter()
        .map(|&expert| f64::from(logits[expert as usize]) - largest)
        .collect();
    let sum: f64 = differences.iter().map(|difference| difference.exp()).sum();

    let (indices, scales) = record.split_at(ROUTING_SCALES_OFFSET as usize / 4);
    for slot in 0..ROUTING_SLOTS {
        let expected = order.get(slot).copied().unwrap_or(0);
        check.exact_word(
            || format!("{context}index of slot {slot}"),
            expected,
            indices[slot],
        );
        let scale = f32::from_bits(scales[slot]);
        let what = || format!("{context}scale of slot {slot}");
        if let Some(&difference) = differences.get(slot) {
            let expected = difference.exp() / sum;
            let tolerance = exponential_tolerance(difference, expected);
            check.near(what, expected, scale, tolerance);
        } else if slot == used && shape.shared_gate {
            let gate = f64::from(logits[experts]);
            let expected = sigmoid(gate);
            check.near(what, expected, scale, exponential_tolerance(gate, expected));
        } else {
            check.exact(what, 0.0, scale);
        }
    }
    order
}

/// The routing record of random logits in `[-range, range)`, rounded to
/// multiples of `step` if given.
fn route_case(
    bench: &Bench,
    name: &str,
    shape: &RouterShape,
    range: f32,
    step: Option<f32>,
) -> Result<bool> {
    let mut generator = XorShift(0xA076_1D64_78BD_642F ^ u64::from(shape.experts));
    let mut logits_host = generator.vector(shape.logits() as usize, range);
    if let Some(step) = step {
        for logit in &mut logits_host {
            // The sum with zero makes a negative zero positive, so that the
            // total order of the reference is the order of the values.
            *logit = (*logit / step).round() * step + 0.0;
        }
    }
    let logits = bench.dev.upload(&logits_host)?;
    let routing = bench.nan_buffer(ROUTING_BYTES as usize / 4)?;
    let result = bench.launcher.route(shape, logits.addr(), routing.addr())?;
    let record: Vec<u32> = bench
        .dev
        .download(&routing)?
        .into_iter()
        .map(f32::to_bits)
        .collect();
    let mut check = Check::new(name);
    check_routing(&mut check, "", shape, &logits_host, &record);
    Ok(check.report(&bench.timing(&result, None)))
}

/// An array of the matrices of several experts on the device, with the exact
/// weights of each; matrix `index` has the contents of `hosts[index %
/// hosts.len()]`.
struct ExpertMatrices {
    array: MatrixArray,
    hosts: Vec<HostMatrix>,
}

impl ExpertMatrices {
    /// Generates and uploads `count` matrices of `rows x columns`, one line
    /// further apart than their size requires.
    fn generate(
        bench: &Bench,
        format: MatrixFormat,
        rows: u32,
        columns: u32,
        count: u32,
    ) -> Result<Self> {
        Self::repeating(bench, format, rows, columns, count, count)
    }

    /// As [`generate`](Self::generate), the matrices having `contents`
    /// different contents in turn.
    fn repeating(
        bench: &Bench,
        format: MatrixFormat,
        rows: u32,
        columns: u32,
        count: u32,
        contents: u32,
    ) -> Result<Self> {
        let mut generator = XorShift(0xE703_7ED1_A0B4_28DB ^ u64::from(rows * columns));
        let stride = MatrixArray::packed_stride(format, rows, columns) + 64;
        let region = bench.dev.alloc(stride * u64::from(count))?;
        let mut hosts = Vec::new();
        for content in 0..contents {
            let mut host = host_matrix(&mut generator, format, rows, columns)?;
            let packed = std::mem::take(&mut host.packed);
            for index in (content..count).step_by(contents as usize) {
                bench
                    .dev
                    .upload_slice(&packed, region.addr + u64::from(index) * stride)?;
            }
            hosts.push(host);
        }
        let matrix = DeviceMatrix {
            address: region.addr,
            format,
        };
        Ok(Self {
            array: MatrixArray {
                stride,
                ..MatrixArray::new(matrix, rows, columns, count)
            },
            hosts,
        })
    }

    fn evict(&self, bench: &Bench) -> Result<()> {
        bench
            .launcher
            .evict(self.array.matrix.address, self.array.bytes())
            .map(drop)
    }

    /// Bytes of the weights of `matrices` matrices.
    fn weight_bytes(&self, matrices: usize) -> u64 {
        let MatrixArray { rows, columns, .. } = self.array;
        self.array.matrix.format.matrix_bytes(rows, columns) * matrices as u64
    }

    /// The product of the composite of the matrices `indices` in f64, and
    /// the tolerance of each row.
    fn reference(
        &self,
        indices: &[u32],
        combination: RoutedCombination,
        input: &[f32],
        addend: Option<&[f32]>,
    ) -> Vec<(f64, f64)> {
        let (rows, columns) = (self.array.rows as usize, self.array.columns as usize);
        let bound = product_bound(self.array.matrix.format, input.len());
        let product = |index: u32, input: &[f32], addend: Option<&[f32]>| {
            let HostMatrix {
                exact_weights,
                magnitudes,
                ..
            } = &self.hosts[index as usize % self.hosts.len()];
            weighted_reference(exact_weights, magnitudes, input, addend, bound)
        };
        match combination {
            RoutedCombination::Concatenate => indices
                .iter()
                .enumerate()
                .flat_map(|(slot, &index)| {
                    let addend = addend.map(|addend| &addend[slot * rows..(slot + 1) * rows]);
                    product(index, input, addend)
                })
                .collect(),
            RoutedCombination::Sum => {
                let mut total: Vec<(f64, f64)> = (0..rows)
                    .map(|row| {
                        let addend = addend.map_or(0.0, |addend| f64::from(addend[row]));
                        (addend, bound * addend.abs())
                    })
                    .collect();
                for (&index, input) in indices.iter().zip(input.chunks_exact(columns)) {
                    for (total, part) in total.iter_mut().zip(product(index, input, None)) {
                        *total = (total.0 + part.0, total.1 + part.1);
                    }
                }
                total
            }
        }
    }
}

/// A routing record that names `indices`, whose other words are not to be
/// read: an index beyond every array, and scales of NaN.
fn upload_routing(bench: &Bench, indices: &[u32]) -> Result<DeviceBuffer<u32>> {
    let mut record = vec![f32::NAN.to_bits(); ROUTING_BYTES as usize / 4];
    record[..ROUTING_SLOTS].fill(u32::MAX);
    record[..indices.len()].copy_from_slice(indices);
    bench.dev.upload(&record)
}

/// The product by the composite of the matrices `indices` of `experts`,
/// against [`ExpertMatrices::reference`].
fn routed_matvec_case(
    bench: &Bench,
    experts: &ExpertMatrices,
    indices: &[u32],
    combination: RoutedCombination,
    addend: Addend,
    policy: MatvecSplitPolicy,
) -> Result<bool> {
    let array = &experts.array;
    let slots = indices.len() as u32;
    let composite = combination.composite(array, slots)?;
    let name = format!(
        "routed {combination:?} {slots} x {} x {} {:?}",
        array.rows, array.columns, array.matrix.format
    );
    bench.launcher.set_matvec_split_policy(policy);
    let (whole_groups, split_columns) =
        bench
            .launcher
            .routed_matvec_split(array, slots, combination)?;
    let splits = matvec_splits(composite.cols, split_columns);
    let split = format!("{whole_groups} whole groups, {splits} splits of {split_columns}");
    let capacity = matvec_split_workspace_capacity(bench.launcher.n_shires());
    if splits > 1 && matvec_workspace_bytes(composite.rows - 16 * whole_groups, splits) > capacity {
        println!("SKIP {name}: {split} need more than the {capacity}-byte workspace");
        return Ok(true);
    }

    let mut generator = XorShift(0x8EBC_6AF0_9C88_C6E3 ^ u64::from(composite.cols));
    let input_host = generator.vector(composite.cols as usize, 1.0);
    let addend_host = generator.vector(composite.rows as usize, 1.0);
    experts.evict(bench)?;
    let routing = upload_routing(bench, indices)?;
    let input = bench.dev.upload(&input_host)?;
    let (output, addend_address) = match addend {
        Addend::None => (bench.nan_buffer(addend_host.len())?, None),
        Addend::Separate => (
            bench.nan_buffer(addend_host.len())?,
            Some(bench.dev.upload(&addend_host)?.addr()),
        ),
        Addend::InPlace => {
            let output = bench.dev.upload(&addend_host)?;
            (output, Some(output.addr()))
        }
    };
    let result = bench.launcher.routed_matvec(
        array,
        slots,
        combination,
        &RoutedMatvecBuffers {
            routing: routing.addr(),
            input: input.addr(),
            addend: addend_address,
            output: output.addr(),
        },
    )?;
    let device = bench.dev.download(&output)?;
    let addend_host = addend_address.map(|_| addend_host.as_slice());
    let reference = experts.reference(indices, combination, &input_host, addend_host);
    let mut check = Check::new(name);
    check_rows(&mut check, "", &reference, &device);
    Ok(check.report(&format!(
        "{split}, {}",
        bench.timing(&result, Some(experts.weight_bytes(indices.len())))
    )))
}

/// Compares each row of `device` with its expected value and tolerance.
fn check_rows(check: &mut Check, context: &str, reference: &[(f64, f64)], device: &[f32]) {
    assert_eq!(reference.len(), device.len(), "{context}rows");
    for (row, (&(expected, tolerance), &value)) in reference.iter().zip(device).enumerate() {
        check.near(|| format!("{context}row {row}"), expected, value, tolerance);
    }
}

/// `scale_v silu(gate_v) up_v` in f64 of vectors of `length`, and the
/// tolerance of each element.
fn scaled_swiglu_reference(gate_up: &[f32], scales: &[f32], length: usize) -> Vec<(f64, f64)> {
    gate_up
        .chunks_exact(2 * length)
        .zip(scales)
        .flat_map(|(gate_up, &scale)| {
            let (gates, ups) = gate_up.split_at(length);
            gates.iter().zip(ups).map(move |(&gate, &up)| {
                let gate = f64::from(gate);
                let product = f64::from(up) * f64::from(scale);
                let tolerance = SWIGLU_RELATIVE_TOLERANCE * (gate * product).abs() + 1e-30;
                (gate * sigmoid(gate) * product, tolerance)
            })
        })
        .collect()
}

/// SwiGLU of `vectors` vectors, whose scales begin at element `first_scale`
/// of a line.
fn scaled_swiglu_case(
    bench: &Bench,
    length: u32,
    vectors: u32,
    first_scale: usize,
) -> Result<bool> {
    let elements = (length * vectors) as usize;
    let mut generator = XorShift(0x5899_65CC_7537_4CC3 ^ u64::from(length * vectors));
    let mut gate_up_host = generator.vector(2 * elements, 8.0);
    gate_up_host[0] = -100.0;
    gate_up_host[1] = 100.0;
    let mut scales_host = vec![f32::NAN; first_scale];
    scales_host.extend(generator.vector(vectors as usize, 1.0));

    let gate_up = bench.dev.upload(&gate_up_host)?;
    let scales = bench.dev.upload(&scales_host)?;
    let output = bench.nan_buffer(elements)?;
    let result = bench.launcher.scaled_swiglu(
        gate_up.addr(),
        output.addr(),
        scales.addr() + first_scale as u64 * 4,
        length,
        vectors,
    )?;
    let device = bench.dev.download(&output)?;
    let reference =
        scaled_swiglu_reference(&gate_up_host, &scales_host[first_scale..], length as usize);
    let mut check = Check::new(format!("scaled swiglu {vectors} x {length}"));
    check_rows(&mut check, "", &reference, &device);
    Ok(check.report(&bench.timing(&result, None)))
}

/// The mixture of a 35B-parameter model (width 2048, 8 experts of 512 and a
/// shared one, in Q4_K and Q8_0) as one program over `tokens` tokens of
/// random input, its experts selected from 16.
///
/// Every stage is compared with the reference computed from the device's
/// output of the preceding stages, so that no tolerance accumulates. The
/// synthetic weights reach 6e4, and SwiGLU multiplies two of their products,
/// so that the final outputs reach about 1e16: the error is to be judged by
/// its fraction of the tolerance, not by its magnitude.
fn mixture_program_case(bench: &Bench, tokens: usize) -> Result<bool> {
    const WIDTH: u32 = 2048;
    const EXPERT_LENGTH: u32 = 512;
    use RoutedCombination::{Concatenate, Sum};
    let shape = RouterShape {
        experts: 16,
        used: 8,
        shared_gate: true,
    };
    let router_rows = shape.logits().next_multiple_of(16);
    let vectors = shape.slots();
    // The experts and then the shared expert, in the gate/up projections and
    // in the SwiGLU outputs.
    let experts_length = (shape.used * EXPERT_LENGTH) as usize;
    let gated_length = (vectors * EXPERT_LENGTH) as usize;

    let router = ExpertMatrices::generate(bench, MatrixFormat::F16, router_rows, WIDTH, 1)?;
    let gate_up_matrices = ExpertMatrices::generate(
        bench,
        MatrixFormat::Q4_K,
        2 * EXPERT_LENGTH,
        WIDTH,
        shape.experts,
    )?;
    let down_matrices = ExpertMatrices::generate(
        bench,
        MatrixFormat::Q4_K,
        WIDTH,
        EXPERT_LENGTH,
        shape.experts,
    )?;
    let shared_gate_up =
        ExpertMatrices::generate(bench, MatrixFormat::Q8_0, 2 * EXPERT_LENGTH, WIDTH, 1)?;
    let shared_down = ExpertMatrices::generate(bench, MatrixFormat::Q8_0, WIDTH, EXPERT_LENGTH, 1)?;
    let used = shape.used as usize;
    let weight_bytes = router.weight_bytes(1)
        + gate_up_matrices.weight_bytes(used)
        + down_matrices.weight_bytes(used)
        + shared_gate_up.weight_bytes(1)
        + shared_down.weight_bytes(1);

    let mut generator = XorShift(0x1D8E_4E27_C47D_124F);
    let mut check = Check::new(format!(
        "mixture, {} of {} experts, shared expert",
        shape.used, shape.experts
    ));
    let mut cycles = Vec::new();
    let mut selections = Vec::new();
    for token in 0..tokens {
        for matrices in [
            &router,
            &gate_up_matrices,
            &down_matrices,
            &shared_gate_up,
            &shared_down,
        ] {
            matrices.evict(bench)?;
        }
        let input_host = generator.vector(WIDTH as usize, 1.0);
        let residual_host = generator.vector(WIDTH as usize, 1.0);
        let input = bench.dev.upload(&input_host)?;
        let residual = bench.dev.upload(&residual_host)?;
        let logits = bench.nan_buffer(router_rows as usize)?;
        let routing = bench.nan_buffer(ROUTING_BYTES as usize / 4)?;
        let gate_up = bench.nan_buffer(2 * gated_length)?;
        let gated = bench.nan_buffer(gated_length)?;

        let mut program = bench.launcher.program();
        program.matvec(
            router.array.matrix,
            input.addr(),
            None,
            logits.addr(),
            router_rows,
            WIDTH,
        )?;
        program.route(&shape, logits.addr(), routing.addr())?;
        program.routed_matvec(
            &gate_up_matrices.array,
            shape.used,
            Concatenate,
            &RoutedMatvecBuffers {
                routing: routing.addr(),
                input: input.addr(),
                addend: None,
                output: gate_up.addr(),
            },
        )?;
        program.matvec(
            shared_gate_up.array.matrix,
            input.addr(),
            None,
            gate_up.addr() + 2 * experts_length as u64 * 4,
            2 * EXPERT_LENGTH,
            WIDTH,
        )?;
        program.scaled_swiglu(
            gate_up.addr(),
            gated.addr(),
            routing.addr() + ROUTING_SCALES_OFFSET,
            EXPERT_LENGTH,
            vectors,
        )?;
        program.matvec(
            shared_down.array.matrix,
            gated.addr() + experts_length as u64 * 4,
            Some(residual.addr()),
            residual.addr(),
            WIDTH,
            EXPERT_LENGTH,
        )?;
        program.routed_matvec(
            &down_matrices.array,
            shape.used,
            Sum,
            &RoutedMatvecBuffers {
                routing: routing.addr(),
                input: gated.addr(),
                addend: Some(residual.addr()),
                output: residual.addr(),
            },
        )?;
        cycles.push(program.run()?.timing.execute_dur);

        let device_logits = bench.dev.download(&logits)?;
        let reference = router.reference(&[0], Concatenate, &input_host, None);
        let context = |stage: &str| format!("token {token}, {stage} ");
        check_rows(&mut check, &context("router"), &reference, &device_logits);
        let record: Vec<u32> = bench
            .dev
            .download(&routing)?
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let selected = check_routing(
            &mut check,
            &context("route"),
            &shape,
            &device_logits,
            &record,
        );

        let device_gate_up = bench.dev.download(&gate_up)?;
        let mut reference = gate_up_matrices.reference(&selected, Concatenate, &input_host, None);
        reference.extend(shared_gate_up.reference(&[0], Concatenate, &input_host, None));
        check_rows(&mut check, &context("gate/up"), &reference, &device_gate_up);

        let device_gated = bench.dev.download(&gated)?;
        let scales: Vec<f32> = record[ROUTING_SCALES_OFFSET as usize / 4..][..vectors as usize]
            .iter()
            .map(|&bits| f32::from_bits(bits))
            .collect();
        let reference = scaled_swiglu_reference(&device_gate_up, &scales, EXPERT_LENGTH as usize);
        check_rows(&mut check, &context("swiglu"), &reference, &device_gated);

        // The rounding of the shared expert's sum enters the second product
        // as an error of its addend, so the tolerances add.
        let (experts_gated, shared_gated) = device_gated.split_at(experts_length);
        let shared = shared_down.reference(&[0], Concatenate, shared_gated, Some(&residual_host));
        let bound = product_bound(MatrixFormat::Q4_K, experts_length);
        let reference: Vec<(f64, f64)> = down_matrices
            .reference(&selected, Sum, experts_gated, None)
            .into_iter()
            .zip(shared)
            .map(|(routed, shared)| {
                let addend_error = bound * shared.0.abs();
                (routed.0 + shared.0, routed.1 + shared.1 + addend_error)
            })
            .collect();
        let device = bench.dev.download(&residual)?;
        check_rows(&mut check, &context("down"), &reference, &device);
        selections.push(selected);
    }
    if tokens > 1 && selections.iter().all(|selected| *selected == selections[0]) {
        check.fail(|| "every token selected the same experts".to_string());
    }
    let median_cycles = median(&mut cycles);
    Ok(check.report(&format!(
        "{tokens} tokens, median {median_cycles} cycles{}",
        bench.rates(weight_bytes, median_cycles)
    )))
}

// ---------------------------------------------------------------------------
// Residuals of several streams
// ---------------------------------------------------------------------------

/// Epsilon of the normalisation of the streams.
const STREAM_NORM_EPSILON: f32 = 1e-6;

/// `x_s + 2 sigmoid(scale i_s) y` in f64 for the streams `x_s` of
/// `residual`, the output `y` and the logits `i`, and the tolerance of each
/// element: the error of the sigmoid relative to one, and the roundings of
/// the weight, of its product and of the sum.
fn stream_update_reference(
    residual: &[f32],
    output: &[f32],
    logits: &[f32],
    scale: f32,
) -> Vec<(f64, f64)> {
    residual
        .chunks_exact(output.len())
        .zip(logits)
        .flat_map(|(stream, &logit)| {
            let weight = 2.0 * sigmoid(f64::from(logit) * f64::from(scale));
            stream.iter().zip(output).map(move |(&x, &y)| {
                let (x, y) = (f64::from(x), f64::from(y));
                let tolerance = 2.0 * SWIGLU_RELATIVE_TOLERANCE * y.abs()
                    + 4.0 * F32_UNIT_ROUNDOFF * (x.abs() + 2.0 * y.abs());
                (x + weight * y, tolerance)
            })
        })
        .collect()
}

/// The RMS normalisation of each stream of `length` elements of `residual`
/// with its own weights, in f64, and the tolerance of each element.
fn stream_norm_reference(residual: &[f32], weights: &[f32], length: usize) -> Vec<(f64, f64)> {
    residual
        .chunks_exact(length)
        .zip(weights.chunks_exact(length))
        .flat_map(|(stream, weights)| {
            let squares: f64 = stream.iter().map(|&x| f64::from(x).powi(2)).sum();
            let mean_square = squares / length as f64;
            let factor = 1.0 / (mean_square + f64::from(STREAM_NORM_EPSILON)).sqrt();
            stream.iter().zip(weights).map(move |(&x, &weight)| {
                let expected = f64::from(x) * factor * f64::from(weight);
                (expected, RMS_NORM_RELATIVE_TOLERANCE * expected.abs())
            })
        })
        .collect()
}

/// `scale sum_s n_s sigmoid(z_s)` in f64 for the streams `n` and the gates
/// `z`, and the tolerance of each element.
fn stream_sum_reference(
    streams: &[f32],
    gates: &[f32],
    length: usize,
    scale: f32,
) -> Vec<(f64, f64)> {
    let scale = f64::from(scale);
    let rounding = (streams.len() / length + 2) as f64 * F32_UNIT_ROUNDOFF;
    (0..length)
        .map(|index| {
            let (mut sum, mut magnitude) = (0.0_f64, 0.0_f64);
            let elements = streams.iter().zip(gates).skip(index).step_by(length);
            for (&value, &gate) in elements {
                sum += f64::from(value) * sigmoid(f64::from(gate));
                magnitude += f64::from(value).abs();
            }
            let tolerance = (SWIGLU_RELATIVE_TOLERANCE + rounding) * magnitude * scale;
            (scale * sum, tolerance + 1e-30)
        })
        .collect()
}

/// `n_streams` streams of `length` elements, each of its own range, so that
/// each has its own factor.
fn random_streams(generator: &mut XorShift, length: u32, n_streams: u32) -> Vec<f32> {
    (1..=n_streams)
        .flat_map(|stream| generator.vector(length as usize, stream as f32))
        .collect()
}

/// The normalisation of `n_streams` streams of `length` elements, after the
/// weighted addition of an output if `with_addend`. The logits of the
/// weights begin within a line, and reach magnitudes at which the sigmoid
/// saturates.
fn stream_norm_case(bench: &Bench, length: u32, n_streams: u32, with_addend: bool) -> Result<bool> {
    const FIRST_LOGIT: usize = 3;
    const SCALE: f32 = 0.25;
    let elements = (length * n_streams) as usize;
    let mut generator =
        XorShift(0xA076_1D64_78BD_642F ^ u64::from(length) ^ (u64::from(n_streams) << 32));
    let residual_host = random_streams(&mut generator, length, n_streams);
    let weights_host = generator.vector(elements, 1.5);
    let addend_host = generator.vector(length as usize, 2.0);
    let mut logits_host = vec![f32::NAN; FIRST_LOGIT];
    logits_host.extend(generator.vector(n_streams as usize, 16.0));
    logits_host[FIRST_LOGIT] = -400.0;
    logits_host[FIRST_LOGIT + 1] = 400.0;

    let residual = bench.dev.upload(&residual_host)?;
    let weights = bench.dev.upload(&weights_host)?;
    let addend = bench.dev.upload(&addend_host)?;
    let logits = bench.dev.upload(&logits_host)?;
    let output = bench.nan_buffer(elements)?;
    let result = bench.launcher.stream_norm(
        &StreamNormBuffers {
            residual: residual.addr(),
            weight: weights.addr(),
            output: output.addr(),
            addend: with_addend.then(|| StreamAddend {
                vector: addend.addr(),
                logits: logits.addr() + FIRST_LOGIT as u64 * 4,
                scale: SCALE,
            }),
        },
        length,
        n_streams,
        STREAM_NORM_EPSILON,
    )?;
    let device_residual = bench.dev.download(&residual)?;
    let device_output = bench.dev.download(&output)?;

    let mut check = Check::new(format!(
        "stream norm {n_streams} x {length}{}",
        if with_addend { ", addend" } else { "" }
    ));
    if with_addend {
        let reference = stream_update_reference(
            &residual_host,
            &addend_host,
            &logits_host[FIRST_LOGIT..],
            SCALE,
        );
        check_rows(&mut check, "residual ", &reference, &device_residual);
    } else {
        for (index, (&expected, &value)) in residual_host.iter().zip(&device_residual).enumerate() {
            check.exact(|| format!("residual element {index}"), expected, value);
        }
    }
    let reference = stream_norm_reference(&device_residual, &weights_host, length as usize);
    check_rows(&mut check, "output ", &reference, &device_output);
    Ok(check.report(&bench.timing(&result, None)))
}

/// `silu(x / 4)` of `length` elements.
fn scaled_silu_case(bench: &Bench, length: u32, in_place: bool) -> Result<bool> {
    const SCALE: f32 = 0.25;
    let elements = length as usize;
    let mut generator = XorShift(0xE703_7ED1_A0B4_28DB ^ u64::from(length));
    // One line beyond the operand, which must remain untouched.
    let mut input_host = generator.vector(elements + 16, 32.0);
    input_host[0] = -400.0;
    input_host[1] = 400.0;
    let input = bench.dev.upload(&input_host)?;
    let output = if in_place {
        input
    } else {
        bench.nan_buffer(elements)?
    };
    let result = bench
        .launcher
        .scaled_silu(input.addr(), output.addr(), length, SCALE)?;
    let device = bench.dev.download(&output)?;
    let mut check = Check::new(format!(
        "scaled silu {length}{}",
        if in_place { ", in place" } else { "" }
    ));
    let reference: Vec<(f64, f64)> = input_host[..elements]
        .iter()
        .map(|&x| {
            let x = f64::from(x) * f64::from(SCALE);
            (x * sigmoid(x), SWIGLU_RELATIVE_TOLERANCE * x.abs() + 1e-30)
        })
        .collect();
    check_rows(&mut check, "", &reference, &device[..elements]);
    if in_place {
        for (index, (&expected, &value)) in
            input_host.iter().zip(&device).enumerate().skip(elements)
        {
            check.exact(|| format!("element {index} beyond"), expected, value);
        }
    }
    Ok(check.report(&bench.timing(&result, None)))
}

/// The gated mean of `n_streams` streams of `length` elements.
fn stream_sum_case(bench: &Bench, length: u32, n_streams: u32) -> Result<bool> {
    let scale = 1.0 / n_streams as f32;
    let mut generator =
        XorShift(0x8EBC_6AF0_9C88_C6E3 ^ u64::from(length) ^ (u64::from(n_streams) << 32));
    let streams_host = random_streams(&mut generator, length, n_streams);
    let mut gates_host = generator.vector(streams_host.len(), 8.0);
    gates_host[0] = -100.0;
    gates_host[1] = 100.0;
    let streams = bench.dev.upload(&streams_host)?;
    let gates = bench.dev.upload(&gates_host)?;
    let output = bench.nan_buffer(length as usize)?;
    let result = bench.launcher.stream_sum(
        streams.addr(),
        gates.addr(),
        output.addr(),
        length,
        n_streams,
        scale,
    )?;
    let device = bench.dev.download(&output)?;
    let mut check = Check::new(format!("stream sum {n_streams} x {length}"));
    let reference = stream_sum_reference(&streams_host, &gates_host, length as usize, scale);
    check_rows(&mut check, "", &reference, &device);
    Ok(check.report(&bench.timing(&result, None)))
}

/// Activation buffers of one stream mixer.
struct MixerBuffers {
    normalised: DeviceBuffer<f32>,
    bottleneck: DeviceBuffer<f32>,
    gates: DeviceBuffer<f32>,
    output: DeviceBuffer<f32>,
}

/// Two stream mixers of a 35B-parameter model (4 streams of 2048, rank 256)
/// as one program over `tokens` tokens of random input: the first reads the
/// residual, and the second adds an output to it, with the weights that the
/// first has predicted, and reads the result.
///
/// The two write separate buffers, so that every stage can be compared with
/// the reference computed from the device's output of the preceding stages.
/// Only the bottleneck, which the activation overwrites, is compared after
/// two stages. The weights are such that the gates vary over the range of
/// the sigmoid.
fn stream_program_case(bench: &Bench, tokens: usize) -> Result<bool> {
    const WIDTH: u32 = 2048;
    const STREAMS: u32 = 4;
    const RANK: u32 = 256;
    const SCALE: f32 = 1.0 / STREAMS as f32;
    /// Bound of the derivative of SiLU.
    const SILU_SLOPE: f64 = 1.1;
    use RoutedCombination::Concatenate;
    let elements = WIDTH * STREAMS;
    let down_rows = (RANK + STREAMS).next_multiple_of(16);
    let down = ExpertMatrices::generate(bench, MatrixFormat::F16, down_rows, elements, 1)?;
    let up = ExpertMatrices::generate(bench, MatrixFormat::F16, elements, RANK, 1)?;
    let weight_bytes = 2 * (down.weight_bytes(1) + up.weight_bytes(1));

    let mut generator = XorShift(0x5899_65CC_7537_4CC3);
    let norm_host = generator.vector(elements as usize, 0.15);
    let norm = bench.dev.upload(&norm_host)?;
    let mut check = Check::new(format!("two stream mixers, {STREAMS} x {WIDTH}"));
    let mut cycles = Vec::new();
    for token in 0..tokens {
        down.evict(bench)?;
        up.evict(bench)?;
        let residual_host = random_streams(&mut generator, WIDTH, STREAMS);
        let part_host = generator.vector(WIDTH as usize, 2.0);
        let residual = bench.dev.upload(&residual_host)?;
        let part_output = bench.dev.upload(&part_host)?;
        let mut mixers = Vec::new();
        for _ in 0..2 {
            mixers.push(MixerBuffers {
                normalised: bench.nan_buffer(elements as usize)?,
                bottleneck: bench.nan_buffer(down_rows as usize)?,
                gates: bench.nan_buffer(elements as usize)?,
                output: bench.nan_buffer(WIDTH as usize)?,
            });
        }

        let mut program = bench.launcher.program();
        let mut addend = None;
        for buffers in &mixers {
            let (normalised, bottleneck, gates) = (
                buffers.normalised.addr(),
                buffers.bottleneck.addr(),
                buffers.gates.addr(),
            );
            program.stream_norm(
                &StreamNormBuffers {
                    residual: residual.addr(),
                    weight: norm.addr(),
                    output: normalised,
                    addend,
                },
                WIDTH,
                STREAMS,
                STREAM_NORM_EPSILON,
            )?;
            program.matvec(
                down.array.matrix,
                normalised,
                None,
                bottleneck,
                down_rows,
                elements,
            )?;
            program.scaled_silu(bottleneck, bottleneck, RANK, SCALE)?;
            program.matvec(up.array.matrix, bottleneck, None, gates, elements, RANK)?;
            program.stream_sum(
                normalised,
                gates,
                buffers.output.addr(),
                WIDTH,
                STREAMS,
                SCALE,
            )?;
            addend = Some(StreamAddend {
                vector: part_output.addr(),
                logits: bottleneck + u64::from(RANK) * 4,
                scale: SCALE,
            });
        }
        cycles.push(program.run()?.timing.execute_dur);

        let updated = bench.dev.download(&residual)?;
        let mut current = &residual_host;
        for (index, buffers) in mixers.iter().enumerate() {
            let context = |stage: &str| format!("token {token}, mixer {index}, {stage} ");
            let normalised = bench.dev.download(&buffers.normalised)?;
            let reference = stream_norm_reference(current, &norm_host, WIDTH as usize);
            check_rows(&mut check, &context("norm"), &reference, &normalised);

            let bottleneck = bench.dev.download(&buffers.bottleneck)?;
            let mut reference = down.reference(&[0], Concatenate, &normalised, None);
            for (value, tolerance) in &mut reference[..RANK as usize] {
                let x = *value * f64::from(SCALE);
                *value = x * sigmoid(x);
                *tolerance = SILU_SLOPE * f64::from(SCALE) * *tolerance
                    + SWIGLU_RELATIVE_TOLERANCE * x.abs();
            }
            check_rows(&mut check, &context("bottleneck"), &reference, &bottleneck);

            let gates = bench.dev.download(&buffers.gates)?;
            let reference = up.reference(&[0], Concatenate, &bottleneck[..RANK as usize], None);
            check_rows(&mut check, &context("gates"), &reference, &gates);

            let output = bench.dev.download(&buffers.output)?;
            let reference = stream_sum_reference(&normalised, &gates, WIDTH as usize, SCALE);
            check_rows(&mut check, &context("sum"), &reference, &output);

            if index == 0 {
                let logits = &bottleneck[RANK as usize..][..STREAMS as usize];
                let reference = stream_update_reference(&residual_host, &part_host, logits, SCALE);
                check_rows(&mut check, &context("update"), &reference, &updated);
                current = &updated;
            }
        }
    }
    let median_cycles = median(&mut cycles);
    Ok(check.report(&format!(
        "{tokens} tokens, median {median_cycles} cycles{}",
        bench.rates(weight_bytes, median_cycles)
    )))
}

// ---------------------------------------------------------------------------
// Injection of an n-gram embedding
// ---------------------------------------------------------------------------

/// The least magnitude of a score of which the gate takes the root.
const SMALLEST_SCORE: f64 = 1e-6;

/// Bound, in units of the roundoff, of the error of a score relative to the
/// sum of the magnitudes of its products: at most `length / 512 + 1`
/// roundings in each lane of a Minion on streams of 2048, those of the
/// reductions over 16 lanes and 32 Minions, and those of the factors.
const SCORE_ROUNDINGS: f64 = 64.0;

/// The gate of an n-gram embedding for one stream, and its tolerance: the
/// greatest change of the gate over the error of the score, and the error of
/// the sigmoid. The gate of a score that is the sum of zeros is one half,
/// without tolerance.
fn ngram_gate_reference(key: &[f32], query: &[f32], key_norm: &[f32]) -> (f64, f64) {
    let length = key.len() as f64;
    let squares: f64 = key.iter().map(|&k| f64::from(k).powi(2)).sum();
    let factor = 1.0 / (length * (squares / length + f64::from(STREAM_NORM_EPSILON))).sqrt();
    let (mut sum, mut magnitude) = (0.0_f64, 0.0_f64);
    for ((&key, &query), &weight) in key.iter().zip(query).zip(key_norm) {
        let product = f64::from(key) * f64::from(weight) * f64::from(query);
        sum += product;
        magnitude += product.abs();
    }
    if magnitude == 0.0 {
        return (0.5, 0.0);
    }
    let gate = |score: f64| sigmoid(score.abs().max(SMALLEST_SCORE).sqrt().copysign(score));
    let score = sum * factor;
    let score_error = RMS_NORM_RELATIVE_TOLERANCE * score.abs()
        + SCORE_ROUNDINGS * F32_UNIT_ROUNDOFF * magnitude * factor;
    let expected = gate(score);
    let change = [score - score_error, score + score_error]
        .map(|score| (gate(score) - expected).abs())
        .into_iter()
        .fold(0.0, f64::max);
    (expected, change + SWIGLU_RELATIVE_TOLERANCE * expected)
}

/// Compares the gates, of which each fills the first eight elements of its
/// line, and the normalised gated values with their references; the latter
/// from the device's gates. `projections` holds the keys and then the value.
fn check_ngram_gate(
    check: &mut Check,
    context: &str,
    projections: &[f32],
    queries: &[f32],
    [key_norm, convolution_norm]: [&[f32]; 2],
    gates: &[f32],
    output: &[f32],
) {
    let (keys, value) = projections.split_at(queries.len());
    let length = value.len();
    let squares: f64 = value.iter().map(|&v| f64::from(v).powi(2)).sum();
    let mean_square = squares / length as f64;
    for (stream, key) in keys.chunks_exact(length).enumerate() {
        let elements = stream * length..(stream + 1) * length;
        let (expected, tolerance) =
            ngram_gate_reference(key, &queries[elements.clone()], &key_norm[elements.clone()]);
        let line = &gates[ngram_gate_offset(stream as u32) as usize / 4..][..8];
        for (lane, &gate) in line.iter().enumerate() {
            let what = || format!("{context}gate of stream {stream}, lane {lane}");
            check.near(what, expected, gate, tolerance);
        }
        let gate = f64::from(line[0]);
        let factor = gate / (gate * gate * mean_square + f64::from(STREAM_NORM_EPSILON)).sqrt();
        let reference: Vec<(f64, f64)> = value
            .iter()
            .zip(&convolution_norm[elements.clone()])
            .map(|(&value, &weight)| {
                let expected = f64::from(value) * factor * f64::from(weight);
                let tolerance = RMS_NORM_RELATIVE_TOLERANCE * expected.abs() + 1e-30;
                (expected, tolerance)
            })
            .collect();
        let context = format!("{context}gated value of stream {stream}, ");
        check_rows(check, &context, &reference, &output[elements]);
    }
}

/// The gate of an n-gram embedding for `n_streams` streams of `length`. The
/// queries of stream 0 are zero; those of streams 1 and 2 are proportional to
/// the weighted keys, with either sign, so that their gates saturate.
fn ngram_gate_case(bench: &Bench, length: u32, n_streams: u32) -> Result<bool> {
    let stream_length = length as usize;
    let elements = stream_length * n_streams as usize;
    let mut generator =
        XorShift(0x5899_65CC_7537_4CC3 ^ u64::from(length) ^ (u64::from(n_streams) << 32));
    let mut projections_host = random_streams(&mut generator, length, n_streams);
    projections_host.extend(generator.vector(stream_length, 2.0));
    let key_norm_host = generator.vector(elements, 1.5);
    let convolution_norm_host = generator.vector(elements, 1.5);
    let mut queries_host = generator.vector(elements, 1.5);
    queries_host[..stream_length].fill(0.0);
    let saturating = 2000.0 / (length as f32).sqrt();
    for (stream, scale) in [(1, saturating), (2, -saturating)] {
        for index in stream * stream_length..(stream + 1) * stream_length {
            queries_host[index] = scale * projections_host[index] * key_norm_host[index];
        }
    }

    let projections = bench.dev.upload(&projections_host)?;
    let queries = bench.dev.upload(&queries_host)?;
    let key_norm = bench.dev.upload(&key_norm_host)?;
    let convolution_norm = bench.dev.upload(&convolution_norm_host)?;
    let gates = bench.nan_buffer(ngram_gate_offset(n_streams) as usize / 4)?;
    let output = bench.nan_buffer(elements)?;
    let result = bench.launcher.ngram_gate(
        &NgramGateBuffers {
            projections: projections.addr(),
            queries: queries.addr(),
            key_norm: key_norm.addr(),
            convolution_norm: convolution_norm.addr(),
            gates: gates.addr(),
            output: output.addr(),
        },
        length,
        n_streams,
        STREAM_NORM_EPSILON,
    )?;
    let mut check = Check::new(format!("ngram gate {n_streams} x {length}"));
    check_ngram_gate(
        &mut check,
        "",
        &projections_host,
        &queries_host,
        [&key_norm_host, &convolution_norm_host],
        &bench.dev.download(&gates)?,
        &bench.dev.download(&output)?,
    );
    Ok(check.report(&bench.timing(&result, None)))
}

/// Host reference of the dilated convolution of an injection, with the rows
/// of the tokens of the current sequence.
struct DilatedConvolutionReference {
    convolution: NgramConvolution,
    /// The weights by tap, as on the device.
    weights: Vec<f32>,
    history: Vec<Vec<f32>>,
}

impl DilatedConvolutionReference {
    /// Appends `row` as that of the token at `position`, and returns `x_s +
    /// (g_s v + silu(convolution))` for the streams `x_s`, given with their
    /// tolerances, with the tolerance of each element.
    fn step(
        &mut self,
        position: u32,
        row: &[f32],
        residual: &[(f64, f64)],
        value: &[f32],
        gates: &[f32],
    ) -> Vec<(f64, f64)> {
        /// Bound of the derivative of SiLU.
        const SILU_SLOPE: f64 = 1.1;
        self.history.truncate(position as usize);
        self.history.push(row.to_vec());
        let mut sums = vec![(0.0_f64, 0.0_f64); row.len()];
        let taps = self.weights.chunks_exact(row.len()).rev();
        let rows = self.history.iter().rev();
        for (weights, row) in taps.zip(rows.step_by(self.convolution.dilation as usize)) {
            for ((sum, magnitude), (&weight, &element)) in
                sums.iter_mut().zip(weights.iter().zip(row))
            {
                let product = f64::from(weight) * f64::from(element);
                *sum += product;
                *magnitude += product.abs();
            }
        }
        residual
            .iter()
            .zip(sums)
            .enumerate()
            .map(
                |(index, (&(residual, residual_tolerance), (sum, magnitude)))| {
                    let stream = (index / value.len()) as u32;
                    let gate = gates[ngram_gate_offset(stream) as usize / 4];
                    let gated = f64::from(gate) * f64::from(value[index % value.len()]);
                    let activated = sum * sigmoid(sum);
                    let terms = residual.abs() + gated.abs() + activated.abs();
                    let tolerance = residual_tolerance
                        + SILU_SLOPE * CONVOLUTION_RELATIVE_TOLERANCE * magnitude
                        + SWIGLU_RELATIVE_TOLERANCE * activated.abs()
                        + 4.0 * F32_UNIT_ROUNDOFF * terms;
                    (residual + gated + activated, tolerance)
                },
            )
            .collect()
    }
}

/// The addition of a gated value and of its convolution to `n_streams`
/// streams of `length`, over a sequence of `tokens` positions and the start
/// of a second one. The ring initially holds NaN, so that a read of a row not
/// yet written fails the check.
fn ngram_inject_case(
    bench: &Bench,
    length: u32,
    n_streams: u32,
    convolution: NgramConvolution,
    tokens: u32,
) -> Result<bool> {
    let NgramConvolution {
        kernel_length,
        dilation,
        ring_rows,
    } = convolution;
    let channels = length * n_streams;
    let elements = channels as usize;
    let mut generator =
        XorShift(0xE703_7ED1_A0B4_28DB ^ u64::from(channels) ^ (u64::from(kernel_length) << 32));
    let file_weights = generator.vector(elements * kernel_length as usize, 1.0);
    let packed = pack_convolution_kernel(&file_weights, kernel_length)?;
    let ring = bench.nan_buffer(elements * ring_rows as usize)?;
    let weights = bench.dev.upload(&packed)?;
    let mut reference = DilatedConvolutionReference {
        convolution,
        weights: packed,
        history: Vec::new(),
    };

    let mut check = Check::new(format!(
        "ngram inject {n_streams} x {length}, kernel {kernel_length}, dilation {dilation}"
    ));
    let mut cycles = Vec::new();
    for position in restarted_positions(tokens) {
        let row = generator.vector(elements, 2.0);
        bench.dev.upload_slice(
            &row,
            ring.addr() + convolution.row_offset(position, channels),
        )?;
        let residual_host = random_streams(&mut generator, length, n_streams);
        let value_host = generator.vector(length as usize, 2.0);
        // One gate in the eight elements of a vector register; the kernel
        // reads no others.
        let gates_host: Vec<f32> = (0..n_streams)
            .flat_map(|_| {
                let mut line = [f32::NAN; 16];
                line[..8].fill(generator.uniform().abs());
                line
            })
            .collect();
        let residual = bench.dev.upload(&residual_host)?;
        let value = bench.dev.upload(&value_host)?;
        let gates = bench.dev.upload(&gates_host)?;
        let result = bench.launcher.ngram_inject(
            &NgramInjectBuffers {
                residual: residual.addr(),
                value: value.addr(),
                gates: gates.addr(),
                ring: ring.addr(),
                weights: weights.addr(),
            },
            length,
            n_streams,
            &convolution,
            position,
        )?;
        cycles.push(result.timing.execute_dur);
        let exact: Vec<(f64, f64)> = residual_host.iter().map(|&x| (f64::from(x), 0.0)).collect();
        let expected = reference.step(position, &row, &exact, &value_host, &gates_host);
        let device = bench.dev.download(&residual)?;
        let context = format!("position {position}, ");
        check_rows(&mut check, &context, &expected, &device);
    }
    let runs = cycles.len();
    Ok(check.report(&format!(
        "{runs} tokens, median {} cycles",
        median(&mut cycles)
    )))
}

/// The injection of the n-gram embedding of a 35B-parameter model (2048
/// elements into 4 streams of 2048, a convolution of 4 weights at dilation 3)
/// as one program, over a sequence of `tokens` tokens of random input and the
/// start of a second one.
///
/// Every stage is compared with the reference computed from the device's
/// output of the preceding stages, except for the streams, which two stages
/// update in place. The synthetic weights reach 8e3, so that the error is to
/// be judged by its fraction of the tolerance.
fn ngram_program_case(bench: &Bench, tokens: u32) -> Result<bool> {
    const WIDTH: u32 = 2048;
    const STREAMS: u32 = 4;
    const INPUT_LENGTH: u32 = 2048;
    const SCALE: f32 = 1.0 / STREAMS as f32;
    const LOGITS: [f32; STREAMS as usize] = [-3.0, 0.5, 2.0, 9.0];
    let channels = WIDTH * STREAMS;
    let elements = channels as usize;
    let convolution = NgramConvolution::new(4, 3);
    let projection =
        ExpertMatrices::generate(bench, MatrixFormat::Q8_0, channels + WIDTH, INPUT_LENGTH, 1)?;
    projection.evict(bench)?;

    let mut generator = XorShift(0x1D8E_4E27_C47D_124F);
    let query_norm_host = generator.vector(elements, 1.5);
    let key_norm_host = generator.vector(elements, 1.5);
    let convolution_norm_host = generator.vector(elements, 1.5);
    let file_weights = generator.vector(elements * convolution.kernel_length as usize, 1.0);
    let packed = pack_convolution_kernel(&file_weights, convolution.kernel_length)?;
    let query_norm = bench.dev.upload(&query_norm_host)?;
    let key_norm = bench.dev.upload(&key_norm_host)?;
    let convolution_norm = bench.dev.upload(&convolution_norm_host)?;
    let weights = bench.dev.upload(&packed)?;
    let logits = bench.dev.upload(&LOGITS)?;
    let ring = bench.nan_buffer(elements * convolution.ring_rows as usize)?;
    bench.launcher.evict(
        ring.addr(),
        u64::from(convolution.ring_rows) * u64::from(channels) * 4,
    )?;
    let mut reference = DilatedConvolutionReference {
        convolution,
        weights: packed,
        history: Vec::new(),
    };

    let mut check = Check::new(format!("ngram injection, {STREAMS} x {WIDTH}"));
    let mut cycles = Vec::new();
    for position in restarted_positions(tokens) {
        let residual_host = random_streams(&mut generator, WIDTH, STREAMS);
        let part_host = generator.vector(WIDTH as usize, 2.0);
        let embedding_host = generator.vector(INPUT_LENGTH as usize, 1.0);
        let residual = bench.dev.upload(&residual_host)?;
        let part_output = bench.dev.upload(&part_host)?;
        let embedding = bench.dev.upload(&embedding_host)?;
        let queries = bench.nan_buffer(elements)?;
        let projections = bench.nan_buffer(elements + WIDTH as usize)?;
        let gates = bench.nan_buffer(ngram_gate_offset(STREAMS) as usize / 4)?;
        let row_offset = convolution.row_offset(position, channels);

        let mut program = bench.launcher.program();
        program.stream_norm(
            &StreamNormBuffers {
                residual: residual.addr(),
                weight: query_norm.addr(),
                output: queries.addr(),
                addend: Some(StreamAddend {
                    vector: part_output.addr(),
                    logits: logits.addr(),
                    scale: SCALE,
                }),
            },
            WIDTH,
            STREAMS,
            STREAM_NORM_EPSILON,
        )?;
        program.matvec(
            projection.array.matrix,
            embedding.addr(),
            None,
            projections.addr(),
            channels + WIDTH,
            INPUT_LENGTH,
        )?;
        program.ngram_gate(
            &NgramGateBuffers {
                projections: projections.addr(),
                queries: queries.addr(),
                key_norm: key_norm.addr(),
                convolution_norm: convolution_norm.addr(),
                gates: gates.addr(),
                output: ring.addr() + row_offset,
            },
            WIDTH,
            STREAMS,
            STREAM_NORM_EPSILON,
        )?;
        program.ngram_inject(
            &NgramInjectBuffers {
                residual: residual.addr(),
                value: projections.addr() + u64::from(channels) * 4,
                gates: gates.addr(),
                ring: ring.addr(),
                weights: weights.addr(),
            },
            WIDTH,
            STREAMS,
            &convolution,
            position,
        )?;
        cycles.push(program.run()?.timing.execute_dur);

        let context = |stage: &str| format!("position {position}, {stage} ");
        // The streams after the first stage, which the last overwrites.
        let updated = stream_update_reference(&residual_host, &part_host, &LOGITS, SCALE);
        let rounded: Vec<f32> = updated.iter().map(|&(x, _)| x as f32).collect();
        let mut expected = stream_norm_reference(&rounded, &query_norm_host, WIDTH as usize);
        for ((value, tolerance), &(x, x_tolerance)) in expected.iter_mut().zip(&updated) {
            // Besides the error of the element, that of the root mean square
            // of the stream: at most the root mean square of the tolerances
            // relative to it, here 5e-5.
            let factor = if x == 0.0 { 0.0 } else { (*value / x).abs() };
            *tolerance += factor * x_tolerance + RMS_NORM_RELATIVE_TOLERANCE * 4.0 * value.abs();
        }
        let queries = bench.dev.download(&queries)?;
        check_rows(&mut check, &context("queries"), &expected, &queries);

        let projections = bench.dev.download(&projections)?;
        let expected =
            projection.reference(&[0], RoutedCombination::Concatenate, &embedding_host, None);
        check_rows(&mut check, &context("projections"), &expected, &projections);

        let gates = bench.dev.download(&gates)?;
        let ring = bench.dev.download(&ring)?;
        let row = &ring[row_offset as usize / 4..][..elements];
        check_ngram_gate(
            &mut check,
            &context("gate:"),
            &projections,
            &queries,
            [&key_norm_host, &convolution_norm_host],
            &gates,
            row,
        );

        let value = &projections[elements..];
        let expected = reference.step(position, row, &updated, value, &gates);
        let device = bench.dev.download(&residual)?;
        check_rows(&mut check, &context("streams"), &expected, &device);
    }
    let runs = cycles.len();
    let median_cycles = median(&mut cycles);
    Ok(check.report(&format!(
        "{runs} tokens, median {median_cycles} cycles{}",
        bench.rates(projection.weight_bytes(1), median_cycles)
    )))
}

// ---------------------------------------------------------------------------
// Sparse attention
// ---------------------------------------------------------------------------

/// Epsilon of the normalisations of the indexer.
const INDEXER_EPSILON: f32 = 1e-6;

/// The cases of the block indexer and of attention over a selection.
fn sparse_attention_cases(bench: &Bench, outcomes: &mut Vec<bool>) -> Result<()> {
    // The indexer of a 35B-parameter model, and others of partial rotation;
    // the query is formed once more than `block_count` blocks are complete.
    for (query_heads, key_length, block_length, style, rotated_dimensions, tokens) in [
        (4, 128, 4, RopeStyle::Interleaved, 64, 21),
        (3, 48, 2, RopeStyle::Halves, 48, 37),
        (1, 16, 16, RopeStyle::Halves, 10, 50),
        (5, 80, 8, RopeStyle::Interleaved, 80, 35),
    ] {
        let shape = IndexerShape {
            query_heads,
            key_length,
            block_length,
            block_count: 2,
            context: 64,
            open_blocks: 1,
        };
        outcomes.push(index_append_case(
            bench,
            &shape,
            style,
            rotated_dimensions,
            tokens,
            0,
        )?);
    }

    // Context, block length, block count, position, and number of distinct
    // block keys, of which few give many equal scores.
    for (context, block_length, block_count, position, distinct_keys) in [
        (256, 4, 8, 34, 64),
        (256, 4, 8, 35, 64),
        (256, 4, 8, 36, 64),
        (256, 4, 8, 255, 64),
        (256, 2, 1, 200, 128),
        (1024, 16, 20, 1000, 5),
        (4096, 4, 512, 4094, 1024),
        (4096, 8, 100, 3000, 7),
        (32768, 4, 512, 32767, 8192),
    ] {
        let shape = IndexerShape {
            query_heads: 4,
            key_length: 128,
            block_length,
            block_count,
            context,
            open_blocks: 1,
        };
        outcomes.extend(block_selection_case(
            bench,
            &shape,
            position,
            distinct_keys,
        )?);
    }

    joined_product_cases(bench, outcomes)?;
    selected_attention_cases(bench, outcomes)?;
    if cfg!(not(feature = "emu")) {
        attention_divisions(bench, outcomes)?;
    }

    for (block_length, tokens) in [(4, 75), (2, 45), (16, 70)] {
        outcomes.push(sparse_attention_program_case(bench, block_length, tokens)?);
    }
    Ok(())
}

/// The masks of a selection over `context` positions of those for which
/// `is_attended` holds, as u32 words of two masks.
fn selection_masks(context: u32, block_length: u32, is_attended: impl Fn(u32) -> bool) -> Vec<u32> {
    let mut words = vec![0_u32; (selection_bytes(context, block_length) / 4) as usize];
    for position in (0..context).filter(|&position| is_attended(position)) {
        let offset = selection_mask_offset(position / DECODE_BLOCK, block_length) as u32;
        words[(offset / 4) as usize] |= 1 << (offset % 4 * 8 + position % DECODE_BLOCK);
    }
    words
}

/// The complete blocks of the token at `position`.
fn complete_blocks(shape: &IndexerShape, position: u32) -> u32 {
    (position + 1) / shape.block_length
}

/// The positions to which the token at `position` attends: those of the
/// `block_count` complete blocks of the greatest `scores`, the earlier one of
/// two with equal scores, and those of the incomplete last block.
fn attended_positions(shape: &IndexerShape, scores: &[f32], position: u32) -> Vec<u32> {
    let complete = complete_blocks(shape, position);
    let mut blocks: Vec<u32> = (0..complete).collect();
    if complete > shape.block_count {
        blocks.sort_by(|&a, &b| {
            scores[b as usize]
                .total_cmp(&scores[a as usize])
                .then(a.cmp(&b))
        });
        blocks.truncate(shape.block_count as usize);
        blocks.sort_unstable();
    }
    blocks
        .into_iter()
        .flat_map(|block| block * shape.block_length..(block + 1) * shape.block_length)
        .chain(complete * shape.block_length..position + 1)
        .collect()
}

/// `vector`, given with the tolerance of each element, normalised by its root
/// mean square, multiplied by `weights` and rotated at `position`; likewise
/// with tolerances.
fn rotated_reference(
    vector: &[(f64, f64)],
    weights: &[f32],
    style: RopeStyle,
    rotated_dimensions: usize,
    table: &[f32],
    position: u32,
) -> Vec<(f64, f64)> {
    let squares: f64 = vector.iter().map(|&(value, _)| value * value).sum();
    let factor = 1.0 / (squares / vector.len() as f64 + f64::from(INDEXER_EPSILON)).sqrt();
    let mut rotated: Vec<(f64, f64)> = vector
        .iter()
        .zip(weights)
        .map(|(&(value, tolerance), &weight)| {
            let scale = factor * f64::from(weight);
            let normalised = value * scale;
            (
                normalised,
                tolerance * scale.abs() + RMS_NORM_RELATIVE_TOLERANCE * normalised.abs(),
            )
        })
        .collect();
    let pairs = rotated_dimensions / 2;
    let row = &table[position as usize * rotated_dimensions..][..rotated_dimensions];
    for pair in 0..pairs {
        let (first, second) = match style {
            RopeStyle::Interleaved => (2 * pair, 2 * pair + 1),
            RopeStyle::Halves => (pair, pair + pairs),
        };
        let (cosine, sine) = (f64::from(row[2 * pair]), f64::from(row[2 * pair + 1]));
        let ((x0, t0), (x1, t1)) = (rotated[first], rotated[second]);
        // Two products and a sum, each rounded.
        let combine = |a: f64, b: f64| {
            let rounding = 2.0 * F32_UNIT_ROUNDOFF * ((x0 * a).abs() + (x1 * b).abs());
            (x0 * a + x1 * b, t0 * a.abs() + t1 * b.abs() + rounding)
        };
        rotated[first] = combine(cosine, -sine);
        rotated[second] = combine(sine, cosine);
    }
    rotated
}

/// Host reference of an indexer over a sequence of tokens.
struct IndexerReference {
    shape: IndexerShape,
    style: RopeStyle,
    rotated_dimensions: u32,
    table: Vec<f32>,
    key_norm: Vec<f32>,
    query_norm: Vec<f32>,
    /// Keys of the tokens of the present block.
    open_keys: Vec<Vec<f32>>,
    /// Block keys in the layout of the device, with their tolerances; NaN
    /// where none has been appended.
    block_keys: Vec<(f64, f64)>,
}

impl IndexerReference {
    fn new(
        generator: &mut XorShift,
        shape: IndexerShape,
        style: RopeStyle,
        rotated_dimensions: u32,
    ) -> Self {
        let key_length = shape.key_length as usize;
        Self {
            shape,
            style,
            rotated_dimensions,
            table: conventional_rope_table(rotated_dimensions, shape.context),
            key_norm: generator.vector(key_length, 1.5),
            query_norm: generator.vector(key_length, 1.5),
            open_keys: Vec::new(),
            block_keys: vec![(f64::NAN, 0.0); (shape.block_key_bytes() / 4) as usize],
        }
    }

    fn rotated(&self, vector: &[(f64, f64)], weights: &[f32], position: u32) -> Vec<(f64, f64)> {
        rotated_reference(
            vector,
            weights,
            self.style,
            self.rotated_dimensions as usize,
            &self.table,
            position,
        )
    }

    /// Appends the token at `position`; returns its rotated query, of which
    /// the device forms none while every complete block is chosen.
    fn step(&mut self, position: u32, key: &[f32], query: &[f32]) -> Option<Vec<(f64, f64)>> {
        let shape = self.shape;
        let block_length = shape.block_length as usize;
        self.open_keys
            .truncate((position % shape.block_length) as usize);
        self.open_keys.push(key.to_vec());
        if self.open_keys.len() == block_length {
            let mean: Vec<(f64, f64)> = (0..shape.key_length as usize)
                .map(|dimension| {
                    let (mut sum, mut magnitude) = (0.0, 0.0);
                    for row in &self.open_keys {
                        sum += f64::from(row[dimension]);
                        magnitude += f64::from(row[dimension]).abs();
                    }
                    let rows = block_length as f64;
                    (sum / rows, F32_UNIT_ROUNDOFF * magnitude)
                })
                .collect();
            let block = position / shape.block_length;
            let first_position = block * shape.block_length;
            let block_key = self.rotated(&mean, &self.key_norm, first_position);
            for (dimension, &element) in block_key.iter().enumerate() {
                let index = block_key_index(block, dimension as u32, shape.key_length);
                self.block_keys[index as usize] = element;
            }
        }
        (complete_blocks(&shape, position) > shape.block_count).then(|| {
            query
                .chunks_exact(shape.key_length as usize)
                .flat_map(|head| {
                    let head: Vec<_> = head.iter().map(|&value| (f64::from(value), 0.0)).collect();
                    self.rotated(&head, &self.query_norm, position)
                })
                .collect()
        })
    }

    /// Compares the block keys of the device: each appended one near its
    /// reference, and every other unwritten.
    fn check_block_keys(&self, check: &mut Check, context: &str, device: &[f32]) {
        for (index, (&(expected, tolerance), &value)) in
            self.block_keys.iter().zip(device).enumerate()
        {
            if expected.is_nan() {
                check.exact(|| format!("{context}block key {index}"), f32::NAN, value);
            } else {
                check.near(
                    || format!("{context}block key {index}"),
                    expected,
                    value,
                    tolerance + 1e-30,
                );
            }
        }
    }
}

/// Device buffers of an indexer, its state filled with NaN and evicted.
struct IndexerBuffers {
    key: DeviceBuffer<f32>,
    query: DeviceBuffer<f32>,
    block_keys: DeviceBuffer<f32>,
    rotated_query: DeviceBuffer<f32>,
    append: IndexAppendBuffers,
}

impl IndexerBuffers {
    fn new(bench: &Bench, reference: &IndexerReference) -> Result<Self> {
        let shape = &reference.shape;
        let table = bench.dev.upload(&reference.table)?;
        let key = bench.nan_buffer(shape.key_length as usize)?;
        let query = bench.nan_buffer(shape.query_elements() as usize)?;
        let rotated_query = bench.nan_buffer(shape.query_elements() as usize)?;
        let open_keys = bench.nan_buffer((shape.open_key_bytes() / 4) as usize)?;
        let block_keys = bench.nan_buffer((shape.block_key_bytes() / 4) as usize)?;
        bench
            .launcher
            .evict(open_keys.addr(), shape.open_key_bytes())?;
        bench
            .launcher
            .evict(block_keys.addr(), shape.block_key_bytes())?;
        let append = IndexAppendBuffers {
            key: key.addr(),
            query: query.addr(),
            key_norm: bench.dev.upload(&reference.key_norm)?.addr(),
            query_norm: bench.dev.upload(&reference.query_norm)?.addr(),
            rope_table: DeviceRegion {
                addr: table.addr(),
                size: table.byte_len() as u64,
            },
            open_keys: open_keys.addr(),
            block_keys: block_keys.addr(),
            rotated_query: rotated_query.addr(),
        };
        Ok(Self {
            key,
            query,
            block_keys,
            rotated_query,
            append,
        })
    }
}

/// Appends a sequence of `tokens` tokens, and without withdrawn tokens the
/// first block of a second one, to an indexer, checking the rotated query of each token and the block keys
/// of each block.
///
/// Before each token, `withdrawn` others are appended from its position on, as
/// far as the context reaches, which the reference does not receive: the first
/// token of the sequence at any of these positions replaces them.
fn index_append_case(
    bench: &Bench,
    shape: &IndexerShape,
    style: RopeStyle,
    rotated_dimensions: u32,
    tokens: u32,
    withdrawn: u32,
) -> Result<bool> {
    let mut generator = XorShift(0x5851_F42D_4C95_7F2D ^ u64::from(shape.key_length));
    let mut reference = IndexerReference::new(&mut generator, *shape, style, rotated_dimensions);
    let buffers = IndexerBuffers::new(bench, &reference)?;
    let query_elements = shape.query_elements() as usize;
    let unwritten = vec![f32::NAN; query_elements];

    let mut check = Check::new(format!(
        "index append {} x {}, blocks of {}{}",
        shape.query_heads,
        shape.key_length,
        shape.block_length,
        if withdrawn == 0 { "" } else { ", withdrawals" }
    ));
    let append = |position, key: &[f32], query: &[f32]| {
        bench.dev.write_buffer(&buffers.key, key)?;
        bench.dev.write_buffer(&buffers.query, query)?;
        bench.dev.write_buffer(&buffers.rotated_query, &unwritten)?;
        bench.launcher.index_append(
            shape,
            style,
            rotated_dimensions,
            &buffers.append,
            INDEXER_EPSILON,
            position,
        )
    };
    let mut cycles = Vec::new();
    // The tokens withdrawn from a second sequence would replace blocks of the
    // first that the reference retains.
    let restarted = if withdrawn == 0 {
        shape.block_length
    } else {
        0
    };
    for position in (0..tokens).chain(0..restarted) {
        for position in (position..shape.context).take(withdrawn as usize) {
            let key = generator.vector(shape.key_length as usize, 2.0);
            let query = generator.vector(query_elements, 2.0);
            append(position, &key, &query)?;
        }
        let key = generator.vector(shape.key_length as usize, 2.0);
        let query = generator.vector(query_elements, 2.0);
        let result = append(position, &key, &query)?;
        cycles.push(result.timing.execute_dur);

        let expected = reference
            .step(position, &key, &query)
            .unwrap_or_else(|| vec![(f64::NAN, 0.0); query_elements]);
        let device = bench.dev.download(&buffers.rotated_query)?;
        for (index, (&(expected, tolerance), &value)) in expected.iter().zip(&device).enumerate() {
            let what = || format!("position {position}, query element {index}");
            if expected.is_nan() {
                check.exact(what, f32::NAN, value);
            } else {
                check.near(what, expected, value, tolerance + 1e-30);
            }
        }
        if (position + 1).is_multiple_of(shape.block_length) {
            let mut device = bench.dev.download(&buffers.block_keys)?;
            if withdrawn != 0 {
                // Those of blocks not yet complete are of withdrawn tokens.
                for (value, &(expected, _)) in device.iter_mut().zip(&reference.block_keys) {
                    if expected.is_nan() {
                        *value = f32::NAN;
                    }
                }
            }
            reference.check_block_keys(&mut check, &format!("position {position}, "), &device);
        }
    }
    let runs = cycles.len();
    Ok(check.report(&format!(
        "{runs} tokens, {style:?}, {rotated_dimensions} rotated, median {} cycles",
        median(&mut cycles)
    )))
}

/// Compares the block scores `device` of the token at `position` with those of
/// the rotated query and the block keys given. While every complete block is
/// chosen none is written, and `unwritten` is the former content.
fn check_block_scores(
    check: &mut Check,
    shape: &IndexerShape,
    position: u32,
    query: &[f32],
    block_keys: &[f32],
    unwritten: &[f32],
    device: &[f32],
) {
    let complete = complete_blocks(shape, position) as usize;
    let written = if complete > shape.block_count as usize {
        complete.next_multiple_of(DECODE_BLOCK as usize)
    } else {
        0
    };
    // The products and additions of each lane of an accumulator, and the
    // additions of the accumulators and heads.
    let roundings = f64::from(shape.key_length + shape.query_heads + 2);
    for (block, (&value, &former)) in device.iter().zip(unwritten).enumerate() {
        let what = || format!("position {position}, score of block {block}");
        if block >= written {
            check.exact(what, former, value);
        } else if block >= complete {
            check.exact(what, -1.0, value);
        } else {
            let (mut score, mut magnitude) = (0.0, 0.0);
            for head in query.chunks_exact(shape.key_length as usize) {
                let mut product = 0.0;
                for (dimension, &element) in head.iter().enumerate() {
                    let index = block_key_index(block as u32, dimension as u32, shape.key_length);
                    let term = f64::from(element) * f64::from(block_keys[index as usize]);
                    product += term;
                    magnitude += term.abs();
                }
                score += product.max(0.0);
            }
            check.near(
                what,
                score,
                value,
                roundings * F32_UNIT_ROUNDOFF * magnitude,
            );
        }
    }
}

/// Compares the masks `device` with those of the positions `attended` by the
/// token at `position`; the lines beyond that of the token must hold `former`.
fn check_selection(
    check: &mut Check,
    shape: &IndexerShape,
    position: u32,
    attended: &[u32],
    former: &[u32],
    device: &[u32],
) {
    let mut is_attended = vec![false; shape.context as usize];
    for &position in attended {
        is_attended[position as usize] = true;
    }
    let expected = selection_masks(shape.context, shape.block_length, |position| {
        is_attended[position as usize]
    });
    let written = (selection_bytes(position + 1, shape.block_length) / 4) as usize;
    for (index, &word) in device.iter().enumerate() {
        let expected = if index < written {
            expected[index]
        } else {
            former[index]
        };
        check.exact_word(
            || format!("position {position}, mask word {index}"),
            expected,
            word,
        );
    }
}

/// The scores of the blocks for the token at `position`, of random queries and
/// of block keys among which `distinct_keys` differ, and the selection by
/// those scores. The keys of the blocks that are not complete are NaN.
/// Returns the outcomes of the two checks.
fn block_selection_case(
    bench: &Bench,
    shape: &IndexerShape,
    position: u32,
    distinct_keys: u32,
) -> Result<[bool; 2]> {
    const UNWRITTEN_MASKS: u32 = 0xA5A5_A5A5;
    let complete = complete_blocks(shape, position);
    let key_length = shape.key_length as usize;
    let mut generator = XorShift(0x1405_7B7E_F767_814F ^ u64::from(position));
    let query = generator.vector(shape.query_elements() as usize, 1.0);
    let keys = generator.vector(distinct_keys as usize * key_length, 1.0);
    let mut block_keys = vec![f32::NAN; (shape.block_key_bytes() / 4) as usize];
    for block in 0..complete {
        let key = &keys[(block % distinct_keys) as usize * key_length..][..key_length];
        for (dimension, &element) in key.iter().enumerate() {
            let index = block_key_index(block, dimension as u32, shape.key_length);
            block_keys[index as usize] = element;
        }
    }
    let unwritten_scores = vec![f32::NAN; (shape.selection_bytes() / 4) as usize];
    let unwritten_masks = vec![UNWRITTEN_MASKS; unwritten_scores.len()];
    let scores = bench.dev.upload(&unwritten_scores)?;
    let selection = bench.dev.upload(&unwritten_masks)?;
    let buffers = BlockSelectBuffers {
        rotated_query: bench.dev.upload(&query)?.addr(),
        block_keys: bench.dev.upload(&block_keys)?.addr(),
        scores: scores.addr(),
        selection: selection.addr(),
    };
    let detail = format!("{} of {complete} blocks", shape.block_count.min(complete));

    let result = bench.launcher.block_scores(shape, &buffers, position)?;
    let device_scores = bench.dev.download(&scores)?;
    let name = format!("{complete} blocks of {}", shape.block_length);
    let mut check = Check::new(format!("block scores, {name}"));
    check_block_scores(
        &mut check,
        shape,
        position,
        &query,
        &block_keys,
        &unwritten_scores,
        &device_scores,
    );
    let read_bytes = (complete > shape.block_count)
        .then(|| u64::from(complete.next_multiple_of(DECODE_BLOCK)) * key_length as u64 * 4);
    let scores_passed = check.report(&bench.timing(&result, read_bytes));

    let result = bench.launcher.block_select(shape, &buffers, position)?;
    let mut check = Check::new(format!("block selection, {name}"));
    check_selection(
        &mut check,
        shape,
        position,
        &attended_positions(shape, &device_scores, position),
        &unwritten_masks,
        &bench.dev.download(&selection)?,
    );
    let selection_passed = check.report(&format!("{detail}, {}", bench.timing(&result, None)));
    Ok([scores_passed, selection_passed])
}

/// Attention with its positions divided into chunks of several lengths, for
/// the policy of [`decode_attention_chunk_blocks`]: the median cycle count of
/// each division over [`DIVISION_RUNS`] launches, whose outputs are checked.
fn attention_divisions(bench: &Bench, outcomes: &mut Vec<bool>) -> Result<()> {
    use AttentionSplitPolicy::{Auto, ChunkBlocks};
    use KvCacheFormat::{F16, F32};
    /// Launches of each division.
    const DIVISION_RUNS: usize = if cfg!(feature = "emu") { 1 } else { 5 };
    /// Greatest number of positions; the emulator, which has no timing, checks
    /// the outputs of the shorter shapes alone.
    const GREATEST_POSITIONS: u32 = if cfg!(feature = "emu") { 500 } else { 2000 };
    for (query_heads, kv_heads, head_dim, positions, cache_format) in [
        (14, 2, 64, 250, F16),
        (14, 2, 64, 500, F16),
        (14, 2, 64, 1000, F16),
        (12, 2, 128, 500, F16),
        (12, 2, 128, 1000, F16),
        (32, 8, 128, 250, F16),
        (32, 8, 128, 500, F16),
        (32, 8, 128, 500, F32),
        (32, 8, 128, 2000, F16),
        (16, 2, 256, 250, F16),
        (16, 2, 256, 500, F16),
        (16, 2, 256, 2000, F16),
    ]
    .into_iter()
    .filter(|&(_, _, _, positions, _)| positions <= GREATEST_POSITIONS)
    {
        let shape = HeadShape {
            query_heads,
            kv_heads,
            head_dim,
            context: 2048,
            cache_format,
        };
        let operands = AttentionOperands::new(bench, &shape, positions)?;
        let chosen =
            decode_attention_chunk_blocks(query_heads, kv_heads, positions, bench.n_shires);
        let name = format!(
            "attention {query_heads}:{kv_heads} d {head_dim}, {positions} positions, {cache_format:?}"
        );
        let mut medians = Vec::new();
        for chunk_blocks in [1, 2, 3, 4, 6, 8] {
            bench
                .launcher
                .set_attention_split_policy(ChunkBlocks(chunk_blocks));
            let mut cycles = Vec::with_capacity(DIVISION_RUNS);
            let mut passed = true;
            for _ in 0..DIVISION_RUNS {
                let output = bench.nan_buffer(shape.query_elements() as usize)?;
                let result = operands.attend(bench, &shape, positions, output.addr())?;
                let device = bench.dev.download(&output)?;
                passed &= operands.check(&name, &shape, &device).failures == 0;
                cycles.push(result.timing.execute_dur);
            }
            outcomes.push(passed);
            let mark = if chunk_blocks == chosen { "*" } else { "" };
            let verdict = if passed { "" } else { " FAIL" };
            medians.push(format!(
                "{chunk_blocks}{mark}: {}{verdict}",
                median(&mut cycles)
            ));
        }
        println!(
            "  {name}, cycles by blocks per chunk (* automatic): {}",
            medians.join(", ")
        );
    }
    bench.launcher.set_attention_split_policy(Auto);
    Ok(())
}

/// Attention over selected positions.
fn selected_attention_cases(bench: &Bench, outcomes: &mut Vec<bool>) -> Result<()> {
    use AttentionSplitPolicy::{Auto, ChunkBlocks, Unsplit};
    use KvCacheFormat::{F16, F32};
    /// The blocks selected.
    type Selects = fn(u32) -> bool;
    // Runs of several lengths; a few blocks far apart; every block; those of
    // the first 128 positions, which leaves the later chunks empty; and none
    // but the incomplete last one.
    let patterns: [(&str, Selects); 5] = [
        ("runs", |block| block * block % 7 < 3),
        ("sparse", |block| block % 37 == 5),
        ("all", |_| true),
        ("first", |block| block < 8),
        ("last", |_| false),
    ];
    for (query_heads, kv_heads, head_dim, context, positions, block_length, cache_format) in [
        (14, 2, 64, 1024, 999, 4, F32),
        (12, 2, 128, 1024, 1001, 16, F16),
        (8, 2, 80, 512, 511, 2, F16),
        (32, 8, 128, 512, 509, 8, F32),
    ] {
        let shape = HeadShape {
            query_heads,
            kv_heads,
            head_dim,
            context,
            cache_format,
        };
        for (pattern, selects) in patterns {
            let operands =
                AttentionOperands::selected(bench, &shape, positions, block_length, selects)?;
            for policy in [Auto, Unsplit, ChunkBlocks(3)] {
                bench.launcher.set_attention_split_policy(policy);
                let output = bench.nan_buffer(shape.query_elements() as usize)?;
                let result = operands.attend(bench, &shape, positions, output.addr())?;
                let device = bench.dev.download(&output)?;
                let name = format!(
                    "selected {query_heads}:{kv_heads} d {head_dim}, {pattern}, {policy:?}"
                );
                let attended = operands.attended.len();
                outcomes.push(operands.check(&name, &shape, &device).report(&format!(
                    "{attended} of {positions}, {}",
                    bench.timing(&result, None)
                )));
            }
        }
    }
    bench.launcher.set_attention_split_policy(Auto);

    // The attention of a 35B-parameter model over 2048 positions, in one run
    // without a selection, and in 512 blocks among 8192.
    let shape = HeadShape {
        query_heads: 16,
        kv_heads: 2,
        head_dim: 256,
        context: 32768,
        cache_format: F16,
    };
    outcomes.push(attention_case(
        bench,
        "attention 16:2 d 256, 2048 of 32768",
        &shape,
        2048,
    )?);
    let operands =
        AttentionOperands::selected(bench, &shape, 32768, 4, |block| block * 7 % 16 == 3)?;
    let output = bench.nan_buffer(shape.query_elements() as usize)?;
    let result = operands.attend(bench, &shape, 32768, output.addr())?;
    let device = bench.dev.download(&output)?;
    let attended = operands.attended.len();
    outcomes.push(
        operands
            .check("selected 16:2 d 256, blocks of 4", &shape, &device)
            .report(&format!(
                "{attended} of 32768, {}",
                bench.timing(&result, None)
            )),
    );
    Ok(())
}

/// The indexer of a sparse attention and the attention over the positions that
/// it selects, as one program for each token of a sequence of random
/// projections and of the start of a second one. Every stage is compared with
/// the reference computed from the device's output of the preceding stages.
fn sparse_attention_program_case(bench: &Bench, block_length: u32, tokens: u32) -> Result<bool> {
    const ROTATED_DIMENSIONS: u32 = 32;
    const STYLE: RopeStyle = RopeStyle::Interleaved;
    let heads = HeadShape {
        query_heads: 14,
        kv_heads: 2,
        head_dim: 64,
        context: 128,
        cache_format: KvCacheFormat::F32,
    };
    let shape = IndexerShape {
        query_heads: 4,
        key_length: 32,
        block_length,
        block_count: 2,
        context: heads.context,
        open_blocks: 1,
    };
    let scale = 1.0 / (heads.head_dim as f32).sqrt();
    let mut generator = XorShift(0x8538_ECB5_BD45_6EA3 ^ u64::from(block_length));
    let mut reference = IndexerReference::new(&mut generator, shape, STYLE, ROTATED_DIMENSIONS);
    let indexer = IndexerBuffers::new(bench, &reference)?;
    let mut device_scores = vec![f32::NAN; (shape.selection_bytes() / 4) as usize];
    let mut device_masks = vec![0_u32; device_scores.len()];
    let scores = bench.dev.upload(&device_scores)?;
    let selection = bench.dev.upload(&device_masks)?;
    let select = BlockSelectBuffers {
        rotated_query: indexer.rotated_query.addr(),
        block_keys: indexer.block_keys.addr(),
        scores: scores.addr(),
        selection: selection.addr(),
    };
    let query_elements = heads.query_elements() as usize;
    let qkv = bench.nan_buffer(heads.qkv_elements() as usize)?;
    let key_cache = bench.nan_buffer(cache_elements(&heads))?;
    let value_cache = bench.nan_buffer(cache_elements(&heads))?;
    let output = bench.nan_buffer(query_elements)?;
    let append = RopeAppendBuffers {
        qkv: qkv.addr(),
        rope_table: indexer.append.rope_table,
        key_cache: key_cache.addr(),
        value_cache: value_cache.addr(),
    };
    let attention = DecodeAttentionBuffers {
        query: qkv.addr(),
        key_cache: key_cache.addr(),
        value_cache: value_cache.addr(),
        output: output.addr(),
        workspace: bench.attention_workspace(&heads)?,
        selection: Some(PositionSelection {
            masks: selection.addr(),
            block_length,
        }),
    };

    let mut check = Check::new(format!("sparse attention, blocks of {block_length}"));
    let mut cycles = Vec::new();
    for position in restarted_positions(tokens) {
        let key = generator.vector(shape.key_length as usize, 2.0);
        let query = generator.vector(shape.query_elements() as usize, 2.0);
        bench.dev.write_buffer(&indexer.key, &key)?;
        bench.dev.write_buffer(&indexer.query, &query)?;
        let projections = generator.vector(heads.qkv_elements() as usize, 2.0);
        bench.dev.write_buffer(&qkv, &projections)?;

        let mut program = bench.launcher.program();
        program.index_append(
            &shape,
            STYLE,
            ROTATED_DIMENSIONS,
            &indexer.append,
            INDEXER_EPSILON,
            position,
        )?;
        program.block_scores(&shape, &select, position)?;
        program.block_select(&shape, &select, position)?;
        program.rope_append(&heads, STYLE, ROTATED_DIMENSIONS, &append, position)?;
        program.attention(&heads, position + 1, scale, &attention)?;
        cycles.push(program.run()?.timing.execute_dur);

        let context = format!("position {position}, ");
        let rotated_query = bench.dev.download(&indexer.rotated_query)?;
        if let Some(expected) = reference.step(position, &key, &query) {
            check_rows(
                &mut check,
                &format!("{context}query "),
                &expected,
                &rotated_query,
            );
        }
        let block_keys = bench.dev.download(&indexer.block_keys)?;
        reference.check_block_keys(&mut check, &context, &block_keys);
        let former_scores = core::mem::replace(&mut device_scores, bench.dev.download(&scores)?);
        check_block_scores(
            &mut check,
            &shape,
            position,
            &rotated_query,
            &block_keys,
            &former_scores,
            &device_scores,
        );
        let attended = attended_positions(&shape, &device_scores, position);
        let former_masks = core::mem::replace(&mut device_masks, bench.dev.download(&selection)?);
        check_selection(
            &mut check,
            &shape,
            position,
            &attended,
            &former_masks,
            &device_masks,
        );
        let rotated = bench.dev.download(&qkv)?;
        check.absorb(check_attention(
            &format!("sparse attention, position {position}"),
            &heads,
            &attended,
            scale,
            &rotated[..query_elements],
            &bench.dev.download(&key_cache)?,
            &bench.dev.download(&value_cache)?,
            &bench.dev.download(&output)?,
        ));
    }
    let runs = cycles.len();
    Ok(check.report(&format!(
        "{runs} tokens, median {} cycles",
        median(&mut cycles)
    )))
}

/// A routing record whose last index is the number of matrices of the array:
/// the launch must fail.
fn routed_index_case(bench: &Bench) -> Result<bool> {
    let experts = ExpertMatrices::generate(bench, MatrixFormat::Q8_0, 48, 96, 4)?;
    let routing = upload_routing(bench, &[3, 4])?;
    let input = bench.nan_buffer(96)?;
    let output = bench.nan_buffer(96)?;
    let outcome = bench.launcher.routed_matvec(
        &experts.array,
        2,
        RoutedCombination::Concatenate,
        &RoutedMatvecBuffers {
            routing: routing.addr(),
            input: input.addr(),
            addend: None,
            output: output.addr(),
        },
    );
    Ok(report_rejection("routed index beyond the array", outcome))
}

/// Prints whether the launch of `outcome` failed, as it must.
fn report_rejection(name: &str, outcome: Result<LaunchResult>) -> bool {
    let passed = outcome.is_err();
    println!(
        "  {name:<44} {}: {}",
        if passed { "pass" } else { "FAIL" },
        match outcome {
            Err(error) => format!("rejected ({error})"),
            Ok(_) => "accepted; the firmware did not report the kernel's status".to_string(),
        }
    );
    passed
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
    report_rejection("unknown operator", outcome)
}
