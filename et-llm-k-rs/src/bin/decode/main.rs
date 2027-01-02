//! Device kernel image: the operators of single-token decoding.
//!
//! Kernel images are linked at the fixed base of user DRAM, so only one is
//! resident at a time; the operators of a decoding step are therefore
//! compiled into this one image and selected by the first field of their
//! arguments (`et_llm::abi::DecodeHeader::operator`).
//!
//! | Operator | Module | Workers |
//! |---|---|---|
//! | `DECODE_OPERATOR_CONVERT_F16` | [`linear`] | all, one output line each in turn |
//! | `DECODE_OPERATOR_MATVEC_F16` | [`linear`] | all, one (row group, column split) item each in turn |
//! | `DECODE_OPERATOR_RMS_NORM` | [`elementwise`] | all: one output line each in turn (worker 0 when in place), the shires with an output line summing the input together through a workspace when one is given; or one vector each in turn when there are several |
//! | `DECODE_OPERATOR_ROPE_APPEND` | [`rope`] | all, one query head, key cache line or value line (in f16 with `head_dim % 32 != 0`, value row) each in turn |
//! | `DECODE_OPERATOR_SWIGLU` | [`elementwise`] | all, one line each in turn |
//! | `DECODE_OPERATOR_ATTENTION` | [`attention`] | one (query head, chunk of positions) item each, then the output lines of their heads that they combine |
//! | `DECODE_OPERATOR_EVICT` | this module | all, on every shire |
//! | `DECODE_OPERATOR_STREAM_PROBE` | [`probe`] | one hart per stream |
//! | `DECODE_OPERATOR_BARRIER_PROBE` | [`barrier`] | all |
//! | `DECODE_OPERATOR_PROGRAM` | [`program`] | all, each phase as its operator |
//! | `DECODE_OPERATOR_MATVEC_Q8_0` | [`linear`] | as `DECODE_OPERATOR_MATVEC_F16` |
//! | `DECODE_OPERATOR_MATVEC_Q4_K` | [`linear`], [`kquant`] | as `DECODE_OPERATOR_MATVEC_F16` |
//! | `DECODE_OPERATOR_MATVEC_Q6_K` | [`linear`], [`kquant`] | as `DECODE_OPERATOR_MATVEC_F16` |
//! | `DECODE_OPERATOR_SHORT_CONVOLUTION` | [`delta_net`] | all, one output line each in turn |
//! | `DECODE_OPERATOR_DELTA_RULE` | [`delta_net`] | all, one group of 16 state rows each, the shires in turn |
//! | `DECODE_OPERATOR_GATE` | [`elementwise`] | all, one output line each in turn, or one vector with a normalisation |
//! | `DECODE_OPERATOR_ROUTE` | [`route`] | worker 0 |
//! | `DECODE_OPERATOR_ROUTED_MATVEC` | [`linear`] | as `DECODE_OPERATOR_MATVEC_F16` |
//! | `DECODE_OPERATOR_SCALED_SWIGLU` | [`elementwise`] | all, one output line each in turn |
//! | `DECODE_OPERATOR_STREAM_NORM` | [`streams`] | one shire per stream, one line in 32 each |
//! | `DECODE_OPERATOR_SCALED_SILU` | [`streams`] | all, one output line each in turn |
//! | `DECODE_OPERATOR_STREAM_SUM` | [`streams`] | all, one output line each in turn |
//! | `DECODE_OPERATOR_NGRAM_GATE` | [`ngram`] | one shire per stream, one line in 32 each |
//! | `DECODE_OPERATOR_NGRAM_INJECT` | [`ngram`] | all, one residual line each in turn |
//! | `DECODE_OPERATOR_INDEX_APPEND` | [`indexer`] | all, one key line, key dimension or query line each in turn |
//! | `DECODE_OPERATOR_BLOCK_SCORES` | [`indexer`] | all, one score line each in turn |
//! | `DECODE_OPERATOR_BLOCK_SELECT` | [`indexer`] | all, one mask line each in turn |
//! | `DECODE_OPERATOR_MATMUL` | [`matmul`] | all, one (row group, column split) item each in turn, then one output line of the split row groups |
//! | `DECODE_OPERATOR_ROUTED_MATMUL` | [`routed_matmul`] | all, one (matrix, row group) item each in turn, then one output line of a sum |
//! | `DECODE_OPERATOR_ATTENTION_BATCH` | [`attention`] | all, a contiguous range of (key/value head, chunk of positions, token, query head) items each, then the output lines that they combine |
//!
//! # Workers
//!
//! Only the even hart of each Minion works. Worker `32 s + m` is Minion `m`
//! of shire `s`; a launch on `n_shires` shires has `32 n_shires` workers.
//! The diagnostic `DECODE_OPERATOR_STREAM_PROBE` alone also runs odd harts,
//! which receive the launch arguments in `a0` as the even harts do.
//!
//! # Coherence
//!
//! Each operator invalidates the lines of its vector inputs before reading
//! them and writes back every line it writes, so that operators communicate
//! through memory whatever shires they run on. Weights are read without
//! invalidation; `DECODE_OPERATOR_EVICT` clears them from every cache once,
//! after upload. The same discipline lets the phases of a program, separated
//! by barriers rather than by launches, communicate through memory.
//!
//! # Floating point and the compiler
//!
//! The PS instructions clobber every FP register (see [`isa`]), and values
//! held in f0..f31 between them are invisible to the compiler. Code that
//! holds PS values across calls therefore contains no compiled floating
//! point. The scalar f32 arithmetic of [`rope`] holds no PS state.

#![no_std]
#![no_main]

mod attention;
mod barrier;
mod delta_net;
mod elementwise;
mod exchange;
mod indexer;
mod isa;
mod kquant;
mod linear;
mod matmul;
mod ngram;
#[path = "../../polling.rs"]
mod polling;
mod prefetch;
mod probe;
mod program;
mod rope;
mod route;
mod routed_matmul;
mod streams;

use et_abi::{CACHE_LINE, DeviceArgs, MINIONS_PER_SHIRE};
use et_kernel::cache::cache_invalidate;
use et_kernel::{hart_id, kernel_entry, shire_id};
use et_llm::abi::{
    AttentionBatchArgs, BarrierProbeArgs, BlockScoresArgs, BlockSelectArgs, ConvertF16Args,
    DECODE_OPERATOR_ATTENTION, DECODE_OPERATOR_ATTENTION_BATCH, DECODE_OPERATOR_BARRIER_PROBE,
    DECODE_OPERATOR_BLOCK_SCORES, DECODE_OPERATOR_BLOCK_SELECT, DECODE_OPERATOR_CONVERT_F16,
    DECODE_OPERATOR_DELTA_RULE, DECODE_OPERATOR_EVICT, DECODE_OPERATOR_EXCHANGE_SUM,
    DECODE_OPERATOR_GATE, DECODE_OPERATOR_INDEX_APPEND, DECODE_OPERATOR_MATMUL,
    DECODE_OPERATOR_MATVEC_F16, DECODE_OPERATOR_MATVEC_Q4_K, DECODE_OPERATOR_MATVEC_Q6_K,
    DECODE_OPERATOR_MATVEC_Q8_0, DECODE_OPERATOR_NGRAM_GATE, DECODE_OPERATOR_NGRAM_INJECT,
    DECODE_OPERATOR_PROGRAM, DECODE_OPERATOR_RMS_NORM, DECODE_OPERATOR_ROPE_APPEND,
    DECODE_OPERATOR_ROUTE, DECODE_OPERATOR_ROUTED_MATMUL, DECODE_OPERATOR_ROUTED_MATVEC,
    DECODE_OPERATOR_SCALED_SILU, DECODE_OPERATOR_SCALED_SWIGLU, DECODE_OPERATOR_SHORT_CONVOLUTION,
    DECODE_OPERATOR_STREAM_NORM, DECODE_OPERATOR_STREAM_PROBE, DECODE_OPERATOR_STREAM_SUM,
    DECODE_OPERATOR_SWIGLU, DecodeAttentionArgs, DecodeHeader, DeltaRuleArgs, EvictArgs,
    ExchangeSumArgs, GateArgs, IndexAppendArgs, MatmulArgs, MatvecArgs, NgramGateArgs,
    NgramInjectArgs, ProgramArgs, RmsNormArgs, RopeAppendArgs, RouteArgs, RoutedMatmulArgs,
    RoutedMatvecArgs, ScaledSiluArgs, ScaledSwigluArgs, ShortConvolutionArgs, StreamNormArgs,
    StreamProbeArgs, StreamSumArgs, SwigluArgs,
};

kernel_entry!();

/// Return code for arguments that the host launcher would have rejected.
///
/// The status codes are negative because, on aifoundry3, the firmware
/// completes a launch normally whatever positive value its kernel returns,
/// and fails it (status 1, `DEV_OPS_API_KERNEL_LAUNCH_RESPONSE_ERROR`) on a
/// negative value; the unknown-operator case of the `decode` example checks
/// the latter.
pub const STATUS_BAD_ARGUMENTS: i64 = -1;
/// Return code for an operator code that this image does not implement.
pub const STATUS_UNKNOWN_OPERATOR: i64 = -2;
/// Return code when a partial sum of a split matrix-vector product did not
/// arrive in time; the affected output lines are NaN.
pub const STATUS_COMBINE_TIMEOUT: i64 = -3;
/// Return code when a worker waited too long at a device-wide barrier
/// (`DECODE_OPERATOR_PROGRAM`, `DECODE_OPERATOR_BARRIER_PROBE`).
pub const STATUS_BARRIER_TIMEOUT: i64 = -4;
/// Return code when the host did not deliver the vector of the other card in
/// time (`DECODE_OPERATOR_EXCHANGE_SUM`).
pub const STATUS_EXCHANGE_TIMEOUT: i64 = -5;

/// Bytes of one cache line: sixteen f32.
pub const LINE: usize = CACHE_LINE;
/// Byte offset of lanes 8..15 within a line: the second register of a pair.
pub const HIGH_HALF: usize = 32;

/// The position of this hart among the workers of a launch.
#[derive(Clone, Copy)]
pub struct Worker {
    /// Shire of the worker.
    pub shire: u32,
    /// Minion of the worker within its shire.
    pub minion: u32,
    /// `32 shire + minion`.
    pub index: usize,
    /// Workers in the launch, `32 n_shires`.
    pub count: usize,
}

impl Worker {
    /// Indices `index, index + count, ..` below `items`: the items dealt to
    /// this worker in turn.
    pub fn items(&self, items: usize) -> impl Iterator<Item = usize> {
        (self.index..items).step_by(self.count)
    }

    /// Indices below `items` of the items dealt to this worker when item 0 is
    /// dealt to worker `first_worker`, which must be below `count`.
    pub fn items_from(&self, first_worker: usize, items: usize) -> impl Iterator<Item = usize> {
        let first = (self.index + self.count - first_worker) % self.count;
        (first..items).step_by(self.count)
    }

    /// Indices below `items` of the items dealt to this worker in the order
    /// that visits every shire before a second Minion of any, which spreads
    /// few items over the L2 caches of many shires.
    pub fn spread_items(&self, items: usize) -> impl Iterator<Item = usize> {
        let shires = self.count / MINIONS_PER_SHIRE as usize;
        let position = self.minion as usize * shires + self.shire as usize;
        (position..items).step_by(self.count)
    }
}

/// Whether `address` is a nonzero multiple of a cache line.
pub fn line_aligned(address: u64) -> bool {
    address != 0 && address.is_multiple_of(LINE as u64)
}

/// Whether every one of `strides`, in bytes, is a multiple of a cache line,
/// so that the vectors of every token are aligned as those of the first.
pub fn line_strides(strides: &[u32]) -> bool {
    strides
        .iter()
        .all(|stride| stride.is_multiple_of(LINE as u32))
}

/// Whether `value` is a nonzero multiple of `DECODE_BLOCK`.
pub fn whole_lines(value: u32) -> bool {
    value != 0 && value.is_multiple_of(et_llm::abi::DECODE_BLOCK)
}

#[unsafe(no_mangle)]
pub extern "C" fn entry_point(args_ptr: usize) -> i64 {
    let hart = hart_id();
    // SAFETY: every decoding argument struct begins with a DecodeHeader, and
    // the firmware staged one of them at args_ptr for every hart.
    let header: &DecodeHeader = unsafe { DecodeHeader::from_ptr(args_ptr as *const u8) };
    let odd = hart & 1 != 0;
    if odd && header.operator != DECODE_OPERATOR_STREAM_PROBE {
        return 0;
    }
    let shire = shire_id();
    if header.n_shires == 0 {
        return STATUS_BAD_ARGUMENTS;
    }
    if shire >= header.n_shires {
        return 0;
    }
    let minion = (hart & 63) >> 1;
    let pointer = args_ptr as *const u8;
    if header.operator == DECODE_OPERATOR_STREAM_PROBE {
        // SAFETY: the operator code identifies the struct.
        return probe::stream_probe(
            unsafe { StreamProbeArgs::from_ptr(pointer) },
            shire,
            minion,
            odd,
        );
    }
    let worker = Worker {
        shire,
        minion,
        index: (shire * MINIONS_PER_SHIRE + minion) as usize,
        count: (header.n_shires * MINIONS_PER_SHIRE) as usize,
    };
    // SAFETY (each arm): the operator code identifies the struct, and the
    // host staged it, with the phase table of a program, at `pointer`.
    match header.operator {
        DECODE_OPERATOR_PROGRAM => unsafe {
            program::program(ProgramArgs::from_ptr(pointer), pointer, worker)
        },
        DECODE_OPERATOR_BARRIER_PROBE => {
            barrier::barrier_probe(unsafe { BarrierProbeArgs::from_ptr(pointer) }, worker)
        }
        operator => unsafe { run_operator(operator, pointer, worker) },
    }
}

/// Runs operator `operator`, whose arguments begin at `pointer`, as
/// `worker`: the operators that may be launched alone or as a phase of a
/// program.
///
/// # Safety
/// `pointer` must address the arguments of operator `operator`, as staged
/// by the host launcher; any other code returns `STATUS_UNKNOWN_OPERATOR`
/// without reading them.
pub unsafe fn run_operator(operator: u32, pointer: *const u8, worker: Worker) -> i64 {
    // SAFETY (each arm): forwarded from the caller.
    match operator {
        DECODE_OPERATOR_CONVERT_F16 => {
            linear::convert_f16(unsafe { ConvertF16Args::from_ptr(pointer) }, worker)
        }
        DECODE_OPERATOR_MATVEC_F16 => linear::matvec(
            unsafe { MatvecArgs::from_ptr(pointer) },
            linear::WeightFormat::F16,
            worker,
        ),
        DECODE_OPERATOR_MATVEC_Q8_0 => linear::matvec(
            unsafe { MatvecArgs::from_ptr(pointer) },
            linear::WeightFormat::Q8_0,
            worker,
        ),
        DECODE_OPERATOR_MATVEC_Q4_K => linear::matvec(
            unsafe { MatvecArgs::from_ptr(pointer) },
            linear::WeightFormat::Q4_K,
            worker,
        ),
        DECODE_OPERATOR_MATVEC_Q6_K => linear::matvec(
            unsafe { MatvecArgs::from_ptr(pointer) },
            linear::WeightFormat::Q6_K,
            worker,
        ),
        DECODE_OPERATOR_RMS_NORM => {
            elementwise::rms_norm(unsafe { RmsNormArgs::from_ptr(pointer) }, worker)
        }
        DECODE_OPERATOR_ROPE_APPEND => {
            rope::rope_append(unsafe { RopeAppendArgs::from_ptr(pointer) }, worker)
        }
        DECODE_OPERATOR_SWIGLU => {
            elementwise::swiglu(unsafe { SwigluArgs::from_ptr(pointer) }, worker)
        }
        DECODE_OPERATOR_ATTENTION => {
            attention::decode_attention(unsafe { DecodeAttentionArgs::from_ptr(pointer) }, worker)
        }
        DECODE_OPERATOR_SHORT_CONVOLUTION => {
            delta_net::short_convolution(unsafe { ShortConvolutionArgs::from_ptr(pointer) }, worker)
        }
        DECODE_OPERATOR_DELTA_RULE => {
            delta_net::delta_rule(unsafe { DeltaRuleArgs::from_ptr(pointer) }, worker)
        }
        DECODE_OPERATOR_GATE => elementwise::gate(unsafe { GateArgs::from_ptr(pointer) }, worker),
        DECODE_OPERATOR_ROUTE => route::route(unsafe { RouteArgs::from_ptr(pointer) }, worker),
        DECODE_OPERATOR_ROUTED_MATVEC => {
            linear::routed_matvec(unsafe { RoutedMatvecArgs::from_ptr(pointer) }, worker)
        }
        DECODE_OPERATOR_SCALED_SWIGLU => {
            elementwise::scaled_swiglu(unsafe { ScaledSwigluArgs::from_ptr(pointer) }, worker)
        }
        DECODE_OPERATOR_STREAM_NORM => {
            streams::stream_norm(unsafe { StreamNormArgs::from_ptr(pointer) }, worker)
        }
        DECODE_OPERATOR_SCALED_SILU => {
            streams::scaled_silu(unsafe { ScaledSiluArgs::from_ptr(pointer) }, worker)
        }
        DECODE_OPERATOR_STREAM_SUM => {
            streams::stream_sum(unsafe { StreamSumArgs::from_ptr(pointer) }, worker)
        }
        DECODE_OPERATOR_NGRAM_GATE => {
            ngram::ngram_gate(unsafe { NgramGateArgs::from_ptr(pointer) }, worker)
        }
        DECODE_OPERATOR_NGRAM_INJECT => {
            ngram::ngram_inject(unsafe { NgramInjectArgs::from_ptr(pointer) }, worker)
        }
        DECODE_OPERATOR_INDEX_APPEND => {
            indexer::index_append(unsafe { IndexAppendArgs::from_ptr(pointer) }, worker)
        }
        DECODE_OPERATOR_BLOCK_SCORES => {
            indexer::block_scores(unsafe { BlockScoresArgs::from_ptr(pointer) }, worker)
        }
        DECODE_OPERATOR_BLOCK_SELECT => {
            indexer::block_select(unsafe { BlockSelectArgs::from_ptr(pointer) }, worker)
        }
        DECODE_OPERATOR_EVICT => evict(unsafe { EvictArgs::from_ptr(pointer) }, worker),
        DECODE_OPERATOR_MATMUL => matmul::matmul(unsafe { MatmulArgs::from_ptr(pointer) }, worker),
        DECODE_OPERATOR_ROUTED_MATMUL => {
            routed_matmul::routed_matmul(unsafe { RoutedMatmulArgs::from_ptr(pointer) }, worker)
        }
        DECODE_OPERATOR_ATTENTION_BATCH => {
            attention::attention_batch(unsafe { AttentionBatchArgs::from_ptr(pointer) }, worker)
        }
        DECODE_OPERATOR_EXCHANGE_SUM => {
            exchange::exchange_sum(unsafe { ExchangeSumArgs::from_ptr(pointer) }, worker)
        }
        _ => STATUS_UNKNOWN_OPERATOR,
    }
}

/// `DECODE_OPERATOR_EVICT`: the 32 Minions of each shire evict contiguous
/// shares of the region, so that every line leaves each shire's L1 and L2
/// caches and L3.
fn evict(args: &EvictArgs, worker: Worker) -> i64 {
    if !line_aligned(args.address) {
        return STATUS_BAD_ARGUMENTS;
    }
    let lines = args.bytes.div_ceil(LINE as u64);
    let share = lines.div_ceil(u64::from(MINIONS_PER_SHIRE));
    let first = (u64::from(worker.minion) * share).min(lines);
    let end = (first + share).min(lines);
    if end > first {
        // SAFETY: the range lies within the region named by the host, which
        // is device memory outside the L2 scratchpad.
        unsafe {
            cache_invalidate(
                (args.address + first * LINE as u64) as usize,
                ((end - first) * LINE as u64) as usize,
            );
        }
    }
    0
}

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    // No unwinding support; spin indefinitely on panic.
    loop {
        // SAFETY: WFI has no effect beyond suspending the hart.
        unsafe { core::arch::asm!("wfi") };
    }
}
