//! `DECODE_OPERATOR_STREAM_PROBE`: the rate at which one hart consumes a
//! stream of f16 weights, in each of the ways named by the `STREAM_PROBE_*`
//! modes of `et_llm::abi`.
//!
//! The matrix-vector product reads every weight once, so its rate is that at
//! which the workers obtain their weights. If that rate is bound by the
//! number of requests each hart has in flight, rather than by the DDR
//! bandwidth, it rises with the overlap of loads and arithmetic and with the
//! number of streams. The modes separate these effects:
//!
//! | Mode | Loads in flight |
//! |---|---|
//! | `LOAD` | sixteen FLQ2 (eight lines), no arithmetic |
//! | `MATVEC` | four FLQ2 (two lines), then arithmetic that consumes them |
//! | `MATVEC_PIPELINED` | the next four FLQ2 during the arithmetic |
//! | `MATVEC_TOUCH` | as `MATVEC`, with integer loads of two lines further ahead |
//! | `MATVEC_COMPANION` | as `MATVEC`, with the odd hart loading lines ahead |
//! | `MATVEC_L2SCP` | one TensorLoadL2Scp of 16 lines ahead of the arithmetic |
//! | `TENSOR` | one TensorLoadB of 16 lines, then its TensorFMA16A32 |
//! | `TENSOR_PIPELINED` | up to 16 TensorLoadB and TensorFMA16A32 pairs |
//! | `MATVEC_PREFETCH_L1` | as `MATVEC`, with PrefetchVA of two lines to L1 |
//! | `MATVEC_PREFETCH_L2` | as `MATVEC`, with PrefetchVA of 16 lines to L2 |
//! | `MATVEC_PREFETCH_L3` | as `MATVEC`, with PrefetchVA of 16 lines to L3 |
//!
//! # Registers
//!
//! The FLQ2 modes use the registers of [`crate::linear`], accumulating in
//! f0..f7. The pipelined mode holds the weights of the second block of four
//! columns in f28..f31, which the arithmetic does not touch. The tensor
//! modes accumulate one row of C, 16 f32, in f0 and f1. In every mode but
//! `LOAD` the 16 outputs of the stream are in f0 and f1 at the end.
//!
//! # Companion hart
//!
//! In `MATVEC_COMPANION` the even hart writes a progress word, `epoch << 32
//! | bytes consumed`, to the third line of its record every 512 bytes. The
//! odd hart of the same Minion reads it through the L1 data cache that the
//! two harts share, and loads one word of each line of the stream that lies
//! less than `lead_bytes` beyond the progress. A progress word of another
//! epoch is read as zero.
//!
//! # L2 scratchpad
//!
//! `MATVEC_L2SCP` copies the stream, 1 KB at a time, into a ring of eight
//! 1 KB buffers in the top 8192 lines of the shire's scratchpad: Minion `m`
//! uses the 128 lines at `32768 + 128 (2 m + epoch % 2)`, so that consecutive
//! launches use different lines. Copies alternate between the two load
//! identifiers, and the copy of chunk `i + 1` is issued before the hart
//! waits for chunk `i`. No cache operation is applied to the scratchpad; if
//! ordinary loads of it are cached in L1 and a line survives until its
//! buffer is reused, the output is wrong and the host reports it.
//!
//! # Prefetch
//!
//! The prefetch modes issue PrefetchVA (CSR 0x81F, PRM Section 8.4) with x31
//! holding stride 64 and ID 0, as the cache operations of
//! `et_kernel::cache` do. The lines are read by ordinary loads without an
//! intervening TensorWait: a prefetch moves no data that the stream writes,
//! so a load that overtakes it reads the same values, and only the rate is
//! affected. Neither does the hart wait for its prefetches at the end: a
//! prefetch still in flight when the next launch evicts the weights moves
//! unchanged data, and a TensorWait on an event that the hardware does not
//! signal would hang the launch.

use core::arch::asm;
use core::ptr::{read_volatile, write_volatile};

use et_abi::MINIONS_PER_SHIRE;
use et_kernel::cache::{cache_invalidate, cache_writeback};
use et_kernel::cache_encoding::{CACHE_OP_X31, CacheDest, cache_op_value};
use et_kernel::simd::{fadd_ps, store_ps};
use et_kernel::tensor::{
    TensorEvent, fma16a32_xs, tensor_error, tensor_fma16a32, tensor_load, tensor_load_b,
    tensor_load_l2, tensor_wait,
};
use et_kernel::{fence, scp_shire_base, timestamp};
use et_llm::abi::{
    STREAM_PROBE_COLUMNS, STREAM_PROBE_LOAD, STREAM_PROBE_MATVEC, STREAM_PROBE_MATVEC_COMPANION,
    STREAM_PROBE_MATVEC_L2SCP, STREAM_PROBE_MATVEC_PIPELINED, STREAM_PROBE_MATVEC_PREFETCH_L1,
    STREAM_PROBE_MATVEC_PREFETCH_L2, STREAM_PROBE_MATVEC_PREFETCH_L3, STREAM_PROBE_MATVEC_TOUCH,
    STREAM_PROBE_MAX_LEAD_BYTES, STREAM_PROBE_MODES, STREAM_PROBE_RECORD_BYTES,
    STREAM_PROBE_RECORD_END, STREAM_PROBE_RECORD_LINES_TOUCHED, STREAM_PROBE_RECORD_PROGRESS,
    STREAM_PROBE_RECORD_START, STREAM_PROBE_RECORD_TENSOR_ERROR, STREAM_PROBE_RECORD_TIMED_OUT,
    STREAM_PROBE_RECORD_WAITS, STREAM_PROBE_SPREAD, STREAM_PROBE_TENSOR,
    STREAM_PROBE_TENSOR_PIPELINED, StreamProbeArgs, stream_probe_prefetch_bytes,
    stream_probe_stream,
};

use crate::isa::fp_asm;
use crate::linear::{
    COLUMN_BYTES, COLUMNS_PER_BLOCK, accumulate_four_columns, accumulate_loaded_columns,
    load_four_columns, sum_accumulators, zero_accumulators,
};
use crate::{HIGH_HALF, LINE, STATUS_BAD_ARGUMENTS, line_aligned};

/// Bytes of one block of four columns.
const BLOCK_BYTES: usize = COLUMNS_PER_BLOCK * COLUMN_BYTES;
/// Bytes of one chunk: the weights of 32 columns, one TensorLoadB or
/// TensorLoadL2Scp of 16 lines.
const CHUNK_BYTES: usize = STREAM_PROBE_COLUMNS as usize * COLUMN_BYTES;
/// Lines of one chunk.
const CHUNK_LINES: usize = CHUNK_BYTES / LINE;
/// Chunks whose A rows one TensorLoad places in the L1 scratchpad.
const TENSOR_BATCH_CHUNKS: usize = 16;
/// Bytes consumed by the even hart between publications of its progress.
const PROGRESS_BYTES: usize = 512;
/// Buffers of the scratchpad ring of one Minion.
const RING_CHUNKS: usize = 8;
/// First scratchpad line of the rings: the top 8192 of the 40960 lines of a
/// shire's slice.
const SCRATCHPAD_FIRST_LINE: usize = 32768;
/// Cycles for which the companion hart waits for progress before abandoning
/// the stream: about 1.8 s at 600 MHz.
const COMPANION_TIMEOUT_CYCLES: u64 = 1 << 30;
/// Lines loaded by one batch of the companion hart.
const COMPANION_BATCH_LINES: usize = 8;

/// `DECODE_OPERATOR_STREAM_PROBE` on hart `odd` of Minion `minion` of shire
/// `shire`, which lies within the launch.
pub fn stream_probe(args: &StreamProbeArgs, shire: u32, minion: u32, odd: bool) -> i64 {
    if !valid(args) {
        return STATUS_BAD_ARGUMENTS;
    }
    let index = stream_probe_stream(
        shire,
        minion,
        odd,
        args.placement,
        args.n_shires,
        args.harts,
    );
    if index >= args.streams {
        return 0;
    }
    let stream = Stream::new(args, index as usize);
    // SAFETY: the host allocated the weights, padding, outputs and records
    // of `streams` streams; each stream is read and written by its own hart,
    // and its companion writes only the second line of its record.
    unsafe {
        if odd && args.harts == 1 {
            if args.mode == STREAM_PROBE_MATVEC_COMPANION {
                stream.companion();
            }
        } else {
            stream.run(shire, minion);
        }
    }
    0
}

/// Whether the arguments satisfy the conditions of `StreamProbeArgs`.
fn valid(args: &StreamProbeArgs) -> bool {
    let mode = args.mode;
    let prefetch_bytes = stream_probe_prefetch_bytes(mode);
    let lead_granule = if prefetch_bytes != 0 {
        prefetch_bytes
    } else {
        LINE as u32
    };
    let has_lead = mode == STREAM_PROBE_MATVEC_TOUCH
        || mode == STREAM_PROBE_MATVEC_COMPANION
        || prefetch_bytes != 0;
    let tensor = mode == STREAM_PROBE_TENSOR || mode == STREAM_PROBE_TENSOR_PIPELINED;
    let two_harts = mode == STREAM_PROBE_LOAD
        || mode == STREAM_PROBE_MATVEC
        || mode == STREAM_PROBE_MATVEC_PIPELINED
        || mode == STREAM_PROBE_MATVEC_TOUCH
        || prefetch_bytes != 0;
    let harts = args
        .n_shires
        .saturating_mul(MINIONS_PER_SHIRE)
        .saturating_mul(args.harts);
    mode < STREAM_PROBE_MODES
        && args.placement <= STREAM_PROBE_SPREAD
        && (args.harts == 1 || (args.harts == 2 && two_harts))
        && args.streams != 0
        && args.streams <= harts
        && args.cols != 0
        && args.cols.is_multiple_of(STREAM_PROBE_COLUMNS)
        && (!has_lead
            || (args.lead_bytes != 0
                && args.lead_bytes.is_multiple_of(lead_granule)
                && args.lead_bytes <= STREAM_PROBE_MAX_LEAD_BYTES))
        && line_aligned(args.weights)
        && line_aligned(args.input)
        && line_aligned(args.output)
        && line_aligned(args.record)
        && (!tensor || line_aligned(args.input_f16))
        && args.epoch != 0
}

/// The buffers of one stream.
struct Stream<'a> {
    args: &'a StreamProbeArgs,
    /// Address of the first weight of the stream.
    weights: usize,
    /// Bytes of the weights of the stream, a multiple of [`CHUNK_BYTES`].
    bytes: usize,
    /// Address of the output line of the stream.
    output: usize,
    /// Address of the record of the stream.
    record: usize,
}

impl<'a> Stream<'a> {
    fn new(args: &'a StreamProbeArgs, index: usize) -> Self {
        let bytes = args.cols as usize * COLUMN_BYTES;
        Self {
            args,
            weights: args.weights as usize + index * bytes,
            bytes,
            output: args.output as usize + index * LINE,
            record: args.record as usize + index * STREAM_PROBE_RECORD_BYTES as usize,
        }
    }

    /// Address of u64 word `word` of the record.
    fn record_word(&self, word: usize) -> *mut u64 {
        (self.record + 8 * word) as *mut u64
    }

    /// The progress word of the given number of bytes consumed.
    fn progress(&self, consumed: usize) -> u64 {
        (u64::from(self.args.epoch) << 32) | consumed as u64
    }

    /// Streams the weights in the mode of the arguments, writes the output
    /// line and the record, and writes both back.
    ///
    /// # Safety
    /// The buffers must be valid as stated by `StreamProbeArgs`.
    unsafe fn run(&self, shire: u32, minion: u32) {
        let args = self.args;
        let cols = args.cols as usize;
        let tensor = args.mode == STREAM_PROBE_TENSOR || args.mode == STREAM_PROBE_TENSOR_PIPELINED;
        let prefetch = stream_probe_prefetch_bytes(args.mode) != 0;
        // SAFETY: per the caller. The code between the PS and tensor
        // instructions uses no floating point, so f0 and f1 survive it.
        unsafe {
            if tensor {
                cache_invalidate(args.input_f16 as usize, cols * 2);
            } else {
                cache_invalidate(args.input as usize, cols * 4);
            }
            if args.mode == STREAM_PROBE_MATVEC_COMPANION {
                write_volatile(
                    self.record_word(STREAM_PROBE_RECORD_PROGRESS),
                    self.progress(0),
                );
                fence();
            }
            let start = timestamp();
            match args.mode {
                STREAM_PROBE_LOAD => self.load(),
                STREAM_PROBE_MATVEC => self.matvec(),
                STREAM_PROBE_MATVEC_PIPELINED => self.matvec_pipelined(),
                STREAM_PROBE_MATVEC_TOUCH => self.matvec_touch(),
                STREAM_PROBE_MATVEC_COMPANION => self.matvec_publishing(),
                STREAM_PROBE_MATVEC_L2SCP => self.matvec_scratchpad(shire, minion),
                STREAM_PROBE_MATVEC_PREFETCH_L1 => self.matvec_prefetch(CacheDest::L1),
                STREAM_PROBE_MATVEC_PREFETCH_L2 => self.matvec_prefetch(CacheDest::L2),
                STREAM_PROBE_MATVEC_PREFETCH_L3 => self.matvec_prefetch(CacheDest::L3),
                _ => self.tensor(args.mode == STREAM_PROBE_TENSOR_PIPELINED),
            }
            store_ps(0, self.output);
            store_ps(1, self.output + HIGH_HALF);
            cache_writeback(self.output, LINE);
            let end = timestamp();
            let error = if tensor || prefetch {
                tensor_error()
            } else {
                0
            };
            write_volatile(self.record_word(STREAM_PROBE_RECORD_START), start);
            write_volatile(self.record_word(STREAM_PROBE_RECORD_END), end);
            write_volatile(self.record_word(STREAM_PROBE_RECORD_TENSOR_ERROR), error);
            cache_writeback(self.record, LINE);
        }
    }

    /// `STREAM_PROBE_LOAD`: sixteen FLQ2 per 512 bytes, alternately into
    /// f8..f15 and f16..f23, then one FADD.PS of each register set so that
    /// the end of the stream follows the last loads.
    ///
    /// # Safety
    /// As for [`Stream::run`].
    unsafe fn load(&self) {
        let end = self.weights + self.bytes;
        let mut address = self.weights;
        while address < end {
            // SAFETY: per the caller; the stream is a multiple of 1 KB.
            unsafe {
                fp_asm!(
                    ".insn i 0x07, 5, f8, 0({a})",
                    ".insn i 0x07, 5, f9, 32({a})",
                    ".insn i 0x07, 5, f10, 64({a})",
                    ".insn i 0x07, 5, f11, 96({a})",
                    ".insn i 0x07, 5, f12, 128({a})",
                    ".insn i 0x07, 5, f13, 160({a})",
                    ".insn i 0x07, 5, f14, 192({a})",
                    ".insn i 0x07, 5, f15, 224({a})",
                    ".insn i 0x07, 5, f16, 256({a})",
                    ".insn i 0x07, 5, f17, 288({a})",
                    ".insn i 0x07, 5, f18, 320({a})",
                    ".insn i 0x07, 5, f19, 352({a})",
                    ".insn i 0x07, 5, f20, 384({a})",
                    ".insn i 0x07, 5, f21, 416({a})",
                    ".insn i 0x07, 5, f22, 448({a})",
                    ".insn i 0x07, 5, f23, 480({a})",
                    a = in(reg) address,
                    options(nostack),
                );
            }
            address += 512;
        }
        // SAFETY: register-only arithmetic on registers the loads wrote.
        unsafe {
            fadd_ps::<0, 8, 15>();
            fadd_ps::<1, 16, 23>();
        }
    }

    /// `STREAM_PROBE_MATVEC`: the inner loop of the matrix-vector product.
    ///
    /// # Safety
    /// As for [`Stream::run`].
    unsafe fn matvec(&self) {
        let mut weights = self.weights;
        let mut input = self.args.input as usize;
        // SAFETY: per the caller.
        unsafe {
            zero_accumulators();
            for _ in 0..self.bytes / BLOCK_BYTES {
                accumulate_four_columns(weights, input);
                weights += BLOCK_BYTES;
                input += COLUMNS_PER_BLOCK * 4;
            }
            sum_accumulators();
        }
    }

    /// `STREAM_PROBE_MATVEC_PIPELINED`: blocks of four columns alternate
    /// between the weight registers f8, f13, f18, f23 and f28..f31, and the
    /// loads of each block are issued before the arithmetic of the previous
    /// one. The last load reads the 128 bytes after the stream.
    ///
    /// # Safety
    /// As for [`Stream::run`].
    unsafe fn matvec_pipelined(&self) {
        let mut weights = self.weights;
        let mut input = self.args.input as usize;
        // SAFETY: per the caller; the padding after the last stream covers
        // the final load.
        unsafe {
            zero_accumulators();
            load_four_columns::<8, 13, 18, 23>(weights);
            for _ in 0..self.bytes / (2 * BLOCK_BYTES) {
                load_four_columns::<28, 29, 30, 31>(weights + BLOCK_BYTES);
                accumulate_loaded_columns::<8, 13, 18, 23>(input);
                load_four_columns::<8, 13, 18, 23>(weights + 2 * BLOCK_BYTES);
                accumulate_loaded_columns::<28, 29, 30, 31>(input + 16);
                weights += 2 * BLOCK_BYTES;
                input += 2 * COLUMNS_PER_BLOCK * 4;
            }
            sum_accumulators();
        }
    }

    /// `STREAM_PROBE_MATVEC_TOUCH`: before each block of four columns, loads
    /// one word of each of the two lines `lead_bytes` further on into
    /// integer registers whose values are discarded.
    ///
    /// # Safety
    /// As for [`Stream::run`].
    unsafe fn matvec_touch(&self) {
        let lead = self.args.lead_bytes as usize;
        let mut weights = self.weights;
        let mut input = self.args.input as usize;
        // SAFETY: per the caller; the padding after the last stream covers
        // the loads beyond it.
        unsafe {
            zero_accumulators();
            for _ in 0..self.bytes / BLOCK_BYTES {
                asm!(
                    "lw {first}, 0({address})",
                    "lw {second}, 64({address})",
                    address = in(reg) weights + lead,
                    first = out(reg) _,
                    second = out(reg) _,
                    options(nostack, readonly, preserves_flags),
                );
                accumulate_four_columns(weights, input);
                weights += BLOCK_BYTES;
                input += COLUMNS_PER_BLOCK * 4;
            }
            sum_accumulators();
        }
    }

    /// `STREAM_PROBE_MATVEC_COMPANION`, even hart: the inner loop of the
    /// matrix-vector product, publishing the bytes consumed every
    /// [`PROGRESS_BYTES`].
    ///
    /// # Safety
    /// As for [`Stream::run`].
    unsafe fn matvec_publishing(&self) {
        let blocks_per_publication = PROGRESS_BYTES / BLOCK_BYTES;
        let progress = self.record_word(STREAM_PROBE_RECORD_PROGRESS);
        let mut weights = self.weights;
        let mut input = self.args.input as usize;
        // SAFETY: per the caller; the progress word lies in this stream's
        // record.
        unsafe {
            zero_accumulators();
            for block in 1..=self.bytes / BLOCK_BYTES {
                accumulate_four_columns(weights, input);
                weights += BLOCK_BYTES;
                input += COLUMNS_PER_BLOCK * 4;
                if block % blocks_per_publication == 0 {
                    write_volatile(progress, self.progress(block * BLOCK_BYTES));
                }
            }
            sum_accumulators();
        }
    }

    /// `STREAM_PROBE_MATVEC_COMPANION`, odd hart: loads one word of each
    /// line of the stream, at most `lead_bytes` beyond the published
    /// progress, and records the lines loaded, the number of times it waited
    /// and whether it abandoned the stream.
    ///
    /// # Safety
    /// As for [`Stream::run`]; the even hart of the Minion runs the stream.
    unsafe fn companion(&self) {
        let lead = self.args.lead_bytes as usize;
        let epoch = self.args.epoch;
        let progress = self.record_word(STREAM_PROBE_RECORD_PROGRESS);
        let mut touched = 0;
        let mut lines: u64 = 0;
        let mut waits: u64 = 0;
        let mut waiting = false;
        let mut timed_out = false;
        let mut last_consumed = 0;
        let mut last_change = timestamp();
        while touched < self.bytes {
            // SAFETY: the progress word lies in this stream's record and is
            // shared with the even hart through the Minion's L1 cache.
            let word = unsafe { read_volatile(progress) };
            let consumed = if (word >> 32) as u32 == epoch {
                word as u32 as usize
            } else {
                0
            };
            let limit = (consumed + lead).min(self.bytes);
            if touched < limit {
                waiting = false;
                let batch = ((limit - touched) / LINE).min(COMPANION_BATCH_LINES);
                let address = self.weights + touched;
                // SAFETY: the lines lie within the stream.
                unsafe {
                    if batch == COMPANION_BATCH_LINES {
                        asm!(
                            "lw {r0}, 0({a})",
                            "lw {r1}, 64({a})",
                            "lw {r2}, 128({a})",
                            "lw {r3}, 192({a})",
                            "lw {r4}, 256({a})",
                            "lw {r5}, 320({a})",
                            "lw {r6}, 384({a})",
                            "lw {r7}, 448({a})",
                            a = in(reg) address,
                            r0 = out(reg) _,
                            r1 = out(reg) _,
                            r2 = out(reg) _,
                            r3 = out(reg) _,
                            r4 = out(reg) _,
                            r5 = out(reg) _,
                            r6 = out(reg) _,
                            r7 = out(reg) _,
                            options(nostack, readonly, preserves_flags),
                        );
                    } else {
                        for line in 0..batch {
                            asm!(
                                "lw {r}, 0({a})",
                                a = in(reg) address + line * LINE,
                                r = out(reg) _,
                                options(nostack, readonly, preserves_flags),
                            );
                        }
                    }
                }
                touched += batch * LINE;
                lines += batch as u64;
            } else {
                if !waiting {
                    waiting = true;
                    waits += 1;
                }
                let now = timestamp();
                if consumed != last_consumed {
                    last_consumed = consumed;
                    last_change = now;
                } else if now.saturating_sub(last_change) > COMPANION_TIMEOUT_CYCLES {
                    timed_out = true;
                    break;
                }
            }
        }
        // SAFETY: the second line of the record belongs to this hart.
        unsafe {
            write_volatile(self.record_word(STREAM_PROBE_RECORD_LINES_TOUCHED), lines);
            write_volatile(self.record_word(STREAM_PROBE_RECORD_WAITS), waits);
            write_volatile(
                self.record_word(STREAM_PROBE_RECORD_TIMED_OUT),
                u64::from(timed_out),
            );
            cache_writeback(self.record + LINE, LINE);
        }
    }

    /// `STREAM_PROBE_MATVEC_L2SCP`: TensorLoadL2Scp copies each chunk into
    /// the scratchpad ring, one chunk ahead, and the inner loop of the
    /// matrix-vector product reads it from there.
    ///
    /// # Safety
    /// As for [`Stream::run`]; the ring lines of this Minion hold no data of
    /// any other hart.
    unsafe fn matvec_scratchpad(&self, shire: u32, minion: u32) {
        let parity = (self.args.epoch & 1) as usize;
        let first_line =
            SCRATCHPAD_FIRST_LINE + (2 * minion as usize + parity) * RING_CHUNKS * CHUNK_LINES;
        let ring = scp_shire_base(shire) + first_line * LINE;
        let chunks = self.bytes / CHUNK_BYTES;
        let copy = |chunk: usize| {
            let line = first_line + (chunk % RING_CHUNKS) * CHUNK_LINES;
            // SAFETY: per the caller; the 16 lines lie in this Minion's ring.
            unsafe {
                tensor_load_l2(
                    self.weights + chunk * CHUNK_BYTES,
                    line as u32,
                    (CHUNK_LINES - 1) as u8,
                    chunk % 2 == 1,
                    LINE as u64,
                )
            };
        };
        let mut input = self.args.input as usize;
        // SAFETY: per the caller; each buffer is read only after the wait
        // for its copy.
        unsafe {
            zero_accumulators();
            copy(0);
            for chunk in 0..chunks {
                if chunk + 1 < chunks {
                    copy(chunk + 1);
                }
                tensor_wait(if chunk % 2 == 0 {
                    TensorEvent::LoadL2_0
                } else {
                    TensorEvent::LoadL2_1
                });
                let mut weights = ring + (chunk % RING_CHUNKS) * CHUNK_BYTES;
                for _ in 0..CHUNK_BYTES / BLOCK_BYTES {
                    accumulate_four_columns(weights, input);
                    weights += BLOCK_BYTES;
                    input += COLUMNS_PER_BLOCK * 4;
                }
            }
            sum_accumulators();
        }
    }

    /// The prefetch modes: the inner loop of the matrix-vector product, with
    /// one PrefetchVA to `destination` of the `prefetch_bytes` that lie
    /// `lead_bytes` ahead before every `prefetch_bytes` of the stream. The
    /// first `lead_bytes` are prefetched before the first block, and no line
    /// beyond the stream is prefetched.
    ///
    /// # Safety
    /// As for [`Stream::run`].
    unsafe fn matvec_prefetch(&self, destination: CacheDest) {
        let prefetch_bytes = stream_probe_prefetch_bytes(self.args.mode) as usize;
        let lines = prefetch_bytes / LINE;
        let blocks_per_prefetch = prefetch_bytes / BLOCK_BYTES;
        let end = self.weights + self.bytes;
        let mut weights = self.weights;
        let mut input = self.args.input as usize;
        // Address of the next prefetch; at the start of the stream's
        // `g`-th `prefetch_bytes` it is `weights + lead_bytes + g
        // prefetch_bytes`.
        let mut next = self.weights;
        let primed = (self.weights + self.args.lead_bytes as usize).min(end);
        // SAFETY: per the caller; every prefetch lies within the stream.
        unsafe {
            while next < primed {
                prefetch_va(destination, next, lines);
                next += prefetch_bytes;
            }
            zero_accumulators();
            for block in 0..self.bytes / BLOCK_BYTES {
                if block % blocks_per_prefetch == 0 && next < end {
                    prefetch_va(destination, next, lines);
                    next += prefetch_bytes;
                }
                accumulate_four_columns(weights, input);
                weights += BLOCK_BYTES;
                input += COLUMNS_PER_BLOCK * 4;
            }
            sum_accumulators();
        }
    }

    /// `STREAM_PROBE_TENSOR` and `STREAM_PROBE_TENSOR_PIPELINED`: for each
    /// batch of up to 16 chunks, TensorLoad places the f16 input of the
    /// batch, one 64-byte row per chunk, in L1 scratchpad lines 0..15; then
    /// for each chunk TensorLoadB loads its 16 weight lines into TenB and
    /// TensorFMA16A32 (one A row, K = 32, 16 columns) accumulates into f0
    /// and f1, the first with `mul_only`. Unless `pipelined`, the hart waits
    /// for each FMA before the next TensorLoadB; in either case it waits for
    /// the last FMA of a batch before overwriting its A rows.
    ///
    /// # Safety
    /// As for [`Stream::run`].
    unsafe fn tensor(&self, pipelined: bool) {
        let chunks = self.bytes / CHUNK_BYTES;
        let input = self.args.input_f16 as usize;
        let mut chunk = 0;
        // SAFETY: per the caller; the tensor instructions are issued by the
        // even hart, and no floating point runs between them.
        unsafe {
            while chunk < chunks {
                let batch = (chunks - chunk).min(TENSOR_BATCH_CHUNKS);
                if chunk != 0 {
                    tensor_wait(TensorEvent::Fma);
                }
                tensor_load(
                    input + chunk * LINE,
                    0,
                    (batch - 1) as u8,
                    false,
                    LINE as u64,
                );
                tensor_wait(TensorEvent::Load0);
                for row in 0..batch {
                    tensor_load_b(
                        self.weights + (chunk + row) * CHUNK_BYTES,
                        (CHUNK_LINES - 1) as u8,
                        false,
                        LINE as u64,
                        true,
                    );
                    tensor_fma16a32(fma16a32_xs(
                        3,
                        0,
                        (CHUNK_LINES - 1) as u8,
                        0,
                        true,
                        0,
                        row as u8,
                        chunk + row == 0,
                        false,
                    ));
                    if !pipelined {
                        tensor_wait(TensorEvent::Fma);
                    }
                }
                chunk += batch;
            }
            tensor_wait(TensorEvent::Fma);
        }
    }
}

/// Issues one PrefetchVA (CSR 0x81F) of `lines` lines, 1 to 16, from the
/// line at `address` to `destination`, with stride 64 and ID 0 in x31.
///
/// # Safety
/// `address` must be 64-byte aligned, and the lines must lie in cacheable
/// memory that the hart may read.
#[inline(always)]
unsafe fn prefetch_va(destination: CacheDest, address: usize, lines: usize) {
    let value = cache_op_value(destination, address as u64, lines as u64 - 1);
    // SAFETY: per the caller. The hardware reads x31 at the CSR write; the
    // asm is not `nomem`, so the compiler moves no memory access across it.
    unsafe {
        asm!(
            "mv t6, {stride}",
            "csrw 0x81f, {value}",
            stride = in(reg) CACHE_OP_X31,
            value = in(reg) value,
            out("x31") _,
            options(nostack, preserves_flags),
        );
    }
}
