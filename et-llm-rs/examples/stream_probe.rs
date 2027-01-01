//! Weight-streaming rates of one hart and of many on the ET-SoC-1.
//!
//! Runs [`DECODE_OPERATOR_STREAM_PROBE`] of the `decode-rs` kernel image
//! (crate `et-llm-k-rs`) over a sweep of configurations. Each stream is one
//! row group (16 rows) of an f16 matrix of `cols` columns, `32 cols` bytes,
//! read once by one hart, which computes the 16 products with the input
//! vector; the host checks every product, so a mode that loses or reorders
//! data is detected. The weights are evicted before each launch, so every
//! stream is read from DRAM.
//!
//! The modes differ in how many weight loads a hart keeps in flight:
//!
//! - `load`: FLQ2 loads alone, no arithmetic (the output is not checked);
//! - `matvec`: the inner loop of the matrix-vector operator;
//! - `pipelined`: that loop with the loads of the next block issued before
//!   the arithmetic of the current one;
//! - `touch`: that loop with integer loads of the lines `lead` bytes ahead;
//! - `companion`: that loop on the even hart, with the odd hart of the same
//!   Minion loading each line up to `lead` bytes ahead;
//! - `l2scp`: TensorLoadL2Scp copies into the shire's L2 scratchpad, one
//!   copy in flight ahead of the arithmetic;
//! - `tensor`: TensorLoadB and TensorFMA16A32, waiting for each FMA;
//! - `tensor-pipelined`: as `tensor`, without waiting between chunks;
//! - `prefetch-l1`: the matrix-vector loop with a PrefetchVA to L1 of the two
//!   lines `lead` bytes ahead before each block of four columns;
//! - `prefetch-l2`, `prefetch-l3`: that loop with a PrefetchVA to L2 or L3 of
//!   the 16 lines (1 KB) `lead` bytes ahead before each 1 KB.
//!
//! The streams are placed `packed` (filling one shire before the next) or
//! `spread` (one Minion of every shire before a second of any), with one
//! stream per Minion or, in the first four modes and the prefetch modes,
//! two (`h2`, one per hart).
//!
//! For each configuration the report gives the per-stream durations
//! (minimum, median and maximum device cycles, from the cycle counter of the
//! stream's own hart), the median per-stream rate, and three aggregate
//! rates: total bytes over the longest per-stream duration (`agg`, an upper
//! bound if the streams do not overlap exactly), total bytes over the span
//! from the earliest start to the latest end (`span`, meaningful only if the
//! cycle counters of different shires are synchronised), and total bytes
//! over the launch's execution time (`launch`, a lower bound that includes
//! the launch overhead). Rates are in bytes per cycle; `agg` is also given
//! in GB/s when the clock is known.
//!
//! Run on hardware:
//!   cargo run --release -p et-llm-rs --example stream_probe -- <decode-rs> [n_shires] [cols] [modes]
//!
//! `n_shires` defaults to the number of consecutive shires present from
//! shire 0, `cols` to 2048 (64 KB per stream), and `modes` to all of them; a
//! subset is given as a comma-separated list of the names above.

use std::env;

use et_abi::MINIONS_PER_SHIRE;
use et_llm::abi::{
    DECODE_BLOCK, DECODE_OPERATOR_STREAM_PROBE, STREAM_PROBE_COLUMNS, STREAM_PROBE_LOAD,
    STREAM_PROBE_MATVEC, STREAM_PROBE_MATVEC_COMPANION, STREAM_PROBE_MATVEC_L2SCP,
    STREAM_PROBE_MATVEC_PIPELINED, STREAM_PROBE_MATVEC_PREFETCH_L1,
    STREAM_PROBE_MATVEC_PREFETCH_L2, STREAM_PROBE_MATVEC_PREFETCH_L3, STREAM_PROBE_MATVEC_TOUCH,
    STREAM_PROBE_PACKED, STREAM_PROBE_PADDING_BYTES, STREAM_PROBE_RECORD_BYTES,
    STREAM_PROBE_RECORD_END, STREAM_PROBE_RECORD_LINES_TOUCHED, STREAM_PROBE_RECORD_START,
    STREAM_PROBE_RECORD_TENSOR_ERROR, STREAM_PROBE_RECORD_TIMED_OUT, STREAM_PROBE_RECORD_WAITS,
    STREAM_PROBE_SPREAD, STREAM_PROBE_TENSOR, STREAM_PROBE_TENSOR_PIPELINED, StreamProbeArgs,
    f16_matrix_word_index, stream_probe_tensor_word_index,
};
use et_llm::decode::{evict_args, f16_bits_flushed, f32_from_f16_bits};
use et_soc1::{Device, DeviceBuffer, Error, LoadedKernel, Result};

/// Default columns per stream: 64 KB of weights, four times the L1 data
/// cache of a Minion and long enough that the per-stream duration is
/// dominated by the stream rather than by the start and end of the kernel.
const DEFAULT_COLUMNS: u32 = 2048;

/// The `lead` distances of the `touch` and `companion` modes, in bytes.
const LEADS: [u32; 2] = [1024, 8192];

/// The `lead` distances of the `prefetch-l1` mode, in bytes: two and four
/// blocks of four columns, within the eight lines that the L1 data cache of
/// a hart may hold.
const PREFETCH_L1_LEADS: [u32; 2] = [256, 512];

/// The `lead` distances of the `prefetch-l2` and `prefetch-l3` modes, in
/// bytes: one, four and sixteen prefetches ahead.
const PREFETCH_LEADS: [u32; 3] = [1024, 4096, 16384];

/// Unit roundoff of f32.
const F32_UNIT_ROUNDOFF: f64 = 1.0 / (1u64 << 24) as f64;

/// Tolerance of the tensor modes, relative to `sum |w x|`. The products of
/// two f16 are exact in f32; the order and precision of the accumulation
/// inside TensorFMA16A32 are not specified closely enough for a tighter
/// bound. Lost or misplaced data gives errors of order one.
const TENSOR_RELATIVE_TOLERANCE: f64 = 1e-3;

/// u64 words of one stream's record.
const RECORD_WORDS: usize = (STREAM_PROBE_RECORD_BYTES / 8) as usize;

/// Value with which every record word is prefilled, so that an unwritten
/// record is detected.
const UNWRITTEN: u64 = u64::MAX;

/// A mode of the probe with its name and the variations it admits.
#[derive(Clone, Copy)]
struct Mode {
    code: u32,
    name: &'static str,
    /// Whether two streams per Minion (one per hart) are admitted.
    two_harts: bool,
    /// The `lead_bytes` of the sweep; empty if the mode does not read it.
    leads: &'static [u32],
    /// Whether the mode reads the tensor layout and the f16 input.
    tensor: bool,
}

const MODES: [Mode; 11] = [
    Mode {
        code: STREAM_PROBE_LOAD,
        name: "load",
        two_harts: true,
        leads: &[],
        tensor: false,
    },
    Mode {
        code: STREAM_PROBE_MATVEC,
        name: "matvec",
        two_harts: true,
        leads: &[],
        tensor: false,
    },
    Mode {
        code: STREAM_PROBE_MATVEC_PIPELINED,
        name: "pipelined",
        two_harts: true,
        leads: &[],
        tensor: false,
    },
    Mode {
        code: STREAM_PROBE_MATVEC_TOUCH,
        name: "touch",
        two_harts: true,
        leads: &LEADS,
        tensor: false,
    },
    Mode {
        code: STREAM_PROBE_MATVEC_COMPANION,
        name: "companion",
        two_harts: false,
        leads: &LEADS,
        tensor: false,
    },
    Mode {
        code: STREAM_PROBE_MATVEC_L2SCP,
        name: "l2scp",
        two_harts: false,
        leads: &[],
        tensor: false,
    },
    Mode {
        code: STREAM_PROBE_TENSOR,
        name: "tensor",
        two_harts: false,
        leads: &[],
        tensor: true,
    },
    Mode {
        code: STREAM_PROBE_TENSOR_PIPELINED,
        name: "tensor-pipelined",
        two_harts: false,
        leads: &[],
        tensor: true,
    },
    Mode {
        code: STREAM_PROBE_MATVEC_PREFETCH_L1,
        name: "prefetch-l1",
        two_harts: true,
        leads: &PREFETCH_L1_LEADS,
        tensor: false,
    },
    Mode {
        code: STREAM_PROBE_MATVEC_PREFETCH_L2,
        name: "prefetch-l2",
        two_harts: true,
        leads: &PREFETCH_LEADS,
        tensor: false,
    },
    Mode {
        code: STREAM_PROBE_MATVEC_PREFETCH_L3,
        name: "prefetch-l3",
        two_harts: true,
        leads: &PREFETCH_LEADS,
        tensor: false,
    },
];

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

/// The weights, inputs and host references of the largest configuration,
/// and the device buffers that hold them.
struct Problem {
    cols: u32,
    /// Streams for which weights, outputs and records are allocated.
    capacity: u32,
    /// Per row: the f16 weights times the f32 input, in f64.
    reference_f32_input: Vec<f64>,
    /// Per row: `sum |w x|` with the f32 input.
    magnitude_f32_input: Vec<f64>,
    /// Per row: the f16 weights times the f16-rounded input, in f64.
    reference_f16_input: Vec<f64>,
    /// Per row: `sum |w x|` with the f16-rounded input.
    magnitude_f16_input: Vec<f64>,
    weights_matvec: DeviceBuffer<u32>,
    weights_tensor: DeviceBuffer<u32>,
    input: DeviceBuffer<f32>,
    input_f16: DeviceBuffer<u16>,
    output: DeviceBuffer<f32>,
    record: DeviceBuffer<u64>,
}

impl Problem {
    /// Generates `capacity` streams of `cols` columns, packs their weights in
    /// both layouts with the padding that the probe may read, and uploads
    /// everything.
    fn new(dev: &Device, cols: u32, capacity: u32) -> Result<Self> {
        let rows = capacity * DECODE_BLOCK;
        let padding_words = (STREAM_PROBE_PADDING_BYTES / 4) as usize;
        let matrix_words = rows as usize * cols as usize / 2;
        let mut matvec_words = vec![0_u32; matrix_words + padding_words];
        let mut tensor_words = vec![0_u32; matrix_words + padding_words];

        let mut generator = XorShift(0x5eed_0f57_3ea3);
        let input: Vec<f32> = (0..cols).map(|_| generator.uniform()).collect();
        let input_f16: Vec<u16> = input.iter().map(|&x| f16_bits_flushed(x)).collect();
        let input_rounded: Vec<f64> = input_f16
            .iter()
            .map(|&bits| f64::from(f32_from_f16_bits(bits)))
            .collect();

        let mut reference_f32_input = vec![0.0; rows as usize];
        let mut magnitude_f32_input = vec![0.0; rows as usize];
        let mut reference_f16_input = vec![0.0; rows as usize];
        let mut magnitude_f16_input = vec![0.0; rows as usize];
        for row in 0..rows {
            let r = row as usize;
            for column in 0..cols {
                let bits = f16_bits_flushed(generator.uniform());
                let weight = f64::from(f32_from_f16_bits(bits));
                let half = u32::from(bits);
                for (words, (word, high)) in [
                    (&mut matvec_words, {
                        // The streams are contiguous, without the padding
                        // that separates the row groups of a matrix.
                        let (word, high) = f16_matrix_word_index(row % DECODE_BLOCK, column, cols);
                        let group_words = u64::from(cols * DECODE_BLOCK / 2);
                        (u64::from(row / DECODE_BLOCK) * group_words + word, high)
                    }),
                    (
                        &mut tensor_words,
                        stream_probe_tensor_word_index(row, column, cols),
                    ),
                ] {
                    words[word as usize] |= if high { half << 16 } else { half };
                }
                let product = weight * f64::from(input[column as usize]);
                reference_f32_input[r] += product;
                magnitude_f32_input[r] += product.abs();
                let product = weight * input_rounded[column as usize];
                reference_f16_input[r] += product;
                magnitude_f16_input[r] += product.abs();
            }
        }

        Ok(Self {
            cols,
            capacity,
            reference_f32_input,
            magnitude_f32_input,
            reference_f16_input,
            magnitude_f16_input,
            weights_matvec: dev.upload(&matvec_words)?,
            weights_tensor: dev.upload(&tensor_words)?,
            input: dev.upload(&input)?,
            input_f16: dev.upload(&input_f16)?,
            output: dev.alloc_array(capacity as usize * DECODE_BLOCK as usize)?,
            record: dev.alloc_array(capacity as usize * RECORD_WORDS)?,
        })
    }

    /// Bytes of weights read by one stream.
    fn stream_bytes(&self) -> u64 {
        u64::from(self.cols) * 2 * u64::from(DECODE_BLOCK)
    }
}

/// One configuration of the sweep.
#[derive(Clone, Copy)]
struct Config {
    mode: Mode,
    placement: u32,
    harts: u32,
    streams: u32,
    lead_bytes: u32,
}

impl Config {
    fn label(&self) -> String {
        let placement = if self.placement == STREAM_PROBE_SPREAD {
            "spread"
        } else {
            "packed"
        };
        let lead = if !self.mode.leads.is_empty() {
            format!("lead {}", self.lead_bytes)
        } else {
            String::new()
        };
        format!(
            "{:<16} {placement:<6} h{} {lead:<10}",
            self.mode.name, self.harts
        )
    }
}

/// The measurements and checks of one configuration.
struct Outcome {
    config: Config,
    /// Aggregate rate over the longest per-stream duration, bytes per cycle.
    aggregate: f64,
    passed: bool,
}

/// The test context.
struct Bench<'a> {
    dev: &'a Device,
    kernel: &'a LoadedKernel,
    n_shires: u32,
    clock_mhz: Option<u32>,
    problem: Problem,
    /// Epoch of the next probe launch.
    epoch: u32,
}

impl Bench<'_> {
    fn shire_mask(&self) -> u64 {
        (1_u64 << self.n_shires) - 1
    }

    /// Runs one configuration and prints its line of the report.
    fn run(&mut self, config: Config) -> Result<Outcome> {
        let problem = &self.problem;
        let streams = config.streams as usize;
        let block = DECODE_BLOCK as usize;
        let weights = if config.mode.tensor {
            &problem.weights_tensor
        } else {
            &problem.weights_matvec
        };

        self.dev
            .write_buffer(&problem.output, &vec![f32::NAN; streams * block])?;
        self.dev
            .write_buffer(&problem.record, &vec![UNWRITTEN; streams * RECORD_WORDS])?;
        let evicted =
            u64::from(config.streams) * problem.stream_bytes() + STREAM_PROBE_PADDING_BYTES;
        self.dev.launch_spmd(
            self.kernel,
            self.shire_mask(),
            &evict_args(self.n_shires, weights.addr(), evicted)?,
        )?;

        let args = StreamProbeArgs {
            operator: DECODE_OPERATOR_STREAM_PROBE,
            n_shires: self.n_shires,
            mode: config.mode.code,
            placement: config.placement,
            streams: config.streams,
            harts: config.harts,
            cols: problem.cols,
            lead_bytes: config.lead_bytes,
            weights: weights.addr(),
            input: problem.input.addr(),
            input_f16: problem.input_f16.addr(),
            output: problem.output.addr(),
            record: problem.record.addr(),
            epoch: self.epoch,
            reserved: 0,
        };
        self.epoch += 1;
        let launch = match self.dev.launch_spmd(self.kernel, self.shire_mask(), &args) {
            Ok(result) => result,
            Err(error) => {
                println!(
                    "  {} {:>5}  launch failed: {error}",
                    config.label(),
                    streams
                );
                return Ok(Outcome {
                    config,
                    aggregate: 0.0,
                    passed: false,
                });
            }
        };

        let output = self
            .dev
            .download_slice::<f32>(problem.output.addr(), streams * block)?;
        let records = self
            .dev
            .download_slice::<u64>(problem.record.addr(), streams * RECORD_WORDS)?;

        // Products.
        let (references, magnitudes) = if config.mode.tensor {
            (&problem.reference_f16_input, &problem.magnitude_f16_input)
        } else {
            (&problem.reference_f32_input, &problem.magnitude_f32_input)
        };
        // Each output of the FLQ2 modes is the sum of four partial sums of
        // cols / 4 fused products.
        let relative_tolerance = if config.mode.tensor {
            TENSOR_RELATIVE_TOLERANCE
        } else {
            f64::from(problem.cols / 4 + 4) * F32_UNIT_ROUNDOFF
        };
        let mut wrong_products = 0;
        let mut max_relative_error: f64 = 0.0;
        if config.mode.code != STREAM_PROBE_LOAD {
            for (row, &device) in output.iter().enumerate() {
                let error = (references[row] - f64::from(device)).abs();
                let relative = error / magnitudes[row].max(f64::MIN_POSITIVE);
                if relative <= relative_tolerance {
                    max_relative_error = max_relative_error.max(relative);
                } else {
                    if wrong_products < 4 {
                        println!(
                            "    stream {} row {}: reference {:.7e}, device {device:e}",
                            row / block,
                            row % block,
                            references[row]
                        );
                    }
                    wrong_products += 1;
                }
            }
        }

        // Records.
        let mut durations = Vec::with_capacity(streams);
        let mut missing_records = 0;
        let mut earliest_start = u64::MAX;
        let mut latest_end = 0;
        let mut tensor_errors = 0;
        let mut first_tensor_error = 0;
        let mut lines_touched = Vec::new();
        let mut waits = Vec::new();
        let mut timed_out = 0;
        for record in records.as_chunks::<RECORD_WORDS>().0 {
            let start = record[STREAM_PROBE_RECORD_START];
            let end = record[STREAM_PROBE_RECORD_END];
            if start == UNWRITTEN || end == UNWRITTEN || end < start {
                missing_records += 1;
                continue;
            }
            durations.push(end - start);
            earliest_start = earliest_start.min(start);
            latest_end = latest_end.max(end);
            if record[STREAM_PROBE_RECORD_TENSOR_ERROR] != 0 {
                if tensor_errors == 0 {
                    first_tensor_error = record[STREAM_PROBE_RECORD_TENSOR_ERROR];
                }
                tensor_errors += 1;
            }
            if config.mode.code == STREAM_PROBE_MATVEC_COMPANION {
                if record[STREAM_PROBE_RECORD_LINES_TOUCHED] == UNWRITTEN {
                    missing_records += 1;
                } else {
                    lines_touched.push(record[STREAM_PROBE_RECORD_LINES_TOUCHED]);
                    waits.push(record[STREAM_PROBE_RECORD_WAITS]);
                    if record[STREAM_PROBE_RECORD_TIMED_OUT] != 0 {
                        timed_out += 1;
                    }
                }
            }
        }
        durations.sort_unstable();

        let stream_bytes = problem.stream_bytes() as f64;
        let total_bytes = stream_bytes * streams as f64;
        let rate = |bytes: f64, cycles: u64| {
            if cycles == 0 {
                0.0
            } else {
                bytes / cycles as f64
            }
        };
        let (minimum, median, maximum) = if durations.is_empty() {
            (0, 0, 0)
        } else {
            (
                durations[0],
                durations[durations.len() / 2],
                durations[durations.len() - 1],
            )
        };
        let aggregate = rate(total_bytes, maximum);
        let span = rate(total_bytes, latest_end.saturating_sub(earliest_start));
        let launch_rate = rate(total_bytes, launch.timing.execute_dur);
        let gigabytes = match self.clock_mhz {
            Some(mhz) => format!("{:>6.1} GB/s", aggregate * f64::from(mhz) / 1e3),
            None => String::new(),
        };

        let mut notes = Vec::new();
        if missing_records > 0 {
            notes.push(format!("{missing_records} records missing"));
        }
        if tensor_errors > 0 {
            notes.push(format!(
                "{tensor_errors} tensor errors, first {first_tensor_error:#x}"
            ));
        }
        if config.mode.code == STREAM_PROBE_MATVEC_COMPANION {
            lines_touched.sort_unstable();
            waits.sort_unstable();
            let middle = |values: &[u64]| values.get(values.len() / 2).copied().unwrap_or(0);
            notes.push(format!(
                "companion lines {} waits {}",
                middle(&lines_touched),
                middle(&waits)
            ));
            if timed_out > 0 {
                notes.push(format!("{timed_out} companions timed out"));
            }
        }
        let check = if config.mode.code == STREAM_PROBE_LOAD {
            "unchecked".to_string()
        } else if wrong_products == 0 {
            format!("pass {max_relative_error:.1e}")
        } else {
            format!("FAIL {wrong_products}/{}", output.len())
        };
        let passed =
            wrong_products == 0 && missing_records == 0 && tensor_errors == 0 && timed_out == 0;
        println!(
            "  {} {:>5}  cycles {minimum:>7} {median:>7} {maximum:>7}  stream {:>6.2}  agg {:>7.1} {gigabytes}  span {span:>7.1}  launch {launch_rate:>7.1}  {check}{}",
            config.label(),
            streams,
            rate(stream_bytes, median),
            aggregate,
            if notes.is_empty() {
                String::new()
            } else {
                format!(" ({})", notes.join(", "))
            }
        );
        Ok(Outcome {
            config,
            aggregate,
            passed,
        })
    }
}

/// Parses the comma-separated mode names of the command line.
fn parse_modes(text: &str) -> Vec<Mode> {
    text.split(',')
        .map(|name| {
            *MODES
                .iter()
                .find(|mode| mode.name == name.trim())
                .unwrap_or_else(|| panic!("unknown mode {name:?}"))
        })
        .collect()
}

fn main() -> Result<()> {
    let mut arguments = env::args().skip(1);
    let elf_path = arguments
        .next()
        .expect("usage: stream_probe <decode-rs> [n_shires] [cols] [modes]");
    let elf = std::fs::read(&elf_path).map_err(|e| Error::io("read decode ELF", e))?;

    let dev = Device::open(0)?;
    let kernel = dev.load_kernel(&elf)?;
    let present = dev.topology()?.shire_mask;
    let n_shires: u32 = match arguments.next() {
        Some(text) => text.parse().expect("n_shires must be a u32"),
        None => present.trailing_ones().min(63),
    };
    let cols: u32 = match arguments.next() {
        Some(text) => text.parse().expect("cols must be a u32"),
        None => DEFAULT_COLUMNS,
    };
    assert!(
        cols != 0 && cols.is_multiple_of(STREAM_PROBE_COLUMNS),
        "cols must be a nonzero multiple of {STREAM_PROBE_COLUMNS}"
    );
    let modes = match arguments.next() {
        Some(text) => parse_modes(&text),
        None => MODES.to_vec(),
    };

    let minions = n_shires * MINIONS_PER_SHIRE;
    let capacity = if modes.iter().any(|mode| mode.two_harts) {
        2 * minions
    } else {
        minions
    };
    let problem = Problem::new(&dev, cols, capacity)?;
    let clock_mhz = dev.properties()?.minion_boot_freq;
    println!(
        "stream probe on {n_shires} shires: {cols} columns, {} bytes per stream{}",
        problem.stream_bytes(),
        clock_mhz.map_or(String::new(), |mhz| format!(", {mhz} MHz"))
    );
    println!(
        "  columns: mode, placement, streams per Minion, lead, streams; per-stream cycles (min, median, max);"
    );
    println!(
        "  rates in bytes per cycle: median stream, aggregate over the longest stream, span, launch; check"
    );
    let mut bench = Bench {
        dev: &dev,
        kernel: &kernel,
        n_shires,
        clock_mhz,
        problem,
        epoch: 1,
    };

    let mut outcomes = Vec::new();
    for &mode in &modes {
        let hart_options: &[u32] = if mode.two_harts { &[1, 2] } else { &[1] };
        let leads: &[u32] = if mode.leads.is_empty() {
            &[0]
        } else {
            mode.leads
        };
        for &harts in hart_options {
            for &lead_bytes in leads {
                for placement in [STREAM_PROBE_PACKED, STREAM_PROBE_SPREAD] {
                    let mut streams = 1;
                    while streams <= minions * harts {
                        debug_assert!(streams <= bench.problem.capacity);
                        outcomes.push(bench.run(Config {
                            mode,
                            placement,
                            harts,
                            streams,
                            lead_bytes,
                        })?);
                        streams *= 2;
                    }
                    // Every hart in use, when that is not a power of two.
                    let all = minions * harts;
                    if !all.is_power_of_two() {
                        outcomes.push(bench.run(Config {
                            mode,
                            placement,
                            harts,
                            streams: all,
                            lead_bytes,
                        })?);
                    }
                }
            }
        }
    }

    println!("Peak aggregate rate per mode (bytes per cycle, over the longest stream):");
    for &mode in &modes {
        let best = outcomes
            .iter()
            .filter(|outcome| outcome.config.mode.code == mode.code && outcome.passed)
            .max_by(|a, b| a.aggregate.total_cmp(&b.aggregate));
        match best {
            Some(outcome) => println!(
                "  {} {:>5}  {:>7.1}",
                outcome.config.label(),
                outcome.config.streams,
                outcome.aggregate
            ),
            None => println!("  {:<16} no configuration passed", mode.name),
        }
    }

    let failed: Vec<&str> = modes
        .iter()
        .filter(|mode| {
            outcomes
                .iter()
                .any(|outcome| outcome.config.mode.code == mode.code && !outcome.passed)
        })
        .map(|mode| mode.name)
        .collect();
    if failed.is_empty() {
        println!("All configurations within tolerance.");
        Ok(())
    } else {
        Err(Error::Protocol(format!(
            "stream_probe: configurations failed in modes {}",
            failed.join(", ")
        )))
    }
}
