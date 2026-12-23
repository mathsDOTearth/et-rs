//! Stage durations of repeated attentions over a long context.
//!
//! Attention over 4000 positions of an 8B-parameter model (32:8 heads of
//! dimension 128) occasionally takes tens of millions of cycles in place of
//! less than one million, with correct outputs. This example repeats that
//! attention and reports, for the launches that stall, the stage in which
//! the workers spent the time. It requires the `decode-rs` image of
//! `et-llm-k-rs` built with the feature `attention-timing`, in which
//!
//! - every worker leaves the durations of its computation, of the write-back
//!   of its record and of the write-back of its flag in the first score line
//!   of its item, and every combining worker those of its waits in the
//!   second;
//! - a combining worker polls a flag continuously in a launch of even epoch,
//!   as in the ordinary image, and pauses for 1024 cycles between polls in a
//!   launch of odd epoch.
//!
//! Consecutive launches have consecutive epochs, so the two modes alternate
//! under the same conditions. For each cache format the example reports the
//! distribution of the launch cycles of each mode, the number of launches
//! above the stall threshold, and the stage durations of the first launches
//! of each mode and of the first stalls:
//!
//! - all stages short in a stalled launch: the time was lost outside the
//!   operator;
//! - a long computation: the loads of keys, values or scores were delayed;
//! - a long write-back: publication was delayed;
//! - a long wait with every item short: a raised flag was not observed;
//! - a long single poll: the eviction or the load of a flag line was delayed.
//!
//! Every output must be free of NaN, with which it is prefilled, and equal
//! bit for bit to that of the first launch; the `decode` example compares
//! the operator with a reference.
//!
//! Run on hardware, from the root of the repository:
//!   (cd et-llm-k-rs && cargo build --release --features attention-timing
//!      --target-dir target/attention-timing)
//!   cargo run --release -p et-llm-rs --example attention_timing --
//!      <decode-rs> [launches] [n_shires]
//!
//! `launches` is the number of launches of each cache format, 400 by
//! default; `n_shires` defaults to the number of consecutive shires present
//! from shire 0.

use std::env;

use et_llm::abi::{
    DECODE_BLOCK, decode_attention_chunks, decode_attention_scores_offset, decode_attention_worker,
};
use et_llm::decode::{
    DecodeAttentionBuffers, DecodeLauncher, HeadShape, KvCacheFormat,
    decode_attention_chunk_blocks, f16_bits_flushed,
};
use et_soc1::{Device, DeviceRegion, Error, Result};

/// Launches longer than this, in cycles, count as stalled; undisturbed
/// launches of this shape take 0.3 to 1.1 million.
const STALL_CYCLES: u64 = 2_000_000;
/// Undisturbed launches of each polling mode whose stages are printed.
const DETAILED_ORDINARY: usize = 2;
/// Stalled launches of each polling mode whose stages are printed.
const DETAILED_STALLS: usize = 6;
/// Words of one timing line.
const LINE_WORDS: usize = 8;

const QUERY_HEADS: u32 = 32;
const KV_HEADS: u32 = 8;
const HEAD_DIM: u32 = 128;
const CONTEXT: u32 = 4096;
const POSITIONS: u32 = 4000;

/// Xorshift64 generator for reproducible inputs.
struct XorShift(u64);

impl XorShift {
    /// Returns the next value in [-1, 1).
    fn uniform(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1_u32 << 23) as f32) - 1.0
    }
}

/// The largest and the median of one duration over the workers, and the item
/// `(head, chunk)` of the largest.
struct Extreme {
    largest: u64,
    median: u64,
    item: (u32, u32),
}

impl Extreme {
    /// `values` must not be empty.
    fn of(values: impl Iterator<Item = (u64, (u32, u32))>) -> Self {
        let mut sorted: Vec<_> = values.collect();
        sorted.sort_unstable();
        let (largest, item) = sorted[sorted.len() - 1];
        Self {
            largest,
            median: sorted[sorted.len() / 2].0,
            item,
        }
    }

    fn print(&self, stage: &str, chunks: u32, n_shires: u32) {
        let (head, chunk) = self.item;
        let (shire, minion) =
            decode_attention_worker(head, chunk, chunks, QUERY_HEADS, KV_HEADS, n_shires);
        println!(
            "      {stage:<26} median {:>10}, longest {:>10} (head {head}, chunk {chunk}, \
             shire {shire}, Minion {minion})",
            self.median, self.largest
        );
    }
}

/// Prints the stage durations that the launch `epoch` left in the workspace.
fn print_stages(
    dev: &Device,
    workspace: DeviceRegion,
    chunk_blocks: u32,
    epoch: u64,
    n_shires: u32,
) -> Result<()> {
    let words = dev.download_slice::<u64>(workspace.addr, (workspace.size / 8) as usize)?;
    let chunks = decode_attention_chunks(POSITIONS, chunk_blocks);
    let combining = chunks.min(HEAD_DIM / DECODE_BLOCK);
    let line = |head: u32, chunk: u32, index: usize| {
        let scores = decode_attention_scores_offset(head, HEAD_DIM, CONTEXT) as usize / 8;
        let first = scores + (chunk * chunk_blocks) as usize * LINE_WORDS + index * LINE_WORDS;
        &words[first..first + LINE_WORDS]
    };
    let items = || (0..QUERY_HEADS).flat_map(move |head| (0..chunks).map(move |c| (head, c)));
    let combinations =
        || (0..QUERY_HEADS).flat_map(move |head| (0..combining).map(move |c| (head, c)));

    let missing = items().filter(|&(h, c)| line(h, c, 0)[0] != epoch).count()
        + combinations()
            .filter(|&(h, c)| line(h, c, 1)[0] != epoch)
            .count();
    if missing > 0 {
        println!("      {missing} timing lines are not of this launch; stages omitted");
        return Ok(());
    }
    for (stage, word) in [
        ("computation", 1),
        ("write-back of record", 2),
        ("write-back of flag", 3),
    ] {
        Extreme::of(items().map(|(h, c)| (line(h, c, 0)[word], (h, c))))
            .print(stage, chunks, n_shires);
    }
    for (stage, word) in [
        ("waits of a combination", 1),
        ("longest wait for a flag", 2),
        ("longest single poll", 5),
        ("polls (count)", 4),
        ("combination after waits", 6),
    ] {
        Extreme::of(combinations().map(|(h, c)| (line(h, c, 1)[word], (h, c))))
            .print(stage, chunks, n_shires);
    }
    // The flag waited for longest, with the stages of the item that raised
    // it.
    if let Some((head, chunk)) = combinations().max_by_key(|&(h, c)| line(h, c, 1)[2]) {
        let awaited = line(head, chunk, 1)[3] as u32;
        let item = line(head, awaited, 0);
        println!(
            "      the longest wait was for chunk {awaited} of head {head}: computation {}, \
             record {}, flag {}",
            item[1], item[2], item[3]
        );
    }
    Ok(())
}

/// Repeats the attention with caches of `format`; returns whether every
/// output was complete and equal to the first.
fn repeat_attention(
    dev: &Device,
    launcher: &DecodeLauncher<'_, et_soc1::transport::IoctlTransport>,
    format: KvCacheFormat,
    launches: usize,
    n_shires: u32,
) -> Result<bool> {
    let shape = HeadShape {
        query_heads: QUERY_HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        context: CONTEXT,
        cache_format: format,
    };
    let chunk_blocks = decode_attention_chunk_blocks(QUERY_HEADS, KV_HEADS, POSITIONS, n_shires);
    if chunk_blocks < 2 || decode_attention_chunks(POSITIONS, chunk_blocks) < 2 {
        return Err(Error::Protocol(format!(
            "attention_timing: no waits to measure with chunks of {chunk_blocks} blocks"
        )));
    }

    // Independent elements, so that the order of the cache is immaterial.
    let mut generator = XorShift(0x2545_F491_4F6C_DD1D);
    let elements = (KV_HEADS * HEAD_DIM * CONTEXT) as usize;
    let mut cache = || -> Vec<u32> {
        match format {
            KvCacheFormat::F16 => (0..elements / 2)
                .map(|_| {
                    let low = u32::from(f16_bits_flushed(generator.uniform()));
                    let high = u32::from(f16_bits_flushed(generator.uniform()));
                    low | (high << 16)
                })
                .collect(),
            _ => (0..elements)
                .map(|_| generator.uniform().to_bits())
                .collect(),
        }
    };
    let key_cache = dev.upload(&cache())?;
    let value_cache = dev.upload(&cache())?;
    let output_elements = shape.query_elements() as usize;
    let query: Vec<f32> = (0..output_elements)
        .map(|_| generator.uniform() * 2.0)
        .collect();
    let query = dev.upload(&query)?;
    let unwritten = vec![f32::NAN; output_elements];
    let output = dev.upload(&unwritten)?;
    let workspace = dev.alloc(shape.attention_workspace_bytes())?;
    launcher.evict(workspace.addr, workspace.size)?;
    let buffers = DecodeAttentionBuffers {
        query: query.addr(),
        key_cache: key_cache.addr(),
        value_cache: value_cache.addr(),
        output: output.addr(),
        workspace,
    };

    println!(
        "{format:?} caches, {launches} launches, {} chunks of {chunk_blocks} blocks",
        decode_attention_chunks(POSITIONS, chunk_blocks)
    );
    const MODES: [&str; 2] = ["continuous polling", "paused polling"];
    let mut cycles: [Vec<u64>; 2] = Default::default();
    let mut ordinary_printed = [0; 2];
    let mut stalls_printed = [0; 2];
    let mut first_output: Option<Vec<u32>> = None;
    let mut wrong_outputs = 0;
    for launch in 0..launches {
        dev.write_buffer(&output, &unwritten)?;
        let result =
            launcher.attention(&shape, POSITIONS, 1.0 / (HEAD_DIM as f32).sqrt(), &buffers)?;
        let device = dev.download(&output)?;
        let bits: Vec<u32> = device.iter().map(|value| value.to_bits()).collect();
        let complete = device.iter().all(|value| !value.is_nan());
        if !complete || first_output.as_ref().is_some_and(|first| *first != bits) {
            wrong_outputs += 1;
        }
        first_output.get_or_insert(bits);

        // The first timing line of head 0 names the launch.
        let epoch = dev.download_slice::<u64>(workspace.addr, 1)?[0];
        if epoch == 0 || epoch > u64::from(u32::MAX) {
            return Err(Error::Protocol(
                "attention_timing: no timing lines; build decode-rs with --features \
                 attention-timing"
                    .to_owned(),
            ));
        }
        let mode = (epoch % 2) as usize;
        let duration = result.timing.execute_dur;
        cycles[mode].push(duration);
        let stalled = duration > STALL_CYCLES;
        let (printed, limit) = if stalled {
            (&mut stalls_printed[mode], DETAILED_STALLS)
        } else {
            (&mut ordinary_printed[mode], DETAILED_ORDINARY)
        };
        if *printed < limit {
            *printed += 1;
            println!(
                "    launch {launch}, {}{}: {duration} cycles",
                MODES[mode],
                if stalled { ", STALLED" } else { "" }
            );
            print_stages(dev, workspace, chunk_blocks, epoch, n_shires)?;
        }
    }

    for (mode, durations) in MODES.iter().zip(&mut cycles) {
        if durations.is_empty() {
            continue;
        }
        durations.sort_unstable();
        let stalls = durations.iter().filter(|&&d| d > STALL_CYCLES).count();
        println!(
            "  {mode:<20} {stalls} of {} launches stalled; cycles: min {}, median {}, \
             90% {}, max {}",
            durations.len(),
            durations[0],
            durations[durations.len() / 2],
            durations[durations.len() * 9 / 10],
            durations[durations.len() - 1],
        );
    }
    println!(
        "  outputs: {}",
        if wrong_outputs == 0 {
            "pass, all complete and identical".to_owned()
        } else {
            format!("FAIL, {wrong_outputs} incomplete or different from the first")
        }
    );
    Ok(wrong_outputs == 0)
}

fn main() -> Result<()> {
    const USAGE: &str = "usage: attention_timing <decode-rs> [launches] [n_shires]";
    let mut arguments = env::args().skip(1);
    let elf_path = arguments.next().expect(USAGE);
    let elf = std::fs::read(&elf_path).map_err(|e| Error::io("read decode ELF", e))?;
    let launches = arguments
        .next()
        .map_or(400, |text| text.parse().expect(USAGE));

    let dev = Device::open(0)?;
    let kernel = dev.load_kernel(&elf)?;
    let present = dev.topology()?.shire_mask;
    let n_shires = match arguments.next() {
        Some(text) => text.parse().expect(USAGE),
        None => present.trailing_ones().min(63),
    };
    let launcher = DecodeLauncher::new(&dev, &kernel, n_shires)?;
    println!(
        "attention {QUERY_HEADS}:{KV_HEADS} d {HEAD_DIM}, {POSITIONS} of {CONTEXT} positions, \
         on {n_shires} shires"
    );
    let mut passed = true;
    for format in [KvCacheFormat::F32, KvCacheFormat::F16] {
        passed &= repeat_attention(&dev, &launcher, format, launches, n_shires)?;
    }
    if passed {
        Ok(())
    } else {
        Err(Error::Protocol(
            "attention_timing: some outputs were wrong".to_owned(),
        ))
    }
}
