//! Stage durations of repeated attentions over a long context.
//!
//! Attention over 4000 positions of an 8B-parameter model (32:8 heads of
//! dimension 128) occasionally took tens of millions of cycles in place of
//! less than one million, with correct outputs, whilst the combining workers
//! polled the flags of the chunks without a pause. This example repeats that
//! attention and reports, for the launches that stall, the stage in which
//! the workers spent the time. It requires the `decode-rs` image of
//! `et-llm-k-rs` built with the feature `attention-timing`, in which
//!
//! - every worker leaves the durations of its computation, of the write-back
//!   of its record and of the write-back of its flag in the first score line
//!   of its item, and every combining worker those of its waits in the
//!   second;
//! - a combining worker pauses between polls of a flag in a launch of odd
//!   epoch, as in the ordinary image, and polls continuously in a launch of
//!   even epoch, for comparison.
//!
//! Consecutive launches have consecutive epochs, so the two modes alternate
//! under the same conditions. In 800 launches without a pause between them,
//! under the default prefetch, no launch stalled. The example therefore
//! reproduces two further conditions of the `decode` example, in which the
//! stalls were seen: the launches cycle through its six prefetch
//! configurations, and the device is left idle before each launch, for 0,
//! 20, 100 or 500 ms, as whilst the host checks an output. For each cache
//! format and idle time it reports the distribution of the launch cycles of
//! each mode, the stalls of each mode and configuration, and the stage
//! durations of the first launch and of the first stalls:
//!
//! - all stages short in a stalled launch: the time was lost outside the
//!   operator;
//! - a long computation: the loads of keys, values or scores were delayed;
//! - a long write-back: publication was delayed;
//! - a long wait with every item short: a raised flag was not observed;
//! - a long single poll: the eviction or the load of a flag line was delayed.
//!
//! With the feature `attention-late-chunk` in place of `attention-timing`,
//! the 32 workers of chunk 5 start about a million cycles late in two
//! launches of every four, so that the combining workers of the other shires
//! poll the flags of that chunk throughout its computation. The durations of
//! that chunk are reported for each polling mode, with and without the
//! delay: if they grow with the delay under continuous polling only, the
//! polling slows the shire that it waits for. On aifoundry3, with f32
//! caches, 20 of 48 late launches stalled under continuous polling, for 320
//! to 795 million cycles, and none of 48 with a pause of 1024 cycles; none
//! stalled with f16 caches or without the delay. These figures are of the
//! image of commit 868641e, which stalled again in later runs, also without
//! the delay; the continuous polling of the present image has not stalled.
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
//! `launches` is the number of launches of each cache format and idle time,
//! 48 by default; `n_shires` defaults to the number of consecutive shires present
//! from shire 0.

use std::env;
use std::time::{Duration, Instant};

use et_llm::abi::{decode_attention_chunks, decode_attention_scores_offset};
use et_llm::decode::{
    AttentionPrefetchScope, AttentionValuePrefetch, DecodeAttentionBuffers, DecodeLauncher,
    HeadShape, KvCacheFormat, decode_attention_chunk_blocks, f16_bits_flushed,
};
use et_soc1::{Device, Error, Result};

#[path = "support/attention_stages.rs"]
mod attention_stages;
use attention_stages::{STALL_CYCLES, polling_mode, print_stages, recorded_epoch};

/// Undisturbed launches of each idle time whose stages are printed.
const DETAILED_ORDINARY: usize = 1;
/// Stalled launches of each idle time whose stages are printed.
const DETAILED_STALLS: usize = 4;
/// Leads, in bytes, scopes and value prefetches of the prefetch, as compared
/// by the `decode` example, in its order.
const CONFIGURATIONS: [(AttentionPrefetchScope, AttentionValuePrefetch, u32); 6] = {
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
/// Times, in milliseconds, for which the device is left idle before each
/// launch, the host being occupied.
const IDLE_MILLISECONDS: [u64; 4] = [0, 20, 100, 500];

/// The chunk whose workers the feature `attention-late-chunk` delays, as in
/// the kernel.
const LATE_CHUNK: u32 = 5;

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
        selection: None,
    };

    println!(
        "{format:?} caches, {launches} launches after each idle time, {} chunks of \
         {chunk_blocks} blocks",
        decode_attention_chunks(POSITIONS, chunk_blocks)
    );
    let mut first_output: Option<Vec<u32>> = None;
    let mut wrong_outputs = 0;
    for idle in IDLE_MILLISECONDS {
        let mut cycles: [Vec<u64>; 2] = Default::default();
        // Longest computation and longest publication of the late chunk in
        // each launch, by polling mode and by whether it was delayed.
        let mut late_chunk: [[Vec<(u64, u64)>; 2]; 2] = Default::default();
        let mut stalls = [0; CONFIGURATIONS.len()];
        let (mut ordinary_printed, mut stalls_printed) = (0, 0);
        for launch in 0..launches {
            // Shifted by one in each round, so that every configuration runs
            // in both polling modes.
            let index = (launch + launch / CONFIGURATIONS.len()) % CONFIGURATIONS.len();
            let (scope, value_prefetch, lead) = CONFIGURATIONS[index];
            launcher.set_attention_prefetch_scope(scope);
            launcher.set_attention_value_prefetch(value_prefetch);
            launcher.set_attention_prefetch_lead_bytes(lead);

            // Occupied rather than asleep, as whilst checking an output.
            let idle_from = Instant::now();
            while idle_from.elapsed() < Duration::from_millis(idle) {
                std::hint::spin_loop();
            }
            dev.write_buffer(&output, &unwritten)?;
            let launched = Instant::now();
            let result =
                launcher.attention(&shape, POSITIONS, 1.0 / (HEAD_DIM as f32).sqrt(), &buffers)?;
            let wall = launched.elapsed();
            let device = dev.download(&output)?;
            let bits: Vec<u32> = device.iter().map(|value| value.to_bits()).collect();
            let complete = device.iter().all(|value| !value.is_nan());
            if !complete || first_output.as_ref().is_some_and(|first| *first != bits) {
                wrong_outputs += 1;
            }
            first_output.get_or_insert(bits);

            let Some(epoch) = recorded_epoch(dev, workspace)? else {
                return Err(Error::Protocol(
                    "attention_timing: no timing lines; build decode-rs with --features \
                     attention-timing"
                        .to_owned(),
                ));
            };
            let duration = result.timing.execute_dur;
            cycles[(epoch % 2) as usize].push(duration);
            let (mut computation, mut publication, mut delayed) = (0, 0, false);
            for head in 0..QUERY_HEADS {
                let line = workspace.addr
                    + decode_attention_scores_offset(head, HEAD_DIM, CONTEXT)
                    + u64::from(LATE_CHUNK * chunk_blocks) * 64;
                let words = dev.download_slice::<u64>(line, 8)?;
                computation = computation.max(words[1]);
                publication = publication.max(words[2] + words[3]);
                delayed |= words[6] != 0;
            }
            late_chunk[(epoch % 2) as usize][usize::from(delayed)].push((computation, publication));
            let stalled = duration > STALL_CYCLES;
            let (printed, limit) = if stalled {
                stalls[index] += 1;
                (&mut stalls_printed, DETAILED_STALLS)
            } else {
                (&mut ordinary_printed, DETAILED_ORDINARY)
            };
            if *printed < limit {
                *printed += 1;
                println!(
                    "    idle {idle} ms, launch {launch}, {scope:?} {value_prefetch:?} lead \
                     {lead}, {}{}: {duration} cycles, {:.3} ms on the host",
                    polling_mode(epoch),
                    if stalled { ", STALLED" } else { "" },
                    wall.as_secs_f64() * 1e3,
                );
                print_stages(dev, workspace, &shape, POSITIONS, epoch, n_shires)?;
            }
        }
        for (parity, durations) in cycles.iter_mut().enumerate() {
            if durations.is_empty() {
                continue;
            }
            durations.sort_unstable();
            let stalled = durations.iter().filter(|&&d| d > STALL_CYCLES).count();
            println!(
                "  idle {idle:>3} ms, {:<18} {stalled} of {} launches stalled; cycles: min {}, \
                 median {}, 90% {}, max {}",
                polling_mode(parity as u64),
                durations.len(),
                durations[0],
                durations[durations.len() / 2],
                durations[durations.len() * 9 / 10],
                durations[durations.len() - 1],
            );
        }
        for (parity, by_delay) in late_chunk.iter_mut().enumerate() {
            for (delayed, durations) in by_delay.iter_mut().enumerate() {
                if durations.is_empty() {
                    continue;
                }
                let count = durations.len();
                let mut summary = |select: fn(&(u64, u64)) -> u64| {
                    durations.sort_unstable_by_key(select);
                    (select(&durations[count / 2]), select(&durations[count - 1]))
                };
                let (computation, longest_computation) = summary(|d| d.0);
                let (publication, longest_publication) = summary(|d| d.1);
                println!(
                    "  idle {idle:>3} ms, {:<18} chunk {LATE_CHUNK} {:<8} {count:>3} launches: \
                     computation median {computation}, max {longest_computation}; publication \
                     median {publication}, max {longest_publication}",
                    polling_mode(parity as u64),
                    if delayed == 1 { "late," } else { "on time," },
                );
            }
        }
        println!("  idle {idle:>3} ms, stalls of each prefetch configuration: {stalls:?}");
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
        .map_or(48, |text| text.parse().expect(USAGE));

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
