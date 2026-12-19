//! Cost of a kernel launch: the device's fixed execution cost, the host
//! round trip, and the part of either that queued launches hide.
//!
//! A decoding step of a language model is a chain of a few hundred short,
//! dependent launches, each of which must start after its predecessor has
//! finished. Three measurements of the empty `null-rs` kernel separate the
//! costs of such a chain:
//!
//! - **Synchronous launches** on the lowest 1, 2, 4, ... shires, without
//!   arguments and with a 64-byte argument blob: the wall time of `launch`,
//!   the execution time the device reports (`execute_dur`, from dispatch to
//!   completion, in device cycles) and the remainder, which is the host
//!   round trip. The dependence of `execute_dur` on the shire count
//!   separates a per-shire dispatch cost from a fixed one.
//! - **Queued launches** on all shires, with arguments and `BARRIER`, so that
//!   each starts only after the previous one has completed, as dependent
//!   operators require: a window of `depth` launches is kept in flight by
//!   `launch_async`, the oldest being collected by `wait_launch` before the
//!   next is pushed. Reported are the wall time per launch, the median
//!   `execute_dur`, and the median device gap between the completion of one
//!   launch and the dispatch of the next. Depth 1 is the synchronous chain;
//!   a gap that falls with depth is host latency that queuing hides, and the
//!   gap that remains is the firmware's turnaround.
//! - **Timestamp clock**: the advance of the dispatch time over a queued
//!   chain divided by its wall time, to confirm that the timing fields count
//!   cycles of the stated clock.
//!
//! # Timing fields
//!
//! In the device firmware (`MasterMinion`, `sqw.c`, `host_cmd_hdlr.c` and
//! `kw.c`), `start_ts` is read once when the submission-queue worker
//! prefetches a batch of commands, so that commands of one batch share it;
//! `wait_dur` runs from then until the kernel has been dispatched to the
//! compute shires, and so includes the `BARRIER` wait, in which the worker
//! spins until every earlier command of its queue has completed;
//! `execute_dur` runs from dispatch until the kernel worker has gathered the
//! completion of every shire and builds the response. The dispatch of a
//! launch is therefore at `start_ts + wait_dur` and its completion at
//! `start_ts + wait_dur + execute_dur`.
//!
//! # Usage
//! ```text
//! cargo run --release --example launch_cost -- <null-rs ELF> [chain length] [clock MHz]
//! ```
//! The kernel ELF is built in `et-k-rs`, for example
//! `../et-k-rs/target/riscv64imac-unknown-none-elf/release/null-rs`. The
//! chain length (default 217, the launches of one Qwen2.5 0.5B token in
//! `et-llama-rs`) is the number of launches in each queued measurement and
//! of synchronous launches per shire count. The clock (default 600 MHz)
//! converts cycles to microseconds.

use std::collections::VecDeque;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use et_soc1::{Device, LaunchOptions, LaunchTiming, LoadedKernel};

/// Warm-up launches discarded before each measurement.
const WARMUP: usize = 5;

/// Size of the argument blob: that of the largest `decode-rs` argument
/// structure (`MatvecF16Args`).
const ARGS_BYTES: usize = 64;

/// Numbers of launches kept in flight in the queued measurements.
const DEPTHS: &[usize] = &[1, 2, 4, 8, 16, 32];

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> et_soc1::Result<()> {
    let argv: Vec<String> = std::env::args().collect();
    let Some(kernel_path) = argv.get(1) else {
        eprintln!("usage: launch_cost <null-rs ELF> [chain length] [clock MHz]");
        std::process::exit(2);
    };
    let chain_length = argv
        .get(2)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(217)
        .max(2);
    let clock_mhz = argv
        .get(3)
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|mhz| *mhz > 0.0)
        .unwrap_or(600.0);
    let elf = std::fs::read(kernel_path).map_err(|e| et_soc1::Error::io("read kernel ELF", e))?;

    let device = Device::open(0)?;
    let topology = device.topology()?;
    let all_shires = topology.shire_mask;
    let shire_count = all_shires.count_ones();
    let kernel = device.load_kernel(&elf)?;
    let cycles_to_us = |cycles: f64| cycles / clock_mhz;
    println!(
        "Device: {shire_count} shires (mask {all_shires:#x}); chains of {chain_length} \
         launches, {WARMUP} warm-up; cycles at {clock_mhz} MHz"
    );

    // Synchronous launches by shire count.
    println!(
        "\n{:<26} {:>10} {:>14} {:>12} {:>14} {:>12}",
        "synchronous", "wall us", "execute cyc", "execute us", "wait cyc", "host us"
    );
    println!("{}", "-".repeat(93));
    let mut counts: Vec<u32> = (0..)
        .map(|power| 1u32 << power)
        .take_while(|count| *count < shire_count)
        .collect();
    counts.push(shire_count);
    for count in counts {
        let mask = lowest_shires(all_shires, count);
        for with_args in [false, true] {
            let mut opts = LaunchOptions::new(mask);
            if with_args {
                opts = opts.with_args(vec![0u8; ARGS_BYTES]);
            }
            for _ in 0..WARMUP {
                device.launch(&kernel, &opts)?;
            }
            let mut walls = Vec::with_capacity(chain_length);
            let mut executes = Vec::with_capacity(chain_length);
            let mut waits = Vec::with_capacity(chain_length);
            for _ in 0..chain_length {
                let start = Instant::now();
                let result = device.launch(&kernel, &opts)?;
                walls.push(start.elapsed());
                executes.push(result.timing.execute_dur);
                waits.push(result.timing.wait_dur);
            }
            let wall_us = median(&mut walls).as_secs_f64() * 1e6;
            let execute = median(&mut executes);
            let label = format!(
                "{count} shire{}{}",
                if count == 1 { "" } else { "s" },
                if with_args { ", 64 B args" } else { "" }
            );
            println!(
                "{label:<26} {wall_us:>10.1} {execute:>14} {:>12.1} {:>14} {:>12.1}",
                cycles_to_us(execute as f64),
                median(&mut waits),
                wall_us - cycles_to_us(execute as f64),
            );
        }
    }

    // Queued dependent launches on all shires.
    println!(
        "\n{:<26} {:>10} {:>14} {:>12} {:>14} {:>12}",
        "queued, all shires", "wall us", "execute cyc", "gap cyc", "gap us", "clock MHz"
    );
    println!("{}", "-".repeat(93));
    let opts = LaunchOptions::new(all_shires).with_args(vec![0u8; ARGS_BYTES]);
    for &depth in DEPTHS {
        queued_chain(&device, &kernel, &opts, WARMUP.max(depth), depth)?;
        let (elapsed, timings) = queued_chain(&device, &kernel, &opts, chain_length, depth)?;
        let per_launch_us = elapsed.as_secs_f64() * 1e6 / chain_length as f64;
        let mut executes: Vec<u64> = timings.iter().map(|t| t.execute_dur).collect();
        let dispatch = |timing: &LaunchTiming| timing.start_ts.wrapping_add(timing.wait_dur);
        let mut gaps: Vec<i64> = timings
            .windows(2)
            .map(|pair| {
                let completion = dispatch(&pair[0]).wrapping_add(pair[0].execute_dur);
                dispatch(&pair[1]).wrapping_sub(completion) as i64
            })
            .collect();
        let first = timings.first().map_or(0, dispatch);
        let last = timings.last().map_or(0, dispatch);
        // The chain's wall time spans one launch more than the advance of the
        // dispatch time from the first launch to the last; the bias is about
        // one part in the chain length.
        let clock = last.wrapping_sub(first) as f64 / (elapsed.as_secs_f64() * 1e6);
        let gap = median(&mut gaps);
        println!(
            "{:<26} {per_launch_us:>10.1} {:>14} {gap:>12} {:>14.1} {clock:>12.1}",
            format!("depth {depth}"),
            median(&mut executes),
            cycles_to_us(gap as f64),
        );
    }

    println!(
        "\nhost us = synchronous wall time - execute time; gap = dispatch of a launch \
         (start_ts + wait_dur) - completion of its predecessor (device clock)."
    );
    Ok(())
}

/// Mask of the `count` lowest set bits of `mask`.
fn lowest_shires(mask: u64, count: u32) -> u64 {
    let mut remaining = mask;
    let mut selected = 0;
    for _ in 0..count {
        let lowest = remaining.isolate_lowest_one();
        selected |= lowest;
        remaining &= !lowest;
    }
    selected
}

/// Pushes `length` launches of `kernel` with `opts`, keeping at most `depth`
/// in flight, and collects every completion in order. Returns the wall time
/// from the first push to the last completion and the timing of each launch.
fn queued_chain(
    device: &Device,
    kernel: &LoadedKernel,
    opts: &LaunchOptions,
    length: usize,
    depth: usize,
) -> et_soc1::Result<(Duration, Vec<LaunchTiming>)> {
    let mut in_flight = VecDeque::with_capacity(depth);
    let mut timings = Vec::with_capacity(length);
    let start = Instant::now();
    for _ in 0..length {
        if in_flight.len() == depth {
            let oldest = in_flight.pop_front().expect("window is full");
            timings.push(device.wait_launch(oldest)?.timing);
        }
        in_flight.push_back(device.launch_async(kernel, opts)?);
    }
    while let Some(pending) = in_flight.pop_front() {
        timings.push(device.wait_launch(pending)?.timing);
    }
    Ok((start.elapsed(), timings))
}

/// Median of `values`, which are reordered.
fn median<T: Ord + Copy>(values: &mut [T]) -> T {
    values.sort_unstable();
    values[(values.len() - 1) / 2]
}
