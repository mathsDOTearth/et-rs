//! Correctness and cost of the device-wide barrier, and the cost of a
//! program phase against that of a launch.
//!
//! Runs [`DECODE_OPERATOR_BARRIER_PROBE`] of the `decode-rs` kernel image
//! (crate `et-llm-k-rs`) on 1, 2, 4, .. shires up to `n_shires`, for several
//! barrier counts, with and without the exchange of values between workers
//! of different shires. A configuration passes when every worker wrote its
//! record, passed every barrier with status zero and read only the values
//! its partner wrote before each barrier, and when the exchange lines left
//! in memory hold the values of the last two barriers. A worker that reads
//! a stale value shows that the barrier released it before its partner's
//! write-back had reached memory.
//!
//! For each configuration the report gives the cycles per barrier (minimum,
//! median and maximum over the workers, from the cycle counter of each
//! worker's hart between its exit from the first barrier and its exit from
//! the last) and the launch's execution time.
//!
//! On all `n_shires` shires it then compares a program of `phases` EVICT
//! phases, each evicting one line, with as many EVICT launches: the
//! execution time of the program per phase, the phase cycles recorded by
//! worker 0, and the execution time and host time of one launch. The
//! program is then run again with the phase record, which must hold one
//! phase in each of its `phases` entries and, in sum, the cycles of the
//! program record; the report gives the execution time of that run.
//!
//! Run on hardware:
//!   cargo run --release -p et-llm-rs --example barrier_probe -- <decode-rs> [n_shires]
//!
//! `n_shires` defaults to the number of consecutive shires present from
//! shire 0, at most [`BARRIER_MAX_SHIRES`].

use std::env;
use std::time::Instant;

use et_abi::MINIONS_PER_SHIRE;
use et_llm::abi::{
    BARRIER_MAX_SHIRES, BARRIER_PROBE_EXCHANGE_BYTES, BARRIER_PROBE_RECORD_BYTES,
    BARRIER_PROBE_RECORD_END, BARRIER_PROBE_RECORD_MISMATCHES, BARRIER_PROBE_RECORD_PASSED,
    BARRIER_PROBE_RECORD_START, BARRIER_PROBE_RECORD_STATUS, DECODE_OPERATOR_BARRIER_PROBE,
    barrier_probe_exchange_offset, barrier_probe_value,
};
use et_llm::decode::{DecodeLauncher, DecodeOperator};
use et_soc1::transport::IoctlTransport;
use et_soc1::{Device, DeviceBuffer, Error, LoadedKernel, Result};

/// Timed barriers per launch.
const BARRIER_COUNTS: [u32; 4] = [1, 16, 256, 2047];

/// Phases per program in the comparison with launches.
const PROGRAM_PHASES: [u32; 3] = [1, 16, 256];

/// Launches over which the cost of one launch is averaged.
const LAUNCH_REPETITIONS: u32 = 16;

/// u64 words of one worker's record.
const RECORD_WORDS: usize = (BARRIER_PROBE_RECORD_BYTES / 8) as usize;

/// u64 words of one worker's exchange lines.
const EXCHANGE_WORDS: usize = (BARRIER_PROBE_EXCHANGE_BYTES / 8) as usize;

/// Value with which every record and exchange word is prefilled, so that an
/// unwritten word is detected.
const UNWRITTEN: u64 = u64::MAX;

/// Device buffers sized for the largest launch.
struct Buffers {
    record: DeviceBuffer<u64>,
    exchange: DeviceBuffer<u64>,
    /// One line, evicted by the phases and launches of the comparison.
    line: DeviceBuffer<u64>,
}

/// Runs one probe configuration, prints its line of the report and returns
/// whether it passed.
fn probe(
    dev: &Device,
    launcher: &DecodeLauncher<'_, IoctlTransport>,
    buffers: &Buffers,
    n_shires: u32,
    barriers: u32,
    exchange: bool,
) -> Result<bool> {
    let workers = (n_shires * MINIONS_PER_SHIRE) as usize;
    dev.write_buffer(&buffers.record, &vec![UNWRITTEN; workers * RECORD_WORDS])?;
    if exchange {
        dev.write_buffer(
            &buffers.exchange,
            &vec![UNWRITTEN; workers * EXCHANGE_WORDS],
        )?;
    }
    let label = format!(
        "{n_shires:>3} shires {barriers:>5} barriers {:<11}",
        if exchange { "exchange" } else { "no exchange" }
    );
    let outcome = launcher.barrier_probe(
        barriers,
        buffers.record.addr(),
        exchange.then(|| buffers.exchange.addr()),
    );
    let records = dev.download_slice::<u64>(buffers.record.addr(), workers * RECORD_WORDS)?;
    let records = records.as_chunks::<RECORD_WORDS>().0;

    let mut missing = 0;
    let mut mismatches = 0;
    let mut failed_status = 0;
    let mut short = 0;
    let mut cycles_per_barrier = Vec::with_capacity(workers);
    for record in records {
        let start = record[BARRIER_PROBE_RECORD_START];
        let end = record[BARRIER_PROBE_RECORD_END];
        let passed = record[BARRIER_PROBE_RECORD_PASSED];
        if record[BARRIER_PROBE_RECORD_STATUS] == UNWRITTEN || passed == UNWRITTEN {
            missing += 1;
            continue;
        }
        if record[BARRIER_PROBE_RECORD_STATUS] != 0 {
            failed_status += 1;
        }
        if passed != u64::from(barriers) + 1 {
            short += 1;
        }
        if exchange {
            mismatches += record[BARRIER_PROBE_RECORD_MISMATCHES];
        }
        if start != UNWRITTEN && end != UNWRITTEN && end >= start {
            cycles_per_barrier.push((end - start) as f64 / f64::from(barriers));
        }
    }
    cycles_per_barrier.sort_unstable_by(f64::total_cmp);

    // The exchange lines hold the values of the last two barriers.
    let mut stale_lines = 0;
    let epoch = outcome.as_ref().map(|&(_, epoch)| epoch).ok();
    if let (true, Some(epoch)) = (exchange, epoch) {
        let words = dev.download_slice::<u64>(buffers.exchange.addr(), workers * EXCHANGE_WORDS)?;
        for index in 0..workers as u32 {
            for barrier in [barriers, barriers + 1] {
                let first = (barrier_probe_exchange_offset(index, barrier) / 8) as usize;
                let expected = barrier_probe_value(epoch, barrier);
                if words[first..first + 8].iter().any(|&word| word != expected) {
                    stale_lines += 1;
                }
            }
        }
    }

    let mut notes = Vec::new();
    let launch = match &outcome {
        Ok((result, _)) => format!("launch {:>9}", result.timing.execute_dur),
        Err(error) => {
            notes.push(format!("launch failed: {error}"));
            String::new()
        }
    };
    for (count, what) in [
        (missing, "records missing"),
        (failed_status, "workers with nonzero status"),
        (short, "workers short of the barrier count"),
        (mismatches as usize, "exchanged words stale"),
        (stale_lines, "exchange lines stale in memory"),
    ] {
        if count > 0 {
            notes.push(format!("{count} {what}"));
        }
    }
    let passed = outcome.is_ok() && notes.is_empty();
    let cycles = if cycles_per_barrier.is_empty() {
        String::from("cycles per barrier unavailable")
    } else {
        let count = cycles_per_barrier.len();
        format!(
            "cycles per barrier {:>8.0} {:>8.0} {:>8.0}",
            cycles_per_barrier[0],
            cycles_per_barrier[count / 2],
            cycles_per_barrier[count - 1]
        )
    };
    println!(
        "  {label}  {cycles}  {launch}  {}",
        if passed {
            "pass".to_owned()
        } else {
            format!("FAIL ({})", notes.join(", "))
        }
    );
    Ok(passed)
}

/// Compares a program of `phases` EVICT phases with as many EVICT launches
/// and prints its line of the report.
fn compare_program(
    launcher: &DecodeLauncher<'_, IoctlTransport>,
    line: u64,
    phases: u32,
) -> Result<()> {
    let bytes = BARRIER_PROBE_RECORD_BYTES;
    let mut program = launcher.program();
    for _ in 0..phases {
        program.evict(line, bytes)?;
    }
    launcher.clear_profile()?;
    let program_result = program.run()?;
    let profile = launcher.profile()?;
    let phase = profile.phase_total(DecodeOperator::Evict);
    if phase.phases != u64::from(phases) {
        return Err(Error::Protocol(format!(
            "barrier_probe: the program record holds {} EVICT phases, expected {phases}",
            phase.phases
        )));
    }

    let mut launch_cycles = 0;
    let started = Instant::now();
    for _ in 0..LAUNCH_REPETITIONS {
        launch_cycles += launcher.evict(line, bytes)?.timing.execute_dur;
    }
    let host_microseconds = started.elapsed().as_secs_f64() * 1e6 / f64::from(LAUNCH_REPETITIONS);
    println!(
        "  {phases:>4} phases  program {:>9} cycles, {:>8.0} per phase, {:>8.0} recorded per phase;  launch {:>8.0} cycles, {host_microseconds:>6.1} us on the host",
        program_result.timing.execute_dur,
        program_result.timing.execute_dur as f64 / f64::from(phases),
        phase.cycles as f64 / f64::from(phases),
        launch_cycles as f64 / f64::from(LAUNCH_REPETITIONS),
    );

    // The same program with the phase record: one phase in each entry,
    // whose cycles, taken from the same timestamps, sum to the operator's.
    launcher.clear_profile()?;
    launcher.set_phase_profile(true);
    let recorded_result = program.run();
    launcher.set_phase_profile(false);
    let recorded_result = recorded_result?;
    let operator_total = launcher.profile()?.phase_total(DecodeOperator::Evict);
    let entries = launcher.phase_profile()?;
    let entry_cycles: u64 = entries.iter().map(|entry| entry.cycles).sum();
    if entries.len() != phases as usize
        || entries.iter().any(|entry| entry.phases != 1)
        || entry_cycles != operator_total.cycles
    {
        return Err(Error::Protocol(format!(
            "barrier_probe: the phase record holds {} entries ({} with one phase) of {entry_cycles} \
             cycles, expected {phases} of one phase and {} cycles",
            entries.len(),
            entries.iter().filter(|entry| entry.phases == 1).count(),
            operator_total.cycles
        )));
    }
    println!(
        "  {phases:>4} phases  with the phase record: program {:>9} cycles ({:+} cycles), entries pass",
        recorded_result.timing.execute_dur,
        recorded_result.timing.execute_dur as i64 - program_result.timing.execute_dur as i64,
    );
    Ok(())
}

/// Shire counts of the sweep: powers of two below `n_shires`, then
/// `n_shires`.
fn shire_counts(n_shires: u32) -> Vec<u32> {
    let mut counts: Vec<u32> = (0..)
        .map(|power| 1_u32 << power)
        .take_while(|&count| count < n_shires)
        .collect();
    counts.push(n_shires);
    counts
}

fn run(dev: &Device, kernel: &LoadedKernel, n_shires: u32) -> Result<()> {
    let workers = (n_shires * MINIONS_PER_SHIRE) as usize;
    let buffers = Buffers {
        record: dev.alloc_array(workers * RECORD_WORDS)?,
        exchange: dev.alloc_array(workers * EXCHANGE_WORDS)?,
        line: dev.alloc_array(RECORD_WORDS)?,
    };
    println!(
        "barrier probe (operator {DECODE_OPERATOR_BARRIER_PROBE}) on up to {n_shires} shires{}",
        dev.properties()?
            .minion_boot_freq
            .map_or(String::new(), |mhz| format!(", {mhz} MHz"))
    );
    println!("  per-worker cycles per barrier: minimum, median, maximum; launch execution cycles");

    let mut failures = 0;
    let mut full = None;
    for count in shire_counts(n_shires) {
        let launcher = DecodeLauncher::new(dev, kernel, count)?;
        for exchange in [false, true] {
            for barriers in BARRIER_COUNTS {
                if !probe(dev, &launcher, &buffers, count, barriers, exchange)? {
                    failures += 1;
                }
            }
        }
        if count == n_shires {
            full = Some(launcher);
        }
    }

    let launcher = full.expect("the sweep ends with n_shires");
    println!("Program phases against launches on {n_shires} shires (EVICT of one line):");
    for phases in PROGRAM_PHASES {
        compare_program(&launcher, buffers.line.addr(), phases)?;
    }

    if failures == 0 {
        println!("All configurations passed.");
        Ok(())
    } else {
        Err(Error::Protocol(format!(
            "barrier_probe: {failures} configurations failed"
        )))
    }
}

fn main() -> Result<()> {
    let mut arguments = env::args().skip(1);
    let elf_path = arguments
        .next()
        .expect("usage: barrier_probe <decode-rs> [n_shires]");
    let elf = std::fs::read(&elf_path).map_err(|e| Error::io("read decode ELF", e))?;

    let dev = Device::open(0)?;
    let kernel = dev.load_kernel(&elf)?;
    let present = dev.topology()?.shire_mask;
    let n_shires: u32 = match arguments.next() {
        Some(text) => text.parse().expect("n_shires must be a u32"),
        None => present.trailing_ones().min(BARRIER_MAX_SHIRES),
    };
    run(&dev, &kernel, n_shires)
}
