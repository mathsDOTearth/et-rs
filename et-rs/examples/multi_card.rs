//! Several ET-SoC-1 cards in one process: correctness and transfer costs.
//!
//! Opens the selected cards together and runs four steps:
//!
//! 1. **Memories**: writes a different pattern to every card, over the same
//!    range of device addresses, and verifies each after all were written.
//! 2. **Launches**: runs the reduction kernel on every card with different
//!    data, first in turn and then simultaneously (`launch_async` on every card
//!    before the first wait), verifies every sum and compares the durations.
//! 3. **Handover**: moves data from each card to the next through the host, as
//!    a model divided by layers does at the boundary between two cards, with
//!    the internal staging buffers and with pinned buffers.
//! 4. **Link**: measures the transfer rate of each card alone and of all cards
//!    at once, each driven by a thread that opens its own card.
//!
//! On hardware at least two cards are required; the indices default to every
//! card present:
//! ```text
//! cargo run --release --example multi_card -- \
//!     et-k-rs/target/riscv64imac-unknown-none-elf/release/reduce-rs [index ...]
//! ```
//! The emulator (`--features emu`) provides one device per process, so that
//! only the logic of the programme is exercised: the card hands over to itself
//! and nothing runs simultaneously.

use std::process::ExitCode;
use std::sync::Barrier;
use std::time::{Duration, Instant};

use et_abi::{DeviceArgs, ReduceArgs};
use et_soc1::{
    Device, DeviceBuffer, DmaOptions, Error, LaunchOptions, LoadedKernel, PaddedArray, Result,
    Transport,
};

/// Limit for every transfer, so that a stalled card is reported.
const DMA_TIMEOUT: Duration = Duration::from_secs(30);
/// Bytes of the pattern written to each card in step 1.
const PATTERN_BYTES: usize = 4 << 20;
/// Elements reduced by each launch of step 2 (64 MiB of `u32` on hardware).
const REDUCE_ELEMENTS: u32 = if cfg!(feature = "emu") {
    1 << 14
} else {
    1 << 24
};
/// Sizes handed over in step 3. The residual of Qwen 4 (four streams of 2048
/// `f32`) is 32 KiB for one token and 512 KiB for a batch of 16.
const HANDOVER_BYTES: [usize; 5] = [64, 8 << 10, 32 << 10, 512 << 10, 4 << 20];
/// Bytes per transfer of step 4.
const LINK_BYTES: usize = if cfg!(feature = "emu") {
    1 << 20
} else {
    64 << 20
};
/// Repetitions of each measurement, of which the median is reported.
const REPETITIONS: usize = if cfg!(feature = "emu") { 3 } else { 51 };

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<()> {
    let mut arguments = std::env::args().skip(1);
    let kernel_path = arguments.next().unwrap_or_else(|| {
        eprintln!("usage: multi_card <path-to-reduce-rs> [index ...]");
        std::process::exit(2);
    });
    let selected: Vec<u32> = arguments
        .map(|argument| {
            argument.parse().unwrap_or_else(|_| {
                eprintln!("{argument:?} is not a device index");
                std::process::exit(2);
            })
        })
        .collect();
    let elf = std::fs::read(&kernel_path).map_err(|e| Error::io("read kernel ELF", e))?;
    run_on_cards(&elf, selected)?;
    println!("\nRESULT PASS");
    Ok(())
}

#[cfg(not(feature = "emu"))]
fn run_on_cards(elf: &[u8], selected: Vec<u32>) -> Result<()> {
    let present = Device::indices()?;
    println!("Cards present: {present:?}");
    let indices = if selected.is_empty() {
        present
    } else {
        selected
    };
    if indices.len() < 2 {
        return Err(Error::Limit(format!(
            "multi_card requires at least two cards, not {}",
            indices.len()
        )));
    }

    {
        let cards = indices
            .iter()
            .map(|&index| Card::new(index, Device::open(index)?, elf))
            .collect::<Result<Vec<_>>>()?;
        check_memories(&cards)?;
        check_launches(&cards)?;
        measure_handover(&cards)?;
    }

    // Every card is closed at this point, and is opened again by its thread.
    println!("\nStep 4: transfer rate, {} MiB pinned", LINK_BYTES >> 20);
    for &index in &indices {
        let rates = link_rates(&Device::open(index)?, &Barrier::new(1))?;
        print_link_rates(&format!("card {index} alone"), &rates);
    }
    let start = Barrier::new(indices.len());
    // A thread that cannot open its card would leave the others waiting at the
    // barrier, so each reports its failure only after having passed it.
    let results: Vec<Result<LinkRates>> = std::thread::scope(|scope| {
        let threads: Vec<_> = indices
            .iter()
            .map(|&index| {
                let start = &start;
                scope.spawn(move || match Device::open(index) {
                    Ok(device) => link_rates(&device, start),
                    Err(error) => {
                        start.wait();
                        Err(error)
                    }
                })
            })
            .collect();
        threads
            .into_iter()
            .map(|thread| thread.join().expect("a transfer thread panicked"))
            .collect()
    });
    for (index, rates) in indices.iter().zip(results) {
        print_link_rates(&format!("card {index} with the others"), &rates?);
    }
    Ok(())
}

#[cfg(feature = "emu")]
fn run_on_cards(elf: &[u8], _selected: Vec<u32>) -> Result<()> {
    let sdk_prefix = std::env::var("ET_SDK_PREFIX").unwrap_or_else(|_| "/opt/et".to_string());
    let run_dir = std::env::current_dir()
        .map_err(|e| Error::io("current_dir", e))?
        .join("sysemu-run");
    std::fs::create_dir_all(&run_dir).map_err(|e| Error::io("create run dir", e))?;
    eprintln!("Booting software emulator (this can take a while)...");
    let cards = [Card::new(
        0,
        Device::open_emulator(&sdk_prefix, &run_dir)?,
        elf,
    )?];
    check_memories(&cards)?;
    check_launches(&cards)?;
    measure_handover(&cards)?;
    println!("\nStep 4: transfer rate, {} MiB pinned", LINK_BYTES >> 20);
    print_link_rates("card 0", &link_rates(&cards[0].device, &Barrier::new(1))?);
    Ok(())
}

/// An open card with the reduction kernel loaded.
struct Card<T: Transport> {
    index: u32,
    device: Device<T>,
    kernel: LoadedKernel,
    shire_mask: u64,
    n_harts: u32,
}

impl<T: Transport> Card<T> {
    fn new(index: u32, device: Device<T>, elf: &[u8]) -> Result<Self> {
        let topology = device.topology()?;
        // The kernel numbers harts by global identifier, so that only a
        // contiguous run of shires from shire 0 covers every slice.
        let n_shires = topology.shire_mask.trailing_ones();
        if n_shires == 0 {
            return Err(Error::Limit(format!(
                "card {index}: shire 0 is absent (present mask {:#x})",
                topology.shire_mask
            )));
        }
        let kernel = device.load_kernel(elf)?;
        let dram = device.dram_info();
        println!(
            "card {index}: {n_shires} shires, DRAM base {:#x}, size {} bytes",
            dram.base, dram.size
        );
        Ok(Self {
            index,
            device,
            kernel,
            shire_mask: u64::MAX >> (64 - n_shires),
            n_harts: n_shires * topology.harts_per_shire,
        })
    }

    fn mismatch(&self, what: &str) -> Error {
        Error::Protocol(format!("card {}: {what}", self.index))
    }
}

/// Pseudo-random bytes that differ between seeds in almost every word.
fn pattern(seed: u64, bytes: usize) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut data = Vec::with_capacity(bytes + 8);
    while data.len() < bytes {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        data.extend_from_slice(&state.to_le_bytes());
    }
    data.truncate(bytes);
    data
}

fn dma_options() -> DmaOptions {
    DmaOptions::new().with_timeout(DMA_TIMEOUT)
}

/// Step 1: equal device addresses on different cards name different memory.
fn check_memories<T: Transport>(cards: &[Card<T>]) -> Result<()> {
    println!("\nStep 1: separation of the memories");
    let mut regions = Vec::new();
    for (position, card) in cards.iter().enumerate() {
        let region = card.device.alloc(PATTERN_BYTES as u64)?;
        let data = pattern(position as u64 + 1, PATTERN_BYTES);
        card.device
            .memcpy_h2d_opts(&data, region.addr, &dma_options())?;
        regions.push(region);
    }
    let first_address = regions[0].addr;
    if regions.iter().any(|region| region.addr != first_address) {
        println!("  note: the addresses differ between cards; separation is not exercised");
    }
    for (position, (card, region)) in cards.iter().zip(&regions).enumerate() {
        let mut data = vec![0u8; PATTERN_BYTES];
        card.device
            .memcpy_d2h_opts(region.addr, &mut data, &dma_options())?;
        if data != pattern(position as u64 + 1, PATTERN_BYTES) {
            return Err(card.mismatch("the pattern read differs from that written"));
        }
        println!(
            "  card {}: {} MiB at {:#x} intact",
            card.index,
            PATTERN_BYTES >> 20,
            region.addr
        );
    }
    Ok(())
}

/// The buffers and the expected sum of one card's reduction.
struct Reduction {
    input: DeviceBuffer<u32>,
    partials: PaddedArray<u64>,
    expected: u64,
}

impl Reduction {
    fn new<T: Transport>(card: &Card<T>, position: usize) -> Result<Self> {
        // The offset makes the sum of each card distinct.
        let offset = 1 + 1000 * position as u32;
        let data: Vec<u32> = (0..REDUCE_ELEMENTS).map(|i| i + offset).collect();
        Ok(Self {
            input: card.device.upload(&data)?,
            partials: card.device.alloc_padded(card.n_harts as usize)?,
            expected: data.iter().map(|&value| u64::from(value)).sum(),
        })
    }

    fn options<T: Transport>(&self, card: &Card<T>) -> LaunchOptions {
        let args = ReduceArgs {
            input: self.input.addr(),
            out: self.partials.addr(),
            n: REDUCE_ELEMENTS,
            n_harts: card.n_harts,
        };
        LaunchOptions::new(card.shire_mask).with_args(args.as_bytes().to_vec())
    }

    /// Clears the partial sums, so that those of an earlier launch cannot be
    /// mistaken for the results of the next.
    fn clear<T: Transport>(&self, card: &Card<T>) -> Result<()> {
        card.device.fill(self.partials.region(), 0)
    }

    fn verify<T: Transport>(&self, card: &Card<T>) -> Result<()> {
        let total: u64 = card.device.download_padded(&self.partials)?.iter().sum();
        if total != self.expected {
            return Err(card.mismatch(&format!(
                "reduction gave {total}, expected {}",
                self.expected
            )));
        }
        Ok(())
    }
}

/// Step 2: launches on every card, in turn and simultaneously.
fn check_launches<T: Transport>(cards: &[Card<T>]) -> Result<()> {
    println!("\nStep 2: reduction of {REDUCE_ELEMENTS} elements on every card");
    let reductions = cards
        .iter()
        .enumerate()
        .map(|(position, card)| Reduction::new(card, position))
        .collect::<Result<Vec<_>>>()?;
    let mut in_turn = Vec::new();
    let mut simultaneous = Vec::new();
    for _ in 0..REPETITIONS {
        for together in [false, true] {
            for (card, reduction) in cards.iter().zip(&reductions) {
                reduction.clear(card)?;
            }
            let start = Instant::now();
            if together {
                let pending = cards
                    .iter()
                    .zip(&reductions)
                    .map(|(card, reduction)| {
                        card.device
                            .launch_async(&card.kernel, &reduction.options(card))
                    })
                    .collect::<Result<Vec<_>>>()?;
                for (card, launch) in cards.iter().zip(pending) {
                    card.device.wait_launch(launch)?;
                }
                simultaneous.push(start.elapsed());
            } else {
                for (card, reduction) in cards.iter().zip(&reductions) {
                    card.device.launch(&card.kernel, &reduction.options(card))?;
                }
                in_turn.push(start.elapsed());
            }
            for (card, reduction) in cards.iter().zip(&reductions) {
                reduction.verify(card)?;
            }
        }
    }
    let (in_turn, simultaneous) = (median(in_turn), median(simultaneous));
    println!(
        "  every sum correct; in turn {:.1} us, simultaneously {:.1} us, ratio {:.2} \
         ({} would be ideal)",
        microseconds(in_turn),
        microseconds(simultaneous),
        in_turn.as_secs_f64() / simultaneous.as_secs_f64(),
        cards.len()
    );
    Ok(())
}

/// Step 3: transfer from each card to the next through the host.
fn measure_handover<T: Transport>(cards: &[Card<T>]) -> Result<()> {
    println!("\nStep 3: handover through the host, median of {REPETITIONS}");
    println!("  from  to      bytes   staged us   pinned us   of which read, copy, write");
    let options = dma_options();
    for (position, source) in cards.iter().enumerate() {
        let target = &cards[(position + 1) % cards.len()];
        for bytes in HANDOVER_BYTES {
            let from = source.device.alloc(bytes as u64)?;
            let to = target.device.alloc(bytes as u64)?;
            let mut host = vec![0u8; bytes];
            let mut read_buffer = source.device.alloc_pinned(bytes)?;
            let mut write_buffer = target.device.alloc_pinned(bytes)?;
            let mut staged = Vec::new();
            let mut pinned = Vec::new();
            let mut parts = [Vec::new(), Vec::new(), Vec::new()];
            for repetition in 0..REPETITIONS {
                for use_pinned in [false, true] {
                    // New data each time, so that a transfer that did nothing
                    // is detected.
                    let seed = 2 * repetition as u64 + u64::from(use_pinned) + 100;
                    let data = pattern(seed, bytes);
                    source.device.memcpy_h2d_opts(&data, from.addr, &options)?;
                    let start = Instant::now();
                    if use_pinned {
                        source.device.memcpy_d2h_pinned_opts(
                            from.addr,
                            &mut read_buffer,
                            &options,
                        )?;
                        let read = start.elapsed();
                        write_buffer
                            .as_mut_slice()
                            .copy_from_slice(read_buffer.as_slice());
                        let copied = start.elapsed();
                        target.device.memcpy_h2d_pinned_opts(
                            &mut write_buffer,
                            to.addr,
                            &options,
                        )?;
                        let total = start.elapsed();
                        pinned.push(total);
                        parts[0].push(read);
                        parts[1].push(copied - read);
                        parts[2].push(total - copied);
                    } else {
                        source
                            .device
                            .memcpy_d2h_opts(from.addr, &mut host, &options)?;
                        target.device.memcpy_h2d_opts(&host, to.addr, &options)?;
                        staged.push(start.elapsed());
                    }
                    target
                        .device
                        .memcpy_d2h_opts(to.addr, &mut host, &options)?;
                    if host != data {
                        return Err(target.mismatch(&format!(
                            "{bytes} bytes received from card {} differ from those sent",
                            source.index
                        )));
                    }
                }
            }
            let [read, copy, write] = parts.map(|part| microseconds(median(part)));
            println!(
                "  {:>4}  {:>2}  {bytes:>9}  {:>10.1}  {:>10.1}   {read:.1}, {copy:.1}, {write:.1}",
                source.index,
                target.index,
                microseconds(median(staged)),
                microseconds(median(pinned)),
            );
        }
    }
    Ok(())
}

/// Aggregate transfer rates of one card, in bytes per second.
struct LinkRates {
    host_to_device: f64,
    device_to_host: f64,
}

/// Step 4, one card: the rate over [`REPETITIONS`] transfers in each direction.
/// The threads that share `start` begin together, once each has allocated.
fn link_rates<T: Transport>(device: &Device<T>, start: &Barrier) -> Result<LinkRates> {
    let options = dma_options();
    let prepared = device
        .alloc(LINK_BYTES as u64)
        .and_then(|region| Ok((region, device.alloc_pinned(LINK_BYTES)?)));
    start.wait();
    let (region, mut buffer) = prepared?;
    let bytes = (LINK_BYTES * REPETITIONS) as f64;
    let begin = Instant::now();
    for _ in 0..REPETITIONS {
        device.memcpy_h2d_pinned_opts(&mut buffer, region.addr, &options)?;
    }
    let host_to_device = bytes / begin.elapsed().as_secs_f64();
    let begin = Instant::now();
    for _ in 0..REPETITIONS {
        device.memcpy_d2h_pinned_opts(region.addr, &mut buffer, &options)?;
    }
    Ok(LinkRates {
        host_to_device,
        device_to_host: bytes / begin.elapsed().as_secs_f64(),
    })
}

fn print_link_rates(label: &str, rates: &LinkRates) {
    println!(
        "  {label:<24} host to device {:.2} GB/s, device to host {:.2} GB/s",
        rates.host_to_device / 1.0e9,
        rates.device_to_host / 1.0e9
    );
}

fn median(mut durations: Vec<Duration>) -> Duration {
    durations.sort_unstable();
    durations[durations.len() / 2]
}

fn microseconds(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1.0e6
}
