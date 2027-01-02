//! Exchange of data between two ET-SoC-1 cards while a kernel runs on each.
//!
//! A single token is accelerated by two cards only if every matrix-vector
//! product is divided between them, which requires the partial results to be
//! exchanged several times in each layer. A launch for every exchange costs
//! about 0.1 ms, so that the exchange has to take place within a running
//! kernel. This example determines whether that is possible and how long it
//! takes when the host transfers the data.
//!
//! The `channel-bench-rs` kernel provides both endpoints. The first card runs
//! its ping Minion alone and the second card its pong Minion alone. The host
//! takes the place of the memory that the two Minions otherwise share: it
//! polls the flag of the sending card by DMA, and then copies the payload and
//! the flag to the receiving card, the flag last. The kernels verify every
//! word of every message. Two protocols are compared:
//!
//! | Protocol | Reads from the sender | Writes to the receiver |
//! |---|---|---|
//! | `separate` | flag until raised, then payload | payload, then flag |
//! | `joined` | flag and payload together, until the flag is raised | payload, then flag |
//!
//! `joined` saves one transfer. It assumes that the DMA reads the flag, which
//! has the lower address, no later than the payload; a violation is reported
//! by the verification of the kernels as an incorrect word.
//!
//! With a single card, the host itself answers each message, in place of the
//! second card. A round trip then comprises one read from the card and one
//! write to it, as does one message from card to card, so that the duration
//! given per message is comparable.
//!
//! The transfers use a submission queue other than that of the launches, since
//! a DMA write carries `BARRIER` and would otherwise wait for the end of the
//! kernel.
//!
//! Before the cards are opened, the driver is asked which of them it admits
//! for transfers without the host (P2P DMA).
//!
//! ```text
//! cargo run --release --example card_exchange -- \
//!     et-k-rs/target/riscv64imac-unknown-none-elf/release/channel-bench-rs \
//!     [first index] [second index]
//! ```
//! Without indices, the first two cards present are used, or the only one.
//!
//! The emulator (`--features emu`) provides one device per process, and the
//! firmware runs one kernel at a time on a device. Only the measurement with a
//! single card is therefore possible there. It verifies the protocols; its
//! durations have no significance.

use std::process::ExitCode;
use std::time::{Duration, Instant};

use et_abi::{
    CHANNEL_FORWARD_DATA_OFFSET, CHANNEL_FORWARD_FLAG_OFFSET, CHANNEL_HEADER_COMPLETED,
    CHANNEL_HEADER_ERRORS, CHANNEL_HEADER_LAST_FLAG, CHANNEL_HEADER_STATUS,
    CHANNEL_PING_HEADER_OFFSET, CHANNEL_PONG_HEADER_OFFSET, CHANNEL_REPLY_FLAG_OFFSET,
    CHANNEL_STATUS_OK, ChannelBenchArgs, DeviceArgs, channel_buffer_bytes,
    channel_reply_data_offset, channel_results_bytes,
};
use et_soc1::{
    Device, DeviceBuffer, DmaOptions, Error, LaunchOptions, LoadedKernel, PinnedBuffer, Result,
    Transport,
};

/// Payload bytes per message. A residual of 2048 `f32` occupies 8 KiB for one
/// token and 128 KiB for a batch of 16.
#[cfg(not(feature = "emu"))]
const MESSAGE_BYTES: &[u64] = &[0, 1 << 10, 8 << 10, 32 << 10, 128 << 10];
#[cfg(feature = "emu")]
const MESSAGE_BYTES: &[u64] = &[0, 1 << 10];
/// Round trips at the start of each run that are excluded from the medians.
const WARMUP_ITERATIONS: u32 = if cfg!(feature = "emu") { 1 } else { 10 };
/// Round trips of each run, including those excluded.
const ITERATIONS: u32 = WARMUP_ITERATIONS + if cfg!(feature = "emu") { 3 } else { 500 };
/// Clock assumed when the transport does not report one.
const FALLBACK_CLOCK_MHZ: u32 = 600;
/// Time after which a Minion abandons a wait for a flag, at the clock
/// reported. The emulator executes about 10^5 cycles per second.
const KERNEL_WAIT: Duration = Duration::from_millis(if cfg!(feature = "emu") { 20 } else { 2000 });
/// Time after which the host abandons a wait for a flag or a transfer.
const HOST_WAIT: Duration = Duration::from_secs(if cfg!(feature = "emu") { 120 } else { 5 });
/// Limit for each launch, beyond the longest sequence of waits above.
const LAUNCH_TIMEOUT: Duration = Duration::from_secs(300);
/// Submission queue of the transfers; the launches use queue 0.
const TRANSFER_QUEUE: u16 = 1;
/// Cache level code of [`ChannelBenchArgs`] for DRAM, the only level that DMA
/// observes.
const LEVEL_MEMORY: u32 = 3;
/// Shires of the ping and pong Minions.
const PING_SHIRE: u32 = 0;
const PONG_SHIRE: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Protocol {
    Separate,
    Joined,
}

impl Protocol {
    fn name(self) -> &'static str {
        match self {
            Protocol::Separate => "separate",
            Protocol::Joined => "joined",
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => {
            println!("\nRESULT PASS");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<()> {
    let mut arguments = std::env::args().skip(1);
    let kernel_path = arguments.next().unwrap_or_else(|| {
        eprintln!("usage: card_exchange <path-to-channel-bench-rs> [first index] [second index]");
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
    run_on_cards(&elf, &selected)
}

#[cfg(not(feature = "emu"))]
fn run_on_cards(elf: &[u8], selected: &[u32]) -> Result<()> {
    let present = Device::indices()?;
    println!("Cards present: {present:?}");
    for &index in &present {
        match peer_bitmap(index) {
            Ok(0) => println!("card {index}: the driver admits P2P DMA with no other card"),
            Ok(bitmap) => {
                println!("card {index}: the driver admits P2P DMA with the cards {bitmap:#b}")
            }
            Err(e) => println!("card {index}: P2P DMA query failed: {e}"),
        }
    }
    let indices = if selected.is_empty() {
        &present[..]
    } else {
        selected
    };
    match *indices {
        [] => Err(Error::Limit("no card is present".into())),
        [only] => {
            println!("Ping on card {only}, answered by the host");
            measure(&Device::open(only)?, None, elf)
        }
        [first, second, ..] if first == second => Err(Error::Limit(
            "the two cards must differ, since a card runs one kernel at a time".into(),
        )),
        [first, second, ..] => {
            let (first_device, second_device) = (Device::open(first)?, Device::open(second)?);
            println!("Ping on card {first}, pong on card {second}");
            measure(&first_device, Some(&second_device), elf)
        }
    }
}

#[cfg(feature = "emu")]
fn run_on_cards(elf: &[u8], _selected: &[u32]) -> Result<()> {
    let sdk_prefix = std::env::var("ET_SDK_PREFIX").unwrap_or_else(|_| "/opt/et".to_string());
    let run_dir = std::env::current_dir()
        .map_err(|e| Error::io("current_dir", e))?
        .join("sysemu-run");
    std::fs::create_dir_all(&run_dir).map_err(|e| Error::io("create run dir", e))?;
    eprintln!("Booting software emulator (this can take a while)...");
    let device = Device::open_emulator(&sdk_prefix, &run_dir)?;
    measure(&device, None, elf)
}

/// The cards between which the driver admits P2P DMA with card `index`, one
/// bit for each. The node is closed again on return, since the driver permits
/// one user at a time.
#[cfg(not(feature = "emu"))]
fn peer_bitmap(index: u32) -> std::io::Result<u64> {
    use std::os::fd::AsRawFd;
    /// `ETSOC1_IOCTL_GET_P2PDMA_DEVICE_COMPAT_BITMAP` of `et_ioctl.h`:
    /// `_IOR(0xE7, 15, __u64)`.
    const GET_P2PDMA_DEVICE_COMPAT_BITMAP: libc::c_ulong = 0x8008_E70F;
    let node = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(format!("/dev/et{index}_ops"))?;
    let mut bitmap = 0u64;
    // SAFETY: the request writes one u64 to the address given, and the
    // descriptor remains open for the duration of the call.
    let status = unsafe {
        libc::ioctl(
            node.as_raw_fd(),
            GET_P2PDMA_DEVICE_COMPAT_BITMAP,
            &raw mut bitmap,
        )
    };
    if status < 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(bitmap)
    }
}

/// Measures every payload size with both protocols.
fn measure<T: Transport>(ping: &Device<T>, pong: Option<&Device<T>>, elf: &[u8]) -> Result<()> {
    let clock_mhz = match ping.properties()?.minion_boot_freq {
        Some(mhz) if mhz > 0 => mhz,
        _ => FALLBACK_CLOCK_MHZ,
    };
    let ping_kernel = ping.load_kernel(elf)?;
    let pong_kernel = pong.map(|pong| pong.load_kernel(elf)).transpose()?;
    println!(
        "{} round trips per run after {WARMUP_ITERATIONS} excluded\n",
        ITERATIONS - WARMUP_ITERATIONS
    );
    println!(
        "  protocol    payload   message us     p90 us  | median us of one: read of flag, \
         read of payload, write of payload, write of flag | reads per message"
    );
    let mut epoch = 0;
    for &message_bytes in MESSAGE_BYTES {
        for protocol in [Protocol::Separate, Protocol::Joined] {
            // Without payload the two protocols coincide.
            if message_bytes == 0 && protocol == Protocol::Joined {
                continue;
            }
            epoch += 1;
            let run = Run {
                ping: Endpoint::new(ping, message_bytes)?,
                pong: pong
                    .map(|pong| Endpoint::new(pong, message_bytes))
                    .transpose()?,
                message_bytes,
                epoch,
                protocol,
            };
            run.execute(&ping_kernel, pong_kernel.as_ref(), clock_mhz)?;
        }
    }
    Ok(())
}

/// The channel buffer and the results of one card.
struct Endpoint<'d, T: Transport> {
    device: &'d Device<T>,
    buffer: DeviceBuffer<u64>,
    results: DeviceBuffer<u64>,
}

impl<'d, T: Transport> Endpoint<'d, T> {
    fn new(device: &'d Device<T>, message_bytes: u64) -> Result<Self> {
        let buffer_words = (channel_buffer_bytes(message_bytes) / 8) as usize;
        let results_words = (channel_results_bytes(ITERATIONS) / 8) as usize;
        Ok(Self {
            device,
            buffer: device.upload(&vec![0u64; buffer_words])?,
            // All ones marks a word that the kernel did not write.
            results: device.upload(&vec![u64::MAX; results_words])?,
        })
    }
}

/// A flag and payload that the host reads from a card, with the pinned buffers
/// that receive them.
struct Incoming<'d> {
    flag_offset: u64,
    payload_offset: u64,
    /// Receives the flag alone or, with [`Protocol::Joined`], everything from
    /// the flag to the end of the payload.
    flag: PinnedBuffer<'d>,
    payload: Option<PinnedBuffer<'d>>,
}

/// A flag and payload that the host writes to a card, with the pinned buffers
/// that supply them.
struct Outgoing<'d> {
    flag_offset: u64,
    payload_offset: u64,
    flag: PinnedBuffer<'d>,
    payload: Option<PinnedBuffer<'d>>,
}

/// Durations by the clock of the host, since that of the Minions varies. The
/// length of `flag_read` is the number of reads of the flag.
#[derive(Default)]
struct Durations {
    /// From the end of one iteration to the end of the next.
    round_trip: Vec<Duration>,
    flag_read: Vec<Duration>,
    payload_read: Vec<Duration>,
    payload_write: Vec<Duration>,
    flag_write: Vec<Duration>,
}

struct Run<'d, T: Transport> {
    ping: Endpoint<'d, T>,
    /// Absent if the host answers the messages.
    pong: Option<Endpoint<'d, T>>,
    message_bytes: u64,
    epoch: u32,
    protocol: Protocol,
}

impl<'d, T: Transport> Run<'d, T> {
    fn launch_options(&self, endpoint: &Endpoint<T>, shire: u32, clock_mhz: u32) -> LaunchOptions {
        let args = ChannelBenchArgs {
            buffer: endpoint.buffer.addr(),
            results: endpoint.results.addr(),
            message_bytes: self.message_bytes,
            timeout_cycles: u64::from(clock_mhz) * KERNEL_WAIT.as_micros() as u64,
            ping_shire: PING_SHIRE,
            ping_minion: 0,
            pong_shire: PONG_SHIRE,
            pong_minion: 0,
            writeback_level: LEVEL_MEMORY,
            iterations: ITERATIONS,
            epoch: self.epoch,
            invalidate_level: LEVEL_MEMORY,
        };
        // Nothing else is outstanding on the card, so no barrier is required.
        LaunchOptions::new(1 << shire)
            .with_args(args.as_bytes().to_vec())
            .without_barrier()
            .with_timeout(LAUNCH_TIMEOUT)
    }

    /// Buffers for messages read from the card of `source`.
    fn incoming(
        &self,
        source: &Endpoint<'d, T>,
        flag_offset: u64,
        payload_offset: u64,
    ) -> Result<Incoming<'d>> {
        let bytes = self.message_bytes as usize;
        let joined = self.protocol == Protocol::Joined;
        let first_read = if joined {
            (payload_offset - flag_offset) as usize + bytes
        } else {
            et_abi::CACHE_LINE
        };
        Ok(Incoming {
            flag_offset,
            payload_offset,
            flag: source.device.alloc_pinned(first_read)?,
            payload: (bytes > 0 && !joined)
                .then(|| source.device.alloc_pinned(bytes))
                .transpose()?,
        })
    }

    /// Buffers for messages written to the card of `target`.
    fn outgoing(
        &self,
        target: &Endpoint<'d, T>,
        flag_offset: u64,
        payload_offset: u64,
    ) -> Result<Outgoing<'d>> {
        let bytes = self.message_bytes as usize;
        let mut flag = target.device.alloc_pinned(et_abi::CACHE_LINE)?;
        flag.as_mut_slice().fill(0);
        Ok(Outgoing {
            flag_offset,
            payload_offset,
            flag,
            payload: (bytes > 0)
                .then(|| target.device.alloc_pinned(bytes))
                .transpose()?,
        })
    }

    /// Carries every message of the run, in the order of the iterations.
    fn transfer_all(&self, durations: &mut Durations) -> Result<()> {
        let ping = &self.ping;
        let reply_offset = channel_reply_data_offset(self.message_bytes);
        let mut from_ping = self.incoming(
            ping,
            CHANNEL_FORWARD_FLAG_OFFSET,
            CHANNEL_FORWARD_DATA_OFFSET,
        )?;
        let mut to_ping = self.outgoing(ping, CHANNEL_REPLY_FLAG_OFFSET, reply_offset)?;
        let mut start = Instant::now();
        let Some(pong) = &self.pong else {
            return (1..=u64::from(ITERATIONS)).try_for_each(|iteration| {
                self.receive(ping, &mut from_ping, iteration, durations)?;
                // The reply expected by the kernel is the complement.
                self.fill(&from_ping, &mut to_ping, |byte| !byte);
                self.send(ping, &mut to_ping, iteration, durations)?;
                durations.round_trip.push(start.elapsed());
                start = Instant::now();
                Ok(())
            });
        };
        let mut to_pong = self.outgoing(
            pong,
            CHANNEL_FORWARD_FLAG_OFFSET,
            CHANNEL_FORWARD_DATA_OFFSET,
        )?;
        let mut from_pong = self.incoming(pong, CHANNEL_REPLY_FLAG_OFFSET, reply_offset)?;
        (1..=u64::from(ITERATIONS)).try_for_each(|iteration| {
            self.receive(ping, &mut from_ping, iteration, durations)?;
            self.fill(&from_ping, &mut to_pong, |byte| byte);
            self.send(pong, &mut to_pong, iteration, durations)?;
            self.receive(pong, &mut from_pong, iteration, durations)?;
            self.fill(&from_pong, &mut to_ping, |byte| byte);
            self.send(ping, &mut to_ping, iteration, durations)?;
            durations.round_trip.push(start.elapsed());
            start = Instant::now();
            Ok(())
        })
    }

    /// Runs the kernels, transfers every message and reports the medians.
    fn execute(
        &self,
        ping_kernel: &LoadedKernel,
        pong_kernel: Option<&LoadedKernel>,
        clock_mhz: u32,
    ) -> Result<()> {
        let ping = &self.ping;
        let pong = self.pong.as_ref().zip(pong_kernel);
        let mut durations = Durations::default();

        let pong_launch = pong
            .map(|(pong, kernel)| {
                let options = self.launch_options(pong, PONG_SHIRE, clock_mhz);
                pong.device.launch_async(kernel, &options)
            })
            .transpose()?;
        let ping_launch = ping.device.launch_async(
            ping_kernel,
            &self.launch_options(ping, PING_SHIRE, clock_mhz),
        );
        let transferred = if ping_launch.is_ok() {
            self.transfer_all(&mut durations)
        } else {
            Ok(())
        };
        // Both launches are collected in every case: after a failed transfer
        // the kernels end by their own limit.
        let ping_result = ping_launch.and_then(|launch| ping.device.wait_launch(launch));
        let pong_result = match (pong, pong_launch) {
            (Some((pong, _)), Some(launch)) => pong.device.wait_launch(launch).map(|_| ()),
            _ => Ok(()),
        };

        let ping_words = ping.device.download(&ping.results)?;
        let ping_header = describe(&ping_words, CHANNEL_PING_HEADER_OFFSET);
        let pong_header = match pong {
            Some((pong, _)) => describe(
                &pong.device.download(&pong.results)?,
                CHANNEL_PONG_HEADER_OFFSET,
            ),
            None => Ok(()),
        };
        let label = format!("{} {} bytes", self.protocol.name(), self.message_bytes);
        transferred.map_err(|e| {
            Error::Protocol(format!(
                "{label}: {e}; ping {ping_header:?}; pong {pong_header:?}"
            ))
        })?;
        ping_result?;
        pong_result?;
        if let (Err(reason), _) | (_, Err(reason)) = (ping_header, pong_header) {
            return Err(Error::Protocol(format!("{label}: {reason}")));
        }

        let round_trips = &mut durations.round_trip;
        round_trips.drain(..WARMUP_ITERATIONS as usize);
        round_trips.sort_unstable();
        // Messages from card to card, each one read and one write, that a
        // round trip comprises.
        let messages_per_round_trip = if pong.is_some() { 2.0 } else { 1.0 };
        let per_message = |fraction: usize| {
            round_trips[round_trips.len() * fraction / 10].as_secs_f64() * 1.0e6
                / messages_per_round_trip
        };
        println!(
            "  {:<8} {:>10}   {:>10.1} {:>10.1}  | {:.1}, {:.1}, {:.1}, {:.1} | {:.2}",
            self.protocol.name(),
            self.message_bytes,
            per_message(5),
            per_message(9),
            median_microseconds(&mut durations.flag_read),
            median_microseconds(&mut durations.payload_read),
            median_microseconds(&mut durations.payload_write),
            median_microseconds(&mut durations.flag_write),
            durations.flag_read.len() as f64 / messages_per_round_trip / f64::from(ITERATIONS),
        );
        Ok(())
    }

    /// Waits for message `iteration` of `source` and reads its payload.
    fn receive(
        &self,
        source: &Endpoint<'d, T>,
        incoming: &mut Incoming<'d>,
        iteration: u64,
        durations: &mut Durations,
    ) -> Result<()> {
        let options = transfer_options();
        let expected = self.flag_value(iteration).to_le_bytes();
        let wait = Instant::now();
        loop {
            let start = Instant::now();
            source.device.memcpy_d2h_pinned_opts(
                source.buffer.addr() + incoming.flag_offset,
                &mut incoming.flag,
                &options,
            )?;
            durations.flag_read.push(start.elapsed());
            if incoming.flag.as_slice()[..8] == expected {
                break;
            }
            if wait.elapsed() > HOST_WAIT {
                return Err(Error::Protocol(format!(
                    "message {iteration} was not announced within {HOST_WAIT:?}"
                )));
            }
        }
        if let Some(payload) = &mut incoming.payload {
            let start = Instant::now();
            source.device.memcpy_d2h_pinned_opts(
                source.buffer.addr() + incoming.payload_offset,
                payload,
                &options,
            )?;
            durations.payload_read.push(start.elapsed());
        }
        Ok(())
    }

    /// Copies the payload received to the one to be sent, each byte mapped by
    /// `transform`.
    fn fill(&self, incoming: &Incoming, outgoing: &mut Outgoing, transform: impl Fn(u8) -> u8) {
        let Some(target) = &mut outgoing.payload else {
            return;
        };
        let source = match &incoming.payload {
            Some(payload) => payload.as_slice(),
            None => {
                let begin = (incoming.payload_offset - incoming.flag_offset) as usize;
                &incoming.flag.as_slice()[begin..]
            }
        };
        for (to, from) in target.as_mut_slice().iter_mut().zip(source) {
            *to = transform(*from);
        }
    }

    /// Writes the payload to the card of `target`, and then the flag.
    fn send(
        &self,
        target: &Endpoint<'d, T>,
        outgoing: &mut Outgoing<'d>,
        iteration: u64,
        durations: &mut Durations,
    ) -> Result<()> {
        let options = transfer_options();
        if let Some(payload) = &mut outgoing.payload {
            let start = Instant::now();
            target.device.memcpy_h2d_pinned_opts(
                payload,
                target.buffer.addr() + outgoing.payload_offset,
                &options,
            )?;
            durations.payload_write.push(start.elapsed());
        }
        outgoing.flag.as_mut_slice()[..8]
            .copy_from_slice(&self.flag_value(iteration).to_le_bytes());
        let start = Instant::now();
        target.device.memcpy_h2d_pinned_opts(
            &mut outgoing.flag,
            target.buffer.addr() + outgoing.flag_offset,
            &options,
        )?;
        durations.flag_write.push(start.elapsed());
        Ok(())
    }

    /// The flag by which the kernels announce message `iteration`.
    fn flag_value(&self, iteration: u64) -> u64 {
        (u64::from(self.epoch) << 32) | iteration
    }
}

fn transfer_options() -> DmaOptions {
    DmaOptions::new()
        .on_sq(TRANSFER_QUEUE)
        .with_timeout(HOST_WAIT)
}

/// Verifies the header that one Minion wrote at byte `offset` of the results.
fn describe(words: &[u64], offset: u64) -> std::result::Result<(), String> {
    let header = &words[(offset / 8) as usize..];
    let (status, errors) = (header[CHANNEL_HEADER_STATUS], header[CHANNEL_HEADER_ERRORS]);
    let completed = header[CHANNEL_HEADER_COMPLETED];
    if status == CHANNEL_STATUS_OK && errors == 0 && completed == u64::from(ITERATIONS) {
        return Ok(());
    }
    Err(format!(
        "status {status}, {errors} incorrect words, {completed} of {ITERATIONS} messages, \
         last flag {:#x}",
        header[CHANNEL_HEADER_LAST_FLAG]
    ))
}

/// Median in microseconds, or 0 where no transfer of the kind took place.
fn median_microseconds(durations: &mut [Duration]) -> f64 {
    durations.sort_unstable();
    durations
        .get(durations.len() / 2)
        .map_or(0.0, |duration| duration.as_secs_f64() * 1.0e6)
}
