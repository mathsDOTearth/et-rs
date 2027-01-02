//! Matrix-vector products divided between two ET-SoC-1 cards.
//!
//! Each card holds half of the columns of a matrix. It computes the product
//! with its half of the input, sends the partial sum to the other card, and
//! adds that of the other card, all within one launch. The host carries the
//! partial sums ([`ExchangeLink`]). The example verifies the sums and
//! determines from which size of matrix the division saves time.
//!
//! For each shape, three programs are run that consist of several products,
//! each with a copy of the weights of its own, so that no product finds its
//! weights in a cache:
//!
//! | Program | Phases for each product |
//! |---|---|
//! | `whole` | the product with the whole matrix |
//! | `half` | the product with the columns of this card |
//! | `divided` | as `half`, then the exchange and the sum |
//!
//! The difference between `divided` and `half` is the cost of an exchange. The
//! wide matrices represent several products whose partial sums are added
//! before a common exchange, as those of the experts of a layer.
//!
//! Verification: every output of `divided` must equal, in every bit, the sum
//! formed by the host from the partial sums that each half yields without an
//! exchange. That sum is also compared with the product of the whole matrix,
//! from which it differs by the rounding of the accumulation alone.
//!
//! With a single card, a host thread takes the place of the other card: it
//! answers each vector with the partial sum of the other half, as soon as the
//! vector arrives. An exchange then comprises the same transfers as between
//! two cards.
//!
//! ```text
//! cargo run --release -p et-llm-rs --example divided_matvec -- \
//!     et-llm-k-rs/target/riscv64imac-unknown-none-elf/release/decode-rs \
//!     [first index] [second index]
//! ```
//! Without indices, the first two cards present are used, or the only one.
//!
//! The emulator (`--features emu`) provides one device per process, hence only
//! the measurement with a single card. It verifies the sums; its durations
//! have no significance.

use std::env;
use std::process::ExitCode;
use std::thread;
use std::time::{Duration, Instant};

use et_llm::decode::{
    DecodeLauncher, DecodeProgram, DeviceMatrix, ExchangeLink, ExchangePeer, MatrixFormat,
    pack_q4_k_matrix, pack_q8_0_matrix,
};
use et_soc1::{Device, DeviceBuffer, Error, Result, Transport};

/// Format, rows and columns of each matrix. The columns of each half must be a
/// multiple of 256 for Q4_K.
#[cfg(not(feature = "emu"))]
const SHAPES: &[(MatrixFormat, u32, u32)] = &[
    (MatrixFormat::Q8_0, 1024, 1024),
    (MatrixFormat::Q8_0, 2048, 2048),
    (MatrixFormat::Q8_0, 2048, 8192),
    (MatrixFormat::Q4_K, 2048, 2048),
    (MatrixFormat::Q4_K, 2048, 4096),
    (MatrixFormat::Q4_K, 2048, 8192),
    (MatrixFormat::Q4_K, 2048, 16384),
];
#[cfg(feature = "emu")]
const SHAPES: &[(MatrixFormat, u32, u32)] = &[
    (MatrixFormat::Q8_0, 256, 512),
    (MatrixFormat::Q4_K, 512, 512),
];
/// Products of each program. More than the buffers of a link in rotation, so
/// that every buffer is reused within a launch.
const PRODUCTS: usize = if cfg!(feature = "emu") { 6 } else { 32 };
/// Launches of each program. The median duration is reported.
const LAUNCHES: usize = if cfg!(feature = "emu") { 2 } else { 21 };
/// Largest number of rows, and so the capacity of the link.
const MAX_ROWS: u32 = 2048;
/// Limit of each wait of one host thread for the other, which includes the
/// preparation of the matrices. The emulator executes about 10^5 cycles per
/// second.
const HOST_WAIT: Duration = Duration::from_secs(if cfg!(feature = "emu") { 900 } else { 60 });
/// Admitted difference between the sum of the halves and the product of the
/// whole matrix, relative to the largest element of the product.
const RELATIVE_TOLERANCE: f32 = 1e-4;

fn main() -> ExitCode {
    match run() {
        Ok(true) => {
            println!("\nPASS");
            ExitCode::SUCCESS
        }
        Ok(false) => {
            println!("\nFAIL");
            ExitCode::FAILURE
        }
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<bool> {
    let mut arguments = env::args().skip(1);
    let elf_path = arguments
        .next()
        .expect("usage: divided_matvec <decode-rs> [first index] [second index]");
    let elf = std::fs::read(&elf_path).map_err(|e| Error::io("read decode ELF", e))?;
    let indices: Vec<u32> = arguments
        .map(|text| text.parse().expect("an index must be a u32"))
        .collect();
    run_on_cards(&elf, indices)
}

/// Boots the emulator of the SDK at `ET_SDK_PREFIX` (`/opt/et` by default),
/// whose log files go to `sysemu-run` in the current directory.
#[cfg(feature = "emu")]
fn run_on_cards(elf: &[u8], _indices: Vec<u32>) -> Result<bool> {
    let sdk_prefix = env::var("ET_SDK_PREFIX").unwrap_or_else(|_| "/opt/et".to_string());
    std::fs::create_dir_all("sysemu-run").map_err(|e| Error::io("create run directory", e))?;
    let device = Device::open_emulator(sdk_prefix, "sysemu-run")?;
    with_host_as_second_card(&device, elf)
}

#[cfg(not(feature = "emu"))]
fn run_on_cards(elf: &[u8], mut indices: Vec<u32>) -> Result<bool> {
    if indices.is_empty() {
        indices = Device::indices()?;
        indices.truncate(2);
    }
    match indices[..] {
        [index] => {
            println!("card {index}, the host in place of a second card");
            with_host_as_second_card(&Device::open(index)?, elf)
        }
        [first, second] if first != second => {
            println!("cards {first} and {second}");
            let (first_vectors, second_vectors) = ExchangePeer::pair();
            let (first_control, second_control) = ExchangePeer::pair();
            thread::scope(|scope| {
                // A device is confined to the thread that opens it.
                let card = |index, half, vectors, control| {
                    scope.spawn(move || {
                        let device = Device::open(index)?;
                        let control = Control::new(control);
                        run_card(&device, elf, half, vectors, control, Counterpart::Card)
                    })
                };
                let first = card(first, 0, first_vectors, first_control);
                let second = card(second, 1, second_vectors, second_control);
                let results = [first, second].map(|card| card.join().expect("thread of a card"));
                // The failure of one card ends the other as well; both are
                // shown, as either may be the cause.
                for error in results.iter().filter_map(|result| result.as_ref().err()) {
                    eprintln!("error: {error}");
                }
                let [first, second] = results;
                Ok(first? & second?)
            })
        }
        _ => {
            eprintln!("one card or two different cards are required");
            Ok(false)
        }
    }
}

/// Runs the card of `device` against a host thread that answers each vector.
fn with_host_as_second_card<Tr: Transport>(device: &Device<Tr>, elf: &[u8]) -> Result<bool> {
    let (card_vectors, host_vectors) = ExchangePeer::pair();
    let (card_control, host_control) = ExchangePeer::pair();
    thread::scope(|scope| {
        scope.spawn(move || {
            let mut control = Control::new(host_control);
            let mut exchange = 0;
            // The thread ends when that of the card does, whose result is
            // the one reported.
            while let Ok(partial) = control.receive() {
                for _ in 0..PRODUCTS * LAUNCHES {
                    let answered = host_vectors
                        .receive(exchange, HOST_WAIT)
                        .and_then(|_| host_vectors.send(exchange, &partial));
                    if answered.is_err() {
                        return;
                    }
                    exchange += 1;
                }
            }
        });
        run_card(
            device,
            elf,
            0,
            card_vectors,
            Control::new(card_control),
            Counterpart::Host,
        )
    })
}

/// What holds the other half of each matrix.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Counterpart {
    Card,
    Host,
}

/// The connection by which the host threads compare results and begin their
/// launches together, apart from that of the exchanges.
struct Control {
    peer: ExchangePeer,
    sent: u64,
    received: u64,
}

impl Control {
    fn new(peer: ExchangePeer) -> Self {
        Self {
            peer,
            sent: 0,
            received: 0,
        }
    }

    fn send(&mut self, values: &[f32]) -> Result<()> {
        self.sent += 1;
        self.peer.send(self.sent - 1, values)
    }

    fn receive(&mut self) -> Result<Vec<f32>> {
        self.received += 1;
        self.peer.receive(self.received - 1, HOST_WAIT)
    }

    /// Returns once the other thread has reached the same point.
    fn meet(&mut self) -> Result<()> {
        self.send(&[])?;
        self.receive().map(drop)
    }
}

/// Measures every shape on one card, which holds half `half` of each matrix.
/// Returns whether every output was correct.
fn run_card<Tr: Transport>(
    device: &Device<Tr>,
    elf: &[u8],
    half: u32,
    vectors: ExchangePeer,
    mut control: Control,
    counterpart: Counterpart,
) -> Result<bool> {
    let kernel = device.load_kernel(elf)?;
    let n_shires = device.topology()?.shire_mask.trailing_ones().min(63);
    let launcher = DecodeLauncher::new(device, &kernel, n_shires)?;
    // The products of a program are independent of one another here, whereas
    // those of a model that are not joined depend on their predecessors.
    launcher.set_joined_products(false);
    let mut link = ExchangeLink::new(&launcher, vectors, MAX_ROWS)?;
    if cfg!(feature = "emu") {
        link.set_timeout(HOST_WAIT);
    }
    if half == 0 {
        println!(
            "decode-rs on {n_shires} shires; median of {LAUNCHES} launches of {PRODUCTS} \
             products, us per product"
        );
        println!(
            "  format   rows   cols |    whole     half  divided | exchange | whole/divided | \
             difference"
        );
    }
    let mut correct = true;
    for &(format, rows, cols) in SHAPES {
        let case = Case::new(&launcher, format, rows, cols)?;
        let own = case.half(half)?;
        let other = match counterpart {
            Counterpart::Card => {
                control.send(&own)?;
                control.receive()?
            }
            Counterpart::Host => {
                let other = case.half(1 - half)?;
                control.send(&other)?;
                other
            }
        };
        let expected: Vec<f32> = own.iter().zip(&other).map(|(a, b)| a + b).collect();

        let mut durations = [const { Vec::new() }; 3];
        let mut whole_product = Vec::new();
        let mut incorrect = 0_usize;
        for _ in 0..LAUNCHES {
            for (program_index, columns) in [Columns::Whole, Columns::Half(half)]
                .into_iter()
                .enumerate()
            {
                let program = case.program(columns)?;
                if counterpart == Counterpart::Card {
                    control.meet()?;
                }
                let start = Instant::now();
                program.run()?;
                durations[program_index].push(start.elapsed());
                if columns == Columns::Whole {
                    whole_product = case.output(0)?;
                }
            }

            let program = case.divided_program(half, &mut link)?;
            if counterpart == Counterpart::Card {
                control.meet()?;
            }
            let start = Instant::now();
            link.run(&program)?;
            durations[2].push(start.elapsed());
            for product in 0..PRODUCTS {
                incorrect += case
                    .output(product)?
                    .iter()
                    .zip(&expected)
                    .filter(|(actual, expected)| actual.to_bits() != expected.to_bits())
                    .count();
            }
        }

        let largest = whole_product.iter().fold(0.0_f32, |a, b| a.max(b.abs()));
        let difference = whole_product
            .iter()
            .zip(&expected)
            .fold(0.0_f32, |a, (x, y)| a.max((x - y).abs()))
            / largest;
        // Written so that a NaN is a failure.
        let within_tolerance = difference <= RELATIVE_TOLERANCE;
        let [whole, half_alone, divided] = durations.map(median_us_per_product);
        if half == 0 {
            println!(
                "  {:<6} {rows:>6} {cols:>6} | {whole:>8.1} {half_alone:>8.1} {divided:>8.1} | \
                 {:>8.1} | {:>13.2} | {difference:.1e}",
                format!("{format:?}"),
                divided - half_alone,
                whole / divided,
            );
        }
        if incorrect > 0 || !within_tolerance {
            println!(
                "  FAIL half {half}, {format:?} {rows} x {cols}: {incorrect} elements differ \
                 from the sum of the halves, which differs by {difference:.1e} from the whole \
                 product"
            );
            correct = false;
        }
    }
    Ok(correct)
}

fn median_us_per_product(mut durations: Vec<Duration>) -> f64 {
    durations.sort_unstable();
    durations[durations.len() / 2].as_secs_f64() * 1e6 / PRODUCTS as f64
}

/// The columns with which a program computes its products.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Columns {
    Whole,
    Half(u32),
}

/// A matrix, its halves and an input on one card.
struct Case<'l, 'a, Tr: Transport> {
    launcher: &'l DecodeLauncher<'a, Tr>,
    format: MatrixFormat,
    rows: u32,
    cols: u32,
    /// The packed whole matrix, once for each product.
    whole: Vec<DeviceBuffer<u8>>,
    /// Each packed half, once for each product.
    halves: [Vec<DeviceBuffer<u8>>; 2],
    input: DeviceBuffer<f32>,
    outputs: Vec<DeviceBuffer<f32>>,
}

impl<'l, 'a, Tr: Transport> Case<'l, 'a, Tr> {
    /// The generator has a fixed seed, so that both cards hold the same
    /// matrix.
    fn new(
        launcher: &'l DecodeLauncher<'a, Tr>,
        format: MatrixFormat,
        rows: u32,
        cols: u32,
    ) -> Result<Self> {
        let device = launcher.device();
        let mut generator = XorShift(0x9e37_79b9_7f4a_7c15);
        let tensor = tensor(&mut generator, format, rows, cols);
        let row_bytes = tensor.len() / rows as usize;
        let half_tensor = |half: usize| -> Vec<u8> {
            tensor
                .chunks_exact(row_bytes)
                .flat_map(|row| &row[half * row_bytes / 2..(half + 1) * row_bytes / 2])
                .copied()
                .collect()
        };
        let copies = |cols: u32, tensor: &[u8]| -> Result<Vec<DeviceBuffer<u8>>> {
            let packed = match format {
                MatrixFormat::Q8_0 => pack_q8_0_matrix(rows, cols, tensor)?,
                MatrixFormat::Q4_K => pack_q4_k_matrix(rows, cols, tensor)?,
                other => unreachable!("no case has {other:?} weights"),
            };
            (0..PRODUCTS).map(|_| device.upload(&packed)).collect()
        };
        let input: Vec<f32> = (0..cols).map(|_| generator.uniform()).collect();
        Ok(Self {
            launcher,
            format,
            rows,
            cols,
            whole: copies(cols, &tensor)?,
            halves: [
                copies(cols / 2, &half_tensor(0))?,
                copies(cols / 2, &half_tensor(1))?,
            ],
            input: device.upload(&input)?,
            outputs: (0..PRODUCTS)
                .map(|_| device.upload(&vec![f32::NAN; rows as usize]))
                .collect::<Result<_>>()?,
        })
    }

    /// Appends product `product` with `columns` of the matrix to `program`.
    fn append(
        &self,
        program: &mut DecodeProgram<'_, 'a, Tr>,
        product: usize,
        columns: Columns,
        output: u64,
    ) -> Result<()> {
        let (weights, input, cols) = match columns {
            Columns::Whole => (&self.whole, self.input.addr(), self.cols),
            Columns::Half(half) => (
                &self.halves[half as usize],
                self.input.addr() + u64::from(half * self.cols / 2) * 4,
                self.cols / 2,
            ),
        };
        let weights = DeviceMatrix {
            address: weights[product].addr(),
            format: self.format,
        };
        program.matvec(weights, input, None, output, self.rows, cols)
    }

    /// The products with `columns` of the matrix, without an exchange.
    fn program(&self, columns: Columns) -> Result<DecodeProgram<'l, 'a, Tr>> {
        let mut program = self.launcher.program();
        for (product, output) in self.outputs.iter().enumerate() {
            self.append(&mut program, product, columns, output.addr())?;
        }
        Ok(program)
    }

    /// The products with half `half` of the columns, each followed by the
    /// exchange of its partial sum.
    fn divided_program(
        &self,
        half: u32,
        link: &mut ExchangeLink<'l, 'a, Tr>,
    ) -> Result<DecodeProgram<'l, 'a, Tr>> {
        let mut program = self.launcher.program();
        for (product, output) in self.outputs.iter().enumerate() {
            let exchange = link.exchange(self.rows)?;
            self.append(
                &mut program,
                product,
                Columns::Half(half),
                exchange.partial(),
            )?;
            program.exchange_sum(&exchange, output.addr())?;
        }
        Ok(program)
    }

    /// The product with half `half` of the columns.
    fn half(&self, half: u32) -> Result<Vec<f32>> {
        self.program(Columns::Half(half))?.run()?;
        self.output(0)
    }

    fn output(&self, product: usize) -> Result<Vec<f32>> {
        self.launcher.device().download(&self.outputs[product])
    }
}

/// A row-major `rows x cols` GGUF tensor of random blocks, whose scales have
/// magnitudes between `2^-14` and `2^-6`.
fn tensor(generator: &mut XorShift, format: MatrixFormat, rows: u32, cols: u32) -> Vec<u8> {
    // The bytes of a block and the positions of its f16 scales.
    let (block_bytes, block_columns, scales): (usize, u32, &[usize]) = match format {
        MatrixFormat::Q8_0 => (34, 32, &[0]),
        MatrixFormat::Q4_K => (144, 256, &[0, 2]),
        other => unreachable!("no case has {other:?} weights"),
    };
    let blocks = (rows * (cols / block_columns)) as usize;
    let mut tensor: Vec<u8> = (0..blocks * block_bytes)
        .map(|_| (generator.next() >> 56) as u8)
        .collect();
    for block in tensor.chunks_exact_mut(block_bytes) {
        for &position in scales {
            let random = generator.next();
            let sign = ((random >> 63) as u16) << 15;
            let exponent = 1 + (random >> 10) as u16 % 8;
            let scale = sign | (exponent << 10) | (random as u16 & 0x03ff);
            block[position..position + 2].copy_from_slice(&scale.to_le_bytes());
        }
    }
    tensor
}

/// Marsaglia's xorshift64 generator.
struct XorShift(u64);

impl XorShift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// The next value in [-1, 1), exactly representable as f32.
    fn uniform(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1_u32 << 23) as f32) - 1.0
    }
}
