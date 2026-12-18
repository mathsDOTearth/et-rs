//! PS arithmetic and transcendental accuracy: measures `FEXP.PS` (2^x),
//! `FLOG.PS` (log2 x) and `FRCP.PS` (1/x) on ET-SoC-1 silicon against an f64
//! reference, checks `FADD.PS`, `FSUB.PS`, `FMUL.PS`, `FMAX.PS`, `FMIN.PS`
//! and `FMADD.PS` bit-exactly, and checks the special cases specified by the
//! PRM.
//!
//! Ten launches of `ps-math-test-rs` are made:
//!
//! 1. **copy**: FLQ2 load and FSQ2 store with no arithmetic. Every lane must
//!    be bit-identical to its input, including NaN payloads and subnormals.
//!    The arithmetic results are only meaningful if this passes.
//! 2. **exp2**, 3. **log2**, 4. **reciprocal**: each input set combines the
//!    special values of that function, a strided sample of the whole f32 bit
//!    space (every 1021st pattern, about 4.2 million values covering every
//!    exponent, both signs, subnormals and NaNs) and one million pseudo-random
//!    values in the function's numerically interesting domain.
//! 5. **add**, 6. **subtract**, 7. **multiply**, 8. **maximum**,
//!    9. **minimum**, 10. **multiply-add**: each operand set combines every
//!    ordered pair of special operands with one million pseudo-random pairs
//!    drawn from four categories (see [`operand_pairs`]). The kernel
//!    evaluates each pair in both operand orders, so every pair yields two
//!    checked lanes.
//!
//! # Expected results: transcendental functions
//!
//! The PRM specifies a maximum error of 1 ULP with round-towards-zero,
//! subnormal inputs treated as zero and subnormal results flushed to zero.
//! Each input is classified as:
//!
//! - **exact**: a special case with a single correct bit pattern (for
//!   example 2^-inf = +0, log2(+-0) = -inf, 1/-0 = -inf, and the saturating
//!   ranges 2^x = +0 for x < -126, 2^x = +inf for x >= 128, 1/x = +-0 for
//!   |x| > 2^126). The output must match bit-exactly, sign included;
//! - **NaN**: any quiet NaN is accepted;
//! - **approximate**: the error is `|result - reference| / ulp(reference)`,
//!   with the reference computed in f64 and `ulp` the spacing of f32 values
//!   at the reference's binade (no smaller than 2^-149). The function passes
//!   if no approximate lane exceeds its regression limit.
//!
//! # Measured accuracy (aifoundry3, 2026-10-02)
//!
//! The PRM's 1 ULP bound holds for `FRCP.PS` only. Maximum errors over this
//! input set were 1.313 ULP for `FEXP.PS` (0.18% of lanes above 1 ULP),
//! 2.379 ULP for `FLOG.PS` (1.5% above 1 ULP, worst where the result
//! approaches zero) and 0.998 ULP for `FRCP.PS`. No function truncates
//! consistently towards zero: 34%, 1.5% and 47% of results respectively
//! exceed the exact value in magnitude. Every special case matched the PRM
//! bit-exactly. The regression limits ([`Operation::ulp_limit`]) are set just
//! above these measurements, so that a pass on correct silicon is reproducible
//! and a change in the hardware or the wrappers is detected; lanes beyond the
//! PRM's 1 ULP are counted separately for information.
//!
//! # Expected results: arithmetic
//!
//! The PRM specifies IEEE 754 arithmetic under the rounding mode encoded in
//! the instruction (round to nearest, ties to even, in every wrapper), with
//! two departures: subnormal inputs are treated as zero of the same sign,
//! and a result whose exact value is smaller in magnitude than the least
//! normal (tininess detected before rounding) is replaced by zero of the
//! same sign. The reference flushes subnormal operands, evaluates the
//! operation in host f32 arithmetic (correctly rounded; `mul_add` for
//! `FMADD.PS`) and flushes a tiny result. Every lane must then match
//! bit-exactly, except that:
//!
//! - any quiet NaN is accepted where the result is NaN;
//! - `FMAX.PS` and `FMIN.PS` implement maximumNumber and minimumNumber
//!   (a NaN operand yields the other operand; -0 orders below +0). Whether
//!   they flush subnormal operands is not specified, so where flushing
//!   changes the result both the flushed and the unflushed patterns are
//!   accepted. On aifoundry3 (2026-12-18) the flushed pattern was observed
//!   in every such lane (about 526,000 for each instruction);
//! - for `FMADD.PS` with a rounded result of magnitude exactly 2^-126, the
//!   exact value may lie immediately below the threshold, which the host cannot
//!   always resolve; both the flushed zero and 2^-126 are accepted. On
//!   aifoundry3 all 44 such lanes of one run returned 2^-126.
//!
//! The number of lanes in which each alternative was observed is reported,
//! together with the largest distance in ULP of any mismatching result.
//!
//! The output is prefilled with a signalling-NaN sentinel, which no
//! arithmetic instruction produces, so an unwritten lane cannot satisfy a NaN
//! expectation.
//!
//! # Usage
//! ```text
//! cargo run --release --example ps_math_test -- <ps-math-test-rs> [shires]
//! ```
//! `shires` limits the run to the lowest `shires` present shires; it defaults
//! to all present. Build the kernel ELF (no file extension) with:
//! ```text
//! cargo build --release --bin ps-math-test-rs
//! ```
//! The reference model of the arithmetic operations has host-only unit tests:
//! ```text
//! cargo test -p et-rs --example ps_math_test
//! ```

use std::process::ExitCode;

use et_abi::{
    DeviceArgs, PS_MATH_OP_ADD, PS_MATH_OP_COPY, PS_MATH_OP_EXP2, PS_MATH_OP_LOG2,
    PS_MATH_OP_MAXIMUM, PS_MATH_OP_MINIMUM, PS_MATH_OP_MULTIPLY, PS_MATH_OP_MULTIPLY_ADD,
    PS_MATH_OP_RECIPROCAL, PS_MATH_OP_SUBTRACT, PsMathTestArgs,
};
use et_soc1::{Device, LaunchOptions, LoadedKernel};

/// `f32` elements per kernel unit (one 64-byte cache line).
const UNIT_ELEMENTS: usize = 16;
/// Output prefill: a signalling NaN, never produced by arithmetic.
const SENTINEL_BITS: u32 = 0x7FBA_DBAD;
/// Stride through the f32 bit space for the whole-range sample; odd, so the
/// multiples are distinct modulo 2^32.
const BIT_SPACE_STRIDE: u64 = 1021;
/// Pseudo-random values drawn from each function's interesting domain.
const DOMAIN_SAMPLES: usize = 1 << 20;
/// Pseudo-random operand pairs for each arithmetic operation.
const ARITHMETIC_PAIR_SAMPLES: usize = 1 << 20;
/// Operand pairs per kernel unit: `a` fills the first register, `b` the
/// second.
const PAIRS_PER_UNIT: usize = UNIT_ELEMENTS / 2;
/// Error bound stated by the PRM for all three functions, in ULP; reported,
/// not enforced.
const PRM_ULP_BOUND: f64 = 1.0;
/// Failing lanes printed per function, largest error first.
const REPORT_LIMIT: usize = 8;

const SIGN_BIT: u32 = 0x8000_0000;
const QUIET_NAN: u32 = 0x7FC0_0000;
const SIGNALLING_NAN: u32 = 0x7FA0_0000;
const NEGATIVE_QUIET_NAN: u32 = 0xFFC0_0000;
const MIN_SUBNORMAL: u32 = 0x0000_0001;
const MAX_SUBNORMAL: u32 = 0x007F_FFFF;
const MIN_NORMAL: u32 = 0x0080_0000;
/// Mask of the exponent and significand fields.
const MAGNITUDE_MASK: u32 = !SIGN_BIT;
/// Exponent bias of f32.
const EXPONENT_BIAS: i32 = 127;
/// Width of the f32 significand field.
const SIGNIFICAND_BITS: u32 = 23;

/// Special operands common to every operation: signed zeros, the extreme
/// subnormals and normals, infinities and NaNs of both kinds.
const SPECIAL_BITS: [u32; 15] = [
    0,
    SIGN_BIT,
    MIN_SUBNORMAL,
    MIN_SUBNORMAL | SIGN_BIT,
    MAX_SUBNORMAL,
    MAX_SUBNORMAL | SIGN_BIT,
    MIN_NORMAL,
    MIN_NORMAL | SIGN_BIT,
    0x7F7F_FFFF,
    0xFF7F_FFFF,
    0x7F80_0000,
    0xFF80_0000,
    QUIET_NAN,
    SIGNALLING_NAN,
    NEGATIVE_QUIET_NAN,
];

/// The function under test.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Operation {
    Copy,
    Exp2,
    Log2,
    Reciprocal,
    Add,
    Subtract,
    Multiply,
    Maximum,
    Minimum,
    MultiplyAdd,
}

impl Operation {
    /// Every operation, in launch order; the copy comes first so that a
    /// faulty load or store path is detected before any arithmetic result is
    /// examined.
    const ALL: [Operation; 10] = [
        Operation::Copy,
        Operation::Exp2,
        Operation::Log2,
        Operation::Reciprocal,
        Operation::Add,
        Operation::Subtract,
        Operation::Multiply,
        Operation::Maximum,
        Operation::Minimum,
        Operation::MultiplyAdd,
    ];

    fn code(self) -> u32 {
        match self {
            Operation::Copy => PS_MATH_OP_COPY,
            Operation::Exp2 => PS_MATH_OP_EXP2,
            Operation::Log2 => PS_MATH_OP_LOG2,
            Operation::Reciprocal => PS_MATH_OP_RECIPROCAL,
            Operation::Add => PS_MATH_OP_ADD,
            Operation::Subtract => PS_MATH_OP_SUBTRACT,
            Operation::Multiply => PS_MATH_OP_MULTIPLY,
            Operation::Maximum => PS_MATH_OP_MAXIMUM,
            Operation::Minimum => PS_MATH_OP_MINIMUM,
            Operation::MultiplyAdd => PS_MATH_OP_MULTIPLY_ADD,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Operation::Copy => "copy (FLQ2/FSQ2)",
            Operation::Exp2 => "FEXP.PS 2^x",
            Operation::Log2 => "FLOG.PS log2 x",
            Operation::Reciprocal => "FRCP.PS 1/x",
            Operation::Add => "FADD.PS a + b",
            Operation::Subtract => "FSUB.PS a - b",
            Operation::Multiply => "FMUL.PS a * b",
            Operation::Maximum => "FMAX.PS maximumNumber(a, b)",
            Operation::Minimum => "FMIN.PS minimumNumber(a, b)",
            Operation::MultiplyAdd => "FMADD.PS a * a + b",
        }
    }

    /// Whether the operation takes an operand pair and is checked
    /// bit-exactly, rather than taking one operand and being checked against
    /// an error bound.
    fn is_arithmetic(self) -> bool {
        matches!(
            self,
            Operation::Add
                | Operation::Subtract
                | Operation::Multiply
                | Operation::Maximum
                | Operation::Minimum
                | Operation::MultiplyAdd
        )
    }

    /// Regression limit on the error of an approximate lane, in ULP, set
    /// just above the maximum measured on hardware (see the module
    /// documentation). The arithmetic operations admit no error.
    fn ulp_limit(self) -> f64 {
        match self {
            Operation::Exp2 => 1.5,
            Operation::Log2 => 2.5,
            Operation::Reciprocal => 1.0,
            _ => 0.0,
        }
    }
}

/// The correct result for one input lane.
#[derive(Clone, Copy)]
enum Expected {
    /// Exactly this bit pattern.
    Exact(u32),
    /// Any quiet NaN.
    NotANumber,
    /// Within [`Operation::ulp_limit`] of this reference value.
    Approximate(f64),
}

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
    let kernel_path = argv.get(1).cloned().unwrap_or_else(|| {
        eprintln!("usage: ps_math_test <ps-math-test-rs> [shires]");
        std::process::exit(2);
    });
    let elf = std::fs::read(&kernel_path).map_err(|e| et_soc1::Error::io("read kernel ELF", e))?;

    let device = Device::open(0)?;
    let topo = device.topology()?;
    let max_shires = topo.num_shires() as usize;
    let n_shires = argv
        .get(2)
        .and_then(|s| s.parse::<usize>().ok())
        .map(|k| k.clamp(1, max_shires))
        .unwrap_or(max_shires);
    let mut shire_mask = 0u64;
    for shire in (0..u64::BITS)
        .filter(|&s| topo.shire_mask & (1 << s) != 0)
        .take(n_shires)
    {
        shire_mask |= 1 << shire;
    }
    println!("Device: {max_shires} shires present; running {n_shires} (mask {shire_mask:#x})");

    let kernel = device.load_kernel(&elf)?;

    let mut failed = Vec::new();
    for operation in Operation::ALL {
        let passed = if operation.is_arithmetic() {
            let pairs = operand_pairs(operation);
            let outputs = execute_pairs(&device, &kernel, shire_mask, operation, &pairs)?;
            check_arithmetic(operation, &pairs, &outputs)
        } else {
            let inputs = inputs_for(operation);
            let outputs = execute(&device, &kernel, shire_mask, operation, &inputs)?;
            if operation == Operation::Copy {
                check_copy(&inputs, &outputs)
            } else {
                check_function(operation, &inputs, &outputs)
            }
        };
        if !passed {
            failed.push(operation.name());
            if operation == Operation::Copy {
                return Err(et_soc1::Error::Protocol(
                    "FLQ2/FSQ2 copy failed; arithmetic results would be meaningless".into(),
                ));
            }
        }
    }

    if failed.is_empty() {
        println!(
            "\nPS MATH PASSED: all functions within their limits, all arithmetic and special \
             cases exact"
        );
        Ok(())
    } else {
        Err(et_soc1::Error::Protocol(format!(
            "PS MATH FAILED: {}",
            failed.join(", ")
        )))
    }
}

/// Uploads `inputs` (padded to whole units), launches the kernel for
/// `operation` and returns the outputs corresponding to `inputs`.
fn execute(
    device: &Device,
    kernel: &LoadedKernel,
    shire_mask: u64,
    operation: Operation,
    inputs: &[f32],
) -> et_soc1::Result<Vec<f32>> {
    let padded_len = inputs.len().next_multiple_of(UNIT_ELEMENTS);
    let mut padded = inputs.to_vec();
    padded.resize(padded_len, 1.0);

    let input = device.upload(&padded)?;
    let output = device.upload(&vec![f32::from_bits(SENTINEL_BITS); padded_len])?;
    let args = PsMathTestArgs {
        input: input.addr(),
        output: output.addr(),
        count: padded_len as u64,
        shire_mask: shire_mask as u32,
        operation: operation.code(),
    };
    let opts = LaunchOptions::new(shire_mask).with_args(args.as_bytes().to_vec());
    device.launch(kernel, &opts)?;

    let mut results = device.download(&output)?;
    results.truncate(inputs.len());
    Ok(results)
}

/// Packs `pairs` into units (eight `a` operands, then the eight matching `b`
/// operands, padded with ones), launches the kernel for the arithmetic
/// `operation` and returns, for each pair, the results of the forward and
/// reversed operand orders: `(a op b, b op a)`, or `(a * a + b, b * b + a)`
/// for multiply-add.
fn execute_pairs(
    device: &Device,
    kernel: &LoadedKernel,
    shire_mask: u64,
    operation: Operation,
    pairs: &[(f32, f32)],
) -> et_soc1::Result<Vec<(f32, f32)>> {
    let mut packed = Vec::with_capacity(pairs.len().next_multiple_of(PAIRS_PER_UNIT) * 2);
    for unit in pairs.chunks(PAIRS_PER_UNIT) {
        let mut first = [1.0f32; PAIRS_PER_UNIT];
        let mut second = [1.0f32; PAIRS_PER_UNIT];
        for (slot, &(a, b)) in unit.iter().enumerate() {
            first[slot] = a;
            second[slot] = b;
        }
        packed.extend(first);
        packed.extend(second);
    }
    let outputs = execute(device, kernel, shire_mask, operation, &packed)?;
    Ok((0..pairs.len())
        .map(|pair| {
            let lane = pair / PAIRS_PER_UNIT * UNIT_ELEMENTS + pair % PAIRS_PER_UNIT;
            (outputs[lane], outputs[lane + PAIRS_PER_UNIT])
        })
        .collect())
}

/// Operand pairs for the arithmetic `operation`: every ordered pair of the
/// special operands, followed by [`ARITHMETIC_PAIR_SAMPLES`] pseudo-random
/// pairs drawn in turn from four categories:
///
/// - **bit patterns**: both operands uniform over the f32 bit space, hence
///   log-uniform in magnitude and including NaNs, infinities and
///   subnormals;
/// - **nearby exponents**: normal operands of random sign whose exponents
///   differ by at most 26, so that alignment, rounding and ties are
///   exercised rather than one operand dominating;
/// - **cancellation**: `b` within 64 ULP of `-a` or `a` (for multiply-add,
///   of `-(a * a)`), so that the leading bits cancel and the low-order
///   bits, and for multiply-add the absence of an intermediate rounding,
///   determine the result;
/// - **thresholds**: results near the least normal and near overflow (for
///   the maximum and minimum, operands among the zeros, subnormals and
///   least normals of either sign).
fn operand_pairs(operation: Operation) -> Vec<(f32, f32)> {
    let mut specials: Vec<f32> = SPECIAL_BITS.iter().map(|&b| f32::from_bits(b)).collect();
    specials.extend([
        1.0,
        -1.0,
        1.5,
        3.0,
        0.1,
        // Added to 1, 2^-24 is a tie that rounds down to even and
        // 3 * 2^-25 rounds up; added to 1 + 2^-23, 2^-24 is a tie that
        // rounds up to even.
        2f32.powi(-24),
        3.0 * 2f32.powi(-25),
        1.0 + 2f32.powi(-23),
        // Squares equal to the least normal (2^-126), below it (2^-128) and
        // beyond the largest finite value (2^128).
        2f32.powi(-63),
        2f32.powi(-64),
        2f32.powi(64),
    ]);
    let mut pairs: Vec<(f32, f32)> = specials
        .iter()
        .flat_map(|&a| specials.iter().map(move |&b| (a, b)))
        .collect();

    let mut generator = XorShift(0xD1B5_4A32_D192_ED03 ^ u64::from(operation.code()));
    for sample in 0..ARITHMETIC_PAIR_SAMPLES {
        let pair = match sample % 4 {
            0 => (
                f32::from_bits(generator.next_u64() as u32),
                f32::from_bits(generator.next_u64() as u32),
            ),
            1 => {
                let exponent = generator.range(-126, 127);
                let offset = generator.range(-26, 26);
                (
                    generator.normal(exponent),
                    generator.normal(exponent + offset),
                )
            }
            2 => cancelling_pair(operation, &mut generator),
            _ => threshold_pair(operation, &mut generator),
        };
        pairs.push(pair);
    }
    pairs
}

/// A pair whose forward result cancels in its leading bits.
fn cancelling_pair(operation: Operation, generator: &mut XorShift) -> (f32, f32) {
    if operation == Operation::MultiplyAdd {
        let a = generator.normal_in(-63, 63);
        let b = generator.perturbed(-(a * a), 64);
        (a, b)
    } else {
        let a = generator.normal_in(-126, 127);
        let b = generator.perturbed(a, 64);
        // Negating `b` makes the sum cancel; leaving it makes the difference
        // cancel.
        if generator.next_u64() & 1 == 0 {
            (a, -b)
        } else {
            (a, b)
        }
    }
}

/// A pair whose forward result lies near the least normal or near overflow.
fn threshold_pair(operation: Operation, generator: &mut XorShift) -> (f32, f32) {
    let near_overflow = generator.next_u64() & 1 == 0;
    match operation {
        Operation::Multiply => {
            let a_exponent = generator.range(-100, 100);
            let product_exponent = if near_overflow {
                generator.range(125, 129)
            } else {
                generator.range(-129, -124)
            };
            (
                generator.normal(a_exponent),
                generator.normal(product_exponent - a_exponent),
            )
        }
        Operation::MultiplyAdd => {
            if near_overflow {
                let a = generator.normal_in(62, 64);
                (a, generator.normal_in(120, 127))
            } else {
                let a = generator.normal_in(-64, -62);
                (a, generator.normal_in(-127, -124))
            }
        }
        Operation::Maximum | Operation::Minimum => {
            let mut small = || {
                let magnitude = (generator.next_u64() % u64::from(MIN_NORMAL + 1)) as u32;
                f32::from_bits(magnitude | (generator.next_u64() as u32 & SIGN_BIT))
            };
            (small(), small())
        }
        _ => {
            if near_overflow {
                let a = generator.normal(127);
                let b = generator.normal_in(102, 127).abs();
                (
                    a,
                    b.copysign(if generator.next_u64() & 1 == 0 { a } else { -a }),
                )
            } else {
                let a = generator.normal_in(-126, -123);
                let b = generator.perturbed(a, 1 << 20);
                (a, if operation == Operation::Add { -b } else { b })
            }
        }
    }
}

/// Input set for the copy or a transcendental `operation`: special values,
/// the strided bit-space sample and, for the transcendental functions, the
/// domain sample.
fn inputs_for(operation: Operation) -> Vec<f32> {
    let mut bits: Vec<u32> = SPECIAL_BITS.to_vec();
    let boundaries: &[f32] = match operation {
        Operation::Exp2 => &[
            1.0, -1.0, 0.5, -0.5, 1e-7, -1e-7, 127.0, -126.0, -125.5, 128.0, -127.0,
        ],
        Operation::Log2 => &[1.0, 2.0, 0.5, 3.0, 1e-30, 1e30, -1.0],
        Operation::Reciprocal => &[1.0, -1.0, 2.0, 3.0, -3.0, 7.0, 1e-30, 1e30],
        _ => &[],
    };
    bits.extend(boundaries.iter().map(|v| v.to_bits()));
    // Neighbours of the saturation thresholds and of 1.0.
    let neighbours: &[f32] = match operation {
        Operation::Exp2 => &[-126.0, 128.0],
        Operation::Log2 => &[1.0],
        Operation::Reciprocal => &[2f32.powi(126), -2f32.powi(126)],
        _ => &[],
    };
    for &value in neighbours {
        bits.push(value.to_bits() - 1);
        bits.push(value.to_bits() + 1);
    }

    // Strided whole-space sample.
    let mut pattern = 0u64;
    while pattern < 1 << 32 {
        bits.push(pattern as u32);
        pattern += BIT_SPACE_STRIDE;
    }

    let mut values: Vec<f32> = bits.into_iter().map(f32::from_bits).collect();

    // Domain sample.
    let mut generator = XorShift(0x9E37_79B9_7F4A_7C15 ^ u64::from(operation.code()));
    let domain_samples = if operation == Operation::Copy {
        0
    } else {
        DOMAIN_SAMPLES
    };
    for _ in 0..domain_samples {
        let value = match operation {
            // Uniform over the transition region, including both saturation
            // thresholds.
            Operation::Exp2 => (generator.unit() * 260.0 - 130.0) as f32,
            // Half log-uniform over all positive normals, half uniform over
            // [0.5, 2), where log2 approaches zero and relative error is most
            // demanding.
            Operation::Log2 => {
                if generator.next_u64() & 1 == 0 {
                    f32::from_bits(
                        MIN_NORMAL
                            + (generator.next_u64() % u64::from(0x7F80_0000 - MIN_NORMAL)) as u32,
                    )
                } else {
                    (0.5 + generator.unit() * 1.5) as f32
                }
            }
            // Log-uniform over all normals of either sign.
            Operation::Reciprocal => {
                let magnitude = MIN_NORMAL
                    + (generator.next_u64() % u64::from(0x7F80_0000 - MIN_NORMAL)) as u32;
                f32::from_bits(magnitude | (generator.next_u64() as u32 & SIGN_BIT))
            }
            _ => unreachable!("no domain sample for {}", operation.name()),
        };
        values.push(value);
    }
    values
}

/// Verifies that every lane of the copy is bit-identical to its input.
fn check_copy(inputs: &[f32], outputs: &[f32]) -> bool {
    let mismatches: Vec<usize> = (0..inputs.len())
        .filter(|&i| inputs[i].to_bits() != outputs[i].to_bits())
        .collect();
    println!("\n{}: {} lanes", Operation::Copy.name(), inputs.len());
    for &i in mismatches.iter().take(REPORT_LIMIT) {
        println!(
            "  FAIL lane {i}: input {:#010x}, output {:#010x}",
            inputs[i].to_bits(),
            outputs[i].to_bits()
        );
    }
    if mismatches.is_empty() {
        println!("  all lanes bit-exact");
        true
    } else {
        println!("  {} lanes differ", mismatches.len());
        false
    }
}

/// Classifies every lane, prints the error statistics and returns whether
/// the function met the specification.
fn check_function(operation: Operation, inputs: &[f32], outputs: &[f32]) -> bool {
    // Histogram buckets of approximate-lane error, upper bounds in ULP.
    const BUCKETS: [(f64, &str); 5] = [
        (0.0, "exact"),
        (0.5, "<= 0.5"),
        (1.0, "<= 1"),
        (2.0, "<= 2"),
        (f64::INFINITY, "> 2"),
    ];
    let mut histogram = [0usize; BUCKETS.len()];
    let mut approximate = 0usize;
    let mut rounded_away = 0usize;
    let mut beyond_prm_bound = 0usize;
    let mut max_absolute_error = 0f64;
    let mut worst: Option<(f64, usize, f64)> = None;
    let mut exact_cases = 0usize;
    let mut nan_cases = 0usize;
    // (error in ULP, description); special-case failures carry infinity.
    let mut failures: Vec<(f64, String)> = Vec::new();
    let mut nan_patterns: Vec<u32> = Vec::new();

    for (lane, (&input, &output)) in inputs.iter().zip(outputs).enumerate() {
        let output_bits = output.to_bits();
        match expected(operation, input) {
            Expected::Exact(bits) => {
                exact_cases += 1;
                if output_bits != bits {
                    failures.push((f64::INFINITY, format!(
                        "lane {lane}: input {input:e} ({:#010x}) gave {output:e} ({output_bits:#010x}), \
                         expected {:e} ({bits:#010x})",
                        input.to_bits(),
                        f32::from_bits(bits),
                    )));
                }
            }
            Expected::NotANumber => {
                nan_cases += 1;
                if !output.is_nan() || output_bits == SENTINEL_BITS {
                    failures.push((f64::INFINITY, format!(
                        "lane {lane}: input {input:e} ({:#010x}) gave {output:e} ({output_bits:#010x}), \
                         expected NaN",
                        input.to_bits(),
                    )));
                } else if !nan_patterns.contains(&output_bits) {
                    nan_patterns.push(output_bits);
                }
            }
            Expected::Approximate(reference) => {
                approximate += 1;
                let error = ulp_error(output, reference);
                let bucket = BUCKETS
                    .iter()
                    .position(|&(bound, _)| error <= bound)
                    .unwrap_or(BUCKETS.len() - 1);
                histogram[bucket] += 1;
                if f64::from(output).abs() > reference.abs() {
                    rounded_away += 1;
                }
                if error > PRM_ULP_BOUND {
                    beyond_prm_bound += 1;
                }
                // Absolute error is informative only where the result is
                // small; elsewhere it scales with the magnitude.
                if reference.abs() < 1.0 {
                    max_absolute_error =
                        max_absolute_error.max((f64::from(output) - reference).abs());
                }
                if worst.is_none_or(|(largest, _, _)| error > largest) {
                    worst = Some((error, lane, reference));
                }
                if error > operation.ulp_limit() {
                    failures.push((error, format!(
                        "lane {lane}: input {input:e} ({:#010x}) gave {output:e} ({output_bits:#010x}), \
                         reference {reference:e}, error {error:.3} ULP",
                        input.to_bits(),
                    )));
                }
            }
        }
    }

    println!(
        "\n{}: {} lanes ({approximate} approximate, {exact_cases} exact special, {nan_cases} NaN)",
        operation.name(),
        inputs.len()
    );
    if let Some((error, lane, reference)) = worst {
        println!(
            "  max error {error:.4} ULP at input {:e} ({:#010x}): output {:e}, reference {reference:e}",
            inputs[lane],
            inputs[lane].to_bits(),
            outputs[lane],
        );
    }
    let histogram_text: Vec<String> = BUCKETS
        .iter()
        .zip(histogram)
        .map(|(&(_, label), count)| format!("{label}: {count}"))
        .collect();
    println!("  error histogram: {}", histogram_text.join(", "));
    println!("  max absolute error where |reference| < 1: {max_absolute_error:e}");
    println!(
        "  above the PRM bound of {PRM_ULP_BOUND} ULP: {beyond_prm_bound} of {approximate}; \
         regression limit {} ULP",
        operation.ulp_limit()
    );
    println!(
        "  |result| > |reference| (not truncated towards zero): {rounded_away} of {approximate}"
    );
    let nan_text: Vec<String> = nan_patterns.iter().map(|b| format!("{b:#010x}")).collect();
    println!("  NaN results observed: [{}]", nan_text.join(", "));

    failures.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, failure) in failures.iter().take(REPORT_LIMIT) {
        println!("  FAIL {failure}");
    }
    if failures.is_empty() {
        println!("  PASS");
        true
    } else {
        println!("  {} lanes failed", failures.len());
        false
    }
}

/// The PRM-specified result of the copy or a transcendental `operation` on
/// `input`.
fn expected(operation: Operation, input: f32) -> Expected {
    if input.is_nan() {
        return Expected::NotANumber;
    }
    // Subnormal inputs are treated as zero of the same sign.
    let x = flush_subnormal(input);
    let negative = x.is_sign_negative();
    let signed_zero = if negative { SIGN_BIT } else { 0 };
    let signed_infinity = f32::INFINITY.to_bits() | signed_zero;
    match operation {
        Operation::Copy => Expected::Exact(input.to_bits()),
        Operation::Exp2 => {
            if x < -126.0 {
                Expected::Exact(0)
            } else if x >= 128.0 {
                Expected::Exact(f32::INFINITY.to_bits())
            } else if x == 0.0 {
                Expected::Exact(1f32.to_bits())
            } else {
                Expected::Approximate(f64::from(x).exp2())
            }
        }
        Operation::Log2 => {
            if x == 0.0 {
                Expected::Exact(f32::NEG_INFINITY.to_bits())
            } else if negative {
                Expected::NotANumber
            } else if x == f32::INFINITY {
                Expected::Exact(f32::INFINITY.to_bits())
            } else if x == 1.0 {
                Expected::Exact(0)
            } else {
                Expected::Approximate(f64::from(x).log2())
            }
        }
        Operation::Reciprocal => {
            if x == 0.0 {
                Expected::Exact(signed_infinity)
            } else if x.abs() > 2f32.powi(126) {
                // Includes +-inf.
                Expected::Exact(signed_zero)
            } else {
                Expected::Approximate(1.0 / f64::from(x))
            }
        }
        _ => unreachable!("{} is checked by arithmetic_expected", operation.name()),
    }
}

/// Error of `output` relative to `reference`, in units of the spacing of f32
/// values in the reference's binade. Non-finite outputs give infinity.
fn ulp_error(output: f32, reference: f64) -> f64 {
    if !output.is_finite() {
        return f64::INFINITY;
    }
    let biased_exponent = ((reference.to_bits() >> 52) & 0x7FF) as i32;
    let binade = (biased_exponent - 1023).max(-126);
    let ulp = 2f64.powi(binade - 23);
    (f64::from(output) - reference).abs() / ulp
}

/// The correct result for one arithmetic lane.
#[derive(Clone, Copy)]
enum ArithmeticExpected {
    /// Exactly this bit pattern.
    Exact(u32),
    /// Either pattern: `flushed` if the hardware flushes in this case,
    /// `unflushed` otherwise.
    FlushedOrUnflushed { flushed: u32, unflushed: u32 },
    /// Any quiet NaN.
    NotANumber,
}

/// Replaces a subnormal `value` by zero of the same sign.
fn flush_subnormal(value: f32) -> f32 {
    if value.is_subnormal() {
        f32::from_bits(value.to_bits() & SIGN_BIT)
    } else {
        value
    }
}

/// The PRM-specified result of the arithmetic `operation` on the lane
/// operands `(x, y)`: `x op y`, or `x * x + y` for multiply-add.
fn arithmetic_expected(operation: Operation, x: f32, y: f32) -> ArithmeticExpected {
    let (flushed_x, flushed_y) = (flush_subnormal(x), flush_subnormal(y));
    if matches!(operation, Operation::Maximum | Operation::Minimum) {
        let maximum = operation == Operation::Maximum;
        return match (
            maximum_number(maximum, flushed_x, flushed_y),
            maximum_number(maximum, x, y),
        ) {
            (Some(flushed), Some(unflushed)) if flushed == unflushed => {
                ArithmeticExpected::Exact(flushed)
            }
            (Some(flushed), Some(unflushed)) => {
                ArithmeticExpected::FlushedOrUnflushed { flushed, unflushed }
            }
            // Flushing preserves NaN-ness, so both are None.
            _ => ArithmeticExpected::NotANumber,
        };
    }

    // Host f32 arithmetic is correctly rounded to nearest, ties to even.
    let rounded = match operation {
        Operation::Add => flushed_x + flushed_y,
        Operation::Subtract => flushed_x - flushed_y,
        Operation::Multiply => flushed_x * flushed_y,
        Operation::MultiplyAdd => flushed_x.mul_add(flushed_x, flushed_y),
        _ => unreachable!("{} is not arithmetic", operation.name()),
    };
    if rounded.is_nan() {
        return ArithmeticExpected::NotANumber;
    }
    let signed_zero = rounded.to_bits() & SIGN_BIT;
    // Rounding is monotonic and the least normal is representable, so a
    // rounded magnitude below it implies an exact magnitude below it (the
    // result is tiny) and one above it implies the converse. Signed zeros
    // fall in the first case and are returned unchanged.
    let magnitude = rounded.abs();
    if magnitude < f32::MIN_POSITIVE {
        return ArithmeticExpected::Exact(signed_zero);
    }
    if magnitude > f32::MIN_POSITIVE {
        return ArithmeticExpected::Exact(rounded.to_bits());
    }
    // The rounded magnitude is exactly 2^-126. A sum or difference of f32
    // values of this size is exact, and so is a product evaluated in f64,
    // so the result is not tiny unless the f64 product lies below the
    // threshold. A multiply-add evaluated in f64 incurs one further
    // rounding, which can carry a value immediately below the threshold onto it, so
    // both results are accepted.
    let threshold = f64::from(f32::MIN_POSITIVE);
    match operation {
        Operation::Multiply => {
            let exact = f64::from(flushed_x) * f64::from(flushed_y);
            if exact.abs() < threshold {
                ArithmeticExpected::Exact(signed_zero)
            } else {
                ArithmeticExpected::Exact(rounded.to_bits())
            }
        }
        Operation::MultiplyAdd => {
            let wide = f64::from(flushed_x).mul_add(f64::from(flushed_x), f64::from(flushed_y));
            if wide.abs() < threshold {
                ArithmeticExpected::Exact(signed_zero)
            } else if wide.abs() > threshold {
                ArithmeticExpected::Exact(rounded.to_bits())
            } else {
                ArithmeticExpected::FlushedOrUnflushed {
                    flushed: signed_zero,
                    unflushed: rounded.to_bits(),
                }
            }
        }
        _ => ArithmeticExpected::Exact(rounded.to_bits()),
    }
}

/// maximumNumber (`maximum`) or minimumNumber of `x` and `y` as IEEE
/// 754-2019 defines them, with -0 ordered below +0: a NaN operand yields the
/// other operand, and two NaN operands yield `None`.
fn maximum_number(maximum: bool, x: f32, y: f32) -> Option<u32> {
    match (x.is_nan(), y.is_nan()) {
        (true, true) => None,
        (true, false) => Some(y.to_bits()),
        (false, true) => Some(x.to_bits()),
        (false, false) => {
            let choose_x = if x == y {
                // Equal values differ at most in the sign of zero.
                maximum == x.is_sign_positive()
            } else {
                maximum == (x > y)
            };
            Some(if choose_x { x.to_bits() } else { y.to_bits() })
        }
    }
}

/// Position of a non-NaN f32 in the total order of values, so that the
/// difference of two positions is their distance in ULP. The two zeros share
/// position 0.
fn ordered_position(bits: u32) -> i64 {
    let magnitude = i64::from(bits & MAGNITUDE_MASK);
    if bits & SIGN_BIT != 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// Checks every lane of the arithmetic `operation` bit-exactly, prints the
/// statistics and returns whether every lane matched. `outputs[i]` holds the
/// forward and reversed results for `pairs[i]`.
fn check_arithmetic(operation: Operation, pairs: &[(f32, f32)], outputs: &[(f32, f32)]) -> bool {
    let mut lanes = 0usize;
    let mut nan_cases = 0usize;
    let mut alternative_cases = 0usize;
    let mut flushed_observed = 0usize;
    let mut one_ulp_mismatches = 0usize;
    let mut largest_distance: Option<i64> = None;
    let mut nan_patterns: Vec<u32> = Vec::new();
    // (distance in ULP, description); NaN-related failures carry i64::MAX.
    let mut failures: Vec<(i64, String)> = Vec::new();

    let lane_operands = pairs
        .iter()
        .zip(outputs)
        .flat_map(|(&(a, b), &(forward, reverse))| [((a, b), forward), ((b, a), reverse)]);
    for (lane, ((x, y), output)) in lane_operands.enumerate() {
        lanes += 1;
        let output_bits = output.to_bits();
        let describe = |expected: &str| {
            format!(
                "lane {lane}: operands {x:e} ({:#010x}), {y:e} ({:#010x}) gave {output:e} \
                 ({output_bits:#010x}), expected {expected}",
                x.to_bits(),
                y.to_bits(),
            )
        };
        let permitted: &[u32] = match arithmetic_expected(operation, x, y) {
            ArithmeticExpected::NotANumber => {
                nan_cases += 1;
                if !output.is_nan() || output_bits == SENTINEL_BITS {
                    failures.push((i64::MAX, describe("NaN")));
                } else if !nan_patterns.contains(&output_bits) {
                    nan_patterns.push(output_bits);
                }
                continue;
            }
            ArithmeticExpected::Exact(bits) => &[bits],
            ArithmeticExpected::FlushedOrUnflushed { flushed, unflushed } => {
                alternative_cases += 1;
                if output_bits == flushed {
                    flushed_observed += 1;
                }
                &[flushed, unflushed]
            }
        };
        if permitted.contains(&output_bits) {
            continue;
        }
        let expected_text: Vec<String> = permitted
            .iter()
            .map(|&bits| format!("{:e} ({bits:#010x})", f32::from_bits(bits)))
            .collect();
        let description = describe(&expected_text.join(" or "));
        if output.is_nan() {
            failures.push((i64::MAX, description));
            continue;
        }
        let distance = permitted
            .iter()
            .map(|&bits| (ordered_position(output_bits) - ordered_position(bits)).abs())
            .min()
            .unwrap_or(i64::MAX);
        if distance == 1 {
            one_ulp_mismatches += 1;
        }
        largest_distance = largest_distance.max(Some(distance));
        failures.push((distance, description));
    }

    println!(
        "\n{}: {lanes} lanes ({} pairs in both orders; {nan_cases} NaN, {alternative_cases} \
         with flushed and unflushed alternatives)",
        operation.name(),
        pairs.len()
    );
    println!("  bit-exact: {} of {lanes}", lanes - failures.len());
    if alternative_cases > 0 {
        println!(
            "  flushed result observed in {flushed_observed} of {alternative_cases} lanes with \
             alternatives"
        );
    }
    let nan_text: Vec<String> = nan_patterns.iter().map(|b| format!("{b:#010x}")).collect();
    println!("  NaN results observed: [{}]", nan_text.join(", "));
    if let Some(distance) = largest_distance {
        println!(
            "  largest distance of a mismatching result: {distance} ULP ({one_ulp_mismatches} \
             mismatches of 1 ULP)"
        );
    }

    failures.sort_by_key(|failure| std::cmp::Reverse(failure.0));
    for (_, failure) in failures.iter().take(REPORT_LIMIT) {
        println!("  FAIL {failure}");
    }
    if failures.is_empty() {
        println!("  PASS");
        true
    } else {
        println!("  {} lanes failed", failures.len());
        false
    }
}

/// Deterministic xorshift64 generator; reproducible across runs without a
/// dependency.
struct XorShift(u64);

impl XorShift {
    fn next_u64(&mut self) -> u64 {
        let mut state = self.0;
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        self.0 = state;
        state
    }

    /// Uniform in [0, 1).
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform integer in `[low, high]`.
    fn range(&mut self, low: i32, high: i32) -> i32 {
        low + (self.next_u64() % (high - low + 1) as u64) as i32
    }

    /// Normal f32 of random sign and significand whose unbiased exponent is
    /// `exponent`, clamped to the normal range [-126, 127].
    fn normal(&mut self, exponent: i32) -> f32 {
        let biased_exponent = (exponent.clamp(-126, 127) + EXPONENT_BIAS) as u32;
        let significand = self.next_u64() as u32 & ((1 << SIGNIFICAND_BITS) - 1);
        let sign = self.next_u64() as u32 & SIGN_BIT;
        f32::from_bits(sign | biased_exponent << SIGNIFICAND_BITS | significand)
    }

    /// As [`XorShift::normal`], with the exponent uniform in `[low, high]`.
    fn normal_in(&mut self, low: i32, high: i32) -> f32 {
        let exponent = self.range(low, high);
        self.normal(exponent)
    }

    /// `value` displaced by a uniform number of ULP in `[-max_ulps,
    /// max_ulps]`, by integer arithmetic on the magnitude bits so that
    /// binade boundaries may be crossed; the sign is retained and the
    /// magnitude is held between zero and the largest finite value.
    fn perturbed(&mut self, value: f32, max_ulps: i32) -> f32 {
        let offset = i64::from(self.range(-max_ulps, max_ulps));
        let magnitude = (i64::from(value.to_bits() & MAGNITUDE_MASK) + offset)
            .clamp(0, i64::from(f32::MAX.to_bits()));
        f32::from_bits((value.to_bits() & SIGN_BIT) | magnitude as u32)
    }
}

#[cfg(test)]
mod tests {
    //! Checks of the arithmetic reference model against hand-derived cases;
    //! run with `cargo test -p et-rs --example ps_math_test`.

    use super::*;

    fn exact(operation: Operation, x: f32, y: f32) -> u32 {
        match arithmetic_expected(operation, x, y) {
            ArithmeticExpected::Exact(bits) => bits,
            _ => panic!("expected a single permitted result for {x:e}, {y:e}"),
        }
    }

    fn is_nan_expected(operation: Operation, x: f32, y: f32) -> bool {
        matches!(
            arithmetic_expected(operation, x, y),
            ArithmeticExpected::NotANumber
        )
    }

    #[test]
    fn addition_rounds_ties_to_even() {
        let half_ulp = 2f32.powi(-24);
        assert_eq!(exact(Operation::Add, 1.0, half_ulp), 1f32.to_bits());
        let odd = 1.0 + 2f32.powi(-23);
        assert_eq!(
            exact(Operation::Add, odd, half_ulp),
            (1.0 + 2f32.powi(-22)).to_bits()
        );
        assert_eq!(
            exact(Operation::Add, 1.0, 3.0 * 2f32.powi(-25)),
            odd.to_bits()
        );
    }

    #[test]
    fn subnormal_operands_are_treated_as_zero() {
        let subnormal = f32::from_bits(MIN_SUBNORMAL);
        assert_eq!(exact(Operation::Add, subnormal, 0.0), 0);
        // (-0) + (+0) is +0 under round to nearest.
        assert_eq!(exact(Operation::Add, -subnormal, 0.0), 0);
        assert_eq!(exact(Operation::Multiply, -subnormal, 1.0), SIGN_BIT);
        // The flushed operand makes 0 * inf invalid.
        assert!(is_nan_expected(
            Operation::Multiply,
            subnormal,
            f32::INFINITY
        ));
    }

    #[test]
    fn tiny_results_are_flushed_with_their_sign() {
        let least_normal = f32::MIN_POSITIVE;
        assert_eq!(
            exact(Operation::Subtract, 1.5 * least_normal, least_normal),
            0
        );
        assert_eq!(
            exact(Operation::Subtract, least_normal, 1.5 * least_normal),
            SIGN_BIT
        );
        assert_eq!(
            exact(Operation::Multiply, -2f32.powi(-64), 2f32.powi(-64)),
            SIGN_BIT
        );
        assert_eq!(
            exact(Operation::Multiply, 2f32.powi(-63), 2f32.powi(-63)),
            least_normal.to_bits()
        );
        // (1 - 2^-24) * 2^-126 rounds to 2^-126 but is tiny before rounding.
        let below_one = f32::from_bits(0x3F7F_FFFF);
        assert_eq!(least_normal * below_one, least_normal);
        assert_eq!(exact(Operation::Multiply, below_one, least_normal), 0);
    }

    #[test]
    fn multiply_add_rounds_once() {
        // (1 + 2^-12)^2 - (1 + 2^-11) = 2^-24 exactly; rounding the product
        // first would give zero.
        let a = 1.0 + 2f32.powi(-12);
        let b = -(1.0 + 2f32.powi(-11));
        assert_eq!(
            exact(Operation::MultiplyAdd, a, b),
            2f32.powi(-24).to_bits()
        );
        assert!(is_nan_expected(
            Operation::MultiplyAdd,
            f32::INFINITY,
            f32::NEG_INFINITY
        ));
    }

    #[test]
    fn maximum_and_minimum_follow_maximum_number() {
        assert_eq!(exact(Operation::Maximum, -0.0, 0.0), 0);
        assert_eq!(exact(Operation::Maximum, 0.0, -0.0), 0);
        assert_eq!(exact(Operation::Minimum, 0.0, -0.0), SIGN_BIT);
        assert_eq!(exact(Operation::Minimum, -0.0, 0.0), SIGN_BIT);
        assert_eq!(
            exact(Operation::Maximum, f32::from_bits(SIGNALLING_NAN), -2.0),
            (-2f32).to_bits()
        );
        assert_eq!(
            exact(Operation::Minimum, 3.0, f32::from_bits(QUIET_NAN)),
            3f32.to_bits()
        );
        assert!(is_nan_expected(
            Operation::Maximum,
            f32::NAN,
            f32::from_bits(NEGATIVE_QUIET_NAN)
        ));
        assert!(matches!(
            arithmetic_expected(Operation::Maximum, f32::from_bits(MIN_SUBNORMAL), 0.0),
            ArithmeticExpected::FlushedOrUnflushed {
                flushed: 0,
                unflushed: MIN_SUBNORMAL
            }
        ));
    }

    #[test]
    fn ordered_positions_measure_ulp_distance() {
        assert_eq!(ordered_position(SIGN_BIT), ordered_position(0));
        assert_eq!(
            ordered_position(MIN_SUBNORMAL) - ordered_position(MIN_SUBNORMAL | SIGN_BIT),
            2
        );
        assert_eq!(
            ordered_position(f32::INFINITY.to_bits()) - ordered_position(f32::MAX.to_bits()),
            1
        );
    }

    #[test]
    fn operand_pairs_reach_flushed_and_overflowing_results() {
        for operation in [
            Operation::Add,
            Operation::Subtract,
            Operation::Multiply,
            Operation::MultiplyAdd,
        ] {
            let mut flushed = 0usize;
            let mut overflowed = 0usize;
            for (a, b) in operand_pairs(operation) {
                if !a.is_normal() || !b.is_normal() {
                    continue;
                }
                // Correctly rounded result with gradual underflow.
                let gradual = match operation {
                    Operation::Add => a + b,
                    Operation::Subtract => a - b,
                    Operation::Multiply => a * b,
                    _ => a.mul_add(a, b),
                };
                flushed += usize::from(gradual.is_subnormal());
                overflowed += usize::from(gradual.is_infinite());
            }
            assert!(
                flushed > 1000 && overflowed > 1000,
                "{}: {flushed} flushed, {overflowed} overflowed",
                operation.name()
            );
        }
    }
}
