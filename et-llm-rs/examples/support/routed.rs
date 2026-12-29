//! Products of a batch of tokens with the matrices that their routing records
//! select, of the `decode` example.
//!
//! Every token of a product is compared with an f64 product of the exact
//! weights of its own matrices, as in the cases of a single token.

use et_llm::abi::{ROUTING_BYTES, ROUTING_SLOTS};
use et_llm::decode::{
    DEFAULT_MATMUL_PREFETCH_LEAD_BYTES, DEFAULT_ROUTED_DIRECT_TOKENS, MatrixFormat,
    MatvecSplitPolicy, RoutedCombination, RoutedMatmulBuffers, RoutedMatvecBuffers, TokenVectors,
};
use et_soc1::{DeviceBuffer, LaunchResult, Result};

use super::matmul::{BatchAddend, matmul_bound, spaced};
use super::{
    Bench, Check, ExpertMatrices, XorShift, check_rows, median, product_bound, report_rejection,
};

/// Token counts of the correctness cases: a single token; four, which the
/// kernel computes as five; tiles that are full and that leave one token; and
/// the largest batch.
pub const ROUTED_TOKEN_COUNTS: [u32; 6] = [1, 4, 5, 16, 33, 128];

/// Token counts and values of `RoutedMatmulArgs::direct_tokens` of the
/// correctness cases of the direct products: some matrices alone are computed
/// directly, and all of them.
const DIRECT_CASES: [(u32, u32); 3] = [(2, 1), (5, 1), (5, 5)];

/// Runs of each configuration of a timing case.
const TIMING_REPEATS: usize = 3;

/// The shape of a routed product over a batch of tokens.
#[derive(Clone, Copy)]
struct Shape {
    slots: u32,
    combination: RoutedCombination,
    addend: BatchAddend,
    /// Elements between the vectors of consecutive tokens.
    gap: u32,
    tokens: u32,
}

/// Runs the correctness cases, those of every format for each of
/// `token_counts`, then the rejections, and the timing cases last.
pub fn routed_cases(
    bench: &Bench,
    outcomes: &mut Vec<bool>,
    token_counts: &[u32],
    timing: bool,
) -> Result<()> {
    use BatchAddend::{InPlace, None, Separate, Shared};
    use MatrixFormat::{F16, Q4_K, Q6_K, Q8_0};
    use RoutedCombination::{Concatenate, Sum};

    // The cases but those of DIRECT_CASES use the tensor operations for every
    // matrix.
    bench.launcher.set_routed_direct_tokens(0);

    // Few matrices, which most tokens share, and many, most of which one
    // token alone names.
    for (format, rows, columns) in [
        (F16, 32, 80),
        (Q8_0, 48, 160),
        (Q4_K, 32, 768),
        (Q6_K, 32, 512),
    ] {
        for (count, slots) in [(5, 3), (40, 8)] {
            let experts = ExpertMatrices::generate(bench, format, rows, columns, count)?;
            for (combination, addend) in [(Concatenate, None), (Sum, Separate)] {
                for &tokens in token_counts {
                    let shape = Shape {
                        slots,
                        combination,
                        addend,
                        gap: 0,
                        tokens,
                    };
                    routed_case(bench, outcomes, &experts, shape)?;
                }
                for (tokens, direct_tokens) in DIRECT_CASES {
                    let shape = Shape {
                        slots,
                        combination,
                        addend,
                        gap: 0,
                        tokens,
                    };
                    bench.launcher.set_routed_direct_tokens(direct_tokens);
                    let outcome = routed_case(bench, outcomes, &experts, shape);
                    bench.launcher.set_routed_direct_tokens(0);
                    outcome?;
                }
            }
        }
    }
    // Every kind of addend and vectors with gaps between them, one slot and
    // as many as a record holds.
    let experts = ExpertMatrices::generate(bench, Q8_0, 32, 96, 20)?;
    for combination in [Concatenate, Sum] {
        for (addend, gap, slots) in [
            (Shared, 0, 4),
            (InPlace, 0, 4),
            (Separate, 16, 4),
            (InPlace, 48, 1),
            (None, 16, ROUTING_SLOTS as u32),
        ] {
            let shape = Shape {
                slots,
                combination,
                addend,
                gap,
                tokens: 21,
            };
            routed_case(bench, outcomes, &experts, shape)?;
        }
    }
    outcomes.push(routed_program_case(bench)?);
    outcomes.push(rejected_records_case(bench, "index beyond the array", 4)?);
    outcomes.push(rejected_records_case(bench, "repeated index", 1)?);
    bench
        .launcher
        .set_routed_direct_tokens(DEFAULT_ROUTED_DIRECT_TOKENS);
    if !timing {
        return Ok(());
    }

    // The products of the mixture of a 35B-parameter model: the gates and up
    // projections of an expert as one matrix, and its down projection. About
    // 70 of 256 matrices are distinct at 32 tokens in measured prompts, which
    // uniform indices below 70 approach.
    // The two to four tokens of a step with draft proposals share few
    // matrices, here of 256. In batches of a prompt as well, one or two tokens
    // alone name some of the matrices.
    let batches: Vec<TimedProduct> = [16, 32, 64]
        .into_iter()
        .flat_map(|tokens| {
            [0, 1, 2].map(|direct_tokens| TimedProduct {
                tokens,
                direct_tokens,
                prefetch_lead_bytes: DEFAULT_MATMUL_PREFETCH_LEAD_BYTES,
            })
        })
        .collect();
    let steps: Vec<TimedProduct> = [2, 3, 4]
        .into_iter()
        .flat_map(|tokens| {
            [(0, 2048), (1, 2048), (1, 512), (2, 2048), (2, 512)].map(
                |(direct_tokens, prefetch_lead_bytes)| TimedProduct {
                    tokens,
                    direct_tokens,
                    prefetch_lead_bytes,
                },
            )
        })
        .collect();
    for (rows, columns, combination) in [(1024, 2048, Concatenate), (2048, 512, Sum)] {
        for (matrices, products) in [(70, &batches[..]), (256, &steps[..])] {
            let shape = (matrices, rows, columns);
            outcomes.push(routed_timing_case(bench, shape, combination, products)?);
        }
    }
    Ok(())
}

/// `tokens` records of `slots` distinct indices below `count`, uniformly
/// distributed.
fn random_indices(generator: &mut XorShift, count: u32, slots: u32, tokens: u32) -> Vec<Vec<u32>> {
    (0..tokens)
        .map(|_| {
            let mut indices = Vec::new();
            while indices.len() < slots as usize {
                let index = ((generator.next() >> 32) % u64::from(count)) as u32;
                if !indices.contains(&index) {
                    indices.push(index);
                }
            }
            indices
        })
        .collect()
}

/// Consecutive routing records that name `indices`, whose other words are not
/// to be read: indices beyond every array, and scales of NaN.
fn upload_records(bench: &Bench, indices: &[Vec<u32>]) -> Result<DeviceBuffer<u32>> {
    let mut records = Vec::new();
    for indices in indices {
        let first = records.len();
        records.resize(first + ROUTING_SLOTS, u32::MAX);
        records[first..first + indices.len()].copy_from_slice(indices);
        records.resize(first + ROUTING_BYTES as usize / 4, f32::NAN.to_bits());
    }
    bench.dev.upload(&records)
}

/// Number of distinct matrices of `indices`.
fn distinct_matrices(indices: &[Vec<u32>]) -> usize {
    let mut all = indices.concat();
    all.sort_unstable();
    all.dedup();
    all.len()
}

/// The expected value and tolerance of each row of the product of one token.
/// The accumulation runs over all columns of a matrix in every format, unlike
/// that of the matrix-vector products of the K-quant formats.
fn token_reference(
    experts: &ExpertMatrices,
    indices: &[u32],
    combination: RoutedCombination,
    input: &[f32],
    addend: Option<&[f32]>,
) -> Vec<(f64, f64)> {
    let columns = experts.array.columns;
    let bound = product_bound(experts.array.matrix.format, input.len());
    let factor = (matmul_bound(columns, indices.len() as u32) / bound).max(1.0);
    let mut reference = experts.reference(indices, combination, input, addend);
    for (_, tolerance) in &mut reference {
        *tolerance *= factor;
    }
    reference
}

/// The product of `shape` with matrices of `experts` at random indices.
fn routed_case(
    bench: &Bench,
    outcomes: &mut Vec<bool>,
    experts: &ExpertMatrices,
    shape: Shape,
) -> Result<()> {
    let Shape {
        slots,
        combination,
        addend,
        gap,
        tokens,
    } = shape;
    let array = &experts.array;
    let composite = combination.composite(array, slots)?;
    let name = format!(
        "routed {combination:?} {slots} of {} x {} x {} {:?}, {tokens} tokens{}",
        array.count,
        array.rows,
        array.columns,
        array.matrix.format,
        match bench.launcher.routed_direct_tokens() {
            0 => String::new(),
            direct_tokens => format!(", direct to {direct_tokens}"),
        }
    );
    let most_tokens = bench
        .launcher
        .routed_matmul_tokens(array, slots, combination);
    if tokens > most_tokens {
        println!("SKIP {name}: the workspace holds {most_tokens} tokens");
        return Ok(());
    }

    let mut generator = XorShift(0x6A09_E667_F3BC_C908 ^ u64::from(tokens * slots));
    let indices = random_indices(&mut generator, array.count, slots, tokens);
    let mut vectors = |count: u32, length: u32| -> Vec<Vec<f32>> {
        (0..count)
            .map(|_| generator.vector(length as usize, 1.0))
            .collect()
    };
    let inputs = vectors(tokens, composite.cols);
    let addends = match addend {
        BatchAddend::None => Vec::new(),
        BatchAddend::Shared => vectors(1, composite.rows),
        BatchAddend::Separate | BatchAddend::InPlace => vectors(tokens, composite.rows),
    };
    experts.evict(bench)?;
    let routing = upload_records(bench, &indices)?;
    let input = bench.dev.upload(&spaced(&inputs, gap as usize))?;
    let output_stride = composite.rows + gap;
    let output = if addend == BatchAddend::InPlace {
        bench.dev.upload(&spaced(&addends, gap as usize))?
    } else {
        bench.nan_buffer((tokens * output_stride) as usize)?
    };
    let output_vectors = TokenVectors::packed(output.addr(), output_stride)?;
    let addend_buffer = match addend {
        BatchAddend::Shared => Some(bench.dev.upload(&addends[0])?),
        BatchAddend::Separate => Some(bench.dev.upload(&spaced(&addends, gap as usize))?),
        BatchAddend::None | BatchAddend::InPlace => None,
    };
    let addend_vectors = match (addend, &addend_buffer) {
        (BatchAddend::Shared, Some(buffer)) => Some(TokenVectors::shared(buffer.addr())),
        (BatchAddend::Separate, Some(buffer)) => {
            Some(TokenVectors::packed(buffer.addr(), output_stride)?)
        }
        (BatchAddend::InPlace, _) => Some(output_vectors),
        _ => None,
    };
    let result = bench.launcher.routed_matmul(
        array,
        slots,
        combination,
        &RoutedMatmulBuffers {
            routing: routing.addr(),
            input: TokenVectors::packed(input.addr(), composite.cols + gap)?,
            addend: addend_vectors,
            output: output_vectors,
        },
        tokens,
    )?;

    let device = bench.dev.download(&output)?;
    let mut check = Check::new(name);
    for (token, values) in device.chunks_exact(output_stride as usize).enumerate() {
        let addend = match addend {
            BatchAddend::Shared => Some(addends[0].as_slice()),
            _ => addends.get(token).map(Vec::as_slice),
        };
        let reference = token_reference(
            experts,
            &indices[token],
            combination,
            &inputs[token],
            addend,
        );
        let (values, unused) = values.split_at(composite.rows as usize);
        check_rows(&mut check, &format!("token {token}, "), &reference, values);
        for &value in unused {
            check.exact(|| format!("gap after token {token}"), f32::NAN, value);
        }
    }
    outcomes.push(check.report(&format!(
        "{} distinct, {} cycles",
        distinct_matrices(&indices),
        result.timing.execute_dur
    )));
    Ok(())
}

/// The concatenated product and the summed product of the same records as the
/// phases of one program, the output of the first being the input of the
/// second.
fn routed_program_case(bench: &Bench) -> Result<bool> {
    const SLOTS: u32 = 4;
    const TOKENS: u32 = 20;
    const WIDTH: u32 = 64;
    const LENGTH: u32 = 96;
    let format = MatrixFormat::Q8_0;
    let up = ExpertMatrices::generate(bench, format, LENGTH, WIDTH, 12)?;
    let down = ExpertMatrices::generate(bench, format, WIDTH, LENGTH, 12)?;
    up.evict(bench)?;
    down.evict(bench)?;
    let mut generator = XorShift(0xBB67_AE85_84CA_A73B);
    let indices = random_indices(&mut generator, 12, SLOTS, TOKENS);
    let inputs = generator.vector((TOKENS * WIDTH) as usize, 1.0);
    let routing = upload_records(bench, &indices)?;
    let input = bench.dev.upload(&inputs)?;
    let middle = bench.nan_buffer((TOKENS * SLOTS * LENGTH) as usize)?;
    let output = bench.nan_buffer(inputs.len())?;

    let middle_vectors = TokenVectors::packed(middle.addr(), SLOTS * LENGTH)?;
    let mut program = bench.launcher.program();
    for (experts, combination, from, to) in [
        (
            &up,
            RoutedCombination::Concatenate,
            TokenVectors::packed(input.addr(), WIDTH)?,
            middle_vectors,
        ),
        (
            &down,
            RoutedCombination::Sum,
            middle_vectors,
            TokenVectors::packed(output.addr(), WIDTH)?,
        ),
    ] {
        let buffers = RoutedMatmulBuffers {
            routing: routing.addr(),
            input: from,
            addend: None,
            output: to,
        };
        program.routed_matmul(&experts.array, SLOTS, combination, &buffers, TOKENS)?;
    }
    let result = program.run()?;

    let (middle, output) = (bench.dev.download(&middle)?, bench.dev.download(&output)?);
    let mut check = Check::new(format!("routed program, {TOKENS} tokens"));
    let middles = middle.as_chunks::<{ (SLOTS * LENGTH) as usize }>().0;
    let tokens = inputs
        .as_chunks::<{ WIDTH as usize }>()
        .0
        .iter()
        .zip(middles)
        .zip(output.as_chunks::<{ WIDTH as usize }>().0);
    for (token, ((input, middle), output)) in tokens.enumerate() {
        for (stage, experts, combination, from, to) in [
            (
                "first",
                &up,
                RoutedCombination::Concatenate,
                &input[..],
                &middle[..],
            ),
            (
                "second",
                &down,
                RoutedCombination::Sum,
                &middle[..],
                &output[..],
            ),
        ] {
            let reference = token_reference(experts, &indices[token], combination, from, None);
            check_rows(
                &mut check,
                &format!("{stage} product, token {token}, "),
                &reference,
                to,
            );
        }
    }
    Ok(check.report(&format!("{} cycles", result.timing.execute_dur)))
}

/// Records of which the last alone is invalid, by its second index: the
/// launch must fail.
fn rejected_records_case(bench: &Bench, name: &str, index: u32) -> Result<bool> {
    let experts = ExpertMatrices::generate(bench, MatrixFormat::Q8_0, 48, 96, 4)?;
    let routing = upload_records(bench, &[vec![0, 1], vec![2, 3], vec![1, index]])?;
    let input = bench.nan_buffer(3 * 96)?;
    let output = bench.nan_buffer(3 * 96)?;
    let outcome = bench.launcher.routed_matmul(
        &experts.array,
        2,
        RoutedCombination::Concatenate,
        &RoutedMatmulBuffers {
            routing: routing.addr(),
            input: TokenVectors::packed(input.addr(), 96)?,
            addend: None,
            output: TokenVectors::packed(output.addr(), 96)?,
        },
        3,
    );
    Ok(report_rejection(&format!("routed batch, {name}"), outcome))
}

/// A configuration of a timing case.
#[derive(Clone, Copy)]
struct TimedProduct {
    tokens: u32,
    direct_tokens: u32,
    prefetch_lead_bytes: u32,
}

/// The cycles per token of each of `products`, in ascending order of their
/// tokens, and of a product for each token, with 8 matrices for each token out
/// of the `(matrices, rows, columns)` Q4_K matrices of an array, the weights
/// being evicted before every run. The runs of the configurations alternate;
/// each is checked, and the medians are reported.
fn routed_timing_case(
    bench: &Bench,
    (matrices, rows, columns): (u32, u32, u32),
    combination: RoutedCombination,
    products: &[TimedProduct],
) -> Result<bool> {
    const SLOTS: u32 = 8;
    /// Matrices of distinct contents, which the array repeats: those of the
    /// whole array would exceed the memory of a small host in f64.
    const CONTENTS: u32 = 5;
    /// Tokens of the products of one token that are measured.
    const SINGLE_TOKENS: u32 = 4;
    let most_tokens = products
        .iter()
        .map(|product| product.tokens)
        .fold(SINGLE_TOKENS, u32::max);
    bench
        .launcher
        .set_matvec_split_policy(MatvecSplitPolicy::Auto);
    let experts =
        ExpertMatrices::repeating(bench, MatrixFormat::Q4_K, rows, columns, matrices, CONTENTS)?;
    let array = &experts.array;
    let composite = combination.composite(array, SLOTS)?;
    let mut generator = XorShift(0x3C6E_F372_FE94_F82B ^ u64::from(rows));
    let indices = random_indices(&mut generator, matrices, SLOTS, most_tokens);
    let inputs = generator.vector((most_tokens * composite.cols) as usize, 1.0);
    let routing = upload_records(bench, &indices)?;
    let input = bench.dev.upload(&inputs)?;
    let unwritten = vec![f32::NAN; (most_tokens * composite.rows) as usize];
    let output = bench.dev.upload(&unwritten)?;
    let reference: Vec<Vec<(f64, f64)>> = inputs
        .chunks_exact(composite.cols as usize)
        .zip(&indices)
        .map(|(input, indices)| token_reference(&experts, indices, combination, input, None))
        .collect();
    let buffers = RoutedMatmulBuffers {
        routing: routing.addr(),
        input: TokenVectors::packed(input.addr(), composite.cols)?,
        addend: None,
        output: TokenVectors::packed(output.addr(), composite.rows)?,
    };

    let mut check = Check::new(format!(
        "routed {combination:?} {SLOTS} of {matrices} x {rows} x {columns} Q4_K timing"
    ));
    let mut run = |what: &str,
                   tokens: std::ops::Range<u32>,
                   product: &dyn Fn() -> Result<LaunchResult>|
     -> Result<u64> {
        bench.dev.write_buffer(&output, &unwritten)?;
        experts.evict(bench)?;
        let result = product()?;
        let device = bench.dev.download(&output)?;
        for token in tokens {
            let first = (token * composite.rows) as usize;
            check_rows(
                &mut check,
                &format!("{what}, token {token}, "),
                &reference[token as usize],
                &device[first..first + composite.rows as usize],
            );
        }
        Ok(result.timing.execute_dur)
    };
    let mut single_cycles = Vec::new();
    let mut cycles = vec![Vec::new(); products.len()];
    let launcher = &bench.launcher;
    for _ in 0..TIMING_REPEATS {
        for token in 0..SINGLE_TOKENS {
            let single = RoutedMatvecBuffers {
                routing: routing.addr() + u64::from(token) * ROUTING_BYTES,
                input: input.addr() + u64::from(token * composite.cols) * 4,
                addend: None,
                output: output.addr() + u64::from(token * composite.rows) * 4,
            };
            single_cycles.push(run("single", token..token + 1, &|| {
                bench
                    .launcher
                    .routed_matvec(array, SLOTS, combination, &single)
            })?);
        }
        for (runs, product) in cycles.iter_mut().zip(products) {
            let tokens = product.tokens;
            launcher.set_routed_direct_tokens(product.direct_tokens);
            launcher.set_matmul_prefetch_lead_bytes(product.prefetch_lead_bytes);
            let outcome = run(&format!("{tokens} tokens"), 0..tokens, &|| {
                launcher.routed_matmul(array, SLOTS, combination, &buffers, tokens)
            });
            launcher.set_routed_direct_tokens(DEFAULT_ROUTED_DIRECT_TOKENS);
            launcher.set_matmul_prefetch_lead_bytes(DEFAULT_MATMUL_PREFETCH_LEAD_BYTES);
            runs.push(outcome?);
        }
    }
    let single = median(&mut single_cycles);
    let passed = check.report(&format!(
        "one token: median {single} cycles{}",
        bench.rates(experts.weight_bytes(SLOTS as usize), single)
    ));
    for (runs, product) in cycles.iter_mut().zip(products) {
        let TimedProduct {
            tokens,
            direct_tokens,
            prefetch_lead_bytes,
        } = *product;
        let median = median(runs);
        let distinct = distinct_matrices(&indices[..tokens as usize]);
        println!(
            "    {tokens:>3} tokens, {distinct} distinct, direct to {direct_tokens}, lead \
             {prefetch_lead_bytes}: median {median} cycles, {:.0} per token, {:.2} times the \
             rate of one token{}",
            median as f64 / f64::from(tokens),
            (single * u64::from(tokens)) as f64 / median.max(1) as f64,
            bench.rates(experts.weight_bytes(distinct), median),
        );
    }
    Ok(passed)
}
