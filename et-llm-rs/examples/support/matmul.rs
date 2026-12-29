//! Matrix-matrix products of the `decode` example.
//!
//! Every token of a product is compared with an f64 product of the exact
//! weights, those of the matrix-vector cases.

use et_llm::abi::{matmul_workspace_bytes, matvec_splits};
use et_llm::decode::{
    DEFAULT_MATMUL_PREFETCH_LEAD_BYTES, DeviceMatrix, MatrixFormat, MatvecSplitPolicy,
    TokenVectors, matmul_split_workspace_capacity,
};
use et_soc1::{LaunchResult, Result};

use super::{
    Bench, Check, F32_UNIT_ROUNDOFF, HostMatrix, XorShift, host_matrix, weighted_reference,
};

/// The addend of a matrix-matrix product.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BatchAddend {
    None,
    /// One vector for every token, as for a bias.
    Shared,
    /// A vector per token, apart from the output.
    Separate,
    /// The output vectors themselves, as for a residual connection.
    InPlace,
}

/// Token counts of the cases over small shapes: a single token; four, which
/// the kernel computes as five; tiles that are full, that leave one token and
/// that leave four; several full tiles; and the largest batch.
const TOKEN_COUNTS: [u32; 8] = [1, 4, 5, 16, 17, 20, 32, 128];

/// Runs of each configuration of a timing case.
const TIMING_REPEATS: usize = 3;

/// Prefetch leads compared by the timing cases, in bytes.
const TIMING_LEADS: [u32; 4] = [0, DEFAULT_MATMUL_PREFETCH_LEAD_BYTES, 4096, 8192];

/// The relative error bound of a product over `cols` columns: one f32
/// accumulation over the columns, the partial sums of the splits, the
/// rounding of a K-quant weight and the addend.
pub fn matmul_bound(cols: u32, splits: u32) -> f64 {
    f64::from(cols + splits + 4) * F32_UNIT_ROUNDOFF
}

/// Runs the correctness cases, the timing cases last.
pub fn matmul_cases(bench: &Bench, outcomes: &mut Vec<bool>, timing: bool) -> Result<()> {
    use MatrixFormat::{F16, Q4_K, Q6_K, Q8_0};
    use MatvecSplitPolicy::{Auto, Columns, Unsplit};

    // Every format unsplit and split unevenly, at every token count. The
    // columns end in a strip of 16 (f16) or 32 (Q8_0).
    for (format, rows, cols, width) in [
        (F16, 48, 80, 32),
        (Q8_0, 48, 160, 64),
        (Q4_K, 48, 768, 512),
        (Q6_K, 48, 768, 512),
    ] {
        for (policy, addend) in [
            (Unsplit, BatchAddend::None),
            (Columns(width), BatchAddend::Separate),
        ] {
            matmul_case(
                bench,
                outcomes,
                format,
                (rows, cols),
                policy,
                addend,
                0,
                &TOKEN_COUNTS,
            )?;
        }
    }
    // A shared and an in-place addend, and vectors with a gap between them.
    for (addend, gap) in [
        (BatchAddend::Shared, 0),
        (BatchAddend::InPlace, 0),
        (BatchAddend::Separate, 16),
        (BatchAddend::InPlace, 48),
    ] {
        for policy in [Unsplit, Columns(32)] {
            matmul_case(
                bench,
                outcomes,
                Q8_0,
                (64, 128),
                policy,
                addend,
                gap,
                &[4, 21],
            )?;
        }
    }
    // More row groups than workers: whole row groups for the complete
    // rounds, the rest split.
    let round = bench.n_shires * 32 * 16;
    for format in [F16, Q8_0, Q4_K] {
        matmul_case(
            bench,
            outcomes,
            format,
            (round + 32, 512),
            Auto,
            BatchAddend::InPlace,
            0,
            &[16, 20],
        )?;
    }
    outcomes.push(matmul_program_case(bench)?);
    if !timing {
        return Ok(());
    }

    // Shapes of a 0.8B-parameter model (Q8_0) and of an 8B-parameter model
    // (Q4_K, Q6_K).
    for (format, rows, cols) in [
        (Q8_0, 1024, 1024),
        (Q8_0, 7168, 1024),
        (Q8_0, 1024, 3584),
        (F16, 1024, 1024),
        (Q4_K, 4096, 4096),
        (Q6_K, 1024, 4096),
    ] {
        outcomes.push(matmul_timing_case(bench, format, rows, cols)?);
    }
    Ok(())
}

/// Vectors of `length` elements for each token, `gap` elements apart, the
/// gaps holding NaN.
pub fn spaced(vectors: &[Vec<f32>], gap: usize) -> Vec<f32> {
    let mut spaced = Vec::new();
    for vector in vectors {
        spaced.extend_from_slice(vector);
        spaced.resize(spaced.len() + gap, f32::NAN);
    }
    spaced
}

/// One product per entry of `token_counts` with a `rows x cols` matrix.
#[allow(clippy::too_many_arguments)]
fn matmul_case(
    bench: &Bench,
    outcomes: &mut Vec<bool>,
    format: MatrixFormat,
    (rows, cols): (u32, u32),
    policy: MatvecSplitPolicy,
    addend: BatchAddend,
    gap: u32,
    token_counts: &[u32],
) -> Result<()> {
    bench.launcher.set_matvec_split_policy(policy);
    let split_columns = bench.launcher.matmul_split_columns(format, rows, cols);
    let splits = matvec_splits(cols, split_columns);
    let split_rows = rows - 16 * bench.launcher.matvec_whole_groups(rows, cols);
    let capacity = matmul_split_workspace_capacity(bench.n_shires);

    let mut generator = XorShift(0x2545_F491_4F6C_DD1D ^ u64::from(rows * cols));
    let HostMatrix {
        packed,
        exact_weights,
        magnitudes,
    } = host_matrix(&mut generator, format, rows, cols)?;
    let weights = DeviceMatrix {
        address: bench.dev.upload(&packed)?.addr(),
        format,
    };
    bench
        .launcher
        .evict(weights.address, format.matrix_bytes(rows, cols))?;
    let bound = matmul_bound(cols, splits);

    for &tokens in token_counts {
        let kind = match addend {
            BatchAddend::None => "",
            BatchAddend::Shared => ", bias",
            BatchAddend::Separate => ", addend",
            BatchAddend::InPlace => ", in place",
        };
        let name = format!("matmul {rows} x {cols} {format:?}, {tokens} tokens{kind}");
        if splits > 1 && matmul_workspace_bytes(split_rows, tokens, splits) > capacity {
            println!("SKIP {name}: more than the {capacity}-byte workspace");
            continue;
        }
        let mut vectors = |count: u32, length: u32| -> Vec<Vec<f32>> {
            (0..count)
                .map(|_| generator.vector(length as usize, 1.0))
                .collect()
        };
        let inputs = vectors(tokens, cols);
        let addends = match addend {
            BatchAddend::None => Vec::new(),
            BatchAddend::Shared => vectors(1, rows),
            BatchAddend::Separate | BatchAddend::InPlace => vectors(tokens, rows),
        };
        let input = bench.dev.upload(&spaced(&inputs, gap as usize))?;
        let output = if addend == BatchAddend::InPlace {
            bench.dev.upload(&spaced(&addends, gap as usize))?
        } else {
            bench.nan_buffer((tokens * (rows + gap)) as usize)?
        };
        let output_vectors = TokenVectors::packed(output.addr(), rows + gap)?;
        let addend_vectors = match addend {
            BatchAddend::None => None,
            BatchAddend::Shared => {
                Some(TokenVectors::shared(bench.dev.upload(&addends[0])?.addr()))
            }
            BatchAddend::Separate => Some(TokenVectors::packed(
                bench.dev.upload(&spaced(&addends, gap as usize))?.addr(),
                rows + gap,
            )?),
            BatchAddend::InPlace => Some(output_vectors),
        };
        let result = bench.launcher.matmul(
            weights,
            TokenVectors::packed(input.addr(), cols + gap)?,
            addend_vectors,
            output_vectors,
            (rows, cols),
            tokens,
        )?;
        let device = bench.dev.download(&output)?;
        let mut check = Check::new(name);
        for (token, values) in device.chunks_exact((rows + gap) as usize).enumerate() {
            let reference = weighted_reference(
                &exact_weights,
                &magnitudes,
                &inputs[token],
                addends
                    .get(if addend == BatchAddend::Shared {
                        0
                    } else {
                        token
                    })
                    .map(Vec::as_slice),
                bound,
            );
            let (values, unused) = values.split_at(rows as usize);
            for (row, (&(expected, tolerance), &value)) in reference.iter().zip(values).enumerate()
            {
                check.near(
                    || format!("token {token}, row {row}"),
                    expected,
                    value,
                    tolerance,
                );
            }
            for &value in unused {
                check.exact(|| format!("gap after token {token}"), f32::NAN, value);
            }
        }
        outcomes.push(check.report(&format!(
            "{splits} splits over {split_rows} rows, {} cycles",
            result.timing.execute_dur
        )));
    }
    bench
        .launcher
        .set_matvec_split_policy(MatvecSplitPolicy::Auto);
    Ok(())
}

/// Two split products as the phases of one program, the output of the first
/// being the input of the second: the barriers inside the products must
/// combine with those between the phases, and the second must read the
/// output of the first.
fn matmul_program_case(bench: &Bench) -> Result<bool> {
    let (size, tokens) = (128_u32, 20_u32);
    let format = MatrixFormat::Q8_0;
    let mut generator = XorShift(0x1357_9BDF_0246_8ACE);
    let first = host_matrix(&mut generator, format, size, size)?;
    let second = host_matrix(&mut generator, format, size, size)?;
    let inputs = generator.vector((tokens * size) as usize, 1.0);
    let input = bench.dev.upload(&inputs)?;
    let middle = bench.nan_buffer(inputs.len())?;
    let output = bench.nan_buffer(inputs.len())?;
    let matrix = |host: &HostMatrix| -> Result<DeviceMatrix> {
        let address = bench.dev.upload(&host.packed)?.addr();
        bench
            .launcher
            .evict(address, format.matrix_bytes(size, size))?;
        Ok(DeviceMatrix { address, format })
    };
    let matrices = [matrix(&first)?, matrix(&second)?];
    bench
        .launcher
        .set_matvec_split_policy(MatvecSplitPolicy::Columns(32));
    let vectors = |address: u64| TokenVectors::packed(address, size);
    let mut program = bench.launcher.program();
    for (weights, from, to) in [
        (matrices[0], input.addr(), middle.addr()),
        (matrices[1], middle.addr(), output.addr()),
    ] {
        // Each product is recorded in a program of its own, then appended.
        let mut product = bench.launcher.program();
        product.matmul(
            weights,
            vectors(from)?,
            None,
            vectors(to)?,
            (size, size),
            tokens,
        )?;
        program.append(&mut product)?;
        assert!(product.is_empty(), "append moves the phases");
    }
    assert_eq!(program.len(), 2);
    let result = program.run()?;
    bench
        .launcher
        .set_matvec_split_policy(MatvecSplitPolicy::Auto);

    let (middle, output) = (bench.dev.download(&middle)?, bench.dev.download(&output)?);
    let mut check = Check::new(format!("matmul program, {tokens} tokens"));
    for (stage, matrix, from, to) in [
        ("first", &first, &inputs, &middle),
        ("second", &second, &middle, &output),
    ] {
        for (token, (from, to)) in from
            .chunks_exact(size as usize)
            .zip(to.chunks_exact(size as usize))
            .enumerate()
        {
            let reference = weighted_reference(
                &matrix.exact_weights,
                &matrix.magnitudes,
                from,
                None,
                matmul_bound(size, 4),
            );
            for (row, (&(expected, tolerance), &value)) in reference.iter().zip(to).enumerate() {
                check.near(
                    || format!("{stage} product, token {token}, row {row}"),
                    expected,
                    value,
                    tolerance,
                );
            }
        }
    }
    Ok(check.report(&format!("{} cycles", result.timing.execute_dur)))
}

/// The cycles of the matrix-vector product of a shape, and per token those of
/// the matrix-matrix product at several token counts and prefetch leads, the
/// weights being evicted before every run. The runs of the configurations
/// alternate, so that a drift of the clock affects all alike; each run is
/// checked, and the medians are reported.
fn matmul_timing_case(bench: &Bench, format: MatrixFormat, rows: u32, cols: u32) -> Result<bool> {
    const TIMING_TOKENS: [u32; 3] = [16, 32, 64];
    let most_tokens = TIMING_TOKENS[TIMING_TOKENS.len() - 1];
    bench
        .launcher
        .set_matvec_split_policy(MatvecSplitPolicy::Auto);
    let mut generator = XorShift(0x5851_F42D_4C95_7F2D ^ u64::from(rows * cols));
    let matrix = host_matrix(&mut generator, format, rows, cols)?;
    let weights = DeviceMatrix {
        address: bench.dev.upload(&matrix.packed)?.addr(),
        format,
    };
    let matrix_bytes = format.matrix_bytes(rows, cols);
    let inputs = generator.vector((most_tokens * cols) as usize, 1.0);
    let input = bench.dev.upload(&inputs)?;
    let unwritten = vec![f32::NAN; (most_tokens * rows) as usize];
    let output = bench.dev.upload(&unwritten)?;
    let splits = matvec_splits(
        cols,
        bench.launcher.matmul_split_columns(format, rows, cols),
    );
    let reference: Vec<(f64, f64)> = inputs
        .chunks_exact(cols as usize)
        .flat_map(|input| {
            weighted_reference(
                &matrix.exact_weights,
                &matrix.magnitudes,
                input,
                None,
                matmul_bound(cols, splits),
            )
        })
        .collect();

    let mut check = Check::new(format!("matmul {rows} x {cols} {format:?} timing"));
    // Fills the output, runs one product, checks its tokens and returns its
    // cycle count.
    let mut run =
        |what: &str, tokens: u32, product: &dyn Fn() -> Result<LaunchResult>| -> Result<u64> {
            bench.dev.write_buffer(&output, &unwritten)?;
            bench.launcher.evict(weights.address, matrix_bytes)?;
            let result = product()?;
            let device = bench.dev.download(&output)?;
            let elements = (tokens * rows) as usize;
            for (element, (&(expected, tolerance), &value)) in
                reference.iter().zip(&device).take(elements).enumerate()
            {
                check.near(
                    || format!("{what}, element {element}"),
                    expected,
                    value,
                    tolerance,
                );
            }
            Ok(result.timing.execute_dur)
        };

    let configurations: Vec<(u32, u32)> = TIMING_TOKENS
        .iter()
        .flat_map(|&tokens| TIMING_LEADS.iter().map(move |&lead| (tokens, lead)))
        .collect();
    let mut vector_cycles = Vec::new();
    let mut cycles = vec![Vec::new(); configurations.len()];
    let vectors = |address: u64, length: u32| TokenVectors::packed(address, length);
    for _ in 0..TIMING_REPEATS {
        vector_cycles.push(run("matvec", 1, &|| {
            bench
                .launcher
                .matvec(weights, input.addr(), None, output.addr(), rows, cols)
        })?);
        for (runs, &(tokens, lead)) in cycles.iter_mut().zip(&configurations) {
            bench.launcher.set_matmul_prefetch_lead_bytes(lead);
            let measured = run(&format!("{tokens} tokens, lead {lead}"), tokens, &|| {
                bench.launcher.matmul(
                    weights,
                    vectors(input.addr(), cols)?,
                    None,
                    vectors(output.addr(), rows)?,
                    (rows, cols),
                    tokens,
                )
            });
            bench
                .launcher
                .set_matmul_prefetch_lead_bytes(DEFAULT_MATMUL_PREFETCH_LEAD_BYTES);
            runs.push(measured?);
        }
    }
    let median = |runs: &mut Vec<u64>| {
        runs.sort_unstable();
        runs[runs.len() / 2]
    };
    let vector_median = median(&mut vector_cycles);
    let passed = check.report(&format!(
        "{splits} splits, matvec median {vector_median} cycles{}",
        bench.rates(matrix_bytes, vector_median)
    ));
    for (runs, &(tokens, lead)) in cycles.iter_mut().zip(&configurations) {
        let median = median(runs);
        println!(
            "    {tokens:>3} tokens, lead {lead:>5}: median {median} cycles, {:.0} per token, \
             {:.2} times the rate of matvec",
            median as f64 / f64::from(tokens),
            (vector_median * u64::from(tokens)) as f64 / median.max(1) as f64,
        );
    }
    Ok(passed)
}
