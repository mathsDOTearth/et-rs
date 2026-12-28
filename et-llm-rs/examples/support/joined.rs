//! Products of a program joined without a barrier
//! (`DecodeLauncher::set_joined_products`) against the same products
//! separated by barriers.

use et_llm::decode::DecodeProgram;

use super::*;

/// Launches of each arrangement in [`compare_arrangements`].
const JOINED_RUNS: usize = if cfg!(feature = "emu") { 1 } else { 5 };

/// Matrices of each array of experts, and those that a product selects.
const EXPERTS: u32 = 16;
const SELECTED: [u32; 8] = [7, 2, 11, 0, 5, 10, 3, 8];

/// Every case of joined products: products of one input, those of routed
/// experts beside a product of one matrix, and products of which one adds the
/// output of the other.
pub fn joined_product_cases(bench: &Bench, outcomes: &mut Vec<bool>) -> Result<()> {
    use MatrixFormat::{F16, Q4_K, Q8_0};
    use MatvecSplitPolicy::{Auto, Unsplit};
    // The products that precede one another in the layers of Qwen 4, three
    // products of which each is split, and products of more items than workers.
    for (name, cols, products) in [
        (
            "Gated DeltaNet projections",
            2048,
            &[(Q8_0, 12288), (F16, 64)][..],
        ),
        (
            "attention and indexer projections",
            2048,
            &[(Q8_0, 9216), (F16, 640)],
        ),
        (
            "router and shared expert",
            2048,
            &[(F16, 272), (Q8_0, 1024)],
        ),
        (
            "three split products",
            512,
            &[(F16, 48), (Q4_K, 160), (F16, 16)],
        ),
        (
            "more items than workers",
            512,
            &[(F16, 17920), (Q8_0, 1024)],
        ),
    ] {
        outcomes.push(shared_input_case(bench, name, cols, products)?);
    }
    outcomes.push(gate_up_case(bench)?);
    // The 2048 rows of the down projections of Qwen 4, or as many as leave room
    // for the partial sums of eight experts, those of the first product and the
    // line flags in the workspace of a launcher on few shires.
    let down_rows = (160 * bench.n_shires).min(2048);
    for (name, rows, columns, second, residual, policy) in [
        ("down", down_rows, 512, Second::RoutedInPlace, false, Auto),
        ("down, residual", down_rows, 512, Second::Routed, true, Auto),
        (
            "down, unsplit",
            down_rows,
            512,
            Second::Routed,
            false,
            Unsplit,
        ),
        // More split row groups than one worker serves on a single shire.
        ("one matrix", 1024, 512, Second::Matrix, true, Auto),
        ("one row group", 16, 256, Second::RoutedInPlace, true, Auto),
    ] {
        outcomes.push(chained_case(
            bench, name, rows, columns, second, residual, policy,
        )?);
    }
    bench.launcher.set_matvec_split_policy(Auto);
    Ok(())
}

/// The second product of [`chained_case`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Second {
    /// One matrix, with an output of its own.
    Matrix,
    /// The sum of the products of eight experts, with an output of its own.
    Routed,
    /// As `Routed`, but the output replaces that of the first product.
    RoutedInPlace,
}

/// Runs the program that `build` appends to an empty one, whose outputs it
/// returns, with its products separate and joined, [`JOINED_RUNS`] times each.
/// The first outputs of the separate products are compared with those that
/// `reference` derives from them, all others with the first, bit for bit; the
/// median cycles of both arrangements are reported.
fn compare_arrangements(
    bench: &Bench,
    name: String,
    build: impl Fn(&mut DecodeProgram<'_, '_, Backend>) -> Result<Vec<DeviceBuffer<f32>>>,
    reference: impl Fn(&[Vec<f32>]) -> Vec<Vec<(f64, f64)>>,
) -> Result<bool> {
    let mut check = Check::new(name);
    let mut first: Option<Vec<Vec<f32>>> = None;
    let mut medians = Vec::new();
    for joined in [false, true] {
        bench.launcher.set_joined_products(joined);
        let mut cycles = Vec::new();
        for _ in 0..JOINED_RUNS {
            let mut program = bench.launcher.program();
            let outputs = build(&mut program)?;
            cycles.push(program.run()?.timing.execute_dur);
            let device = outputs
                .iter()
                .map(|output| bench.dev.download(output))
                .collect::<Result<Vec<_>>>()?;
            let Some(first) = &first else {
                for (index, (reference, device)) in
                    reference(&device).iter().zip(&device).enumerate()
                {
                    check_rows(&mut check, &format!("output {index}, "), reference, device);
                }
                first = Some(device);
                continue;
            };
            for (index, (first, device)) in first.iter().zip(&device).enumerate() {
                for (row, (&expected, &value)) in first.iter().zip(device).enumerate() {
                    let context = || format!("joined {joined}, output {index}, row {row}");
                    check.exact(context, expected, value);
                }
            }
        }
        cycles.sort_unstable();
        medians.push(cycles[cycles.len() / 2]);
    }
    bench.launcher.set_joined_products(true);
    Ok(check.report(&format!(
        "{} cycles separate, {} joined ({:.2})",
        medians[0],
        medians[1],
        medians[1] as f64 / medians[0] as f64
    )))
}

/// The products of the matrices `products`, of the given format and rows, and
/// one vector of `cols` elements.
fn shared_input_case(
    bench: &Bench,
    name: &str,
    cols: u32,
    products: &[(MatrixFormat, u32)],
) -> Result<bool> {
    bench
        .launcher
        .set_matvec_split_policy(MatvecSplitPolicy::Auto);
    let operands = products
        .iter()
        .map(|&(format, rows)| matvec_operands(bench, format, rows, cols))
        .collect::<Result<Vec<_>>>()?;
    let input_host = &operands[0].input_host;
    let input = bench.dev.upload(input_host)?;
    let build = |program: &mut DecodeProgram<'_, '_, Backend>| {
        let mut outputs = Vec::new();
        for (operand, &(format, rows)) in operands.iter().zip(products) {
            let bytes = format.matrix_bytes(rows, cols);
            bench.launcher.evict(operand.packed, bytes)?;
            let output = bench.nan_buffer(rows as usize)?;
            let weights = DeviceMatrix {
                address: operand.packed,
                format,
            };
            program.matvec(weights, input.addr(), None, output.addr(), rows, cols)?;
            outputs.push(output);
        }
        Ok(outputs)
    };
    compare_arrangements(bench, name.to_string(), build, |_| {
        operands
            .iter()
            .map(|operand| {
                weighted_reference(
                    &operand.exact_weights,
                    &operand.magnitudes,
                    input_host,
                    None,
                    operand.bound,
                )
            })
            .collect()
    })
}

/// The gate and up projections of the mixture of Qwen 4: those of eight
/// experts and, independent of them, those of the shared expert.
fn gate_up_case(bench: &Bench) -> Result<bool> {
    const ROWS: u32 = 1024;
    const COLUMNS: u32 = 2048;
    bench
        .launcher
        .set_matvec_split_policy(MatvecSplitPolicy::Auto);
    let experts = ExpertMatrices::generate(bench, MatrixFormat::Q4_K, ROWS, COLUMNS, EXPERTS)?;
    let shared = ExpertMatrices::generate(bench, MatrixFormat::Q8_0, ROWS, COLUMNS, 1)?;
    let input_host = XorShift(0x3C6E_F372_FE94_F82B).vector(COLUMNS as usize, 1.0);
    let input = bench.dev.upload(&input_host)?;
    let routing = upload_routing(bench, &SELECTED)?;
    let build = |program: &mut DecodeProgram<'_, '_, Backend>| {
        experts.evict(bench)?;
        shared.evict(bench)?;
        let routed_output = bench.nan_buffer(SELECTED.len() * ROWS as usize)?;
        let shared_output = bench.nan_buffer(ROWS as usize)?;
        program.routed_matvec(
            &experts.array,
            SELECTED.len() as u32,
            RoutedCombination::Concatenate,
            &RoutedMatvecBuffers {
                routing: routing.addr(),
                input: input.addr(),
                addend: None,
                output: routed_output.addr(),
            },
        )?;
        program.matvec(
            shared.array.matrix,
            input.addr(),
            None,
            shared_output.addr(),
            ROWS,
            COLUMNS,
        )?;
        Ok(vec![routed_output, shared_output])
    };
    let concatenate = RoutedCombination::Concatenate;
    compare_arrangements(
        bench,
        "routed and shared gate/up".to_string(),
        build,
        |_| {
            vec![
                experts.reference(&SELECTED, concatenate, &input_host, None),
                shared.reference(&[0], concatenate, &input_host, None),
            ]
        },
    )
}

/// A product of one Q8_0 matrix of `rows x columns`, with the addend
/// `residual` if requested, and a Q4_K product `second` that adds its output.
fn chained_case(
    bench: &Bench,
    name: &str,
    rows: u32,
    columns: u32,
    second: Second,
    residual: bool,
    policy: MatvecSplitPolicy,
) -> Result<bool> {
    bench.launcher.set_matvec_split_policy(policy);
    let (experts, selected) = match second {
        Second::Matrix => (1, &[0][..]),
        Second::Routed | Second::RoutedInPlace => (EXPERTS, &SELECTED[..]),
    };
    let shared = ExpertMatrices::generate(bench, MatrixFormat::Q8_0, rows, columns, 1)?;
    let experts = ExpertMatrices::generate(bench, MatrixFormat::Q4_K, rows, columns, experts)?;
    let mut generator = XorShift(0xA54F_F53A_5F1D_36F1 ^ u64::from(rows));
    let shared_input_host = generator.vector(columns as usize, 1.0);
    let input_host = generator.vector(selected.len() * columns as usize, 1.0);
    let residual_host = residual.then(|| generator.vector(rows as usize, 1.0));
    let shared_input = bench.dev.upload(&shared_input_host)?;
    let input = bench.dev.upload(&input_host)?;
    let residual = residual_host
        .as_ref()
        .map(|residual| bench.dev.upload(residual))
        .transpose()?;
    let routing = upload_routing(bench, selected)?;
    let build = |program: &mut DecodeProgram<'_, '_, Backend>| {
        experts.evict(bench)?;
        shared.evict(bench)?;
        let shared_output = bench.nan_buffer(rows as usize)?;
        program.matvec(
            shared.array.matrix,
            shared_input.addr(),
            residual.as_ref().map(|residual| residual.addr()),
            shared_output.addr(),
            rows,
            columns,
        )?;
        let addend = Some(shared_output.addr());
        let own_output = match second {
            Second::RoutedInPlace => None,
            Second::Matrix | Second::Routed => Some(bench.nan_buffer(rows as usize)?),
        };
        let output = own_output.as_ref().unwrap_or(&shared_output).addr();
        if second == Second::Matrix {
            let weights = experts.array.matrix;
            program.matvec(weights, input.addr(), addend, output, rows, columns)?;
        } else {
            program.routed_matvec(
                &experts.array,
                selected.len() as u32,
                RoutedCombination::Sum,
                &RoutedMatvecBuffers {
                    routing: routing.addr(),
                    input: input.addr(),
                    addend,
                    output,
                },
            )?;
        }
        Ok([Some(shared_output), own_output]
            .into_iter()
            .flatten()
            .collect())
    };
    let sum = RoutedCombination::Sum;
    let reference = |device: &[Vec<f32>]| {
        let first = shared.reference(&[0], sum, &shared_input_host, residual_host.as_deref());
        if second != Second::RoutedInPlace {
            // The second product is judged by the addend that it read.
            let total = experts.reference(selected, sum, &input_host, Some(&device[0]));
            return vec![first, total];
        }
        let total = experts.reference(selected, sum, &input_host, None);
        let total = total.iter().zip(&first);
        // The sum is rounded once more than either term.
        let rounding = f64::from(f32::EPSILON);
        vec![
            total
                .map(|(a, b)| (a.0 + b.0, a.1 + b.1 + rounding * b.0.abs()))
                .collect(),
        ]
    };
    let name = format!("{name}: {second:?} after shared, {rows} x {columns}");
    compare_arrangements(bench, name, build, reference)
}
