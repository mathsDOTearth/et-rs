//! Matrix-vector products under several widths of split, with the items on the
//! first shires and over all of them
//! (`DecodeLauncher::set_spread_matvec_items`).

use super::*;

/// Runs of each arrangement in [`distribution_case`]. The arrangements
/// alternate within each repeat, so that a drift of the clock between runs
/// affects every one alike.
const DISTRIBUTION_REPEATS: usize = if cfg!(feature = "emu") { 1 } else { 5 };

/// Bytes of the L2 prefetch lead of the weights, that of et-llama.
const DISTRIBUTION_PREFETCH_LEAD_BYTES: u32 = 512;

/// Every case: on the device, the products of Qwen 4 that occupy fewer than all
/// workers; in the emulator, small products with splits enough for several
/// intermediate totals.
pub fn distribution_cases(bench: &Bench, outcomes: &mut Vec<bool>) -> Result<()> {
    use MatrixFormat::{F16, Q4_K, Q8_0};
    use MatvecSplitPolicy::{Auto, Columns, Unsplit};
    let cases: &[(MatrixFormat, u32, u32, &[MatvecSplitPolicy])] = if cfg!(feature = "emu") {
        &[
            // 2 to 32 splits: about the fan-in of 8, and one of its multiples.
            (
                F16,
                32,
                512,
                &[
                    Auto,
                    Columns(256),
                    Columns(64),
                    Columns(48),
                    Columns(32),
                    Columns(16),
                ],
            ),
            (Q8_0, 48, 544, &[Columns(32), Columns(64)]),
            (Q4_K, 16, 4608, &[Columns(256)]),
        ]
    } else {
        &[
            (
                F16,
                272,
                8192,
                &[
                    Auto,
                    Columns(320),
                    Columns(256),
                    Columns(192),
                    Columns(160),
                    Columns(144),
                ],
            ),
            (
                Q8_0,
                272,
                8192,
                &[Auto, Columns(320), Columns(256), Columns(192), Columns(160)],
            ),
            (F16, 8192, 256, &[Unsplit, Columns(128)]),
            (Q8_0, 8192, 256, &[Unsplit, Columns(128)]),
            (Q8_0, 2048, 4096, &[Auto]),
            (Q8_0, 9216, 2048, &[Unsplit]),
            (Q8_0, 12288, 2048, &[Unsplit]),
        ]
    };
    for &(format, rows, cols, policies) in cases {
        outcomes.push(distribution_case(bench, format, rows, cols, policies)?);
    }
    Ok(())
}

/// The product of a `rows x cols` matrix in `format` under each of `policies`,
/// with its items on the first shires and over all of them, the weights evicted
/// and the output refilled with NaN before every run. Each run is checked, and
/// the results of one policy must not depend on the distribution.
fn distribution_case(
    bench: &Bench,
    format: MatrixFormat,
    rows: u32,
    cols: u32,
    policies: &[MatvecSplitPolicy],
) -> Result<bool> {
    let row_count = rows as usize;
    let MatvecOperands {
        packed,
        exact_weights,
        magnitudes,
        bound,
        input_host,
        addend_host: _,
    } = matvec_operands(bench, format, rows, cols)?;
    let matrix_bytes = format.matrix_bytes(rows, cols);
    let input = bench.dev.upload(&input_host)?;
    let output = bench.nan_buffer(row_count)?;
    let unwritten = vec![f32::NAN; row_count];
    let reference = weighted_reference(&exact_weights, &magnitudes, &input_host, None, bound);

    let mut check = Check::new(format!("matvec {rows} x {cols} {format:?} distribution"));
    let mut cycles = vec![[const { Vec::new() }; 2]; policies.len()];
    let launcher = &bench.launcher;
    launcher.set_matvec_prefetch_lead_bytes(DISTRIBUTION_PREFETCH_LEAD_BYTES);
    for _ in 0..DISTRIBUTION_REPEATS {
        for (runs, &policy) in cycles.iter_mut().zip(policies) {
            launcher.set_matvec_split_policy(policy);
            let mut contiguous: Option<Vec<f32>> = None;
            for spread in [false, true] {
                bench.dev.write_buffer(&output, &unwritten)?;
                launcher.evict(packed, matrix_bytes)?;
                launcher.set_spread_matvec_items(spread);
                let result = launcher.matvec(
                    DeviceMatrix {
                        address: packed,
                        format,
                    },
                    input.addr(),
                    None,
                    output.addr(),
                    rows,
                    cols,
                )?;
                let device = bench.dev.download(&output)?;
                for (row, (&(expected, tolerance), &value)) in
                    reference.iter().zip(&device).enumerate()
                {
                    check.near(
                        || format!("{policy:?}, spread {spread}, row {row}"),
                        expected,
                        value,
                        tolerance,
                    );
                }
                let expected = contiguous.get_or_insert_with(|| device.clone());
                let differing = expected
                    .iter()
                    .zip(&device)
                    .filter(|(expected, value)| expected.to_bits() != value.to_bits())
                    .count();
                check.near(
                    || format!("{policy:?}: rows that depend on the distribution"),
                    0.0,
                    differing as f32,
                    0.0,
                );
                runs[usize::from(spread)].push(result.timing.execute_dur);
            }
        }
    }
    launcher.set_spread_matvec_items(false);
    launcher.set_matvec_prefetch_lead_bytes(0);

    let passed = check.report(&format!(
        "{} splits x 2 distributions x {DISTRIBUTION_REPEATS} runs",
        policies.len()
    ));
    for (runs, &policy) in cycles.iter_mut().zip(policies) {
        launcher.set_matvec_split_policy(policy);
        let columns = launcher.matvec_split_columns(format, rows, cols);
        let splits = matvec_splits(cols, columns);
        for (distribution, runs) in ["first shires", "all shires"].iter().zip(runs) {
            runs.sort_unstable();
            let median = runs[runs.len() / 2];
            let rate = bench.rates(matrix_bytes, median);
            println!(
                "    {splits:>3} splits of {columns:>4}, {:>4} items, {distribution:<12}: median \
                 {median} cycles{rate} (min {}, max {})",
                rows / 16 * splits,
                runs[0],
                runs[runs.len() - 1],
            );
        }
    }
    launcher.set_matvec_split_policy(MatvecSplitPolicy::Auto);
    Ok(passed)
}
