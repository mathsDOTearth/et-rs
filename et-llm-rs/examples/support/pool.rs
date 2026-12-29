//! Matrix-vector products of which a part is claimed by the workers rather than
//! dealt to them (`DecodeLauncher::set_matvec_pool`).

use super::*;

/// Runs of each arrangement in [`pool_case`], the arrangements alternating so
/// that a drift of the clock affects every one alike.
const POOL_REPEATS: usize = if cfg!(feature = "emu") { 2 } else { 7 };

/// Bytes of the L2 prefetch lead of the weights, that of et-llama.
const POOL_PREFETCH_LEAD_BYTES: u32 = 512;

/// The arrangements compared: none, then pools of several shares of the load in
/// one to seven chunks per split.
const POOLS: [MatvecPool; 6] = [
    MatvecPool::NONE,
    pool(15, 1),
    pool(25, 1),
    pool(25, 3),
    pool(40, 3),
    pool(50, 7),
];

const fn pool(percent: u32, chunks: u32) -> MatvecPool {
    MatvecPool { percent, chunks }
}

/// Every case: on the device, the shapes of the products of Qwen 4; in the
/// emulator, small products of every format. The joined products, whose
/// workers proceed from the pool of one product to the next, follow under two
/// pools, and in the emulator the programs if the shires suffice.
pub fn pool_cases(bench: &Bench, outcomes: &mut Vec<bool>) -> Result<()> {
    use MatrixFormat::{F16, Q4_K, Q6_K, Q8_0};
    use MatvecSplitPolicy::{Auto, Columns};
    let cases: &[(MatrixFormat, u32, u32, MatvecSplitPolicy)] = if cfg!(feature = "emu") {
        &[
            (F16, 32, 512, Columns(128)),
            (F16, 16, 256, Auto),
            (Q8_0, 48, 1024, Columns(256)),
            (Q4_K, 32, 4096, Columns(1024)),
            (Q6_K, 16, 2048, Columns(2048)),
        ]
    } else {
        &[
            (Q4_K, 8192, 2048, Auto),
            (Q4_K, 2048, 4096, Auto),
            (Q8_0, 2048, 4096, Auto),
            (Q8_0, 12288, 2048, Auto),
            (Q8_0, 9216, 2048, Auto),
            (F16, 8192, 256, Auto),
            (F16, 272, 8192, Auto),
        ]
    };
    for &(format, rows, cols, policy) in cases {
        outcomes.push(pool_case(bench, format, rows, cols, policy)?);
    }
    for selected in [pool(25, 1), pool(40, 3)] {
        bench.launcher.set_matvec_pool(selected)?;
        println!("  {selected:?}:");
        joined_product_cases(bench, outcomes)?;
        if cfg!(feature = "emu") && bench.n_shires >= 8 {
            outcomes.push(mixture_program_case(bench, 5)?);
            outcomes.push(stream_program_case(bench, 5)?);
        }
    }
    bench.launcher.set_matvec_pool(MatvecPool::NONE)
}

/// The product of a `rows x cols` matrix in `format` under each of [`POOLS`],
/// the weights evicted and the output refilled with NaN before every run. Each
/// run is checked, and the results of one pool must not differ between runs,
/// whichever workers claimed its chunks.
fn pool_case(
    bench: &Bench,
    format: MatrixFormat,
    rows: u32,
    cols: u32,
    policy: MatvecSplitPolicy,
) -> Result<bool> {
    let row_count = rows as usize;
    let MatvecOperands {
        packed,
        exact_weights,
        magnitudes,
        bound,
        input_host,
        addend_host,
    } = matvec_operands(bench, format, rows, cols)?;
    let matrix_bytes = format.matrix_bytes(rows, cols);
    let input = bench.dev.upload(&input_host)?;
    let addend = bench.dev.upload(&addend_host)?;
    let output = bench.nan_buffer(row_count)?;
    let unwritten = vec![f32::NAN; row_count];
    let reference = weighted_reference(
        &exact_weights,
        &magnitudes,
        &input_host,
        Some(&addend_host),
        bound,
    );

    let mut check = Check::new(format!("matvec {rows} x {cols} {format:?} pool"));
    let mut cycles = vec![Vec::new(); POOLS.len()];
    let mut first: Vec<Option<Vec<f32>>> = vec![None; POOLS.len()];
    let launcher = &bench.launcher;
    launcher.set_matvec_prefetch_lead_bytes(POOL_PREFETCH_LEAD_BYTES);
    launcher.set_matvec_split_policy(policy);
    for _ in 0..POOL_REPEATS {
        for ((runs, first), &selected) in cycles.iter_mut().zip(&mut first).zip(&POOLS) {
            bench.dev.write_buffer(&output, &unwritten)?;
            launcher.evict(packed, matrix_bytes)?;
            launcher.set_matvec_pool(selected)?;
            let result = launcher.matvec(
                DeviceMatrix {
                    address: packed,
                    format,
                },
                input.addr(),
                Some(addend.addr()),
                output.addr(),
                rows,
                cols,
            )?;
            runs.push(result.timing.execute_dur);
            let device = bench.dev.download(&output)?;
            check_rows(&mut check, &format!("{selected:?}, "), &reference, &device);
            let first = first.get_or_insert_with(|| device.clone());
            for (row, (&expected, &value)) in first.iter().zip(&device).enumerate() {
                let context = || format!("{selected:?}, repeated, row {row}");
                check.exact(context, expected, value);
            }
        }
    }
    launcher.set_matvec_pool(MatvecPool::NONE)?;
    launcher.set_matvec_prefetch_lead_bytes(0);

    let columns = launcher.matvec_split_columns(format, rows, cols);
    launcher.set_matvec_split_policy(MatvecSplitPolicy::Auto);
    let passed = check.report(&format!(
        "splits of {columns}, {} pools x {POOL_REPEATS} runs",
        POOLS.len()
    ));
    for (runs, selected) in cycles.iter_mut().zip(POOLS) {
        runs.sort_unstable();
        let median = runs[runs.len() / 2];
        let rate = bench.rates(matrix_bytes, median);
        println!(
            "    {:>2} % in {} chunks: median {median} cycles{rate} (min {}, max {})",
            selected.percent,
            selected.chunks,
            runs[0],
            runs[runs.len() - 1],
        );
    }
    Ok(passed)
}
