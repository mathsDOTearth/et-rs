//! Host driver for the tensor-extension instruction test.
//!
//! Uploads hand-crafted input matrices in the exact hardware data formats
//! documented in PRM Chapter 9, launches the `tensor-ext-test` kernel on all
//! available shires, and verifies six subtests across all Minions:
//!
//! 1. **TensorFMA16A32** (fp16 GEMM): expects C = `[5.0, 0.0, 0.0, 0.0]` f32.
//! 2. **TensorIMA8A32** (int8 GEMM): expects C = `[4, 0, 0, 0]` i32.
//! 3. **TensorStoreFromScp** (scratchpad passthrough): output bytes match the
//!    fp16 A input buffer exactly.
//! 4. **TensorLoadL2Scp** (copy into the shire L2 scratchpad): the three
//!    lines each Minion reads back from the scratchpad match its source rows.
//! 5. **TensorLoadInterleave16** (plain fp16 B, 32-byte-aligned rows, into
//!    the L1 scratchpad) feeding TensorFMA16A32 with BCOLS = 3: expects
//!    `C[j] = 2.0 * B[0][j] + 3.0 * B[1][j]` for all 16 columns.
//! 6. **tensor_error**: the first five record no error, an unpaired
//!    TensorIMA8A32 records one, and `clear_tensor_error` removes it. The
//!    kernel verifies this itself, and a deviation fails the launch.
//!
//! # Input encoding
//!
//! ## FMA16A32 (AROWS=0, ACOLS=0, BCOLS=0, TENB=1)
//! - A (64 bytes, first 4 used): `[2.0_f16, 3.0_f16, 0...]`
//!   `2.0_f16 = 0x4000`, `3.0_f16 = 0x4200` (little-endian).
//! - B (64 bytes, first 4 used in TenB interleaved format per PRM):
//!   `h[0] = b[0,0] = 1.0_f16 = 0x3C00`, `h[1] = b[1,0] = 1.0_f16 = 0x3C00`,
//!   `h[2..7] = 0.0`. Cols 1-3 of B are zero.
//! - Expected: `C[0][0] = 2.0*1.0 + 3.0*1.0 = 5.0`.
//!
//! ## IMA8A32 (AROWS=0, ACOLS=0, BCOLS=0, TENB=0, DST=1)
//! - A (64 bytes, first 4 used): `[1i8, 1, 1, 1, 0...]`
//! - B (64 bytes in IMA8A32 interleaved format per PRM):
//!   word 0 = `[1, 1, 1, 1]` (col 0, K-rows 0-3), words 1-3 = `[0, 0, 0, 0]`.
//! - Expected: `C[0][0] = 1*1+1*1+1*1+1*1 = 4`; `C[0][1..3] = 0`.
//!   Results are in the FP register file as int32 bit patterns; tensor_store
//!   writes them verbatim, so the host reads them back as `i32::from_le_bytes`.
//!
//! ## TensorLoadL2Scp
//! - Source: three blocks of one line per Minion; every 64-bit word is derived
//!   from a per-launch value, the Minion index, the row and the word index,
//!   so that each line is distinct and differs between launches.
//!
//! ## TensorLoadInterleave16 (ROWS=0, then FMA16A32 with TENB=0, BCOLS=3)
//! - B row 0: `B[0][j] = j`; B row 1: `B[1][j] = 2j + 1` (fp16, exact).
//!   Row 0 is at offset 32 of a 64-byte-aligned buffer and row 1 at offset 96;
//!   the 32 bytes before each row hold `1024.0_f16`, so a load that drops
//!   address bit 5 is detected.
//! - Expected: `C[j] = 2j + 3(2j + 1) = 8j + 3`, exact in f32. A load that
//!   swapped the two rows would give `7j + 2`, which never coincides.
//!
//! # Usage
//! ```text
//! cargo build --target riscv64imac-unknown-none-elf --release --bin tensor-ext-test
//! cargo run --example tensor_ext_test -- <path/to/tensor-ext-test>
//! ```
//! With `--features emu` the test runs on the software emulator.

use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use et_abi::{
    CACHE_LINE, DeviceArgs, MINIONS_PER_SHIRE, TENSOR_ALIGN, TENSOR_EXT_TEST_L2_ROWS as L2_ROWS,
    TENSOR_EXT_TEST_OUT_STRIDE as OUT_STRIDE, TensorExtTestArgs,
};
use et_soc1::{Device, LaunchOptions};

/// Byte written over the whole output buffer before launch. No subtest result
/// consists of 0xFF bytes, so an unwritten cell fails verification.
const SENTINEL: u8 = 0xFF;

/// Byte offset in an output cell of the TensorLoadL2Scp read-back.
const L2_OUT_OFFSET: usize = 3 * CACHE_LINE;
/// Byte offset in an output cell of the TensorLoadInterleave16 result.
const INTERLEAVE16_OUT_OFFSET: usize = L2_OUT_OFFSET + L2_ROWS * CACHE_LINE;

/// fp16 encoding of 1024.0, written below each interleave16 B row.
const FP16_GUARD: u16 = 0x6400;

/// Returns word `word` of row `row` of Minion `minion` in the TensorLoadL2Scp
/// source. Distinct inputs give distinct words, and the per-launch value
/// `launch` changes every word between launches.
fn l2_source_word(launch: u64, minion: usize, row: usize, word: usize) -> u64 {
    let index = ((minion * L2_ROWS + row) * 8 + word) as u64;
    launch ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// Returns the fp16 encoding of a non-negative integer below 2048, all of
/// which are exact in fp16.
fn fp16_from_small_integer(value: u16) -> u16 {
    assert!(value < 2048);
    if value == 0 {
        return 0;
    }
    let exponent = 15 - value.leading_zeros() as u16; // floor(log2(value))
    let mantissa = (value << (10 - exponent)) & 0x3FF;
    ((exponent + 15) << 10) | mantissa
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
    let kernel_path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: tensor_ext_test <tensor-ext-test.elf>");
        std::process::exit(2);
    });
    let elf = std::fs::read(&kernel_path).map_err(|e| et_soc1::Error::io("read kernel ELF", e))?;

    let device = open_device()?;
    let topo = device.topology()?;
    // Cells are indexed by physical shire, so the array spans every shire up to
    // the highest present one; cells of absent shires must stay untouched.
    let shire_extent = (u64::BITS - topo.shire_mask.leading_zeros()) as usize;
    let n_minions = shire_extent * MINIONS_PER_SHIRE as usize;
    let present =
        |minion: usize| topo.shire_mask & (1 << (minion / MINIONS_PER_SHIRE as usize)) != 0;

    println!(
        "Device: {} shires (mask {:#x}), {} Minions",
        topo.num_shires(),
        topo.shire_mask,
        topo.num_shires() as usize * MINIONS_PER_SHIRE as usize
    );

    let kernel = device.load_kernel(&elf)?;

    // -----------------------------------------------------------------------
    // Output buffer: n_minions * OUT_STRIDE bytes, 64-byte aligned by device.alloc,
    // prefilled with the sentinel.
    // -----------------------------------------------------------------------
    let out_buf = device.alloc((n_minions * OUT_STRIDE) as u64)?;
    device.fill(out_buf, SENTINEL)?;

    // -----------------------------------------------------------------------
    // fp16 A: [2.0_f16, 3.0_f16, 0...] (64 bytes).
    // fp16 little-endian: 2.0 = 0x4000 -> bytes [0x00, 0x40];
    //                     3.0 = 0x4200 -> bytes [0x00, 0x42].
    // -----------------------------------------------------------------------
    let mut a_fp16 = vec![0u8; TENSOR_ALIGN];
    a_fp16[0..4].copy_from_slice(&[0x00u8, 0x40, 0x00, 0x42]);
    let a_fp16_dev = device.alloc(TENSOR_ALIGN as u64)?;
    device.memcpy_h2d(&a_fp16, a_fp16_dev.addr)?;

    // -----------------------------------------------------------------------
    // fp16 B in TenB interleaved format (PRM TensorFMA16A32).
    // TenB[0].h[j*2+0] = b[2k, j],  TenB[0].h[j*2+1] = b[2k+1, j]
    // For k=0 (only K-group), j=0 (output col 0):
    //   h[0] = b[0,0] = 1.0_f16 = 0x3C00 -> bytes [0x00, 0x3C]
    //   h[1] = b[1,0] = 1.0_f16 = 0x3C00 -> bytes [0x00, 0x3C]
    // j=1..3 (cols 1-3): h[2..7] = 0.0.
    // -----------------------------------------------------------------------
    let mut b_fp16 = vec![0u8; TENSOR_ALIGN];
    b_fp16[0..4].copy_from_slice(&[0x00u8, 0x3C, 0x00, 0x3C]);
    let b_fp16_dev = device.alloc(TENSOR_ALIGN as u64)?;
    device.memcpy_h2d(&b_fp16, b_fp16_dev.addr)?;

    // -----------------------------------------------------------------------
    // int8 A: [1, 1, 1, 1, 0...] (64 bytes).
    // -----------------------------------------------------------------------
    let mut a_int8 = vec![0u8; TENSOR_ALIGN];
    a_int8[0..4].copy_from_slice(&[1u8, 1, 1, 1]);
    let a_int8_dev = device.alloc(TENSOR_ALIGN as u64)?;
    device.memcpy_h2d(&a_int8, a_int8_dev.addr)?;

    // -----------------------------------------------------------------------
    // int8 B in IMA8A32 interleaved format (PRM TensorIMA8A32).
    // For ACOLS=0, BCOLS=0: one scratchpad line (64 bytes) with 4 output cols.
    // Word j = [b[0,j] | b[1,j] | b[2,j] | b[3,j]] (4 K-rows packed per col).
    //   word 0 (col 0): [1, 1, 1, 1] (all K-rows = 1)
    //   word 1 (col 1): [0, 0, 0, 0]
    //   word 2 (col 2): [0, 0, 0, 0]
    //   word 3 (col 3): [0, 0, 0, 0]
    // -----------------------------------------------------------------------
    let mut b_int8 = vec![0u8; TENSOR_ALIGN];
    b_int8[0..4].copy_from_slice(&[1u8, 1, 1, 1]);
    let b_int8_dev = device.alloc(TENSOR_ALIGN as u64)?;
    device.memcpy_h2d(&b_int8, b_int8_dev.addr)?;

    // -----------------------------------------------------------------------
    // TensorLoadL2Scp source: L2_ROWS blocks of n_minions lines; row r of
    // Minion i is line r * n_minions + i. The per-launch value comes from the
    // clock, so that no launch can pass on data left by a previous one.
    // -----------------------------------------------------------------------
    let launch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos() as u64)
        .unwrap_or(0x5EED);
    let words_per_line = CACHE_LINE / size_of::<u64>();
    let mut l2_source = vec![0u8; L2_ROWS * n_minions * CACHE_LINE];
    for row in 0..L2_ROWS {
        for minion in 0..n_minions {
            for word in 0..words_per_line {
                let offset = ((row * n_minions + minion) * words_per_line + word) * 8;
                l2_source[offset..offset + 8]
                    .copy_from_slice(&l2_source_word(launch, minion, row, word).to_le_bytes());
            }
        }
    }
    let l2_source_dev = device.alloc(l2_source.len() as u64)?;
    device.memcpy_h2d(&l2_source, l2_source_dev.addr)?;

    // -----------------------------------------------------------------------
    // TensorLoadInterleave16 B: two plain fp16 rows of 16 elements, at offsets
    // 32 and 96 of a 128-byte buffer (32-byte aligned, row stride 64). The
    // first 32 bytes of each 64-byte line hold the 1024.0 guard value.
    // -----------------------------------------------------------------------
    let b_row0: [u16; 16] = std::array::from_fn(|j| fp16_from_small_integer(j as u16));
    let b_row1: [u16; 16] = std::array::from_fn(|j| fp16_from_small_integer(2 * j as u16 + 1));
    let mut b_fp16_rows = Vec::with_capacity(2 * CACHE_LINE);
    for row in [b_row0, b_row1] {
        for _ in 0..16 {
            b_fp16_rows.extend_from_slice(&FP16_GUARD.to_le_bytes());
        }
        for element in row {
            b_fp16_rows.extend_from_slice(&element.to_le_bytes());
        }
    }
    let b_fp16_rows_dev = device.alloc(b_fp16_rows.len() as u64)?;
    device.memcpy_h2d(&b_fp16_rows, b_fp16_rows_dev.addr)?;

    // -----------------------------------------------------------------------
    // Launch.
    // -----------------------------------------------------------------------
    let args = TensorExtTestArgs {
        output: out_buf.addr,
        a_fp16: a_fp16_dev.addr,
        b_fp16: b_fp16_dev.addr,
        a_int8: a_int8_dev.addr,
        b_int8: b_int8_dev.addr,
        n_shires: shire_extent as u64,
        l2_source: l2_source_dev.addr,
        b_fp16_rows: b_fp16_rows_dev.addr + 32,
    };
    let opts = LaunchOptions::new(topo.shire_mask).with_args(args.as_bytes().to_vec());
    device.launch(&kernel, &opts)?;

    // -----------------------------------------------------------------------
    // Download and verify.
    // -----------------------------------------------------------------------
    let mut host_out = vec![0u8; n_minions * OUT_STRIDE];
    device.memcpy_d2h(out_buf.addr, &mut host_out)?;

    let mut fails = 0usize;
    let mut checked = 0usize;

    for m in 0..n_minions {
        let base = m * OUT_STRIDE;
        let cell = &host_out[base..base + OUT_STRIDE];
        if !present(m) {
            if cell.iter().any(|&byte| byte != SENTINEL) {
                eprintln!("  FAIL minion {m}: cell of an absent shire was written");
                fails += 1;
            }
            continue;
        }
        checked += 1;

        // --- Subtest 1: FMA16A32 ---
        // C is stored as f32 from the FP register file. Row 0 (AROWS=0) with
        // BCOLS=0 (<=1) occupies f[0] (32 bytes). The hardware tensor_store
        // writes 64 bytes (f[0]+f[1]); only e[0..3] of f[0] are valid here.
        let c_fp16: [f32; 4] = std::array::from_fn(|i| {
            f32::from_le_bytes(host_out[base + i * 4..base + i * 4 + 4].try_into().unwrap())
        });
        // The three-way fused addition of FMA16A32 is not IEEE 754
        // equivalent, so an absolute tolerance of 0.01 is allowed; 2.0 * 1.0
        // + 3.0 * 1.0 is exact in fp32, and omitting either product changes
        // the result by at least 2.0.
        if (c_fp16[0] - 5.0_f32).abs() > 0.01
            || c_fp16[1] != 0.0
            || c_fp16[2] != 0.0
            || c_fp16[3] != 0.0
        {
            eprintln!(
                "  FAIL minion {m} FMA16A32: got {:?}, want [5.0, 0.0, 0.0, 0.0]",
                c_fp16
            );
            fails += 1;
        }

        // --- Subtest 2: IMA8A32 ---
        // int32 results stored as f32 bit patterns via DST=1 + tensor_store.
        // Read the 4-byte little-endian bit pattern directly as i32.
        let base2 = base + 64;
        let c_int: [i32; 4] = std::array::from_fn(|i| {
            i32::from_le_bytes(
                host_out[base2 + i * 4..base2 + i * 4 + 4]
                    .try_into()
                    .unwrap(),
            )
        });
        if c_int != [4, 0, 0, 0] {
            eprintln!(
                "  FAIL minion {m} IMA8A32: got {:?}, want [4, 0, 0, 0]",
                c_int
            );
            fails += 1;
        }

        // --- Subtest 3: TensorStoreFromScp ---
        // tensor_store_from_scp wrote scratchpad line 0 verbatim to memory;
        // line 0 was loaded from a_fp16. The 64 bytes must match exactly.
        let scp = &host_out[base + 128..base + 192];
        if scp != a_fp16.as_slice() {
            eprintln!("  FAIL minion {m} StoreFromScp: scratchpad line mismatch");
            eprintln!("    got:  {:?}", &scp[..8]);
            eprintln!("    want: {:?}", &a_fp16[..8]);
            fails += 1;
        }

        // --- Subtest 4: TensorLoadL2Scp ---
        // Row r of the read-back must equal source line r * n_minions + m.
        for row in 0..L2_ROWS {
            let got_offset = base + L2_OUT_OFFSET + row * CACHE_LINE;
            let got = &host_out[got_offset..got_offset + CACHE_LINE];
            let want_offset = (row * n_minions + m) * CACHE_LINE;
            let want = &l2_source[want_offset..want_offset + CACHE_LINE];
            if got != want {
                let word = |bytes: &[u8]| u64::from_le_bytes(bytes[..8].try_into().unwrap());
                eprintln!(
                    "  FAIL minion {m} TensorLoadL2Scp row {row}: first word {:#018x}, want {:#018x}",
                    word(got),
                    word(want)
                );
                fails += 1;
            }
        }

        // --- Subtest 5: TensorLoadInterleave16 + FMA16A32 ---
        // C[j] = 2.0 * j + 3.0 * (2j + 1) = 8j + 3, exact in f32.
        let base5 = base + INTERLEAVE16_OUT_OFFSET;
        let c_interleave: [f32; 16] = std::array::from_fn(|j| {
            f32::from_le_bytes(
                host_out[base5 + j * 4..base5 + j * 4 + 4]
                    .try_into()
                    .unwrap(),
            )
        });
        let want_interleave: [f32; 16] = std::array::from_fn(|j| (8 * j + 3) as f32);
        if c_interleave != want_interleave {
            eprintln!(
                "  FAIL minion {m} TensorLoadInterleave16: got {c_interleave:?}, \
                 want {want_interleave:?}"
            );
            fails += 1;
        }
    }

    if fails == 0 {
        println!(
            "tensor_ext_test PASSED ({checked} Minions x 6 subtests: \
             FMA16A32, IMA8A32, StoreFromScp, LoadL2Scp, LoadInterleave16, tensor_error)"
        );
        Ok(())
    } else {
        Err(et_soc1::Error::Protocol(format!(
            "{fails} failure(s) in tensor_ext_test across {checked} Minions"
        )))
    }
}

#[cfg(feature = "emu")]
fn open_device() -> et_soc1::Result<Device<et_soc1::FfiTransport>> {
    let sdk_prefix = std::env::var("ET_SDK_PREFIX").unwrap_or_else(|_| "/opt/et".to_string());
    let run_dir = std::env::current_dir()
        .map_err(|e| et_soc1::Error::io("current_dir", e))?
        .join("sysemu-run");
    std::fs::create_dir_all(&run_dir).map_err(|e| et_soc1::Error::io("create run dir", e))?;
    eprintln!("Booting software emulator (this can take a while)...");
    Device::open_emulator(&sdk_prefix, &run_dir)
}

#[cfg(not(feature = "emu"))]
fn open_device() -> et_soc1::Result<Device> {
    Device::open(0)
}
