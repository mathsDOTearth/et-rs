//! Tensor extension instruction test kernel.
//!
//! Each primary Minion hart runs six subtests in sequence:
//!
//! 1. **TensorFMA16A32** (CSR 0x801, bits 3:1 = 001): fp16 GEMM.
//!    A = `[2.0_f16, 3.0_f16]`, B interleaved: `[1.0, 1.0, ...]`.
//!    Expected `C[0] = 5.0_f32`; `C[1..3] = 0.0`.
//!
//! 2. **TensorIMA8A32** (CSR 0x801, bits 3:1 = 011): int8 GEMM.
//!    A = `[1, 1, 1, 1]` (int8), B col 0 = `[1, 1, 1, 1]`, cols 1..3 = 0.
//!    Expected `C[0] = 4` (int32); `C[1..3] = 0`. Result stored via FP register
//!    file (DST = 1) and read back as int32 bit patterns.
//!
//! 3. **TensorStoreFromScp** (CSR 0x87F, bit 48 = 1): passthrough.
//!    Writes scratchpad line 0 (populated in subtest 1 with the fp16 A data)
//!    directly to memory. Host verifies the 64 bytes match the input.
//!
//! 4. **TensorLoadL2Scp** (CSR 0x85F): copies this Minion's three source rows
//!    (row stride `n_shires * 32 * 64` bytes) into three lines of the shire L2
//!    scratchpad near its top, at a starting line index that differs per
//!    Minion and covers all four values of index bits 1:0. The lines are read
//!    back with ordinary loads at `scp_shire_base(shire) + 64 * line`, which
//!    also checks the line-to-address mapping, and written to the output with
//!    ordinary stores and an L1 writeback. The host varies the source data on
//!    every launch, so data left in the scratchpad or in L1 by an earlier
//!    launch does not pass.
//!
//! 5. **TensorLoadInterleave16** (CSR 0x83F, bits 61:59 = 010): loads two
//!    plain row-major fp16 rows of 16 elements from an address that is 32-byte
//!    but not 64-byte aligned (row stride 64 bytes) into one scratchpad line
//!    in the FMA16A32 B layout, then runs TensorFMA16A32 with `tenb = false`,
//!    BCOLS = 3 (16 output columns) and A = `[2.0, 3.0]`. Expected
//!    `C[j] = 2.0 * B[0][j] + 3.0 * B[1][j]`. The host fills the 32 bytes
//!    below each row with a different value, so a load that ignores address
//!    bit 5 gives a wrong result.
//!
//! 6. **tensor_error** (CSR 0x808): subtests 1 to 5 must leave the register
//!    clear. A TensorIMA8A32 that names the TenB register file without a paired
//!    TensorLoadB is then issued, which must set bit 6 alone, and
//!    `clear_tensor_error` must clear it. A deviation fails the launch with one
//!    of the codes `ERROR_FROM_SUBTESTS` to `ERROR_NOT_CLEARED`.
//!
//! Subtests 1 to 3 use the smallest non-trivial GEMM tile: AROWS=0 (1 row),
//! ACOLS=0 (1 K-group), BCOLS=0 (4 output columns).
//!
//! # Output layout (per Minion, stride `TENSOR_EXT_TEST_OUT_STRIDE` = 448 bytes)
//! - bytes `[0..64)`:   FMA16A32 result  (4 x f32).
//! - bytes `[64..128)`:  IMA8A32 result   (4 x i32 as f32 bit patterns).
//! - bytes `[128..192)`: StoreFromScp passthrough (64 bytes from scratchpad line 0).
//! - bytes `[192..384)`: TensorLoadL2Scp read-back (three lines).
//! - bytes `[384..448)`: TensorLoadInterleave16 + FMA16A32 result (16 x f32).
//!
//! # Usage
//! Build with `--target riscv64imac-unknown-none-elf --release`, then run the
//! host-side `tensor_ext_test` example with the resulting ELF.

#![no_std]
#![no_main]

use core::ptr::{read_volatile, write_volatile};

use et_abi::{
    CACHE_LINE, DeviceArgs, MINIONS_PER_SHIRE, TENSOR_EXT_TEST_L2_ROWS, TENSOR_EXT_TEST_OUT_STRIDE,
    TensorExtTestArgs,
};
use et_kernel::{
    cache::cache_writeback,
    fence, hart_id, kernel_entry, scp_shire_base, shire_id,
    tensor::{
        TensorEvent, clear_tensor_error, fma16a32_xs, ima8a32_xs, tensor_error, tensor_fma16a32,
        tensor_ima8a32, tensor_load, tensor_load_b, tensor_load_interleave16, tensor_load_l2,
        tensor_store, tensor_store_from_scp, tensor_wait,
    },
};

kernel_entry!();

/// Bytes of output per Minion (see the module documentation for the layout).
const OUT_STRIDE: usize = TENSOR_EXT_TEST_OUT_STRIDE;

/// Lines in the L2 scratchpad slice of one shire (2.5 MB of 64-byte lines,
/// `ETSOC_SCP_GET_SHIRE_SIZE` in the SDK `layout.h`).
const L2_SCP_LINES: u32 = 0x28_0000 / CACHE_LINE as u32;

/// First L2 scratchpad line of the TensorLoadL2Scp subtest. The 32 Minions of
/// a shire occupy the top `32 * TENSOR_EXT_TEST_L2_ROWS` lines of the slice,
/// away from the low region the firmware reserves on the master shire.
const L2_TEST_FIRST_LINE: u32 = L2_SCP_LINES - MINIONS_PER_SHIRE * TENSOR_EXT_TEST_L2_ROWS as u32;

/// Byte offset in the output cell of the TensorLoadL2Scp read-back.
const L2_OUT_OFFSET: usize = 3 * CACHE_LINE;
/// Byte offset in the output cell of the TensorLoadInterleave16 result.
const INTERLEAVE16_OUT_OFFSET: usize = L2_OUT_OFFSET + TENSOR_EXT_TEST_L2_ROWS * CACHE_LINE;

/// Launch status: subtests 1 to 5 recorded a tensor error.
const ERROR_FROM_SUBTESTS: i64 = -1;
/// Launch status: the unpaired TensorIMA8A32 did not set bit 6 alone.
const ERROR_NOT_RECORDED: i64 = -2;
/// Launch status: the recorded error remained after `clear_tensor_error`.
const ERROR_NOT_CLEARED: i64 = -3;

#[unsafe(no_mangle)]
pub extern "C" fn entry_point(args_ptr: usize) -> i64 {
    // SAFETY: firmware staged a valid TensorExtTestArgs at args_ptr.
    let args: &TensorExtTestArgs = unsafe { TensorExtTestArgs::from_ptr(args_ptr as *const u8) };

    // Only the primary hart of each Minion issues tensor instructions.
    let h = hart_id();
    if h & 1 != 0 {
        return 0;
    }

    let shire = shire_id();
    let minion_in_shire = (h & 63) >> 1;
    let my_minion = shire * MINIONS_PER_SHIRE + minion_in_shire;
    let total_minions = args.n_shires as u32 * MINIONS_PER_SHIRE;

    if my_minion >= total_minions {
        return 0;
    }

    let out_base = args.output as usize + my_minion as usize * OUT_STRIDE;
    let placement = Placement {
        shire,
        minion_in_shire,
        minion: my_minion,
        total_minions,
    };

    // SAFETY: all args pointers are 64-byte aligned device memory (b_fp16_rows
    // 32-byte aligned); out_base is within the allocated output buffer,
    // 64-byte aligned.
    clear_tensor_error();
    unsafe { run_tests(args, out_base, &placement) };
    if tensor_error() != 0 {
        return ERROR_FROM_SUBTESTS;
    }
    test_error_register()
}

/// Subtest 6: records an error, reads it and clears it. Returns 0 or the
/// launch status of the first deviation.
fn test_error_register() -> i64 {
    /// Illegal pairing of TensorLoadB and a tensor multiplication.
    const UNPAIRED: u64 = 1 << 6;

    // SAFETY: the operation is not performed for want of a TensorLoadB, and
    // none is outstanding: each earlier one was consumed by its multiplication.
    unsafe {
        tensor_ima8a32(ima8a32_xs(
            0, 0, 0, 0, true, 0, 0, false, false, false, true, false,
        ));
    }
    tensor_wait(TensorEvent::Fma);
    if tensor_error() != UNPAIRED {
        return ERROR_NOT_RECORDED;
    }
    clear_tensor_error();
    if tensor_error() != 0 {
        return ERROR_NOT_CLEARED;
    }
    0
}

/// Position of the issuing Minion, as used to index inputs and outputs.
struct Placement {
    /// Physical shire of the Minion.
    shire: u32,
    /// Minion index within its shire (0..32).
    minion_in_shire: u32,
    /// Global Minion index, `shire * 32 + minion_in_shire`.
    minion: u32,
    /// Minions spanned by the input and output arrays, `n_shires * 32`.
    total_minions: u32,
}

/// Execute the first five tensor extension subtests for one Minion.
///
/// L1 scratchpad layout used:
/// - Line 0:  A fp16 data (from subtest 1; reused by subtest 3).
/// - Line 1:  A int8 data (subtest 2).
/// - Line 2:  A fp16 data (subtest 5).
/// - Line 3:  B fp16 data, interleaved by TensorLoadInterleave16 (subtest 5).
/// - Line 16: B int8 data (subtest 2).
///
/// # Safety
/// All device pointers in `args` must be valid and 64-byte aligned, except
/// `b_fp16_rows`, which must be 32-byte aligned. `out_base` must be 64-byte
/// aligned and point to at least `OUT_STRIDE` writable bytes.
#[inline(always)]
unsafe fn run_tests(args: &TensorExtTestArgs, out_base: usize, placement: &Placement) {
    // -----------------------------------------------------------------------
    // Subtest 1: TensorFMA16A32
    //
    // A (scratchpad line 0): [2.0_f16, 3.0_f16] at bytes 0-3.
    //   fp16 2.0 = 0x4000, fp16 3.0 = 0x4200 (little-endian).
    // B (TenB[0]): interleaved fp16 pairs per output column (PRM Table 9-4).
    //   h[0]=b[0,0]=1.0_f16, h[1]=b[1,0]=1.0_f16, h[2..7]=0.0.
    // Expected C: f[0].e[0]=5.0_f32, f[0].e[1..3]=0.0.
    //   C'[0][j] = A[0][k]*B[k,j] + A[0][k+1]*B[k+1,j] (PRM FMA16A32 pseudocode).
    //   j=0: 2.0*1.0 + 3.0*1.0 = 5.0. j=1..3: 0.0.
    // -----------------------------------------------------------------------
    unsafe {
        // Load A fp16 into scratchpad line 0 (id=Load0).
        tensor_load(args.a_fp16 as usize, 0, 0, false, 64);
        tensor_wait(TensorEvent::Load0);

        // Load B fp16 into TenB register file (id=Load1). Forward-pairs with
        // the TensorFMA16A32 below; the hardware waits internally for TenB.
        // ROWS must equal ACOLS of the FMA (both 0, matching PRM pairing rule).
        tensor_load_b(args.b_fp16 as usize, 0, false, 64, true);

        // TensorFMA16A32: AROWS=0, ACOLS=0, BCOLS=0, TENB=1, mul_only=true.
        tensor_fma16a32(fma16a32_xs(0, 0, 0, 0, true, 0, 0, true, false));
        tensor_wait(TensorEvent::Fma);

        // Store C (64 bytes: f[0] and f[1]) to output section 0.
        tensor_store(out_base, 0, 64);
        tensor_wait(TensorEvent::Store);
    }

    // -----------------------------------------------------------------------
    // Subtest 2: TensorIMA8A32
    //
    // A (scratchpad line 1): [1, 1, 1, 1] at bytes 0-3 (signed int8).
    // B (scratchpad line 16): IMA8A32 interleaved int8 (PRM Table 9-4):
    //   word 0 = [b[0,0]=1, b[1,0]=1, b[2,0]=1, b[3,0]=1] (col 0, K-rows 0-3).
    //   words 1-3 = [0, 0, 0, 0] (cols 1-3).
    // Expected C: f[0].e[0] = 4 (int32), f[0].e[1..3] = 0.
    //   C[0][0] = 1*1+1*1+1*1+1*1 = 4. C[0][1..3] = 0.
    // DST=1 stores int32 result as fp32 bit patterns in f[0]; tensor_store
    // writes those bit patterns directly to memory.
    // -----------------------------------------------------------------------
    unsafe {
        // Load A int8 and B int8 into the scratchpad (both with Load0 id;
        // a single tensor_wait(Load0) drains both).
        tensor_load(args.a_int8 as usize, 1, 0, false, 64);
        tensor_load(args.b_int8 as usize, 16, 0, false, 64);
        tensor_wait(TensorEvent::Load0);

        // TensorIMA8A32: TENB=0 (B from scratchpad BSTART=16), ASTART=1,
        // DST=1 (result to FP register file), UA=0 (signed), UB=0 (signed),
        // mul_only=true (C = A*B, not C += A*B).
        tensor_ima8a32(ima8a32_xs(
            0, 0, 0, 0, false, 16, 1, true, false, false, true, false,
        ));
        tensor_wait(TensorEvent::Fma);

        // Store int32 result (as f32 bit patterns) to output section 1.
        tensor_store(out_base + 64, 0, 64);
        tensor_wait(TensorEvent::Store);
    }

    // -----------------------------------------------------------------------
    // Subtest 3: TensorStoreFromScp
    //
    // Scratchpad line 0 was loaded in subtest 1 and has not been modified
    // since. Write it directly from the L1 scratchpad to output section 2.
    // The host verifies output[128..192] == a_fp16 buffer (64 bytes).
    // -----------------------------------------------------------------------
    unsafe {
        tensor_store_from_scp(out_base + 128, 0, 0, 1, 64);
        tensor_wait(TensorEvent::Store);
    }

    // -----------------------------------------------------------------------
    // Subtest 4: TensorLoadL2Scp
    //
    // Row r of this Minion is the source line at
    //   l2_source + (r * total_minions + minion) * 64,
    // so the row stride is total_minions * 64 bytes. The rows are copied to L2
    // scratchpad lines first_line..first_line + 2 of this shire, read back with
    // ordinary loads and written to output section 3. Successive Minions start
    // three lines apart, so index bits 1:0 of the starting line take all four
    // values across a shire, and the carries exercise index bits 16:2.
    //
    // No cache operation is applied to the scratchpad addresses; the host
    // varies the source data per launch, so a read served from L1 with data
    // of an earlier launch is reported as a mismatch.
    // -----------------------------------------------------------------------
    unsafe {
        let first_line =
            L2_TEST_FIRST_LINE + TENSOR_EXT_TEST_L2_ROWS as u32 * placement.minion_in_shire;
        let row_stride = placement.total_minions as u64 * CACHE_LINE as u64;
        let source = args.l2_source as usize + placement.minion as usize * CACHE_LINE;
        tensor_load_l2(
            source,
            first_line,
            TENSOR_EXT_TEST_L2_ROWS as u8 - 1,
            false,
            row_stride,
        );
        tensor_wait(TensorEvent::LoadL2_0);

        let scratchpad =
            (scp_shire_base(placement.shire) + first_line as usize * CACHE_LINE) as *const u64;
        let destination = (out_base + L2_OUT_OFFSET) as *mut u64;
        let words = TENSOR_EXT_TEST_L2_ROWS * CACHE_LINE / size_of::<u64>();
        for word in 0..words {
            write_volatile(destination.add(word), read_volatile(scratchpad.add(word)));
        }
        // The read-back went through ordinary stores into L1; write it back to
        // DDR so that the host DMA observes it.
        cache_writeback(
            out_base + L2_OUT_OFFSET,
            TENSOR_EXT_TEST_L2_ROWS * CACHE_LINE,
        );
    }

    // -----------------------------------------------------------------------
    // Subtest 5: TensorLoadInterleave16 feeding TensorFMA16A32
    //
    // A (scratchpad line 2): [2.0_f16, 3.0_f16] (the a_fp16 buffer).
    // B: two plain fp16 rows of 16 elements at b_fp16_rows and
    //   b_fp16_rows + 64. TensorLoadInterleave16 (ROWS=0) writes one line with
    //   h[2j] = B[0][j] and h[2j+1] = B[1][j], the FMA16A32 B layout.
    // FMA16A32: AROWS=0, ACOLS=0 (K=2), BCOLS=3 (16 columns), TENB=0,
    //   BSTART=3, ASTART=2. C[j] = 2.0*B[0][j] + 3.0*B[1][j], stored as one
    //   64-byte row (f0 and f1) to output section 4.
    // -----------------------------------------------------------------------
    unsafe {
        tensor_load(args.a_fp16 as usize, 2, 0, false, 64);
        tensor_load_interleave16(args.b_fp16_rows as usize, 3, 0, false, 64);
        tensor_wait(TensorEvent::Load0);

        tensor_fma16a32(fma16a32_xs(3, 0, 0, 0, false, 3, 2, true, false));
        tensor_wait(TensorEvent::Fma);

        tensor_store(out_base + INTERLEAVE16_OUT_OFFSET, 0, 64);
        tensor_wait(TensorEvent::Store);
    }

    // Tensor stores bypass L1 cache and write directly to DRAM; fence()
    // ensures all DRAM writes are visible to the DMA engine on kernel return.
    fence();
}

// ---------------------------------------------------------------------------
// Minimal runtime support
// ---------------------------------------------------------------------------

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {
        unsafe { core::arch::asm!("wfi") };
    }
}
