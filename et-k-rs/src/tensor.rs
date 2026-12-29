//! Tensor-extension intrinsics for the ET-SoC-1 Minion core.
//!
//! All tensor instructions on the ET-SoC-1 are encoded as standard RISC-V
//! `csrrw xd, <csr>, xs` writes (see PRM Chapter 9). No custom opcode or
//! target-feature extension is required, because the
//! operand registers are ordinary integer GPRs (the source value `xs` is an
//! integer register; the FP register file is accessed implicitly by the
//! tensor co-processor hardware, not by the instruction encoding).
//!
//! # Concurrency model
//!
//! The tensor co-processor operates independently of the RISC-V hart's
//! integer pipeline. Issuing a tensor instruction initiates an asynchronous
//! operation; the hart must call [`tensor_wait`] with the appropriate
//! [`TensorEvent`] before reading results or reusing the scratchpad. The
//! ordering guarantees are:
//!
//! - `TensorWait(Load0)` before `tensor_fma32` / `tensor_fma16a32` /
//!   `tensor_ima8a32`: scratchpad A (and B when TENB=0) is populated.
//! - `TensorWait(Fma)` before `tensor_store` / `tensor_store_from_scp`:
//!   the FP register file holds the final C. An IMA8A32 with DST=0 leaves C in
//!   TenC, which no store can read: the last IMA8A32 of a sequence sets DST=1.
//! - `TensorWait(Store)` after `tensor_store` / `tensor_store_from_scp`: the
//!   store has completed. A `fence` alone does not wait for tensor-store
//!   completion (the sgemm kernel loses its final tile without this wait).
//!   Until then no floating-point instruction may write a register that
//!   `tensor_store` reads.
//! - `TensorWait(LoadL2_0)` or `TensorWait(LoadL2_1)` after
//!   [`tensor_load_l2`]: the L2 scratchpad lines are written.
//! - `TensorWait(CacheOp)` after `cache_writeback` / `cache_invalidate` /
//!   `cache_flush`: all L1 cache management operations have completed.
//! - `fence rw, rw` (via [`crate::fence`]) after `TensorWait(Store)`: the
//!   completed stores are ordered before subsequent accesses and before the
//!   kernel returns.
//!
//! # Scratchpad layout
//!
//! Each Minion has a private 48-line L1 scratchpad (3 072 bytes). Only the
//! primary hart of the Minion (hart 0, i.e. `mhartid & 1 == 0`) should issue
//! tensor load/store/FMA instructions; the companion hart (hart 1) must not
//! touch the same scratchpad lines concurrently.

use core::arch::asm;

// The pure xs builders and the event and reduction enums live in the ungated
// `tensor_encoding` module, so that their unit tests run on the host. They are
// re-exported here so that kernels name every tensor item through this module.
pub use crate::tensor_encoding::{
    ReduceFunct, TensorEvent, fma16a32_xs, fma32_xs, ima8a32_xs, load_stride_operand,
    tensor_load_b_xs, tensor_load_interleave16_xs, tensor_load_l2_xs, tensor_load_transpose32_xs,
    tensor_load_xs, tensor_recv_xs, tensor_send_xs, tensor_store_from_scp_xs, tensor_store_xs,
};

// ---------------------------------------------------------------------------
// CSR addresses (PRM Chapter 9, Table 9-1)
// ---------------------------------------------------------------------------

/// TensorFMA CSR (`tensor_fma`): selects the FMA variant via xs bits 3:1.
/// (PRM Table 9-7: TensorFMA32 = 3:1 000, TensorFMA16A32 = 001, ...)
pub const CSR_TENSOR_FMA: u16 = 0x801;

/// TensorWait CSR (`tensor_wait`): stalls the hart until the requested event.
pub const CSR_TENSOR_WAIT: u16 = 0x830;
/// TensorError CSR (`tensor_error`): latched error flags from the co-processor.
/// (PRM Table 9-1: 0x808, not 0x831)
pub const CSR_TENSOR_ERROR: u16 = 0x808;
/// TensorMask CSR (`tensor_mask`): per-row enable bits for the A tile.
/// (PRM Table 9-1: 0x805, not 0x832)
pub const CSR_TENSOR_MASK: u16 = 0x805;
/// TensorStore CSR (`tensor_store`): store from FP registers (bit 48 = 0) or
/// from the L1 scratchpad (bit 48 = 1 = TensorStoreFromScp) to memory.
/// (PRM Table 9-7: 0x87F, not 0x83E)
pub const CSR_TENSOR_STORE: u16 = 0x87F;
/// TensorLoad / TensorLoadB CSR (`tensor_load`): load from memory to the L1
/// scratchpad (xs bit 52 = 0) or to the TenB register file (bit 52 = 1).
pub const CSR_TENSOR_LOAD: u16 = 0x83F;
/// TensorLoadL2Scp CSR (`tensor_load_l2`): copies rows from memory, bypassing
/// the L1 data cache and the L2 cache, into the L2 scratchpad slice of the
/// issuing hart's shire. (PRM Section 9.3.2)
pub const CSR_TENSOR_LOAD_L2: u16 = 0x85F;
/// TensorReduce CSR (`tensor_reduce`): hart-to-hart register-file exchange.
/// xs bits 1:0 select the variant: TensorSend=00, TensorRecv=01,
/// TensorBroadcast=10, TensorReduce=11. (PRM Table 9-7: 0x800)
pub const CSR_TENSOR_REDUCE: u16 = 0x800;

// ---------------------------------------------------------------------------
// TensorError (PRM Table 9-6)
// ---------------------------------------------------------------------------

/// Tensor co-processor error status, returned by [`check_tensor_error`].
///
/// The raw value is the 64-bit content of the `tensor_error` CSR (0x808).
/// The bits accrue: each remains set until [`clear_tensor_error`]. According to
/// PRM Table 9-6 they are:
///
/// | Bit | Error |
/// |-----|-------|
/// | 1   | Illegal CMD or TENB field of a tensor load. |
/// | 3   | Fast credit counter overflow. |
/// | 4   | Tensor instruction issued whilst the L1 scratchpad is disabled. |
/// | 5   | A cache line could not be locked. |
/// | 6   | Illegal pairing of TensorLoadB and a tensor multiplication. |
/// | 7   | Memory exception (page or access fault) of a tensor or cache operation. |
/// | 8   | Illegal SIZE or COOP field of a tensor store. |
/// | 9   | Illegal target, source or function of a tensor reduction. |
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorError(u64);

impl TensorError {
    /// Returns the raw CSR value as read from `tensor_error` (CSR 0x808).
    #[inline]
    pub fn raw(self) -> u64 {
        self.0
    }
}

// ---------------------------------------------------------------------------
// Public intrinsic functions
// ---------------------------------------------------------------------------

/// Stall the hart until the specified tensor co-processor event fires.
///
/// This must be called between dependent tensor operations to enforce ordering:
/// the co-processor and the hart pipeline are otherwise decoupled.
#[inline(always)]
pub fn tensor_wait(event: TensorEvent) {
    let xs: u64 = event as u64;
    // SAFETY: csrrw to a U-mode-accessible tensor CSR. The wait is an ordering
    // point for asynchronous co-processor memory traffic (TensorLoad reads,
    // TensorStore writes) and FP register writes (FMA, TensorRecv), so it is
    // declared neither `nomem` nor FP-preserving: the compiler must not move
    // memory accesses across it or keep values in FP registers through it.
    unsafe {
        fp_asm!(
            concat!("csrrw x0, ", stringify!(0x830), ", {xs}"),
            xs = in(reg) xs,
            options(nostack, preserves_flags),
        );
    }
}

/// Read the tensor co-processor error status register.
///
/// Returns 0 when no error has been recorded since the register was last
/// cleared. The bits are listed at [`TensorError`]. The hardware never clears
/// them (PRM Section 9.2.5), and an error of an earlier operation, or of an
/// earlier kernel on the same hart, may therefore remain. To attribute an
/// error to one operation, call [`clear_tensor_error`] before issuing it, and
/// this function after the matching `tensor_wait`. Prefer
/// [`check_tensor_error`] to obtain a typed result.
#[must_use = "tensor_error() returns the co-processor fault status; \
              a non-zero value indicates a hardware error that must be handled"]
#[inline(always)]
pub fn tensor_error() -> u64 {
    let v: u64;
    // SAFETY: csrrs with rs1 = x0 reads without side effect.
    unsafe {
        asm!(
            concat!("csrrs {v}, ", stringify!(0x808), ", x0"),
            v = out(reg) v,
            options(nomem, nostack, preserves_flags),
        );
    }
    v
}

/// Clear the tensor co-processor error register.
///
/// Errors accrue until cleared by software. Operations in flight may record an
/// error after the clear, so [`tensor_wait`] for them must come first.
#[inline(always)]
pub fn clear_tensor_error() {
    // SAFETY: csrrw to a U-mode-accessible CSR that holds status flags only.
    unsafe {
        asm!(
            concat!("csrrw x0, ", stringify!(0x808), ", x0"),
            options(nomem, nostack, preserves_flags),
        );
    }
}

/// Check the tensor co-processor error register and return a typed result.
///
/// Returns `Ok(())` when no fault has been latched. Returns `Err(TensorError)`
/// containing the raw CSR value otherwise. Call after `tensor_wait`. The fault
/// is that of the preceding operation only if [`clear_tensor_error`] was
/// called before it, since the register is otherwise never cleared.
///
/// # Example
/// ```no_run
/// # use et_kernel::tensor::{
/// #     TensorEvent, check_tensor_error, clear_tensor_error, tensor_wait,
/// # };
/// # unsafe {
/// clear_tensor_error();
/// // Issue the tensor operation, then:
/// tensor_wait(TensorEvent::Fma);
/// check_tensor_error().expect("TensorFMA fault");
/// # }
/// ```
#[inline(always)]
pub fn check_tensor_error() -> Result<(), TensorError> {
    let v = tensor_error();
    if v == 0 { Ok(()) } else { Err(TensorError(v)) }
}

/// Initiate an asynchronous TensorLoadL2Scp from memory into the shire L2
/// scratchpad.
///
/// Copies `rows + 1` consecutive 64-byte rows, bypassing the L1 data cache and
/// the L2 cache, into lines `start..=start + rows` of the L2 scratchpad slice
/// of the shire containing the issuing hart (PRM Section 9.3.2, "Tensor load
/// from memory to L2 scratchpad"). The instruction is not a cache prefetch:
/// it overwrites the scratchpad lines, and a later [`tensor_load`] from `addr`
/// is not served from them.
///
/// The xs layout differs from [`tensor_load`]: bit 63 is MSK (0 here), bits
/// 62:48 hold line-index bits 16:2, bits 47:6 the address, bits 5:4 line-index
/// bits 1:0, and bits 3:0 the row count minus one.
///
/// # Parameters
/// - `addr`: 64-byte aligned virtual address of the first row in memory.
/// - `start`: L2 scratchpad line index of the first row (17 bits; higher bits
///   are discarded).
/// - `rows`: rows to load minus one (0..=15).
/// - `id`: selects the wait event (false = `LoadL2_0`, true = `LoadL2_1`).
/// - `stride`: row stride in bytes (64-byte aligned); placed in x31.
///
/// Call `tensor_wait(TensorEvent::LoadL2_0)` (or `LoadL2_1` if `id = true`)
/// before reading the scratchpad lines. Do not use `CacheOp` (event 6):
/// TensorLoadL2Scp signals events 2/3 (PRM Table 9-2).
///
/// Verified on hardware by subtest 4 of the `tensor-ext-test` kernel.
///
/// # Safety
/// `addr` must be aligned and within device memory, and lines
/// `start..=start + rows` must lie within the scratchpad slice and hold no
/// data still required by this or any other hart of the shire.
#[inline(always)]
pub unsafe fn tensor_load_l2(addr: usize, start: u32, rows: u8, id: bool, stride: u64) {
    debug_assert!(
        addr.is_multiple_of(64),
        "tensor_load_l2: addr must be 64-byte aligned"
    );
    debug_assert!(start < 1 << 17, "tensor_load_l2: start exceeds 17 bits");
    let xs = tensor_load_l2_xs(addr, start, rows);
    unsafe {
        asm!(
            "mv t6, {stride}",
            concat!("csrrw x0, ", stringify!(0x85F), ", {xs}"),
            stride = in(reg) load_stride_operand(stride, id),
            xs     = in(reg) xs,
            out("x31") _,
            options(nostack),
        );
    }
}

/// Write the per-row enable mask for the next TensorFMA.
///
/// Bit `i` in `mask` enables row `i` of the A tile. Setting bit `i = 0`
/// suppresses the update to C row `i` (useful for partial M tiles when the
/// mask register is more convenient than setting AROWS). For most uses,
/// leave the mask at its reset value of all-ones and control the tile size
/// via the AROWS field in [`tensor_fma32`].
#[inline(always)]
pub fn set_tensor_mask(mask: u16) {
    let xs: u64 = mask as u64;
    unsafe {
        asm!(
            concat!("csrrw x0, ", stringify!(0x805), ", {xs}"),
            xs = in(reg) xs,
            options(nomem, nostack, preserves_flags),
        );
    }
}

/// Initiate an asynchronous TensorLoad from memory into the L1 scratchpad.
///
/// Loads `rows + 1` consecutive rows of 64 bytes each from memory into
/// L1 scratchpad lines `start` through `start + rows`. Row `i` is read from
/// address `addr + i * stride`. The operation is asynchronous: call
/// `tensor_wait(TensorEvent::Load0)` (or `Load1` if `id = true`) before
/// reading the scratchpad in a subsequent [`tensor_fma32`].
///
/// # Parameters
/// - `addr`: 64-byte aligned virtual address of the first row in memory.
/// - `start`: L1 scratchpad starting line index (0..=47).
/// - `rows`: number of rows to load minus one (ROWS field, 0..=15).
///   Loads `rows + 1` cache lines.
/// - `id`: selects the TensorWait event (false = `Load0`, true = `Load1`).
/// - `stride`: row stride in bytes (64-byte aligned); placed in x31 by this
///   function immediately before the CSRRW instruction.
///
/// # Safety
/// - `addr` must be 64-byte aligned and point to `(rows + 1) * stride` valid,
///   readable bytes of device memory.
/// - Must be called from the primary hart of the Minion (mhartid & 1 == 0).
#[inline(always)]
pub unsafe fn tensor_load(addr: usize, start: u8, rows: u8, id: bool, stride: u64) {
    debug_assert!(
        addr.is_multiple_of(64),
        "tensor_load: addr must be 64-byte aligned"
    );
    let xs = tensor_load_xs(addr, start, rows);
    // x31 (t6) carries the row stride; the hardware reads it implicitly.
    unsafe {
        asm!(
            "mv t6, {stride}",
            concat!("csrrw x0, ", stringify!(0x83F), ", {xs}"),
            stride = in(reg) load_stride_operand(stride, id),
            xs     = in(reg) xs,
            out("x31") _,
            options(nostack),
        );
    }
}

/// Initiate an asynchronous TensorLoadInterleave16 from memory into the L1 scratchpad.
///
/// Loads `2 * rows + 2` rows of 32 bytes (16 fp16 elements) and interleaves
/// consecutive row pairs, so that each pair occupies one 64-byte scratchpad
/// line in the layout of the B matrix of [`tensor_fma16a32`] (PRM,
/// "Tensor load from memory, interleaved for TensorFMA16A32"). The result is
/// written to lines `start..=start + rows` and is consumed with `tenb = false`
/// and `bstart = start`. This avoids a host-side pre-packing pass when B is
/// plain row-major fp16 in DRAM.
///
/// The distinction from [`tensor_load_b`]: TensorLoadInterleave16 writes to
/// the L1 scratchpad (bit 52 = 0). The TenB register-file path has no
/// hardware interleave mode; B loaded there must be pre-packed host-side.
///
/// # Parameters
/// - `addr`: 32-byte aligned virtual address of the first row in memory
///   (the ADDR field holds bits 47:5).
/// - `start`: L1 scratchpad starting line index (0..=47).
/// - `rows`: number of scratchpad lines to write minus one (ROWS field,
///   0..=15); `2 * rows + 2` memory rows are read.
/// - `id`: selects the TensorWait event (false = `Load0`, true = `Load1`).
/// - `stride`: distance in bytes between consecutive 32-byte memory rows
///   (64-byte aligned, since x31 holds stride bits 47:6).
///
/// Verified on hardware by subtest 5 of the `tensor-ext-test` kernel.
///
/// # Safety
/// Same constraints as [`tensor_load`], except that `addr` need only be
/// 32-byte aligned.
#[inline(always)]
pub unsafe fn tensor_load_interleave16(addr: usize, start: u8, rows: u8, id: bool, stride: u64) {
    debug_assert!(
        addr.is_multiple_of(32),
        "tensor_load_interleave16: addr must be 32-byte aligned"
    );
    let xs = tensor_load_interleave16_xs(addr, start, rows);
    unsafe {
        asm!(
            "mv t6, {stride}",
            concat!("csrrw x0, ", stringify!(0x83F), ", {xs}"),
            stride = in(reg) load_stride_operand(stride, id),
            xs     = in(reg) xs,
            out("x31") _,
            options(nostack),
        );
    }
}

/// Initiate an asynchronous TensorLoadTranspose32 from memory into the L1
/// scratchpad.
///
/// Reads 16 memory rows of `4 * rows + 4` bytes (that is, `rows + 1` f32
/// elements each), row `r` from `addr + r * stride`, and writes their
/// transpose to scratchpad lines `start..=start + rows`: element `c` of line
/// `start + j` is element `j` of memory row `c` (PRM, "Tensor load from memory
/// and transpose"). With `rows = 15` a 16 x 16 f32 block is transposed
/// whole. Like every TensorLoad, it reads memory bypassing the L1 data cache.
///
/// The transposed lines serve as the A operand of [`tensor_fma32`]
/// (`astart = start`) or as its B operand (`tenb = false`, `bstart = start`),
/// which avoids a transposition pass in memory when an operand is stored in
/// the opposite orientation.
///
/// # Parameters
/// - `addr`: 64-byte aligned virtual address of the first memory row.
/// - `start`: L1 scratchpad starting line index (0..=47).
/// - `rows`: number of scratchpad lines to write minus one (ROWS field,
///   0..=15).
/// - `id`: selects the TensorWait event (false = `Load0`, true = `Load1`).
/// - `stride`: distance in bytes between memory rows (64-byte aligned);
///   placed in x31.
///
/// Not verified in isolation; exercised on hardware by the `attention-rs`
/// kernel when `AttentionArgs::v_layout` is `ATTENTION_V_ROW_MAJOR`.
///
/// # Safety
/// Same constraints as [`tensor_load`]; 16 rows of `stride` bytes are read.
#[inline(always)]
pub unsafe fn tensor_load_transpose32(addr: usize, start: u8, rows: u8, id: bool, stride: u64) {
    debug_assert!(
        addr.is_multiple_of(64),
        "tensor_load_transpose32: addr must be 64-byte aligned"
    );
    let xs = tensor_load_transpose32_xs(addr, start, rows);
    unsafe {
        asm!(
            "mv t6, {stride}",
            concat!("csrrw x0, ", stringify!(0x83F), ", {xs}"),
            stride = in(reg) load_stride_operand(stride, id),
            xs     = in(reg) xs,
            out("x31") _,
            options(nostack),
        );
    }
}

/// Initiate an asynchronous TensorLoadB from memory into the TenB register file.
///
/// Loads `rows + 1` consecutive rows of 64 bytes each from memory into the
/// dedicated TenB buffer. This forward-pairs with the next [`tensor_fma32`]
/// call that uses `tenb = true`; the FMA waits internally for the load to
/// complete, so no explicit `tensor_wait` is needed between LoadB and FMA.
///
/// # Parameters
/// - `addr`: 64-byte aligned virtual address of the first B row in memory.
/// - `rows`: B rows to load minus one (ACOLS of the subsequent FMA, 0..=15).
/// - `coop`: set for cooperative multi-hart loading (advanced; leave false).
/// - `stride`: row stride of B in bytes (64-byte aligned); placed in x31.
/// - `id`: load event identifier placed in bit 0 of x31 (false = `Load0`,
///   true = `Load1`). Use `Load1` when a `tensor_load` with `id: false` is
///   also in flight, so that `tensor_wait(Load0)` waits only for the A tile
///   and not for the B DMA (which forward-pairs with the FMA anyway).
///
/// # Note: TenB path has no hardware interleave variant
///
/// The TenB register-file path (xs bit 52 = 1) does not support hardware
/// interleaving of consecutive fp16 rows. B must be pre-packed host-side into
/// the 2-row-interleaved layout that FMA16A32 expects before upload.
/// [`tensor_load_interleave16`] (xs bits 61:59 = 010, xs bit 52 = 0)
/// interleaves from plain row-major fp16 in DRAM into the L1 scratchpad, but
/// it targets the scratchpad path only, not the TenB register file; there is
/// no interleave variant for the TenB path.
///
/// # Safety
/// Same alignment and primary-hart constraints as [`tensor_load`].
#[inline(always)]
pub unsafe fn tensor_load_b(addr: usize, rows: u8, coop: bool, stride: u64, id: bool) {
    debug_assert!(
        addr.is_multiple_of(64),
        "tensor_load_b: addr must be 64-byte aligned"
    );
    // x31 bit 0 = ID (identical mechanism to TensorLoad; PRM Chapter 9).
    let xs = tensor_load_b_xs(addr, rows, coop);
    unsafe {
        asm!(
            "mv t6, {stride}",
            concat!("csrrw x0, ", stringify!(0x83F), ", {xs}"),
            stride = in(reg) load_stride_operand(stride, id),
            xs     = in(reg) xs,
            out("x31") _,
            options(nostack),
        );
    }
}

/// Initiate an asynchronous TensorFMA32.
///
/// Issues `csrrw x0, 0x801, xs` where `xs` is built by [`fma32_xs`]. The
/// operation is asynchronous: call `tensor_wait(TensorEvent::Fma)` before
/// reading the FP register file or issuing a subsequent [`tensor_store`].
///
/// # Safety
/// - The L1 scratchpad must be fully populated (TensorLoad with subsequent
///   `tensor_wait(Load0)`) before this call when `tenb = false`, or
///   equivalently [`tensor_load_b`] must have been issued before this call
///   for the TenB path.
/// - Must be called from the primary hart of the Minion.
/// - No floating-point code may run between this call and the matching
///   `tensor_wait(TensorEvent::Fma)`: the co-processor writes the FP register
///   file asynchronously and would corrupt any value the compiler kept there.
#[inline(always)]
pub unsafe fn tensor_fma32(xs: u64) {
    unsafe {
        fp_asm!(
            concat!("csrrw x0, ", stringify!(0x801), ", {xs}"),
            xs = in(reg) xs,
            options(nostack),
        );
    }
}

/// Initiate an asynchronous TensorFMA16A32.
///
/// Issues `csrrw x0, 0x801, xs` where `xs` is built by [`fma16a32_xs`].
/// The hardware selects the FMA16A32 path via bits 3:1 = `001` in xs.
/// Call `tensor_wait(TensorEvent::Fma)` before reading results.
///
/// # Safety
/// Same constraints as [`tensor_fma32`].
/// - No floating-point code may run between this call and the matching
///   `tensor_wait(TensorEvent::Fma)`: the co-processor writes the FP register
///   file asynchronously and would corrupt any value the compiler kept there.
#[inline(always)]
pub unsafe fn tensor_fma16a32(xs: u64) {
    unsafe {
        fp_asm!(
            concat!("csrrw x0, ", stringify!(0x801), ", {xs}"),
            xs = in(reg) xs,
            options(nostack),
        );
    }
}

/// Initiate an asynchronous TensorIMA8A32.
///
/// Issues `csrrw x0, 0x801, xs` where `xs` is built by [`ima8a32_xs`].
/// The hardware selects the integer-GEMM path via bits 3:1 = `011` in xs.
///
/// Unlike the floating-point variants, the operation accumulates in the TenC
/// register file: with `mul_only = false` the products are added to TenC, not
/// to the FP registers, and TenC is overwritten by intermediate results. The
/// last operation of a sequence sets `dst_fp`, which writes the sums to the FP
/// registers; call `tensor_wait(TensorEvent::Fma)` before reading them there.
///
/// # Safety
/// Same constraints as [`tensor_fma32`], with the TenB path selected by
/// `b_in_mem` of [`ima8a32_xs`].
/// - No floating-point code may run between this call and the matching
///   `tensor_wait(TensorEvent::Fma)`: with `dst_fp` the co-processor writes the
///   FP register file asynchronously and would corrupt any value the compiler
///   kept there.
#[inline(always)]
pub unsafe fn tensor_ima8a32(xs: u64) {
    unsafe {
        fp_asm!(
            concat!("csrrw x0, ", stringify!(0x801), ", {xs}"),
            xs = in(reg) xs,
            options(nostack),
        );
    }
}

/// Initiate an asynchronous TensorStoreFromScp to memory from the L1 scratchpad.
///
/// Stores `rows + 1` 64-byte scratchpad lines to memory, bypassing the L1 data
/// cache and L2 cache. Consecutive scratchpad lines are spaced `step` lines apart
/// (so `step = 1` stores consecutive lines); consecutive destination rows are
/// spaced `stride` bytes apart.
///
/// # Parameters
/// - `addr`:   64-byte aligned virtual address of the first destination row.
/// - `rows`:   Number of rows to store minus one (ROWS, 0..=15).
/// - `start`:  Starting L1 scratchpad cache line (0..=47).
/// - `step`:   Scratchpad line stride (1..=4); encoded as STEP = step - 1.
/// - `stride`: Destination row stride in bytes; placed in x31. Low 6 bits are
///   ignored by the hardware (rows are 64-byte aligned in memory).
///
/// # Safety
/// - `addr` must be 64-byte aligned and point to `(rows + 1) * stride` bytes of
///   writable device memory.
/// - Must be called from the primary hart of the Minion.
#[inline(always)]
pub unsafe fn tensor_store_from_scp(addr: usize, rows: u8, start: u8, step: u8, stride: u64) {
    debug_assert!(
        (1..=4).contains(&step),
        "tensor_store_from_scp: step must be in 1..=4"
    );
    debug_assert!(
        addr.is_multiple_of(64),
        "tensor_store_from_scp: addr must be 64-byte aligned"
    );
    // x31 carries the destination row stride; low 6 bits are ignored by hardware.
    let xs = tensor_store_from_scp_xs(addr, rows, start, step);
    unsafe {
        asm!(
            "mv t6, {stride}",
            concat!("csrrw x0, ", stringify!(0x87F), ", {xs}"),
            stride = in(reg) stride,
            xs     = in(reg) xs,
            out("x31") _,
            options(nostack),
        );
    }
}

/// Initiate an asynchronous TensorSend.
///
/// Pushes `count` consecutive FP registers starting at `freg` from this hart
/// to hart 0 of the Minion identified by `target`. The partner hart must issue
/// a matching [`tensor_recv`]. This is the low-level primitive for hart-to-hart
/// reduction without software memory traffic.
///
/// # Parameters
/// - `freg`:   Starting FP register index (0..=31).
/// - `count`:  Number of FP registers to send (COUNT field, 0..=127).
/// - `target`: Destination Minion ID (TARGET field, bits 15:3 of xs).
///
/// # Safety
/// - The partner hart must call [`tensor_recv`] with the matching `source` and
///   `count` before the send retires.
/// - Must be called from the primary hart of the Minion.
#[inline(always)]
pub unsafe fn tensor_send(freg: u8, count: u8, target: u16) {
    let xs = tensor_send_xs(freg, count, target);
    unsafe {
        asm!(
            concat!("csrrw x0, ", stringify!(0x800), ", {xs}"),
            xs = in(reg) xs,
            options(nostack),
        );
    }
}

/// Initiate an asynchronous TensorRecv.
///
/// Receives `count` FP registers from the Minion identified by `source` and
/// combines them with the local FP registers starting at `freg` using the
/// operation specified by `funct`. This is the matching receive primitive for
/// [`tensor_send`].
///
/// # Parameters
/// - `freg`:   Starting local FP register index (0..=31).
/// - `funct`:  Combination operation applied to received and local values.
/// - `count`:  Number of FP registers to receive (0..=127); must match the
///   sender's `count`.
/// - `source`: Source Minion ID (SOURCE field, bits 15:3 of xs).
///
/// # Safety
/// - The partner hart must have called [`tensor_send`] before this retires.
/// - Must be called from the primary hart of the Minion.
#[inline(always)]
pub unsafe fn tensor_recv(freg: u8, funct: ReduceFunct, count: u8, source: u16) {
    let xs = tensor_recv_xs(freg, funct, count, source);
    unsafe {
        fp_asm!(
            concat!("csrrw x0, ", stringify!(0x800), ", {xs}"),
            xs = in(reg) xs,
            options(nostack),
        );
    }
}

/// Initiate an asynchronous TensorStore from the FP register file to memory.
///
/// Stores `arows + 1` rows of 64 bytes each (16 f32 per row, occupying two
/// consecutive 256-bit FP registers) to memory. Row `i` is stored to
/// address `addr + i * stride`, reading from FP registers `f[2i]` and `f[2i+1]`.
/// The operation is asynchronous: call
/// [`tensor_wait`]`(`[`TensorEvent::Store`]`)` and then [`crate::fence`] before
/// the stored data is read or the kernel returns.
///
/// # Parameters
/// - `addr`:  64-byte aligned virtual address of the first C row in memory.
/// - `arows`: number of C rows to store minus one (ROWS field, 0..=15).
/// - `stride`: row stride of C in bytes (64-byte aligned); placed in x31.
///
/// # Safety
/// - `addr` must be 64-byte aligned and point to `(arows + 1) * stride` bytes
///   of writable device memory.
/// - `tensor_wait(TensorEvent::Fma)` must have been called first.
/// - Must be called from the primary hart of the Minion.
/// - No floating-point code may run between this call and the matching
///   `tensor_wait(TensorEvent::Store)`: the co-processor reads the FP register
///   file asynchronously and would store any value written there meanwhile.
#[inline(always)]
pub unsafe fn tensor_store(addr: usize, arows: u8, stride: u64) {
    debug_assert!(
        addr.is_multiple_of(64),
        "tensor_store: addr must be 64-byte aligned"
    );
    let xs = tensor_store_xs(addr, arows);
    // x31 carries the C row stride; TensorStore uses bits [47:4] of x31.
    unsafe {
        asm!(
            "mv t6, {stride}",
            concat!("csrrw x0, ", stringify!(0x87F), ", {xs}"),
            stride = in(reg) stride,
            xs     = in(reg) xs,
            out("x31") _,
            options(nostack),
        );
    }
}
