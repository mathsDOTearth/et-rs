//! Pure bit-packing of the `xs` operands of the ET-SoC-1 tensor instructions.
//!
//! Every tensor instruction is a `csrrw x0, <csr>, xs` whose behaviour is fixed
//! entirely by the 64-bit `xs` value (and, for loads and stores, by the stride
//! in x31). The functions in this module compute `xs` from named fields and
//! contain no inline assembly, so the module compiles on every target and its
//! unit tests run under a host `cargo test`, checking each encoding against
//! the field layout of the PRM. The issuing wrappers in
//! [`tensor`](crate::tensor) (RISC-V only) call these builders and re-export
//! them, so both paths name the same items.
//!
//! Each builder masks every field to its width, so that an out-of-range
//! argument (not caught by the release-build `debug_assert` of the wrapper)
//! is confined to its own field rather than corrupting a neighbouring field
//! or an opcode-selecting bit.

// ---------------------------------------------------------------------------
// Address field masks
// ---------------------------------------------------------------------------

/// `ADDR[47:6]` field of the TensorLoad family, TensorLoadL2Scp and
/// TensorStoreFromScp.
pub const ADDR_FIELD_47_6: u64 = 0x0000_FFFF_FFFF_FFC0;
/// `ADDR[47:5]` field of TensorLoadInterleave16, whose memory rows are 32 bytes.
pub const ADDR_FIELD_47_5: u64 = 0x0000_FFFF_FFFF_FFE0;
/// `ADDR[47:4]` field of TensorStore.
pub const ADDR_FIELD_47_4: u64 = 0x0000_FFFF_FFFF_FFF0;

// ---------------------------------------------------------------------------
// TensorWait event codes (PRM Table 9-2, xs bits 3:0)
// ---------------------------------------------------------------------------

/// Tensor co-processor synchronisation events for
/// [`tensor_wait`](crate::tensor::tensor_wait).
///
/// The four-bit EVENT field in the TensorWait `xs` register selects which
/// outstanding operation the hart waits for before the instruction retires.
/// (PRM Table 9-2.)
///
/// This enum is `#[non_exhaustive]`: match arms outside this crate must
/// include a wildcard arm.
#[non_exhaustive]
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorEvent {
    /// Completion of all TensorLoad operations issued with ID = 0 (event 0).
    Load0 = 0,
    /// Completion of all TensorLoad operations issued with ID = 1 (event 1).
    Load1 = 1,
    /// Completion of a TensorLoadL2Scp issued with ID = 0 (event 2).
    /// Use this after [`tensor_load_l2`](crate::tensor::tensor_load_l2) with
    /// `id = false`. Not the same as `CacheOp` (event 6).
    LoadL2_0 = 2,
    /// Completion of a TensorLoadL2Scp issued with ID = 1 (event 3).
    /// Use this after [`tensor_load_l2`](crate::tensor::tensor_load_l2) with
    /// `id = true`.
    LoadL2_1 = 3,
    /// Completion of L2/L3 prefetch operations with ID = 0 (event 4).
    Prefetch0 = 4,
    /// Completion of L2/L3 prefetch operations with ID = 1 (event 5).
    Prefetch1 = 5,
    /// Completion of all preceding L1 cache management operations: EvictVA
    /// and FlushVA (event 6). Required after
    /// [`cache::cache_writeback`](crate::cache::cache_writeback),
    /// [`cache::cache_invalidate`](crate::cache::cache_invalidate), or
    /// [`cache::cache_flush`](crate::cache::cache_flush) before issuing
    /// memory accesses to the affected cache lines.
    ///
    /// **Note:** TensorLoadL2Scp requires `LoadL2_0`/`LoadL2_1` (events 2/3),
    /// not this event. L2/L3 prefetch requires `Prefetch0`/`Prefetch1` (events
    /// 4/5). The cache op functions already issue this wait internally; use this
    /// variant directly only when batching cache ops and deferring the wait.
    CacheOp = 6,
    /// Completion of all preceding TensorFMA operations (event 7). The FP
    /// register file holds the final accumulated C tile and may be read or
    /// stored.
    Fma = 7,
    /// Completion of all preceding TensorStore DMA transfers (event 8).
    /// Required after [`tensor_store`](crate::tensor::tensor_store) before the
    /// stored data is read or the kernel returns; a `fence rw, rw` does not
    /// wait for tensor stores.
    Store = 8,
    /// Completion of all preceding TensorSend/TensorRecv operations (event 9).
    /// Required after [`tensor_recv`](crate::tensor::tensor_recv) before
    /// reading the FP registers updated by the receive.
    TensorReduce = 9,
    /// Completion of all preceding TensorQuant operations (event 10).
    TensorQuant = 10,
}

/// Reduction function selector for [`tensor_recv`](crate::tensor::tensor_recv).
///
/// Specifies how the received values are combined with the values already held
/// in the destination FP registers. (PRM Table 9-8, FUNCT field.)
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceFunct {
    /// `C[i] = C[i] + src[i]`  (fp32 addition)
    Fadd = 0,
    /// `C[i] = fmax(C[i], src[i])`
    Fmax = 2,
    /// `C[i] = fmin(C[i], src[i])`
    Fmin = 3,
    /// `C[i] = C[i] + src[i]`  (integer addition on bit pattern)
    Add = 4,
    /// `C[i] = max(C[i], src[i])`  (signed 32-bit integer comparison)
    Max = 6,
    /// `C[i] = min(C[i], src[i])`  (signed 32-bit integer comparison)
    Min = 7,
    /// `C[i] = src[i]`             (unconditional move)
    Move = 8,
}

// ---------------------------------------------------------------------------
// Load and store encodings
// ---------------------------------------------------------------------------

/// Returns the x31 value of a tensor load: the row stride (bits 47:6) with the
/// wait-event selector ID in bit 0. Stride bits 5:0 are discarded, so that an
/// unaligned stride cannot set the ID bit.
#[must_use]
#[inline]
pub const fn load_stride_operand(stride: u64, id: bool) -> u64 {
    (stride & ADDR_FIELD_47_6) | id as u64
}

/// Returns the xs value of a TensorLoad (CSR 0x83F) into the L1 scratchpad.
///
/// Layout (PRM Table 9-5): 63 MSK = 0, 62 COOP = 0, 61:59 = 000 (TensorLoad),
/// 58:53 START, 52 = 0 (scratchpad, not TenB), 51:48 reserved, 47:6 ADDR,
/// 5:4 reserved, 3:0 ROWS.
#[must_use]
#[inline]
pub const fn tensor_load_xs(addr: usize, start: u8, rows: u8) -> u64 {
    ((start as u64 & 0x3F) << 53) | (addr as u64 & ADDR_FIELD_47_6) | (rows as u64 & 0xF)
}

/// Returns the xs value of a TensorLoadInterleave16 (CSR 0x83F).
///
/// Layout (PRM, TensorLoadInterleave16): 63 MSK = 0, 62 COOP = 0, 61:59 = 010
/// (Interleave16), 58:53 START, 52 = 0 (scratchpad), 51:48 reserved,
/// 47:5 ADDR (32-byte aligned), 4 reserved, 3:0 ROWS.
#[must_use]
#[inline]
pub const fn tensor_load_interleave16_xs(addr: usize, start: u8, rows: u8) -> u64 {
    (0b010_u64 << 59)
        | ((start as u64 & 0x3F) << 53)
        | (addr as u64 & ADDR_FIELD_47_5)
        | (rows as u64 & 0xF)
}

/// Returns the xs value of a TensorLoadTranspose32 (CSR 0x83F).
///
/// Layout (PRM, "Tensor load from memory and transpose"): 63 MSK = 0,
/// 62 COOP = 0, 61:59 = 111 (Transpose32), 58:53 START, 52 = 0, 51:48
/// reserved, 47:6 ADDR, 5:4 reserved, 3:0 ROWS. Sixteen memory rows of
/// `4 * ROWS + 4` bytes are read and their transpose is written to scratchpad
/// lines `START..=START + ROWS`.
#[must_use]
#[inline]
pub const fn tensor_load_transpose32_xs(addr: usize, start: u8, rows: u8) -> u64 {
    (0b111_u64 << 59)
        | ((start as u64 & 0x3F) << 53)
        | (addr as u64 & ADDR_FIELD_47_6)
        | (rows as u64 & 0xF)
}

/// Returns the xs value of a TensorLoadB (CSR 0x83F) into the TenB register
/// file.
///
/// Layout (PRM Table 9-6): 63 MSK = 0, 62 COOP, 61:53 reserved, 52 = 1
/// (TensorLoadB), 51:48 reserved, 47:6 ADDR, 5:4 reserved, 3:0 ROWS.
#[must_use]
#[inline]
pub const fn tensor_load_b_xs(addr: usize, rows: u8, coop: bool) -> u64 {
    ((coop as u64) << 62) | (1_u64 << 52) | (addr as u64 & ADDR_FIELD_47_6) | (rows as u64 & 0xF)
}

/// Returns the xs value of a TensorLoadL2Scp (CSR 0x85F).
///
/// Layout (PRM Section 9.3.2): 63 MSK = 0, 62:48 line-index bits 16:2,
/// 47:6 ADDR, 5:4 line-index bits 1:0, 3:0 ROWS. `start` is the 17-bit L2
/// scratchpad line index; higher bits are discarded.
#[must_use]
#[inline]
pub const fn tensor_load_l2_xs(addr: usize, start: u32, rows: u8) -> u64 {
    let start = start as u64;
    (((start >> 2) & 0x7FFF) << 48)
        | (addr as u64 & ADDR_FIELD_47_6)
        | ((start & 0x3) << 4)
        | (rows as u64 & 0xF)
}

/// Returns the xs value of a TensorStore (CSR 0x87F) from the FP register file.
///
/// Layout (PRM Table 9-7): 63:62 STEP = 0, 61:57 FREG = 0, 56:55 SIZE = 3
/// (64 bytes per row), 54:51 ROWS, 50:49 COOP = 0, 48 = 0 (FP registers),
/// 47:4 ADDR, 3:0 reserved.
#[must_use]
#[inline]
pub const fn tensor_store_xs(addr: usize, arows: u8) -> u64 {
    (3_u64 << 55) | ((arows as u64 & 0xF) << 51) | (addr as u64 & ADDR_FIELD_47_4)
}

/// Returns the xs value of a TensorStoreFromScp (CSR 0x87F).
///
/// Layout (PRM Table 9-7): 63:62 STEP (`step - 1`), 61:56 START, 55 reserved,
/// 54:51 ROWS, 50:49 reserved, 48 = 1 (scratchpad source), 47:6 ADDR,
/// 5:0 reserved. `step` is the scratchpad line stride, 1..=4; a value of 0 is
/// encoded as 1.
#[must_use]
#[inline]
pub const fn tensor_store_from_scp_xs(addr: usize, rows: u8, start: u8, step: u8) -> u64 {
    (((step as u64).saturating_sub(1) & 0x3) << 62)
        | ((start as u64 & 0x3F) << 56)
        | ((rows as u64 & 0xF) << 51)
        | (1_u64 << 48)
        | (addr as u64 & ADDR_FIELD_47_6)
}

// ---------------------------------------------------------------------------
// Hart-to-hart exchange encodings
// ---------------------------------------------------------------------------

/// Returns the xs value of a TensorSend (CSR 0x800).
///
/// Layout (PRM Table 9-8): 63:62 reserved, 61:57 FREG, 56:23 reserved,
/// 22:16 COUNT, 15:3 TARGET, 2 reserved, 1:0 = 00 (TensorSend).
#[must_use]
#[inline]
pub const fn tensor_send_xs(freg: u8, count: u8, target: u16) -> u64 {
    ((freg as u64 & 0x1F) << 57) | ((count as u64 & 0x7F) << 16) | ((target as u64 & 0x1FFF) << 3)
}

/// Returns the xs value of a TensorRecv (CSR 0x800).
///
/// Layout (PRM Table 9-8): 63:62 reserved, 61:57 FREG, 56:28 reserved,
/// 27:24 FUNCT, 23 reserved, 22:16 COUNT, 15:3 SOURCE, 2 reserved,
/// 1:0 = 01 (TensorRecv).
#[must_use]
#[inline]
pub const fn tensor_recv_xs(freg: u8, funct: ReduceFunct, count: u8, source: u16) -> u64 {
    ((freg as u64 & 0x1F) << 57)
        | ((funct as u64 & 0xF) << 24)
        | ((count as u64 & 0x7F) << 16)
        | ((source as u64 & 0x1FFF) << 3)
        | 1_u64
}

// ---------------------------------------------------------------------------
// TensorFMA encodings (CSR 0x801)
// ---------------------------------------------------------------------------

/// Build the xs value for a TensorFMA32 instruction.
///
/// The FMA computes `C[i][j] += A[i][k] * B[k][j]` (or `C = A*B` when
/// `mul_only = true`), accumulating into the FP register file.
///
/// # Parameters
/// - `bcols`:    B column groups minus one (BCOLS field, 0..=3; output columns
///   = 4*(bcols+1), e.g. 3 -> 16 columns).
/// - `arows`:    A tile rows minus one (AROWS field, 0..=15).
/// - `acols`:    A tile columns minus one (ACOLS field, 0..=15); also the
///   number of B rows loaded by the preceding
///   [`tensor_load_b`](crate::tensor::tensor_load_b).
/// - `aoffset`:  byte offset within each scratchpad line where A row data
///   begins, in 4-byte units (AOFFSET, 0..=15). Use 0 when A columns start
///   at the beginning of a cache line.
/// - `tenb`:     `true` to read B from the TenB register file (filled by the
///   preceding [`tensor_load_b`](crate::tensor::tensor_load_b)); `false` to
///   read from the L1 scratchpad at `bstart`.
/// - `bstart`:   scratchpad line index of B (ignored when `tenb = true`).
/// - `astart`:   scratchpad line index of A (ASTART field, 0..=47).
/// - `mul_only`: `true` for C = A*B (ignore existing FP register values);
///   `false` for C += A*B (accumulate into current FP registers).
/// - `use_mask`: apply the tensor_mask row-enable register.
#[must_use = "the returned xs value must be passed to tensor_fma32; discarding it issues no instruction"]
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn fma32_xs(
    bcols: u8,
    arows: u8,
    acols: u8,
    aoffset: u8,
    tenb: bool,
    bstart: u8,
    astart: u8,
    mul_only: bool,
    use_mask: bool,
) -> u64 {
    // xs bit layout (PRM Table 9-4):
    //   63: MSK, 62:57: reserved (0), 56:55: BCOLS, 54:51: AROWS,
    //   50:47: ACOLS, 46:43: AOFFSET, 42:21: reserved (0), 20: TENB,
    //   19:18: reserved (0), 17:12: BSTART, 11:10: reserved (0),
    //   9:4: ASTART, 3:1: 000 (FMA32 TensorType), 0: MUL.
    ((use_mask as u64)       << 63)
  | ((bcols   as u64 & 0x3)  << 55)
  | ((arows   as u64 & 0xF)  << 51)
  | ((acols   as u64 & 0xF)  << 47)
  | ((aoffset as u64 & 0xF)  << 43)
  | ((tenb    as u64)        << 20)
  | ((bstart  as u64 & 0x3F) << 12)
  | ((astart  as u64 & 0x3F) <<  4)
  // bits 3:1 = 000 (FMA32 TensorType selector)
  | (mul_only as u64)
}

/// Build the xs value for a TensorFMA16A32 instruction.
///
/// Computes C += A * B with fp16 inputs and fp32 accumulation. The hardware
/// processes two K-columns per clock in a fused 3-way addition that is not
/// IEEE754-equivalent to two separate adds: the internal partial sum is
/// unrounded, and the final result is rounded toward zero (RTZ), not to
/// nearest. This introduces a systematic truncation bias. Measured RMS
/// relative error is approximately 2.6e-4 against an fp32 reference, flat
/// between K=2048 and K=4096; input-rounding dominates the RTZ bias at those
/// depths. The xs bit layout is identical to [`fma32_xs`] except bits 3:1 =
/// `001` (FMA16A32 TensorType selector).
///
/// # Tile geometry: ACOLS differs from FMA32
///
/// The ACOLS field contracts a different number of K elements than in
/// [`fma32_xs`]:
///
/// - `acols = n` means K = 2*(n+1) fp16 pairs (two K-columns per step).
///   For example, `acols=0` -> K=2, `acols=15` -> K=32.
/// - Each A row in the L1 scratchpad occupies `(acols+1)*4` bytes,
///   holding `(acols+1)*2` fp16 values (two per group of ACOLS+1 groups).
/// - The paired [`tensor_load_b`](crate::tensor::tensor_load_b) must be
///   issued with `rows = acols`; the hardware fires `tensor_error[6]` if
///   `LoadB.ROWS != ACOLS`.
///
/// # Parameters
/// (same names as [`fma32_xs`]; `tenb = true` selects the TenB register file
/// for B.)
#[must_use = "the returned xs value must be passed to tensor_fma16a32; \
              discarding it issues no instruction"]
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn fma16a32_xs(
    bcols: u8,
    arows: u8,
    acols: u8,
    aoffset: u8,
    tenb: bool,
    bstart: u8,
    astart: u8,
    mul_only: bool,
    use_mask: bool,
) -> u64 {
    // xs bit layout (PRM Table 9-4, TensorFMA16A32 variant):
    //   identical to TensorFMA32 (fma32_xs) except bits 3:1 = 001.
    ((use_mask as u64)       << 63)
  | ((bcols   as u64 & 0x3)  << 55)
  | ((arows   as u64 & 0xF)  << 51)
  | ((acols   as u64 & 0xF)  << 47)
  | ((aoffset as u64 & 0xF)  << 43)
  | ((tenb    as u64)        << 20)
  | ((bstart  as u64 & 0x3F) << 12)
  | ((astart  as u64 & 0x3F) <<  4)
  | (1_u64                    <<  1)  // bits 3:1 = 001 (FMA16A32 TensorType)
  | (mul_only as u64)
}

/// Build the xs value for a TensorIMA8A32 instruction.
///
/// Computes `C[i][j] += A[i][k] * B[k][j]` (or `C = A*B` when `mul_only = true`),
/// where A and B hold 8-bit integer elements and C accumulates as 32-bit signed
/// integers. The A matrix is `(AROWS+1) x (ACOLS+1)*4` int8 elements; the B
/// matrix is `(ACOLS+1)*4 x (BCOLS+1)*4` int8 elements, stored as `ACOLS+1`
/// lines of `(BCOLS+1)*16` bytes in which the 4 elements of a column from
/// consecutive rows are adjacent; the output is `(AROWS+1) x (BCOLS+1)*4` int32
/// values.
///
/// The accumulator is the TenC register file, whatever the destination: with
/// `mul_only = false` the initial value of C is read from TenC, and
/// intermediate results overwrite TenC.
///
/// # Parameters
/// - `bcols`:      B column groups minus one (BCOLS, 0..=3; output columns = 4*(bcols+1)).
/// - `arows`:      A tile rows minus one (AROWS, 0..=15).
/// - `acols`:      A tile column groups minus one (ACOLS, 0..=15). Each group
///   contains 4 int8 K-elements, so `acols = n` contracts K = 4*(n+1) rows
///   (e.g. `acols=0` -> K=4, `acols=15` -> K=64). Each A row in the L1
///   scratchpad occupies `(acols+1)*4` bytes.
/// - `aoffset`:    Byte offset within each scratchpad line for A data, in 4-byte units
///   (AOFFSET, 0..=15).
/// - `b_in_mem`:   `true` if B is in the TenB register file, streamed from memory by a
///   TensorLoadB issued with `rows = acols`; `false` for L1 scratchpad. The field is
///   TENB, with the same meaning as in the FMA variants: the PRM table names its value 1
///   "memory", and the text the TenB register file. Without the paired TensorLoadB the
///   operation is not performed and `tensor_error[6]` is set.
/// - `bstart`:     Starting scratchpad line for B; ignored when `b_in_mem = true`.
/// - `astart`:     Starting scratchpad line for A (ASTART, 0..=47).
/// - `dst_fp`:     `true` to write the int32 result to the FP register file;
///   `false` to leave it in the TenC register file, whence only a later
///   TensorIMA8A32 can retrieve it. (DST, xs bit 23)
/// - `b_unsigned`: `true` if B elements are unsigned; `false` for signed.
/// - `a_unsigned`: `true` if A elements are unsigned; `false` for signed.
/// - `mul_only`:   `true` for C = A*B; `false` for C += A*B.
/// - `use_mask`:   Apply the tensor_mask row-enable register.
#[must_use = "the returned xs value must be passed to tensor_ima8a32; \
              discarding it issues no instruction"]
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn ima8a32_xs(
    bcols: u8,
    arows: u8,
    acols: u8,
    aoffset: u8,
    b_in_mem: bool,
    bstart: u8,
    astart: u8,
    dst_fp: bool,
    b_unsigned: bool,
    a_unsigned: bool,
    mul_only: bool,
    use_mask: bool,
) -> u64 {
    // xs bit layout (PRM Table 9-4, TensorIMA8A32 variant):
    //   63: MSK, 62:57: reserved (0), 56:55: BCOLS, 54:51: AROWS,
    //   50:47: ACOLS, 46:43: AOFFSET, 42:24: reserved (0),
    //   23: DST (0=TenC, 1=FP registers), 22: UB, 21: UA,
    //   20: TENB (0=L1 scratchpad, 1=TenB register file),
    //   19:18: reserved (0), 17:12: BSTART, 11:10: reserved (0),
    //   9:4: ASTART, 3:1: 011 (IMA8A32 TensorType), 0: MUL.
    ((use_mask   as u64)        << 63)
  | ((bcols      as u64 & 0x3)  << 55)
  | ((arows      as u64 & 0xF)  << 51)
  | ((acols      as u64 & 0xF)  << 47)
  | ((aoffset    as u64 & 0xF)  << 43)
  | ((dst_fp     as u64)        << 23)
  | ((b_unsigned as u64)        << 22)
  | ((a_unsigned as u64)        << 21)
  | ((b_in_mem   as u64)        << 20)
  | ((bstart     as u64 & 0x3F) << 12)
  | ((astart     as u64 & 0x3F) <<  4)
  | (3_u64                       <<  1)  // bits 3:1 = 011 (IMA8A32 TensorType)
  | (mul_only    as u64)
}

/// Each test decodes the builder output with [`field`] at the bit positions of
/// the PRM tables, independently of the shifts used by the builders, and
/// checks that every bit outside the named fields is zero.
#[cfg(test)]
mod tests {
    use super::*;

    /// Returns bits `high..=low` of `xs`.
    fn field(xs: u64, high: u32, low: u32) -> u64 {
        (xs >> low) & ((1_u64 << (high - low + 1)) - 1)
    }

    /// Returns a mask covering bits `high..=low`.
    fn span(high: u32, low: u32) -> u64 {
        ((1_u64 << (high - low + 1)) - 1) << low
    }

    /// Asserts that `xs` has no bit set outside the given fields.
    fn assert_only_fields(xs: u64, fields: &[(u32, u32)]) {
        let covered = fields.iter().fold(0, |m, &(h, l)| m | span(h, l));
        assert_eq!(xs & !covered, 0, "xs {xs:#018x} sets a reserved bit");
    }

    /// A 64-byte-aligned address that sets bits throughout 47:6.
    const ADDR: usize = 0x0000_ABCD_1234_5640;

    #[test]
    fn tensor_event_discriminants_match_table_9_2() {
        let expected = [
            (TensorEvent::Load0, 0),
            (TensorEvent::Load1, 1),
            (TensorEvent::LoadL2_0, 2),
            (TensorEvent::LoadL2_1, 3),
            (TensorEvent::Prefetch0, 4),
            (TensorEvent::Prefetch1, 5),
            (TensorEvent::CacheOp, 6),
            (TensorEvent::Fma, 7),
            (TensorEvent::Store, 8),
            (TensorEvent::TensorReduce, 9),
            (TensorEvent::TensorQuant, 10),
        ];
        for (event, code) in expected {
            assert_eq!(event as u64, code, "{event:?}");
        }
    }

    #[test]
    fn reduce_funct_discriminants_match_table_9_8() {
        assert_eq!(ReduceFunct::Fadd as u8, 0);
        assert_eq!(ReduceFunct::Fmax as u8, 2);
        assert_eq!(ReduceFunct::Fmin as u8, 3);
        assert_eq!(ReduceFunct::Add as u8, 4);
        assert_eq!(ReduceFunct::Max as u8, 6);
        assert_eq!(ReduceFunct::Min as u8, 7);
        assert_eq!(ReduceFunct::Move as u8, 8);
    }

    #[test]
    fn load_stride_operand_places_id_in_bit_0() {
        assert_eq!(load_stride_operand(0x1000, false), 0x1000);
        assert_eq!(load_stride_operand(0x1000, true), 0x1001);
        // An unaligned stride leaves the ID bit as requested.
        assert_eq!(load_stride_operand(0x1041, false), 0x1040);
    }

    #[test]
    fn tensor_load_fields() {
        let xs = tensor_load_xs(ADDR, 47, 15);
        assert_eq!(field(xs, 63, 59), 0, "MSK, COOP, variant 000");
        assert_eq!(field(xs, 58, 53), 47, "START");
        assert_eq!(field(xs, 52, 52), 0, "scratchpad target");
        assert_eq!(field(xs, 47, 6) << 6, ADDR as u64, "ADDR");
        assert_eq!(field(xs, 3, 0), 15, "ROWS");
        assert_only_fields(xs, &[(58, 53), (47, 6), (3, 0)]);
    }

    #[test]
    fn tensor_load_masks_out_of_range_arguments() {
        // A misaligned address and oversized START and ROWS stay in their fields.
        let xs = tensor_load_xs(ADDR | 0x3F | (0xFF << 48), 0xFF, 0xFF);
        assert_eq!(field(xs, 58, 53), 0x3F);
        assert_eq!(field(xs, 3, 0), 0xF);
        assert_only_fields(xs, &[(58, 53), (47, 6), (3, 0)]);
    }

    #[test]
    fn tensor_load_interleave16_fields() {
        // 32-byte but not 64-byte aligned: bit 5 must survive.
        let addr = ADDR + 32;
        let xs = tensor_load_interleave16_xs(addr, 40, 7);
        assert_eq!(field(xs, 63, 62), 0, "MSK, COOP");
        assert_eq!(field(xs, 61, 59), 0b010, "Interleave16 variant");
        assert_eq!(field(xs, 58, 53), 40, "START");
        assert_eq!(field(xs, 52, 52), 0, "scratchpad target");
        assert_eq!(field(xs, 47, 5) << 5, addr as u64, "ADDR");
        assert_eq!(field(xs, 4, 4), 0, "reserved");
        assert_eq!(field(xs, 3, 0), 7, "ROWS");
        assert_only_fields(xs, &[(61, 59), (58, 53), (47, 5), (3, 0)]);
    }

    #[test]
    fn tensor_load_transpose32_fields() {
        let xs = tensor_load_transpose32_xs(ADDR, 16, 15);
        assert_eq!(field(xs, 63, 62), 0, "MSK, COOP");
        assert_eq!(field(xs, 61, 59), 0b111, "Transpose32 variant");
        assert_eq!(field(xs, 58, 53), 16, "START");
        assert_eq!(field(xs, 52, 52), 0, "variant bit 52");
        assert_eq!(field(xs, 47, 6) << 6, ADDR as u64, "ADDR");
        assert_eq!(field(xs, 3, 0), 15, "ROWS");
        assert_only_fields(xs, &[(61, 59), (58, 53), (47, 6), (3, 0)]);
    }

    #[test]
    fn tensor_load_transpose32_masks_out_of_range_arguments() {
        let xs = tensor_load_transpose32_xs(ADDR | 0x3F | (0xFF << 48), 0xFF, 0xFF);
        assert_eq!(field(xs, 61, 59), 0b111);
        assert_eq!(field(xs, 58, 53), 0x3F);
        assert_eq!(field(xs, 3, 0), 0xF);
        assert_only_fields(xs, &[(61, 59), (58, 53), (47, 6), (3, 0)]);
    }

    #[test]
    fn tensor_load_interleave16_drops_bit_4_of_address() {
        let xs = tensor_load_interleave16_xs(ADDR | 0x10, 0, 0);
        assert_eq!(field(xs, 4, 4), 0);
        assert_eq!(field(xs, 47, 5) << 5, ADDR as u64);
    }

    #[test]
    fn tensor_load_b_fields() {
        let xs = tensor_load_b_xs(ADDR, 9, true);
        assert_eq!(field(xs, 63, 63), 0, "MSK");
        assert_eq!(field(xs, 62, 62), 1, "COOP");
        assert_eq!(field(xs, 61, 53), 0, "reserved");
        assert_eq!(field(xs, 52, 52), 1, "TenB target");
        assert_eq!(field(xs, 47, 6) << 6, ADDR as u64, "ADDR");
        assert_eq!(field(xs, 3, 0), 9, "ROWS");
        assert_only_fields(xs, &[(62, 62), (52, 52), (47, 6), (3, 0)]);
        assert_eq!(field(tensor_load_b_xs(ADDR, 9, false), 62, 62), 0);
    }

    #[test]
    fn tensor_load_l2_fields() {
        // A 17-bit line index with distinct high and low parts.
        let start: u32 = 0x1_2345;
        let xs = tensor_load_l2_xs(ADDR, start, 11);
        assert_eq!(field(xs, 63, 63), 0, "MSK");
        assert_eq!(field(xs, 62, 48), (start as u64) >> 2, "index bits 16:2");
        assert_eq!(field(xs, 47, 6) << 6, ADDR as u64, "ADDR");
        assert_eq!(field(xs, 5, 4), (start as u64) & 3, "index bits 1:0");
        assert_eq!(field(xs, 3, 0), 11, "ROWS");
        // Reassembling the two parts recovers the line index.
        assert_eq!(field(xs, 62, 48) << 2 | field(xs, 5, 4), start as u64);
        assert_only_fields(xs, &[(62, 48), (47, 6), (5, 4), (3, 0)]);
    }

    #[test]
    fn tensor_load_l2_discards_index_bits_above_16() {
        let xs = tensor_load_l2_xs(0, u32::MAX, 0);
        assert_eq!(field(xs, 63, 63), 0, "MSK not set by an oversized index");
        assert_eq!(field(xs, 62, 48) << 2 | field(xs, 5, 4), 0x1_FFFF);
    }

    /// Decodes as `tensor_load_l2_start` in the SDK emulator
    /// (`sw-sysemu/insns/tensors.cpp`), a reference independent of the PRM.
    #[test]
    fn tensor_load_l2_matches_emulator_decode() {
        for start in [0_u32, 1, 2, 3, 4, 0x9FA0, 0x9FFF, 0x1_FFFF] {
            let xs = tensor_load_l2_xs(ADDR, start, 5);
            let line = ((xs >> 46) & 0x1FFFC) + ((xs >> 4) & 0x3);
            assert_eq!(line, u64::from(start), "start {start:#x}");
            assert_eq!(xs & 0xFFFF_FFFF_FFC0, ADDR as u64);
            assert_eq!((xs & 0xF) + 1, 6, "row count");
            assert_eq!(xs >> 63, 0, "MSK");
        }
    }

    /// Decodes as `tensor_load_execute` in the SDK emulator, whose
    /// Interleave16 case reads from `(xs & ADDR[47:6]) + 32 * xs[5]`.
    #[test]
    fn tensor_load_interleave16_matches_emulator_decode() {
        for addr in [ADDR, ADDR + 32] {
            let xs = tensor_load_interleave16_xs(addr, 45, 3);
            let command = (xs >> 59) & 0x7;
            let effective = (xs & 0xFFFF_FFFF_FFC0) + (((xs >> 4) & 0x3) & 0x2) * 16;
            assert_eq!(command, 2, "tload_cmd_interleave16");
            assert_eq!((xs >> 53) & 0x3F, 45, "start");
            assert_eq!((xs >> 52) & 1, 0, "not TenB");
            assert_eq!(effective, addr as u64);
            assert_eq!((xs & 0xF) + 1, 4, "line count");
        }
    }

    #[test]
    fn tensor_store_fields() {
        // TensorStore takes ADDR[47:4]; a 16-byte-aligned address is kept whole.
        let addr = ADDR + 0x30;
        let xs = tensor_store_xs(addr, 7);
        assert_eq!(field(xs, 63, 62), 0, "STEP");
        assert_eq!(field(xs, 61, 57), 0, "FREG");
        assert_eq!(field(xs, 56, 55), 3, "SIZE = 64 bytes");
        assert_eq!(field(xs, 54, 51), 7, "ROWS");
        assert_eq!(field(xs, 50, 48), 0, "COOP, FP-register source");
        assert_eq!(field(xs, 47, 4) << 4, addr as u64, "ADDR");
        assert_only_fields(xs, &[(56, 55), (54, 51), (47, 4)]);
    }

    #[test]
    fn tensor_store_from_scp_fields() {
        let xs = tensor_store_from_scp_xs(ADDR, 7, 12, 4);
        assert_eq!(field(xs, 63, 62), 3, "STEP = step - 1");
        assert_eq!(field(xs, 61, 56), 12, "START");
        assert_eq!(field(xs, 55, 55), 0, "reserved");
        assert_eq!(field(xs, 54, 51), 7, "ROWS");
        assert_eq!(field(xs, 50, 49), 0, "reserved");
        assert_eq!(field(xs, 48, 48), 1, "scratchpad source");
        assert_eq!(field(xs, 47, 6) << 6, ADDR as u64, "ADDR");
        assert_only_fields(xs, &[(63, 62), (61, 56), (54, 51), (48, 48), (47, 6)]);
    }

    #[test]
    fn tensor_store_from_scp_step_encoding() {
        for step in 1..=4_u8 {
            let xs = tensor_store_from_scp_xs(0, 0, 0, step);
            assert_eq!(field(xs, 63, 62), u64::from(step - 1));
        }
        // step = 0 saturates to STEP = 0 rather than wrapping to 3.
        assert_eq!(field(tensor_store_from_scp_xs(0, 0, 0, 0), 63, 62), 0);
    }

    #[test]
    fn tensor_send_fields() {
        let xs = tensor_send_xs(16, 100, 0x1ABC);
        assert_eq!(field(xs, 61, 57), 16, "FREG");
        assert_eq!(field(xs, 22, 16), 100, "COUNT");
        assert_eq!(field(xs, 15, 3), 0x1ABC, "TARGET");
        assert_eq!(field(xs, 1, 0), 0b00, "TensorSend");
        assert_only_fields(xs, &[(61, 57), (22, 16), (15, 3)]);
    }

    #[test]
    fn tensor_recv_fields() {
        let xs = tensor_recv_xs(4, ReduceFunct::Move, 16, 3);
        assert_eq!(field(xs, 61, 57), 4, "FREG");
        assert_eq!(field(xs, 27, 24), 8, "FUNCT");
        assert_eq!(field(xs, 22, 16), 16, "COUNT");
        assert_eq!(field(xs, 15, 3), 3, "SOURCE");
        assert_eq!(field(xs, 1, 0), 0b01, "TensorRecv");
        assert_only_fields(xs, &[(61, 57), (27, 24), (22, 16), (15, 3), (1, 0)]);
    }

    /// Field list shared by the three FMA variants (TensorType and MUL
    /// excluded).
    const FMA_FIELDS: [(u32, u32); 8] = [
        (63, 63),
        (56, 55),
        (54, 51),
        (50, 47),
        (46, 43),
        (20, 20),
        (17, 12),
        (9, 4),
    ];

    #[test]
    fn fma32_fields() {
        let xs = fma32_xs(2, 13, 11, 5, true, 33, 47, true, true);
        assert_eq!(field(xs, 63, 63), 1, "MSK");
        assert_eq!(field(xs, 56, 55), 2, "BCOLS");
        assert_eq!(field(xs, 54, 51), 13, "AROWS");
        assert_eq!(field(xs, 50, 47), 11, "ACOLS");
        assert_eq!(field(xs, 46, 43), 5, "AOFFSET");
        assert_eq!(field(xs, 20, 20), 1, "TENB");
        assert_eq!(field(xs, 17, 12), 33, "BSTART");
        assert_eq!(field(xs, 9, 4), 47, "ASTART");
        assert_eq!(field(xs, 3, 1), 0b000, "FMA32 TensorType");
        assert_eq!(field(xs, 0, 0), 1, "MUL");
        // MUL (bit 0) was checked above; every other set bit lies in a field.
        assert_only_fields(xs & !span(0, 0), &FMA_FIELDS);
    }

    #[test]
    fn fma16a32_differs_from_fma32_only_in_tensor_type() {
        let xs32 = fma32_xs(3, 15, 15, 0, true, 7, 9, false, false);
        let xs16 = fma16a32_xs(3, 15, 15, 0, true, 7, 9, false, false);
        assert_eq!(field(xs16, 3, 1), 0b001, "FMA16A32 TensorType");
        assert_eq!(xs32 & !span(3, 1), xs16 & !span(3, 1));
    }

    #[test]
    fn ima8a32_fields() {
        let xs = ima8a32_xs(1, 6, 14, 3, true, 20, 30, true, true, false, false, true);
        assert_eq!(field(xs, 63, 63), 1, "MSK");
        assert_eq!(field(xs, 56, 55), 1, "BCOLS");
        assert_eq!(field(xs, 54, 51), 6, "AROWS");
        assert_eq!(field(xs, 50, 47), 14, "ACOLS");
        assert_eq!(field(xs, 46, 43), 3, "AOFFSET");
        assert_eq!(field(xs, 23, 23), 1, "DST");
        assert_eq!(field(xs, 22, 22), 1, "UB");
        assert_eq!(field(xs, 21, 21), 0, "UA");
        assert_eq!(field(xs, 20, 20), 1, "TENB");
        assert_eq!(field(xs, 17, 12), 20, "BSTART");
        assert_eq!(field(xs, 9, 4), 30, "ASTART");
        assert_eq!(field(xs, 3, 1), 0b011, "IMA8A32 TensorType");
        assert_eq!(field(xs, 0, 0), 0, "MUL");
        assert_only_fields(
            xs,
            &[
                (63, 63),
                (56, 55),
                (54, 51),
                (50, 47),
                (46, 43),
                (23, 20),
                (17, 12),
                (9, 4),
                (3, 1),
            ],
        );
    }

    #[test]
    fn fma_builders_mask_out_of_range_arguments() {
        let xs = fma32_xs(0xFF, 0xFF, 0xFF, 0xFF, false, 0xFF, 0xFF, false, false);
        assert_only_fields(xs, &FMA_FIELDS);
        assert_eq!(field(xs, 3, 0), 0, "TensorType and MUL untouched");
    }
}
