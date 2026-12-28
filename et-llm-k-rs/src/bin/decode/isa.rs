//! Wrappers for the PS and packed-integer instructions that `et_kernel::simd`
//! does not provide.
//!
//! Encodings follow the ET-SoC-1 PRM instruction tables; all but FBC.PS and
//! FANDI.PI use the custom-3 opcode 0x7b.
//!
//! | Instruction | Format | Fields |
//! |---|---|---|
//! | `fbc.ps fd, imm(rs1)` | I | opcode 0x0b, funct3 0: loads 4 bytes and broadcasts them to all eight lanes |
//! | `fcvt.ps.f16 fd, fs1` | R | funct5 11010, fmt 00 (funct7 104), rs2 01010, funct3 0 |
//! | `fslli.pi fd, fs1, imm5` | R | funct5 01001, fmt 11 (funct7 39), rs2 = imm5, funct3 1 |
//! | `fsrli.pi fd, fs1, imm5` | R | funct7 39, rs2 = imm5, funct3 5 |
//! | `for.pi fd, fs1, fs2` | R | funct5 00000, fmt 11 (funct7 3), funct3 6 |
//! | `flt.pi fd, fs1, fs2` | R | funct5 10100, fmt 11 (funct7 83), funct3 1; sets every bit of a lane with `fs1 < fs2`, signed |
//! | `fsub.pi fd, fs1, fs2` | R | funct5 00001, fmt 11 (funct7 7), funct3 0 |
//! | `fandi.pi fd, fs1, imm10` | R | opcode 0x3f, funct7 `imm[9:5] << 2 \| 2`, rs2 = `imm[4:0]`, funct3 1; the immediate is sign-extended |
//!
//! A register-number field that carries a constant (the rs2 selector of
//! FCVT.PS.F16, the shift amount) is written as the FP register of that
//! number, as `.insn` requires a register operand there.
//!
//! # FCVT.PS.F16
//!
//! The PRM describes the conversion of "the upper 16 bits" of each 32-bit
//! element, but its pseudocode converts the low 16 bits, and FCVT.F16.PS
//! writes its result to the low half. [`replicate_low_pi`] and
//! [`replicate_high_pi`] copy one half of every lane into both halves, after
//! which the conversion is correct whichever half it reads. The operator
//! `DECODE_OPERATOR_CONVERT_F16` establishes the behaviour on hardware: the
//! low half is converted and the high half ignored, on which the f16
//! key/value caches of the attention operator rely (a shift right by 16
//! brings the high half down). Subnormal f16 inputs are flushed to zero.
//!
//! # PrefetchVA
//!
//! [`prefetch_va`] writes CSR 0x81F (PRM Section 8.4): bits 59:58 of the
//! value select the destination, bits 47:6 hold the address of the first
//! line and bits 3:0 the number of lines less one; x31 holds the stride
//! (bits 47:6) and the ID (bit 0), and is read implicitly at the CSR write.
//! The prefetch neither blocks the hart nor alters the data; a prefetch of
//! uncacheable or unreadable memory sets bit 7 of the tensor error status.

use et_kernel::cache_encoding::{CACHE_OP_ADDR_FIELD, CACHE_OP_X31, CacheDest, cache_op_value};

/// Inline assembly that declares every FP register clobbered, as
/// `et_kernel`'s (unexported) macro of the same name does: values held in
/// f0..f31 between calls are invisible to the compiler, which must not keep
/// its own values there.
macro_rules! fp_asm {
    ($($body:tt)*) => {
        core::arch::asm!(
            $($body)*
            out("f0") _, out("f1") _, out("f2") _, out("f3") _,
            out("f4") _, out("f5") _, out("f6") _, out("f7") _,
            out("f8") _, out("f9") _, out("f10") _, out("f11") _,
            out("f12") _, out("f13") _, out("f14") _, out("f15") _,
            out("f16") _, out("f17") _, out("f18") _, out("f19") _,
            out("f20") _, out("f21") _, out("f22") _, out("f23") _,
            out("f24") _, out("f25") _, out("f26") _, out("f27") _,
            out("f28") _, out("f29") _, out("f30") _, out("f31") _,
        )
    };
}
pub(crate) use fp_asm;

/// Loads the 32-bit value at `address` into all eight lanes of `f{DEST}`
/// (FBC.PS).
///
/// # Safety
/// `address` must be 4-byte aligned and readable; `f{DEST}` must hold no
/// live value.
#[inline(always)]
pub unsafe fn broadcast_load_ps<const DEST: u8>(address: usize) {
    const { assert!(DEST < 32, "broadcast_load_ps: FP register above f31") };
    // SAFETY: the caller guarantees a readable source; FBC.PS writes only
    // f{DEST}.
    unsafe {
        fp_asm!(
            ".insn i 0x0b, 0, f{d}, 0({a})",
            d = const DEST,
            a = in(reg) address,
            options(nostack, preserves_flags),
        )
    }
}

/// `f{DEST} = f16_to_f32(f{SOURCE})` in each lane (FCVT.PS.F16); see the
/// module documentation for the half that is read.
///
/// # Safety
/// `f{DEST}` must hold no live value other than, possibly, `f{SOURCE}`.
#[inline(always)]
pub unsafe fn convert_f16_ps<const DEST: u8, const SOURCE: u8>() {
    const {
        assert!(
            DEST < 32 && SOURCE < 32,
            "convert_f16_ps: FP register above f31"
        )
    };
    // SAFETY: writes only f{DEST}.
    unsafe {
        fp_asm!(
            ".insn r 0x7b, 0, 104, f{d}, f{s}, f10",
            d = const DEST,
            s = const SOURCE,
            options(nomem, nostack),
        )
    }
}

/// `f{DEST} = f{SOURCE} << 16` in each 32-bit lane (FSLLI.PI).
///
/// # Safety
/// As for [`convert_f16_ps`].
#[inline(always)]
pub unsafe fn shift_left_16_pi<const DEST: u8, const SOURCE: u8>() {
    const {
        assert!(
            DEST < 32 && SOURCE < 32,
            "shift_left_16_pi: FP register above f31"
        )
    };
    // SAFETY: writes only f{DEST}.
    unsafe {
        fp_asm!(
            ".insn r 0x7b, 1, 39, f{d}, f{s}, f16",
            d = const DEST,
            s = const SOURCE,
            options(nomem, nostack, preserves_flags),
        )
    }
}

/// `f{DEST} = f{SOURCE} >> 16` (logical) in each 32-bit lane (FSRLI.PI).
///
/// # Safety
/// As for [`convert_f16_ps`].
#[inline(always)]
pub unsafe fn shift_right_16_pi<const DEST: u8, const SOURCE: u8>() {
    const {
        assert!(
            DEST < 32 && SOURCE < 32,
            "shift_right_16_pi: FP register above f31"
        )
    };
    // SAFETY: writes only f{DEST}.
    unsafe {
        fp_asm!(
            ".insn r 0x7b, 5, 39, f{d}, f{s}, f16",
            d = const DEST,
            s = const SOURCE,
            options(nomem, nostack, preserves_flags),
        )
    }
}

/// `f{DEST} = f{LHS} | f{RHS}` in each 32-bit lane (FOR.PI).
///
/// # Safety
/// As for [`convert_f16_ps`].
#[inline(always)]
pub unsafe fn or_pi<const DEST: u8, const LHS: u8, const RHS: u8>() {
    const {
        assert!(
            DEST < 32 && LHS < 32 && RHS < 32,
            "or_pi: FP register above f31"
        )
    };
    // SAFETY: writes only f{DEST}.
    unsafe {
        fp_asm!(
            ".insn r 0x7b, 6, 3, f{d}, f{a}, f{b}",
            d = const DEST,
            a = const LHS,
            b = const RHS,
            options(nomem, nostack, preserves_flags),
        )
    }
}

/// `f{DEST} = -1` in each 32-bit lane in which `f{LHS} < f{RHS}` as signed
/// integers, and zero in the others (FLT.PI).
///
/// # Safety
/// As for [`convert_f16_ps`].
#[inline(always)]
pub unsafe fn flt_pi<const DEST: u8, const LHS: u8, const RHS: u8>() {
    const {
        assert!(
            DEST < 32 && LHS < 32 && RHS < 32,
            "flt_pi: FP register above f31"
        )
    };
    // SAFETY: writes only f{DEST}.
    unsafe {
        fp_asm!(
            ".insn r 0x7b, 1, 83, f{d}, f{a}, f{b}",
            d = const DEST,
            a = const LHS,
            b = const RHS,
            options(nomem, nostack, preserves_flags),
        )
    }
}

/// `f{DEST} = f{LHS} - f{RHS}` in each 32-bit integer lane (FSUB.PI).
///
/// # Safety
/// As for [`convert_f16_ps`].
#[inline(always)]
pub unsafe fn sub_pi<const DEST: u8, const LHS: u8, const RHS: u8>() {
    const {
        assert!(
            DEST < 32 && LHS < 32 && RHS < 32,
            "sub_pi: FP register above f31"
        )
    };
    // SAFETY: writes only f{DEST}.
    unsafe {
        fp_asm!(
            ".insn r 0x7b, 0, 7, f{d}, f{a}, f{b}",
            d = const DEST,
            a = const LHS,
            b = const RHS,
            options(nomem, nostack, preserves_flags),
        )
    }
}

/// Copies the low half of each 32-bit lane of `f{SOURCE}` into both halves
/// of `f{DEST}`, using `f{TEMPORARY}`.
///
/// # Safety
/// `f{DEST}` and `f{TEMPORARY}` must be distinct, distinct from `f{SOURCE}`,
/// and hold no live value.
#[inline(always)]
pub unsafe fn replicate_low_pi<const DEST: u8, const SOURCE: u8, const TEMPORARY: u8>() {
    // SAFETY: forwarded to the caller.
    unsafe {
        shift_left_16_pi::<TEMPORARY, SOURCE>();
        shift_right_16_pi::<DEST, TEMPORARY>();
        or_pi::<DEST, DEST, TEMPORARY>();
    }
}

/// Copies the high half of each 32-bit lane of `f{SOURCE}` into both halves
/// of `f{DEST}`, using `f{TEMPORARY}`.
///
/// # Safety
/// As for [`replicate_low_pi`].
#[inline(always)]
pub unsafe fn replicate_high_pi<const DEST: u8, const SOURCE: u8, const TEMPORARY: u8>() {
    // SAFETY: forwarded to the caller.
    unsafe {
        shift_right_16_pi::<DEST, SOURCE>();
        shift_left_16_pi::<TEMPORARY, DEST>();
        or_pi::<DEST, DEST, TEMPORARY>();
    }
}

/// `f{DEST} = f{SOURCE}`, through FMAX.PS of the register with itself.
/// Exact for every value but a signalling NaN, which none of the operators
/// produce.
///
/// # Safety
/// `f{DEST}` must hold no live value.
#[inline(always)]
pub unsafe fn copy_ps<const DEST: u8, const SOURCE: u8>() {
    // SAFETY: forwarded to the caller.
    unsafe { et_kernel::simd::fmax_ps::<DEST, SOURCE, SOURCE>() }
}

/// One 64-byte line, aligned for FSQ2, used to move a register to memory for
/// a reduction across its lanes.
#[repr(C, align(64))]
pub struct LineBuffer(pub [u32; 16]);

impl LineBuffer {
    /// A zeroed line.
    pub const fn new() -> Self {
        Self([0; 16])
    }

    /// Address of the line.
    pub fn address(&mut self) -> usize {
        self.0.as_mut_ptr() as usize
    }
}

/// Reduces the eight lanes of `f{SOURCE}` by FADD.PS (`SUM`) or FMAX.PS
/// (otherwise), leaving the result in every lane of `f{DEST}`; `f{TEMPORARY}`
/// is overwritten. The lanes are combined in ascending order.
///
/// # Safety
/// The three registers must be distinct, and `f{DEST}` and `f{TEMPORARY}`
/// hold no live value.
#[inline(always)]
pub unsafe fn reduce_lanes_ps<
    const DEST: u8,
    const SOURCE: u8,
    const TEMPORARY: u8,
    const SUM: bool,
>(
    line: &mut LineBuffer,
) {
    let address = line.address();
    // SAFETY: the line is 64-byte aligned and private to this hart; the
    // register conditions are the caller's.
    unsafe {
        et_kernel::simd::store_ps(SOURCE, address);
        broadcast_load_ps::<DEST>(address);
        for lane in 1..8 {
            broadcast_load_ps::<TEMPORARY>(address + 4 * lane);
            if SUM {
                et_kernel::simd::fadd_ps::<DEST, DEST, TEMPORARY>();
            } else {
                et_kernel::simd::fmax_ps::<DEST, DEST, TEMPORARY>();
            }
        }
    }
}

/// CSR of EvictVA.
pub const CSR_EVICT_VA: u16 = 0x89F;
/// CSR of FlushVA.
pub const CSR_FLUSH_VA: u16 = 0x8BF;
/// CSR of PrefetchVA.
pub const CSR_PREFETCH_VA: u16 = 0x81F;

/// Issues the cache operation of CSR `CSR` ([`CSR_EVICT_VA`],
/// [`CSR_FLUSH_VA`] or [`CSR_PREFETCH_VA`]) with destination `destination`
/// for the `lines` lines at `address`, `address + stride`, .., in operations
/// of up to 16 lines with ID 0, and does not wait for their completion:
/// `TensorEvent::CacheOp` for the first two, `TensorEvent::Prefetch0` for a
/// prefetch to L2 or L3.
///
/// # Safety
/// `address` and `stride` must be multiples of 64, and the lines must lie in
/// cacheable memory that the hart may read. An eviction or a write-back must
/// be preceded by a fence that orders the hart's stores to the lines, and
/// must satisfy the conditions of `et_kernel::cache::cache_invalidate` or
/// `cache_writeback`; until the operation completes, the lines may not be
/// accessed after either, nor written after a prefetch.
#[inline(always)]
pub unsafe fn cache_operation_strided<const CSR: u16>(
    destination: CacheDest,
    address: usize,
    stride: usize,
    lines: usize,
) {
    let mut next = address;
    let mut remaining = lines;
    while remaining != 0 {
        let batch = remaining.min(PREFETCH_MAX_LINES);
        // SAFETY: per the caller. The hardware reads x31 at the CSR write;
        // the asm is not `nomem`, so the compiler moves no memory access
        // across it.
        unsafe {
            core::arch::asm!(
                "mv t6, {stride}",
                "csrw {csr}, {value}",
                csr = const CSR,
                stride = in(reg) stride as u64 & CACHE_OP_ADDR_FIELD,
                value = in(reg) cache_op_value(destination, next as u64, batch as u64 - 1),
                out("x31") _,
                options(nostack, preserves_flags),
            );
        }
        next += batch * stride;
        remaining -= batch;
    }
}

/// Lines of the largest cache operation.
pub const PREFETCH_MAX_LINES: usize = 16;

/// Issues one PrefetchVA (CSR 0x81F) of `lines` lines, 1 to
/// [`PREFETCH_MAX_LINES`], from the line at `address` to `destination`, with
/// stride 64 and ID 0 in x31.
///
/// # Safety
/// `address` must be 64-byte aligned, and the lines must lie in cacheable
/// memory that the hart may read.
#[inline(always)]
pub unsafe fn prefetch_va(destination: CacheDest, address: usize, lines: usize) {
    let value = cache_op_value(destination, address as u64, lines as u64 - 1);
    // SAFETY: per the caller. The hardware reads x31 at the CSR write; the
    // asm is not `nomem`, so the compiler moves no memory access across it.
    unsafe {
        core::arch::asm!(
            "mv t6, {stride}",
            "csrw 0x81f, {value}",
            stride = in(reg) CACHE_OP_X31,
            value = in(reg) value,
            out("x31") _,
            options(nostack, preserves_flags),
        );
    }
}
