//! Shared `no_std` helpers for ET-SoC-1 compute kernels: hart identity, the
//! U-mode trace write, a hardware memory fence, and scratchpad addressing.
//!
//! This is the device-side support library for the compute kernels in this
//! package. Each kernel binary provides its own panic handler and invokes
//! [`kernel_entry!`] to generate the `_start` entry point.
//!
//! # Target gating
//!
//! All items that contain RISC-V inline assembly are gated on
//! `#[cfg(target_arch = "riscv64")]`: [`kernel_entry!`], [`hart_id`],
//! [`shire_id`], [`timestamp`], [`fence`], [`trace_str`], [`Grid`], and
//! the [`tensor`], [`pmu`], and [`cache`] modules. The library compiles as a
//! stub on any host target (useful for `rust-analyzer` and IDE tooling);
//! [`MsgBuf`], [`device_slice`], [`scp_shire_base`], [`et_abi::CACHE_LINE`],
//! and the [`tensor_encoding`] module remain available on all targets.

#![no_std]

#[cfg(target_arch = "riscv64")]
use core::arch::asm;
#[cfg(target_arch = "riscv64")]
use core::ptr::{read_volatile, write_volatile};

/// Generate the kernel entry point (`_start`).
///
/// Expands to the naked `_start` every ET-SoC-1 kernel needs: placed in
/// `.text.init` (which the linker script lays down first at the fixed U-mode
/// entry address), it sets the global pointer, calls the kernel's `entry_point`,
/// and returns to firmware via `ecall`. The launch-args pointer arrives in `a0`
/// and passes straight through to `entry_point`'s first argument.
///
/// The kernel binary must define
/// `#[unsafe(no_mangle)] pub extern "C" fn entry_point(args_ptr: usize) -> i64`.
/// Invoke this once at the crate root:
///
/// ```ignore
/// et_kernel::kernel_entry!();
/// ```
///
/// A missing `entry_point` or one with the wrong signature produces a
/// compile-time error, not a silent link-time type mismatch.
#[cfg(target_arch = "riscv64")]
#[macro_export]
macro_rules! kernel_entry {
    () => {
        // Compile-time type assertion: entry_point must have the exact C ABI
        // signature expected by _start. A wrong signature (wrong argument type,
        // wrong return type, unsafe qualifier, or different calling convention)
        // is caught here rather than producing a silent ABI mismatch at link time.
        const _: extern "C" fn(usize) -> i64 = entry_point;

        #[unsafe(naked)]
        #[unsafe(no_mangle)]
        #[unsafe(link_section = ".text.init")]
        pub extern "C" fn _start() -> ! {
            ::core::arch::naked_asm!(
                ".option push",
                ".option norelax",
                "la gp, __global_pointer$",
                ".option pop",
                "call entry_point",
                "li a2, 0",  // KERNEL_RETURN_SUCCESS
                "mv a1, a0", // return value
                "li a0, 8",  // SYSCALL_RETURN_FROM_KERNEL
                "ecall",
                // The return syscall does not come back; should it ever do so,
                // spin rather than execute whatever follows `_start`.
                "1: j 1b",
            )
        }
    };
}

/// Base of the per-hart U-mode trace control-block array
/// (`CM_UMODE_TRACE_CB_BASEADDR`); each entry is 64 bytes.
#[cfg(target_arch = "riscv64")]
pub const CB_BASE: usize = 0x8004_F23000;
#[cfg(target_arch = "riscv64")]
const CB_STRIDE: usize = 64;
#[cfg(target_arch = "riscv64")]
const CB_BASE_PER_HART: usize = 24;
#[cfg(target_arch = "riscv64")]
const CB_SIZE_PER_HART: usize = 32;
#[cfg(target_arch = "riscv64")]
const CB_OFFSET_PER_HART: usize = 36;
#[cfg(target_arch = "riscv64")]
const CB_EVENT_MASK: usize = 44;
#[cfg(target_arch = "riscv64")]
const CB_ENABLE: usize = 57;
/// `TRACE_ENABLE` in the SDK's `enum trace_enable`; `TRACE_DISABLE` is 1.
#[cfg(target_arch = "riscv64")]
const TRACE_ENABLE: u8 = 0;
/// `TRACE_EVENT_STRING`: the `event_mask` bit that enables string entries.
#[cfg(target_arch = "riscv64")]
const TRACE_EVENT_STRING: u32 = 1;
#[cfg(target_arch = "riscv64")]
const TRACE_TYPE_STRING: u16 = 0;
#[cfg(target_arch = "riscv64")]
const ENTRY_HEADER_SIZE: usize = 16;
#[cfg(target_arch = "riscv64")]
const TRACE_STRING_MAX: usize = 512;

/// Current hart ID, from the custom `hartid` CSR (`0xCD0`).
#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub fn hart_id() -> u32 {
    let v: u64;
    // SAFETY: reads a U-mode-accessible CSR with no side effects.
    unsafe { asm!("csrr {0}, 0xcd0", out(reg) v, options(pure, nomem, nostack, preserves_flags)) };
    v as u32
}

/// Current shire ID (`hart_id >> 6`; 64 harts per shire).
#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub fn shire_id() -> u32 {
    hart_id() >> 6
}

/// A cycle timestamp (`hpmcounter3`, CSR `0xC03`) for trace entry headers.
///
/// A read taken within about 10 cycles after the counter passes a multiple of
/// 128 can return the new bits 6:0 with the previous bits 63:7, i.e. exactly
/// 128 cycles low; the RTLMIN-6496 workaround (four reads in a 16-byte-aligned
/// block) does not prevent this. The read is therefore repeated whilst bits
/// 6:0 are below 16, which costs at most 16 cycles. On aifoundry3 this gave no
/// decreases in 14 x 10^6 reads, against about 6 x 10^5 for a single read
/// (`repro/hpmcounter-backwards`). Differences between timestamps should
/// nevertheless saturate.
///
/// The number of reads is bounded by [`TIMESTAMP_MAX_READS`], after which the
/// last value is returned unguarded. A counter that advances once per cycle
/// leaves the guarded range within 16 cycles, well inside the bound; the bound
/// matters only when `hpmcounter3` does not count cycles (firmware may assign
/// another event to `mhpmevent3`, and an emulator may hold the counter
/// constant), in which case an unbounded loop would never return.
#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub fn timestamp() -> u64 {
    let mut value: u64 = 0;
    for _ in 0..TIMESTAMP_MAX_READS {
        // SAFETY: reads a U-mode-accessible performance-counter CSR with no
        // side effects. `nomem` is omitted so that each read is treated as a
        // memory barrier.
        unsafe {
            asm!("csrrs {value}, 0xC03, x0", value = out(reg) value, options(nostack, preserves_flags))
        };
        if value & 127 >= 16 {
            break;
        }
    }
    value
}

/// Upper bound on the reads made by [`timestamp`] whilst bits 6:0 of the
/// counter remain below 16. Each read takes at least one cycle, so 32 reads
/// span at least twice the 16-cycle guarded range of a cycle counter.
#[cfg(target_arch = "riscv64")]
pub const TIMESTAMP_MAX_READS: u32 = 32;

/// Full hardware memory fence (`fence rw, rw`) that also bars compiler
/// reordering. This is an ordering barrier, not an atomic operation.
#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub fn fence() {
    // No `nomem`: the asm is treated as touching memory, so the compiler will
    // not move loads/stores across it either.
    unsafe { asm!("fence rw, rw", options(nostack, preserves_flags)) };
}

/// Base address of `shire`'s 2.5 MB L2 scratchpad
/// (`ETSOC_SCP_GET_SHIRE_ADDR(shire, 0)`): `0x8000_0000 | (shire << 23)`.
#[inline(always)]
pub fn scp_shire_base(shire: u32) -> usize {
    0x8000_0000usize + ((shire as usize) << 23)
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
fn cb_index(hart: u32) -> usize {
    if hart < 2048 {
        hart as usize
    } else {
        (hart - 32) as usize
    }
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
fn align8(n: usize) -> usize {
    (n + 7) & !7
}

/// Write `text` as a NUL-terminated string trace entry for the current hart,
/// as the SDK's `Trace_String` does (reserve via the control block, then write
/// a `trace_string_t`).
///
/// Text longer than `TRACE_STRING_MAX - 1` bytes is truncated; the payload is
/// always NUL-terminated. If the entry does not fit in the remaining space of
/// this hart's trace buffer (`size_per_hart`), it is dropped. The SDK instead
/// wraps to the start of the buffer, which overwrites earlier entries and
/// depends on the buffer header type; dropping is the conservative choice.
///
/// Nothing is written unless the control block has tracing enabled and
/// string events selected, two of the three conditions the SDK's
/// `Trace_String` checks; the third, a log-level filter, has no counterpart
/// because `trace_str` takes no level.
/// On a launch without a trace configuration the firmware sets `enable` to
/// `TRACE_DISABLE` but leaves the buffer address as an earlier launch left it.
/// On hardware, writing through such an address ended the launch in an
/// exception on shire 0, whose hart 0 called this function.
#[cfg(target_arch = "riscv64")]
pub fn trace_str(text: &[u8]) {
    let hid = hart_id();
    let str_len = align8(text.len() + 1).min(TRACE_STRING_MAX);
    let entry_len = ENTRY_HEADER_SIZE + str_len;
    let cb = CB_BASE + cb_index(hid) * CB_STRIDE;
    // SAFETY: the control-block array is at this fixed address whether or not
    // the launch configured tracing; only its contents may be stale.
    let enable = unsafe { read_volatile((cb + CB_ENABLE) as *const u8) };
    let events = unsafe { read_volatile((cb + CB_EVENT_MASK) as *const u32) };
    if enable != TRACE_ENABLE || events & TRACE_EVENT_STRING == 0 {
        return;
    }
    // SAFETY: as above.
    let base = unsafe { read_volatile((cb + CB_BASE_PER_HART) as *const u64) } as usize;
    let size = unsafe { read_volatile((cb + CB_SIZE_PER_HART) as *const u32) } as usize;
    let offset = unsafe { read_volatile((cb + CB_OFFSET_PER_HART) as *const u32) };
    if base == 0 || (offset as usize).saturating_add(entry_len) > size {
        return;
    }
    let head = base + offset as usize;
    // SAFETY: `[head, head + entry_len)` lies within this hart's trace buffer
    // `[base, base + size)`, as checked above.
    unsafe {
        write_volatile(head as *mut u64, timestamp());
        write_volatile((head + 8) as *mut u32, str_len as u32);
        write_volatile((head + 12) as *mut u16, hid as u16);
        write_volatile((head + 14) as *mut u16, TRACE_TYPE_STRING);
        let s = (head + ENTRY_HEADER_SIZE) as *mut u8;
        let mut i = 0;
        while i < str_len {
            // The final byte is always NUL, so a truncated string remains
            // terminated.
            let byte = if i < text.len() && i + 1 < str_len {
                text[i]
            } else {
                0
            };
            write_volatile(s.add(i), byte);
            i += 1;
        }
        write_volatile(
            (cb + CB_OFFSET_PER_HART) as *mut u32,
            offset + entry_len as u32,
        );
    }
}

/// A fixed-capacity stack buffer for composing trace messages without `alloc`.
pub struct MsgBuf {
    buf: [u8; 192],
    len: usize,
}

impl Default for MsgBuf {
    fn default() -> Self {
        Self::new()
    }
}

impl MsgBuf {
    pub fn new() -> Self {
        MsgBuf {
            buf: [0; 192],
            len: 0,
        }
    }

    /// Append raw text (truncated if the buffer fills).
    pub fn str(&mut self, s: &[u8]) -> &mut Self {
        let mut i = 0;
        while i < s.len() && self.len < self.buf.len() {
            self.buf[self.len] = s[i];
            self.len += 1;
            i += 1;
        }
        self
    }

    /// Append a decimal integer.
    pub fn u64(&mut self, mut v: u64) -> &mut Self {
        let mut tmp = [0u8; 20];
        let mut c = 0;
        loop {
            tmp[c] = b'0' + (v % 10) as u8;
            v /= 10;
            c += 1;
            if v == 0 {
                break;
            }
        }
        while c > 0 && self.len < self.buf.len() {
            c -= 1;
            self.buf[self.len] = tmp[c];
            self.len += 1;
        }
        self
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

/// Cache-line size in bytes. Per-hart outputs are placed one-per-line so that
/// distinct harts never write the same line: false sharing silently corrupts
/// data on this software-coherent architecture. Defined once in `et-abi` and
/// shared with the host, so the two sides cannot disagree on the stride.
pub use et_abi::CACHE_LINE;

/// A hart's view of an SPMD launch: its identity within `n_harts` participants.
///
/// The safety story of the reduction demo lives here. A kernel body, given a
/// `Grid`, can obtain only *its own* disjoint slice of the input and *its own*
/// output cell; it has no way to name another hart's data, so cross-hart data
/// races are unrepresentable in the (safe) kernel body. The small `unsafe`
/// boundary that turns device addresses into slices is confined to this module.
#[cfg(target_arch = "riscv64")]
pub struct Grid {
    hart: u32,
    n_harts: u32,
}

#[cfg(target_arch = "riscv64")]
impl Grid {
    /// Build from the current hart's id and the number of participating harts.
    pub fn new(n_harts: u32) -> Self {
        Grid {
            hart: hart_id(),
            n_harts,
        }
    }

    pub fn hart(&self) -> u32 {
        self.hart
    }

    pub fn n_harts(&self) -> u32 {
        self.n_harts
    }

    /// Whether this hart participates (the launch runs every hart of the shire,
    /// so surplus harts opt out).
    pub fn active(&self) -> bool {
        self.hart < self.n_harts
    }

    /// This hart's half-open element range of a length-`n` domain: contiguous,
    /// disjoint across harts, and together covering all of `[0, n)` (a balanced
    /// split, the first `n % n_harts` harts taking one extra element). An
    /// inactive hart receives the empty range `[n, n)`.
    fn range(&self, n: usize) -> (usize, usize) {
        if !self.active() {
            return (n, n);
        }
        let h = self.hart as usize;
        let p = (self.n_harts as usize).max(1);
        let base = n / p;
        let rem = n % p;
        let start = h * base + h.min(rem);
        let len = base + if h < rem { 1 } else { 0 };
        (start, start + len)
    }

    /// Borrow this hart's disjoint sub-slice of `data` (empty for an inactive
    /// hart).
    pub fn my_slice<'a, T>(&self, data: &'a [T]) -> &'a [T] {
        let (start, end) = self.range(data.len());
        &data[start..end]
    }

    /// Borrow this hart's own output cell from an array of one cache-line-padded
    /// `T` per hart based at device address `base`.
    ///
    /// # Panics
    /// If this hart is not [`active`](Self::active): its cell would lie beyond
    /// the `n_harts` cells the caller allocated.
    ///
    /// # Safety
    /// `base` must be aligned for `T` and address at least
    /// `n_harts * CACHE_LINE` writable bytes of device memory. Disjointness
    /// across harts is guaranteed by construction (distinct `hart` ids map to
    /// distinct cache lines, and `T` fits within one line).
    pub unsafe fn output_cell<'a, T>(&self, base: usize) -> &'a mut T {
        const { assert!(core::mem::size_of::<T>() <= CACHE_LINE) };
        assert!(self.active(), "output_cell on an inactive hart");
        unsafe { &mut *((base + self.hart as usize * CACHE_LINE) as *mut T) }
    }
}

/// `asm!` for instructions that write the FP register file behind the
/// compiler's back: the tensor FMA family and TensorRecv, `tensor_wait` (which
/// completes such writes), and the PS SIMD instructions.
///
/// With the F extension present (`cfg(et_fp_registers)`, set by `build.rs`)
/// the compiler may allocate f0..f31 for its own values; every FP register is
/// therefore declared clobbered, so no compiler value is assumed to survive the
/// instruction. The clobbers cannot protect a
/// value the compiler places in an FP register *between* an asynchronous FMA
/// and its `tensor_wait`: code in that window must not use floating point.
#[cfg(all(target_arch = "riscv64", et_fp_registers))]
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

/// Without the F extension the compiler never uses FP registers, so no
/// clobbers are required.
#[cfg(all(target_arch = "riscv64", not(et_fp_registers)))]
macro_rules! fp_asm {
    ($($body:tt)*) => {
        core::arch::asm!($($body)*)
    };
}

/// Tensor-extension intrinsics, all encoded as RISC-V `csrrw` writes (PRM Ch. 9).
///
/// **Load**: [`tensor::tensor_load`], [`tensor::tensor_load_b`],
/// [`tensor::tensor_load_interleave16`], [`tensor::tensor_load_transpose32`],
/// [`tensor::tensor_load_l2`].
/// **FMA (fp32)**: [`tensor::fma32_xs`] + [`tensor::tensor_fma32`].
/// **FMA (fp16 -> fp32)**: [`tensor::fma16a32_xs`] + [`tensor::tensor_fma16a32`]
/// (CSR 0x801, bits 3:1 = 001).
/// **GEMM (int8 -> int32)**: [`tensor::ima8a32_xs`] + [`tensor::tensor_ima8a32`]
/// (CSR 0x801, bits 3:1 = 011; `DST` selects FP-register or TenC output).
/// **Store (from FP regs)**: [`tensor::tensor_store`].
/// **Store (from scratchpad)**: [`tensor::tensor_store_from_scp`]
/// (CSR 0x87F, bit 48 = 1; reads L1 scratchpad lines directly to DRAM).
/// **Reduction**: [`tensor::tensor_send`] / [`tensor::tensor_recv`]
/// (CSR 0x800; hart-to-hart FP register exchange with optional combine via
/// [`tensor::ReduceFunct`]).
/// **Synchronisation**: [`tensor::tensor_wait`] / [`tensor::TensorEvent`].
#[cfg(target_arch = "riscv64")]
pub mod tensor;

/// Performance Monitoring Unit (PMU) counter API.
///
/// Provides [`pmu::pmu_read`] (reads `hpmcounterN` in U-mode), the
/// [`pmu::PmuEvent`] Minion-level event-code enum, and the
/// [`pmu::NeighborhoodEvent`] neighbourhood-level event-code enum for
/// characterising tensor kernel and memory-system behaviour.
#[cfg(target_arch = "riscv64")]
pub mod pmu;

/// L1 cache management for software-coherent cross-hart sharing.
///
/// Provides [`cache::cache_writeback`], [`cache::cache_invalidate`], and
/// [`cache::cache_flush`] for flushing and invalidating L1 data cache lines
/// by virtual address and byte length. Lower-level `_to` variants accept an
/// explicit [`cache::CacheDest`] when targeting L2 or L3 rather than DDR.
///
/// All functions use the `flush_va` (CSR `0x8BF`) and `evict_va` (CSR
/// `0x89F`) hardware operations as documented in the Ainekko SDK
/// `cacheops.h`.
#[cfg(target_arch = "riscv64")]
pub mod cache;

/// Pure operand encodings of the cache management operations.
///
/// Holds [`cache_encoding::CacheDest`], [`cache_encoding::cache_op_value`]
/// and [`cache_encoding::line_count`]. The module contains no inline assembly
/// and is available on every target, so that its unit tests run under a host
/// `cargo test`. The RISC-V-only [`cache`] module re-exports `CacheDest`.
pub mod cache_encoding;

/// Pure `xs` operand encodings of the tensor instructions.
///
/// Holds the field-packing builders ([`tensor_encoding::tensor_load_xs`],
/// [`tensor_encoding::fma32_xs`], ...) and the [`tensor_encoding::TensorEvent`]
/// and [`tensor_encoding::ReduceFunct`] enums. The module contains no inline
/// assembly and is available on every target, so that its unit tests check
/// each encoding against the PRM field tables under a host `cargo test`. The
/// RISC-V-only [`tensor`] module re-exports every item.
pub mod tensor_encoding;

/// Packed-single (PS) SIMD intrinsics for 256-bit FP registers.
///
/// Provides [`simd::broadcast_ps_bits`], [`simd::broadcast_ps`],
/// [`simd::fmul_ps_row`], [`simd::scale_c_row`], the packed load and store
/// [`simd::load_ps`] and [`simd::store_ps`], the C-tile transfers
/// [`simd::load_c_tile`] and [`simd::store_c_tile`], the transcendental
/// approximations [`simd::fexp_ps`], [`simd::flog_ps`] and [`simd::frcp_ps`],
/// and the register-to-register arithmetic [`simd::fadd_ps`],
/// [`simd::fsub_ps`], [`simd::fmul_ps`], [`simd::fmax_ps`], [`simd::fmin_ps`]
/// and [`simd::fmadd_ps`], whose register numbers are const generics so that
/// each call compiles to a single instruction. The encodings are taken from
/// `esperanto-opc.h` in the ET-SoC-1 binutils fork. Requires a target with the
/// F extension (`riscv64imac-unknown-none-elf` with `-C target-feature=+f`; see
/// `build.rs`); without it the module is empty. The `FBCX.PS` and `FMUL.PS`
/// encodings were hardware-verified on aifoundry3 (2026-09-18) with all 1024
/// Minions.
pub mod simd;

/// View `n` elements of type `T` at device address `addr` as a shared slice.
///
/// # Safety
/// `addr` must point to `n` valid, aligned, initialised `T` that outlive the
/// returned borrow and are not mutated through another path meanwhile.
pub unsafe fn device_slice<'a, T>(addr: usize, n: usize) -> &'a [T] {
    unsafe { core::slice::from_raw_parts(addr as *const T, n) }
}

/// Compile-time checks for items that must remain available on non-RISC-V
/// hosts. These verify that the host-compilable API surface is intact after
/// any future changes to the cfg gates in this file.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msgbuf_available_on_host() {
        let mut b = MsgBuf::new();
        b.str(b"et-k-rs").u64(42);
        assert_eq!(b.as_slice(), b"et-k-rs42");
    }

    #[test]
    fn scp_shire_base_arithmetic() {
        assert_eq!(scp_shire_base(0), 0x8000_0000);
        assert_eq!(scp_shire_base(1), 0x8000_0000 + (1 << 23));
    }
}
