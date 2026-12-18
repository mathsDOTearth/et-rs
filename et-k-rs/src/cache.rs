//! Cache management operations for the ET-SoC-1 Minion processor.
//!
//! The ET-SoC-1 implements a software-coherent memory model: the RISC-V
//! `fence` instruction orders CPU-visible stores but does not flush dirty L1
//! data cache lines to L2 or DDR. Cross-hart, cross-shire, and host-visible
//! coherence therefore require explicit cache management via dedicated CSRs.
//!
//! # Cache hierarchy
//!
//! Each Minion core has a private L1 data cache with 64-byte lines. The L2
//! is shared among all Minions in a shire (512 KB on aifoundry3). The L3 is
//! shared across all compute shires (32 MB on aifoundry3). Host DMA reads
//! bypass all Minion caches and observe only DDR.
//!
//! # Producer/consumer protocol
//!
//! Per PRM Section 8.1.3, software must `fence` before a cache op (to commit
//! all prior CPU stores to L1) and issue `TensorWait(CacheOp)` after (to
//! guarantee the op completed before any subsequent memory access to the
//! affected lines). Every public function below issues both itself, so the
//! caller need not (an additional caller-side `fence` is harmless).
//!
//! ```text
//! // Hart A (producer):
//! // ... write data ...
//! unsafe { cache_writeback(ptr as usize, len); }  // fence + flush L1 to DDR + TensorWait
//!
//! // <synchronisation, e.g. via a shared flag + fence on both sides>
//!
//! // Hart B (consumer):
//! unsafe { cache_invalidate(ptr as usize, len); }  // fence + evict L1..L3 + TensorWait
//! // ... read data ...
//! ```
//!
//! # Eviction semantics
//!
//! `evict_va` is not a discard. Per PRM Section 8.4 it writes back the line if
//! it is dirty and then invalidates it in every level from L1 up to, but not
//! including, the destination level. Consequently:
//!
//! - [`cache_invalidate`](crate::cache::cache_invalidate) and
//!   [`cache_flush`](crate::cache::cache_flush) have identical effect; both
//!   names are retained so that call sites state their intent.
//! - A consumer must not hold dirty lines in a region that another hart is
//!   producing: invalidating such a line writes the consumer's stale copy back
//!   over the producer's data. Consumer-side buffers should be read-only
//!   between the synchronisation point and the invalidation.
//! - With [`CacheDest::L1`](crate::cache::CacheDest::L1) as the destination,
//!   both `evict_va` and `flush_va` are no-ops.
//!
//! # Cache levels
//!
//! The high-level functions [`cache_writeback`](crate::cache::cache_writeback), [`cache_invalidate`](crate::cache::cache_invalidate), and
//! [`cache_flush`](crate::cache::cache_flush) propagate to main memory ([`CacheDest::Mem`](crate::cache::CacheDest::Mem)), which is the
//! safest choice for cross-shire and host-DMA coherence. The lower-level
//! `_to` variants accept an explicit [`CacheDest`](crate::cache::CacheDest) for intra-shire operations
//! that need only reach L2.
//!
//! # L2 scratchpad addresses
//!
//! Per PRM Chapter 8 (`evict_va` and `flush_va`), an operation on an address
//! in the L2 scratchpad with destination L3 or memory raises a bus-error
//! interrupt. The high-level functions always use
//! [`CacheDest::Mem`](crate::cache::CacheDest::Mem) and must therefore not be
//! applied to scratchpad addresses, such as those returned by
//! [`scp_shire_base`](crate::scp_shire_base). The same applies to the `_to`
//! variants with destination L3 or memory; the PRM states no fault for
//! destination L2, but neither does it define the effect on a scratchpad
//! line, so no cache operation is applied to scratchpad addresses in this
//! crate. Bus errors raised by cache operations are imprecise (PRM Section
//! 8.1.2): the number of further transactions completed after the faulting
//! one is undefined.

use core::arch::asm;

// ---------------------------------------------------------------------------
// CSR addresses (cacheops.h, Ainekko SDK)
// ---------------------------------------------------------------------------

/// `evict_va` CSR: evicts cache lines by virtual address up to a target level.
pub const CSR_EVICT_VA: u16 = 0x89F;
/// `flush_va` CSR: writes back dirty cache lines by virtual address to a target level.
pub const CSR_FLUSH_VA: u16 = 0x8BF;

// ---------------------------------------------------------------------------
// Encodings (host-testable; see `cache_encoding`)
// ---------------------------------------------------------------------------

pub use crate::cache_encoding::CacheDest;
use crate::cache_encoding::{
    CACHE_OP_LINE_BYTES, CACHE_OP_MAX_LINES, CACHE_OP_X31, cache_op_value, line_count,
};

// ---------------------------------------------------------------------------
// Hardware primitives
// ---------------------------------------------------------------------------

/// Issues a single `evict_va` CSR write (CSR `0x89F`).
///
/// Evicts `hw_count + 1` cache lines starting at `line_addr` (64-byte
/// aligned), using a stride of 64 bytes per hardware iteration. The
/// hardware reads x31 (t6) implicitly at the moment of the CSR write; this
/// function loads t6 = 64 (stride=64, id=0) immediately before the
/// instruction to satisfy that dependency.
///
/// The value written is [`cache_op_value`]; x31 holds [`CACHE_OP_X31`]
/// (stride 64, ID 0).
///
/// # Safety
/// `line_addr` must be 64-byte aligned. `hw_count` must be in `0..=15`.
#[inline(always)]
unsafe fn evict_va_hw(dst: CacheDest, line_addr: usize, hw_count: u64) {
    let csr_enc = cache_op_value(dst, line_addr as u64, hw_count);
    // Omit `nomem`: the asm is treated as a memory barrier; the compiler will
    // not move loads/stores across it.
    unsafe {
        asm!(
            "mv t6, {x31val}",
            "csrw 0x89f, {csr_enc}",
            x31val  = in(reg) CACHE_OP_X31,
            csr_enc = in(reg) csr_enc,
            out("x31") _,
            options(nostack, preserves_flags),
        );
    }
}

/// Issues a single `flush_va` CSR write (CSR `0x8BF`).
///
/// Writes back `hw_count + 1` dirty cache lines to `dst`; the lines remain
/// cached as clean. All parameters and the CSR field layout are identical to
/// [`evict_va_hw`], differing only in the CSR address.
///
/// # Safety
/// `line_addr` must be 64-byte aligned. `hw_count` must be in `0..=15`.
#[inline(always)]
unsafe fn flush_va_hw(dst: CacheDest, line_addr: usize, hw_count: u64) {
    let csr_enc = cache_op_value(dst, line_addr as u64, hw_count);
    unsafe {
        asm!(
            "mv t6, {x31val}",
            "csrw 0x8bf, {csr_enc}",
            x31val  = in(reg) CACHE_OP_X31,
            csr_enc = in(reg) csr_enc,
            out("x31") _,
            options(nostack, preserves_flags),
        );
    }
}

/// Waits for all outstanding cache operations to complete.
///
/// Issues `TensorWait(ID=6)` (CSR `0x830`, xs bits \[3:0\] = 6), which stalls
/// the hart until every previously issued `evict_va` and `flush_va` has
/// completed. Prefetches and TensorLoadL2Scp signal other events (see
/// [`TensorEvent`](crate::tensor_encoding::TensorEvent)). Required after any
/// cache management instruction and before any subsequent memory access to the
/// affected cache lines (PRM Table 9-2, event code 6; PRM Section 8.1.3).
#[inline(always)]
fn wait_cacheops() {
    // Only compiled for the device target; host-side unit tests see a no-op.
    #[cfg(target_arch = "riscv64")]
    // SAFETY: csrrw to the U-mode-accessible TensorWait CSR (0x830) with
    // EVENT=6 stalls the hart until cache ops complete; no memory effects
    // other than the ordering it enforces.
    unsafe {
        asm!(
            "csrrw x0, 0x830, {xs}",
            xs = in(reg) 6_u64,
            options(nostack, preserves_flags),
        );
    }
}

// ---------------------------------------------------------------------------
// Range helpers
// ---------------------------------------------------------------------------

/// Evicts all cache lines in `[addr, addr + len)` to `dst`, in batches of 16.
///
/// The hardware field `hw_count` is 0-indexed (0 = 1 line, 15 = 16 lines).
/// Each batch issues one `evict_va` CSR write covering `batch` lines.
#[inline]
fn do_evict(dst: CacheDest, addr: usize, len: usize) {
    let n = line_count(addr, len);
    if n == 0 {
        return;
    }
    let mut line = addr & !(CACHE_OP_LINE_BYTES - 1);
    let mut rem = n;
    while rem > 0 {
        let batch = rem.min(CACHE_OP_MAX_LINES);
        // SAFETY: `line` is 64-byte aligned; `batch - 1` is in 0..=15.
        unsafe {
            evict_va_hw(dst, line, (batch - 1) as u64);
        }
        line += batch * CACHE_OP_LINE_BYTES;
        rem -= batch;
    }
}

/// Writes back all dirty cache lines in `[addr, addr + len)` to `dst`,
/// in batches of 16.
#[inline]
fn do_flush(dst: CacheDest, addr: usize, len: usize) {
    let n = line_count(addr, len);
    if n == 0 {
        return;
    }
    let mut line = addr & !(CACHE_OP_LINE_BYTES - 1);
    let mut rem = n;
    while rem > 0 {
        let batch = rem.min(CACHE_OP_MAX_LINES);
        // SAFETY: `line` is 64-byte aligned; `batch - 1` is in 0..=15.
        unsafe {
            flush_va_hw(dst, line, (batch - 1) as u64);
        }
        line += batch * CACHE_OP_LINE_BYTES;
        rem -= batch;
    }
}

// ---------------------------------------------------------------------------
// Public API - high-level (always targets main memory)
// ---------------------------------------------------------------------------

/// Writes back dirty L1 cache lines in `[addr, addr + len)` to main memory.
///
/// Issues `flush_va` for every covered line, then stalls via `TensorWait(6)`
/// until all writeback traffic has reached DDR. After this call, the flushed
/// data is visible to host DMA and to other shires reading from DDR.
/// The lines remain cached as clean.
///
/// A [`crate::fence`] is issued first to commit all prior CPU stores to L1
/// (PRM Section 8.1.3).
///
/// Equivalent to [`cache_writeback_to`]`(CacheDest::Mem, addr, len)`.
///
/// # Safety
/// `addr` must be a valid virtual address; `[addr, addr + len)` must lie
/// within device memory accessible to this hart. The range must not lie in the L2 scratchpad: the operation targets
/// memory, which raises a bus-error interrupt there (see the module
/// documentation).
#[inline]
pub unsafe fn cache_writeback(addr: usize, len: usize) {
    crate::fence();
    do_flush(CacheDest::Mem, addr, len);
    wait_cacheops();
}

/// Evicts the cache lines in `[addr, addr + len)` from L1, L2 and L3.
///
/// Issues `evict_va` for every covered line, then stalls via `TensorWait(6)`
/// until all eviction traffic is complete. Dirty lines are written back to DDR
/// before being invalidated; clean lines are invalidated. Subsequent loads to
/// the range will fetch fresh data from DDR. Issue on the consumer side of a cross-hart or
/// host-DMA coherence protocol after receiving the producer's synchronisation
/// signal and before reading the produced data.
///
/// A [`crate::fence`] is issued first (PRM Section 8.1.3).
///
/// Equivalent to [`cache_invalidate_to`]`(CacheDest::Mem, addr, len)`.
///
/// # Safety
/// `addr` must be a valid virtual address; `[addr, addr + len)` must lie
/// within device memory accessible to this hart. Any dirty line in the range
/// is written back, overwriting whatever another hart has since stored to
/// DDR at that address; the calling hart must not have written to the range
/// since it was last written back. The range must not lie in the L2 scratchpad: the operation targets
/// memory, which raises a bus-error interrupt there (see the module
/// documentation).
#[inline]
pub unsafe fn cache_invalidate(addr: usize, len: usize) {
    crate::fence();
    do_evict(CacheDest::Mem, addr, len);
    wait_cacheops();
}

/// Writes back, then invalidates, the cache lines in `[addr, addr + len)`
/// in L1, L2 and L3.
///
/// Issues `evict_va` for every covered line, then stalls via `TensorWait(6)`.
/// Eviction writes back dirty lines before invalidating them (PRM Section
/// 8.4), so a single pass suffices and the effect is identical to
/// [`cache_invalidate`]. Use when the calling hart has dirty data to publish
/// and will subsequently reread the range after another hart updates it.
///
/// A [`crate::fence`] is issued first (PRM Section 8.1.3).
///
/// # Safety
/// `addr` must be a valid virtual address; `[addr, addr + len)` must lie
/// within device memory accessible to this hart. The range must not lie in the L2 scratchpad: the operation targets
/// memory, which raises a bus-error interrupt there (see the module
/// documentation).
#[inline]
pub unsafe fn cache_flush(addr: usize, len: usize) {
    crate::fence();
    do_evict(CacheDest::Mem, addr, len);
    wait_cacheops();
}

// ---------------------------------------------------------------------------
// Public API - lower-level (explicit destination)
// ---------------------------------------------------------------------------

/// Writes back dirty cache lines in `[addr, addr + len)` to `dst`.
///
/// Lower-level variant of [`cache_writeback`] with an explicit destination.
/// Issues `fence`, `flush_va`, then `TensorWait(6)`. Pass [`CacheDest::L2`] to make
/// data visible to other Minions in the same shire without propagating to DDR.
///
/// # Safety
/// Same constraints as [`cache_writeback`], except that the scratchpad
/// restriction applies only when `dst` is L3 or memory.
#[inline]
pub unsafe fn cache_writeback_to(dst: CacheDest, addr: usize, len: usize) {
    crate::fence();
    do_flush(dst, addr, len);
    wait_cacheops();
}

/// Invalidates cache lines in `[addr, addr + len)`, evicting to `dst`.
///
/// Lower-level variant of [`cache_invalidate`] with an explicit destination.
/// Issues `fence`, `evict_va`, then `TensorWait(6)`. Lines are written back
/// if dirty and invalidated in every level below `dst`; [`CacheDest::L2`]
/// therefore affects only L1, and [`CacheDest::L1`] is a no-op.
///
/// # Safety
/// Same constraints as [`cache_invalidate`], except that the scratchpad
/// restriction applies only when `dst` is L3 or memory.
#[inline]
pub unsafe fn cache_invalidate_to(dst: CacheDest, addr: usize, len: usize) {
    crate::fence();
    do_evict(dst, addr, len);
    wait_cacheops();
}
