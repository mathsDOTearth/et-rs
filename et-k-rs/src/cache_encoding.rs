//! Pure operand encodings of the ET-SoC-1 cache management operations.
//!
//! `evict_va` (CSR `0x89F`) and `flush_va` (CSR `0x8BF`) are `csrw` writes
//! whose behaviour is fixed by the 64-bit value written and by the stride in
//! x31. The items in this module compute those values and contain no inline
//! assembly, so the module compiles on every target and its unit tests run
//! under a host `cargo test`. The issuing wrappers in [`cache`](crate::cache)
//! (RISC-V only) call these functions and re-export [`CacheDest`](crate::cache_encoding::CacheDest).

/// Bytes per L1 cache line; the stride of one hardware iteration.
pub const CACHE_OP_LINE_BYTES: usize = 64;

/// Largest number of lines one `evict_va` or `flush_va` covers (the
/// four-bit count field holds `lines - 1`).
pub const CACHE_OP_MAX_LINES: usize = 16;

/// `VA[47:6]` field of the cache operation value.
pub const CACHE_OP_ADDR_FIELD: u64 = 0x0000_FFFF_FFFF_FFC0;

/// x31 value of every cache operation issued by [`cache`](crate::cache):
/// stride 64 bytes (bits 47:6), ID 0 (bit 0).
pub const CACHE_OP_X31: u64 = CACHE_OP_LINE_BYTES as u64;

/// Target cache hierarchy level for cache management operations.
///
/// Specifies how far up the cache hierarchy a writeback or eviction
/// propagates. Use [`Mem`](CacheDest::Mem) for host-DMA visibility;
/// [`L2`](CacheDest::L2) to make data visible to other Minions in the same
/// shire without a full writeback to DDR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum CacheDest {
    /// L1 itself. The hardware treats `evict_va` and `flush_va` with this
    /// destination as no-ops (PRM Section 8.4); provided for completeness.
    L1 = 0,
    /// Propagate to the shire-local L2 shared cache.
    L2 = 1,
    /// Propagate to the globally shared L3 cache.
    L3 = 2,
    /// Propagate to main memory (DDR); required for host DMA visibility.
    Mem = 3,
}

/// Returns the value written to `evict_va` or `flush_va`, which share one
/// layout (cacheops.h):
///
/// - \[63\]: `use_tmask` = 0
/// - \[59:58\]: `dst` (`CacheDest` discriminant)
/// - \[47:6\]: VA bits \[47:6\] of the first line
/// - \[3:0\]: `hw_count`, the number of lines minus one (0..=15)
///
/// Each field is masked to its width, so that an out-of-range `hw_count`
/// or an unaligned `line_addr` cannot corrupt a neighbouring field.
#[must_use]
#[inline]
pub const fn cache_op_value(dst: CacheDest, line_addr: u64, hw_count: u64) -> u64 {
    ((dst as u64 & 0x3) << 58) | (line_addr & CACHE_OP_ADDR_FIELD) | (hw_count & 0xF)
}

/// Returns the number of 64-byte cache lines covering `[addr, addr + len)`.
///
/// A partially covered first or last line counts as a whole line: the
/// first line begins at `addr & !63`.
#[must_use]
#[inline]
pub const fn line_count(addr: usize, len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let line_start = addr & !(CACHE_OP_LINE_BYTES - 1);
    let line_end = (addr + len + CACHE_OP_LINE_BYTES - 1) & !(CACHE_OP_LINE_BYTES - 1);
    (line_end - line_start) / CACHE_OP_LINE_BYTES
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_count_zero_len() {
        assert_eq!(line_count(0x1000, 0), 0);
    }

    #[test]
    fn line_count_aligned_exact() {
        // Exactly 1, 2, 3 cache lines starting at a 64-byte boundary.
        assert_eq!(line_count(0x100, 64), 1);
        assert_eq!(line_count(0x100, 128), 2);
        assert_eq!(line_count(0x100, 192), 3);
    }

    #[test]
    fn line_count_unaligned_addr_single_line() {
        // 0x110..0x140 lies wholly within the line 0x100..0x140.
        assert_eq!(line_count(0x110, 48), 1);
    }

    #[test]
    fn line_count_unaligned_addr_two_lines() {
        // 0x110..0x150 crosses the 0x140 boundary.
        assert_eq!(line_count(0x110, 64), 2);
    }

    #[test]
    fn line_count_one_byte_past_boundary() {
        assert_eq!(line_count(0x100, 65), 2);
    }

    #[test]
    fn cache_dest_discriminants() {
        assert_eq!(CacheDest::L1 as u64, 0);
        assert_eq!(CacheDest::L2 as u64, 1);
        assert_eq!(CacheDest::L3 as u64, 2);
        assert_eq!(CacheDest::Mem as u64, 3);
    }

    #[test]
    fn cache_op_value_fields() {
        let addr = 0x0000_8000_0001_0000_u64;
        let value = cache_op_value(CacheDest::Mem, addr, 15);
        assert_eq!(value, (3 << 58) | addr | 15);
        assert_eq!(cache_op_value(CacheDest::L2, addr, 7), (1 << 58) | addr | 7);
        assert_eq!(cache_op_value(CacheDest::L1, addr, 0), addr);
    }

    #[test]
    fn cache_op_value_masks_out_of_range_fields() {
        // Bits 5:0 of the address and bits above 47 are discarded; a count
        // above 15 is confined to bits 3:0.
        let value = cache_op_value(CacheDest::L3, 0xFFFF_0000_0000_107F, 0x13);
        assert_eq!(value, (2 << 58) | 0x1040 | 0x3);
        assert_eq!(value & (1 << 63), 0);
    }

    #[test]
    fn x31_is_stride_64_id_0() {
        assert_eq!(CACHE_OP_X31, 64);
        assert_eq!(CACHE_OP_X31 & 1, 0);
    }
}
