//! Rolling prefetch of a read-only stream into L2.
//!
//! A [`RollingPrefetch`] follows the loads of one contiguous range: the
//! loop calls [`RollingPrefetch::advance`] with its position at chosen
//! points (a block of columns of a matrix-vector product, 16 dimensions of
//! a key block in attention), and the lines up to at least `lead` bytes
//! beyond that position are requested by PrefetchVA (CSR 0x81F) to L2, in
//! prefetches of [`PREFETCH_MAX_LINES`]. Each prefetch is of 16 lines
//! unless fewer remain, so that a lead `L` keeps between `L` and `L + 1024`
//! bytes requested ahead of the loads. The hart never waits for a
//! prefetch; the range must not be written while one may be in flight.

use et_kernel::cache::CacheDest;

use crate::LINE;
use crate::isa::{PREFETCH_MAX_LINES, prefetch_va};

/// Rolling L2 prefetch of the range `[start, end)` (see the module
/// documentation).
pub(crate) struct RollingPrefetch {
    /// Address of the first line not yet requested.
    next: usize,
    /// End of the last whole line of the range; zero, as `next`, when the
    /// prefetch is disabled.
    end: usize,
    /// Bytes beyond the position of the loads to which lines are requested.
    lead: usize,
}

impl RollingPrefetch {
    /// A prefetch that requests nothing.
    pub(crate) const fn disabled() -> Self {
        Self {
            next: 0,
            end: 0,
            lead: 0,
        }
    }

    /// The prefetch of `[start, end)` with lead `lead` bytes, zero for
    /// none, after the prefetches of the first lead.
    ///
    /// # Safety
    /// The line at `start & !63` and every line of `[start, end)` must lie
    /// in cacheable memory that the hart may read.
    #[inline(always)]
    pub(crate) unsafe fn start(start: usize, end: usize, lead: usize) -> Self {
        let mut prefetch = if lead == 0 {
            Self::disabled()
        } else {
            Self {
                next: start & !(LINE - 1),
                end: end & !(LINE - 1),
                lead,
            }
        };
        // SAFETY: per the caller.
        unsafe { prefetch.advance(start) };
        prefetch
    }

    /// Requests the lines up to at least `lead` bytes beyond `position`, or
    /// to the end of the range, in prefetches of up to 16 lines; with the
    /// prefetch disabled, `next = end = 0` and nothing is issued.
    ///
    /// # Safety
    /// As for [`RollingPrefetch::start`].
    #[inline(always)]
    pub(crate) unsafe fn advance(&mut self, position: usize) {
        let target = (position + self.lead).min(self.end);
        while self.next < target {
            let lines = ((self.end - self.next) / LINE).min(PREFETCH_MAX_LINES);
            // SAFETY: `next` is line-aligned and `next + 64 * lines <= end`,
            // so the lines lie within the range, per the caller.
            unsafe { prefetch_va(CacheDest::L2, self.next, lines) };
            self.next += lines * LINE;
        }
    }

    /// Requests every remaining line of the range.
    ///
    /// # Safety
    /// As for [`RollingPrefetch::start`].
    #[inline(always)]
    pub(crate) unsafe fn finish(&mut self) {
        // SAFETY: per the caller; the target `end + lead` is bounded by
        // `end`.
        unsafe { self.advance(self.end) };
    }
}
