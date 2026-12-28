//! Polling of a flag that another Minion raises in L3, shared by the kernel
//! images of this crate.
//!
//! A poll invalidates the line of the flag to L3 and reads it. When many
//! harts poll without a pause the flags of one Minion's shire, whose work
//! is not yet complete, that work can be delayed by hundreds of millions of
//! cycles: with one chunk of an attention over 4000 positions started late,
//! 20 of 48 launches with f32 caches stalled for 0.5 to 1.3 s under
//! continuous polling, and none of 48 with a pause of 1024 cycles between
//! polls (aifoundry3, the `attention_timing` example of et-llm-rs). A
//! failed poll is therefore followed by a pause without memory accesses.
//!
//! A flag is raised by a global atomic swap, performed in L3, and not by a
//! store and a write-back. During a pause the poller's L1 cache retains a
//! copy of the line, which the next poll evicts; no cache of the raiser then
//! holds a modified copy that the eviction could meet.

use core::arch::asm;

use et_kernel::timestamp;

/// Cycles after which a flag is taken never to be raised: about 3.6 s at
/// 600 MHz. Every flag is raised by a worker that does not itself wait, so
/// the bound is reached only if a worker does not run.
const TIMEOUT_CYCLES: u64 = 1 << 31;
/// Longest pause between two polls, in cycles.
const LONGEST_PAUSE_CYCLES: u64 = 1024;
/// The pause is the time already waited divided by this, up to
/// [`LONGEST_PAUSE_CYCLES`], so that a short wait is prolonged by about a
/// quarter at most, and a long one by at most the longest pause.
const WAIT_PER_PAUSE: u64 = 4;

/// Raises a flag: stores `epoch` at `flag` in L3 (`amoswapg.w`; PRM, "Atomic
/// swap global word").
///
/// # Safety
/// `flag` must be the aligned address of a writable u32 whose line no cache
/// holds modified, and the data that the flag announces must have been
/// written back to L3, and the write-back awaited.
#[inline(always)]
pub unsafe fn raise_flag(flag: usize, epoch: u32) {
    // SAFETY: per the caller. The value replaced is discarded.
    unsafe {
        asm!(
            ".insn r 0x3b, 2, 0x05, {replaced}, {flag}, {epoch}",
            replaced = out(reg) _,
            flag = in(reg) flag,
            epoch = in(reg) epoch,
            options(nostack),
        );
    }
}

/// Returns whether a flag polled since `start` may still be awaited.
pub fn within_timeout(start: u64) -> bool {
    // timestamp() guards against the late carry of hpmcounter3; the
    // difference saturates regardless.
    timestamp().saturating_sub(start) <= TIMEOUT_CYCLES
}

/// After a failed poll of a flag polled since `start`: pauses, without
/// accessing memory, and returns `true` if the flag is to be polled again,
/// or `false` once the timeout has elapsed. Uses no floating point.
pub fn pause_before_next_poll(start: u64) -> bool {
    if !within_timeout(start) {
        return false;
    }
    let paused_from = timestamp();
    let pause = (paused_from.saturating_sub(start) / WAIT_PER_PAUSE).min(LONGEST_PAUSE_CYCLES);
    while timestamp().saturating_sub(paused_from) < pause {}
    true
}
