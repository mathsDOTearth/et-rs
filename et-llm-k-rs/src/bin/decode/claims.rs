//! Counters in L3 from which the workers of a product claim its pool
//! (`et_llm::abi::MatvecArgs`, "Pool").
//!
//! A counter is a 64-bit word: the launch epoch in its high half, the claims
//! made in its low half. It is altered by global atomic operations alone,
//! which L3 performs, so that no cache holds a copy to invalidate. Whatever
//! an earlier use of the memory left there is recognised by the epoch and
//! replaced by the first worker to claim, so that no phase need clear the
//! counters.

use core::arch::asm;

/// Bits of a counter below the epoch.
const EPOCH_SHIFT: u32 = 32;

/// Adds `increment` to the word at `address` in L3 and returns the value that
/// it replaces (`amoaddg.d`; PRM, "Atomic ADD global doubleword").
///
/// # Safety
/// `address` must be the aligned address of a writable u64 whose line no cache
/// holds modified.
#[inline(always)]
unsafe fn fetch_add_global(address: usize, increment: u64) -> u64 {
    let replaced: u64;
    // SAFETY: per the caller.
    unsafe {
        asm!(
            ".insn r 0x3b, 3, 0x01, {replaced}, {address}, {increment}",
            replaced = out(reg) replaced,
            address = in(reg) address,
            increment = in(reg) increment,
            options(nostack),
        );
    }
    replaced
}

/// Stores `value` at `address` in L3 if the word there equals `expected`, and
/// returns the word found (`amocmpswapg.d`, which compares with x31; PRM,
/// "Atomic compare-and-swap global doubleword"). The function field is 0x79:
/// the page of the instruction in the PRM gives that of `amomaxug.d`, 0x71,
/// which its instruction table and the assembler of the toolchain contradict.
///
/// # Safety
/// As [`fetch_add_global`].
#[inline(always)]
unsafe fn compare_swap_global(address: usize, expected: u64, value: u64) -> u64 {
    let found: u64;
    // SAFETY: per the caller.
    unsafe {
        asm!(
            ".insn r 0x3b, 3, 0x79, {found}, {address}, {value}",
            found = out(reg) found,
            address = in(reg) address,
            value = in(reg) value,
            in("x31") expected,
            options(nostack),
        );
    }
    found
}

/// Claims the next ordinal, from zero, of the counter at `address` in the launch
/// `epoch`.
///
/// # Safety
/// As [`fetch_add_global`]; `epoch` must be the same for every worker that
/// claims from the counter, and differ from that of its previous use.
pub unsafe fn claim(address: usize, epoch: u32) -> usize {
    let of_launch = |value: u64| (value >> EPOCH_SHIFT) as u32 == epoch;
    let ordinal = |value: u64| value as u32 as usize;
    // SAFETY: per the caller.
    unsafe {
        let mut found = fetch_add_global(address, 1);
        if of_launch(found) {
            return ordinal(found);
        }
        // The word precedes the launch: it is replaced by a counter with one
        // claim, unless another worker has done so.
        found = found.wrapping_add(1);
        loop {
            let first = u64::from(epoch) << EPOCH_SHIFT | 1;
            let seen = compare_swap_global(address, found, first);
            if seen == found {
                return 0;
            }
            if of_launch(seen) {
                return ordinal(fetch_add_global(address, 1));
            }
            found = seen;
        }
    }
}
