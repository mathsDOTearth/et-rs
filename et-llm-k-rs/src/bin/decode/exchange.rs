//! `DECODE_OPERATOR_EXCHANGE_SUM`: the sum of a vector and its counterpart on
//! another card, for the products divided between two cards.
//!
//! The protocol, in which the vectors themselves show whether they are
//! complete, is that of `et_llm::abi::ExchangeSumArgs`.

use core::ptr::{read_volatile, write_volatile};

use et_kernel::cache::{cache_invalidate, cache_writeback};
use et_kernel::simd::{fadd_ps, load_ps, store_ps};
use et_kernel::timestamp;
use et_llm::abi::{EXCHANGE_ABSENT, ExchangeSumArgs};

use crate::polling::pause_before_next_poll;
use crate::{
    HIGH_HALF, LINE, STATUS_BAD_ARGUMENTS, STATUS_EXCHANGE_TIMEOUT, Worker, line_aligned,
    whole_lines,
};

/// Words of one line.
const LINE_WORDS: usize = LINE / 4;
/// Cycles after which the delivery of a line is abandoned: about 1.5 s at
/// 700 MHz, half the limit of a barrier, so that the workers already at the
/// next barrier do not give up before those that wait for the host.
const DELIVERY_TIMEOUT_CYCLES: u64 = 1 << 30;

/// Adds the lines of this worker as the host delivers them, and resets the
/// messages that are no longer needed.
pub fn exchange_sum(args: &ExchangeSumArgs, worker: Worker) -> i64 {
    let valid = whole_lines(args.length)
        && line_aligned(args.partial)
        && line_aligned(args.incoming)
        && line_aligned(args.output)
        && ((args.spent == 0 && args.spent_length == 0)
            || (line_aligned(args.spent) && whole_lines(args.spent_length)));
    if !valid {
        return STATUS_BAD_ARGUMENTS;
    }
    // The lines are reset first, since a worker has time to spare while the
    // message of the other card is under way.
    for line in worker.spread_items(args.spent_length as usize / LINE_WORDS) {
        // SAFETY: the launcher validated `spent` for `spent_length` elements;
        // its line belongs to this worker alone, and the host has read it.
        unsafe { reset_line(args.spent as usize + line * LINE) };
    }
    let start = timestamp();
    for line in worker.spread_items(args.length as usize / LINE_WORDS) {
        let offset = line * LINE;
        let partial = args.partial as usize + offset;
        let incoming = args.incoming as usize + offset;
        let output = args.output as usize + offset;
        // SAFETY: the launcher validated the vectors for `length` elements,
        // the output disjoint from the others. The barrier before this phase
        // follows the last write to `partial`, which only the host reads from
        // then on; the line of the output, and after the delivery that of
        // `incoming`, belongs to this worker alone.
        unsafe {
            if !await_line(incoming, start) {
                return STATUS_EXCHANGE_TIMEOUT;
            }
            cache_invalidate(partial, LINE);
            load_ps(0, partial);
            load_ps(1, partial + HIGH_HALF);
            load_ps(2, incoming);
            load_ps(3, incoming + HIGH_HALF);
            fadd_ps::<0, 0, 2>();
            fadd_ps::<1, 1, 3>();
            store_ps(0, output);
            store_ps(1, output + HIGH_HALF);
            cache_writeback(output, LINE);
            reset_line(incoming);
        }
    }
    0
}

/// Polls the line at `line` in memory until none of its words is absent;
/// returns `false` once [`DELIVERY_TIMEOUT_CYCLES`] have elapsed since `start`.
///
/// # Safety
/// `line` must be the address of a line that only the host writes until it is
/// complete, and of which no cache holds a modified copy.
unsafe fn await_line(line: usize, start: u64) -> bool {
    loop {
        // SAFETY: per the caller.
        let complete = unsafe {
            cache_invalidate(line, LINE);
            (0..LINE_WORDS)
                .all(|word| read_volatile((line + 4 * word) as *const u32) != EXCHANGE_ABSENT)
        };
        if complete {
            return true;
        }
        if timestamp().saturating_sub(start) > DELIVERY_TIMEOUT_CYCLES
            || !pause_before_next_poll(start)
        {
            return false;
        }
    }
}

/// Marks every word of the line at `line` as absent, in memory.
///
/// # Safety
/// `line` must be the address of a writable line that no other hart and no
/// transfer accesses.
unsafe fn reset_line(line: usize) {
    // SAFETY: per the caller.
    unsafe {
        for word in 0..LINE_WORDS {
            write_volatile((line + 4 * word) as *mut u32, EXCHANGE_ABSENT);
        }
        cache_writeback(line, LINE);
    }
}
