//! Device-wide barrier on the global atomic memory operations of the
//! ET-SoC-1, and the operator `DECODE_OPERATOR_BARRIER_PROBE` that measures
//! it.
//!
//! The protocol is that of `et_llm::abi::BARRIER_BLOCK_BYTES`: a two-level
//! count, first among the 32 workers of a shire and then among the shires,
//! on u64 words that only global atomic operations touch. Those operations
//! act at L3, beyond the per-shire caches, so the words need no cache
//! maintenance.
//!
//! # Encodings
//!
//! The Esperanto atomic extension uses opcode 0x3b. The global doubleword
//! forms have funct3 3 and funct7 `funct5 << 2 | 0b01` (bit 25 selects the
//! global level); the format is `amo rd, rs2, (rs1)`:
//!
//! | Instruction | funct5 | funct7 |
//! |---|---|---|
//! | `amoaddg.d` | 00000 | 0x01 |
//! | `amoorg.d` | 01000 | 0x21 |
//! | `amomaxug.d` | 11100 | 0x71 |
//!
//! The atomic operations carry no acquire or release bits (bits 26:25 select
//! the level), so ordering against ordinary accesses is imposed by explicit
//! fences.

use core::arch::asm;
use core::ptr::{read_volatile, write_volatile};

use et_abi::MINIONS_PER_SHIRE;
use et_kernel::cache::{cache_invalidate, cache_writeback};
use et_kernel::{fence, timestamp};
use et_llm::abi::{
    BARRIER_GLOBAL_OFFSET, BARRIER_MAX_SHIRES, BARRIER_PROBE_RECORD_BYTES,
    BARRIER_PROBE_RECORD_END, BARRIER_PROBE_RECORD_MISMATCHES, BARRIER_PROBE_RECORD_PASSED,
    BARRIER_PROBE_RECORD_START, BARRIER_PROBE_RECORD_STATUS, BarrierProbeArgs, PROGRAM_MAX_PHASES,
    barrier_arrival_offset, barrier_probe_exchange_offset, barrier_probe_partner,
    barrier_probe_value, barrier_release_offset, barrier_word,
};

use crate::{LINE, STATUS_BAD_ARGUMENTS, STATUS_BARRIER_TIMEOUT, Worker, line_aligned};

/// Cycles after which a worker waiting at a barrier abandons the launch:
/// about 3.6 s at 600 MHz.
const BARRIER_TIMEOUT_CYCLES: u64 = 1 << 31;

/// Cycles between successive polls of a barrier word, to limit the traffic
/// that waiting workers direct at one L3 line.
const POLL_INTERVAL_CYCLES: u64 = 64;

/// AMOADDG.D: adds `value` to the u64 at `address` at the global level and
/// returns the previous value.
///
/// # Safety
/// `address` must be 8-byte aligned and lie in device DRAM.
#[inline(always)]
unsafe fn add_global(address: usize, value: u64) -> u64 {
    let previous: u64;
    // SAFETY: the caller guarantees an aligned DRAM address; the operation
    // writes only the addressed word and rd.
    unsafe {
        asm!(
            ".insn r 0x3b, 3, 0x01, {previous}, {address}, {value}",
            previous = lateout(reg) previous,
            address = in(reg) address,
            value = in(reg) value,
            options(nostack, preserves_flags),
        )
    };
    previous
}

/// AMOMAXUG.D: raises the u64 at `address` to at least `value` (unsigned) at
/// the global level and returns the previous value.
///
/// # Safety
/// As [`add_global`].
#[inline(always)]
unsafe fn max_global(address: usize, value: u64) -> u64 {
    let previous: u64;
    // SAFETY: as add_global.
    unsafe {
        asm!(
            ".insn r 0x3b, 3, 0x71, {previous}, {address}, {value}",
            previous = lateout(reg) previous,
            address = in(reg) address,
            value = in(reg) value,
            options(nostack, preserves_flags),
        )
    };
    previous
}

/// AMOORG.D with a zero operand: reads the u64 at `address` at the global
/// level, where the other atomic operations act, without changing it.
///
/// # Safety
/// As [`add_global`].
#[inline(always)]
unsafe fn read_global(address: usize) -> u64 {
    let value: u64;
    // SAFETY: as add_global; OR with zero leaves the word unchanged.
    unsafe {
        asm!(
            ".insn r 0x3b, 3, 0x21, {value}, {address}, zero",
            value = lateout(reg) value,
            address = in(reg) address,
            options(nostack, preserves_flags),
        )
    };
    value
}

/// Waits until the u64 at `address` is at least `target`, polling every
/// [`POLL_INTERVAL_CYCLES`]; returns `false` after
/// [`BARRIER_TIMEOUT_CYCLES`].
///
/// # Safety
/// As [`add_global`].
unsafe fn wait_at_least(address: usize, target: u64) -> bool {
    let start = timestamp();
    let mut poll = start;
    loop {
        // SAFETY: forwarded from the caller.
        if unsafe { read_global(address) } >= target {
            return true;
        }
        // timestamp() guards against the late carry of hpmcounter3; the
        // differences saturate nonetheless (see et_kernel::timestamp).
        let now = loop {
            let now = timestamp();
            if now.saturating_sub(poll) >= POLL_INTERVAL_CYCLES {
                break now;
            }
        };
        if now.saturating_sub(start) > BARRIER_TIMEOUT_CYCLES {
            return false;
        }
        poll = now;
    }
}

/// The state of one worker in the barriers of one launch.
pub struct Barrier {
    /// Barrier epoch of the launch.
    epoch: u32,
    /// Participating shires.
    n_shires: u32,
    /// Address of the global arrival word.
    global: usize,
    /// Address of the arrival word of the worker's shire.
    arrival: usize,
    /// Address of the release word of the worker's shire.
    release: usize,
    /// Barriers passed in this launch.
    passed: u32,
    /// Whether this worker has raised the global arrival word to the
    /// launch's epoch.
    global_raised: bool,
}

impl Barrier {
    /// The barrier state of `worker` for a launch with epoch `epoch` on
    /// `n_shires` shires over the barrier block at `block`. The caller has
    /// checked that `block` is line-aligned, `epoch` nonzero and `n_shires`
    /// at most `BARRIER_MAX_SHIRES`.
    pub fn new(block: u64, epoch: u32, n_shires: u32, worker: Worker) -> Self {
        let block = block as usize;
        Barrier {
            epoch,
            n_shires,
            global: block + BARRIER_GLOBAL_OFFSET as usize,
            arrival: block + barrier_arrival_offset(worker.shire) as usize,
            release: block + barrier_release_offset(worker.shire) as usize,
            passed: 0,
            global_raised: false,
        }
    }

    /// Barriers passed so far.
    pub fn passed(&self) -> u32 {
        self.passed
    }

    /// Waits until every worker of the launch has reached this barrier.
    /// Returns `false` if the wait timed out, after which the launch must be
    /// abandoned.
    ///
    /// # Safety
    /// The block must satisfy the requirements of
    /// `et_llm::abi::BARRIER_BLOCK_BYTES`, and every worker of the launch
    /// must call this method the same number of times.
    pub unsafe fn wait(&mut self) -> bool {
        let barrier = self.passed + 1;
        let epoch = self.epoch;
        // Orders this worker's earlier accesses, including the write-backs
        // of its outputs, before its arrival.
        fence();
        // SAFETY (block): the caller guarantees the block; the words are
        // 64-byte aligned.
        unsafe {
            if self.passed == 0 {
                // Discards the count of an earlier launch; arrivals of this
                // launch already carry `epoch` and are unaffected.
                max_global(self.arrival, barrier_word(epoch, 0));
            }
            let arrived = add_global(self.arrival, 1) + 1;
            if arrived == barrier_word(epoch, MINIONS_PER_SHIRE * barrier) {
                // Last arrival of the shire: arrives at the global count.
                if !self.global_raised {
                    max_global(self.global, barrier_word(epoch, 0));
                    self.global_raised = true;
                }
                add_global(self.global, 1);
                if !wait_at_least(self.global, barrier_word(epoch, self.n_shires * barrier)) {
                    return false;
                }
                max_global(self.release, barrier_word(epoch, barrier));
            } else if !wait_at_least(self.release, barrier_word(epoch, barrier)) {
                return false;
            }
        }
        fence();
        self.passed = barrier;
        true
    }
}

/// Whether the barrier fields common to the program and the probe are
/// valid: the epoch nonzero, the block line-aligned and the shires within
/// the block's capacity.
pub fn barrier_arguments_valid(n_shires: u32, epoch: u32, block: u64) -> bool {
    n_shires <= BARRIER_MAX_SHIRES && epoch != 0 && line_aligned(block)
}

/// `DECODE_OPERATOR_BARRIER_PROBE`: passes `barriers + 1` barriers,
/// exchanging a line with a partner after each when an exchange region is
/// given, and records the cycles of the last `barriers`.
pub fn barrier_probe(args: &BarrierProbeArgs, worker: Worker) -> i64 {
    if !barrier_arguments_valid(args.n_shires, args.barrier_epoch, args.barrier)
        || args.barriers == 0
        || args.barriers >= PROGRAM_MAX_PHASES
        || !line_aligned(args.record)
        || (args.exchange != 0 && !line_aligned(args.exchange))
    {
        return STATUS_BAD_ARGUMENTS;
    }
    let index = worker.index as u32;
    let exchange = args.exchange as usize;
    let mut barrier = Barrier::new(args.barrier, args.barrier_epoch, args.n_shires, worker);
    let mut status = 0;
    let mut start = 0;
    let mut mismatches = 0_u64;
    // SAFETY: the host allocated the block, the records and the exchange
    // lines (BarrierProbeArgs); each worker writes only its own record and
    // exchange lines.
    unsafe {
        for number in 1..=args.barriers + 1 {
            if exchange != 0 {
                let line = exchange + barrier_probe_exchange_offset(index, number) as usize;
                let value = barrier_probe_value(args.barrier_epoch, number);
                for word in 0..LINE / 8 {
                    write_volatile((line + 8 * word) as *mut u64, value);
                }
                cache_writeback(line, LINE);
            }
            if !barrier.wait() {
                status = STATUS_BARRIER_TIMEOUT;
                break;
            }
            if number == 1 {
                start = timestamp();
            }
            if exchange != 0 {
                let partner =
                    barrier_probe_partner(worker.shire, worker.minion, args.n_shires, number);
                let line = exchange + barrier_probe_exchange_offset(partner, number) as usize;
                let expected = barrier_probe_value(args.barrier_epoch, number);
                cache_invalidate(line, LINE);
                for word in 0..LINE / 8 {
                    if read_volatile((line + 8 * word) as *const u64) != expected {
                        mismatches += 1;
                    }
                }
            }
        }
        let end = timestamp();
        let record = args.record as usize + BARRIER_PROBE_RECORD_BYTES as usize * worker.index;
        let words = [
            (BARRIER_PROBE_RECORD_START, start),
            (BARRIER_PROBE_RECORD_END, end),
            (BARRIER_PROBE_RECORD_MISMATCHES, mismatches),
            (BARRIER_PROBE_RECORD_STATUS, status as u64),
            (BARRIER_PROBE_RECORD_PASSED, u64::from(barrier.passed())),
        ];
        for (word, value) in words {
            write_volatile((record + 8 * word) as *mut u64, value);
        }
        cache_writeback(record, LINE);
    }
    status
}
