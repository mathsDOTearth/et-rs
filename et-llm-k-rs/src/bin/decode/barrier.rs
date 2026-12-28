//! Device-wide barrier on the synchronisation hardware of the ET-SoC-1,
//! and the operator `DECODE_OPERATOR_BARRIER_PROBE` that measures it.
//!
//! The protocol is that of `et_llm::abi::BARRIER_MAX_SHIRES`: the workers
//! of each shire meet at a fast local barrier (FLB) counter; the last of
//! them sends a credit to a collector Minion of shire 0; the collectors
//! meet at an FLB counter of shire 0 and, once released, each sends a
//! release credit to every worker of its shire. Credits travel as writes to
//! the CREDINC ESRs of the receiving shire and arrive at the fast credit
//! counters (FCC) of the receiving harts.
//!
//! An earlier version counted arrivals with global atomic memory
//! operations (AMOADDG.D, AMOMAXUG.D, polling with AMOORG.D) on words in
//! DRAM. On aifoundry3 it passed every configuration on one shire but timed
//! out intermittently on two or more, with workers released only after
//! others had abandoned their polls; the firmware and the Esperanto GP SDK
//! (`hart::barrier<Scope::device>`) use FLB and FCC instead.
//!
//! # Registers
//!
//! | Register | Access | Use |
//! |---|---|---|
//! | FLB, CSR 0x820 | `csrrw` | joins counter `xs[4:0]` with match value `xs[12:5] + 1`; returns 1 to the last participant, which also resets the counter |
//! | FCC, CSR 0x821 | `csrw` | decrements credit counter `xs[0]`, stalling while it is zero |
//! | FCCNB, CSR 0xCC0 | `csrr` | credit counter 0 in bits 15:0, counter 1 in bits 31:16 |
//! | CREDINC0/1, ESR | `sd` | adds one to credit counter 0/1 of thread 0 of each Minion of the shire selected by the mask |
//!
//! A worker consumes a credit only after FCCNB shows it, so that the FCC
//! write never stalls and a wait can time out.

use core::arch::asm;
use core::ptr::{read_volatile, write_volatile};

use et_abi::MINIONS_PER_SHIRE;
use et_kernel::cache::{cache_invalidate, cache_writeback};
use et_kernel::{fence, timestamp};
use et_llm::abi::{
    BARRIER_FCC_COLLECT, BARRIER_FCC_RELEASE, BARRIER_FLB_COLLECTORS, BARRIER_FLB_SHIRE,
    BARRIER_MAX_SHIRES, BARRIER_PROBE_RECORD_BYTES, BARRIER_PROBE_RECORD_END,
    BARRIER_PROBE_RECORD_MISMATCHES, BARRIER_PROBE_RECORD_PASSED, BARRIER_PROBE_RECORD_START,
    BARRIER_PROBE_RECORD_STATUS, BarrierProbeArgs, PROGRAM_MAX_PHASES, RMS_NORM_FLB_SHIRE,
    barrier_probe_exchange_offset, barrier_probe_partner, barrier_probe_value,
};

use crate::{LINE, STATUS_BAD_ARGUMENTS, STATUS_BARRIER_TIMEOUT, Worker, line_aligned};

/// Cycles after which a worker waiting at a barrier abandons the launch:
/// about 3.6 s at 600 MHz.
const BARRIER_TIMEOUT_CYCLES: u64 = 1 << 31;

/// Base of the shire ESR subregion at user privilege
/// (`ESR_SHIRE_REGION`); the shire number occupies bits 29:22.
const ESR_SHIRE_REGION: usize = 0x1_0034_0000;
/// Shift of the shire number within an ESR address.
const ESR_SHIRE_SHIFT: u32 = 22;
/// Offset of CREDINC0, which adds to credit counter 0 of thread 0 of the
/// selected Minions; CREDINC1, for counter 1, follows at +8.
const ESR_CREDINC_THREAD_0: usize = 0xC0;

/// Joins FLB counter `counter` of this shire as one of `participants`;
/// returns whether this hart is the last to join, in which case the counter
/// has been reset to zero.
#[inline(always)]
fn join_local_barrier(counter: u32, participants: u32) -> bool {
    let operand = u64::from(participants - 1) << 5 | u64::from(counter);
    let last: u64;
    // SAFETY: the FLB CSR is accessible at user privilege and affects only
    // the selected counter of this shire.
    unsafe {
        asm!(
            "csrrw {last}, 0x820, {operand}",
            last = lateout(reg) last,
            operand = in(reg) operand,
            options(nostack, preserves_flags),
        )
    };
    last == 1
}

/// Adds one credit to credit counter `counter` of thread 0 of each Minion
/// of shire `shire` selected by `minions`.
///
/// # Safety
/// `shire` must be a shire of the launch and `counter` 0 or 1.
#[inline(always)]
unsafe fn send_credits(shire: u32, counter: u32, minions: u32) {
    let address = ESR_SHIRE_REGION
        | ((shire as usize) << ESR_SHIRE_SHIFT)
        | (ESR_CREDINC_THREAD_0 + 8 * counter as usize);
    // SAFETY: the CREDINC ESRs accept user-mode writes; the caller
    // guarantees an existing shire.
    unsafe { write_volatile(address as *mut u64, u64::from(minions)) };
}

/// Credits held by credit counter `counter` of this hart, read without
/// consuming them.
#[inline(always)]
fn credits(counter: u32) -> u64 {
    let counters: u64;
    // SAFETY: FCCNB is a read-only CSR accessible at user privilege.
    unsafe {
        asm!(
            "csrr {counters}, 0xcc0",
            counters = lateout(reg) counters,
            options(nostack, preserves_flags),
        )
    };
    (counters >> (16 * counter)) & 0xFFFF
}

/// Consumes one credit of credit counter `counter` of this hart, stalling
/// while it holds none.
#[inline(always)]
fn consume_credit(counter: u32) {
    // SAFETY: the FCC CSR is accessible at user privilege and affects only
    // this hart's counter.
    unsafe {
        asm!(
            "csrw 0x821, {counter}",
            counter = in(reg) u64::from(counter),
            options(nostack, preserves_flags),
        )
    };
}

/// Waits until credit counter `counter` of this hart holds a credit and
/// consumes it; returns `false` after [`BARRIER_TIMEOUT_CYCLES`].
fn wait_credit(counter: u32) -> bool {
    let start = timestamp();
    loop {
        if credits(counter) > 0 {
            consume_credit(counter);
            return true;
        }
        // timestamp() guards against the late carry of hpmcounter3; the
        // differences saturate nonetheless (see et_kernel::timestamp).
        if timestamp().saturating_sub(start) > BARRIER_TIMEOUT_CYCLES {
            return false;
        }
    }
}

/// The state of one worker in the barriers of one launch.
pub struct Barrier {
    /// Participating shires.
    n_shires: u32,
    /// Shire of the worker.
    shire: u32,
    /// Minion of the worker within its shire.
    minion: u32,
    /// Barriers passed in this launch.
    passed: u32,
}

impl Barrier {
    /// The barrier state of `worker` for a launch on `n_shires` shires,
    /// which the caller has checked against [`barrier_arguments_valid`].
    pub fn new(n_shires: u32, worker: Worker) -> Self {
        Barrier {
            n_shires,
            shire: worker.shire,
            minion: worker.minion,
            passed: 0,
        }
    }

    /// Barriers passed so far.
    pub fn passed(&self) -> u32 {
        self.passed
    }

    /// Waits until every worker of the launch has reached this barrier.
    /// Returns `false` if a wait timed out, after which the launch must be
    /// abandoned.
    ///
    /// # Safety
    /// Every worker of the launch (thread 0 of each Minion of shires
    /// `0..n_shires`) must call this method the same number of times, and
    /// no other code of the launch may use the FLB counters or credit
    /// counters of `et_llm::abi::BARRIER_MAX_SHIRES`, except through
    /// [`wait_shire`] between two calls. Within a program, an operator may
    /// hold a `Barrier` of its own, provided that every worker calls it
    /// equally often in the phase: each barrier leaves the counters as it
    /// found them, so that one instance continues where another ended.
    pub unsafe fn wait(&mut self) -> bool {
        // Orders this worker's earlier accesses, including the write-backs
        // of its outputs, before its arrival.
        fence();
        // SAFETY (send_credits): shire 0 and the collector's own shire
        // `minion < n_shires` take part in the launch.
        if join_local_barrier(BARRIER_FLB_SHIRE, MINIONS_PER_SHIRE) {
            // Last arrival of the shire: notifies its collector.
            unsafe { send_credits(0, BARRIER_FCC_COLLECT, 1 << self.shire) };
        }
        if self.shire == 0 && self.minion < self.n_shires {
            // Collector of shire `minion`: waits for that shire, then for
            // the other collectors, then releases that shire.
            if !wait_credit(BARRIER_FCC_COLLECT) {
                return false;
            }
            if join_local_barrier(BARRIER_FLB_COLLECTORS, self.n_shires) {
                let collectors = ((1_u64 << self.n_shires) - 1) as u32;
                unsafe { send_credits(0, BARRIER_FCC_COLLECT, collectors) };
            }
            if !wait_credit(BARRIER_FCC_COLLECT) {
                return false;
            }
            unsafe { send_credits(self.minion, BARRIER_FCC_RELEASE, u32::MAX) };
        }
        if !wait_credit(BARRIER_FCC_RELEASE) {
            return false;
        }
        fence();
        self.passed += 1;
        true
    }
}

/// Waits until every worker of shire `shire`, this worker's own, has
/// reached this barrier: the shire-local barrier of a cooperative
/// `DECODE_OPERATOR_RMS_NORM`, of `DECODE_OPERATOR_STREAM_NORM`, of
/// `DECODE_OPERATOR_NGRAM_GATE`, of `DECODE_OPERATOR_BLOCK_SELECT`, of
/// `DECODE_OPERATOR_MATMUL` and of `DECODE_OPERATOR_ROUTED_MATMUL`
/// (`et_llm::abi::RMS_NORM_FLB_SHIRE`). Returns `false` if the wait timed
/// out, after which the launch must be abandoned.
///
/// The last worker to arrive sends a credit to FCC `BARRIER_FCC_RELEASE`
/// of every worker of the shire. Between two calls of [`Barrier::wait`]
/// the credit cannot be confused with a release of the device-wide
/// barrier: it is sent only once every worker of the shire has consumed
/// the preceding release, and the following release is sent only once
/// every worker of the launch, and so every worker of this shire, has
/// consumed it. Consecutive calls are likewise distinct, since a worker
/// arrives at the second only after it has consumed the credit of the first.
///
/// # Safety
/// Every worker of the shire must call this function the same number of
/// times between two calls of [`Barrier::wait`] (or in a launch without
/// them), and no other code may use FLB counter `RMS_NORM_FLB_SHIRE` or
/// credit counter `BARRIER_FCC_RELEASE` meanwhile.
pub unsafe fn wait_shire(shire: u32) -> bool {
    // Orders this worker's earlier accesses, including the write-backs of
    // its partial sums, before its arrival.
    fence();
    if join_local_barrier(RMS_NORM_FLB_SHIRE, MINIONS_PER_SHIRE) {
        // SAFETY: `shire` is this worker's own, which takes part in the
        // launch.
        unsafe { send_credits(shire, BARRIER_FCC_RELEASE, u32::MAX) };
    }
    let released = wait_credit(BARRIER_FCC_RELEASE);
    fence();
    released
}

/// Whether a launch on `n_shires` shires may use the barrier: one collector
/// Minion of shire 0 per shire.
pub fn barrier_arguments_valid(n_shires: u32) -> bool {
    (1..=BARRIER_MAX_SHIRES).contains(&n_shires)
}

/// `DECODE_OPERATOR_BARRIER_PROBE`: passes `barriers + 1` barriers,
/// exchanging a line with a partner after each when an exchange region is
/// given, and records the cycles of the last `barriers`.
pub fn barrier_probe(args: &BarrierProbeArgs, worker: Worker) -> i64 {
    if !barrier_arguments_valid(args.n_shires)
        || args.epoch == 0
        || args.barriers == 0
        || args.barriers >= PROGRAM_MAX_PHASES
        || !line_aligned(args.record)
        || (args.exchange != 0 && !line_aligned(args.exchange))
    {
        return STATUS_BAD_ARGUMENTS;
    }
    let index = worker.index as u32;
    let exchange = args.exchange as usize;
    let mut barrier = Barrier::new(args.n_shires, worker);
    let mut status = 0;
    let mut start = 0;
    let mut mismatches = 0_u64;
    // SAFETY: the host allocated the records and the exchange lines
    // (BarrierProbeArgs); each worker writes only its own record and
    // exchange lines, and every worker passes the same barriers until one
    // times out.
    unsafe {
        for number in 1..=args.barriers + 1 {
            if exchange != 0 {
                let line = exchange + barrier_probe_exchange_offset(index, number) as usize;
                let value = barrier_probe_value(args.epoch, number);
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
                let expected = barrier_probe_value(args.epoch, number);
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
