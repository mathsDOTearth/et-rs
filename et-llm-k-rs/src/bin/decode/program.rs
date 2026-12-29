//! `DECODE_OPERATOR_PROGRAM`: a sequence of operators in one launch,
//! separated by device-wide barriers ([`crate::barrier`]), except between
//! matrix-vector products that the host has joined.
//!
//! A launch costs about 100 us of host and firmware time, against a few
//! tens of microseconds of work for most operators of a decoding step; a
//! program replaces the launches of a step by one, and the boundaries
//! between its operators by device-wide barriers.
//!
//! Every worker validates the whole table before the first phase, so that
//! all workers reach the same decision and none waits at a barrier that the
//! others will not reach.
//!
//! # Advance prefetch
//!
//! With a nonzero `advance_prefetch_bytes`, a worker that has completed its
//! part of a phase that reads little from DRAM requests into the L2 of its
//! shire the first weights that it will read in the next matrix-vector
//! product, before it waits at the barrier. DRAM would otherwise be idle
//! during such phases. No request follows a phase that itself reads much:
//! those of the workers that complete it first would delay the others.
//! Weights are only read, so the prefetch is independent of the barriers and
//! cannot alter a result.

use core::ptr::{read_volatile, write_volatile};

use et_abi::DeviceArgs;
use et_kernel::cache::{cache_invalidate, cache_writeback};
use et_kernel::timestamp;
use et_llm::abi::{
    DECODE_OPERATOR_ATTENTION, DECODE_OPERATOR_ATTENTION_BATCH, DECODE_OPERATOR_BLOCK_SCORES,
    DECODE_OPERATOR_DELTA_RULE, DECODE_OPERATOR_MATMUL, DECODE_OPERATOR_ROUTE,
    DECODE_OPERATOR_ROUTED_MATMUL, DECODE_OPERATOR_ROUTED_MATVEC, DecodeHeader, MATVEC_JOINS_NEXT,
    MatvecArgs, PROGRAM_ADVANCE_PREFETCH_PHASES, PROGRAM_MAX_PHASES, PROGRAM_PHASE_BYTES,
    PROGRAM_RECORD_BYTES, PROGRAM_TABLE_OFFSET, ProgramArgs, RoutedMatvecArgs,
    program_phase_allowed, program_phase_joinable, program_phase_record_bytes,
    program_phase_record_offset, program_record_offset,
};

use crate::barrier::{Barrier, barrier_arguments_valid};
use crate::linear::{WeightFormat, prefetch_matvec, prefetch_routed_matvec};
use crate::{STATUS_BAD_ARGUMENTS, STATUS_BARRIER_TIMEOUT, Worker, line_aligned, run_operator};

/// Header of phase `phase` of the program whose arguments begin at
/// `arguments`.
///
/// # Safety
/// `phase` must be below the program's `phases`, all of whose slots the
/// host staged with the header.
unsafe fn phase_arguments(arguments: *const u8, phase: u32) -> *const u8 {
    // SAFETY: forwarded from the caller.
    unsafe { arguments.add(PROGRAM_TABLE_OFFSET + phase as usize * PROGRAM_PHASE_BYTES) }
}

/// Whether the phase of `operator` at `pointer` is joined to the next: no
/// barrier follows it.
///
/// # Safety
/// `pointer` must address the slot of a phase of operator `operator`.
unsafe fn joins_next(operator: u32, pointer: *const u8) -> bool {
    if !program_phase_joinable(operator) {
        return false;
    }
    // SAFETY: the slot of a joinable phase holds the arguments of a routed
    // product or MatvecArgs.
    let product = unsafe {
        if operator == DECODE_OPERATOR_ROUTED_MATVEC {
            &RoutedMatvecArgs::from_ptr(pointer).product
        } else {
            MatvecArgs::from_ptr(pointer)
        }
    };
    product.links & MATVEC_JOINS_NEXT != 0
}

/// Whether a phase of `operator` reads so much from DRAM that requests for the
/// weights of a later phase would compete with its own.
fn reads_much(operator: u32) -> bool {
    program_phase_joinable(operator)
        || matches!(
            operator,
            DECODE_OPERATOR_ATTENTION
                | DECODE_OPERATOR_ATTENTION_BATCH
                | DECODE_OPERATOR_BLOCK_SCORES
                | DECODE_OPERATOR_DELTA_RULE
                | DECODE_OPERATOR_MATMUL
                | DECODE_OPERATOR_ROUTED_MATMUL
        )
}

/// Requests the first weights that `worker` reads in the matrix-vector product
/// that follows phase `phase`, or in the group of joined products, at most
/// `args.advance_prefetch_bytes` in all. Returns the index of the last phase
/// of the group, or `None` if no weights can be requested yet.
///
/// The search ends at a phase that itself reads much from DRAM, and at a
/// routed product whose routing record is not yet final: the router is phase
/// `phase`, which other workers may not have completed, or a later one.
///
/// # Safety
/// `arguments` must address the arguments of a program that passed the
/// validation of [`program`], and `phase` must be one of its phases.
unsafe fn prefetch_next_product(
    args: &ProgramArgs,
    arguments: *const u8,
    phase: u32,
    worker: Worker,
) -> Option<u32> {
    // SAFETY: every index passed is below `args.phases`.
    let slot = |index: u32| unsafe {
        let pointer = phase_arguments(arguments, index);
        (DecodeHeader::from_ptr(pointer).operator, pointer)
    };
    let mut routes = slot(phase).0 == DECODE_OPERATOR_ROUTE;
    let mut next = phase + 1;
    let end = args
        .phases
        .min(next.saturating_add(PROGRAM_ADVANCE_PREFETCH_PHASES));
    loop {
        if next >= end {
            return None;
        }
        let (operator, _) = slot(next);
        match operator {
            DECODE_OPERATOR_ROUTED_MATVEC if routes => return None,
            _ if program_phase_joinable(operator) => break,
            _ if reads_much(operator) => return None,
            _ => {}
        }
        routes |= operator == DECODE_OPERATOR_ROUTE;
        next += 1;
    }
    let mut budget = args.advance_prefetch_bytes as usize;
    // The validation admits no joined last phase, so the group ends within
    // the program.
    loop {
        let (operator, pointer) = slot(next);
        // SAFETY: the slot holds the arguments of `operator`, a matrix-vector
        // product; a routing record that it names is final unless `routes`.
        unsafe {
            if operator == DECODE_OPERATOR_ROUTED_MATVEC {
                if !routes && budget != 0 {
                    let product = RoutedMatvecArgs::from_ptr(pointer);
                    budget = prefetch_routed_matvec(product, worker, budget);
                }
            } else if let Some(format) = WeightFormat::of_operator(operator)
                && budget != 0
            {
                budget = prefetch_matvec(MatvecArgs::from_ptr(pointer), format, worker, budget);
            }
            if !joins_next(operator, pointer) {
                return Some(next);
            }
        }
        next += 1;
    }
}

/// Runs the program whose header `args` begins the arguments at
/// `arguments`.
///
/// # Safety
/// `arguments` must address the program's arguments as staged by the host
/// launcher: the header and `args.phases` phase slots.
pub unsafe fn program(args: &ProgramArgs, arguments: *const u8, worker: Worker) -> i64 {
    if !barrier_arguments_valid(args.n_shires)
        || args.phases == 0
        || args.phases > PROGRAM_MAX_PHASES
        || (args.record != 0 && !line_aligned(args.record))
        || (args.phase_record != 0 && !line_aligned(args.phase_record))
    {
        return STATUS_BAD_ARGUMENTS;
    }
    let mut joined = false;
    for phase in 0..args.phases {
        // SAFETY: phase < phases; the host staged every slot.
        let (header, joins) = unsafe {
            let pointer = phase_arguments(arguments, phase);
            let header = DecodeHeader::from_ptr(pointer);
            (header, joins_next(header.operator, pointer))
        };
        if !program_phase_allowed(header.operator)
            || header.n_shires != args.n_shires
            || (joined && !program_phase_joinable(header.operator))
        {
            return STATUS_BAD_ARGUMENTS;
        }
        joined = joins;
    }
    if joined {
        return STATUS_BAD_ARGUMENTS;
    }

    // Worker 0 times the phases when either record is requested; the
    // barrier after the last phase then closes the last phase's timing.
    let timed = args.record != 0 || args.phase_record != 0;
    let recording = timed && worker.index == 0;
    let record = args.record as usize;
    let phase_record = args.phase_record as usize;
    let phase_record_bytes = program_phase_record_bytes(args.phases) as usize;
    if recording {
        // SAFETY: the host allocated PROGRAM_RECORD_BYTES at the record and
        // program_phase_record_bytes(phases) at the phase record, which
        // only worker 0 accesses.
        unsafe {
            if record != 0 {
                cache_invalidate(record, PROGRAM_RECORD_BYTES as usize);
            }
            if phase_record != 0 {
                cache_invalidate(phase_record, phase_record_bytes);
            }
        }
    }
    let mut barrier = Barrier::new(args.n_shires, worker);
    let mut status = 0;
    // Last phase whose first weights this worker has requested in advance.
    let mut prefetched_phase = 0;
    for phase in 0..args.phases {
        // SAFETY: as in the validation above.
        let pointer = unsafe { phase_arguments(arguments, phase) };
        let operator = unsafe { DecodeHeader::from_ptr(pointer) }.operator;
        let start = if recording { timestamp() } else { 0 };
        if status == 0 {
            // SAFETY: the slot holds the arguments of `operator`, which
            // the validation above admitted.
            let phase_status = unsafe { run_operator(operator, pointer, worker) };
            if phase_status < 0 {
                status = phase_status;
            }
        }
        // A barrier separates consecutive phases that are not joined; when
        // timing, one also closes the last phase, so that its cycles span
        // every worker.
        // SAFETY: the slot is that of `operator`.
        let joins = unsafe { joins_next(operator, pointer) };
        if args.advance_prefetch_bytes != 0
            && status == 0
            && !reads_much(operator)
            && phase >= prefetched_phase
        {
            // SAFETY: the program passed the validation above.
            let prefetched = unsafe { prefetch_next_product(args, arguments, phase, worker) };
            prefetched_phase = prefetched.unwrap_or(prefetched_phase);
        }
        if !joins && (phase + 1 < args.phases || timed) {
            // SAFETY: every worker passes the same number of barriers,
            // failed phases included, joined phases contain none, and no
            // phase operator uses the FLB or credit counters other than
            // through barrier::wait_shire, which a cooperative RMS
            // normalisation completes within its phase (or, when a worker
            // of its shire skips the phase after a failure, abandons by
            // timeout).
            if !unsafe { barrier.wait() } {
                return STATUS_BARRIER_TIMEOUT;
            }
        }
        if recording {
            let cycles = timestamp().saturating_sub(start);
            if record != 0 {
                // SAFETY: the entry lies within the record (operator codes
                // are below DECODE_OPERATORS), which only worker 0 accesses.
                unsafe {
                    add_to_entry(record + program_record_offset(operator) as usize, cycles);
                }
            }
            if phase_record != 0 {
                // SAFETY: the entry lies within the phase record (phase is
                // below phases), which only worker 0 accesses.
                unsafe {
                    add_to_entry(
                        phase_record + program_phase_record_offset(phase) as usize,
                        cycles,
                    );
                }
            }
        }
    }
    if recording {
        // SAFETY: as for the invalidation above.
        unsafe {
            if record != 0 {
                cache_writeback(record, PROGRAM_RECORD_BYTES as usize);
            }
            if phase_record != 0 {
                cache_writeback(phase_record, phase_record_bytes);
            }
        }
    }
    status
}

/// Adds one to the count at `entry` and `cycles` to the total that follows
/// it.
///
/// # Safety
/// `entry` must address two u64 of a record that only the calling worker
/// accesses.
unsafe fn add_to_entry(entry: usize, cycles: u64) {
    let count = entry as *mut u64;
    let total = (entry + 8) as *mut u64;
    // SAFETY: forwarded from the caller.
    unsafe {
        write_volatile(count, read_volatile(count) + 1);
        write_volatile(total, read_volatile(total) + cycles);
    }
}
