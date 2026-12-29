//! Products of a batch of tokens with the matrices that their routing records
//! select (`DECODE_OPERATOR_ROUTED_MATMUL`).
//!
//! # Grouping by matrix
//!
//! In a mixture of experts each token has a few matrices of its own, but the
//! tokens of a batch share many of them. An item is therefore one row group
//! of one matrix, with every (token, slot) pair of the batch that names the
//! matrix: its weights are read from memory and converted once, and the input
//! vectors of the pairs form the rows of the first operand of the
//! [`Accumulator`] of the matrix-matrix products.
//!
//! Every worker derives the same numbering of the matrices from the records,
//! the order of their first appearance, so that no worker distributes work to
//! others. The items of a worker have ascending matrices, which a single pass
//! over the records finds.
//!
//! # Input rows
//!
//! The vectors of the pairs of a matrix do not lie at one stride, whereas a
//! TensorLoad reads rows at a constant stride. Each tile of 16 pairs is
//! divided into runs of constant stride, and one TensorLoad issued for each
//! run ([`GatheredRows`]). Any two vectors form a run, so that a tile has at
//! most eight. The loads of the two blocks of columns in flight alternate,
//! each under the event of its block, of which one load is outstanding at a
//! time.
//!
//! # Matrices of few tokens
//!
//! The tensor operations require the weights as f32 in the scratchpad. The
//! conversion takes about as many instructions as a matrix-vector product,
//! and most matrices of a batch of two to four tokens have a single pair. The
//! products of a matrix with at most `direct_tokens` pairs are therefore
//! those of [`crate::linear`], for each pair in turn, without a conversion.
//! They read the input vector through the L1 data cache, from which the
//! Minion first invalidates it.
//!
//! # Records
//!
//! The indices are copied from the records to scratchpad lines of the Minion
//! as consecutive u16, since the lines of the records of a full batch exceed
//! the L1 data cache, and would be read from L2 for each matrix.
//!
//! # Coherence
//!
//! As in [`crate::matmul`], the Minions of a shire divide the invalidation of
//! the input vectors among them. Each invalidates every record, which it
//! reads through its own L1 data cache, before the barrier of the shire, and
//! reads them after it.

use core::ptr::{read_volatile, write_volatile};

use et_kernel::cache::{CacheDest, cache_invalidate, cache_invalidate_to};
use et_kernel::tensor::{TensorEvent, tensor_load, tensor_wait};
use et_llm::abi::{
    MATMUL_MAX_TOKENS, MATMUL_SCRATCHPAD_LINES, ROUTED_MATMUL_CONCATENATE,
    ROUTED_MATMUL_MAX_MATRICES, ROUTED_MATMUL_SUM, ROUTING_BYTES, ROUTING_SLOTS, RoutedMatmulArgs,
    matmul_partial_offset,
};

use crate::barrier::{Barrier, barrier_arguments_valid, wait_shire};
use crate::linear::{WeightFormat, row_group_sums};
use crate::matmul::{
    Accumulator, FREE_OFFSET, InputRows, TILE, combine_partials, finish_line, invalidate_share,
    publish_partial,
};
use crate::{
    LINE, STATUS_BAD_ARGUMENTS, STATUS_BARRIER_TIMEOUT, Worker, line_aligned, whole_lines,
};

/// Greatest number of pairs of one matrix: one for each token, the indices of
/// a record being distinct.
const MAX_PAIRS: usize = MATMUL_MAX_TOKENS as usize;
/// Greatest number of runs of a tile.
const MAX_RUNS: usize = TILE / 2;
/// Bits of a word of a [`MatrixSet`].
const SET_BITS: usize = u64::BITS as usize;

const _: () = assert!(
    FREE_OFFSET + MAX_PAIRS * ROUTING_SLOTS * size_of::<u16>()
        <= MATMUL_SCRATCHPAD_LINES as usize * LINE
        && MAX_PAIRS <= u8::MAX as usize + 1
        && ROUTED_MATMUL_MAX_MATRICES <= u16::MAX as u32 + 1
);

/// `DECODE_OPERATOR_ROUTED_MATMUL`.
pub fn routed_matmul(args: &RoutedMatmulArgs, worker: Worker) -> i64 {
    let Some(format) = WeightFormat::of_operator(args.weight_operator) else {
        return STATUS_BAD_ARGUMENTS;
    };
    let sum = args.combination == ROUTED_MATMUL_SUM;
    let valid = whole_lines(args.matrix_rows)
        && args.matrix_columns != 0
        && args
            .matrix_columns
            .is_multiple_of(format.columns_granularity())
        && args.matrix_stride.is_multiple_of(LINE as u64)
        && args.matrices <= ROUTED_MATMUL_MAX_MATRICES
        && args.slots != 0
        && args.slots as usize <= ROUTING_SLOTS
        && args.tokens != 0
        && args.tokens <= MATMUL_MAX_TOKENS
        && (sum || args.combination == ROUTED_MATMUL_CONCATENATE)
        && args.input_stride.is_multiple_of(LINE as u32)
        && args.addend_stride.is_multiple_of(LINE as u32)
        && args.output_stride.is_multiple_of(LINE as u32)
        && line_aligned(args.weights)
        && line_aligned(args.input)
        && line_aligned(args.output)
        && line_aligned(args.routing)
        && (args.addend == 0 || line_aligned(args.addend))
        && (!sum || (line_aligned(args.workspace) && barrier_arguments_valid(args.n_shires)));
    if !valid {
        return STATUS_BAD_ARGUMENTS;
    }
    let (tokens, slots) = (args.tokens as usize, args.slots as usize);
    let columns = args.matrix_columns as usize;
    let input_columns = if sum { slots * columns } else { columns };
    let accumulator = Accumulator::new(
        format,
        args.matrix_columns,
        args.prefetch_lead_bytes,
        worker,
    );
    let records = Records {
        indices: accumulator.scratchpad + FREE_OFFSET,
        tokens,
        slots,
    };

    // SAFETY: the launcher validated every buffer for the shape; every worker
    // of the shire calls wait_shire once. The scratchpad lines belong to this
    // Minion.
    let distinct = unsafe {
        invalidate_share(
            worker.minion as usize,
            args.input as usize,
            args.input_stride as usize,
            input_columns * 4 / LINE,
            tokens,
        );
        for token in 0..tokens {
            cache_invalidate(record_address(args, token), LINE);
        }
        if !wait_shire(worker.shire) {
            return STATUS_BARRIER_TIMEOUT;
        }
        records.read(args)
    };
    // Every worker reads the same records, and so returns here if any does.
    let Some(distinct) = distinct else {
        return STATUS_BAD_ARGUMENTS;
    };

    let groups = args.matrix_rows as usize / TILE;
    let mut matrices = Matrices::new(records);
    let mut rows = GatheredRows {
        address: args.input as usize,
        token_bytes: args.input_stride as usize,
        slot_bytes: if sum { columns * 4 } else { 0 },
        pairs: [(0, 0); MAX_PAIRS],
        runs: [0; MAX_PAIRS / 2],
        count: 0,
    };
    let mut present = None;
    let mut direct = false;
    for item in worker.items(distinct * groups) {
        let (ordinal, group) = (item / groups, item % groups);
        if present != Some(ordinal) {
            if present.is_none() {
                // SAFETY: the scratchpad lines belong to this Minion, and no
                // FP register holds a live value.
                unsafe { accumulator.load_zero_rows() };
            }
            present = Some(ordinal);
            matrices.advance(ordinal);
            rows.gather(&matrices);
            direct = rows.count <= args.direct_tokens as usize;
            if direct {
                for row in 0..rows.count {
                    // SAFETY: the vector is readable, and current in the L2 of
                    // the shire since the barrier.
                    unsafe { cache_invalidate_to(CacheDest::L2, rows.vector(row), columns * 4) };
                }
            }
        }
        let weights = args.weights as usize + matrices.matrix * args.matrix_stride as usize;
        // SAFETY: as above; the index is less than `matrices`, and the output
        // or workspace line of each (token, slot, group) belongs to this
        // worker alone.
        unsafe {
            if !direct {
                accumulator.accumulate(weights, group, (0, columns), rows.count, &rows);
            }
            for (row, &(token, slot)) in rows.pairs[..rows.count].iter().enumerate() {
                let (token, slot) = (usize::from(token), usize::from(slot));
                if direct {
                    let range = (
                        weights + format.weights_offset(group, 0, columns),
                        weights + format.weights_offset(group, columns, columns),
                    );
                    let lead = args.prefetch_lead_bytes as usize;
                    row_group_sums(format, range, rows.vector(row), columns, lead);
                } else {
                    accumulator.load(row);
                }
                if sum {
                    publish_partial(partial_address(args, group, token, slot));
                } else {
                    finish(args, slot * groups + group, token);
                }
            }
        }
    }
    if !sum {
        return 0;
    }

    // SAFETY: every worker of the launch reaches this barrier, the conditions
    // being those of the arguments and the records alone.
    if !unsafe { Barrier::new(args.n_shires, worker).wait() } {
        return STATUS_BARRIER_TIMEOUT;
    }
    for line in worker.items(groups * tokens) {
        let (group, token) = (line / tokens, line % tokens);
        // SAFETY: the partial sums are complete since the barrier, one for
        // each slot; the output line belongs to this worker alone.
        unsafe {
            combine_partials(partial_address(args, group, token, 0), slots);
            finish(args, group, token);
        }
    }
    0
}

/// Address of the routing record of token `token`.
fn record_address(args: &RoutedMatmulArgs, token: usize) -> usize {
    args.routing as usize + token * ROUTING_BYTES as usize
}

/// Address of the partial sums of row group `group` for slot `slot` of token
/// `token`; those of the slots of a token are consecutive.
fn partial_address(args: &RoutedMatmulArgs, group: usize, token: usize, slot: usize) -> usize {
    args.workspace as usize
        + matmul_partial_offset(
            group as u32,
            token as u32,
            slot as u32,
            args.tokens,
            args.slots,
        ) as usize
}

/// Adds the addend of line `line` of token `token`, if any, to the sums in f0
/// and f1, and writes them to the output.
///
/// # Safety
/// The output and addend must be valid for the shape, and the line written by
/// this hart alone.
unsafe fn finish(args: &RoutedMatmulArgs, line: usize, token: usize) {
    let output = args.output as usize + token * args.output_stride as usize + line * LINE;
    let addend = (args.addend != 0)
        .then(|| args.addend as usize + token * args.addend_stride as usize + line * LINE);
    // SAFETY: per the caller.
    unsafe { finish_line(output, addend) }
}

/// A set of matrix indices.
struct MatrixSet([u64; ROUTED_MATMUL_MAX_MATRICES as usize / SET_BITS]);

impl MatrixSet {
    const fn new() -> Self {
        Self([0; ROUTED_MATMUL_MAX_MATRICES as usize / SET_BITS])
    }

    /// Adds `matrix`, less than `ROUTED_MATMUL_MAX_MATRICES`; returns whether
    /// it was absent.
    fn insert(&mut self, matrix: usize) -> bool {
        let (word, bit) = (matrix / SET_BITS, 1 << (matrix % SET_BITS));
        let absent = self.0[word] & bit == 0;
        self.0[word] |= bit;
        absent
    }
}

/// The matrix indices of a batch, as u16 in the scratchpad lines of this
/// Minion, those of a token being consecutive.
#[derive(Clone, Copy)]
struct Records {
    indices: usize,
    tokens: usize,
    slots: usize,
}

impl Records {
    /// Copies the indices from the routing records, and returns the number of
    /// distinct ones; `None` when a record repeats an index or one is not less
    /// than the matrices of the array.
    ///
    /// # Safety
    /// The records must be readable and complete, and the scratchpad lines
    /// belong to this Minion.
    unsafe fn read(&self, args: &RoutedMatmulArgs) -> Option<usize> {
        let mut seen = MatrixSet::new();
        let mut distinct = 0;
        for token in 0..self.tokens {
            let record = record_address(args, token) as *const u32;
            for slot in 0..self.slots {
                // SAFETY: per the caller; a record begins with `ROUTING_SLOTS`
                // indices.
                let matrix = unsafe { read_volatile(record.add(slot)) };
                if matrix >= args.matrices {
                    return None;
                }
                let first = token * self.slots;
                if (0..slot).any(|earlier| self.index(first + earlier) == matrix as usize) {
                    return None;
                }
                let index = (self.indices as *mut u16).wrapping_add(first + slot);
                // SAFETY: per the caller; the bound of the lines is asserted
                // above.
                unsafe { write_volatile(index, matrix as u16) };
                distinct += usize::from(seen.insert(matrix as usize));
            }
        }
        Some(distinct)
    }

    /// The index at `position` = token * slots + slot, which
    /// [`read`](Self::read) has copied.
    #[inline(always)]
    fn index(&self, position: usize) -> usize {
        let index = (self.indices as *const u16).wrapping_add(position);
        // SAFETY: the position lies within the lines that `read` has written,
        // which belong to this Minion.
        usize::from(unsafe { read_volatile(index) })
    }
}

/// A pass over the distinct matrices of a batch, in the order of their first
/// appearance.
struct Matrices {
    records: Records,
    seen: MatrixSet,
    /// Number of matrices passed, the present one included.
    passed: usize,
    /// Position of the first appearance of the present matrix.
    position: usize,
    /// Index of the present matrix.
    matrix: usize,
}

impl Matrices {
    const fn new(records: Records) -> Self {
        Self {
            records,
            seen: MatrixSet::new(),
            passed: 0,
            position: 0,
            matrix: 0,
        }
    }

    /// Advances to matrix `ordinal`, less than the number of distinct ones
    /// and greater than that of the present one.
    fn advance(&mut self, ordinal: usize) {
        let positions = self.records.tokens * self.records.slots;
        let mut position = if self.passed == 0 {
            0
        } else {
            self.position + 1
        };
        while self.passed <= ordinal && position < positions {
            let matrix = self.records.index(position);
            if self.seen.insert(matrix) {
                self.passed += 1;
                self.position = position;
                self.matrix = matrix;
            }
            position += 1;
        }
    }
}

/// The input vectors of the pairs of one matrix.
struct GatheredRows {
    /// Address of the vector of token 0 and slot 0.
    address: usize,
    /// Bytes from the vectors of one token to those of the next.
    token_bytes: usize,
    /// Bytes from the vector of one slot to that of the next.
    slot_bytes: usize,
    /// The (token, slot) pairs, in ascending order.
    pairs: [(u8, u8); MAX_PAIRS],
    /// Lengths of the runs of each tile, `MAX_RUNS` for each in turn; those
    /// beyond the last run of a tile are not defined.
    runs: [u8; MAX_PAIRS / 2],
    count: usize,
}

const _: () = assert!(MAX_PAIRS / TILE * MAX_RUNS == MAX_PAIRS / 2);

impl GatheredRows {
    /// Collects the pairs of the present matrix of `matrices` and divides
    /// them into runs.
    fn gather(&mut self, matrices: &Matrices) {
        let Records { tokens, slots, .. } = matrices.records;
        let mut count = 0;
        // No token before that of the first appearance names the matrix.
        for token in matrices.position / slots..tokens {
            for slot in 0..slots {
                if matrices.records.index(token * slots + slot) == matrices.matrix {
                    self.pairs[count] = (token as u8, slot as u8);
                    count += 1;
                    // The indices of a record are distinct.
                    break;
                }
            }
        }
        self.count = count;
        let mut first = 0;
        while first < count {
            let end = (first + TILE).min(count);
            let mut run = first / TILE * MAX_RUNS;
            let mut row = first;
            while row < end {
                let length = self.run_length(row, end);
                self.runs[run] = length as u8;
                run += 1;
                row += length;
            }
            first = end;
        }
    }

    /// Number of the rows from `row`, before `end`, that lie at one stride.
    fn run_length(&self, row: usize, end: usize) -> usize {
        if row + 1 == end {
            return 1;
        }
        let stride = self.vector(row + 1) - self.vector(row);
        let mut next = row + 2;
        while next < end && self.vector(next) - self.vector(next - 1) == stride {
            next += 1;
        }
        next - row
    }

    /// Address of the vector of pair `row`.
    #[inline(always)]
    fn vector(&self, row: usize) -> usize {
        let (token, slot) = self.pairs[row];
        self.address + usize::from(token) * self.token_bytes + usize::from(slot) * self.slot_bytes
    }
}

impl InputRows for GatheredRows {
    #[inline(always)]
    unsafe fn load(
        &self,
        first: usize,
        count: usize,
        offset: usize,
        starts: [usize; 2],
        second: bool,
    ) {
        let mut run = first / TILE * MAX_RUNS;
        let mut row = 0;
        while row < count {
            let length = usize::from(self.runs[run]);
            let address = self.vector(first + row);
            let stride = if length > 1 {
                self.vector(first + row + 1) - address
            } else {
                LINE
            };
            for (block, event) in [(0, TensorEvent::Load0), (1, TensorEvent::Load1)] {
                if block == 1 && !second {
                    continue;
                }
                if row != 0 {
                    tensor_wait(event);
                }
                // SAFETY: per the caller; the preceding load of the event has
                // completed.
                unsafe {
                    tensor_load(
                        address + offset + block * LINE,
                        (starts[block] + row) as u8,
                        (length - 1) as u8,
                        block == 1,
                        stride as u64,
                    );
                }
            }
            row += length;
            run += 1;
        }
    }
}
