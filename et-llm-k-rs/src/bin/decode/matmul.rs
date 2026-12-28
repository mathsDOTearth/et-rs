//! Matrix-matrix product over a batch of tokens
//! (`DECODE_OPERATOR_MATMUL`), in every weight format of the matrix-vector
//! products of [`crate::linear`].
//!
//! # Computation
//!
//! An item is a row group over a range of columns, as in the matrix-vector
//! products. Its weights are taken in *strips* of 64 columns (fewer at the
//! end of an f16 or Q8_0 item). For each strip the worker
//!
//! 1. converts the weights to f32, one 64-byte line per column, line `c`
//!    holding rows `16 g .. 16 g + 16` of column `c`, in the L2 scratchpad;
//! 2. for each *tile* of up to 16 tokens, and each block of 16 columns of the
//!    strip, executes `C += A B` by TensorFMA32, in which row `t` of `A` is
//!    the 16 inputs of token `t` (loaded to the L1 scratchpad by TensorLoad
//!    from the input vectors as they lie in memory), `B` the 16 lines of
//!    converted weights (loaded to the TenB registers by TensorLoadB), and
//!    row `t` of `C` the 16 partial sums of token `t`, in f(2t) and f(2t+1).
//!
//! The conversion of a strip overwrites every FP register, so the
//! accumulators of each tile are kept in the L2 scratchpad between strips.
//!
//! The conversions of f16 and Q8_0 weights are exact, the exponent bias of
//! the Q8_0 scales being removed from the scales. A Q4_K weight is `(d s) q +
//! n m` with both products exact, rounded once by FMADD.PS; a Q6_K weight is
//! `(d s) v`, rounded once. The notation and the layouts are those of
//! [`crate::kquant`].
//!
//! # Scratchpad
//!
//! Each Minion has `MATMUL_SCRATCHPAD_LINES` lines of the L2 scratchpad of its
//! own shire: 64 lines of converted weights, 128 lines of accumulators, a
//! zero line, and the factors of the present K-quant super-block. Only the
//! Minion itself accesses them. The converted weights and the zero line are
//! written by ordinary stores and read by tensor loads, which bypass the L1
//! data cache; they are therefore first written back to L2, the level at
//! which the scratchpad resides. The write-back names L2 as its destination,
//! never L3 or memory, for which the PRM specifies a bus error at scratchpad
//! addresses; the ET kernels of llama.cpp apply the same operation to
//! scratchpad panels. The accumulators and factors are written and read
//! through the L1 data cache of the one hart, and need no cache operation.
//!
//! # Ordering of the tensor operations
//!
//! Two blocks of columns are in flight at a time, their `A` operands in
//! separate lines of the L1 scratchpad. Each TensorFMA32 follows the
//! TensorWait for its `A`; it needs none for `B`, since TensorLoadB and
//! TensorFMA32 synchronise in hardware. The `A` lines are overwritten, and
//! the accumulators read, only after a TensorWait for the TensorFMA32.
//!
//! # A tile of four tokens
//!
//! The ET kernels of llama.cpp never issue a TensorFMA32 with exactly four
//! rows of `A`: they name an erratum ("Type D") and extend `A` by a row of
//! zeroes. The PRM does not mention it. The same precaution is taken here:
//! a tile of four tokens is computed as one of five, whose last row is the
//! zero line, and whose fifth row of `C` is not used.
//!
//! The computation of an item is that of an [`Accumulator`], which
//! [`crate::routed_matmul`] applies to the matrices of a routing record.
//!
//! # Coherence
//!
//! The input of a whole batch is read by every Minion of a shire, but by
//! tensor loads alone, which bypass the L1 data cache. The Minions of a shire
//! therefore divide the invalidation of its lines among them and meet at the
//! barrier of the shire, instead of each invalidating all of them.
//!
//! # Column splits
//!
//! The partial sums of every split are written to the workspace and back to
//! L3. After a barrier of the device, the lines of each row group and token
//! are summed by one worker (see `et_llm::abi::MatmulArgs`).

use et_abi::MINIONS_PER_SHIRE;
use et_kernel::cache::{
    CacheDest, cache_invalidate, cache_invalidate_to, cache_writeback, cache_writeback_to,
};
use et_kernel::scp_shire_base;
use et_kernel::simd::{
    C_TILE_BYTES, broadcast_ps_bits, fadd_ps, fmul_ps, load_c_tile, load_ps, store_c_tile, store_ps,
};
use et_kernel::tensor::{TensorEvent, tensor_fma32, tensor_load, tensor_load_b, tensor_wait};
use et_kernel::tensor_encoding::fma32_xs;
use et_llm::abi::{
    MATMUL_MAX_TOKENS, MATMUL_STRIP_COLUMNS, MatmulArgs, Q4_K_BLOCK_COLUMNS,
    Q4_K_FACTOR_EXPONENT_BIAS, Q4_K_GROUP_BLOCK_BYTES, Q6_K_BLOCK_COLUMNS,
    Q6_K_FACTOR_EXPONENT_BIAS, Q6_K_GROUP_BLOCK_BYTES, Q8_0_BLOCK_COLUMNS, Q8_0_GROUP_BLOCK_BYTES,
    matmul_partial_offset, matmul_scratchpad_line, matvec_splits,
};

use crate::barrier::{Barrier, barrier_arguments_valid, wait_shire};
use crate::isa::{
    convert_f16_ps, fp_asm, or_pi, replicate_high_pi, replicate_low_pi, shift_left_16_pi,
    shift_right_16_pi,
};
use crate::linear::{
    COLUMN_BYTES, Q8_0_SCALE_BYTES, Q8_0_UNBIAS_BITS, WeightFormat, convert_q8_0_scales,
    load_q8_0_scale_block,
};
use crate::prefetch::RollingPrefetch;
use crate::{
    HIGH_HALF, LINE, STATUS_BAD_ARGUMENTS, STATUS_BARRIER_TIMEOUT, Worker, line_aligned,
    whole_lines,
};

/// Columns of one TensorFMA32 (rows of its `B`), rows of a row group and
/// tokens of a tile.
pub const TILE: usize = 16;
/// Columns of a strip.
const STRIP_COLUMNS: usize = MATMUL_STRIP_COLUMNS as usize;
/// Bytes of the converted weights of a strip.
const STRIP_BYTES: usize = STRIP_COLUMNS * LINE;
/// Byte offset, within the scratchpad lines of a Minion, of the zero line.
const ZERO_OFFSET: usize = STRIP_BYTES + MATMUL_MAX_TOKENS as usize * LINE;
/// Byte offset of the two lines of the factors of a K-quant super-block:
/// `d` (and, for Q4_K, `n`) of the 16 rows as f32.
const FACTORS_OFFSET: usize = ZERO_OFFSET + LINE;
/// Byte offset of the scratchpad lines of a Minion that an [`Accumulator`]
/// does not use.
pub const FREE_OFFSET: usize = FACTORS_OFFSET + 2 * LINE;

/// Token count of a tile that TensorFMA32 must not receive as its number of
/// `A` rows (see the module documentation).
const PADDED_TOKENS: usize = 4;
/// First L1 scratchpad line of the `A` operand of a padded tile of the first
/// column block in flight; that of the second is eight lines further.
const PADDED_START: usize = 32;

/// Bytes of a chunk of 64 columns of a Q4_K super-block.
const Q4_K_CHUNK_BYTES: usize = et_llm::abi::Q4_K_CHUNK_BYTES as usize;
/// Byte offset of the scales and minima within a Q4_K chunk.
const Q4_K_CHUNK_WORDS_OFFSET: usize = 512;
/// Bytes of a quarter of 64 columns of a Q6_K super-block.
const Q6_K_QUARTER_BYTES: usize = 832;
/// Byte offset of the factors within a Q6_K super-block.
const Q6_K_FACTOR_OFFSET: usize = 4 * Q6_K_QUARTER_BYTES;
/// Bit patterns of the f32 powers of two that remove the exponent biases of
/// the K-quant factors.
const Q4_K_UNBIAS_BITS: u32 = (127 - Q4_K_FACTOR_EXPONENT_BIAS) << 23;
const Q6_K_UNBIAS_BITS: u32 = (127 - Q6_K_FACTOR_EXPONENT_BIAS) << 23;

const _: () = assert!(
    4 * Q4_K_CHUNK_BYTES == Q4_K_GROUP_BLOCK_BYTES as usize
        && Q6_K_FACTOR_OFFSET + 32 == Q6_K_GROUP_BLOCK_BYTES as usize
        && C_TILE_BYTES == TILE * LINE
);

/// `DECODE_OPERATOR_MATMUL`.
pub fn matmul(args: &MatmulArgs, worker: Worker) -> i64 {
    let Some(format) = WeightFormat::of_operator(args.weight_operator) else {
        return STATUS_BAD_ARGUMENTS;
    };
    let granularity = format.columns_granularity();
    let valid = whole_lines(args.rows)
        && args.cols != 0
        && args.cols.is_multiple_of(granularity)
        && args.split_columns != 0
        && args.split_columns.is_multiple_of(granularity)
        && args.split_columns <= args.cols
        && args.tokens != 0
        && args.tokens <= MATMUL_MAX_TOKENS
        && args.input_stride.is_multiple_of(LINE as u32)
        && args.addend_stride.is_multiple_of(LINE as u32)
        && args.output_stride.is_multiple_of(LINE as u32)
        && line_aligned(args.weights)
        && line_aligned(args.input)
        && line_aligned(args.output)
        && (args.addend == 0 || line_aligned(args.addend));
    if !valid {
        return STATUS_BAD_ARGUMENTS;
    }
    let splits = matvec_splits(args.cols, args.split_columns) as usize;
    let groups = args.rows as usize / TILE;
    let whole_groups = if splits == 1 {
        groups
    } else {
        args.whole_groups as usize
    };
    if splits > 1
        && (whole_groups > groups
            || !line_aligned(args.workspace)
            || !barrier_arguments_valid(args.n_shires))
    {
        return STATUS_BAD_ARGUMENTS;
    }
    let product = Product {
        args,
        accumulator: Accumulator::new(format, args.cols, args.prefetch_lead_bytes, worker),
        rows: StridedRows {
            address: args.input as usize,
            stride: args.input_stride as usize,
        },
        tokens: args.tokens as usize,
        splits,
    };

    // SAFETY: the launcher validated every buffer for the shape; every worker
    // of the shire calls wait_shire once, and every worker of the launch
    // reaches the barrier below, the conditions being those of the arguments
    // alone.
    unsafe {
        invalidate_share(
            worker.minion as usize,
            args.input as usize,
            args.input_stride as usize,
            args.cols as usize * 4 / LINE,
            product.tokens,
        );
        if !wait_shire(worker.shire) {
            return STATUS_BARRIER_TIMEOUT;
        }
    }

    // Item `whole_groups + j` is split row group `j / splits` (row group
    // `whole_groups + j / splits`) over split `j % splits`.
    let split_groups = groups - whole_groups;
    let items = whole_groups + split_groups * splits;
    let mut zero_loaded = product.tokens % TILE != PADDED_TOKENS;
    for item in worker.items(items) {
        // SAFETY: as above; the scratchpad lines belong to this Minion, and
        // the output or workspace lines of the item to this worker alone.
        unsafe {
            if !zero_loaded {
                product.accumulator.load_zero_rows();
                zero_loaded = true;
            }
            if item < whole_groups {
                product.accumulate(item, (0, args.cols as usize));
                product.finish_whole_group(item);
            } else {
                let (split_group, split) = (
                    (item - whole_groups) / splits,
                    (item - whole_groups) % splits,
                );
                product.accumulate(whole_groups + split_group, product.columns(split));
                product.publish(split_group, split);
            }
        }
    }
    if split_groups == 0 || splits == 1 {
        return 0;
    }

    // SAFETY: see above; no other barrier of the device is used here.
    if !unsafe { Barrier::new(args.n_shires, worker).wait() } {
        return STATUS_BARRIER_TIMEOUT;
    }
    for line in worker.items(split_groups * product.tokens) {
        let (split_group, token) = (line / product.tokens, line % product.tokens);
        // SAFETY: the partial sums are complete since the barrier; the output
        // line belongs to this worker alone.
        unsafe {
            product.combine(split_group, token);
            product.finish(whole_groups + split_group, token);
        }
    }
    0
}

/// The validated shape of one matrix-matrix product, and the scratchpad lines
/// of the Minion.
struct Product<'a> {
    args: &'a MatmulArgs,
    accumulator: Accumulator,
    rows: StridedRows,
    tokens: usize,
    splits: usize,
}

impl Product<'_> {
    /// First column and number of columns of split `split`.
    fn columns(&self, split: usize) -> (usize, usize) {
        let split_columns = self.args.split_columns as usize;
        let first = split * split_columns;
        (first, split_columns.min(self.accumulator.cols - first))
    }

    /// Leaves in the accumulators the products of row group `group` over the
    /// column range `(first, count)` with every token.
    ///
    /// # Safety
    /// As for [`Accumulator::accumulate`].
    unsafe fn accumulate(&self, group: usize, columns: (usize, usize)) {
        let weights = self.args.weights as usize;
        // SAFETY: per the caller.
        unsafe {
            self.accumulator
                .accumulate(weights, group, columns, self.tokens, &self.rows);
        }
    }

    /// Writes the accumulators of every token to the output lines of row
    /// group `group`, having added the addend.
    ///
    /// # Safety
    /// The accumulators must hold the complete products; the output and the
    /// addend must be valid for the shape.
    unsafe fn finish_whole_group(&self, group: usize) {
        for token in 0..self.tokens {
            // SAFETY: per the caller.
            unsafe {
                self.accumulator.load(token);
                self.finish(group, token);
            }
        }
    }

    /// Address of the partial sums of split `split` for token `token` of
    /// split row group `split_group`.
    fn partial(&self, split_group: usize, token: usize, split: usize) -> usize {
        self.args.workspace as usize
            + matmul_partial_offset(
                split_group as u32,
                token as u32,
                split as u32,
                self.args.tokens,
                self.splits as u32,
            ) as usize
    }

    /// Writes the accumulators of every token to the workspace as the partial
    /// sums of `(split_group, split)`, visible in L3.
    ///
    /// # Safety
    /// The workspace must be valid for the shape, and the lines of
    /// `(split_group, split)` written by this hart alone.
    unsafe fn publish(&self, split_group: usize, split: usize) {
        for token in 0..self.tokens {
            // SAFETY: per the caller.
            unsafe {
                self.accumulator.load(token);
                publish_partial(self.partial(split_group, token, split));
            }
        }
    }

    /// Leaves in f0 and f1 the sum of the partial sums of token `token` of
    /// split row group `split_group`, in the order of the splits.
    ///
    /// # Safety
    /// As for [`combine_partials`].
    unsafe fn combine(&self, split_group: usize, token: usize) {
        // SAFETY: per the caller; the lines of one token are consecutive.
        unsafe { combine_partials(self.partial(split_group, token, 0), self.splits) }
    }

    /// Adds the addend, if any, to the sums of row group `group` and token
    /// `token` in f0 and f1, and writes the output line back to memory.
    ///
    /// # Safety
    /// The output and addend must be valid for the shape; the output line
    /// belongs to this worker alone.
    unsafe fn finish(&self, group: usize, token: usize) {
        let args = self.args;
        let output = args.output as usize + token * args.output_stride as usize + group * LINE;
        let addend = (args.addend != 0)
            .then(|| args.addend as usize + token * args.addend_stride as usize + group * LINE);
        // SAFETY: per the caller.
        unsafe { finish_line(output, addend) }
    }
}

/// Writes the 16 partial sums in f0 and f1 to the line at `partial`, visible
/// in L3.
///
/// # Safety
/// The line must be writable, and written by this hart alone.
pub unsafe fn publish_partial(partial: usize) {
    // SAFETY: per the caller.
    unsafe {
        store_ps(0, partial);
        store_ps(1, partial + HIGH_HALF);
        cache_writeback_to(CacheDest::L3, partial, LINE);
    }
}

/// Leaves in f0 and f1 the sum of the `splits` consecutive lines of partial
/// sums at `partials`, in their order.
///
/// # Safety
/// Every partial sum must be visible in L3, and none is written until the end
/// of the operator.
pub unsafe fn combine_partials(partials: usize, splits: usize) {
    // SAFETY: per the caller.
    unsafe {
        cache_invalidate_to(CacheDest::L3, partials, splits * LINE);
        load_ps(0, partials);
        load_ps(1, partials + HIGH_HALF);
        for split in 1..splits {
            load_ps(8, partials + split * LINE);
            load_ps(9, partials + split * LINE + HIGH_HALF);
            fadd_ps::<0, 0, 8>();
            fadd_ps::<1, 1, 9>();
        }
    }
}

/// Adds the line at `addend`, if any, to the sums in f0 and f1, and writes
/// them to the line at `output` and back to memory.
///
/// # Safety
/// The lines must be valid, and that of the output written by this hart
/// alone.
pub unsafe fn finish_line(output: usize, addend: Option<usize>) {
    // SAFETY: per the caller.
    unsafe {
        if let Some(addend) = addend {
            cache_invalidate(addend, LINE);
            load_ps(8, addend);
            load_ps(9, addend + HIGH_HALF);
            fadd_ps::<0, 0, 8>();
            fadd_ps::<1, 1, 9>();
        }
        store_ps(0, output);
        store_ps(1, output + HIGH_HALF);
        cache_writeback(output, LINE);
    }
}

/// Invalidates the share of Minion `minion` of a shire of the lines of
/// `vectors` vectors of `lines_per_vector` lines, `stride` bytes apart from
/// `address`.
///
/// # Safety
/// The vectors must be readable.
pub unsafe fn invalidate_share(
    minion: usize,
    address: usize,
    stride: usize,
    lines_per_vector: usize,
    vectors: usize,
) {
    let lines = vectors * lines_per_vector;
    let minions = MINIONS_PER_SHIRE as usize;
    let mut line = minion * lines / minions;
    let end = (minion + 1) * lines / minions;
    while line < end {
        let (vector, offset) = (line / lines_per_vector, line % lines_per_vector);
        let count = (lines_per_vector - offset).min(end - line);
        // SAFETY: per the caller.
        unsafe { cache_invalidate(address + vector * stride + offset * LINE, count * LINE) };
        line += count;
    }
}

/// The rows of the first operand of an [`Accumulator`]: one input vector for
/// each accumulator.
pub trait InputRows {
    /// Loads 16 elements from byte `offset` of the vectors `first .. first +
    /// count` (at most 16, within one tile) to the L1 scratchpad lines from
    /// `starts[0]`, and with `second` the 16 that follow to those from
    /// `starts[1]`. The last loads of the two parts are left outstanding,
    /// under the events `Load0` and `Load1`.
    ///
    /// # Safety
    /// The vectors must be readable and current in the L2 of the shire, and
    /// no tensor load outstanding.
    unsafe fn load(
        &self,
        first: usize,
        count: usize,
        offset: usize,
        starts: [usize; 2],
        second: bool,
    );
}

/// Vectors at a constant stride.
struct StridedRows {
    address: usize,
    stride: usize,
}

impl InputRows for StridedRows {
    #[inline(always)]
    unsafe fn load(
        &self,
        first: usize,
        count: usize,
        offset: usize,
        starts: [usize; 2],
        second: bool,
    ) {
        let address = self.address + first * self.stride + offset;
        let (rows, stride) = ((count - 1) as u8, self.stride as u64);
        // SAFETY: per the caller.
        unsafe {
            tensor_load(address, starts[0] as u8, rows, false, stride);
            if second {
                tensor_load(address + LINE, starts[1] as u8, rows, true, stride);
            }
        }
    }
}

/// The products of one row group of a matrix with a batch of vectors, in the
/// scratchpad lines of a Minion (see the module documentation).
pub struct Accumulator {
    pub format: WeightFormat,
    /// Columns of the matrix.
    pub cols: usize,
    /// Lead of the L2 prefetch of the weights, in bytes.
    pub prefetch_lead: usize,
    /// Address of the first scratchpad line of this Minion.
    pub scratchpad: usize,
}

impl Accumulator {
    /// The products with matrices of `cols` columns in `format`, for the
    /// Minion of `worker`.
    pub fn new(format: WeightFormat, cols: u32, prefetch_lead_bytes: u32, worker: Worker) -> Self {
        Self {
            format,
            cols: cols as usize,
            prefetch_lead: prefetch_lead_bytes as usize,
            scratchpad: scp_shire_base(worker.shire)
                + matmul_scratchpad_line(worker.minion) as usize * LINE,
        }
    }

    /// Address of the accumulators of vector `vector`: one line, 16 rows.
    fn line(&self, vector: usize) -> usize {
        self.scratchpad + STRIP_BYTES + vector * LINE
    }

    /// Loads the accumulators of vector `vector` into f0 and f1.
    ///
    /// # Safety
    /// The accumulators must have been written by this hart.
    pub unsafe fn load(&self, vector: usize) {
        let accumulators = self.line(vector);
        // SAFETY: per the caller.
        unsafe {
            load_ps(0, accumulators);
            load_ps(1, accumulators + HIGH_HALF);
        }
    }

    /// Writes the zero line, and loads it as the last row of the `A`
    /// operands of a padded tile. No tile overwrites these rows.
    ///
    /// # Safety
    /// The scratchpad lines must belong to this Minion; no FP register may
    /// hold a live value.
    pub unsafe fn load_zero_rows(&self) {
        let zero = self.scratchpad + ZERO_OFFSET;
        // SAFETY: per the caller; the write-back completes before the loads.
        unsafe {
            broadcast_ps_bits(0, 0);
            store_ps(0, zero);
            store_ps(0, zero + HIGH_HALF);
            cache_writeback_to(CacheDest::L2, zero, LINE);
            for block in 0..2 {
                let start = PADDED_START + 8 * block + PADDED_TOKENS;
                tensor_load(zero, start as u8, 0, false, LINE as u64);
            }
        }
        tensor_wait(TensorEvent::Load0);
    }

    /// Leaves in the accumulators the products of row group `group` of the
    /// matrix at `weights` over the column range `(first, count)`, whose
    /// bounds are multiples of the format's granularity, with the first
    /// `vectors` vectors of `rows`.
    ///
    /// # Safety
    /// The weights must be valid for the shape, the vectors as
    /// [`InputRows::load`] requires, and the zero rows loaded
    /// ([`load_zero_rows`](Self::load_zero_rows)) if a tile has four vectors.
    pub unsafe fn accumulate<R: InputRows>(
        &self,
        weights: usize,
        group: usize,
        (first, count): (usize, usize),
        vectors: usize,
        rows: &R,
    ) {
        let start = weights + self.format.weights_offset(group, first, self.cols);
        let end = weights + self.format.weights_offset(group, first + count, self.cols);
        // SAFETY: per the caller; the prefetches lie within the matrix.
        unsafe {
            let mut prefetch = RollingPrefetch::start(start, end, self.prefetch_lead);
            let mut column = 0;
            while column < count {
                let columns = STRIP_COLUMNS.min(count - column);
                self.convert_strip(start, column, columns, &mut prefetch);
                cache_writeback_to(CacheDest::L2, self.scratchpad, columns * LINE);
                let mut vector = 0;
                while vector < vectors {
                    let tile = (vector, TILE.min(vectors - vector));
                    self.accumulate_tile(tile, first + column, columns, column == 0, rows);
                    vector += tile.1;
                }
                column += columns;
            }
        }
    }

    /// Adds to the accumulators of the vectors `first .. first + count` (at
    /// most 16) their products with the converted strip, which holds columns
    /// `column .. column + columns`; with `initial`, sets them instead.
    ///
    /// # Safety
    /// As for [`accumulate`](Self::accumulate); the converted strip must have
    /// been written back to L2.
    #[inline(always)]
    unsafe fn accumulate_tile<R: InputRows>(
        &self,
        (first, count): (usize, usize),
        column: usize,
        columns: usize,
        initial: bool,
        rows: &R,
    ) {
        let (starts, a_rows) = if count == PADDED_TOKENS {
            ([PADDED_START, PADDED_START + 8], count + 1)
        } else {
            ([0, TILE], count)
        };
        let accumulators = self.line(first);
        let blocks = columns / TILE;
        // SAFETY: per the caller; the order of the operations is that of the
        // module documentation.
        unsafe {
            let multiply = |block: usize| {
                tensor_load_b(
                    self.scratchpad + block * TILE * LINE,
                    (TILE - 1) as u8,
                    false,
                    LINE as u64,
                    false,
                );
                tensor_fma32(fma32_xs(
                    3,
                    (a_rows - 1) as u8,
                    (TILE - 1) as u8,
                    0,
                    true,
                    0,
                    starts[block % 2] as u8,
                    initial && block == 0,
                    false,
                ));
            };
            let mut block = 0;
            while block < blocks {
                let second = block + 1 < blocks;
                rows.load(first, count, column * 4 + block * LINE, starts, second);
                if block == 0 && !initial {
                    load_c_tile(accumulators);
                }
                tensor_wait(TensorEvent::Load0);
                multiply(block);
                if second {
                    // TensorLoadB carries identifier 0, so that this wait is
                    // for the second `A` operand alone.
                    tensor_wait(TensorEvent::Load1);
                    multiply(block + 1);
                }
                tensor_wait(TensorEvent::Fma);
                block += 2;
            }
            store_c_tile(accumulators);
        }
    }

    /// Converts columns `column .. column + columns` of an item to f32 in the
    /// strip lines of the scratchpad, `item` being the address of the weights
    /// of the first column of the item.
    ///
    /// # Safety
    /// The weights of the item must be readable; no FP register may hold a
    /// live value.
    unsafe fn convert_strip(
        &self,
        item: usize,
        column: usize,
        columns: usize,
        prefetch: &mut RollingPrefetch,
    ) {
        let strip = self.scratchpad;
        let factors = self.scratchpad + FACTORS_OFFSET;
        // SAFETY: per the caller; the factors of a super-block are stored at
        // its first strip, an item being of whole super-blocks.
        unsafe {
            match self.format {
                WeightFormat::F16 => {
                    let weights = item + column * COLUMN_BYTES;
                    prefetch.advance(weights);
                    for block in 0..columns / 4 {
                        convert_f16_columns(
                            weights + block * 4 * COLUMN_BYTES,
                            strip + block * 4 * LINE,
                        );
                    }
                }
                WeightFormat::Q8_0 => {
                    let block_columns = Q8_0_BLOCK_COLUMNS as usize;
                    let block_bytes = Q8_0_GROUP_BLOCK_BYTES as usize;
                    let weights = item + column / block_columns * block_bytes;
                    prefetch.advance(weights);
                    for block in 0..columns / block_columns {
                        convert_q8_0_block(
                            weights + block * block_bytes,
                            strip + block * block_columns * LINE,
                        );
                    }
                }
                WeightFormat::Q4_K => {
                    let block_columns = Q4_K_BLOCK_COLUMNS as usize;
                    let super_block =
                        item + column / block_columns * Q4_K_GROUP_BLOCK_BYTES as usize;
                    let chunk = column % block_columns / STRIP_COLUMNS;
                    let weights = super_block + chunk * Q4_K_CHUNK_BYTES;
                    prefetch.advance(weights);
                    if chunk == 0 {
                        store_q4_k_factors(super_block, factors);
                    }
                    convert_q4_k_chunk(weights, factors, strip);
                }
                WeightFormat::Q6_K => {
                    let block_columns = Q6_K_BLOCK_COLUMNS as usize;
                    let super_block =
                        item + column / block_columns * Q6_K_GROUP_BLOCK_BYTES as usize;
                    let quarter = column % block_columns / STRIP_COLUMNS;
                    let weights = super_block + quarter * Q6_K_QUARTER_BYTES;
                    prefetch.advance(weights);
                    if quarter == 0 {
                        store_q6_k_factors(super_block, factors);
                    }
                    convert_q6_k_quarter(weights, factors, strip);
                }
            }
        }
    }
}

/// Converts four columns of f16 weights at `weights` (32 bytes each) to the
/// four lines at `strip`.
///
/// # Safety
/// The weights must be readable and the lines writable; no FP register may
/// hold a live value.
#[inline(always)]
unsafe fn convert_f16_columns(weights: usize, strip: usize) {
    // SAFETY: per the caller. The words of column k are in f(8 + k), its low
    // rows in f(2 k) and its high rows in f(2 k + 1); each half is copied
    // into both halves of its lane, with f(12 + k) and f(16 + k) as
    // temporaries.
    unsafe {
        load_ps(8, weights);
        load_ps(9, weights + COLUMN_BYTES);
        load_ps(10, weights + 2 * COLUMN_BYTES);
        load_ps(11, weights + 3 * COLUMN_BYTES);
        shift_left_16_pi::<12, 8>();
        shift_left_16_pi::<13, 9>();
        shift_left_16_pi::<14, 10>();
        shift_left_16_pi::<15, 11>();
        shift_right_16_pi::<16, 8>();
        shift_right_16_pi::<17, 9>();
        shift_right_16_pi::<18, 10>();
        shift_right_16_pi::<19, 11>();
        shift_right_16_pi::<0, 12>();
        shift_right_16_pi::<2, 13>();
        shift_right_16_pi::<4, 14>();
        shift_right_16_pi::<6, 15>();
        shift_left_16_pi::<1, 16>();
        shift_left_16_pi::<3, 17>();
        shift_left_16_pi::<5, 18>();
        shift_left_16_pi::<7, 19>();
        or_pi::<0, 0, 12>();
        or_pi::<2, 2, 13>();
        or_pi::<4, 4, 14>();
        or_pi::<6, 6, 15>();
        or_pi::<1, 1, 16>();
        or_pi::<3, 3, 17>();
        or_pi::<5, 5, 18>();
        or_pi::<7, 7, 19>();
        convert_f16_ps::<0, 0>();
        convert_f16_ps::<1, 1>();
        convert_f16_ps::<2, 2>();
        convert_f16_ps::<3, 3>();
        convert_f16_ps::<4, 4>();
        convert_f16_ps::<5, 5>();
        convert_f16_ps::<6, 6>();
        convert_f16_ps::<7, 7>();
        store_four_columns::<0>(strip);
    }
}

/// Stores the four columns in `f{BASE}` .. `f{BASE + 7}` (rows `0..8` of
/// column `k` in `f{BASE + 2 k}`, rows `8..16` in `f{BASE + 2 k + 1}`) to the
/// four lines at `strip`.
///
/// # Safety
/// The lines must be writable, and the registers hold the columns.
#[inline(always)]
unsafe fn store_four_columns<const BASE: u8>(strip: usize) {
    const { assert!(BASE <= 24, "store_four_columns: FP register above f31") };
    // SAFETY: per the caller.
    unsafe {
        fp_asm!(
            ".insn s 0x27, 5, f{r0}, 0({strip})",
            ".insn s 0x27, 5, f{r1}, 32({strip})",
            ".insn s 0x27, 5, f{r2}, 64({strip})",
            ".insn s 0x27, 5, f{r3}, 96({strip})",
            ".insn s 0x27, 5, f{r4}, 128({strip})",
            ".insn s 0x27, 5, f{r5}, 160({strip})",
            ".insn s 0x27, 5, f{r6}, 192({strip})",
            ".insn s 0x27, 5, f{r7}, 224({strip})",
            strip = in(reg) strip,
            r0 = const BASE,
            r1 = const BASE + 1,
            r2 = const BASE + 2,
            r3 = const BASE + 3,
            r4 = const BASE + 4,
            r5 = const BASE + 5,
            r6 = const BASE + 6,
            r7 = const BASE + 7,
            options(nostack),
        )
    }
}

/// Converts one Q8_0 block of 32 columns at `weights` to the 32 lines at
/// `strip`.
///
/// # Safety
/// The block must be readable and the lines writable; no FP register may
/// hold a live value.
#[inline(always)]
unsafe fn convert_q8_0_block(weights: usize, strip: usize) {
    // SAFETY: per the caller. The scales are in f30 (low rows) and f31 (high
    // rows); an f16 times a power of two is exact in f32.
    unsafe {
        load_q8_0_scale_block(weights);
        convert_q8_0_scales();
        broadcast_ps_bits(Q8_0_UNBIAS_BITS, 8);
        fmul_ps::<30, 30, 8>();
        fmul_ps::<31, 31, 8>();
        for entry in 0..8 {
            convert_q8_0_columns(
                weights + Q8_0_SCALE_BYTES + entry * LINE,
                strip + entry * 4 * LINE,
            );
        }
    }
}

/// Converts the four columns of quantised values at `values` (64 bytes) to
/// the four lines at `strip`, each the signed byte times the scale of its
/// row in f30 or f31, exactly.
///
/// # Safety
/// The values must be readable and the lines writable; f0..f9 must hold no
/// live value.
#[inline(always)]
unsafe fn convert_q8_0_columns(values: usize, strip: usize) {
    // SAFETY: per the caller.
    unsafe {
        load_ps(8, values);
        load_ps(9, values + HIGH_HALF);
        fp_asm!(
            // Byte j to the top of the lane (no shift for j = 3).
            ".insn r 0x7b, 1, 39, f0, f8, f24",
            ".insn r 0x7b, 1, 39, f1, f9, f24",
            ".insn r 0x7b, 1, 39, f2, f8, f16",
            ".insn r 0x7b, 1, 39, f3, f9, f16",
            ".insn r 0x7b, 1, 39, f4, f8, f8",
            ".insn r 0x7b, 1, 39, f5, f9, f8",
            // Arithmetic shift down by 24: the signed value.
            ".insn r 0x7b, 7, 39, f0, f0, f24",
            ".insn r 0x7b, 7, 39, f1, f1, f24",
            ".insn r 0x7b, 7, 39, f2, f2, f24",
            ".insn r 0x7b, 7, 39, f3, f3, f24",
            ".insn r 0x7b, 7, 39, f4, f4, f24",
            ".insn r 0x7b, 7, 39, f5, f5, f24",
            ".insn r 0x7b, 7, 39, f6, f8, f24",
            ".insn r 0x7b, 7, 39, f7, f9, f24",
            // FCVT.PS.PW.
            ".insn r 0x7b, 0, 104, f0, f0, f0",
            ".insn r 0x7b, 0, 104, f1, f1, f0",
            ".insn r 0x7b, 0, 104, f2, f2, f0",
            ".insn r 0x7b, 0, 104, f3, f3, f0",
            ".insn r 0x7b, 0, 104, f4, f4, f0",
            ".insn r 0x7b, 0, 104, f5, f5, f0",
            ".insn r 0x7b, 0, 104, f6, f6, f0",
            ".insn r 0x7b, 0, 104, f7, f7, f0",
            // FMUL.PS by the scale of the row.
            ".insn r 0x7b, 0, 8, f0, f0, f30",
            ".insn r 0x7b, 0, 8, f1, f1, f31",
            ".insn r 0x7b, 0, 8, f2, f2, f30",
            ".insn r 0x7b, 0, 8, f3, f3, f31",
            ".insn r 0x7b, 0, 8, f4, f4, f30",
            ".insn r 0x7b, 0, 8, f5, f5, f31",
            ".insn r 0x7b, 0, 8, f6, f6, f30",
            ".insn r 0x7b, 0, 8, f7, f7, f31",
            options(nomem, nostack),
        );
        store_four_columns::<0>(strip);
    }
}

/// `f{DEST} = f{SOURCE} << LEFT >> RIGHT` in each 32-bit lane (FSLLI.PI,
/// FSRLI.PI): the unsigned field of `32 - RIGHT` bits at bit `RIGHT - LEFT`.
///
/// # Safety
/// `f{DEST}` must hold no live value other than, possibly, `f{SOURCE}`.
#[inline(always)]
unsafe fn extract_field_pi<const DEST: u8, const SOURCE: u8, const LEFT: u8, const RIGHT: u8>() {
    const {
        assert!(
            DEST < 32 && SOURCE < 32 && LEFT <= RIGHT && RIGHT < 32,
            "extract_field_pi: register or shift out of range"
        )
    };
    // SAFETY: writes only f{DEST}.
    unsafe {
        fp_asm!(
            ".insn r 0x7b, 1, 39, f{d}, f{s}, f{left}",
            ".insn r 0x7b, 5, 39, f{d}, f{d}, f{right}",
            d = const DEST,
            s = const SOURCE,
            left = const LEFT,
            right = const RIGHT,
            options(nomem, nostack),
        )
    }
}

/// FCVT.PS.PW of `f{REGISTER}` in place.
///
/// # Safety
/// `f{REGISTER}` must hold eight 32-bit integers.
#[inline(always)]
unsafe fn convert_words_ps<const REGISTER: u8>() {
    const { assert!(REGISTER < 32, "convert_words_ps: FP register above f31") };
    // SAFETY: writes only f{REGISTER}.
    unsafe {
        fp_asm!(
            ".insn r 0x7b, 0, 104, f{r}, f{r}, f0",
            r = const REGISTER,
            options(nomem, nostack),
        )
    }
}

/// Stores to the two lines at `factors` the factors `d` and `n` of the 16
/// rows of the Q4_K super-block at `super_block`, as f32 without their
/// exponent bias. Byte `c` of the word that holds both (d in the low half)
/// is the top byte of the scale word of chunk `c`.
///
/// # Safety
/// The super-block must be readable and the lines writable; no FP register
/// may hold a live value.
#[inline(always)]
unsafe fn store_q4_k_factors(super_block: usize, factors: usize) {
    // SAFETY: per the caller.
    unsafe {
        broadcast_ps_bits(Q4_K_UNBIAS_BITS, 10);
        for half in 0..2 {
            let words = super_block + Q4_K_CHUNK_WORDS_OFFSET + half * HIGH_HALF;
            load_ps(0, words);
            load_ps(1, words + Q4_K_CHUNK_BYTES);
            load_ps(2, words + 2 * Q4_K_CHUNK_BYTES);
            load_ps(3, words + 3 * Q4_K_CHUNK_BYTES);
            fp_asm!(
                // Top bytes of chunks 0, 1 and 2 to bytes 0, 1 and 2; that
                // of chunk 3 is in place.
                ".insn r 0x7b, 5, 39, f0, f0, f24",
                ".insn r 0x7b, 5, 39, f1, f1, f24",
                ".insn r 0x7b, 5, 39, f2, f2, f24",
                ".insn r 0x7b, 5, 39, f3, f3, f24",
                ".insn r 0x7b, 1, 39, f1, f1, f8",
                ".insn r 0x7b, 1, 39, f2, f2, f16",
                ".insn r 0x7b, 1, 39, f3, f3, f24",
                ".insn r 0x7b, 6, 3, f0, f0, f1",
                ".insn r 0x7b, 6, 3, f2, f2, f3",
                ".insn r 0x7b, 6, 3, f0, f0, f2",
                options(nomem, nostack),
            );
            replicate_low_pi::<4, 0, 6>();
            replicate_high_pi::<5, 0, 7>();
            convert_f16_ps::<4, 4>();
            convert_f16_ps::<5, 5>();
            fmul_ps::<4, 4, 10>();
            fmul_ps::<5, 5, 10>();
            store_ps(4, factors + half * HIGH_HALF);
            store_ps(5, factors + LINE + half * HIGH_HALF);
        }
    }
}

/// Converts the Q4_K chunk of 64 columns at `chunk`, of a super-block whose
/// factors are at `factors`, to the 64 lines at `strip`.
///
/// # Safety
/// The chunk and the factors must be readable and the lines writable; no FP
/// register may hold a live value.
#[inline(always)]
unsafe fn convert_q4_k_chunk(chunk: usize, factors: usize, strip: usize) {
    let words = chunk + Q4_K_CHUNK_WORDS_OFFSET;
    // SAFETY: per the caller. f20..f23 become d s of the first sub-block (low
    // rows, high rows) and of the second; f24..f27 likewise n m.
    unsafe {
        load_ps(28, words);
        load_ps(29, words + HIGH_HALF);
        extract_field_pi::<20, 28, 26, 26>();
        extract_field_pi::<21, 29, 26, 26>();
        extract_field_pi::<22, 28, 20, 26>();
        extract_field_pi::<23, 29, 20, 26>();
        extract_field_pi::<24, 28, 14, 26>();
        extract_field_pi::<25, 29, 14, 26>();
        extract_field_pi::<26, 28, 8, 26>();
        extract_field_pi::<27, 29, 8, 26>();
        convert_words_ps::<20>();
        convert_words_ps::<21>();
        convert_words_ps::<22>();
        convert_words_ps::<23>();
        convert_words_ps::<24>();
        convert_words_ps::<25>();
        convert_words_ps::<26>();
        convert_words_ps::<27>();
        load_ps(16, factors);
        load_ps(17, factors + HIGH_HALF);
        load_ps(18, factors + LINE);
        load_ps(19, factors + LINE + HIGH_HALF);
        fmul_ps::<20, 20, 16>();
        fmul_ps::<21, 21, 17>();
        fmul_ps::<22, 22, 16>();
        fmul_ps::<23, 23, 17>();
        fmul_ps::<24, 24, 18>();
        fmul_ps::<25, 25, 19>();
        fmul_ps::<26, 26, 18>();
        fmul_ps::<27, 27, 19>();
        for entry in 0..8 {
            convert_q4_k_entry(chunk + entry * LINE, strip + entry * 4 * LINE);
        }
    }
}

/// Converts the 64 bytes of nibbles at `entry`: the low nibbles are four
/// columns of the first sub-block, converted to the four lines at `strip`,
/// and the high nibbles four columns of the second, converted to the lines
/// 32 further.
///
/// # Safety
/// The entry must be readable and the lines writable; f20..f27 must hold the
/// factors as [`convert_q4_k_chunk`] leaves them, and f0..f17 no live value.
#[inline(always)]
unsafe fn convert_q4_k_entry(entry: usize, strip: usize) {
    // SAFETY: per the caller.
    unsafe {
        load_ps(16, entry);
        load_ps(17, entry + HIGH_HALF);
        fp_asm!(
            // Low nibble of byte b to bits 0..4: f(2 b) and f(2 b + 1).
            ".insn r 0x7b, 5, 39, f2, f16, f8",
            ".insn r 0x7b, 5, 39, f3, f17, f8",
            ".insn r 0x7b, 5, 39, f4, f16, f16",
            ".insn r 0x7b, 5, 39, f5, f17, f16",
            ".insn r 0x7b, 5, 39, f6, f16, f24",
            ".insn r 0x7b, 5, 39, f7, f17, f24",
            // High nibble of byte b: f(8 + 2 b) and f(9 + 2 b).
            ".insn r 0x7b, 5, 39, f8, f16, f4",
            ".insn r 0x7b, 5, 39, f9, f17, f4",
            ".insn r 0x7b, 5, 39, f10, f16, f12",
            ".insn r 0x7b, 5, 39, f11, f17, f12",
            ".insn r 0x7b, 5, 39, f12, f16, f20",
            ".insn r 0x7b, 5, 39, f13, f17, f20",
            ".insn r 0x7b, 5, 39, f14, f16, f28",
            ".insn r 0x7b, 5, 39, f15, f17, f28",
            // FANDI.PI 15; the last pair holds the nibble alone.
            ".insn r 0x3f, 1, 2, f0, f16, f15",
            ".insn r 0x3f, 1, 2, f1, f17, f15",
            ".insn r 0x3f, 1, 2, f2, f2, f15",
            ".insn r 0x3f, 1, 2, f3, f3, f15",
            ".insn r 0x3f, 1, 2, f4, f4, f15",
            ".insn r 0x3f, 1, 2, f5, f5, f15",
            ".insn r 0x3f, 1, 2, f6, f6, f15",
            ".insn r 0x3f, 1, 2, f7, f7, f15",
            ".insn r 0x3f, 1, 2, f8, f8, f15",
            ".insn r 0x3f, 1, 2, f9, f9, f15",
            ".insn r 0x3f, 1, 2, f10, f10, f15",
            ".insn r 0x3f, 1, 2, f11, f11, f15",
            ".insn r 0x3f, 1, 2, f12, f12, f15",
            ".insn r 0x3f, 1, 2, f13, f13, f15",
            // FCVT.PS.PW.
            ".insn r 0x7b, 0, 104, f0, f0, f0",
            ".insn r 0x7b, 0, 104, f1, f1, f0",
            ".insn r 0x7b, 0, 104, f2, f2, f0",
            ".insn r 0x7b, 0, 104, f3, f3, f0",
            ".insn r 0x7b, 0, 104, f4, f4, f0",
            ".insn r 0x7b, 0, 104, f5, f5, f0",
            ".insn r 0x7b, 0, 104, f6, f6, f0",
            ".insn r 0x7b, 0, 104, f7, f7, f0",
            ".insn r 0x7b, 0, 104, f8, f8, f0",
            ".insn r 0x7b, 0, 104, f9, f9, f0",
            ".insn r 0x7b, 0, 104, f10, f10, f0",
            ".insn r 0x7b, 0, 104, f11, f11, f0",
            ".insn r 0x7b, 0, 104, f12, f12, f0",
            ".insn r 0x7b, 0, 104, f13, f13, f0",
            ".insn r 0x7b, 0, 104, f14, f14, f0",
            ".insn r 0x7b, 0, 104, f15, f15, f0",
            // FMADD.PS: q (d s) + n m.
            ".insn r4 0x5b, 0, 0, f0, f0, f20, f24",
            ".insn r4 0x5b, 0, 0, f1, f1, f21, f25",
            ".insn r4 0x5b, 0, 0, f2, f2, f20, f24",
            ".insn r4 0x5b, 0, 0, f3, f3, f21, f25",
            ".insn r4 0x5b, 0, 0, f4, f4, f20, f24",
            ".insn r4 0x5b, 0, 0, f5, f5, f21, f25",
            ".insn r4 0x5b, 0, 0, f6, f6, f20, f24",
            ".insn r4 0x5b, 0, 0, f7, f7, f21, f25",
            ".insn r4 0x5b, 0, 0, f8, f8, f22, f26",
            ".insn r4 0x5b, 0, 0, f9, f9, f23, f27",
            ".insn r4 0x5b, 0, 0, f10, f10, f22, f26",
            ".insn r4 0x5b, 0, 0, f11, f11, f23, f27",
            ".insn r4 0x5b, 0, 0, f12, f12, f22, f26",
            ".insn r4 0x5b, 0, 0, f13, f13, f23, f27",
            ".insn r4 0x5b, 0, 0, f14, f14, f22, f26",
            ".insn r4 0x5b, 0, 0, f15, f15, f23, f27",
            options(nomem, nostack),
        );
        store_four_columns::<0>(strip);
        store_four_columns::<8>(strip + 32 * LINE);
    }
}

/// Stores to the line at `factors` the factor `d` of the 16 rows of the Q6_K
/// super-block at `super_block`, as f32 without its exponent bias.
///
/// # Safety
/// As for [`store_q4_k_factors`].
#[inline(always)]
unsafe fn store_q6_k_factors(super_block: usize, factors: usize) {
    // SAFETY: per the caller.
    unsafe {
        load_ps(0, super_block + Q6_K_FACTOR_OFFSET);
        broadcast_ps_bits(Q6_K_UNBIAS_BITS, 10);
        replicate_low_pi::<4, 0, 6>();
        replicate_high_pi::<5, 0, 7>();
        convert_f16_ps::<4, 4>();
        convert_f16_ps::<5, 5>();
        fmul_ps::<4, 4, 10>();
        fmul_ps::<5, 5, 10>();
        store_ps(4, factors);
        store_ps(5, factors + HIGH_HALF);
    }
}

/// Converts the Q6_K quarter of 64 columns at `quarter`, of a super-block
/// whose factor is at `factors`, to the 64 lines at `strip`.
///
/// # Safety
/// As for [`convert_q4_k_chunk`].
#[inline(always)]
unsafe fn convert_q6_k_quarter(quarter: usize, factors: usize, strip: usize) {
    let group_bytes = 3 * LINE;
    let values = quarter + LINE;
    // SAFETY: per the caller.
    unsafe {
        convert_q6_k_group::<24>(quarter, factors, values, strip);
        convert_q6_k_group::<16>(quarter, factors, values + group_bytes, strip + TILE * LINE);
        convert_q6_k_group::<8>(
            quarter,
            factors,
            values + 2 * group_bytes,
            strip + 2 * TILE * LINE,
        );
        convert_q6_k_group::<0>(
            quarter,
            factors,
            values + 3 * group_bytes,
            strip + 3 * TILE * LINE,
        );
    }
}

/// Converts the 16 columns whose three value entries are at `values`, and
/// whose signed scale is the byte of the lanes at `scales` that a left shift
/// of `SCALE_SHIFT` brings to the top, to the 16 lines at `strip`.
///
/// # Safety
/// As for [`convert_q4_k_chunk`].
#[inline(always)]
unsafe fn convert_q6_k_group<const SCALE_SHIFT: u8>(
    scales: usize,
    factors: usize,
    values: usize,
    strip: usize,
) {
    // SAFETY: per the caller. f24 and f25 become d s of the low and of the
    // high rows, exactly; f20 and f21 gather the bits of the last column.
    unsafe {
        load_ps(24, scales);
        load_ps(25, scales + HIGH_HALF);
        load_ps(26, factors);
        load_ps(27, factors + HIGH_HALF);
        fp_asm!(
            ".insn r 0x7b, 1, 39, f24, f24, f{shift}",
            ".insn r 0x7b, 1, 39, f25, f25, f{shift}",
            ".insn r 0x7b, 7, 39, f24, f24, f24",
            ".insn r 0x7b, 7, 39, f25, f25, f24",
            ".insn r 0x7b, 0, 104, f24, f24, f0",
            ".insn r 0x7b, 0, 104, f25, f25, f0",
            ".insn r 0x7b, 0, 8, f24, f24, f26",
            ".insn r 0x7b, 0, 8, f25, f25, f27",
            shift = const SCALE_SHIFT,
            options(nomem, nostack),
        );
        convert_q6_k_values(values, strip);
        extract_field_pi::<20, 16, 0, 30>();
        extract_field_pi::<21, 17, 0, 30>();
        convert_q6_k_values(values + LINE, strip + 5 * LINE);
        extract_field_pi::<22, 16, 0, 30>();
        extract_field_pi::<23, 17, 0, 30>();
        fp_asm!(
            ".insn r 0x7b, 1, 39, f22, f22, f2",
            ".insn r 0x7b, 1, 39, f23, f23, f2",
            ".insn r 0x7b, 6, 3, f20, f20, f22",
            ".insn r 0x7b, 6, 3, f21, f21, f23",
            options(nomem, nostack),
        );
        convert_q6_k_values(values + 2 * LINE, strip + 10 * LINE);
        fp_asm!(
            // The third pair of bits carries the sign.
            ".insn r 0x7b, 7, 39, f22, f16, f30",
            ".insn r 0x7b, 7, 39, f23, f17, f30",
            ".insn r 0x7b, 1, 39, f22, f22, f4",
            ".insn r 0x7b, 1, 39, f23, f23, f4",
            ".insn r 0x7b, 6, 3, f20, f20, f22",
            ".insn r 0x7b, 6, 3, f21, f21, f23",
            ".insn r 0x7b, 0, 104, f20, f20, f0",
            ".insn r 0x7b, 0, 104, f21, f21, f0",
            ".insn r 0x7b, 0, 8, f20, f20, f24",
            ".insn r 0x7b, 0, 8, f21, f21, f25",
            options(nomem, nostack),
        );
        store_ps(20, strip + 15 * LINE);
        store_ps(21, strip + 15 * LINE + HIGH_HALF);
    }
}

/// Converts the five 6-bit columns of the value entry at `entry` to the five
/// lines at `strip`, leaving the entry in f16 (low rows) and f17 (high
/// rows).
///
/// # Safety
/// The entry must be readable and the lines writable; f24 and f25 must hold
/// the scales, and f0..f9, f16 and f17 no live value.
#[inline(always)]
unsafe fn convert_q6_k_values(entry: usize, strip: usize) {
    // SAFETY: per the caller.
    unsafe {
        load_ps(16, entry);
        load_ps(17, entry + HIGH_HALF);
        fp_asm!(
            // Bits 6 u .. 6 u + 6 to the top of the lane.
            ".insn r 0x7b, 1, 39, f0, f16, f26",
            ".insn r 0x7b, 1, 39, f1, f17, f26",
            ".insn r 0x7b, 1, 39, f2, f16, f20",
            ".insn r 0x7b, 1, 39, f3, f17, f20",
            ".insn r 0x7b, 1, 39, f4, f16, f14",
            ".insn r 0x7b, 1, 39, f5, f17, f14",
            ".insn r 0x7b, 1, 39, f6, f16, f8",
            ".insn r 0x7b, 1, 39, f7, f17, f8",
            ".insn r 0x7b, 1, 39, f8, f16, f2",
            ".insn r 0x7b, 1, 39, f9, f17, f2",
            // Arithmetic shift down by 26: the signed value.
            ".insn r 0x7b, 7, 39, f0, f0, f26",
            ".insn r 0x7b, 7, 39, f1, f1, f26",
            ".insn r 0x7b, 7, 39, f2, f2, f26",
            ".insn r 0x7b, 7, 39, f3, f3, f26",
            ".insn r 0x7b, 7, 39, f4, f4, f26",
            ".insn r 0x7b, 7, 39, f5, f5, f26",
            ".insn r 0x7b, 7, 39, f6, f6, f26",
            ".insn r 0x7b, 7, 39, f7, f7, f26",
            ".insn r 0x7b, 7, 39, f8, f8, f26",
            ".insn r 0x7b, 7, 39, f9, f9, f26",
            // FCVT.PS.PW.
            ".insn r 0x7b, 0, 104, f0, f0, f0",
            ".insn r 0x7b, 0, 104, f1, f1, f0",
            ".insn r 0x7b, 0, 104, f2, f2, f0",
            ".insn r 0x7b, 0, 104, f3, f3, f0",
            ".insn r 0x7b, 0, 104, f4, f4, f0",
            ".insn r 0x7b, 0, 104, f5, f5, f0",
            ".insn r 0x7b, 0, 104, f6, f6, f0",
            ".insn r 0x7b, 0, 104, f7, f7, f0",
            ".insn r 0x7b, 0, 104, f8, f8, f0",
            ".insn r 0x7b, 0, 104, f9, f9, f0",
            // FMUL.PS by d s of the row.
            ".insn r 0x7b, 0, 8, f0, f0, f24",
            ".insn r 0x7b, 0, 8, f1, f1, f25",
            ".insn r 0x7b, 0, 8, f2, f2, f24",
            ".insn r 0x7b, 0, 8, f3, f3, f25",
            ".insn r 0x7b, 0, 8, f4, f4, f24",
            ".insn r 0x7b, 0, 8, f5, f5, f25",
            ".insn r 0x7b, 0, 8, f6, f6, f24",
            ".insn r 0x7b, 0, 8, f7, f7, f25",
            ".insn r 0x7b, 0, 8, f8, f8, f24",
            ".insn r 0x7b, 0, 8, f9, f9, f25",
            options(nomem, nostack),
        );
        store_four_columns::<0>(strip);
        store_ps(8, strip + 4 * LINE);
        store_ps(9, strip + 4 * LINE + HIGH_HALF);
    }
}
