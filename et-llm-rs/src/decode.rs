//! Host side of the single-token decoding operators of the `decode-rs`
//! kernel image (crate `et-llm-k-rs`): f16 and quantised weight preparation,
//! the rotary table, validating argument builders and a launcher.
//!
//! The operators, their argument structs and the memory layouts they share
//! with the kernels are described in [`crate::abi`] (see [`DecodeHeader`]
//! and the `DECODE_OPERATOR_*` codes). One decoding step of a transformer
//! layer is a sequence of launches:
//!
//! ```text
//! RMS_NORM        x -> h                       attention norm
//! MATVEC_F16      h -> qkv  (+ bias)           concatenated Q, K, V
//! ROPE_APPEND     qkv -> q', key/value caches  at the token's position
//! ATTENTION       q', caches -> a
//! MATVEC_F16      a -> x    (+ x)              output projection, residual
//! RMS_NORM        x -> h                       feed-forward norm
//! MATVEC_F16      h -> gate_up                 concatenated gate and up
//! SWIGLU          gate_up -> g
//! MATVEC_F16      g -> x    (+ x)              down projection, residual
//! ```
//!
//! [`crate::decoder::Decoder`] issues this sequence for every layer of a
//! model. [`DecodeLauncher`] records the launches and execution cycles of
//! each operator in a [`LaunchProfile`].
//!
//! # Programs
//!
//! A launch costs about 100 us of host and firmware time, more than most of
//! these operators take to run. A [`DecodeProgram`] collects a sequence of
//! operators and runs it as one launch of [`DECODE_OPERATOR_PROGRAM`], whose
//! workers pass a device-wide barrier between consecutive operators (see
//! [`ProgramArgs`] and [`BARRIER_MAX_SHIRES`]). The barrier uses the
//! synchronisation hardware of each shire, not memory; the launcher owns a
//! device record in which the program accumulates the cycles of each kind of
//! phase ([`LaunchProfile::phase_total`]).
//!
//! A matrix-vector product with too few row groups of 16 to occupy the
//! workers, or to saturate the DRAM bandwidth, would leave most Minions
//! idle; [`DecodeLauncher::matvec`] therefore divides its columns into
//! splits ([`MatrixFormat::split_columns`]), whose partial sums are combined
//! in a workspace that the launcher allocates (see [`MatvecArgs`]). A product
//! of more row groups than workers leaves the row groups of its full rounds
//! whole and splits those of the last, partial round
//! ([`matvec_whole_groups`]).
//!
//! # Mixtures of experts
//!
//! The experts that a token uses are known only on the device. ROUTE selects
//! them from the logits of the router and writes their indices and weights
//! to a routing record; ROUTED_MATVEC multiplies by a matrix composed of
//! those that the record names in a [`MatrixArray`]; and SCALED_SWIGLU
//! applies the weights ([`DecodeLauncher::route`],
//! [`DecodeLauncher::routed_matvec`], [`DecodeLauncher::scaled_swiglu`]).
//! ATTENTION_BATCH computes the attentions of a batch of tokens in one phase,
//! each token over the positions up to its own
//! ([`DecodeLauncher::attention_batch`]).
//! ROUTED_MATMUL forms the products of ROUTED_MATVEC for a batch of tokens,
//! reading each expert once for all the tokens that use it
//! ([`DecodeLauncher::routed_matmul`]).
//!
//! # Residuals of several streams
//!
//! With hyper-connections a model has several residual streams, of which
//! each part of a layer reads a gated mean and to each of which its output
//! is added with a weight of its own. STREAM_NORM adds the output of the
//! preceding part and normalises every stream; SCALED_SILU is the activation
//! of the bottleneck from which a matrix-vector product forms the gates; and
//! STREAM_SUM forms the gated mean ([`DecodeLauncher::stream_norm`],
//! [`DecodeLauncher::scaled_silu`], [`DecodeLauncher::stream_sum`]).
//!
//! # Injection of an n-gram embedding
//!
//! An embedding of the latest tokens, which the host looks up, may be added
//! to such a residual. From its key and value projections NGRAM_GATE forms a
//! gate for each stream and writes the normalised gated value to a ring over
//! the latest tokens; NGRAM_INJECT adds the gated value and the activation of
//! a dilated causal convolution over the ring to the streams
//! ([`DecodeLauncher::ngram_gate`], [`DecodeLauncher::ngram_inject`]).
//!
//! # Sparse attention
//!
//! An attention may read a selection of the cache positions, chosen in
//! blocks of consecutive tokens by an indexer. From projections of its own,
//! INDEX_APPEND maintains one short key for each complete block and rotates
//! a query of the present token; BLOCK_SCORES scores every block against the
//! query; BLOCK_SELECT marks the tokens of the blocks of the greatest score
//! and those of the incomplete last block; and ATTENTION reads the marked
//! positions ([`DecodeLauncher::index_append`],
//! [`DecodeLauncher::block_scores`], [`DecodeLauncher::block_select`],
//! [`DecodeAttentionBuffers::selection`]). The three operators are issued
//! for every token, so that the operators of a decoding step do not depend
//! on the position; they mark every position until more blocks are complete
//! than an attention reads.
//!
//! # Batches of tokens
//!
//! [`DecodeLauncher::matmul`] applies one matrix to a batch of up to
//! [`MATMUL_MAX_TOKENS`] vectors ([`TokenVectors`]), in any weight format.
//! The matrix is read from memory once for the batch, whereas a sequence of
//! matrix-vector products reads it once per vector; as those products are
//! bounded by the memory bandwidth, the batch is the means of processing a
//! prompt at a greater rate than a generation.
//!
//! # Weight formats
//!
//! A matrix is f16, packed from f32 by [`pack_f16_matrix`], or quantised,
//! packed from the bytes of a GGUF tensor: Q8_0 by [`pack_q8_0_matrix`] at
//! 1.0625 bytes per weight, Q6_K by [`pack_q6_k_matrix`] at 0.8203125 and
//! Q4_K by [`pack_q4_k_matrix`] at 0.5625. A [`DeviceMatrix`] names its
//! address and [`MatrixFormat`], which selects the operator.
//!
//! # Example
//!
//! ```no_run
//! use et_llm::decode::{DecodeLauncher, pack_f16_matrix};
//! use et_soc1::{Device, Result};
//!
//! fn main() -> Result<()> {
//!     let dev = Device::open(0)?;
//!     let kernel = dev.load_kernel(&std::fs::read("decode-rs").unwrap())?;
//!     let n_shires = dev.topology()?.shire_mask.trailing_ones().min(63);
//!     let launcher = DecodeLauncher::new(&dev, &kernel, n_shires)?;
//!
//!     let (rows, cols) = (256, 128);
//!     let matrix = vec![0.5_f32; rows as usize * cols as usize];
//!     let weights = dev.upload(&pack_f16_matrix(rows, cols, &matrix)?)?;
//!     launcher.evict(weights.addr(), weights.byte_len() as u64)?;
//!
//!     let input = dev.upload(&vec![1.0_f32; cols as usize])?;
//!     let output = dev.alloc_array::<f32>(rows as usize)?;
//!     launcher.matvec_f16(weights.addr(), input.addr(), None, output.addr(), rows, cols)?;
//!     let product = dev.download(&output)?;
//!     # let _ = product;
//!     Ok(())
//! }
//! ```

use et_abi::{CACHE_LINE, DeviceArgs};
use et_soc1::transport::Transport;
use et_soc1::{Device, DeviceRegion, Error, LaunchOptions, LaunchResult, LoadedKernel, Result};

use std::cell::{Cell, RefCell};
use std::mem::offset_of;

use et_abi::MINIONS_PER_SHIRE;

use crate::abi::{
    ATTENTION_BATCH_RECORDS, AttentionBatchArgs, BARRIER_MAX_SHIRES, BARRIER_PROBE_EXCHANGE_BYTES,
    BARRIER_PROBE_RECORD_BYTES, BarrierProbeArgs, BlockScoresArgs, BlockSelectArgs, ConvertF16Args,
    DECODE_ATTENTION_PREFETCH_EVERY_HEAD, DECODE_ATTENTION_PREFETCH_FIRST_HEAD,
    DECODE_ATTENTION_VALUES_WITH_OUTPUT, DECODE_ATTENTION_VALUES_WITH_SCORES, DECODE_BLOCK,
    DECODE_CACHE_F16, DECODE_CACHE_F32, DECODE_GATE_SIGMOID, DECODE_GATE_SILU,
    DECODE_OPERATOR_ATTENTION, DECODE_OPERATOR_ATTENTION_BATCH, DECODE_OPERATOR_BARRIER_PROBE,
    DECODE_OPERATOR_BLOCK_SCORES, DECODE_OPERATOR_BLOCK_SELECT, DECODE_OPERATOR_CONVERT_F16,
    DECODE_OPERATOR_DELTA_RULE, DECODE_OPERATOR_EVICT, DECODE_OPERATOR_GATE,
    DECODE_OPERATOR_INDEX_APPEND, DECODE_OPERATOR_MATMUL, DECODE_OPERATOR_MATVEC_F16,
    DECODE_OPERATOR_MATVEC_Q4_K, DECODE_OPERATOR_MATVEC_Q6_K, DECODE_OPERATOR_MATVEC_Q8_0,
    DECODE_OPERATOR_NGRAM_GATE, DECODE_OPERATOR_NGRAM_INJECT, DECODE_OPERATOR_PROGRAM,
    DECODE_OPERATOR_RMS_NORM, DECODE_OPERATOR_ROPE_APPEND, DECODE_OPERATOR_ROUTE,
    DECODE_OPERATOR_ROUTED_MATMUL, DECODE_OPERATOR_ROUTED_MATVEC, DECODE_OPERATOR_SCALED_SILU,
    DECODE_OPERATOR_SCALED_SWIGLU, DECODE_OPERATOR_SHORT_CONVOLUTION, DECODE_OPERATOR_STREAM_NORM,
    DECODE_OPERATOR_STREAM_PROBE, DECODE_OPERATOR_STREAM_SUM, DECODE_OPERATOR_SWIGLU,
    DECODE_ROPE_HALVES, DECODE_ROPE_INTERLEAVED, DecodeAttentionArgs, DecodeHeader, DeltaRuleArgs,
    EvictArgs, GateArgs, IndexAppendArgs, MATMUL_MAX_TOKENS, MATVEC_AWAITS_LINE_FLAGS,
    MATVEC_COMBINE_FAN_IN, MATVEC_JOINS_NEXT, MATVEC_RAISES_LINE_FLAGS, MATVEC_SLOT_BYTES,
    MATVEC_SPREADS_ITEMS, MatmulArgs, MatvecArgs, NgramGateArgs, NgramInjectArgs,
    PROGRAM_MAX_PHASES, PROGRAM_PHASE_BYTES, PROGRAM_RECORD_BYTES, PROGRAM_TABLE_OFFSET,
    ProgramArgs, Q4_K_BLOCK_BYTES, Q4_K_BLOCK_COLUMNS, Q4_K_FACTOR_EXPONENT_BIAS, Q6_K_BLOCK_BYTES,
    Q6_K_BLOCK_COLUMNS, Q6_K_FACTOR_EXPONENT_BIAS, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_COLUMNS,
    Q8_0_SCALE_EXPONENT_BIAS, ROUTED_MATMUL_CONCATENATE, ROUTED_MATMUL_MAX_MATRICES,
    ROUTED_MATMUL_SUM, ROUTING_BYTES, ROUTING_SLOTS, RmsNormArgs, RopeAppendArgs, RouteArgs,
    RoutedMatmulArgs, RoutedMatvecArgs, ScaledSiluArgs, ScaledSwigluArgs, ShortConvolutionArgs,
    StreamNormArgs, StreamSumArgs, SwigluArgs, attention_batch_workspace_bytes, block_key_bytes,
    convolution_ring_row_offset, decode_attention_chunks, decode_attention_pairs_per_shire,
    decode_attention_workspace_bytes, delta_rule_record_bytes, delta_rule_state_bytes,
    delta_rule_workspace_bytes, f16_bits_flushed_from_f32_bits, f16_bits_from_f32_bits,
    f16_matrix_bytes, f16_matrix_word_index, kv_cache_bytes, kv_cache_f16_bytes,
    matmul_workspace_bytes, matvec_line_flags_bytes, matvec_pool, matvec_pool_links,
    matvec_pool_workspace_bytes, matvec_splits, matvec_workspace_bytes, ngram_gate_offset,
    program_args_bytes, program_phase_allowed, program_phase_record_bytes,
    program_phase_record_offset, program_record_offset, q4_k_chunk_word_offset, q4_k_matrix_bytes,
    q4_k_quant_byte_offset, q6_k_factor_byte_offset, q6_k_matrix_bytes, q6_k_quant_word_offset,
    q6_k_scale_byte_offset, q8_0_matrix_bytes, q8_0_quant_byte_offset, q8_0_scale_byte_offset,
    rms_norm_workspace_bytes, selection_block_length_allowed, selection_bytes,
};
use crate::attention::next_launch_epoch;

mod batch;

use batch::BatchArgs;
pub use batch::BatchOperator;

// ---------------------------------------------------------------------------
// f16
// ---------------------------------------------------------------------------

/// Converts `value` to the nearest IEEE 754 binary16 value (round to
/// nearest, ties to even), returned as its bit pattern. Values beyond the
/// f16 range become infinities; a NaN becomes a quiet NaN that keeps the
/// sign and the leading bits of the payload. Subnormal results are produced.
pub fn f16_bits_from_f32(value: f32) -> u16 {
    f16_bits_from_f32_bits(value.to_bits())
}

/// The f32 value of the binary16 bit pattern `bits`; exact for every
/// pattern, subnormals included.
pub fn f32_from_f16_bits(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x03ff);
    let magnitude = match exponent {
        0 => {
            // Zero or subnormal: mantissa units of 2^-24, exact in f32.
            let magnitude = mantissa as f32 * 2.0_f32.powi(-24);
            return if sign == 0 { magnitude } else { -magnitude };
        }
        0x1f => 0x7f80_0000 | (mantissa << 13),
        _ => ((exponent + 112) << 23) | (mantissa << 13),
    };
    f32::from_bits(sign | magnitude)
}

/// Whether the binary16 pattern `bits` is subnormal (nonzero, with a zero
/// exponent field).
pub fn is_f16_subnormal(bits: u16) -> bool {
    bits & 0x7c00 == 0 && bits & 0x03ff != 0
}

/// [`f16_bits_from_f32`] with a subnormal result replaced by a zero of the
/// same sign: the f16 encoding of a weight as [`pack_f16_matrix`] stores it.
///
/// The PRM states that FCVT.PS.F16 flushes subnormal inputs to zero. The
/// packed weights contain no subnormal, so that the device converts each
/// weight to exactly [`f16_round`] of its value whatever the instruction
/// does with subnormals.
pub fn f16_bits_flushed(value: f32) -> u16 {
    f16_bits_flushed_from_f32_bits(value.to_bits())
}

/// `value` rounded to f16 as [`f16_bits_flushed`] rounds it: the value that
/// the device multiplies by when `value` is a weight of a packed matrix.
pub fn f16_round(value: f32) -> f32 {
    f32_from_f16_bits(f16_bits_flushed(value))
}

/// Packs the row-major `rows x cols` matrix `values` into the f16 layout of
/// [`MatvecArgs`] (see [`f16_matrix_word_index`]), with each element
/// rounded by [`f16_bits_flushed`]. The result has `rows cols / 2` words,
/// [`f16_matrix_bytes`]`(rows, cols)` bytes.
///
/// # Errors
/// [`Error::Limit`] when `rows` or `cols` is not a nonzero multiple of
/// [`DECODE_BLOCK`], or `values` does not have `rows cols` elements.
pub fn pack_f16_matrix(rows: u32, cols: u32, values: &[f32]) -> Result<Vec<u32>> {
    check_whole_lines("rows", rows)?;
    check_whole_lines("cols", cols)?;
    let elements = rows as usize * cols as usize;
    if values.len() != elements {
        return Err(limit(format!(
            "a {rows} x {cols} matrix has {elements} elements, not {}",
            values.len()
        )));
    }
    let mut words = vec![0_u32; elements / 2];
    for (row, row_values) in values.chunks_exact(cols as usize).enumerate() {
        for (column, &value) in row_values.iter().enumerate() {
            let (word, high) = f16_matrix_word_index(row as u32, column as u32, cols);
            let half = u32::from(f16_bits_flushed(value));
            words[word as usize] |= if high { half << 16 } else { half };
        }
    }
    Ok(words)
}

// ---------------------------------------------------------------------------
// Q8_0
// ---------------------------------------------------------------------------

/// The value of element `index` (below 32) of the GGUF Q8_0 block `block`:
/// its scale times its quantised value, exact in f32.
pub fn q8_0_block_value(block: &[u8; Q8_0_BLOCK_BYTES as usize], index: usize) -> f32 {
    let scale = f32_from_f16_bits(u16::from_le_bytes([block[0], block[1]]));
    scale * f32::from(block[2 + index] as i8)
}

/// Packs the bytes of a row-major `rows x cols` GGUF Q8_0 tensor (each row
/// `cols / 32` blocks of an f16 scale and 32 signed bytes) into the device
/// layout of [`DECODE_OPERATOR_MATVEC_Q8_0`] (see [`q8_0_scale_byte_offset`]
/// and [`q8_0_quant_byte_offset`]). The result has [`q8_0_matrix_bytes`]
/// bytes, as the input does. Each scale is stored multiplied by
/// `2^`[`Q8_0_SCALE_EXPONENT_BIAS`], exactly, so that every element `d q`
/// is multiplied on the device by exactly its GGUF value.
///
/// # Errors
/// [`Error::Limit`] when `rows` is not a nonzero multiple of
/// [`DECODE_BLOCK`], `cols` is not a nonzero multiple of
/// [`Q8_0_BLOCK_COLUMNS`], `tensor` does not have `q8_0_matrix_bytes(rows,
/// cols)` bytes, or a scale is infinite, NaN or too large to be biased
/// within the f16 range (`2^6` or more, for weights of magnitude about 8000
/// and above).
pub fn pack_q8_0_matrix(rows: u32, cols: u32, tensor: &[u8]) -> Result<Vec<u8>> {
    check_whole_lines("rows", rows)?;
    check_q8_0_columns("cols", cols)?;
    let bytes = q8_0_matrix_bytes(rows, cols);
    if tensor.len() as u64 != bytes {
        return Err(limit(format!(
            "a {rows} x {cols} Q8_0 matrix has {bytes} bytes, not {}",
            tensor.len()
        )));
    }
    let blocks_per_row = (cols / Q8_0_BLOCK_COLUMNS) as usize;
    let block_bytes = Q8_0_BLOCK_BYTES as usize;
    let mut packed = vec![0_u8; bytes as usize];
    for (row, row_bytes) in tensor
        .chunks_exact(blocks_per_row * block_bytes)
        .enumerate()
    {
        let row = row as u32;
        for (block, block_bytes) in row_bytes.chunks_exact(block_bytes).enumerate() {
            let block = block as u32;
            let scale = u16::from_le_bytes([block_bytes[0], block_bytes[1]]);
            let biased = biased_q8_0_scale(scale).ok_or_else(|| {
                limit(format!(
                    "the Q8_0 scale {} of row {row}, block {block} cannot be biased by \
                     2^{Q8_0_SCALE_EXPONENT_BIAS} within the f16 range",
                    f32_from_f16_bits(scale)
                ))
            })?;
            let offset = q8_0_scale_byte_offset(row, block, cols) as usize;
            packed[offset..offset + 2].copy_from_slice(&biased.to_le_bytes());
            for (index, &quant) in block_bytes[2..].iter().enumerate() {
                let column = block * Q8_0_BLOCK_COLUMNS + index as u32;
                packed[q8_0_quant_byte_offset(row, column, cols) as usize] = quant;
            }
        }
    }
    Ok(packed)
}

/// The f16 pattern of `2^Q8_0_SCALE_EXPONENT_BIAS` times the f16 scale
/// `scale`, or `None` when the product is not finite in f16.
fn biased_q8_0_scale(scale: u16) -> Option<u16> {
    biased_f16_factor(scale, Q8_0_SCALE_EXPONENT_BIAS)
}

/// The f16 pattern of `2^exponent_bias` times the f16 factor `factor`, or
/// `None` when the product is not finite in f16. The product of a finite
/// f16 and `2^10` is exact when finite, and normal unless zero, since the
/// least subnormal is `2^-24`.
fn biased_f16_factor(factor: u16, exponent_bias: u32) -> Option<u16> {
    let value = f32_from_f16_bits(factor);
    if !value.is_finite() {
        return None;
    }
    let biased = value * 2.0_f32.powi(exponent_bias as i32);
    let bits = f16_bits_from_f32(biased);
    (f32_from_f16_bits(bits) == biased).then_some(bits)
}

pub(crate) fn check_q8_0_columns(name: &str, value: u32) -> Result<()> {
    check_block_columns("Q8_0", Q8_0_BLOCK_COLUMNS, name, value)
}

/// Checks that `value` is a nonzero multiple of `granularity`, the block
/// length of format `format`.
fn check_block_columns(format: &str, granularity: u32, name: &str, value: u32) -> Result<()> {
    if value == 0 || !value.is_multiple_of(granularity) {
        return Err(limit(format!(
            "{name} ({value}) of a {format} matrix must be a nonzero multiple of {granularity}"
        )));
    }
    Ok(())
}

/// Checks the shape of a k-quant tensor of `bytes` bytes, `expected` being
/// its size in GGUF and `granularity` its super-block length.
fn check_k_quant_tensor(
    format: &str,
    granularity: u32,
    (rows, cols): (u32, u32),
    bytes: usize,
    expected: u64,
) -> Result<()> {
    check_whole_lines("rows", rows)?;
    check_block_columns(format, granularity, "cols", cols)?;
    if bytes as u64 != expected {
        return Err(limit(format!(
            "a {rows} x {cols} {format} matrix has {expected} bytes, not {bytes}"
        )));
    }
    Ok(())
}

/// The biased f16 pattern of factor `name`, `factor`, of row `row` and
/// super-block `block` of a matrix in format `format`, or an error naming
/// the factor when it cannot be biased.
fn biased_k_quant_factor(
    format: &str,
    name: &str,
    factor: u16,
    exponent_bias: u32,
    row: u32,
    block: u32,
) -> Result<u16> {
    biased_f16_factor(factor, exponent_bias).ok_or_else(|| {
        limit(format!(
            "the {format} factor {name} = {} of row {row}, super-block {block} cannot be \
             biased by 2^{exponent_bias} within the f16 range",
            f32_from_f16_bits(factor)
        ))
    })
}

// ---------------------------------------------------------------------------
// Q4_K
// ---------------------------------------------------------------------------

/// The 6-bit scale and minimum of sub-block `sub_block` (below 8) of a GGUF
/// Q4_K super-block, unpacked from its 12 bytes `scales` (llama.cpp
/// `get_scale_min_k4`).
pub fn q4_k_scale_min(scales: &[u8], sub_block: usize) -> (u8, u8) {
    let j = sub_block;
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0xf) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

/// The value of element `index` (below 256) of the GGUF Q4_K super-block
/// `block`, evaluated in f32 as llama.cpp `dequantize_row_q4_K` evaluates
/// it: `(d sc) q - dmin m`.
pub fn q4_k_block_value(block: &[u8; Q4_K_BLOCK_BYTES as usize], index: usize) -> f32 {
    let d = f32_from_f16_bits(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f32_from_f16_bits(u16::from_le_bytes([block[2], block[3]]));
    let (scale, minimum) = q4_k_scale_min(&block[4..16], index / 32);
    let chunk = index / 64;
    let high = index % 64 >= 32;
    let byte = block[16 + 32 * chunk + index % 32];
    let quant = if high { byte >> 4 } else { byte & 0xf };
    d * f32::from(scale) * f32::from(quant) - dmin * f32::from(minimum)
}

/// Packs the bytes of a row-major `rows x cols` GGUF Q4_K tensor (each row
/// `cols / 256` super-blocks of [`Q4_K_BLOCK_BYTES`] bytes) into the device
/// layout of [`DECODE_OPERATOR_MATVEC_Q4_K`] (see [`q4_k_quant_byte_offset`]
/// and [`q4_k_chunk_word_offset`]). The result has [`q4_k_matrix_bytes`]
/// bytes, as the input does. The factors `d` and `-dmin` are stored
/// multiplied by `2^`[`Q4_K_FACTOR_EXPONENT_BIAS`], exactly.
///
/// # Errors
/// [`Error::Limit`] when `rows` is not a nonzero multiple of
/// [`DECODE_BLOCK`], `cols` is not a nonzero multiple of
/// [`Q4_K_BLOCK_COLUMNS`], `tensor` does not have `q4_k_matrix_bytes(rows,
/// cols)` bytes, or a factor is infinite, NaN or too large to be biased
/// within the f16 range (`2^6` or more).
pub fn pack_q4_k_matrix(rows: u32, cols: u32, tensor: &[u8]) -> Result<Vec<u8>> {
    let bytes = q4_k_matrix_bytes(rows, cols);
    check_k_quant_tensor(
        "Q4_K",
        Q4_K_BLOCK_COLUMNS,
        (rows, cols),
        tensor.len(),
        bytes,
    )?;
    let blocks_per_row = (cols / Q4_K_BLOCK_COLUMNS) as usize;
    let block_bytes = Q4_K_BLOCK_BYTES as usize;
    let bias = Q4_K_FACTOR_EXPONENT_BIAS;
    let mut packed = vec![0_u8; bytes as usize];
    for (row, row_bytes) in tensor
        .chunks_exact(blocks_per_row * block_bytes)
        .enumerate()
    {
        let row = row as u32;
        for (block, block_bytes) in row_bytes.chunks_exact(block_bytes).enumerate() {
            let block = block as u32;
            let d = u16::from_le_bytes([block_bytes[0], block_bytes[1]]);
            let dmin = u16::from_le_bytes([block_bytes[2], block_bytes[3]]);
            let d = biased_k_quant_factor("Q4_K", "d", d, bias, row, block)?;
            let negated_dmin =
                biased_k_quant_factor("Q4_K", "dmin", dmin ^ 0x8000, bias, row, block)?;
            let factors = u32::from(d) | u32::from(negated_dmin) << 16;
            let scales = &block_bytes[4..16];
            for chunk in 0..4_u32 {
                let (scale_low, minimum_low) = q4_k_scale_min(scales, 2 * chunk as usize);
                let (scale_high, minimum_high) = q4_k_scale_min(scales, 2 * chunk as usize + 1);
                let word = u32::from(scale_low)
                    | u32::from(scale_high) << 6
                    | u32::from(minimum_low) << 12
                    | u32::from(minimum_high) << 18
                    | ((factors >> (8 * chunk)) & 0xff) << 24;
                let offset = q4_k_chunk_word_offset(row, block, chunk, cols) as usize;
                packed[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
            }
            for (quant_byte, &quants) in block_bytes[16..].iter().enumerate() {
                packed[q4_k_quant_byte_offset(row, block, quant_byte as u32, cols) as usize] =
                    quants;
            }
        }
    }
    Ok(packed)
}

// ---------------------------------------------------------------------------
// Q6_K
// ---------------------------------------------------------------------------

/// The 6-bit value `q` (below 64) of element `index` (below 256) of the GGUF
/// Q6_K super-block `block`, whose weight is `d sc (q - 32)`.
pub fn q6_k_block_quant(block: &[u8; Q6_K_BLOCK_BYTES as usize], index: usize) -> u8 {
    let half = index / 128;
    let quarter = index % 128 / 32;
    let lane = index % 32;
    let low_byte = block[64 * half + 32 * (quarter % 2) + lane];
    let low = if quarter < 2 {
        low_byte & 0xf
    } else {
        low_byte >> 4
    };
    let high = (block[128 + 32 * half + lane] >> (2 * quarter)) & 3;
    low | high << 4
}

/// The value of element `index` (below 256) of the GGUF Q6_K super-block
/// `block`, evaluated in f32 as llama.cpp `dequantize_row_q6_K` evaluates
/// it: `(d sc) (q - 32)`.
pub fn q6_k_block_value(block: &[u8; Q6_K_BLOCK_BYTES as usize], index: usize) -> f32 {
    let d = f32_from_f16_bits(u16::from_le_bytes([block[208], block[209]]));
    let scale = block[192 + index / 16] as i8;
    let quant = i32::from(q6_k_block_quant(block, index)) - 32;
    d * f32::from(scale) * quant as f32
}

/// Packs the bytes of a row-major `rows x cols` GGUF Q6_K tensor (each row
/// `cols / 256` super-blocks of [`Q6_K_BLOCK_BYTES`] bytes) into the device
/// layout of [`DECODE_OPERATOR_MATVEC_Q6_K`] (see [`q6_k_scale_byte_offset`],
/// [`q6_k_quant_word_offset`] and [`q6_k_factor_byte_offset`]). The result
/// has [`q6_k_matrix_bytes`] bytes, as the input does. The factor `d` is
/// stored multiplied by `2^`[`Q6_K_FACTOR_EXPONENT_BIAS`], exactly.
///
/// # Errors
/// [`Error::Limit`] when `rows` is not a nonzero multiple of
/// [`DECODE_BLOCK`], `cols` is not a nonzero multiple of
/// [`Q6_K_BLOCK_COLUMNS`], `tensor` does not have `q6_k_matrix_bytes(rows,
/// cols)` bytes, or a factor is infinite, NaN or too large to be biased
/// within the f16 range (`2^6` or more).
pub fn pack_q6_k_matrix(rows: u32, cols: u32, tensor: &[u8]) -> Result<Vec<u8>> {
    let bytes = q6_k_matrix_bytes(rows, cols);
    check_k_quant_tensor(
        "Q6_K",
        Q6_K_BLOCK_COLUMNS,
        (rows, cols),
        tensor.len(),
        bytes,
    )?;
    let blocks_per_row = (cols / Q6_K_BLOCK_COLUMNS) as usize;
    let block_bytes = Q6_K_BLOCK_BYTES as usize;
    let mut packed = vec![0_u8; bytes as usize];
    for (row, row_bytes) in tensor
        .chunks_exact(blocks_per_row * block_bytes)
        .enumerate()
    {
        let row = row as u32;
        for (block, block_bytes) in row_bytes.chunks_exact(block_bytes).enumerate() {
            let block = block as u32;
            let super_block: &[u8; Q6_K_BLOCK_BYTES as usize] =
                block_bytes.try_into().expect("chunks of the block size");
            let d = u16::from_le_bytes([block_bytes[208], block_bytes[209]]);
            let d = biased_k_quant_factor("Q6_K", "d", d, Q6_K_FACTOR_EXPONENT_BIAS, row, block)?;
            let offset = q6_k_factor_byte_offset(row, block, cols) as usize;
            packed[offset..offset + 2].copy_from_slice(&d.to_le_bytes());
            for group in 0..16_u32 {
                let offset = q6_k_scale_byte_offset(row, block, group, cols) as usize;
                packed[offset] = block_bytes[192 + group as usize];
                // Each value as a 6-bit two's complement field of q - 32,
                // which is q with its top bit inverted.
                let field = |within: u32| {
                    u32::from(q6_k_block_quant(super_block, (16 * group + within) as usize) ^ 32)
                };
                let last = field(15);
                for word_index in 0..3_u32 {
                    let mut word = ((last >> (2 * word_index)) & 3) << 30;
                    for position in 0..5 {
                        word |= field(5 * word_index + position) << (6 * position);
                    }
                    let offset =
                        q6_k_quant_word_offset(row, block, group, word_index, cols) as usize;
                    packed[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
                }
            }
        }
    }
    Ok(packed)
}

/// Storage format of the weights of a matrix-vector product. Further formats
/// may be added in minor releases.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MatrixFormat {
    /// f16, packed by [`pack_f16_matrix`]; [`DECODE_OPERATOR_MATVEC_F16`].
    #[default]
    F16,
    /// GGUF Q8_0, packed by [`pack_q8_0_matrix`];
    /// [`DECODE_OPERATOR_MATVEC_Q8_0`].
    Q8_0,
    /// GGUF Q4_K, packed by [`pack_q4_k_matrix`];
    /// [`DECODE_OPERATOR_MATVEC_Q4_K`].
    #[allow(non_camel_case_types)]
    Q4_K,
    /// GGUF Q6_K, packed by [`pack_q6_k_matrix`];
    /// [`DECODE_OPERATOR_MATVEC_Q6_K`].
    #[allow(non_camel_case_types)]
    Q6_K,
}

impl MatrixFormat {
    /// The operator of a product with weights in this format.
    pub const fn operator(self) -> DecodeOperator {
        match self {
            MatrixFormat::F16 => DecodeOperator::MatvecF16,
            MatrixFormat::Q8_0 => DecodeOperator::MatvecQ8_0,
            MatrixFormat::Q4_K => DecodeOperator::MatvecQ4_K,
            MatrixFormat::Q6_K => DecodeOperator::MatvecQ6_K,
        }
    }

    /// The format of the weights of operator code `code`, if it is a
    /// matrix-vector product.
    pub const fn of_operator(code: u32) -> Option<Self> {
        match code {
            DECODE_OPERATOR_MATVEC_F16 => Some(MatrixFormat::F16),
            DECODE_OPERATOR_MATVEC_Q8_0 => Some(MatrixFormat::Q8_0),
            DECODE_OPERATOR_MATVEC_Q4_K => Some(MatrixFormat::Q4_K),
            DECODE_OPERATOR_MATVEC_Q6_K => Some(MatrixFormat::Q6_K),
            _ => None,
        }
    }

    /// Granularity of the columns of a matrix, and of its column splits:
    /// [`DECODE_BLOCK`], [`Q8_0_BLOCK_COLUMNS`], [`Q4_K_BLOCK_COLUMNS`] or
    /// [`Q6_K_BLOCK_COLUMNS`].
    pub const fn columns_granularity(self) -> u32 {
        match self {
            MatrixFormat::F16 => DECODE_BLOCK,
            MatrixFormat::Q8_0 => Q8_0_BLOCK_COLUMNS,
            MatrixFormat::Q4_K => Q4_K_BLOCK_COLUMNS,
            MatrixFormat::Q6_K => Q6_K_BLOCK_COLUMNS,
        }
    }

    /// Bytes of a packed `rows x cols` matrix; `u64::MAX` if the count
    /// overflows.
    pub const fn matrix_bytes(self, rows: u32, cols: u32) -> u64 {
        match self {
            MatrixFormat::F16 => f16_matrix_bytes(rows, cols),
            MatrixFormat::Q8_0 => q8_0_matrix_bytes(rows, cols),
            MatrixFormat::Q4_K => q4_k_matrix_bytes(rows, cols),
            MatrixFormat::Q6_K => q6_k_matrix_bytes(rows, cols),
        }
    }

    /// Checks that `cols` is a nonzero multiple of the granularity.
    fn check_columns(self, name: &str, cols: u32) -> Result<()> {
        match self {
            MatrixFormat::F16 => check_whole_lines(name, cols),
            MatrixFormat::Q8_0 => check_q8_0_columns(name, cols),
            MatrixFormat::Q4_K => check_block_columns("Q4_K", Q4_K_BLOCK_COLUMNS, name, cols),
            MatrixFormat::Q6_K => check_block_columns("Q6_K", Q6_K_BLOCK_COLUMNS, name, cols),
        }
    }

    /// Columns of each split of a `rows x cols` product in this format on
    /// `n_shires` shires, as chosen by [`DecodeLauncher::matvec`]; `cols` for
    /// an unsplit product. Only the row groups after the
    /// [`matvec_whole_groups`] are split. As [`matvec_split_columns`], with splits of
    /// whole column blocks of [`columns_granularity`](Self::columns_granularity)
    /// columns (16 in f16, 32 in Q8_0, 256 in Q4_K and Q6_K) and the same
    /// combining cost in columns.
    pub fn split_columns(self, rows: u32, cols: u32, n_shires: u32) -> u32 {
        split_columns_in_blocks(
            self.columns_granularity(),
            rows,
            cols,
            n_shires,
            two_level_combine_cost,
        )
    }

    /// As [`split_columns`](Self::split_columns), for the matrix-matrix
    /// product of [`DecodeLauncher::matmul`], in which one worker adds all the
    /// partial sums of a line whatever their number.
    pub fn matmul_split_columns(self, rows: u32, cols: u32, n_shires: u32) -> u32 {
        split_columns_in_blocks(
            self.columns_granularity(),
            rows,
            cols,
            n_shires,
            serial_combine_cost,
        )
    }
}

/// Device address and format of a packed matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceMatrix {
    /// Device address of the packed weights; 64-byte aligned.
    pub address: u64,
    /// Format of the weights.
    pub format: MatrixFormat,
}

impl DeviceMatrix {
    /// An f16 matrix at `address`.
    pub const fn f16(address: u64) -> Self {
        Self {
            address,
            format: MatrixFormat::F16,
        }
    }

    /// A Q8_0 matrix at `address`.
    pub const fn q8_0(address: u64) -> Self {
        Self {
            address,
            format: MatrixFormat::Q8_0,
        }
    }

    /// A Q4_K matrix at `address`.
    pub const fn q4_k(address: u64) -> Self {
        Self {
            address,
            format: MatrixFormat::Q4_K,
        }
    }

    /// A Q6_K matrix at `address`.
    pub const fn q6_k(address: u64) -> Self {
        Self {
            address,
            format: MatrixFormat::Q6_K,
        }
    }

    /// This matrix at `address + offset`, or at `u64::MAX`, which no
    /// operator accepts, if the sum overflows.
    pub const fn offset(self, offset: u64) -> Self {
        Self {
            address: self.address.saturating_add(offset),
            ..self
        }
    }
}

/// Format and dimensions of the matrix of a matrix-vector product.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MatrixShape {
    /// Format of the weights.
    pub format: MatrixFormat,
    /// Rows (output elements).
    pub rows: u32,
    /// Columns (input elements).
    pub cols: u32,
}

impl MatrixShape {
    /// Bytes of the packed weights ([`MatrixFormat::matrix_bytes`]).
    pub const fn bytes(self) -> u64 {
        self.format.matrix_bytes(self.rows, self.cols)
    }
}

/// An array of packed matrices of one shape and format at a constant stride:
/// one matrix of each expert of a mixture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatrixArray {
    /// The first matrix.
    pub matrix: DeviceMatrix,
    /// Rows of each matrix.
    pub rows: u32,
    /// Columns of each matrix.
    pub columns: u32,
    /// Bytes from one matrix to the next; a multiple of 64.
    pub stride: u64,
    /// Number of matrices.
    pub count: u32,
}

impl MatrixArray {
    /// `count` matrices of `rows x columns` from `matrix`, each beginning at
    /// the first 64-byte boundary after its predecessor.
    pub const fn new(matrix: DeviceMatrix, rows: u32, columns: u32, count: u32) -> Self {
        Self {
            matrix,
            rows,
            columns,
            stride: Self::packed_stride(matrix.format, rows, columns),
            count,
        }
    }

    /// The stride of [`new`](Self::new): the bytes of one packed matrix
    /// rounded up to a multiple of 64, or the largest such multiple if the
    /// size overflows, which no operator accepts.
    pub const fn packed_stride(format: MatrixFormat, rows: u32, columns: u32) -> u64 {
        match format
            .matrix_bytes(rows, columns)
            .checked_next_multiple_of(CACHE_LINE as u64)
        {
            Some(stride) => stride,
            None => u64::MAX - (CACHE_LINE as u64 - 1),
        }
    }

    /// Bytes of the array; `u64::MAX` if the count overflows.
    pub const fn bytes(&self) -> u64 {
        self.stride.saturating_mul(self.count as u64)
    }
}

// ---------------------------------------------------------------------------
// Rotary position embedding
// ---------------------------------------------------------------------------

/// Pairing of the dimensions that [`DECODE_OPERATOR_ROPE_APPEND`] rotates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeStyle {
    /// Dimensions `2 i` and `2 i + 1` ([`DECODE_ROPE_INTERLEAVED`]).
    Interleaved,
    /// Dimensions `i` and `i + r / 2` of `r` rotated dimensions
    /// ([`DECODE_ROPE_HALVES`]).
    Halves,
}

impl RopeStyle {
    /// The [`RopeAppendArgs::style`] code of this style.
    pub const fn code(self) -> u32 {
        match self {
            RopeStyle::Interleaved => DECODE_ROPE_INTERLEAVED,
            RopeStyle::Halves => DECODE_ROPE_HALVES,
        }
    }
}

/// The rotation table of [`DECODE_OPERATOR_ROPE_APPEND`] for positions
/// `0 .. context`: for each position `t` and pair `p`, `cos` and then `sin`
/// of `t inverse_frequencies[p]`, the product formed in f32 (see
/// [`rope_table_index`](crate::abi::rope_table_index)). The table has
/// `context` times twice as many elements as `inverse_frequencies`.
pub fn rope_table(inverse_frequencies: &[f32], context: u32) -> Vec<f32> {
    let mut table = Vec::with_capacity(context as usize * inverse_frequencies.len() * 2);
    for position in 0..context {
        for &inverse_frequency in inverse_frequencies {
            let (sine, cosine) = (position as f32 * inverse_frequency).sin_cos();
            table.push(cosine);
            table.push(sine);
        }
    }
    table
}

// ---------------------------------------------------------------------------
// Argument builders
// ---------------------------------------------------------------------------

/// Element format of the key and value caches. Further formats may be added
/// in minor releases.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum KvCacheFormat {
    /// f32 elements, laid out by [`key_cache_index`](crate::abi::key_cache_index)
    /// and [`value_cache_index`](crate::abi::value_cache_index).
    #[default]
    F32,
    /// IEEE 754 binary16 elements, rounded to nearest even with subnormal
    /// results flushed to zero, laid out by
    /// [`key_cache_f16_index`](crate::abi::key_cache_f16_index) and
    /// [`value_cache_f16_index`](crate::abi::value_cache_f16_index);
    /// half the bytes of [`KvCacheFormat::F32`].
    F16,
}

impl KvCacheFormat {
    /// The ABI code: [`DECODE_CACHE_F32`] or [`DECODE_CACHE_F16`].
    pub fn code(self) -> u32 {
        match self {
            KvCacheFormat::F32 => DECODE_CACHE_F32,
            KvCacheFormat::F16 => DECODE_CACHE_F16,
        }
    }

    /// Bytes of one cache element.
    pub fn element_bytes(self) -> u32 {
        match self {
            KvCacheFormat::F32 => 4,
            KvCacheFormat::F16 => 2,
        }
    }

    /// The value as stored in a cache of this format: unchanged in f32,
    /// [`f16_round`] with subnormals flushed in f16.
    pub fn round(self, value: f32) -> f32 {
        match self {
            KvCacheFormat::F32 => value,
            KvCacheFormat::F16 => f32_from_f16_bits(f16_bits_flushed(value)),
        }
    }
}

/// Head counts, cache dimensions and cache format of one attention layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadShape {
    /// Query heads; a nonzero multiple of `kv_heads`.
    pub query_heads: u32,
    /// Key/value heads; nonzero.
    pub kv_heads: u32,
    /// Head dimension; a nonzero multiple of [`DECODE_BLOCK`].
    pub head_dim: u32,
    /// Capacity of the key and value caches in positions; a nonzero
    /// multiple of [`DECODE_BLOCK`].
    pub context: u32,
    /// Element format of the key and value caches.
    pub cache_format: KvCacheFormat,
}

impl HeadShape {
    /// f32 elements of the queries, `query_heads head_dim`.
    pub fn query_elements(&self) -> u64 {
        u64::from(self.query_heads) * u64::from(self.head_dim)
    }

    /// f32 elements of the keys of one token, and of its values,
    /// `kv_heads head_dim`.
    pub fn kv_elements(&self) -> u64 {
        u64::from(self.kv_heads) * u64::from(self.head_dim)
    }

    /// f32 elements of the concatenated query, key and value projections of
    /// one token; `u64::MAX` if the count overflows.
    pub fn qkv_elements(&self) -> u64 {
        self.query_elements()
            .saturating_add(self.kv_elements().saturating_mul(2))
    }

    /// Bytes of one layer's key cache, and of its value cache; `u64::MAX`
    /// if the count overflows.
    pub fn cache_bytes(&self) -> u64 {
        match self.cache_format {
            KvCacheFormat::F32 => kv_cache_bytes(self.kv_heads, self.head_dim, self.context),
            KvCacheFormat::F16 => kv_cache_f16_bytes(self.kv_heads, self.head_dim, self.context),
        }
    }

    /// Bytes of the workspace of [`DECODE_OPERATOR_ATTENTION`]; `u64::MAX`
    /// if the count overflows.
    pub fn attention_workspace_bytes(&self) -> u64 {
        decode_attention_workspace_bytes(self.query_heads, self.head_dim, self.context)
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if self.kv_heads == 0
            || self.query_heads == 0
            || !self.query_heads.is_multiple_of(self.kv_heads)
        {
            return Err(limit(format!(
                "query_heads ({}) must be a nonzero multiple of kv_heads ({})",
                self.query_heads, self.kv_heads
            )));
        }
        check_whole_lines("head_dim", self.head_dim)?;
        check_whole_lines("context", self.context)
    }
}

pub(crate) fn limit(message: String) -> Error {
    Error::Limit(format!("decode: {message}"))
}

pub(crate) fn check_whole_lines(name: &str, value: u32) -> Result<()> {
    if value == 0 || !value.is_multiple_of(DECODE_BLOCK) {
        return Err(limit(format!(
            "{name} ({value}) must be a nonzero multiple of {DECODE_BLOCK}"
        )));
    }
    Ok(())
}

fn check_shires(n_shires: u32) -> Result<()> {
    if !(1..=63).contains(&n_shires) {
        return Err(limit(format!("n_shires ({n_shires}) must be in 1..=63")));
    }
    Ok(())
}

/// A buffer argument: its name, device address and extent in bytes. A size
/// that overflows is given as `u64::MAX` bytes, which [`Extent::check`]
/// rejects at every address.
#[derive(Clone, Copy)]
struct Extent {
    name: &'static str,
    address: u64,
    bytes: u64,
}

impl Extent {
    fn new(name: &'static str, address: u64, bytes: u64) -> Self {
        Self {
            name,
            address,
            bytes,
        }
    }

    /// The lines that hold `elements` f32 at `address`, which need only be
    /// 4-byte aligned.
    fn lines_of(name: &'static str, address: u64, elements: u32) -> Result<Self> {
        if !address.is_multiple_of(4) {
            return Err(limit(format!(
                "{name} at {address:#x} must be 4-byte aligned"
            )));
        }
        let line_offset = address % CACHE_LINE as u64;
        let bytes = (line_offset + u64::from(elements) * 4).next_multiple_of(CACHE_LINE as u64);
        Self::new(name, address - line_offset, bytes).check()
    }

    /// Checks that the buffer is nonzero, line-aligned and within the
    /// address space.
    fn check(self) -> Result<Self> {
        if self.address == 0 || !self.address.is_multiple_of(CACHE_LINE as u64) {
            return Err(limit(format!(
                "{} at {:#x} must be nonzero and {CACHE_LINE}-byte aligned",
                self.name, self.address
            )));
        }
        if self.address.checked_add(self.bytes).is_none() {
            return Err(limit(format!(
                "{} at {:#x} overflows the address space",
                self.name, self.address
            )));
        }
        Ok(self)
    }

    fn end(self) -> u64 {
        self.address.saturating_add(self.bytes)
    }

    fn overlaps(self, other: Extent) -> bool {
        self.address < other.end() && other.address < self.end()
    }

    /// Checks that the buffers are disjoint.
    fn check_disjoint(self, other: Extent) -> Result<()> {
        if self.overlaps(other) {
            return Err(limit(format!(
                "{} at {:#x} overlaps {} at {:#x}",
                self.name, self.address, other.name, other.address
            )));
        }
        Ok(())
    }

    /// Checks that the buffers are identical or disjoint.
    fn check_same_or_disjoint(self, other: Extent) -> Result<()> {
        if self.address == other.address && self.bytes == other.bytes {
            return Ok(());
        }
        self.check_disjoint(other)
    }
}

/// Arguments of [`DECODE_OPERATOR_CONVERT_F16`] over `words` input words.
///
/// # Errors
/// [`Error::Limit`] when `n_shires` is outside `1..=63`, `words` is not a
/// nonzero multiple of [`DECODE_BLOCK`], a buffer is zero, unaligned or
/// overflows, or two buffers overlap.
pub fn convert_f16_args(
    n_shires: u32,
    input: u64,
    direct: u64,
    low: u64,
    high: u64,
    words: u32,
) -> Result<ConvertF16Args> {
    check_shires(n_shires)?;
    check_whole_lines("words", words)?;
    let bytes = u64::from(words) * 4;
    let extents = [
        Extent::new("input", input, bytes).check()?,
        Extent::new("direct", direct, bytes).check()?,
        Extent::new("low", low, bytes).check()?,
        Extent::new("high", high, bytes).check()?,
    ];
    for (index, first) in extents.iter().enumerate() {
        for second in &extents[index + 1..] {
            first.check_disjoint(*second)?;
        }
    }
    Ok(ConvertF16Args {
        operator: DECODE_OPERATOR_CONVERT_F16,
        n_shires,
        input,
        direct,
        low,
        high,
        words,
        reserved: 0,
    })
}

/// Arguments of [`DECODE_OPERATOR_MATVEC_F16`]: `output = W input +
/// addend`, for `weights` packed by [`pack_f16_matrix`]; see
/// [`matvec_args`].
///
/// # Errors
/// As [`matvec_args`].
pub fn matvec_f16_args(
    n_shires: u32,
    weights: u64,
    input: u64,
    addend: Option<u64>,
    output: u64,
    rows: u32,
    cols: u32,
) -> Result<MatvecArgs> {
    matvec_args(
        n_shires,
        DeviceMatrix::f16(weights),
        input,
        addend,
        output,
        rows,
        cols,
    )
}

/// Arguments of the matrix-vector product of `weights`' format
/// ([`MatrixFormat::operator`]): `output = W input + addend`, unsplit and
/// without prefetch.
///
/// # Errors
/// [`Error::Limit`] when `n_shires` is outside `1..=63`, `rows` is not a
/// nonzero multiple of [`DECODE_BLOCK`], `cols` is not a nonzero multiple
/// of the format's [`columns_granularity`](MatrixFormat::columns_granularity),
/// a buffer is zero, unaligned or overflows, `output` overlaps `input` or
/// the weights, or `addend` is neither `output` nor disjoint from it.
pub fn matvec_args(
    n_shires: u32,
    weights: DeviceMatrix,
    input: u64,
    addend: Option<u64>,
    output: u64,
    rows: u32,
    cols: u32,
) -> Result<MatvecArgs> {
    check_shires(n_shires)?;
    check_whole_lines("rows", rows)?;
    weights.format.check_columns("cols", cols)?;
    let weights_extent = Extent::new(
        "weights",
        weights.address,
        weights.format.matrix_bytes(rows, cols),
    )
    .check()?;
    let input_extent = Extent::new("input", input, u64::from(cols) * 4).check()?;
    let output_extent = Extent::new("output", output, u64::from(rows) * 4).check()?;
    output_extent.check_disjoint(input_extent)?;
    output_extent.check_disjoint(weights_extent)?;
    if let Some(addend) = addend {
        Extent::new("addend", addend, u64::from(rows) * 4)
            .check()?
            .check_same_or_disjoint(output_extent)?;
    }
    Ok(MatvecArgs {
        operator: weights.format.operator().code(),
        n_shires,
        weights: weights.address,
        input,
        addend: addend.unwrap_or(0),
        output,
        rows,
        cols,
        split_columns: cols,
        epoch: 0,
        workspace: 0,
        whole_groups: 0,
        prefetch_lead_bytes: 0,
        first_worker: 0,
        links: 0,
        line_flags: 0,
    })
}

/// A matrix-vector product of a program, with the buffers that its composite
/// alone does not describe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ProgramProduct {
    args: MatvecArgs,
    /// Bytes at `args.weights`: those of every matrix of the array for a
    /// routed product.
    weights_bytes: u64,
    /// Device address of the routing record of a routed product.
    routing: Option<u64>,
}

impl ProgramProduct {
    /// The product `args` of one matrix.
    fn of_matrix(args: MatvecArgs) -> Self {
        let weights_bytes = MatrixFormat::of_operator(args.operator)
            .map_or(0, |format| format.matrix_bytes(args.rows, args.cols));
        Self {
            args,
            weights_bytes,
            routing: None,
        }
    }

    /// The routed product `args` with matrices of `weights`.
    fn routed(args: &RoutedMatvecArgs, weights: &MatrixArray) -> Self {
        Self {
            args: args.product,
            weights_bytes: weights.bytes(),
            routing: Some(args.routing),
        }
    }

    fn output(&self) -> Extent {
        Extent::new("output", self.args.output, u64::from(self.args.rows) * 4)
    }

    fn addend(&self) -> Option<Extent> {
        let bytes = u64::from(self.args.rows) * 4;
        (self.args.addend != 0).then(|| Extent::new("addend", self.args.addend, bytes))
    }

    /// The buffers that the product reads other than line by line with its
    /// output.
    fn operands(&self) -> impl Iterator<Item = Extent> {
        let input = Extent::new("input", self.args.input, u64::from(self.args.cols) * 4);
        let weights = Extent::new("weights", self.args.weights, self.weights_bytes);
        let routing = self
            .routing
            .map(|routing| Extent::new("routing", routing, ROUTING_BYTES));
        [Some(input), Some(weights), routing].into_iter().flatten()
    }

    /// Bytes of the workspace that the product occupies: its partial sums and
    /// the line flags that it raises.
    fn workspace_bytes(&self) -> u64 {
        let flags = if self.args.links & MATVEC_RAISES_LINE_FLAGS != 0 {
            matvec_line_flags_bytes(self.args.rows)
        } else {
            0
        };
        product_items(&self.args).1 + flags
    }

    /// Whether the outputs of the two products are disjoint from every buffer
    /// of the other, workspaces excepted, so that their order does not affect
    /// the results.
    fn independent_of(&self, other: &Self) -> bool {
        let separate = |written: &Self, other: &Self| {
            let written = written.output();
            !other
                .operands()
                .chain(other.addend())
                .chain([other.output()])
                .any(|buffer| written.overlaps(buffer))
        };
        separate(self, other) && separate(other, self)
    }

    /// Whether the addend of this product is the output of `preceding` and
    /// the two have no other dependence than between equal lines of their
    /// addends and outputs. Computing each output line of this product after
    /// that of `preceding` then gives the results of the products in turn.
    fn adds_lines_of(&self, preceding: &Self) -> bool {
        // Vectors of one length are the same lines or none.
        let same_or_disjoint = |a: Extent, b: Extent| a.address == b.address || !a.overlaps(b);
        let by_line = |written: &Self, other: &Self| {
            let written = written.output();
            !other.operands().any(|buffer| written.overlaps(buffer))
                && other
                    .addend()
                    .into_iter()
                    .chain([other.output()])
                    .all(|buffer| same_or_disjoint(written, buffer))
        };
        self.args.addend == preceding.args.output
            && self.args.rows == preceding.args.rows
            && by_line(self, preceding)
            && by_line(preceding, self)
    }
}

/// The items of the matrix-vector product `args` and the bytes of the
/// workspace that it occupies (see [`MatvecArgs`]).
fn product_items(args: &MatvecArgs) -> (u32, u64) {
    let groups = args.rows / DECODE_BLOCK;
    let splits = matvec_splits(args.cols, args.split_columns);
    let (chunks, _) = matvec_pool(args.links);
    if chunks != 0 {
        let parts = splits * (1 + chunks);
        return (
            groups * splits,
            matvec_pool_workspace_bytes(args.rows, parts, args.n_shires),
        );
    }
    if splits == 1 {
        return (groups, 0);
    }
    let split_groups = groups - args.whole_groups;
    (
        args.whole_groups + split_groups * splits,
        matvec_workspace_bytes(split_groups * DECODE_BLOCK, splits),
    )
}

/// Places `next`, a product whose workspace is the first part of `workspace`,
/// after the products `group` that it is to join on `n_shires` shires, and
/// returns it: its items follow theirs in the order of the workers, and its
/// workspace follows theirs. When its addend is the output of the last of
/// them, that product is made to raise line flags, which `next` awaits (see
/// [`ProgramArgs`]). Returns `None`, with `group` unchanged, when `next` has any
/// other dependence on one of them or the workspace does not hold the partial
/// sums and flags of all.
fn join_product(
    group: &mut [ProgramProduct],
    mut next: ProgramProduct,
    workspace: DeviceRegion,
    n_shires: u32,
) -> Option<ProgramProduct> {
    let (last, earlier) = group.split_last_mut()?;
    if !earlier.iter().all(|product| product.independent_of(&next)) {
        return None;
    }
    let mut preceding = *last;
    let mut used: u64 = earlier.iter().map(ProgramProduct::workspace_bytes).sum();
    used += preceding.workspace_bytes();
    if !preceding.independent_of(&next) {
        // A product has one set of line flags, which it raises or awaits.
        if preceding.args.links & MATVEC_AWAITS_LINE_FLAGS != 0 || !next.adds_lines_of(&preceding) {
            return None;
        }
        // The flag is the second line of its slot.
        let line_flags = workspace.addr + used + CACHE_LINE as u64;
        // An unsplit product has no epoch of its own.
        let epoch = [preceding.args.epoch, next.args.epoch]
            .into_iter()
            .find(|&epoch| epoch != 0)
            .unwrap_or_else(next_launch_epoch);
        for (product, link) in [
            (&mut preceding, MATVEC_RAISES_LINE_FLAGS),
            (&mut next, MATVEC_AWAITS_LINE_FLAGS),
        ] {
            product.args.links |= link;
            product.args.line_flags = line_flags;
            product.args.epoch = epoch;
        }
        used += matvec_line_flags_bytes(preceding.args.rows);
    }
    let (_, required) = product_items(&next.args);
    if used + required > workspace.size {
        return None;
    }
    let workers = n_shires * MINIONS_PER_SHIRE;
    let items = product_items(&preceding.args).0;
    next.args.first_worker = (preceding.args.first_worker + items % workers) % workers;
    if required != 0 {
        next.args.workspace = workspace.addr + used;
    }
    preceding.args.links |= MATVEC_JOINS_NEXT;
    *last = preceding;
    Some(next)
}

/// The column split of a matrix-vector product: the row groups left whole,
/// the columns of each split of the others, the launch epoch and the
/// workspace that holds the published partial sums (see [`MatvecArgs`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatvecSplit {
    /// Row groups computed whole ahead of the split ones; at most `rows /
    /// 16`, all of which leaves the product unsplit.
    pub whole_groups: u32,
    /// Columns of each split: a nonzero multiple of the format's
    /// [`columns_granularity`](MatrixFormat::columns_granularity). A value
    /// of at least `cols` leaves the product unsplit.
    pub columns: u32,
    /// Launch epoch; nonzero (see [`next_launch_epoch`]).
    pub epoch: u32,
    /// Workspace of at least [`matvec_workspace_bytes`] bytes for the rows
    /// of the split row groups, used by no other buffer of the launch and
    /// by no concurrent launch.
    pub workspace: DeviceRegion,
}

/// [`split_matvec_args`], under its name before et-llm 0.6.
///
/// # Errors
/// As [`split_matvec_args`].
pub fn split_matvec_f16_args(args: MatvecArgs, split: MatvecSplit) -> Result<MatvecArgs> {
    split_matvec_args(args, split)
}

/// `args` (from [`matvec_args`]) with its columns divided as `split`
/// describes. A split of one, or whole row groups covering every row
/// group, leaves `args` unsplit, without a workspace.
///
/// # Errors
/// [`Error::Limit`] when `args.operator` is not a matrix-vector product,
/// `split.columns` is not a nonzero multiple of the format's
/// [`columns_granularity`](MatrixFormat::columns_granularity),
/// `split.whole_groups` exceeds the row groups, and, for more than one
/// split, when `split.epoch` is zero or the workspace is zero, unaligned,
/// smaller than [`matvec_workspace_bytes`] of the split row groups or
/// overlaps a buffer of `args`.
pub fn split_matvec_args(args: MatvecArgs, split: MatvecSplit) -> Result<MatvecArgs> {
    let format = MatrixFormat::of_operator(args.operator).ok_or_else(|| {
        limit(format!(
            "operator {} is not a matrix-vector product",
            args.operator
        ))
    })?;
    format.check_columns("split columns", split.columns)?;
    let groups = args.rows / DECODE_BLOCK;
    if split.whole_groups > groups {
        return Err(limit(format!(
            "{} whole row groups of {groups}",
            split.whole_groups
        )));
    }
    let split_columns = split.columns.min(args.cols);
    let splits = matvec_splits(args.cols, split_columns);
    if splits == 1 || split.whole_groups == groups {
        return Ok(MatvecArgs {
            split_columns: args.cols,
            epoch: 0,
            workspace: 0,
            whole_groups: 0,
            ..args
        });
    }
    if split.epoch == 0 {
        return Err(limit("epoch must be nonzero".into()));
    }
    let split_rows = args.rows - split.whole_groups * DECODE_BLOCK;
    let required = matvec_workspace_bytes(split_rows, splits);
    if split.workspace.size < required {
        return Err(limit(format!(
            "workspace of {} bytes is smaller than the {required} bytes of {splits} splits \
             of {split_rows} rows",
            split.workspace.size
        )));
    }
    let workspace = Extent::new("workspace", split.workspace.addr, required).check()?;
    let rows_bytes = u64::from(args.rows) * 4;
    let mut buffers = vec![
        Extent::new(
            "weights",
            args.weights,
            format.matrix_bytes(args.rows, args.cols),
        ),
        Extent::new("input", args.input, u64::from(args.cols) * 4),
        Extent::new("output", args.output, rows_bytes),
    ];
    if args.addend != 0 {
        buffers.push(Extent::new("addend", args.addend, rows_bytes));
    }
    for buffer in buffers {
        workspace.check_disjoint(buffer)?;
    }
    Ok(MatvecArgs {
        split_columns,
        epoch: split.epoch,
        workspace: split.workspace.addr,
        whole_groups: split.whole_groups,
        ..args
    })
}

/// The part of a matrix-vector product that the workers claim rather than are
/// dealt (see [`MatvecArgs`], "Pool").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatvecPool {
    /// Percentage of the mean load of a worker, the columns of the product
    /// divided by the workers, that is claimed: a split keeps at most the
    /// remainder. At most 90; zero for no pool.
    pub percent: u32,
    /// Chunks into which the claimed columns of each split are divided: 1, 3
    /// or 7, so that the parts of a split divide [`MATVEC_COMBINE_FAN_IN`].
    pub chunks: u32,
}

impl MatvecPool {
    /// No pool: every item is dealt.
    pub const NONE: Self = Self {
        percent: 0,
        chunks: 1,
    };

    /// Columns of each chunk of the pool of `args`, a product in `format`; zero
    /// if the product admits no pool: with whole row groups, splits of
    /// unequal width, more items than workers, or splits too narrow to
    /// leave a dealt column.
    fn chunk_columns(self, args: &MatvecArgs, format: MatrixFormat) -> u32 {
        let workers = u64::from(args.n_shires * MINIONS_PER_SHIRE);
        let groups = u64::from(args.rows / DECODE_BLOCK);
        let splits = matvec_splits(args.cols, args.split_columns);
        let admissible = self.percent != 0
            && args.whole_groups == 0
            && args.cols.is_multiple_of(args.split_columns)
            && groups * u64::from(splits) <= workers;
        if !admissible {
            return 0;
        }
        let load = groups * u64::from(args.cols);
        let dealt = load * u64::from(100 - self.percent) / (100 * workers);
        let claimed = u64::from(args.split_columns).saturating_sub(dealt) as u32;
        let granularity = format.columns_granularity();
        let units = (claimed / self.chunks + granularity / 2) / granularity;
        // The width is encoded in 8 bits, in units of DECODE_BLOCK.
        let widest = 255 * DECODE_BLOCK / granularity;
        let columns = units.clamp(1, widest) * granularity;
        if columns * self.chunks < args.split_columns {
            columns
        } else {
            0
        }
    }
}

/// The vectors of a batch of tokens in device memory: one vector per token at
/// a constant stride.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenVectors {
    /// Device address of the vector of the first token; 64-byte aligned.
    pub address: u64,
    /// Bytes from the vector of one token to that of the next; whole
    /// 64-byte lines. Zero, admitted for an addend alone, applies one vector
    /// to every token.
    pub stride_bytes: u32,
}

impl TokenVectors {
    /// Consecutive vectors of `length` f32 at `address`.
    ///
    /// # Errors
    /// [`Error::Limit`] when `length` is not a nonzero multiple of
    /// [`DECODE_BLOCK`] or a vector exceeds 4 GB.
    pub fn packed(address: u64, length: u32) -> Result<Self> {
        check_whole_lines("vector length", length)?;
        let stride_bytes = length
            .checked_mul(4)
            .ok_or_else(|| limit(format!("a vector of {length} elements exceeds 4 GB")))?;
        Ok(Self {
            address,
            stride_bytes,
        })
    }

    /// One vector at `address` that applies to every token.
    pub const fn shared(address: u64) -> Self {
        Self {
            address,
            stride_bytes: 0,
        }
    }

    /// The vectors from that of token `token` onwards; the same vector when it
    /// is shared.
    pub const fn from_token(self, token: u32) -> Self {
        Self {
            address: self.address + token as u64 * self.stride_bytes as u64,
            ..self
        }
    }

    /// The parts of the vectors that begin `bytes` after the start of each.
    pub const fn offset(self, bytes: u64) -> Self {
        Self {
            address: self.address + bytes,
            ..self
        }
    }

    /// The memory from the first to the last vector, of `length` f32 each,
    /// having checked that no two vectors share a line.
    fn extent(self, name: &'static str, tokens: u32, length: u64) -> Result<Extent> {
        let vector_bytes = length.saturating_mul(4);
        let stride = u64::from(self.stride_bytes);
        if !stride.is_multiple_of(u64::from(DECODE_BLOCK) * 4) || stride < vector_bytes {
            return Err(limit(format!(
                "{name} stride of {stride} bytes is not a multiple of 64 bytes of at least the \
                 {vector_bytes} bytes of a vector"
            )));
        }
        let bytes = (u64::from(tokens - 1) * stride).saturating_add(vector_bytes);
        Extent::new(name, self.address, bytes).check()
    }
}

/// Arguments of an unsplit [`DECODE_OPERATOR_MATMUL`]: `output_t = W input_t
/// + addend_t` for each token `t < tokens`, with `W` the `rows x cols` matrix
/// `weights`. `addend` may equal `output` (an in-place residual addition) or
/// be one vector for all tokens ([`TokenVectors::shared`], a bias).
///
/// # Errors
/// [`Error::Limit`] when `n_shires` is outside `1..=63`, `tokens` is outside
/// `1..=`[`MATMUL_MAX_TOKENS`], `rows` or `cols` is not a nonzero multiple of
/// its granularity (see [`matvec_args`]), a stride is not of whole lines or
/// is less than a vector (except that of a shared addend), a buffer is zero,
/// unaligned or overflows, or the output overlaps another buffer, an
/// identical addend excepted.
pub fn matmul_args(
    n_shires: u32,
    weights: DeviceMatrix,
    input: TokenVectors,
    addend: Option<TokenVectors>,
    output: TokenVectors,
    shape: (u32, u32),
    tokens: u32,
) -> Result<MatmulArgs> {
    let (rows, cols) = shape;
    check_shires(n_shires)?;
    check_whole_lines("rows", rows)?;
    weights.format.check_columns("cols", cols)?;
    if tokens == 0 || tokens > MATMUL_MAX_TOKENS {
        return Err(limit(format!(
            "tokens ({tokens}) must be from 1 to {MATMUL_MAX_TOKENS}"
        )));
    }
    let weights_extent = Extent::new(
        "weights",
        weights.address,
        weights.format.matrix_bytes(rows, cols),
    )
    .check()?;
    let output_extent = output.extent("output", tokens, u64::from(rows))?;
    output_extent.check_disjoint(input.extent("input", tokens, u64::from(cols))?)?;
    output_extent.check_disjoint(weights_extent)?;
    if let Some(addend) = addend {
        if addend.stride_bytes == 0 {
            Extent::new("addend", addend.address, u64::from(rows) * 4)
                .check()?
                .check_disjoint(output_extent)?;
        } else if addend != output {
            addend
                .extent("addend", tokens, u64::from(rows))?
                .check_disjoint(output_extent)?;
        }
    }
    Ok(MatmulArgs {
        operator: DECODE_OPERATOR_MATMUL,
        n_shires,
        weights: weights.address,
        input: input.address,
        addend: addend.map_or(0, |addend| addend.address),
        output: output.address,
        workspace: 0,
        weight_operator: weights.format.operator().code(),
        rows,
        cols,
        tokens,
        input_stride: input.stride_bytes,
        addend_stride: addend.map_or(0, |addend| addend.stride_bytes),
        output_stride: output.stride_bytes,
        split_columns: cols,
        whole_groups: 0,
        prefetch_lead_bytes: 0,
    })
}

/// `args` (from [`matmul_args`]) with the row groups after the first
/// `whole_groups` divided into splits of `split_columns` columns, whose
/// partial sums occupy `workspace`. A split of one, or whole row groups
/// covering every row group, leaves `args` unsplit, without a workspace.
///
/// # Errors
/// [`Error::Limit`] when `args.weight_operator` is not a matrix-vector
/// product, `split_columns` is not a nonzero multiple of the format's
/// [`columns_granularity`](MatrixFormat::columns_granularity),
/// `whole_groups` exceeds the row groups, and, for more than one split, when
/// the launch exceeds the [`BARRIER_MAX_SHIRES`] shires of a barrier or the
/// workspace is zero, unaligned, smaller than [`matmul_workspace_bytes`] of
/// the split row groups or overlaps a buffer of `args`.
pub fn split_matmul_args(
    args: MatmulArgs,
    whole_groups: u32,
    split_columns: u32,
    workspace: DeviceRegion,
) -> Result<MatmulArgs> {
    let format = MatrixFormat::of_operator(args.weight_operator).ok_or_else(|| {
        limit(format!(
            "operator {} is not a matrix-vector product",
            args.weight_operator
        ))
    })?;
    format.check_columns("split columns", split_columns)?;
    let groups = args.rows / DECODE_BLOCK;
    if whole_groups > groups {
        return Err(limit(format!(
            "{whole_groups} whole row groups of {groups}"
        )));
    }
    let split_columns = split_columns.min(args.cols);
    let splits = matvec_splits(args.cols, split_columns);
    if splits == 1 || whole_groups == groups {
        return Ok(MatmulArgs {
            split_columns: args.cols,
            workspace: 0,
            whole_groups: 0,
            ..args
        });
    }
    check_barrier_shires(args.n_shires)?;
    let split_rows = args.rows - whole_groups * DECODE_BLOCK;
    let required = matmul_workspace_bytes(split_rows, args.tokens, splits);
    if workspace.size < required {
        return Err(limit(format!(
            "workspace of {} bytes is smaller than the {required} bytes of {splits} splits of \
             {split_rows} rows over {} tokens",
            workspace.size, args.tokens
        )));
    }
    let workspace_extent = Extent::new("workspace", workspace.addr, required).check()?;
    let span = |stride: u32, length: u32| {
        u64::from(args.tokens.saturating_sub(1)) * u64::from(stride) + u64::from(length) * 4
    };
    let mut buffers = vec![
        Extent::new(
            "weights",
            args.weights,
            format.matrix_bytes(args.rows, args.cols),
        ),
        Extent::new("input", args.input, span(args.input_stride, args.cols)),
        Extent::new("output", args.output, span(args.output_stride, args.rows)),
    ];
    if args.addend != 0 {
        buffers.push(Extent::new(
            "addend",
            args.addend,
            span(args.addend_stride, args.rows),
        ));
    }
    for buffer in buffers {
        workspace_extent.check_disjoint(buffer)?;
    }
    Ok(MatmulArgs {
        split_columns,
        workspace: workspace.addr,
        whole_groups,
        ..args
    })
}

/// Bytes of the workspace that a [`DecodeLauncher`] on `n_shires` shires
/// allocates for split matrix-matrix products: one line for each token of a
/// batch of [`MATMUL_MAX_TOKENS`] and each worker, which suffices for every
/// split of [`MatvecSplitPolicy::Auto`] (at most one item per worker).
pub fn matmul_split_workspace_capacity(n_shires: u32) -> u64 {
    u64::from(n_shires)
        * u64::from(MINIONS_PER_SHIRE)
        * u64::from(MATMUL_MAX_TOKENS)
        * CACHE_LINE as u64
}

/// Initial L2 prefetch lead of the weights in the matrix-matrix products of a
/// [`DecodeLauncher`], in bytes (see [`MatmulArgs::prefetch_lead_bytes`]).
/// The weights are read in strips of at most 2 KB, between which a worker
/// computes for some thousands of cycles; a lead of one strip keeps the next
/// one requested. On aifoundry3 (32 shires, 2026-12-28), of leads of 0, 2, 4
/// and 8 KB, it was the fastest or within a few percent of it for 16 tokens
/// in each of six matrix shapes, and close to the fastest for 32 and 64.
pub const DEFAULT_MATMUL_PREFETCH_LEAD_BYTES: u32 = 2048;

/// Initial number of tokens up to which a [`DecodeLauncher`] evaluates a matrix
/// of a routed matrix-matrix product by matrix-vector products (see
/// [`RoutedMatmulArgs::direct_tokens`]). On aifoundry3 (32 shires, 2026-12-29),
/// with 8 of 256 matrices for each token and the shapes of the experts of a
/// 35B-parameter model, the value 2 takes 0.83, 0.72 and 0.85 of the cycles
/// without such products for 2, 3 and 4 tokens, over the concatenated and the
/// summed product together, and the value 1 takes 0.91, 0.73 and 0.88; with 8 of
/// 70 matrices for each of 16 to 64 tokens the two lie within 0.01 of each
/// other.
pub const DEFAULT_ROUTED_DIRECT_TOKENS: u32 = 2;

/// Estimated cost of combining one published partial sum (a flag read and
/// a line read from L3, each a few hundred cycles), in units of the time a
/// worker takes to process one column of a row group. A policy constant of
/// [`matvec_split_columns`] and [`MatrixFormat::split_columns`]; with it the
/// policy chose the fastest measured split width, or one within 5% of it,
/// of each Qwen2.5 0.5B product of fewer row groups than
/// [`MATVEC_SATURATION_GROUPS`] on aifoundry3, in f16 (2026-12-18) and in
/// Q8_0 with the loads issued ahead (2026-12-20). In Q8_0 it is half a
/// column block: 896 x 896 took 53.4 k cycles in 7 splits of 128 columns
/// against 59.2 k in 4 of 224, the choice of a cost of one block, and
/// 1152 x 896 54.3 k against 57.6 k.
const MATVEC_COMBINE_COST_COLUMNS: u64 = 16;

/// As [`MATVEC_COMBINE_COST_COLUMNS`], for each addition on the longest
/// chain of a product of more than [`MATVEC_COMBINE_FAN_IN`] splits, whose
/// partial sums are combined in two levels. Calibrated on the 272 x 8192
/// products of a 35B-parameter model on aifoundry3 (32 shires, 2026-12-29):
/// within whole tokens they took 67.4 k, 69.0 k and 67.2 k cycles in f16 in
/// splits of 320, 192 and 160 columns, against 79.0 k to 79.5 k in splits of
/// 432, and 49.8 k, 45.6 k and 51.5 k in Q8_0, against 50.9 k to 51.2 k in
/// splits of 416. The minimum is flat, and the constant places the choice
/// within it, at 208 and 256 columns.
const MATVEC_TWO_LEVEL_COMBINE_COST_COLUMNS: u64 = 32;

/// Estimated cost of combining the partial sums of `splits` splits by one
/// worker, in the units of [`MATVEC_COMBINE_COST_COLUMNS`].
fn serial_combine_cost(splits: u64) -> u64 {
    splits.saturating_sub(1) * MATVEC_COMBINE_COST_COLUMNS
}

/// As [`serial_combine_cost`], for the matrix-vector product: up to
/// [`MATVEC_COMBINE_FAN_IN`] partial sums are added by one worker; more are
/// added in groups of that number, whose sums one worker then adds.
fn two_level_combine_cost(splits: u64) -> u64 {
    let fan_in = u64::from(MATVEC_COMBINE_FAN_IN);
    if splits <= fan_in {
        serial_combine_cost(splits)
    } else {
        let longest_chain = (fan_in - 1) + (splits.div_ceil(fan_in) - 1);
        longest_chain * MATVEC_TWO_LEVEL_COMBINE_COST_COLUMNS
    }
}

/// Number of row groups beyond which [`matvec_split_columns`] leaves a
/// matrix-vector product unsplit because, streamed by one worker each, they
/// already draw close to the DRAM bandwidth of the device; splitting such a
/// product then adds the combining of partial sums but shortens the launch
/// little or not at all.
///
/// Measured on aifoundry3 (32 shires, 600 MHz, 2026-12-18), the aggregate
/// weight rate, excluding a fixed launch cost of about 40 k cycles, grows
/// with the number of concurrent streams and saturates gradually: about 63
/// bytes per cycle with 224 streams, 94 with 448, 104 with 728 and 110 to
/// 113 with 896 (896 x 4864 in 4, 8, 13 and 16 splits), and 105 with 608
/// (9728 x 896 unsplit). The 608 row groups of 9728 x 896 took 205.7 k
/// cycles unsplit and 210.1 k to 223.4 k cycles in 2 to 4 splits. The
/// threshold lies between 448 and 608 streams, at about 90% of the
/// saturated rate. The threshold itself is split: the 512 row groups of
/// eight Q4_K experts of 1024 x 2048 took 140.9 k cycles in 2 splits of 1024
/// columns, against 176.6 k and 183.0 k unsplit (2026-12-26).
pub const MATVEC_SATURATION_GROUPS: u32 = 512;

/// Upper bound on the items (row groups times splits) of a split product,
/// per worker; it bounds the launcher's workspace
/// ([`matvec_split_workspace_capacity`]). [`matvec_split_columns`] chooses
/// at most one item per worker; [`MatvecSplitPolicy::Columns`] may choose
/// up to this bound.
pub const MATVEC_SPLIT_ITEMS_PER_WORKER: u32 = 4;

/// Initial L2 prefetch lead of the caches in the attentions of a
/// [`DecodeLauncher`], in bytes (see
/// [`DecodeAttentionArgs::prefetch_lead_bytes`]). On aifoundry3, in the
/// `decode` example, a lead of 512 bytes takes 0.69 to 0.87 of the cycles
/// without prefetch over shapes of 0.5B- and 1.5B-parameter models at 32
/// to 1000 positions, with leads of 1 and 2 KB within 0.02 of it; with
/// Qwen2.5 1.5B it reduces the attention phases of a token from 1.56M to
/// 0.82M cycles.
pub const DEFAULT_ATTENTION_PREFETCH_LEAD_BYTES: u32 = 512;

/// Initial L2 prefetch lead of the state in the delta rules of a
/// [`DecodeLauncher`], in bytes (see [`DeltaRuleArgs::prefetch_lead_bytes`]).
/// On aifoundry3, in the `decode` example, a lead of 2 KB takes 0.84 of the
/// cycles without prefetch for 16 value heads of 128 and 0.90 for 32; leads
/// of 512 bytes and 1 KB lie within 0.04 of it.
pub const DEFAULT_DELTA_RULE_PREFETCH_LEAD_BYTES: u32 = 2048;

/// Columns of each split of a `rows x cols` f16 matrix-vector product on
/// `n_shires` shires, as chosen by [`DecodeLauncher::matvec`]; `cols` for an
/// unsplit product. [`MatrixFormat::split_columns`] applies the same policy
/// to either format.
///
/// A product of `G = rows / 16` row groups and `B = cols / 16` column blocks,
/// divided into `S` splits of `c = ceil(B / S)` blocks, runs on `W = 32
/// n_shires` workers, and the partial sums of each group are then combined:
/// by the worker of split 0 for at most `F` splits (`F` =
/// [`MATVEC_COMBINE_FAN_IN`]), and in two levels for more. The policy chooses
/// the `c` that minimises the estimated critical path
///
/// ```text
/// 16 c + 16 (S - 1)                          S <= F
/// 16 c + 32 ((F - 1) + (ceil(S / F) - 1))    S > F
/// ```
///
/// subject to `G S <= W`, so that the items run in one round, preferring
/// fewer splits on a tie. Every split measured in more than one round was
/// slower than one in a single round (896 x 4864 in 19 splits of 256
/// columns: 216.7 k cycles, against 119.2 k in 16 splits of 304). Products
/// of more than [`MATVEC_SATURATION_GROUPS`] row groups are not split: they
/// already draw close to the DRAM bandwidth.
///
/// A product of `G >= W` row groups leaves the [`matvec_whole_groups`] of
/// its full rounds whole, and `G` above is the number of the remaining row
/// groups, those of its last, partial round; when there are none, or more
/// than `MATVEC_SATURATION_GROUPS`, the product is unsplit. Measured on
/// aifoundry3 (2026-12-21), the 96 row groups that a Q4_K 17920 x 1536
/// product has beyond the 1024 of one round cost 80 k cycles unsplit
/// (274.1 k against 194.3 k for 16384 x 1536), whilst even splits of every
/// row group saved at most 7% (2 splits of 768: 255.6 k). With 1024 whole
/// row groups and the 96 others in 6 splits of 256 the product took 230.6 k
/// cycles against 275.3 k unsplit, and the Q6_K one 267.6 k against
/// 314.9 k (best even split 302.3 k).
///
/// `rows` and `cols` must be multiples of 16 and `n_shires` nonzero, as the
/// argument builders require; other values return `cols`.
pub fn matvec_split_columns(rows: u32, cols: u32, n_shires: u32) -> u32 {
    split_columns_in_blocks(DECODE_BLOCK, rows, cols, n_shires, two_level_combine_cost)
}

/// Row groups of a `rows`-row matrix-vector product on `n_shires` shires
/// that [`DecodeLauncher::matvec`] computes whole, ahead of the split ones
/// (see [`MatvecArgs`]): those of the full rounds of `32 n_shires` row
/// groups, zero when the product has fewer row groups than workers. The
/// columns of the remaining row groups are split as
/// [`MatrixFormat::split_columns`] gives; if that leaves them unsplit, the
/// whole product is.
pub fn matvec_whole_groups(rows: u32, n_shires: u32) -> u32 {
    let workers = n_shires.saturating_mul(MINIONS_PER_SHIRE);
    let groups = rows / DECODE_BLOCK;
    if workers == 0 {
        return 0;
    }
    groups / workers * workers
}

/// The policy of [`matvec_split_columns`] with column blocks of `block`
/// columns, the estimated critical path being `block c` plus the
/// `combine_cost` of the number of splits; `cols` must be a multiple of
/// `block`.
fn split_columns_in_blocks(
    block: u32,
    rows: u32,
    cols: u32,
    n_shires: u32,
    combine_cost: fn(u64) -> u64,
) -> u32 {
    let split_groups = rows / DECODE_BLOCK - matvec_whole_groups(rows, n_shires);
    let groups = u64::from(split_groups);
    let blocks = cols / block;
    let workers = u64::from(n_shires) * u64::from(MINIONS_PER_SHIRE);
    let saturated = groups > u64::from(MATVEC_SATURATION_GROUPS);
    if groups == 0 || blocks == 0 || workers == 0 || saturated {
        return cols;
    }
    let mut best = (u64::from(cols), blocks);
    for blocks_per_split in (1..blocks).rev() {
        let splits = u64::from(blocks.div_ceil(blocks_per_split));
        if groups * splits > workers {
            break;
        }
        let cost = u64::from(blocks_per_split * block) + combine_cost(splits);
        if cost < best.0 {
            best = (cost, blocks_per_split);
        }
    }
    best.1 * block
}

/// Bytes of the workspace that a [`DecodeLauncher`] on `n_shires` shires
/// allocates for split matrix-vector products: one slot for each of the
/// at most [`MATVEC_SPLIT_ITEMS_PER_WORKER`] items of each worker.
pub fn matvec_split_workspace_capacity(n_shires: u32) -> u64 {
    u64::from(n_shires)
        * u64::from(MINIONS_PER_SHIRE)
        * u64::from(MATVEC_SPLIT_ITEMS_PER_WORKER)
        * MATVEC_SLOT_BYTES
}

/// How [`DecodeLauncher::matvec`] divides the columns of a product. Further
/// policies may be added in minor releases.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum MatvecSplitPolicy {
    /// [`MatrixFormat::split_columns`].
    #[default]
    Auto,
    /// No split: one worker per row group, as in et-llm 0.3.
    Unsplit,
    /// Splits of this many columns (a nonzero multiple of the granularity
    /// of every format in use: [`DECODE_BLOCK`] for f16,
    /// [`Q8_0_BLOCK_COLUMNS`] for Q8_0 and 256 for Q4_K and Q6_K); products
    /// of no more columns are unsplit.
    Columns(u32),
    /// The row groups of the full rounds whole ([`matvec_whole_groups`]),
    /// as under [`Auto`](Self::Auto), and those of the last, partial round
    /// in splits of this many columns (a multiple as for
    /// [`Columns`](Self::Columns)), whether or not their items fit in one
    /// round; a product with no partial round, or of no more columns, is
    /// unsplit. The items must fit the launcher's workspace, at most
    /// [`MATVEC_SPLIT_ITEMS_PER_WORKER`] split items per worker. With `W`
    /// workers and `G` row groups, splits of `S` columns divide the row
    /// groups evenly when `(G mod W) (cols / S)` is a multiple of `W`: for
    /// 28672 x 4096 on 32 shires, 1024 whole row groups and 768 in 4
    /// splits of 1024 columns give each worker one whole row group and
    /// three quarters.
    LastRound(u32),
}

impl MatvecSplitPolicy {
    /// The whole row groups and the columns of each split that the policy
    /// gives a `rows x cols` product in `format` on `n_shires` shires, as
    /// [`DecodeLauncher::matvec_whole_groups`] and
    /// [`DecodeLauncher::matvec_split_columns`] report them; the whole row
    /// groups do not depend on `format`.
    pub fn split(self, format: MatrixFormat, rows: u32, cols: u32, n_shires: u32) -> (u32, u32) {
        match self {
            Self::Auto => (
                matvec_whole_groups(rows, n_shires),
                format.split_columns(rows, cols, n_shires),
            ),
            Self::Unsplit => (0, cols),
            Self::Columns(columns) => (0, columns.min(cols)),
            Self::LastRound(columns) => (matvec_whole_groups(rows, n_shires), columns.min(cols)),
        }
    }

    /// As [`split`](Self::split), for the matrix-matrix product of
    /// [`DecodeLauncher::matmul`]: [`Auto`](Self::Auto) gives the columns of
    /// [`MatrixFormat::matmul_split_columns`].
    pub fn matmul_split(
        self,
        format: MatrixFormat,
        rows: u32,
        cols: u32,
        n_shires: u32,
    ) -> (u32, u32) {
        match self {
            Self::Auto => (
                matvec_whole_groups(rows, n_shires),
                format.matmul_split_columns(rows, cols, n_shires),
            ),
            _ => self.split(format, rows, cols, n_shires),
        }
    }
}

/// How [`DECODE_OPERATOR_ROUTED_MATVEC`] composes the matrices that a routing
/// record selects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoutedCombination {
    /// Stacked by rows: every matrix is applied to the one input, and the
    /// outputs are concatenated in the order of the record.
    Concatenate,
    /// Side by side: the matrix of slot `s` is applied to the `s`-th part of
    /// the input, and the outputs are summed.
    Sum,
}

impl RoutedCombination {
    /// The shape of the composite of `slots` matrices of `weights`.
    ///
    /// # Errors
    /// [`Error::Limit`] when `slots` is zero, exceeds [`ROUTING_SLOTS`] or
    /// the matrices of the array, or a dimension overflows.
    pub fn composite(self, weights: &MatrixArray, slots: u32) -> Result<MatrixShape> {
        if slots == 0 || slots > (ROUTING_SLOTS as u32).min(weights.count) {
            return Err(limit(format!(
                "{slots} routed matrices of {}; at least one and at most {ROUTING_SLOTS} are \
                 admitted",
                weights.count
            )));
        }
        let (row_slots, column_slots) = match self {
            RoutedCombination::Concatenate => (slots, 1),
            RoutedCombination::Sum => (1, slots),
        };
        let extent = |matrix: u32, slots: u32| {
            matrix
                .checked_mul(slots)
                .ok_or_else(|| limit(format!("{slots} matrices of {matrix} overflow u32")))
        };
        Ok(MatrixShape {
            format: weights.matrix.format,
            rows: extent(weights.rows, row_slots)?,
            cols: extent(weights.columns, column_slots)?,
        })
    }
}

/// The whole row groups and split columns nearest to `split`, those of a
/// policy for the composite, that a routed product admits: in the sum of
/// several matrices no row group is whole, and the splits are the widest, no
/// wider than those of `split`, that divide the columns of one matrix.
fn routed_split(
    weights: &MatrixArray,
    slots: u32,
    combination: RoutedCombination,
    split: (u32, u32),
) -> (u32, u32) {
    if combination == RoutedCombination::Concatenate || slots == 1 {
        return split;
    }
    let granularity = weights.matrix.format.columns_granularity();
    let blocks = split.1.min(weights.columns) / granularity;
    let columns = (1..=blocks)
        .rev()
        .map(|blocks| blocks * granularity)
        .find(|&columns| weights.columns.is_multiple_of(columns))
        .unwrap_or(granularity);
    (0, columns)
}

/// Device addresses of the buffers of a routed product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoutedMatvecBuffers {
    /// Routing record written by [`DECODE_OPERATOR_ROUTE`],
    /// [`ROUTING_BYTES`] bytes.
    pub routing: u64,
    /// Input, one f32 for each column of the composite.
    pub input: u64,
    /// Addend, one f32 for each row of the composite; `None` for zero.
    pub addend: Option<u64>,
    /// Output, one f32 for each row of the composite.
    pub output: u64,
}

/// Arguments of [`DECODE_OPERATOR_ROUTED_MATVEC`]: the product by the
/// composite of the matrices of `weights` named by the first `slots` indices
/// of the routing record, divided as `split` describes.
///
/// # Errors
/// As [`RoutedCombination::composite`], and as [`matvec_args`] and
/// [`split_matvec_args`] for the composite; [`Error::Limit`] when the stride
/// of `weights` is not a multiple of 64 or is less than the bytes of a
/// matrix, when the array or the routing record is zero, unaligned,
/// overflows or overlaps the output or the workspace, or when the sum of
/// several matrices has whole row groups or splits whose columns do not
/// divide those of a matrix.
pub fn routed_matvec_args(
    n_shires: u32,
    weights: &MatrixArray,
    slots: u32,
    combination: RoutedCombination,
    buffers: &RoutedMatvecBuffers,
    split: MatvecSplit,
) -> Result<RoutedMatvecArgs> {
    let format = weights.matrix.format;
    let composite = combination.composite(weights, slots)?;
    check_whole_lines("matrix rows", weights.rows)?;
    format.check_columns("matrix columns", weights.columns)?;
    check_matrix_stride(weights)?;
    if combination == RoutedCombination::Sum
        && slots > 1
        && (split.whole_groups != 0
            || split.columns == 0
            || !weights.columns.is_multiple_of(split.columns))
    {
        return Err(limit(format!(
            "{} whole row groups and splits of {} columns in a sum of matrices of {} columns",
            split.whole_groups, split.columns, weights.columns
        )));
    }
    let product = split_matvec_args(
        matvec_args(
            n_shires,
            weights.matrix,
            buffers.input,
            buffers.addend,
            buffers.output,
            composite.rows,
            composite.cols,
        )?,
        split,
    )?;
    let output = Extent::new("output", buffers.output, u64::from(composite.rows) * 4);
    let read_only = [
        Extent::new("weights", weights.matrix.address, weights.bytes()).check()?,
        Extent::new("routing", buffers.routing, ROUTING_BYTES).check()?,
    ];
    for extent in read_only {
        output.check_disjoint(extent)?;
        if product.workspace != 0 {
            let split_rows = product.rows - product.whole_groups * DECODE_BLOCK;
            let splits = matvec_splits(product.cols, product.split_columns);
            let bytes = matvec_workspace_bytes(split_rows, splits);
            Extent::new("workspace", product.workspace, bytes).check_disjoint(extent)?;
        }
    }
    Ok(RoutedMatvecArgs {
        operator: DECODE_OPERATOR_ROUTED_MATVEC,
        n_shires,
        product,
        routing: buffers.routing,
        matrix_stride: weights.stride,
        matrix_rows: weights.rows,
        matrix_columns: weights.columns,
        matrices: weights.count,
        reserved: 0,
    })
}

/// The buffers of a routed product over a batch of tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoutedMatmulBuffers {
    /// Device address of the routing records written by
    /// [`DECODE_OPERATOR_ROUTE`], [`ROUTING_BYTES`] bytes for each token in
    /// turn.
    pub routing: u64,
    /// Inputs, each one f32 for each column of the composite.
    pub input: TokenVectors,
    /// Addends, each one f32 for each row of the composite; `None` for zero.
    pub addend: Option<TokenVectors>,
    /// Outputs, each one f32 for each row of the composite.
    pub output: TokenVectors,
}

impl RoutedMatmulBuffers {
    /// The buffers of the tokens from `token` onwards.
    pub const fn from_token(self, token: u32) -> Self {
        Self {
            routing: self.routing + token as u64 * ROUTING_BYTES,
            input: self.input.from_token(token),
            addend: match self.addend {
                Some(addend) => Some(addend.from_token(token)),
                None => None,
            },
            output: self.output.from_token(token),
        }
    }

    /// The buffers of the first token, for a [`routed_matvec_args`].
    pub const fn first(self) -> RoutedMatvecBuffers {
        RoutedMatvecBuffers {
            routing: self.routing,
            input: self.input.address,
            addend: match self.addend {
                Some(addend) => Some(addend.address),
                None => None,
            },
            output: self.output.address,
        }
    }
}

/// Greatest number of tokens, at most [`MATMUL_MAX_TOKENS`], of a routed
/// product over a batch on `n_shires` shires with a workspace of
/// `workspace_bytes`. Only the sum of several matrices uses the workspace; the
/// number is zero for one that does not fit for a single token, or on more
/// shires than a barrier serves.
pub fn routed_matmul_tokens(
    n_shires: u32,
    weights: &MatrixArray,
    slots: u32,
    combination: RoutedCombination,
    workspace_bytes: u64,
) -> u32 {
    let token_bytes = matmul_workspace_bytes(weights.rows, 1, slots);
    if combination == RoutedCombination::Concatenate || token_bytes == 0 {
        return MATMUL_MAX_TOKENS;
    }
    if n_shires > BARRIER_MAX_SHIRES {
        return 0;
    }
    (workspace_bytes / token_bytes).min(u64::from(MATMUL_MAX_TOKENS)) as u32
}

/// Arguments of [`DECODE_OPERATOR_ROUTED_MATMUL`]: for each of `tokens`
/// tokens, the product by the composite of the matrices of `weights` named by
/// the first `slots` indices of its routing record. The sum of several
/// matrices uses `workspace`.
///
/// # Errors
/// As [`RoutedCombination::composite`], and as [`matmul_args`] for the
/// composite; [`Error::Limit`] when the array has more than
/// [`ROUTED_MATMUL_MAX_MATRICES`] matrices, when its stride is not a multiple
/// of 64 or is less than the bytes of a matrix, when the array or the routing
/// records are zero, unaligned, overflow or overlap the output, and, for the
/// sum of several matrices, when `tokens` exceeds [`routed_matmul_tokens`] or
/// the workspace is zero, unaligned or overlaps another buffer.
pub fn routed_matmul_args(
    n_shires: u32,
    weights: &MatrixArray,
    slots: u32,
    combination: RoutedCombination,
    buffers: &RoutedMatmulBuffers,
    workspace: DeviceRegion,
    tokens: u32,
) -> Result<RoutedMatmulArgs> {
    let format = weights.matrix.format;
    let composite = combination.composite(weights, slots)?;
    check_shires(n_shires)?;
    check_whole_lines("matrix rows", weights.rows)?;
    format.check_columns("matrix columns", weights.columns)?;
    if weights.count > ROUTED_MATMUL_MAX_MATRICES {
        return Err(limit(format!(
            "an array of {} matrices exceeds the {ROUTED_MATMUL_MAX_MATRICES} of a routed \
             matrix-matrix product",
            weights.count
        )));
    }
    if tokens == 0 || tokens > MATMUL_MAX_TOKENS {
        return Err(limit(format!(
            "tokens ({tokens}) must be from 1 to {MATMUL_MAX_TOKENS}"
        )));
    }
    check_matrix_stride(weights)?;
    let RoutedMatmulBuffers {
        routing,
        input,
        addend,
        output,
    } = *buffers;
    let output_extent = output.extent("output", tokens, u64::from(composite.rows))?;
    let mut read_only = vec![
        Extent::new("weights", weights.matrix.address, weights.bytes()).check()?,
        Extent::new("routing", routing, u64::from(tokens) * ROUTING_BYTES).check()?,
        input.extent("input", tokens, u64::from(composite.cols))?,
    ];
    if let Some(addend) = addend.filter(|&addend| addend != output) {
        let length = u64::from(composite.rows);
        read_only.push(if addend.stride_bytes == 0 {
            Extent::new("addend", addend.address, length * 4).check()?
        } else {
            addend.extent("addend", tokens, length)?
        });
    }
    for &extent in &read_only {
        output_extent.check_disjoint(extent)?;
    }
    // The sum of one matrix is its product.
    let sum = combination == RoutedCombination::Sum && slots > 1;
    if sum {
        check_barrier_shires(n_shires)?;
        let required = matmul_workspace_bytes(weights.rows, tokens, slots);
        if workspace.size < required {
            return Err(limit(format!(
                "workspace of {} bytes is smaller than the {required} bytes of {slots} routed \
                 matrices of {} rows over {tokens} tokens",
                workspace.size, weights.rows
            )));
        }
        let workspace_extent = Extent::new("workspace", workspace.addr, required).check()?;
        workspace_extent.check_disjoint(output_extent)?;
        for extent in read_only {
            workspace_extent.check_disjoint(extent)?;
        }
    }
    Ok(RoutedMatmulArgs {
        operator: DECODE_OPERATOR_ROUTED_MATMUL,
        n_shires,
        weights: weights.matrix.address,
        input: input.address,
        addend: addend.map_or(0, |addend| addend.address),
        output: output.address,
        workspace: if sum { workspace.addr } else { 0 },
        routing,
        matrix_stride: weights.stride,
        matrix_rows: weights.rows,
        matrix_columns: weights.columns,
        matrices: weights.count,
        slots,
        tokens,
        weight_operator: format.operator().code(),
        combination: if sum {
            ROUTED_MATMUL_SUM
        } else {
            ROUTED_MATMUL_CONCATENATE
        },
        input_stride: input.stride_bytes,
        addend_stride: addend.map_or(0, |addend| addend.stride_bytes),
        output_stride: output.stride_bytes,
        prefetch_lead_bytes: 0,
        direct_tokens: 0,
    })
}

/// Checks that the matrices of `weights` lie at whole lines and do not
/// overlap.
fn check_matrix_stride(weights: &MatrixArray) -> Result<()> {
    let matrix_bytes = weights
        .matrix
        .format
        .matrix_bytes(weights.rows, weights.columns);
    if !weights.stride.is_multiple_of(CACHE_LINE as u64) || weights.stride < matrix_bytes {
        return Err(limit(format!(
            "stride of {} bytes must be a multiple of {CACHE_LINE} and at least the \
             {matrix_bytes} bytes of a matrix",
            weights.stride
        )));
    }
    Ok(())
}

/// The selection that [`DECODE_OPERATOR_ROUTE`] makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouterShape {
    /// Experts of the mixture.
    pub experts: u32,
    /// Experts selected for a token.
    pub used: u32,
    /// Whether the logit of the gate of a shared expert follows those of the
    /// experts; its sigmoid is the scale of slot `used` of the record.
    pub shared_gate: bool,
}

impl RouterShape {
    /// Logits read, one for each expert and one for the shared gate.
    pub const fn logits(&self) -> u32 {
        self.experts.saturating_add(self.shared_gate as u32)
    }

    /// Scales written: the experts selected and the shared expert.
    pub const fn slots(&self) -> u32 {
        self.used.saturating_add(self.shared_gate as u32)
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if self.used == 0 || self.used > self.experts || self.slots() > ROUTING_SLOTS as u32 {
            return Err(limit(format!(
                "{} experts used of {}; at least one and, with a shared expert, at most \
                 {ROUTING_SLOTS} are admitted",
                self.used, self.experts
            )));
        }
        Ok(())
    }
}

/// Arguments of [`DECODE_OPERATOR_ROUTE`]: the routing record of the logits.
///
/// # Errors
/// [`Error::Limit`] when `n_shires` is outside `1..=63`, `shape` selects no
/// expert, more than it has or more than [`ROUTING_SLOTS`] with the shared
/// one, a buffer is zero, unaligned or overflows, or the two overlap.
pub fn route_args(
    n_shires: u32,
    shape: &RouterShape,
    logits: u64,
    routing: u64,
) -> Result<RouteArgs> {
    check_shires(n_shires)?;
    shape.validate()?;
    let logits_extent = Extent::new("logits", logits, u64::from(shape.logits()) * 4).check()?;
    Extent::new("routing", routing, ROUTING_BYTES)
        .check()?
        .check_disjoint(logits_extent)?;
    Ok(RouteArgs {
        operator: DECODE_OPERATOR_ROUTE,
        n_shires,
        logits,
        routing,
        experts: shape.experts,
        used: shape.used,
        shared_gate: u32::from(shape.shared_gate),
        tokens: 1,
        logits_stride_bytes: 0,
        reserved: 0,
    })
}

/// Arguments of [`DECODE_OPERATOR_RMS_NORM`] for one vector of `length`
/// elements: [`rms_norm_vectors_args`] with `vectors = 1`.
///
/// # Errors
/// As [`rms_norm_vectors_args`].
pub fn rms_norm_args(
    n_shires: u32,
    input: u64,
    weight: u64,
    output: u64,
    length: u32,
    epsilon: f32,
) -> Result<RmsNormArgs> {
    rms_norm_vectors_args(n_shires, input, weight, output, length, 1, epsilon)
}

/// Arguments of [`DECODE_OPERATOR_RMS_NORM`] for `vectors` consecutive
/// vectors of `length` elements, each normalised by its own mean square and
/// scaled by the one weight vector of `length` elements: with `length` the
/// head dimension and `vectors` the head count, the normalisation of each
/// query or key head that Qwen3 applies before the rotary embedding.
///
/// # Errors
/// [`Error::Limit`] when `n_shires` is outside `1..=63`, `length` is not a
/// nonzero multiple of [`DECODE_BLOCK`], `vectors` is zero, `epsilon` is
/// negative or not finite, a buffer is zero, unaligned or overflows,
/// `output` overlaps `weight`, or `output` is neither `input` nor disjoint
/// from it.
pub fn rms_norm_vectors_args(
    n_shires: u32,
    input: u64,
    weight: u64,
    output: u64,
    length: u32,
    vectors: u32,
    epsilon: f32,
) -> Result<RmsNormArgs> {
    check_shires(n_shires)?;
    check_whole_lines("length", length)?;
    if vectors == 0 {
        return Err(limit("vectors must be nonzero".to_owned()));
    }
    if !(epsilon.is_finite() && epsilon >= 0.0) {
        return Err(limit(format!(
            "epsilon ({epsilon}) must be finite and non-negative"
        )));
    }
    let bytes = u64::from(length) * 4;
    let vectors_bytes = bytes.saturating_mul(u64::from(vectors));
    let input_extent = Extent::new("input", input, vectors_bytes).check()?;
    let weight_extent = Extent::new("weight", weight, bytes).check()?;
    let output_extent = Extent::new("output", output, vectors_bytes).check()?;
    output_extent.check_same_or_disjoint(input_extent)?;
    output_extent.check_disjoint(weight_extent)?;
    Ok(RmsNormArgs {
        operator: DECODE_OPERATOR_RMS_NORM,
        n_shires,
        input,
        weight,
        output,
        length,
        epsilon_bits: epsilon.to_bits(),
        inverse_length_bits: (1.0 / length as f32).to_bits(),
        vectors,
        workspace: 0,
        tokens: 1,
        input_stride_bytes: 0,
        output_stride_bytes: 0,
        reserved: 0,
    })
}

/// `args` (from [`rms_norm_args`]) normalised cooperatively, with the
/// partial sums of squares exchanged through `workspace` (see
/// [`RmsNormArgs`]): each worker reads a few lines of the input in place of
/// all of them. Several vectors, whether of one token or of several, or a
/// normalisation in place are left without a workspace, which the operator would ignore.
///
/// # Errors
/// [`Error::Limit`] when `args.operator` is not
/// [`DECODE_OPERATOR_RMS_NORM`], or `workspace` is smaller than
/// [`rms_norm_workspace_bytes`]`(args.n_shires)`, zero, unaligned or
/// overlaps the input, the weight or the output.
pub fn cooperative_rms_norm_args(
    args: RmsNormArgs,
    workspace: DeviceRegion,
) -> Result<RmsNormArgs> {
    if args.operator != DECODE_OPERATOR_RMS_NORM {
        return Err(limit(format!(
            "operator {} is not an RMS normalisation",
            args.operator
        )));
    }
    if args.vectors != 1 || args.tokens != 1 || args.output == args.input {
        return Ok(RmsNormArgs {
            workspace: 0,
            ..args
        });
    }
    let required = rms_norm_workspace_bytes(args.n_shires);
    if workspace.size < required {
        return Err(limit(format!(
            "workspace of {} bytes is smaller than the {required} bytes of {} shires",
            workspace.size, args.n_shires
        )));
    }
    let workspace_extent = Extent::new("workspace", workspace.addr, required).check()?;
    let bytes = u64::from(args.length) * 4;
    for buffer in [
        Extent::new("input", args.input, bytes),
        Extent::new("weight", args.weight, bytes),
        Extent::new("output", args.output, bytes),
    ] {
        workspace_extent.check_disjoint(buffer)?;
    }
    Ok(RmsNormArgs {
        workspace: workspace.addr,
        ..args
    })
}

/// Device buffers of [`DECODE_OPERATOR_ROPE_APPEND`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RopeAppendBuffers {
    /// Query, key and value projections of the token,
    /// [`HeadShape::qkv_elements`] f32.
    pub qkv: u64,
    /// Rotation table of [`rope_table`], at least `context
    /// rotated_dimensions` f32.
    pub rope_table: DeviceRegion,
    /// This layer's key cache, [`HeadShape::cache_bytes`] bytes.
    pub key_cache: u64,
    /// This layer's value cache, [`HeadShape::cache_bytes`] bytes.
    pub value_cache: u64,
}

/// Arguments of [`DECODE_OPERATOR_ROPE_APPEND`] for the token at
/// `position`.
///
/// # Errors
/// [`Error::Limit`] when `n_shires` is outside `1..=63`, `shape` is
/// invalid, `position` is not below `shape.context`, `rotated_dimensions`
/// is zero, odd or above `head_dim`, the table is smaller than its
/// `context` rows, a buffer is zero, unaligned or overflows, or two buffers
/// overlap.
pub fn rope_append_args(
    n_shires: u32,
    shape: &HeadShape,
    style: RopeStyle,
    rotated_dimensions: u32,
    buffers: &RopeAppendBuffers,
    position: u32,
) -> Result<RopeAppendArgs> {
    check_shires(n_shires)?;
    shape.validate()?;
    if position >= shape.context {
        return Err(limit(format!(
            "position ({position}) must be below the context ({})",
            shape.context
        )));
    }
    if rotated_dimensions == 0
        || !rotated_dimensions.is_multiple_of(2)
        || rotated_dimensions > shape.head_dim
    {
        return Err(limit(format!(
            "rotated_dimensions ({rotated_dimensions}) must be even, nonzero and at most \
             head_dim ({})",
            shape.head_dim
        )));
    }
    let table_bytes = (u64::from(shape.context) * u64::from(rotated_dimensions)).saturating_mul(4);
    if buffers.rope_table.size < table_bytes {
        return Err(limit(format!(
            "rope table of {} bytes is smaller than the {table_bytes} bytes of {} positions",
            buffers.rope_table.size, shape.context
        )));
    }
    let extents = [
        Extent::new("qkv", buffers.qkv, shape.qkv_elements().saturating_mul(4)).check()?,
        Extent::new("rope_table", buffers.rope_table.addr, table_bytes).check()?,
        Extent::new("key_cache", buffers.key_cache, shape.cache_bytes()).check()?,
        Extent::new("value_cache", buffers.value_cache, shape.cache_bytes()).check()?,
    ];
    for (index, first) in extents.iter().enumerate() {
        for second in &extents[index + 1..] {
            first.check_disjoint(*second)?;
        }
    }
    Ok(RopeAppendArgs {
        operator: DECODE_OPERATOR_ROPE_APPEND,
        n_shires,
        qkv: buffers.qkv,
        rope_table: buffers.rope_table.addr,
        key_cache: buffers.key_cache,
        value_cache: buffers.value_cache,
        position,
        context: shape.context,
        head_dim: shape.head_dim,
        rotated_dimensions,
        query_heads: shape.query_heads,
        kv_heads: shape.kv_heads,
        style: style.code(),
        cache_format: shape.cache_format.code(),
        tokens: 1,
        qkv_stride_bytes: 0,
    })
}

/// Arguments of [`DECODE_OPERATOR_SWIGLU`] over `vectors` vectors of
/// `length` outputs.
///
/// # Errors
/// [`Error::Limit`] when `n_shires` is outside `1..=63`, `length` is not a
/// nonzero multiple of [`DECODE_BLOCK`], `vectors` is zero, the elements
/// exceed `u32`, a buffer is zero, unaligned or overflows, or `output`
/// overlaps `gate_up` other than at the gate half of a single vector.
pub fn swiglu_args(
    n_shires: u32,
    gate_up: u64,
    output: u64,
    length: u32,
    vectors: u32,
) -> Result<SwigluArgs> {
    check_shires(n_shires)?;
    check_whole_lines("length", length)?;
    if vectors == 0 || length.checked_mul(vectors).is_none() {
        return Err(limit(format!(
            "{vectors} vectors of {length} elements: there must be at least one, and at most \
             u32::MAX elements"
        )));
    }
    let half_bytes = u64::from(length) * u64::from(vectors) * 4;
    let gate_up_extent = Extent::new("gate_up", gate_up, 2 * half_bytes).check()?;
    let output_extent = Extent::new("output", output, half_bytes).check()?;
    if output != gate_up || vectors != 1 {
        output_extent.check_disjoint(gate_up_extent)?;
    }
    Ok(SwigluArgs {
        operator: DECODE_OPERATOR_SWIGLU,
        n_shires,
        gate_up,
        output,
        length,
        vectors,
    })
}

/// Arguments of [`DECODE_OPERATOR_SCALED_SWIGLU`] over `vectors` vectors of
/// `length` outputs, the scale of each an f32 at `scales`.
///
/// # Errors
/// [`Error::Limit`] when `n_shires` is outside `1..=63`, `length` is not a
/// nonzero multiple of [`DECODE_BLOCK`], `vectors` is zero, the elements
/// exceed `u32`, a buffer is zero, unaligned (`scales` to 4 bytes, the others
/// to 64) or overflows, or `output` overlaps `gate_up` or a cache line of the
/// scales.
pub fn scaled_swiglu_args(
    n_shires: u32,
    gate_up: u64,
    output: u64,
    scales: u64,
    length: u32,
    vectors: u32,
) -> Result<ScaledSwigluArgs> {
    check_shires(n_shires)?;
    check_whole_lines("length", length)?;
    if vectors == 0 || length.checked_mul(vectors).is_none() {
        return Err(limit(format!(
            "{vectors} vectors of {length} elements must be nonzero and within u32"
        )));
    }
    let output_bytes = u64::from(length) * u64::from(vectors) * 4;
    let gate_up_extent = Extent::new("gate_up", gate_up, 2 * output_bytes).check()?;
    let output_extent = Extent::new("output", output, output_bytes).check()?;
    let scales_extent = Extent::lines_of("scales", scales, vectors)?;
    output_extent.check_disjoint(gate_up_extent)?;
    output_extent.check_disjoint(scales_extent)?;
    Ok(ScaledSwigluArgs {
        operator: DECODE_OPERATOR_SCALED_SWIGLU,
        n_shires,
        gate_up,
        output,
        scales,
        length,
        vectors,
        tokens: 1,
        gate_up_stride_bytes: 0,
        output_stride_bytes: 0,
        scales_stride_bytes: 0,
    })
}

/// The vector that [`DECODE_OPERATOR_STREAM_NORM`] adds to each stream of a
/// residual, and its weight for each: `2 sigmoid(scale logit)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamAddend {
    /// The vector, of the length of a stream, in f32.
    pub vector: u64,
    /// The logits, one f32 for each stream; 4-byte aligned.
    pub logits: u64,
    /// The scale of the logits.
    pub scale: f32,
}

/// Device buffers of [`DECODE_OPERATOR_STREAM_NORM`], each of the length of
/// all the streams, in f32.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamNormBuffers {
    /// The streams, one after another; updated when there is an addend, and
    /// otherwise only read.
    pub residual: u64,
    /// The weights of the normalisation, a vector for each stream.
    pub weight: u64,
    /// The normalised streams.
    pub output: u64,
    /// The addition that precedes the normalisation, if any.
    pub addend: Option<StreamAddend>,
}

/// The bytes of `n_streams` streams of `length` f32.
///
/// # Errors
/// [`Error::Limit`] when `length` is not a nonzero multiple of
/// [`DECODE_BLOCK`], `n_streams` is zero, or the elements exceed `u32`.
fn check_streams(length: u32, n_streams: u32) -> Result<u64> {
    check_whole_lines("length", length)?;
    match length.checked_mul(n_streams) {
        None | Some(0) => Err(limit(format!(
            "{n_streams} streams of {length} elements must be nonzero and within u32"
        ))),
        Some(elements) => Ok(u64::from(elements) * 4),
    }
}

/// The part of `workspace` that holds the partial sums of `n_shires` shires,
/// [`rms_norm_workspace_bytes`] bytes.
///
/// # Errors
/// [`Error::Limit`] when `workspace` is smaller, zero, unaligned or overflows.
fn check_sum_workspace(n_shires: u32, workspace: DeviceRegion) -> Result<Extent> {
    let bytes = rms_norm_workspace_bytes(n_shires);
    if workspace.size < bytes {
        return Err(limit(format!(
            "workspace of {} bytes is smaller than the {bytes} bytes of {n_shires} shires",
            workspace.size
        )));
    }
    Extent::new("workspace", workspace.addr, bytes).check()
}

/// Checks that each buffer of `written` is disjoint from the others and from
/// those of `read`, which may overlap one another.
fn check_written_disjoint(written: &[Extent], read: &[Extent]) -> Result<()> {
    for (index, buffer) in written.iter().enumerate() {
        for &other in written[index + 1..].iter().chain(read) {
            buffer.check_disjoint(other)?;
        }
    }
    Ok(())
}

/// Checks that the factor `name` is finite.
fn check_scale(name: &str, scale: f32) -> Result<()> {
    if scale.is_finite() {
        Ok(())
    } else {
        Err(limit(format!("{name} ({scale}) must be finite")))
    }
}

/// Arguments of [`DECODE_OPERATOR_STREAM_NORM`] for `n_streams` streams of
/// `length` elements, with the partial sums of squares exchanged through
/// `workspace`.
///
/// # Errors
/// [`Error::Limit`] when `n_shires` is outside `1..=63`, `length` is not a
/// nonzero multiple of [`DECODE_BLOCK`], `n_streams` is zero, the elements
/// exceed `u32`, `epsilon` is negative or not finite, the scale of the
/// logits is not finite, `workspace` is smaller than
/// [`rms_norm_workspace_bytes`]`(n_shires)`, a buffer is zero, unaligned (the
/// logits to 4 bytes, the others to 64) or overflows, or any two buffers
/// that are not both only read overlap.
pub fn stream_norm_args(
    n_shires: u32,
    buffers: &StreamNormBuffers,
    workspace: DeviceRegion,
    length: u32,
    n_streams: u32,
    epsilon: f32,
) -> Result<StreamNormArgs> {
    check_shires(n_shires)?;
    let bytes = check_streams(length, n_streams)?;
    if !(epsilon.is_finite() && epsilon >= 0.0) {
        return Err(limit(format!(
            "epsilon ({epsilon}) must be finite and non-negative"
        )));
    }
    let written = [
        Extent::new("residual", buffers.residual, bytes).check()?,
        Extent::new("output", buffers.output, bytes).check()?,
        check_sum_workspace(n_shires, workspace)?,
    ];
    let mut read = vec![Extent::new("weight", buffers.weight, bytes).check()?];
    if let Some(addend) = &buffers.addend {
        check_scale("the scale of the logits", addend.scale)?;
        read.push(Extent::new("addend", addend.vector, u64::from(length) * 4).check()?);
        read.push(Extent::lines_of("addend logits", addend.logits, n_streams)?);
    }
    check_written_disjoint(&written, &read)?;
    let addend = buffers.addend.unwrap_or(StreamAddend {
        vector: 0,
        logits: 0,
        scale: 0.0,
    });
    Ok(StreamNormArgs {
        operator: DECODE_OPERATOR_STREAM_NORM,
        n_shires,
        residual: buffers.residual,
        weight: buffers.weight,
        output: buffers.output,
        addend: addend.vector,
        addend_logits: addend.logits,
        workspace: workspace.addr,
        length,
        n_streams,
        epsilon_bits: epsilon.to_bits(),
        inverse_length_bits: (1.0 / length as f32).to_bits(),
        addend_scale_bits: addend.scale.to_bits(),
        tokens: 1,
        addend_stride_bytes: 0,
        logits_stride_bytes: 0,
    })
}

/// Arguments of [`DECODE_OPERATOR_SCALED_SILU`] over `length` elements.
///
/// # Errors
/// [`Error::Limit`] when `n_shires` is outside `1..=63`, `length` is not a
/// nonzero multiple of [`DECODE_BLOCK`], `scale` is not finite, a buffer is
/// zero, unaligned or overflows, or `output` is neither `input` nor disjoint
/// from it.
pub fn scaled_silu_args(
    n_shires: u32,
    input: u64,
    output: u64,
    length: u32,
    scale: f32,
) -> Result<ScaledSiluArgs> {
    check_shires(n_shires)?;
    check_whole_lines("length", length)?;
    check_scale("scale", scale)?;
    let bytes = u64::from(length) * 4;
    let input_extent = Extent::new("input", input, bytes).check()?;
    let output_extent = Extent::new("output", output, bytes).check()?;
    output_extent.check_same_or_disjoint(input_extent)?;
    Ok(ScaledSiluArgs {
        operator: DECODE_OPERATOR_SCALED_SILU,
        n_shires,
        input,
        output,
        length,
        scale_bits: scale.to_bits(),
        tokens: 1,
        input_stride_bytes: 0,
        output_stride_bytes: 0,
        reserved: 0,
    })
}

/// Arguments of [`DECODE_OPERATOR_STREAM_SUM`] over `n_streams` streams of
/// `length` elements: with `scale = 1 / n_streams`, the mean of the gated
/// streams.
///
/// # Errors
/// [`Error::Limit`] when `n_shires` is outside `1..=63`, `length` is not a
/// nonzero multiple of [`DECODE_BLOCK`], `n_streams` is zero, the elements
/// exceed `u32`, `scale` is not finite, a buffer is zero, unaligned or
/// overflows, or `output` overlaps `streams` or `gates`.
pub fn stream_sum_args(
    n_shires: u32,
    streams: u64,
    gates: u64,
    output: u64,
    length: u32,
    n_streams: u32,
    scale: f32,
) -> Result<StreamSumArgs> {
    check_shires(n_shires)?;
    let bytes = check_streams(length, n_streams)?;
    check_scale("scale", scale)?;
    let output_extent = Extent::new("output", output, u64::from(length) * 4).check()?;
    for input in [
        Extent::new("streams", streams, bytes),
        Extent::new("gates", gates, bytes),
    ] {
        output_extent.check_disjoint(input.check()?)?;
    }
    Ok(StreamSumArgs {
        operator: DECODE_OPERATOR_STREAM_SUM,
        n_shires,
        streams,
        gates,
        output,
        length,
        n_streams,
        scale_bits: scale.to_bits(),
        tokens: 1,
    })
}

/// Shape of the short convolution of a recurrent layer and of the ring that
/// holds its history (see [`ShortConvolutionArgs`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvolutionShape {
    /// Channels convolved; a multiple of [`DECODE_BLOCK`].
    pub channels: u32,
    /// Elements of one row of the ring, at least `channels`; a multiple of
    /// [`DECODE_BLOCK`].
    pub stride: u32,
    /// Tokens spanned by the kernel.
    pub kernel_length: u32,
    /// Rows of the ring; at least `kernel_length`.
    pub ring_rows: u32,
}

impl ConvolutionShape {
    /// Elements of the ring, `ring_rows stride`.
    pub fn ring_elements(&self) -> u64 {
        u64::from(self.ring_rows) * u64::from(self.stride)
    }

    /// Elements of the weights, `kernel_length channels`.
    pub fn weight_elements(&self) -> u64 {
        u64::from(self.kernel_length) * u64::from(self.channels)
    }

    /// Byte offset within the ring of the row of the token at `position`,
    /// to which its projections are written before the convolution.
    ///
    /// # Panics
    /// If `ring_rows` is zero.
    pub fn row_offset(&self, position: u32) -> u64 {
        convolution_ring_row_offset(position, self.ring_rows, self.stride)
    }
}

/// Arguments of [`DECODE_OPERATOR_SHORT_CONVOLUTION`] for the token at
/// `position`, from the ring at `projections` and the weights at `weights`
/// ([`pack_convolution_kernel`]) to `output`.
///
/// # Errors
/// [`Error::Limit`] when `n_shires` is outside `1..=63`, `channels` or
/// `stride` is not a nonzero multiple of [`DECODE_BLOCK`], `stride` is less
/// than `channels`, `kernel_length` is zero, `ring_rows` is less than
/// `kernel_length`, a buffer is zero, unaligned or overflows, or two buffers
/// overlap.
pub fn short_convolution_args(
    n_shires: u32,
    shape: &ConvolutionShape,
    projections: u64,
    weights: u64,
    output: u64,
    position: u32,
) -> Result<ShortConvolutionArgs> {
    check_shires(n_shires)?;
    check_whole_lines("channels", shape.channels)?;
    check_whole_lines("stride", shape.stride)?;
    if shape.stride < shape.channels {
        return Err(limit(format!(
            "stride ({}) must be at least channels ({})",
            shape.stride, shape.channels
        )));
    }
    if shape.kernel_length == 0 || shape.ring_rows < shape.kernel_length {
        return Err(limit(format!(
            "kernel_length ({}) must be nonzero and at most ring_rows ({})",
            shape.kernel_length, shape.ring_rows
        )));
    }
    let bytes = |elements: u64| elements.saturating_mul(4);
    let projections_extent =
        Extent::new("projections", projections, bytes(shape.ring_elements())).check()?;
    let weights_extent = Extent::new("weights", weights, bytes(shape.weight_elements())).check()?;
    let output_extent = Extent::new("output", output, bytes(u64::from(shape.channels))).check()?;
    projections_extent.check_disjoint(weights_extent)?;
    output_extent.check_disjoint(projections_extent)?;
    output_extent.check_disjoint(weights_extent)?;
    Ok(ShortConvolutionArgs {
        operator: DECODE_OPERATOR_SHORT_CONVOLUTION,
        n_shires,
        projections,
        weights,
        output,
        channels: shape.channels,
        stride: shape.stride,
        kernel_length: shape.kernel_length,
        ring_rows: shape.ring_rows,
        position,
        tokens: 1,
    })
}

/// The weights of a short convolution in the layout of
/// [`ShortConvolutionArgs`], one row of channels per tap, from the GGUF
/// layout, in which the `kernel_length` taps of each channel are
/// consecutive, the oldest token first.
///
/// # Errors
/// [`Error::Limit`] when `kernel_length` is zero or `weights.len()` is not a
/// multiple of it.
pub fn pack_convolution_kernel(weights: &[f32], kernel_length: u32) -> Result<Vec<f32>> {
    let taps = kernel_length as usize;
    if taps == 0 || !weights.len().is_multiple_of(taps) {
        return Err(limit(format!(
            "{} convolution weights are not whole channels of {kernel_length} taps",
            weights.len()
        )));
    }
    Ok((0..taps)
        .flat_map(|tap| weights.iter().skip(tap).step_by(taps).copied())
        .collect())
}

/// Device buffers of [`DECODE_OPERATOR_NGRAM_GATE`], in f32; see
/// [`NgramGateArgs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramGateBuffers {
    /// The key projection of each stream, one after another, and then the
    /// value projection: `n_streams + 1` vectors.
    pub projections: u64,
    /// The streams, normalised with the weights of the queries.
    pub queries: u64,
    /// The weights of the normalisation of the keys, a vector for each
    /// stream.
    pub key_norm: u64,
    /// The weights of the normalisation of the gated value, a vector for each
    /// stream.
    pub convolution_norm: u64,
    /// The gates, one line of 16 f32 for each stream.
    pub gates: u64,
    /// The normalised gated value of each stream: the row of the token in the
    /// ring ([`NgramConvolution::row_offset`]).
    pub output: u64,
}

/// Arguments of [`DECODE_OPERATOR_NGRAM_GATE`] for `n_streams` streams of
/// `length` elements, with the scores scaled by `1 / sqrt(length)` and the
/// partial sums exchanged through `workspace`.
///
/// # Errors
/// [`Error::Limit`] when `n_shires` is outside `1..=63`, `length` is not a
/// nonzero multiple of [`DECODE_BLOCK`], `n_streams` is zero, the elements of
/// the projections exceed `u32`, `epsilon` is not a positive normal number,
/// `workspace` is smaller than [`rms_norm_workspace_bytes`]`(n_shires)`, a
/// buffer is zero, unaligned or overflows, or any two buffers that are not
/// both only read overlap.
pub fn ngram_gate_args(
    n_shires: u32,
    buffers: &NgramGateBuffers,
    workspace: DeviceRegion,
    length: u32,
    n_streams: u32,
    epsilon: f32,
) -> Result<NgramGateArgs> {
    check_shires(n_shires)?;
    let bytes = check_streams(length, n_streams)?;
    let projection_bytes = check_streams(length, n_streams.saturating_add(1))?;
    if !(epsilon.is_normal() && epsilon > 0.0) {
        return Err(limit(format!(
            "epsilon ({epsilon}) must be a positive normal number"
        )));
    }
    let written = [
        Extent::new("gates", buffers.gates, ngram_gate_offset(n_streams)).check()?,
        Extent::new("output", buffers.output, bytes).check()?,
        check_sum_workspace(n_shires, workspace)?,
    ];
    let read = [
        Extent::new("projections", buffers.projections, projection_bytes).check()?,
        Extent::new("queries", buffers.queries, bytes).check()?,
        Extent::new("key_norm", buffers.key_norm, bytes).check()?,
        Extent::new("convolution_norm", buffers.convolution_norm, bytes).check()?,
    ];
    check_written_disjoint(&written, &read)?;
    Ok(NgramGateArgs {
        operator: DECODE_OPERATOR_NGRAM_GATE,
        n_shires,
        projections: buffers.projections,
        queries: buffers.queries,
        key_norm: buffers.key_norm,
        convolution_norm: buffers.convolution_norm,
        gates: buffers.gates,
        output: buffers.output,
        workspace: workspace.addr,
        length,
        n_streams,
        epsilon_bits: epsilon.to_bits(),
        inverse_length_bits: (1.0 / length as f32).to_bits(),
        score_scale_bits: ((1.0 / f64::from(length).sqrt()) as f32).to_bits(),
        reserved: 0,
    })
}

/// The dilated causal convolution of the injection of an n-gram embedding,
/// and the ring that holds its history (see [`NgramInjectArgs`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramConvolution {
    /// Weights of each channel.
    pub kernel_length: u32,
    /// Tokens between the positions to which consecutive weights apply.
    pub dilation: u32,
    /// Rows of the ring; at least [`span`](Self::span).
    pub ring_rows: u32,
}

impl NgramConvolution {
    /// The convolution with the smallest ring that holds its history.
    pub fn new(kernel_length: u32, dilation: u32) -> Self {
        let mut convolution = Self {
            kernel_length,
            dilation,
            ring_rows: 0,
        };
        convolution.ring_rows = u32::try_from(convolution.span()).unwrap_or(u32::MAX);
        convolution
    }

    /// Tokens from the oldest to which a weight applies to the current one,
    /// `(kernel_length - 1) dilation + 1`.
    pub fn span(&self) -> u64 {
        u64::from(self.kernel_length.saturating_sub(1)) * u64::from(self.dilation) + 1
    }

    /// Byte offset within the ring, of rows of `channels` f32, of the row of
    /// the token at `position`.
    ///
    /// # Panics
    /// If `ring_rows` is zero.
    pub fn row_offset(&self, position: u32, channels: u32) -> u64 {
        convolution_ring_row_offset(position, self.ring_rows, channels)
    }

    /// Checks that the kernel and the dilation are nonzero and that the ring
    /// holds the history.
    pub(crate) fn validate(&self) -> Result<()> {
        if self.kernel_length == 0 || self.dilation == 0 || u64::from(self.ring_rows) < self.span()
        {
            return Err(limit(format!(
                "kernel_length ({}) and dilation ({}) must be nonzero and span at most \
                 ring_rows ({})",
                self.kernel_length, self.dilation, self.ring_rows
            )));
        }
        Ok(())
    }
}

/// Device buffers of [`DECODE_OPERATOR_NGRAM_INJECT`], in f32; see
/// [`NgramInjectArgs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramInjectBuffers {
    /// The streams, one after another; updated in place.
    pub residual: u64,
    /// The value projection of the embedding, of the length of a stream.
    pub value: u64,
    /// The gates ([`NgramGateBuffers::gates`]).
    pub gates: u64,
    /// The ring, [`ring_rows`](NgramConvolution::ring_rows) rows of the
    /// length of all the streams. It must be evicted once before its first
    /// use ([`DecodeLauncher::evict`]).
    pub ring: u64,
    /// The weights of the convolution ([`pack_convolution_kernel`]),
    /// [`kernel_length`](NgramConvolution::kernel_length) rows of the same
    /// length.
    pub weights: u64,
}

/// Arguments of [`DECODE_OPERATOR_NGRAM_INJECT`] into `n_streams` streams of
/// `length` elements for the token at `position`.
///
/// # Errors
/// [`Error::Limit`] when `n_shires` is outside `1..=63`, `length` is not a
/// nonzero multiple of [`DECODE_BLOCK`], `n_streams` is zero, the elements
/// exceed `u32`, the kernel length or the dilation is zero, the ring has
/// fewer rows than the convolution spans, a buffer is zero, unaligned or
/// overflows, or the residual overlaps another buffer.
pub fn ngram_inject_args(
    n_shires: u32,
    buffers: &NgramInjectBuffers,
    length: u32,
    n_streams: u32,
    convolution: &NgramConvolution,
    position: u32,
) -> Result<NgramInjectArgs> {
    check_shires(n_shires)?;
    let bytes = check_streams(length, n_streams)?;
    convolution.validate()?;
    let rows = |count: u32| bytes.saturating_mul(u64::from(count));
    let residual = Extent::new("residual", buffers.residual, bytes).check()?;
    let read = [
        Extent::new("value", buffers.value, u64::from(length) * 4).check()?,
        Extent::new("gates", buffers.gates, ngram_gate_offset(n_streams)).check()?,
        Extent::new("ring", buffers.ring, rows(convolution.ring_rows)).check()?,
        Extent::new("weights", buffers.weights, rows(convolution.kernel_length)).check()?,
    ];
    check_written_disjoint(&[residual], &read)?;
    Ok(NgramInjectArgs {
        operator: DECODE_OPERATOR_NGRAM_INJECT,
        n_shires,
        residual: buffers.residual,
        value: buffers.value,
        gates: buffers.gates,
        ring: buffers.ring,
        weights: buffers.weights,
        length,
        n_streams,
        kernel_length: convolution.kernel_length,
        dilation: convolution.dilation,
        ring_rows: convolution.ring_rows,
        position,
    })
}

/// Shape of the block indexer of a sparse attention (see
/// [`IndexAppendArgs`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexerShape {
    /// Heads of the query; nonzero.
    pub query_heads: u32,
    /// Elements of a key and of one head of the query; a nonzero multiple of
    /// [`DECODE_BLOCK`].
    pub key_length: u32,
    /// Tokens of a block: 2, 4, 8 or 16.
    pub block_length: u32,
    /// Complete blocks that an attention reads at most; nonzero.
    pub block_count: u32,
    /// Capacity of the caches in positions; a nonzero multiple of
    /// [`DECODE_BLOCK`].
    pub context: u32,
    /// Latest blocks whose separate keys are kept; nonzero. One suffices when
    /// the positions only ascend. For the last `n` tokens to be withdrawn and
    /// others evaluated at their positions, `1 + ceil(n / block_length)` are
    /// required.
    pub open_blocks: u32,
}

impl IndexerShape {
    /// Checks the conditions stated for each field.
    ///
    /// # Errors
    /// [`Error::Limit`] when one does not hold, or the elements of the query
    /// exceed `u32`.
    pub fn validate(&self) -> Result<()> {
        check_whole_lines("key_length", self.key_length)?;
        check_whole_lines("context", self.context)?;
        if !selection_block_length_allowed(self.block_length) {
            return Err(limit(format!(
                "block_length ({}) must be 2, 4, 8 or 16",
                self.block_length
            )));
        }
        if self.query_heads == 0 || self.block_count == 0 || self.open_blocks == 0 {
            return Err(limit(format!(
                "query_heads ({}), block_count ({}) and open_blocks ({}) must be nonzero",
                self.query_heads, self.block_count, self.open_blocks
            )));
        }
        if self.query_heads.checked_mul(self.key_length).is_none() {
            return Err(limit(format!(
                "{} query heads of {} elements exceed u32",
                self.query_heads, self.key_length
            )));
        }
        Ok(())
    }

    /// Elements of the query, `query_heads key_length`.
    pub const fn query_elements(&self) -> u32 {
        self.query_heads * self.key_length
    }

    /// Bytes of the separate keys of the latest blocks,
    /// `open_blocks (block_length - 1) key_length` f32. Saturates at
    /// `u64::MAX`.
    pub const fn open_key_bytes(&self) -> u64 {
        ((self.block_length as u64 - 1) * self.key_length as u64 * 4)
            .saturating_mul(self.open_blocks as u64)
    }

    /// Bytes of the block keys, a whole number of lines for each 16 blocks.
    pub const fn block_key_bytes(&self) -> u64 {
        block_key_bytes(self.context, self.block_length, self.key_length)
    }

    /// Bytes of the selection, and of the block scores.
    pub const fn selection_bytes(&self) -> u64 {
        selection_bytes(self.context, self.block_length)
    }

    fn check_position(&self, position: u32) -> Result<()> {
        if position >= self.context {
            return Err(limit(format!(
                "position ({position}) must be below the context ({})",
                self.context
            )));
        }
        Ok(())
    }
}

/// Device buffers of [`DECODE_OPERATOR_INDEX_APPEND`], in f32; see
/// [`IndexAppendArgs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexAppendBuffers {
    /// The key projection of the token, `key_length` elements.
    pub key: u64,
    /// The query projection, [`IndexerShape::query_elements`] elements.
    pub query: u64,
    /// The weights of the key normalisation, `key_length` elements.
    pub key_norm: u64,
    /// The weights of the query normalisation, `key_length` elements.
    pub query_norm: u64,
    /// Rotation table of [`rope_table`], at least `context
    /// rotated_dimensions` f32; it may be that of the attention.
    pub rope_table: DeviceRegion,
    /// The keys of the incomplete block, [`IndexerShape::open_key_bytes`]
    /// bytes. They and the block keys must be evicted once before their
    /// first use ([`DecodeLauncher::evict`]).
    pub open_keys: u64,
    /// The block keys, [`IndexerShape::block_key_bytes`] bytes.
    pub block_keys: u64,
    /// The rotated query, [`IndexerShape::query_elements`] elements.
    pub rotated_query: u64,
}

/// Arguments of [`DECODE_OPERATOR_INDEX_APPEND`] for the token at
/// `position`. The positions of a sequence are to be appended in ascending
/// order from the first of a block.
///
/// # Errors
/// [`Error::Limit`] when `n_shires` is outside `1..=63`, `shape` is
/// invalid, `position` is not below `shape.context`, `rotated_dimensions`
/// is zero, odd or above `key_length`, `epsilon` is negative or not finite,
/// the table is smaller than its `context` rows, a buffer is zero, unaligned
/// or overflows, or a buffer written overlaps another.
pub fn index_append_args(
    n_shires: u32,
    shape: &IndexerShape,
    style: RopeStyle,
    rotated_dimensions: u32,
    buffers: &IndexAppendBuffers,
    epsilon: f32,
    position: u32,
) -> Result<IndexAppendArgs> {
    check_shires(n_shires)?;
    shape.validate()?;
    shape.check_position(position)?;
    if rotated_dimensions == 0
        || !rotated_dimensions.is_multiple_of(2)
        || rotated_dimensions > shape.key_length
    {
        return Err(limit(format!(
            "rotated_dimensions ({rotated_dimensions}) must be even, nonzero and at most \
             key_length ({})",
            shape.key_length
        )));
    }
    if !epsilon.is_finite() || epsilon < 0.0 {
        return Err(limit(format!(
            "epsilon ({epsilon}) must be finite and non-negative"
        )));
    }
    let table_bytes = (u64::from(shape.context) * u64::from(rotated_dimensions)).saturating_mul(4);
    if buffers.rope_table.size < table_bytes {
        return Err(limit(format!(
            "rope table of {} bytes is smaller than the {table_bytes} bytes of {} positions",
            buffers.rope_table.size, shape.context
        )));
    }
    let key_bytes = u64::from(shape.key_length) * 4;
    let query_bytes = u64::from(shape.query_elements()) * 4;
    let read = [
        Extent::new("key", buffers.key, key_bytes).check()?,
        Extent::new("query", buffers.query, query_bytes).check()?,
        Extent::new("key_norm", buffers.key_norm, key_bytes).check()?,
        Extent::new("query_norm", buffers.query_norm, key_bytes).check()?,
        Extent::new("rope_table", buffers.rope_table.addr, table_bytes).check()?,
    ];
    let written = [
        Extent::new("open_keys", buffers.open_keys, shape.open_key_bytes()).check()?,
        Extent::new("block_keys", buffers.block_keys, shape.block_key_bytes()).check()?,
        Extent::new("rotated_query", buffers.rotated_query, query_bytes).check()?,
    ];
    check_written_disjoint(&written, &read)?;
    Ok(IndexAppendArgs {
        operator: DECODE_OPERATOR_INDEX_APPEND,
        n_shires,
        key: buffers.key,
        query: buffers.query,
        key_norm: buffers.key_norm,
        query_norm: buffers.query_norm,
        rope_table: buffers.rope_table.addr,
        open_keys: buffers.open_keys,
        block_keys: buffers.block_keys,
        rotated_query: buffers.rotated_query,
        query_heads: shape.query_heads,
        key_length: shape.key_length,
        block_length: shape.block_length,
        block_count: shape.block_count,
        position,
        context: shape.context,
        style: style.code(),
        rotated_dimensions,
        epsilon_bits: epsilon.to_bits(),
        inverse_length_bits: (1.0 / shape.key_length as f32).to_bits(),
        open_blocks: shape.open_blocks,
        reserved: 0,
    })
}

/// Device buffers of [`DECODE_OPERATOR_BLOCK_SCORES`] and
/// [`DECODE_OPERATOR_BLOCK_SELECT`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockSelectBuffers {
    /// The rotated query ([`IndexAppendBuffers::rotated_query`]).
    pub rotated_query: u64,
    /// The block keys ([`IndexAppendBuffers::block_keys`]).
    pub block_keys: u64,
    /// The block scores, [`IndexerShape::selection_bytes`] bytes.
    pub scores: u64,
    /// The selection, [`IndexerShape::selection_bytes`] bytes.
    pub selection: u64,
}

/// Arguments of [`DECODE_OPERATOR_BLOCK_SCORES`] for the token at
/// `position`, without a prefetch.
///
/// # Errors
/// [`Error::Limit`] when `n_shires` is outside `1..=63`, `shape` is
/// invalid, `position` is not below `shape.context`, a buffer other than the
/// selection is zero, unaligned or overflows, or the scores overlap another
/// buffer.
pub fn block_scores_args(
    n_shires: u32,
    shape: &IndexerShape,
    buffers: &BlockSelectBuffers,
    position: u32,
) -> Result<BlockScoresArgs> {
    check_shires(n_shires)?;
    shape.validate()?;
    shape.check_position(position)?;
    let query_bytes = u64::from(shape.query_elements()) * 4;
    let read = [
        Extent::new("rotated_query", buffers.rotated_query, query_bytes).check()?,
        Extent::new("block_keys", buffers.block_keys, shape.block_key_bytes()).check()?,
    ];
    let scores = Extent::new("scores", buffers.scores, shape.selection_bytes()).check()?;
    check_written_disjoint(&[scores], &read)?;
    Ok(BlockScoresArgs {
        operator: DECODE_OPERATOR_BLOCK_SCORES,
        n_shires,
        rotated_query: buffers.rotated_query,
        block_keys: buffers.block_keys,
        scores: buffers.scores,
        query_heads: shape.query_heads,
        key_length: shape.key_length,
        block_length: shape.block_length,
        block_count: shape.block_count,
        position,
        context: shape.context,
        prefetch_lead_bytes: 0,
        reserved: 0,
    })
}

/// Arguments of [`DECODE_OPERATOR_BLOCK_SELECT`] for the token at
/// `position`, which reads the scores and writes the selection.
///
/// # Errors
/// [`Error::Limit`] when `n_shires` is outside `1..=63`, `shape` is
/// invalid, `position` is not below `shape.context`, or the scores or the
/// selection are zero, unaligned, overflow or overlap.
pub fn block_select_args(
    n_shires: u32,
    shape: &IndexerShape,
    buffers: &BlockSelectBuffers,
    position: u32,
) -> Result<BlockSelectArgs> {
    check_shires(n_shires)?;
    shape.validate()?;
    shape.check_position(position)?;
    let bytes = shape.selection_bytes();
    let scores = Extent::new("scores", buffers.scores, bytes).check()?;
    let selection = Extent::new("selection", buffers.selection, bytes).check()?;
    check_written_disjoint(&[selection], &[scores])?;
    Ok(BlockSelectArgs {
        operator: DECODE_OPERATOR_BLOCK_SELECT,
        n_shires,
        scores: buffers.scores,
        selection: buffers.selection,
        block_length: shape.block_length,
        block_count: shape.block_count,
        position,
        context: shape.context,
    })
}

/// Heads of the gated delta rule (see [`DeltaRuleArgs`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaRuleShape {
    /// Heads of the queries and keys.
    pub key_heads: u32,
    /// Heads of the values and states; a multiple of `key_heads`.
    pub value_heads: u32,
    /// Elements of each head; a multiple of [`DECODE_BLOCK`].
    pub head_length: u32,
}

impl DeltaRuleShape {
    /// Elements of the queries, keys and values,
    /// `(2 key_heads + value_heads) head_length`.
    pub fn qkv_elements(&self) -> u64 {
        (2 * u64::from(self.key_heads) + u64::from(self.value_heads))
            .saturating_mul(u64::from(self.head_length))
    }

    /// Elements of the output, `value_heads head_length`.
    pub fn output_elements(&self) -> u64 {
        u64::from(self.value_heads) * u64::from(self.head_length)
    }

    /// Bytes of the state, [`delta_rule_state_bytes`].
    pub fn state_bytes(&self) -> u64 {
        delta_rule_state_bytes(self.value_heads, self.head_length)
    }

    /// Bytes of the record of a deferred update of one token,
    /// [`delta_rule_record_bytes`].
    pub fn record_bytes(&self) -> u64 {
        delta_rule_record_bytes(self.key_heads, self.value_heads, self.head_length)
    }

    /// Bytes of the workspace of deferred updates on `n_shires` shires,
    /// [`delta_rule_workspace_bytes`].
    pub fn workspace_bytes(&self, n_shires: u32) -> u64 {
        delta_rule_workspace_bytes(n_shires, self.head_length)
    }
}

/// Device buffers of [`DECODE_OPERATOR_DELTA_RULE`]; see [`DeltaRuleArgs`]
/// for the extent of each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaRuleBuffers {
    /// Queries, keys and values after the short convolution.
    pub qkv: u64,
    /// Decay inputs.
    pub alpha: u64,
    /// Update-rate inputs, before the sigmoid.
    pub beta: u64,
    /// Decay rates, `ssm_a` of a GGUF file.
    pub decay_rate: u64,
    /// Offsets of the decay inputs, `ssm_dt.bias` of a GGUF file.
    pub decay_offset: u64,
    /// The state, held between tokens. It must be evicted once before its
    /// first use ([`DecodeLauncher::evict`]), so that no dirty line left at
    /// its addresses by an earlier process is written back over it.
    pub state: u64,
    /// The output.
    pub output: u64,
}

/// Arguments of [`DECODE_OPERATOR_DELTA_RULE`] for the token at `position`,
/// with `epsilon` under the square roots of the norms, the output scaled by
/// `1 / sqrt(head_length)` and no prefetch.
///
/// # Errors
/// [`Error::Limit`] when `n_shires` is outside `1..=63`, `head_length` is
/// not a nonzero multiple of [`DECODE_BLOCK`], `key_heads` or `value_heads`
/// is zero, `value_heads` is not a multiple of `key_heads`, `epsilon` is not
/// a positive normal number, a buffer is zero, unaligned or overflows, or
/// the state or the output overlaps another buffer.
pub fn delta_rule_args(
    n_shires: u32,
    shape: &DeltaRuleShape,
    epsilon: f32,
    buffers: &DeltaRuleBuffers,
    position: u32,
) -> Result<DeltaRuleArgs> {
    check_shires(n_shires)?;
    check_whole_lines("head_length", shape.head_length)?;
    if shape.key_heads == 0
        || shape.value_heads == 0
        || !shape.value_heads.is_multiple_of(shape.key_heads)
    {
        return Err(limit(format!(
            "value_heads ({}) must be a nonzero multiple of key_heads ({})",
            shape.value_heads, shape.key_heads
        )));
    }
    if !(epsilon.is_normal() && epsilon > 0.0) {
        return Err(limit(format!(
            "epsilon ({epsilon}) must be a positive normal number"
        )));
    }
    let head_bytes = u64::from(shape.value_heads) * 4;
    let inputs = [
        ("qkv", buffers.qkv, shape.qkv_elements().saturating_mul(4)),
        ("alpha", buffers.alpha, head_bytes),
        ("beta", buffers.beta, head_bytes),
        ("decay_rate", buffers.decay_rate, head_bytes),
        ("decay_offset", buffers.decay_offset, head_bytes),
    ];
    let state = Extent::new("state", buffers.state, shape.state_bytes()).check()?;
    let output = Extent::new(
        "output",
        buffers.output,
        shape.output_elements().saturating_mul(4),
    )
    .check()?;
    output.check_disjoint(state)?;
    for (name, address, bytes) in inputs {
        let input = Extent::new(name, address, bytes).check()?;
        state.check_disjoint(input)?;
        output.check_disjoint(input)?;
    }
    Ok(DeltaRuleArgs {
        operator: DECODE_OPERATOR_DELTA_RULE,
        n_shires,
        qkv: buffers.qkv,
        alpha: buffers.alpha,
        beta: buffers.beta,
        decay_rate: buffers.decay_rate,
        decay_offset: buffers.decay_offset,
        state: buffers.state,
        output: buffers.output,
        head_length: shape.head_length,
        key_heads: shape.key_heads,
        value_heads: shape.value_heads,
        position,
        epsilon_bits: epsilon.to_bits(),
        scale_bits: (1.0 / (shape.head_length as f32).sqrt()).to_bits(),
        prefetch_lead_bytes: 0,
        tokens: 1,
        gate_stride_bytes: 0,
        record_rows: 0,
        records: 0,
        workspace: 0,
        pending: 0,
        settled: 0,
    })
}

/// The deferral of the updates of the state of a gated delta rule, by which
/// the tokens evaluated may be withdrawn afterwards; see "Deferred updates" of
/// [`DeltaRuleArgs`]. The records and the workspace must be evicted once before
/// their first use ([`DecodeLauncher::evict`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaRuleDeferral {
    /// The ring of the records of the updates, `record_rows`
    /// [`DeltaRuleShape::record_bytes`] bytes.
    pub records: u64,
    /// Rows of the ring, at least the pending updates and the tokens
    /// evaluated together.
    pub record_rows: u32,
    /// Space for one unit of the state for each worker,
    /// [`DeltaRuleShape::workspace_bytes`] bytes; any number of layers may
    /// share it.
    pub workspace: u64,
    /// Tokens immediately before the first one evaluated whose updates the
    /// state in memory lacks.
    pub pending: u32,
    /// The leading pending updates that the state in memory is to receive,
    /// which cannot be withdrawn thereafter.
    pub settled: u32,
}

/// The activation of the gates of [`DECODE_OPERATOR_GATE`]. Further
/// activations may be added in minor releases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GateActivation {
    /// `x / (1 + e^-x)`.
    Silu,
    /// `1 / (1 + e^-x)`.
    Sigmoid,
}

impl GateActivation {
    /// The `DECODE_GATE_*` code of the activation.
    pub const fn code(self) -> u32 {
        match self {
            GateActivation::Silu => DECODE_GATE_SILU,
            GateActivation::Sigmoid => DECODE_GATE_SIGMOID,
        }
    }
}

/// The RMS normalisation of the values of [`DECODE_OPERATOR_GATE`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GateNorm {
    /// Device address of the weight, one vector of f32.
    pub weight: u64,
    /// Added to the mean square.
    pub epsilon: f32,
}

/// Device buffers of [`DECODE_OPERATOR_GATE`], each of `vectors` vectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GateBuffers {
    /// The values.
    pub value: u64,
    /// The gates before the activation.
    pub gate: u64,
    /// The output; may equal either input.
    pub output: u64,
}

/// Arguments of [`DECODE_OPERATOR_GATE`] over `vectors` vectors of `length`
/// elements, the values normalised first when `norm` is given.
///
/// # Errors
/// [`Error::Limit`] when `n_shires` is outside `1..=63`, `length` is not a
/// nonzero multiple of [`DECODE_BLOCK`], `vectors` is zero, the epsilon is
/// negative or not finite, a buffer is zero, unaligned or overflows, or
/// `output` overlaps the weight, or an input that it does not equal.
pub fn gate_args(
    n_shires: u32,
    activation: GateActivation,
    norm: Option<GateNorm>,
    buffers: &GateBuffers,
    length: u32,
    vectors: u32,
) -> Result<GateArgs> {
    check_shires(n_shires)?;
    check_whole_lines("length", length)?;
    if vectors == 0 {
        return Err(limit("vectors must be nonzero".to_owned()));
    }
    let bytes = u64::from(length) * 4;
    let vectors_bytes = bytes.saturating_mul(u64::from(vectors));
    let value = Extent::new("value", buffers.value, vectors_bytes).check()?;
    let gate = Extent::new("gate", buffers.gate, vectors_bytes).check()?;
    let output = Extent::new("output", buffers.output, vectors_bytes).check()?;
    output.check_same_or_disjoint(value)?;
    output.check_same_or_disjoint(gate)?;
    let (weight, epsilon) = match norm {
        Some(GateNorm { weight, epsilon }) => {
            if !(epsilon.is_finite() && epsilon >= 0.0) {
                return Err(limit(format!(
                    "epsilon ({epsilon}) must be finite and non-negative"
                )));
            }
            output.check_disjoint(Extent::new("weight", weight, bytes).check()?)?;
            (weight, epsilon)
        }
        None => (0, 0.0),
    };
    Ok(GateArgs {
        operator: DECODE_OPERATOR_GATE,
        n_shires,
        value: buffers.value,
        gate: buffers.gate,
        weight,
        output: buffers.output,
        length,
        vectors,
        epsilon_bits: epsilon.to_bits(),
        inverse_length_bits: (1.0 / length as f32).to_bits(),
        activation: activation.code(),
        tokens: 1,
        value_stride_bytes: 0,
        gate_stride_bytes: 0,
        output_stride_bytes: 0,
        reserved: 0,
    })
}

/// The positions that an attention reads, as
/// [`DecodeLauncher::block_select`] writes them (see
/// [`DecodeAttentionArgs::selection`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PositionSelection {
    /// Device address of the selection, of the bytes that
    /// [`selection_bytes`] gives for the context of the caches.
    pub masks: u64,
    /// Tokens of a block of the selection: 2, 4, 8 or 16.
    pub block_length: u32,
}

/// Device buffers of [`DECODE_OPERATOR_ATTENTION`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeAttentionBuffers {
    /// Rotated queries, [`HeadShape::query_elements`] f32.
    pub query: u64,
    /// This layer's key cache.
    pub key_cache: u64,
    /// This layer's value cache.
    pub value_cache: u64,
    /// Output, [`HeadShape::query_elements`] f32.
    pub output: u64,
    /// Workspace of at least [`HeadShape::attention_workspace_bytes`]
    /// bytes; it may be reused by launches that do not run concurrently.
    /// It is to be evicted once before its first use
    /// ([`DecodeLauncher::evict`]), so that no dirty line left at its
    /// addresses by an earlier process is written back over the partial
    /// results of a split attention.
    pub workspace: DeviceRegion,
    /// The positions attended to, common to the heads; `None` for every
    /// position. A selection holds one position at least. That of
    /// [`DECODE_OPERATOR_BLOCK_SELECT`] need not hold the last, whose block
    /// competes by its score once it is complete.
    pub selection: Option<PositionSelection>,
}

/// Arguments of [`DECODE_OPERATOR_ATTENTION`] over cache positions
/// `0 .. positions`, with scores scaled by `scale` (conventionally
/// `1 / sqrt(head_dim)`).
///
/// # Errors
/// [`Error::Limit`] when `n_shires` is outside `1..=63`, `shape` is
/// invalid, `positions` is zero or above `shape.context`, `scale` is zero
/// or not finite after multiplication by `log2(e)`, the workspace is too
/// small, the block length of the selection is not 2, 4, 8 or 16, a buffer is zero, unaligned or overflows, or two buffers overlap.
pub fn decode_attention_args(
    n_shires: u32,
    shape: &HeadShape,
    positions: u32,
    scale: f32,
    buffers: &DecodeAttentionBuffers,
) -> Result<DecodeAttentionArgs> {
    check_shires(n_shires)?;
    shape.validate()?;
    if positions == 0 || positions > shape.context {
        return Err(limit(format!(
            "positions ({positions}) must be in 1..={}",
            shape.context
        )));
    }
    let scale_log2_bits = attention_scale_bits(scale)?;
    let required = shape.attention_workspace_bytes();
    if buffers.workspace.size < required {
        return Err(limit(format!(
            "workspace of {} bytes is smaller than the {required} bytes required",
            buffers.workspace.size
        )));
    }
    let query_bytes = shape.query_elements().saturating_mul(4);
    let extents = [
        Extent::new("query", buffers.query, query_bytes).check()?,
        Extent::new("key_cache", buffers.key_cache, shape.cache_bytes()).check()?,
        Extent::new("value_cache", buffers.value_cache, shape.cache_bytes()).check()?,
        Extent::new("output", buffers.output, query_bytes).check()?,
        Extent::new("workspace", buffers.workspace.addr, required).check()?,
    ];
    check_pairwise_disjoint(&extents)?;
    let (selection, selection_block_length, _) =
        check_selection(shape, buffers.selection, 1, &extents)?;
    Ok(DecodeAttentionArgs {
        operator: DECODE_OPERATOR_ATTENTION,
        n_shires,
        query: buffers.query,
        key_cache: buffers.key_cache,
        value_cache: buffers.value_cache,
        output: buffers.output,
        workspace: buffers.workspace.addr,
        query_heads: shape.query_heads,
        kv_heads: shape.kv_heads,
        head_dim: shape.head_dim,
        positions,
        context: shape.context,
        scale_log2_bits,
        chunk_blocks: 0,
        epoch: 0,
        prefetch_lead_bytes: 0,
        cache_format: shape.cache_format.code(),
        prefetch_scope: DECODE_ATTENTION_PREFETCH_EVERY_HEAD,
        value_prefetch: DECODE_ATTENTION_VALUES_WITH_SCORES,
        selection,
        selection_block_length,
        reserved: 0,
    })
}

/// Bit pattern of `scale log2(e)`, the scale of the scores of an attention.
fn attention_scale_bits(scale: f32) -> Result<u32> {
    let scale_log2 = scale * core::f32::consts::LOG2_E;
    if scale == 0.0 || !scale_log2.is_finite() {
        return Err(limit(format!(
            "scale ({scale}) must be finite and nonzero, also after multiplication by log2(e)"
        )));
    }
    Ok(scale_log2.to_bits())
}

/// Checks that no two of `extents` overlap.
fn check_pairwise_disjoint(extents: &[Extent]) -> Result<()> {
    for (index, first) in extents.iter().enumerate() {
        for second in &extents[index + 1..] {
            first.check_disjoint(*second)?;
        }
    }
    Ok(())
}

/// The address, block length and bytes of the first of the consecutive
/// selections of `tokens` tokens, all zero without a selection, having
/// checked that they do not overlap `extents`.
fn check_selection(
    shape: &HeadShape,
    selection: Option<PositionSelection>,
    tokens: u32,
    extents: &[Extent],
) -> Result<(u64, u32, u32)> {
    let Some(PositionSelection {
        masks,
        block_length,
    }) = selection
    else {
        return Ok((0, 0, 0));
    };
    if !selection_block_length_allowed(block_length) {
        return Err(limit(format!(
            "block_length of the selection ({block_length}) must be 2, 4, 8 or 16"
        )));
    }
    let bytes = selection_bytes(shape.context, block_length);
    let extent = Extent::new("selection", masks, bytes * u64::from(tokens)).check()?;
    for other in extents {
        extent.check_disjoint(*other)?;
    }
    let stride = u32::try_from(bytes)
        .map_err(|_| limit(format!("a selection of {bytes} bytes exceeds 4 GB")))?;
    Ok((masks, block_length, stride))
}

/// How [`DecodeLauncher::attention`] divides the positions of an attention
/// among workers (see [`DecodeAttentionArgs`]). Further policies may be added
/// in minor releases.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum AttentionSplitPolicy {
    /// [`decode_attention_chunk_blocks`], or for a batch of tokens
    /// [`attention_batch_chunk_blocks`].
    #[default]
    Auto,
    /// No split: one worker per query head, as in et-llm 0.6.
    Unsplit,
    /// Chunks of this many blocks of [`DECODE_BLOCK`] positions; zero for
    /// no split. For a batch of tokens the chunks are longer where the
    /// records would exceed the workspace ([`split_attention_batch_args`]).
    ChunkBlocks(u32),
}

/// Which items of an attention issue the L2 prefetch of the caches (see
/// [`DecodeAttentionArgs::prefetch_scope`]). Further scopes may be added in
/// minor releases.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum AttentionPrefetchScope {
    /// The item of every query head:
    /// [`DECODE_ATTENTION_PREFETCH_EVERY_HEAD`], as in et-llm 0.8.
    EveryHead,
    /// Only the item of the first query head of each group:
    /// [`DECODE_ATTENTION_PREFETCH_FIRST_HEAD`]. On aifoundry3, in the
    /// `decode` example with a lead of 512 bytes, it takes 0.93 of the
    /// cycles of `EveryHead` in the 32:8, `head_dim` 128 shape of Llama
    /// 3.1 8B at 4000 positions with f16 caches and 0.97 with f32 caches,
    /// and 0.97 to 1.00 in the shapes of the 0.5B- and 1.5B-parameter
    /// models; it is not slower in any shape measured.
    #[default]
    FirstHead,
}

/// When the items of an attention that prefetch request their value rows
/// (see [`DecodeAttentionArgs::value_prefetch`]). Further placements may be
/// added in minor releases.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum AttentionValuePrefetch {
    /// While the scores are computed:
    /// [`DECODE_ATTENTION_VALUES_WITH_SCORES`], as in et-llm 0.8.
    WithScores,
    /// While the output accumulates:
    /// [`DECODE_ATTENTION_VALUES_WITH_OUTPUT`]. On aifoundry3, in the
    /// `decode` example with the scope `FirstHead` and a lead of 512
    /// bytes, it takes 0.81 of the cycles of `WithScores` in the 32:8,
    /// `head_dim` 128 shape of Llama 3.1 8B at 4000 positions with f16
    /// caches and 0.90 with f32 caches (0.87 at a lead of 1 KB), 0.94 to
    /// 1.00 in the shapes of the 0.5B- and 1.5B-parameter models at 1000
    /// positions, and 1.01 to 1.02 at 32 to 100 positions.
    #[default]
    WithOutput,
}

impl AttentionValuePrefetch {
    /// The `value_prefetch` code of [`DecodeAttentionArgs`].
    pub const fn code(self) -> u32 {
        match self {
            Self::WithScores => DECODE_ATTENTION_VALUES_WITH_SCORES,
            Self::WithOutput => DECODE_ATTENTION_VALUES_WITH_OUTPUT,
        }
    }
}

impl AttentionPrefetchScope {
    /// The `prefetch_scope` code of [`DecodeAttentionArgs`].
    pub const fn code(self) -> u32 {
        match self {
            Self::EveryHead => DECODE_ATTENTION_PREFETCH_EVERY_HEAD,
            Self::FirstHead => DECODE_ATTENTION_PREFETCH_FIRST_HEAD,
        }
    }
}

/// Cycles that an attention spends on a block of a chunk, in units of those
/// that it spends on combining a chunk, as [`decode_attention_chunk_blocks`]
/// assumes.
const ATTENTION_COMBINING_DIVISOR: u32 = 12;

/// Blocks of [`DECODE_BLOCK`] positions in each chunk of an attention of
/// `query_heads` query and `kv_heads` key/value heads over `positions`
/// positions on `n_shires` shires, or zero for no split: the greater of the
/// fewest blocks for which no worker receives a second item and
/// `sqrt(blocks / 12)`, rounded to the nearest integer. A shire holds
/// [`decode_attention_pairs_per_shire`] pairs of a key/value head and a
/// chunk at a time (see [`decode_attention_worker`](crate::abi::decode_attention_worker)), so a head may have up
/// to `n_shires` times that, divided by `kv_heads`, chunks.
///
/// An item reads `2 head_dim` lines of keys and values per block, and the
/// worker that combines an output line reads three lines per chunk (flag,
/// statistics and output line), so with chunks of one block combining
/// reads no more lines than computing while a head has at most
/// `2 head_dim / 3` chunks.
///
/// The square root follows from a cost of `a` cycles per block of a chunk and
/// `c` per chunk combined, `a b + c blocks / b` for chunks of `b` blocks, which
/// is least at `b = sqrt(blocks c / a)`. Fits to cycle counts of aifoundry3
/// (32 shires, chunks of 1 to 4 blocks and no split) give `c / a` between 0.06
/// and 0.08 for the 14:2, 12:2 and 8:2 shapes with `head_dim` 64 to 128, and
/// 0.24 for the 32:8 shape with `head_dim` 128.
///
/// `query_heads` must be a nonzero multiple of `kv_heads`.
pub fn decode_attention_chunk_blocks(
    query_heads: u32,
    kv_heads: u32,
    positions: u32,
    n_shires: u32,
) -> u32 {
    let blocks = positions.div_ceil(DECODE_BLOCK);
    let group = query_heads / kv_heads.max(1);
    let pairs = n_shires.saturating_mul(decode_attention_pairs_per_shire(group.max(1)));
    let chunks = (pairs / kv_heads.max(1)).max(1);
    // round(sqrt(blocks / d)) = floor((floor(sqrt(4 blocks / d)) + 1) / 2).
    let balanced_blocks = (4 * blocks / ATTENTION_COMBINING_DIVISOR)
        .isqrt()
        .div_ceil(2);
    let chunk_blocks = blocks.div_ceil(chunks).max(balanced_blocks);
    if chunk_blocks >= blocks {
        0
    } else {
        chunk_blocks
    }
}

/// `args` (from [`decode_attention_args`]) with the positions divided into
/// chunks of `chunk_blocks` blocks of [`DECODE_BLOCK`] positions, the
/// partial results being combined through the workspace under `epoch` (see
/// [`DecodeAttentionArgs`]). A division into one chunk, including
/// `chunk_blocks = 0`, leaves the arguments unsplit.
///
/// # Errors
/// [`Error::Limit`] when `args.operator` is not
/// [`DECODE_OPERATOR_ATTENTION`], or the positions form more than one chunk
/// and `epoch` is zero.
pub fn split_decode_attention_args(
    args: DecodeAttentionArgs,
    chunk_blocks: u32,
    epoch: u32,
) -> Result<DecodeAttentionArgs> {
    if args.operator != DECODE_OPERATOR_ATTENTION {
        return Err(limit(format!(
            "operator {} is not an attention",
            args.operator
        )));
    }
    if decode_attention_chunks(args.positions, chunk_blocks) <= 1 {
        return Ok(DecodeAttentionArgs {
            chunk_blocks: 0,
            epoch: 0,
            ..args
        });
    }
    if epoch == 0 {
        return Err(limit("a split attention requires a nonzero epoch".into()));
    }
    Ok(DecodeAttentionArgs {
        chunk_blocks,
        epoch,
        ..args
    })
}

/// Device buffers of [`DECODE_OPERATOR_ATTENTION_BATCH`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionBatchBuffers {
    /// Rotated queries, [`HeadShape::query_elements`] f32 for each token.
    pub query: TokenVectors,
    /// This layer's key cache, which holds the keys of the whole batch.
    pub key_cache: u64,
    /// This layer's value cache, which holds the values of the whole batch.
    pub value_cache: u64,
    /// Outputs, [`HeadShape::query_elements`] f32 for each token.
    pub output: TokenVectors,
    /// Workspace of at least [`attention_batch_workspace_bytes`] bytes. As
    /// for [`DecodeAttentionBuffers::workspace`], it may be reused by
    /// launches that do not run concurrently, and is to be evicted once
    /// before its first use. It must not be shared with
    /// [`DecodeLauncher::attention`] or with another head dimension.
    pub workspace: DeviceRegion,
    /// The positions attended to by the first token, as
    /// [`DecodeAttentionBuffers::selection`]; the selections of the later
    /// tokens follow, each of [`selection_bytes`] bytes.
    pub selection: Option<PositionSelection>,
}

impl AttentionBatchBuffers {
    /// The buffers of the tokens from `token` onwards, with caches of `shape`.
    pub const fn from_token(self, shape: &HeadShape, token: u32) -> Self {
        Self {
            query: self.query.from_token(token),
            output: self.output.from_token(token),
            selection: match self.selection {
                Some(selection) => Some(PositionSelection {
                    masks: selection.masks
                        + token as u64 * selection_bytes(shape.context, selection.block_length),
                    ..selection
                }),
                None => None,
            },
            ..self
        }
    }
}

/// Greatest number of tokens, at most [`MATMUL_MAX_TOKENS`], of an attention
/// over a batch whose last token attends to `last_positions` positions, with a
/// workspace of `workspace_bytes`; zero if it does not hold those of one token.
pub fn attention_batch_tokens(shape: &HeadShape, last_positions: u32, workspace_bytes: u64) -> u32 {
    let bytes = |tokens| {
        attention_batch_workspace_bytes(shape.query_heads, shape.head_dim, last_positions, tokens)
    };
    let token_bytes = (bytes(1) - bytes(0)).max(1);
    (workspace_bytes.saturating_sub(bytes(0)) / token_bytes).min(u64::from(MATMUL_MAX_TOKENS))
        as u32
}

/// Arguments of [`DECODE_OPERATOR_ATTENTION_BATCH`] for `tokens` tokens, the
/// first over cache positions `0 .. first_positions` and each later one over
/// one more, with scores scaled by `scale`. The positions form one chunk; see
/// [`split_attention_batch_args`].
///
/// # Errors
/// As [`decode_attention_args`], for the positions of the last token and the
/// buffers of every token; [`Error::Limit`] when `tokens` is outside
/// `1..=`[`MATMUL_MAX_TOKENS`] or the vectors of the tokens overlap.
pub fn attention_batch_args(
    n_shires: u32,
    shape: &HeadShape,
    first_positions: u32,
    scale: f32,
    buffers: &AttentionBatchBuffers,
    tokens: u32,
) -> Result<AttentionBatchArgs> {
    check_shires(n_shires)?;
    shape.validate()?;
    if tokens == 0 || tokens > MATMUL_MAX_TOKENS {
        return Err(limit(format!(
            "tokens ({tokens}) must be from 1 to {MATMUL_MAX_TOKENS}"
        )));
    }
    let last_positions = first_positions.saturating_add(tokens - 1);
    if first_positions == 0 || last_positions > shape.context {
        return Err(limit(format!(
            "positions {first_positions}..={last_positions} of the tokens must be in 1..={}",
            shape.context
        )));
    }
    let scale_log2_bits = attention_scale_bits(scale)?;
    let required =
        attention_batch_workspace_bytes(shape.query_heads, shape.head_dim, last_positions, tokens);
    if buffers.workspace.size < required {
        return Err(limit(format!(
            "workspace of {} bytes is smaller than the {required} bytes required by {tokens} \
             tokens",
            buffers.workspace.size
        )));
    }
    let extents = [
        buffers
            .query
            .extent("query", tokens, shape.query_elements())?,
        Extent::new("key_cache", buffers.key_cache, shape.cache_bytes()).check()?,
        Extent::new("value_cache", buffers.value_cache, shape.cache_bytes()).check()?,
        buffers
            .output
            .extent("output", tokens, shape.query_elements())?,
        Extent::new("workspace", buffers.workspace.addr, required).check()?,
    ];
    check_pairwise_disjoint(&extents)?;
    let (selection, selection_block_length, selection_stride) =
        check_selection(shape, buffers.selection, tokens, &extents)?;
    Ok(AttentionBatchArgs {
        operator: DECODE_OPERATOR_ATTENTION_BATCH,
        n_shires,
        query: buffers.query.address,
        key_cache: buffers.key_cache,
        value_cache: buffers.value_cache,
        output: buffers.output.address,
        workspace: buffers.workspace.addr,
        selection,
        query_heads: shape.query_heads,
        kv_heads: shape.kv_heads,
        head_dim: shape.head_dim,
        first_positions,
        context: shape.context,
        tokens,
        scale_log2_bits,
        chunk_blocks: 0,
        epoch: 0,
        prefetch_lead_bytes: 0,
        cache_format: shape.cache_format.code(),
        prefetch_scope: DECODE_ATTENTION_PREFETCH_EVERY_HEAD,
        value_prefetch: DECODE_ATTENTION_VALUES_WITH_SCORES,
        selection_block_length,
        query_stride: buffers.query.stride_bytes,
        output_stride: buffers.output.stride_bytes,
        selection_stride,
        reserved: 0,
    })
}

/// Fewest blocks of a chunk that [`attention_batch_chunk_blocks`] gives.
const ATTENTION_BATCH_LEAST_CHUNK_BLOCKS: u32 = 4;

/// Most items per worker into which [`attention_batch_chunk_blocks`] divides
/// an attention; on 32 shires they are [`ATTENTION_BATCH_RECORDS`] items.
const ATTENTION_BATCH_MOST_WORKER_ITEMS: u64 = 4;

/// Blocks of [`DECODE_BLOCK`] positions in each chunk of an attention of
/// `query_heads` query heads over a batch of `tokens` tokens, the last of
/// which attends to `last_positions` positions, on `n_shires` shires, or zero
/// for no split. The positions are divided into the most chunks of at least 4
/// blocks for which a worker receives at most 4 items and the workspace holds
/// the records of every chunk.
///
/// The division is worthwhile even where the tokens and query heads occupy
/// every worker, since the keys and values of a short chunk remain in the
/// caches for the later tokens. On aifoundry3 (32 shires) it takes 0.62 to
/// 1.10 of the cycles of a division that gives no worker a second item, for 32
/// and 128 tokens over 544 to 2048 positions with 8, 14 and 16 query heads,
/// and fewer in 8 of those 12 cases.
pub fn attention_batch_chunk_blocks(
    query_heads: u32,
    last_positions: u32,
    tokens: u32,
    n_shires: u32,
) -> u32 {
    let blocks = last_positions.div_ceil(DECODE_BLOCK);
    let workers = u64::from(n_shires) * u64::from(MINIONS_PER_SHIRE);
    let attentions = (u64::from(query_heads) * u64::from(tokens)).max(1);
    let chunks = (workers * ATTENTION_BATCH_MOST_WORKER_ITEMS / attentions)
        .min(u64::from(ATTENTION_BATCH_RECORDS) / attentions)
        .min(u64::from(blocks / ATTENTION_BATCH_LEAST_CHUNK_BLOCKS))
        .max(1) as u32;
    if chunks == 1 {
        0
    } else {
        blocks.div_ceil(chunks)
    }
}

/// `args` (from [`attention_batch_args`]) with the positions divided into
/// chunks of `chunk_blocks` blocks of [`DECODE_BLOCK`] positions, or of the
/// fewest blocks above that for which the workspace holds the records of
/// every chunk; as [`split_decode_attention_args`].
///
/// # Errors
/// [`Error::Limit`] when `args.operator` is not
/// [`DECODE_OPERATOR_ATTENTION_BATCH`], or the positions form more than one
/// chunk and `epoch` is zero.
pub fn split_attention_batch_args(
    args: AttentionBatchArgs,
    chunk_blocks: u32,
    epoch: u32,
) -> Result<AttentionBatchArgs> {
    if args.operator != DECODE_OPERATOR_ATTENTION_BATCH {
        return Err(limit(format!(
            "operator {} is not an attention over a batch",
            args.operator
        )));
    }
    let last_positions = args.first_positions + args.tokens - 1;
    let most_chunks = (u64::from(ATTENTION_BATCH_RECORDS)
        / (u64::from(args.query_heads) * u64::from(args.tokens)))
    .max(1) as u32;
    let chunk_blocks = if chunk_blocks == 0 {
        0
    } else {
        chunk_blocks.max(last_positions.div_ceil(DECODE_BLOCK).div_ceil(most_chunks))
    };
    if decode_attention_chunks(last_positions, chunk_blocks) <= 1 {
        return Ok(AttentionBatchArgs {
            chunk_blocks: 0,
            epoch: 0,
            ..args
        });
    }
    if epoch == 0 {
        return Err(limit("a split attention requires a nonzero epoch".into()));
    }
    Ok(AttentionBatchArgs {
        chunk_blocks,
        epoch,
        ..args
    })
}

/// Arguments of [`DECODE_OPERATOR_EVICT`] over `bytes` bytes at `address`.
///
/// # Errors
/// [`Error::Limit`] when `n_shires` is outside `1..=63` or the region is
/// zero, unaligned or overflows.
pub fn evict_args(n_shires: u32, address: u64, bytes: u64) -> Result<EvictArgs> {
    check_shires(n_shires)?;
    Extent::new("region", address, bytes).check()?;
    Ok(EvictArgs {
        operator: DECODE_OPERATOR_EVICT,
        n_shires,
        address,
        bytes,
    })
}

/// Checks that a launch on `n_shires` shires may use the device-wide
/// barrier ([`BARRIER_MAX_SHIRES`]).
fn check_barrier_shires(n_shires: u32) -> Result<()> {
    check_shires(n_shires)?;
    if n_shires > BARRIER_MAX_SHIRES {
        return Err(limit(format!(
            "n_shires ({n_shires}) exceeds the {BARRIER_MAX_SHIRES} shires of a barrier"
        )));
    }
    Ok(())
}

/// Arguments of [`DECODE_OPERATOR_BARRIER_PROBE`]: `barriers` timed
/// barriers in a launch with epoch `epoch`, the records of the
/// `32 n_shires` workers at `record`, and the exchange lines at `exchange`
/// if given.
///
/// # Errors
/// [`Error::Limit`] when `n_shires` is outside `1..=`[`BARRIER_MAX_SHIRES`],
/// `barriers` is zero or not below [`PROGRAM_MAX_PHASES`], `epoch` is zero,
/// a buffer is zero, unaligned or overflows, or the buffers overlap.
pub fn barrier_probe_args(
    n_shires: u32,
    barriers: u32,
    epoch: u32,
    record: u64,
    exchange: Option<u64>,
) -> Result<BarrierProbeArgs> {
    check_barrier_shires(n_shires)?;
    if barriers == 0 || barriers >= PROGRAM_MAX_PHASES {
        return Err(limit(format!(
            "barriers ({barriers}) must be in 1..{PROGRAM_MAX_PHASES}"
        )));
    }
    if epoch == 0 {
        return Err(limit("the epoch must be nonzero".to_owned()));
    }
    let workers = u64::from(n_shires * MINIONS_PER_SHIRE);
    let records = Extent::new("record", record, workers * BARRIER_PROBE_RECORD_BYTES).check()?;
    if let Some(exchange) = exchange {
        let lines =
            Extent::new("exchange", exchange, workers * BARRIER_PROBE_EXCHANGE_BYTES).check()?;
        lines.check_disjoint(records)?;
    }
    Ok(BarrierProbeArgs {
        operator: DECODE_OPERATOR_BARRIER_PROBE,
        n_shires,
        barriers,
        epoch,
        record,
        exchange: exchange.unwrap_or(0),
    })
}

/// Byte offset of the launch epoch within the arguments of a phase of
/// operator `operator`, or `None` for an operator without one.
const fn phase_epoch_offset(operator: u32) -> Option<usize> {
    match operator {
        DECODE_OPERATOR_MATVEC_F16
        | DECODE_OPERATOR_MATVEC_Q8_0
        | DECODE_OPERATOR_MATVEC_Q4_K
        | DECODE_OPERATOR_MATVEC_Q6_K => Some(offset_of!(MatvecArgs, epoch)),
        DECODE_OPERATOR_ROUTED_MATVEC => {
            Some(offset_of!(RoutedMatvecArgs, product) + offset_of!(MatvecArgs, epoch))
        }
        DECODE_OPERATOR_ATTENTION => Some(offset_of!(DecodeAttentionArgs, epoch)),
        DECODE_OPERATOR_ATTENTION_BATCH => Some(offset_of!(AttentionBatchArgs, epoch)),
        _ => None,
    }
}

/// Byte offset of the [`MatvecArgs`] within the arguments of a phase of
/// operator `operator`, or `None` for an operator that is not a matrix-vector
/// product.
const fn phase_product_offset(operator: u32) -> Option<usize> {
    match operator {
        DECODE_OPERATOR_MATVEC_F16
        | DECODE_OPERATOR_MATVEC_Q8_0
        | DECODE_OPERATOR_MATVEC_Q4_K
        | DECODE_OPERATOR_MATVEC_Q6_K => Some(0),
        DECODE_OPERATOR_ROUTED_MATVEC => Some(offset_of!(RoutedMatvecArgs, product)),
        _ => None,
    }
}

/// The u32 at byte `offset` of the arguments `phase`.
fn phase_word(phase: &[u8; PROGRAM_PHASE_BYTES], offset: usize) -> u32 {
    u32::from_ne_bytes(core::array::from_fn(|byte| phase[offset + byte]))
}

/// Replaces the epoch of `phase` by a fresh one ([`next_launch_epoch`]), or, if
/// the phase awaits the line flags of the phase before it, by `preceding`, the
/// epoch of that phase. A zero epoch, that of an unsplit phase, is kept.
/// Returns the epoch.
fn refresh_phase_epoch(phase: &mut [u8; PROGRAM_PHASE_BYTES], preceding: u32) -> u32 {
    let operator = phase_word(phase, offset_of!(DecodeHeader, operator));
    let Some(offset) = phase_epoch_offset(operator) else {
        return 0;
    };
    if phase_word(phase, offset) == 0 {
        return 0;
    }
    let awaits = phase_product_offset(operator).is_some_and(|product| {
        let links = phase_word(phase, product + offset_of!(MatvecArgs, links));
        links & MATVEC_AWAITS_LINE_FLAGS != 0
    });
    let epoch = if awaits {
        preceding
    } else {
        next_launch_epoch()
    };
    phase[offset..offset + 4].copy_from_slice(&epoch.to_ne_bytes());
    epoch
}

/// The arguments of one launch of a program: `header` followed by the phase
/// table, every split phase under a fresh epoch but for a product that awaits
/// the line flags of another, whose epoch it shares. The flags that a launch
/// raises remain in the workspaces, so a second launch under the same epochs
/// would accept the partial results of the first as its own.
fn program_args(header: &ProgramArgs, phases: &[[u8; PROGRAM_PHASE_BYTES]]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(program_args_bytes(phases.len() as u32));
    bytes.extend_from_slice(header.as_bytes());
    bytes.resize(PROGRAM_TABLE_OFFSET, 0);
    let mut epoch = 0;
    for phase in phases {
        let mut phase = *phase;
        epoch = refresh_phase_epoch(&mut phase, epoch);
        bytes.extend_from_slice(&phase);
    }
    bytes
}

// ---------------------------------------------------------------------------
// Launch profile
// ---------------------------------------------------------------------------

/// The operators of the `decode-rs` image, for the accounting of device
/// cycles. Further operators may be added in minor releases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeOperator {
    ConvertF16,
    MatvecF16,
    RmsNorm,
    RopeAppend,
    Swiglu,
    Attention,
    Evict,
    StreamProbe,
    BarrierProbe,
    Program,
    MatvecQ8_0,
    #[allow(non_camel_case_types)]
    MatvecQ4_K,
    #[allow(non_camel_case_types)]
    MatvecQ6_K,
    ShortConvolution,
    DeltaRule,
    Gate,
    Route,
    RoutedMatvec,
    ScaledSwiglu,
    StreamNorm,
    ScaledSilu,
    StreamSum,
    NgramGate,
    NgramInject,
    /// [`DECODE_OPERATOR_INDEX_APPEND`].
    IndexAppend,
    /// [`DECODE_OPERATOR_BLOCK_SCORES`].
    BlockScores,
    /// [`DECODE_OPERATOR_BLOCK_SELECT`].
    BlockSelect,
    /// [`DECODE_OPERATOR_MATMUL`].
    Matmul,
    /// [`DECODE_OPERATOR_ROUTED_MATMUL`].
    RoutedMatmul,
    /// [`DECODE_OPERATOR_ATTENTION_BATCH`].
    AttentionBatch,
}

impl DecodeOperator {
    /// Every operator, in the order of its code.
    pub const ALL: &'static [DecodeOperator] = &[
        DecodeOperator::ConvertF16,
        DecodeOperator::MatvecF16,
        DecodeOperator::RmsNorm,
        DecodeOperator::RopeAppend,
        DecodeOperator::Swiglu,
        DecodeOperator::Attention,
        DecodeOperator::Evict,
        DecodeOperator::StreamProbe,
        DecodeOperator::BarrierProbe,
        DecodeOperator::Program,
        DecodeOperator::MatvecQ8_0,
        DecodeOperator::MatvecQ4_K,
        DecodeOperator::MatvecQ6_K,
        DecodeOperator::ShortConvolution,
        DecodeOperator::DeltaRule,
        DecodeOperator::Gate,
        DecodeOperator::Route,
        DecodeOperator::RoutedMatvec,
        DecodeOperator::ScaledSwiglu,
        DecodeOperator::StreamNorm,
        DecodeOperator::ScaledSilu,
        DecodeOperator::StreamSum,
        DecodeOperator::NgramGate,
        DecodeOperator::NgramInject,
        DecodeOperator::IndexAppend,
        DecodeOperator::BlockScores,
        DecodeOperator::BlockSelect,
        DecodeOperator::Matmul,
        DecodeOperator::RoutedMatmul,
        DecodeOperator::AttentionBatch,
    ];

    /// The `DECODE_OPERATOR_*` code of the operator.
    pub const fn code(self) -> u32 {
        match self {
            DecodeOperator::ConvertF16 => DECODE_OPERATOR_CONVERT_F16,
            DecodeOperator::MatvecF16 => DECODE_OPERATOR_MATVEC_F16,
            DecodeOperator::RmsNorm => DECODE_OPERATOR_RMS_NORM,
            DecodeOperator::RopeAppend => DECODE_OPERATOR_ROPE_APPEND,
            DecodeOperator::Swiglu => DECODE_OPERATOR_SWIGLU,
            DecodeOperator::Attention => DECODE_OPERATOR_ATTENTION,
            DecodeOperator::Evict => DECODE_OPERATOR_EVICT,
            DecodeOperator::StreamProbe => DECODE_OPERATOR_STREAM_PROBE,
            DecodeOperator::BarrierProbe => DECODE_OPERATOR_BARRIER_PROBE,
            DecodeOperator::Program => DECODE_OPERATOR_PROGRAM,
            DecodeOperator::MatvecQ8_0 => DECODE_OPERATOR_MATVEC_Q8_0,
            DecodeOperator::MatvecQ4_K => DECODE_OPERATOR_MATVEC_Q4_K,
            DecodeOperator::MatvecQ6_K => DECODE_OPERATOR_MATVEC_Q6_K,
            DecodeOperator::ShortConvolution => DECODE_OPERATOR_SHORT_CONVOLUTION,
            DecodeOperator::DeltaRule => DECODE_OPERATOR_DELTA_RULE,
            DecodeOperator::Gate => DECODE_OPERATOR_GATE,
            DecodeOperator::Route => DECODE_OPERATOR_ROUTE,
            DecodeOperator::RoutedMatvec => DECODE_OPERATOR_ROUTED_MATVEC,
            DecodeOperator::ScaledSwiglu => DECODE_OPERATOR_SCALED_SWIGLU,
            DecodeOperator::StreamNorm => DECODE_OPERATOR_STREAM_NORM,
            DecodeOperator::ScaledSilu => DECODE_OPERATOR_SCALED_SILU,
            DecodeOperator::StreamSum => DECODE_OPERATOR_STREAM_SUM,
            DecodeOperator::NgramGate => DECODE_OPERATOR_NGRAM_GATE,
            DecodeOperator::NgramInject => DECODE_OPERATOR_NGRAM_INJECT,
            DecodeOperator::IndexAppend => DECODE_OPERATOR_INDEX_APPEND,
            DecodeOperator::BlockScores => DECODE_OPERATOR_BLOCK_SCORES,
            DecodeOperator::BlockSelect => DECODE_OPERATOR_BLOCK_SELECT,
            DecodeOperator::Matmul => DECODE_OPERATOR_MATMUL,
            DecodeOperator::RoutedMatmul => DECODE_OPERATOR_ROUTED_MATMUL,
            DecodeOperator::AttentionBatch => DECODE_OPERATOR_ATTENTION_BATCH,
        }
    }

    /// Name of the operator as the kernel image documents it.
    pub const fn name(self) -> &'static str {
        match self {
            DecodeOperator::ConvertF16 => "CONVERT_F16",
            DecodeOperator::MatvecF16 => "MATVEC_F16",
            DecodeOperator::RmsNorm => "RMS_NORM",
            DecodeOperator::RopeAppend => "ROPE_APPEND",
            DecodeOperator::Swiglu => "SWIGLU",
            DecodeOperator::Attention => "ATTENTION",
            DecodeOperator::Evict => "EVICT",
            DecodeOperator::StreamProbe => "STREAM_PROBE",
            DecodeOperator::BarrierProbe => "BARRIER_PROBE",
            DecodeOperator::Program => "PROGRAM",
            DecodeOperator::MatvecQ8_0 => "MATVEC_Q8_0",
            DecodeOperator::MatvecQ4_K => "MATVEC_Q4_K",
            DecodeOperator::MatvecQ6_K => "MATVEC_Q6_K",
            DecodeOperator::ShortConvolution => "SHORT_CONVOLUTION",
            DecodeOperator::DeltaRule => "DELTA_RULE",
            DecodeOperator::Gate => "GATE",
            DecodeOperator::Route => "ROUTE",
            DecodeOperator::RoutedMatvec => "ROUTED_MATVEC",
            DecodeOperator::ScaledSwiglu => "SCALED_SWIGLU",
            DecodeOperator::StreamNorm => "STREAM_NORM",
            DecodeOperator::ScaledSilu => "SCALED_SILU",
            DecodeOperator::StreamSum => "STREAM_SUM",
            DecodeOperator::NgramGate => "NGRAM_GATE",
            DecodeOperator::NgramInject => "NGRAM_INJECT",
            DecodeOperator::IndexAppend => "INDEX_APPEND",
            DecodeOperator::BlockScores => "BLOCK_SCORES",
            DecodeOperator::BlockSelect => "BLOCK_SELECT",
            DecodeOperator::Matmul => "MATMUL",
            DecodeOperator::RoutedMatmul => "ROUTED_MATMUL",
            DecodeOperator::AttentionBatch => "ATTENTION_BATCH",
        }
    }

    const fn index(self) -> usize {
        self as usize
    }
}

/// Number of operators, and length of the tables of a [`LaunchProfile`].
const OPERATOR_COUNT: usize = DecodeOperator::ALL.len();
const _: () = assert!(OPERATOR_COUNT == crate::abi::DECODE_OPERATORS as usize);

/// Launches and device execution cycles of one operator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OperatorTotal {
    /// Number of launches.
    pub launches: u64,
    /// Sum of the execution cycles ([`et_soc1::LaunchTiming::execute_dur`])
    /// reported by the device for each launch.
    pub cycles: u64,
}

/// Phases and device cycles of one operator within programs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PhaseTotal {
    /// Number of phases.
    pub phases: u64,
    /// Sum of the cycles of each phase, from its start on worker 0 to worker
    /// 0's exit from the barrier that follows it (see
    /// [`ProgramArgs`]).
    pub cycles: u64,
}

/// Launches and device execution cycles of each operator, and the phases
/// and cycles of each operator within programs; read through
/// [`total`](Self::total) and [`phase_total`](Self::phase_total).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaunchProfile {
    /// Totals of the launches of each operator, indexed as
    /// [`DecodeOperator::ALL`]; the launches of programs are those of
    /// [`DecodeOperator::Program`].
    totals: [OperatorTotal; OPERATOR_COUNT],
    /// Totals of the phases of programs, indexed as [`DecodeOperator::ALL`].
    phase_totals: [PhaseTotal; OPERATOR_COUNT],
}

impl LaunchProfile {
    /// Totals of the launches of `operator`.
    pub fn total(&self, operator: DecodeOperator) -> OperatorTotal {
        self.totals[operator.index()]
    }

    /// Totals of the phases of `operator` within programs.
    pub fn phase_total(&self, operator: DecodeOperator) -> PhaseTotal {
        self.phase_totals[operator.index()]
    }

    /// Phases of every operator within programs.
    pub fn phases(&self) -> u64 {
        self.phase_totals.iter().map(|total| total.phases).sum()
    }

    /// Launches of every operator.
    pub fn launches(&self) -> u64 {
        self.totals.iter().map(|total| total.launches).sum()
    }

    /// Execution cycles of every operator.
    pub fn cycles(&self) -> u64 {
        self.totals.iter().map(|total| total.cycles).sum()
    }

    /// Adds one launch of `operator` that executed for `cycles` cycles.
    pub fn record(&mut self, operator: DecodeOperator, cycles: u64) {
        let total = &mut self.totals[operator.index()];
        total.launches += 1;
        total.cycles += cycles;
    }
}

/// Adds the totals of another profile, as of the decoder of another range of
/// layers.
impl core::ops::AddAssign for LaunchProfile {
    fn add_assign(&mut self, other: Self) {
        for (total, added) in self.totals.iter_mut().zip(other.totals) {
            total.launches += added.launches;
            total.cycles += added.cycles;
        }
        for (total, added) in self.phase_totals.iter_mut().zip(other.phase_totals) {
            total.phases += added.phases;
            total.cycles += added.cycles;
        }
    }
}

// ---------------------------------------------------------------------------
// Launcher
// ---------------------------------------------------------------------------

/// A loaded `decode-rs` image and the shires on which its operators run.
///
/// Each method validates its arguments with the corresponding builder,
/// launches the operator on shires `0..n_shires` and waits for completion.
/// A nonzero kernel status (arguments rejected by the kernel, or an unknown
/// operator) is reported by the launch as an error.
///
/// The launcher allocates, once, a workspace of
/// [`matvec_split_workspace_capacity`] bytes for the partial sums of split
/// matrix-vector products, and one of [`rms_norm_workspace_bytes`] bytes for
/// the partial sums of cooperative RMS normalisations and of the gates of an
/// n-gram embedding, and evicts each once.
/// Launches through one launcher are sequential, so they share them.
///
/// The launcher adds the execution cycles of each successful launch to a
/// [`LaunchProfile`] ([`profile`](Self::profile)).
///
/// For programs ([`program`](Self::program)) it also allocates a program
/// record ([`PROGRAM_RECORD_BYTES`]) and a phase record of
/// [`PROGRAM_MAX_PHASES`] entries ([`program_phase_record_bytes`]), which it
/// evicts and zeroes once; the phase record is passed to programs only when
/// requested ([`set_phase_profile`](Self::set_phase_profile)).
pub struct DecodeLauncher<'a, Tr: Transport> {
    dev: &'a Device<Tr>,
    kernel: &'a LoadedKernel,
    n_shires: u32,
    matvec_workspace: DeviceRegion,
    matvec_split_policy: Cell<MatvecSplitPolicy>,
    /// Policies of particular shapes, `(rows, cols, policy)`, taking
    /// precedence over `matvec_split_policy`.
    matvec_split_overrides: RefCell<Vec<(u32, u32, MatvecSplitPolicy)>>,
    matvec_prefetch_lead_bytes: Cell<u32>,
    advance_prefetch_bytes: Cell<u32>,
    /// Whether few items of a matrix-vector product occupy every shire.
    spread_matvec_items: Cell<bool>,
    matvec_pool: Cell<MatvecPool>,
    /// Whether programs join independent matrix-vector products.
    joined_products: Cell<bool>,
    matmul_workspace: DeviceRegion,
    matmul_prefetch_lead_bytes: Cell<u32>,
    routed_direct_tokens: Cell<u32>,
    rms_norm_workspace: DeviceRegion,
    cooperative_rms_norm: Cell<bool>,
    attention_split_policy: Cell<AttentionSplitPolicy>,
    attention_prefetch_lead_bytes: Cell<u32>,
    attention_prefetch_scope: Cell<AttentionPrefetchScope>,
    attention_value_prefetch: Cell<AttentionValuePrefetch>,
    delta_rule_prefetch_lead_bytes: Cell<u32>,
    profile: Cell<LaunchProfile>,
    /// The program record, followed by the phase record.
    program_record: DeviceRegion,
    /// Whether programs add to the phase record.
    phase_profile: Cell<bool>,
    /// The largest phase count of the programs run with the phase record.
    phase_profile_phases: Cell<u32>,
}

impl<'a, Tr: Transport> DecodeLauncher<'a, Tr> {
    /// A launcher of `kernel` (the `decode-rs` image) on shires
    /// `0..n_shires` of `dev`.
    ///
    /// # Errors
    /// [`Error::Limit`] when `n_shires` is outside `1..=63` or shires
    /// `0..n_shires` are not all present; transport errors reading the
    /// topology; allocation errors for the workspaces and the program
    /// record; launch and transport errors evicting the workspaces and
    /// evicting and zeroing the record.
    pub fn new(dev: &'a Device<Tr>, kernel: &'a LoadedKernel, n_shires: u32) -> Result<Self> {
        check_shires(n_shires)?;
        // The kernel assigns work by physical shire index.
        let shire_mask = (1_u64 << n_shires) - 1;
        let available = dev.topology()?.shire_mask;
        if shire_mask & !available != 0 {
            return Err(limit(format!(
                "n_shires ({n_shires}) requires shires 0..{n_shires} (mask {shire_mask:#x}), \
                 but the device provides mask {available:#x}"
            )));
        }
        // A dirty line left at the addresses of a workspace by an earlier
        // process, in the cache of a shire, must not be written back over
        // the partial sums that the kernel publishes there, nor be read in
        // their place: each workspace is evicted once.
        let matvec_workspace = dev.alloc(matvec_split_workspace_capacity(n_shires))?;
        evict_region(dev, kernel, n_shires, matvec_workspace)?;
        let matmul_workspace = dev.alloc(matmul_split_workspace_capacity(n_shires))?;
        evict_region(dev, kernel, n_shires, matmul_workspace)?;
        let rms_norm_workspace = dev.alloc(rms_norm_workspace_bytes(n_shires))?;
        evict_region(dev, kernel, n_shires, rms_norm_workspace)?;
        // The record must read zero at its first use. Lines left at these
        // addresses by an earlier process are evicted first, so that none is
        // written back over the zeroes or read in their place.
        let program_record =
            dev.alloc(PROGRAM_RECORD_BYTES + program_phase_record_bytes(PROGRAM_MAX_PHASES))?;
        evict_region(dev, kernel, n_shires, program_record)?;
        dev.fill(program_record, 0)?;
        Ok(Self {
            dev,
            kernel,
            n_shires,
            matvec_workspace,
            matvec_split_policy: Cell::new(MatvecSplitPolicy::Auto),
            matvec_split_overrides: RefCell::new(Vec::new()),
            matvec_prefetch_lead_bytes: Cell::new(0),
            advance_prefetch_bytes: Cell::new(0),
            spread_matvec_items: Cell::new(false),
            matvec_pool: Cell::new(MatvecPool::NONE),
            joined_products: Cell::new(true),
            matmul_workspace,
            matmul_prefetch_lead_bytes: Cell::new(DEFAULT_MATMUL_PREFETCH_LEAD_BYTES),
            routed_direct_tokens: Cell::new(DEFAULT_ROUTED_DIRECT_TOKENS),
            rms_norm_workspace,
            cooperative_rms_norm: Cell::new(true),
            attention_split_policy: Cell::new(AttentionSplitPolicy::Auto),
            attention_prefetch_lead_bytes: Cell::new(DEFAULT_ATTENTION_PREFETCH_LEAD_BYTES),
            attention_prefetch_scope: Cell::new(AttentionPrefetchScope::default()),
            attention_value_prefetch: Cell::new(AttentionValuePrefetch::default()),
            delta_rule_prefetch_lead_bytes: Cell::new(DEFAULT_DELTA_RULE_PREFETCH_LEAD_BYTES),
            profile: Cell::new(LaunchProfile::default()),
            program_record,
            phase_profile: Cell::new(false),
            phase_profile_phases: Cell::new(0),
        })
    }

    /// The device on which the operators run.
    pub fn device(&self) -> &'a Device<Tr> {
        self.dev
    }

    /// The number of shires of each launch.
    pub fn n_shires(&self) -> u32 {
        self.n_shires
    }

    /// Launches and execution cycles of each operator, and the phases and
    /// cycles of each operator within programs, since the launcher was
    /// created or its profile was last cleared.
    ///
    /// # Errors
    /// Transport errors reading the program record from the device.
    pub fn profile(&self) -> Result<LaunchProfile> {
        let mut profile = self.profile.get();
        let words = self
            .dev
            .download_slice::<u64>(self.record_address(), PROGRAM_RECORD_BYTES as usize / 8)?;
        for &operator in DecodeOperator::ALL {
            let word = program_record_offset(operator.code()) as usize / 8;
            profile.phase_totals[operator.index()] = PhaseTotal {
                phases: words[word],
                cycles: words[word + 1],
            };
        }
        Ok(profile)
    }

    /// Clears the launch profile, the program record and the phase record.
    ///
    /// # Errors
    /// Transport errors zeroing the records.
    pub fn clear_profile(&self) -> Result<()> {
        self.profile.set(LaunchProfile::default());
        self.phase_profile_phases.set(0);
        self.dev.fill(self.program_record, 0)
    }

    /// Whether [`DecodeProgram::matvec`] and [`DecodeProgram::routed_matvec`]
    /// join products; true by default.
    pub fn joined_products(&self) -> bool {
        self.joined_products.get()
    }

    /// Sets whether [`DecodeProgram::matvec`] and
    /// [`DecodeProgram::routed_matvec`] join a product to the matrix-vector
    /// products immediately before it when none reads or writes what another
    /// writes, or when its addend is the output of the last of them, each line
    /// of which it then awaits. No barrier then separates them, and the items of
    /// each begin at the worker after the last item of the preceding one, so
    /// that a short product occupies workers that a product of fewer row
    /// groups than workers leaves idle. The results are unaffected. Products
    /// already appended to a program are not altered.
    pub fn set_joined_products(&self, joined: bool) {
        self.joined_products.set(joined);
    }

    /// Whether programs add the cycles of each phase to the phase record
    /// ([`phase_profile`](Self::phase_profile)); false by default.
    pub fn phase_profile_enabled(&self) -> bool {
        self.phase_profile.get()
    }

    /// Sets whether later programs add the cycles of each phase to the
    /// phase record. Worker 0 then also invalidates and writes back
    /// [`program_phase_record_bytes`]`(phases)` bytes per launch.
    pub fn set_phase_profile(&self, enabled: bool) {
        self.phase_profile.set(enabled);
    }

    /// The phases and cycles of each phase index of the programs run with
    /// the phase record since the launcher was created or its profile was
    /// last cleared, up to the largest phase count of those programs. Entry
    /// `p` totals phase `p` of every such program, so that it describes one
    /// operation when the programs are built alike (as the decoding steps of
    /// [`crate::decoder::Decoder`] are); programs of fewer phases contribute
    /// to the leading entries alone.
    ///
    /// # Errors
    /// Transport errors reading the phase record from the device.
    pub fn phase_profile(&self) -> Result<Vec<PhaseTotal>> {
        let phases = self.phase_profile_phases.get();
        if phases == 0 {
            return Ok(Vec::new());
        }
        let words = self.dev.download_slice::<u64>(
            self.phase_record_address(),
            program_phase_record_bytes(phases) as usize / 8,
        )?;
        Ok((0..phases)
            .map(|phase| {
                let word = program_phase_record_offset(phase) as usize / 8;
                PhaseTotal {
                    phases: words[word],
                    cycles: words[word + 1],
                }
            })
            .collect())
    }

    /// Device address of the program record.
    fn record_address(&self) -> u64 {
        self.program_record.addr
    }

    /// Device address of the phase record, which follows the program
    /// record.
    fn phase_record_address(&self) -> u64 {
        self.program_record.addr + PROGRAM_RECORD_BYTES
    }

    /// The column split of subsequent matrix-vector products whose shape
    /// has no override ([`set_matvec_split_override`](Self::set_matvec_split_override)).
    pub fn matvec_split_policy(&self) -> MatvecSplitPolicy {
        self.matvec_split_policy.get()
    }

    /// Sets the column split of subsequent matrix-vector products whose
    /// shape has no override.
    pub fn set_matvec_split_policy(&self, policy: MatvecSplitPolicy) {
        self.matvec_split_policy.set(policy);
    }

    /// Sets the column split of subsequent `rows x cols` matrix-vector
    /// products, in every format, in place of
    /// [`matvec_split_policy`](Self::matvec_split_policy); `None` removes
    /// the override. Programs take their splits when they are built.
    pub fn set_matvec_split_override(
        &self,
        rows: u32,
        cols: u32,
        policy: Option<MatvecSplitPolicy>,
    ) {
        let mut overrides = self.matvec_split_overrides.borrow_mut();
        overrides.retain(|&(r, c, _)| (r, c) != (rows, cols));
        if let Some(policy) = policy {
            overrides.push((rows, cols, policy));
        }
    }

    /// The overrides of [`set_matvec_split_override`](Self::set_matvec_split_override),
    /// as `(rows, cols, policy)` in the order set.
    pub fn matvec_split_overrides(&self) -> Vec<(u32, u32, MatvecSplitPolicy)> {
        self.matvec_split_overrides.borrow().clone()
    }

    /// The column split of subsequent `rows x cols` products: the override
    /// of the shape, if any, otherwise
    /// [`matvec_split_policy`](Self::matvec_split_policy).
    pub fn matvec_split_policy_of(&self, rows: u32, cols: u32) -> MatvecSplitPolicy {
        self.matvec_split_overrides
            .borrow()
            .iter()
            .find(|&&(r, c, _)| (r, c) == (rows, cols))
            .map_or(self.matvec_split_policy.get(), |&(_, _, policy)| policy)
    }

    /// The L2 prefetch lead of subsequent matrix-vector products, in bytes
    /// (see [`MatvecArgs::prefetch_lead_bytes`]); zero, the initial value,
    /// for none.
    pub fn matvec_prefetch_lead_bytes(&self) -> u32 {
        self.matvec_prefetch_lead_bytes.get()
    }

    /// Sets the L2 prefetch lead of subsequent matrix-vector products, in
    /// bytes; zero for none.
    pub fn set_matvec_prefetch_lead_bytes(&self, lead_bytes: u32) {
        self.matvec_prefetch_lead_bytes.set(lead_bytes);
    }

    /// Bytes of weights that each worker of a subsequent program requests into
    /// L2 in advance of a matrix-vector product, during the phases that
    /// precede it (see [`ProgramArgs::advance_prefetch_bytes`]); initially
    /// zero.
    pub fn advance_prefetch_bytes(&self) -> u32 {
        self.advance_prefetch_bytes.get()
    }

    /// Sets the bytes of weights that each worker of a subsequent program
    /// requests in advance of a matrix-vector product; zero for none. The L2
    /// cache of a shire holds the requests of its 32 workers together.
    pub fn set_advance_prefetch_bytes(&self, bytes: u32) {
        self.advance_prefetch_bytes.set(bytes);
    }

    /// Whether the items of subsequent matrix-vector products are dealt to one
    /// Minion of every shire before a second of any (see
    /// [`MATVEC_SPREADS_ITEMS`]); initially false.
    pub fn spread_matvec_items(&self) -> bool {
        self.spread_matvec_items.get()
    }

    /// Sets whether the items of subsequent matrix-vector products are dealt to
    /// one Minion of every shire before a second of any, rather than to every
    /// Minion of a shire before those of the next. The results are unaffected.
    pub fn set_spread_matvec_items(&self, spread: bool) {
        self.spread_matvec_items.set(spread);
    }

    /// The part of subsequent matrix-vector products that the workers claim;
    /// initially [`MatvecPool::NONE`].
    pub fn matvec_pool(&self) -> MatvecPool {
        self.matvec_pool.get()
    }

    /// Sets the part of subsequent matrix-vector products that the workers
    /// claim rather than are dealt, in those that admit it. The results
    /// depend on `pool`, through rounding, but not on the order of the claims.
    ///
    /// # Errors
    /// [`Error::Limit`] for a percentage above 90 or chunks other than 1, 3 or
    /// 7.
    pub fn set_matvec_pool(&self, pool: MatvecPool) -> Result<()> {
        if pool.percent > 90 || !matches!(pool.chunks, 1 | 3 | 7) {
            return Err(limit(format!(
                "a pool of {} % in {} chunks; at most 90 % in 1, 3 or 7 chunks",
                pool.percent, pool.chunks
            )));
        }
        self.matvec_pool.set(pool);
        Ok(())
    }

    /// `args`, a product with the workspace of this launcher at its disposal,
    /// with the pool of [`matvec_pool`](Self::matvec_pool) if it admits one.
    /// `reads` are the buffers that `args` does not describe.
    fn with_pool(&self, args: MatvecArgs, reads: &[Extent]) -> Result<MatvecArgs> {
        let pool = self.matvec_pool.get();
        let Some(format) = MatrixFormat::of_operator(args.operator) else {
            return Ok(args);
        };
        let columns = pool.chunk_columns(&args, format);
        if columns == 0 {
            return Ok(args);
        }
        let epoch = if args.epoch == 0 {
            next_launch_epoch()
        } else {
            args.epoch
        };
        let pooled = MatvecArgs {
            links: args.links | matvec_pool_links(pool.chunks, columns),
            epoch,
            workspace: self.matvec_workspace.addr,
            ..args
        };
        let (_, required) = product_items(&pooled);
        if required > self.matvec_workspace.size {
            return Ok(args);
        }
        let workspace = Extent::new("workspace", pooled.workspace, required).check()?;
        let product = ProgramProduct::of_matrix(args);
        // The weights of a routed product are among `reads`.
        for buffer in product
            .addend()
            .into_iter()
            .chain([product.output()])
            .chain([Extent::new("input", args.input, u64::from(args.cols) * 4)])
            .chain(reads.iter().copied())
        {
            workspace.check_disjoint(buffer)?;
        }
        Ok(pooled)
    }

    /// The links of a matrix-vector product that no other joins.
    fn matvec_links(&self) -> u32 {
        if self.spread_matvec_items.get() {
            MATVEC_SPREADS_ITEMS
        } else {
            0
        }
    }

    /// The L2 prefetch lead of the weights in subsequent matrix-matrix
    /// products, in bytes (see [`MatmulArgs::prefetch_lead_bytes`]);
    /// initially [`DEFAULT_MATMUL_PREFETCH_LEAD_BYTES`].
    pub fn matmul_prefetch_lead_bytes(&self) -> u32 {
        self.matmul_prefetch_lead_bytes.get()
    }

    /// Sets the L2 prefetch lead of the weights in subsequent matrix-matrix
    /// products, in bytes; zero for none.
    pub fn set_matmul_prefetch_lead_bytes(&self, lead_bytes: u32) {
        self.matmul_prefetch_lead_bytes.set(lead_bytes);
    }

    /// Greatest number of tokens naming a matrix for which subsequent routed
    /// matrix-matrix products evaluate it as matrix-vector products (see
    /// [`RoutedMatmulArgs::direct_tokens`]); initially
    /// [`DEFAULT_ROUTED_DIRECT_TOKENS`].
    pub fn routed_direct_tokens(&self) -> u32 {
        self.routed_direct_tokens.get()
    }

    /// Sets the greatest number of tokens naming a matrix for which subsequent
    /// routed matrix-matrix products evaluate it as matrix-vector products;
    /// zero for none.
    pub fn set_routed_direct_tokens(&self, tokens: u32) {
        self.routed_direct_tokens.set(tokens);
    }

    /// Columns of each split of a `rows x cols` product in `format` under
    /// its policy ([`matvec_split_policy_of`](Self::matvec_split_policy_of));
    /// `cols` when the product is unsplit.
    pub fn matvec_split_columns(&self, format: MatrixFormat, rows: u32, cols: u32) -> u32 {
        self.matvec_split_policy_of(rows, cols)
            .split(format, rows, cols, self.n_shires)
            .1
    }

    /// As [`matvec_split_columns`](Self::matvec_split_columns), for
    /// [`matmul`](Self::matmul); see [`MatvecSplitPolicy::matmul_split`].
    pub fn matmul_split_columns(&self, format: MatrixFormat, rows: u32, cols: u32) -> u32 {
        self.matvec_split_policy_of(rows, cols)
            .matmul_split(format, rows, cols, self.n_shires)
            .1
    }

    /// Row groups of a split `rows x cols` product computed whole under its
    /// policy: [`matvec_whole_groups`] under [`MatvecSplitPolicy::Auto`]
    /// and [`MatvecSplitPolicy::LastRound`], otherwise zero (every row
    /// group split).
    pub fn matvec_whole_groups(&self, rows: u32, cols: u32) -> u32 {
        self.matvec_split_policy_of(rows, cols)
            .split(MatrixFormat::F16, rows, cols, self.n_shires)
            .0
    }

    fn launch<A: DeviceArgs>(&self, operator: DecodeOperator, args: &A) -> Result<LaunchResult> {
        self.launch_bytes(operator, args.as_bytes().to_vec())
    }

    fn launch_bytes(&self, operator: DecodeOperator, args: Vec<u8>) -> Result<LaunchResult> {
        let options = LaunchOptions::new((1_u64 << self.n_shires) - 1).with_args(args);
        let result = self.dev.launch(self.kernel, &options)?;
        let mut profile = self.profile.get();
        profile.record(operator, result.timing.execute_dur);
        self.profile.set(profile);
        Ok(result)
    }

    /// The arguments of a matrix-vector product, split as
    /// [`matvec_whole_groups`](Self::matvec_whole_groups) and
    /// [`matvec_split_columns`](Self::matvec_split_columns) give, with a
    /// fresh epoch and the prefetch lead of
    /// [`matvec_prefetch_lead_bytes`](Self::matvec_prefetch_lead_bytes).
    fn split_product_args(
        &self,
        weights: DeviceMatrix,
        input: u64,
        addend: Option<u64>,
        output: u64,
        rows: u32,
        cols: u32,
    ) -> Result<MatvecArgs> {
        let args = MatvecArgs {
            prefetch_lead_bytes: self.matvec_prefetch_lead_bytes.get(),
            links: self.matvec_links(),
            ..matvec_args(self.n_shires, weights, input, addend, output, rows, cols)?
        };
        let split = MatvecSplit {
            whole_groups: self.matvec_whole_groups(rows, cols),
            columns: self.matvec_split_columns(weights.format, rows, cols),
            epoch: next_launch_epoch(),
            workspace: self.matvec_workspace,
        };
        let weights = Extent::new(
            "weights",
            weights.address,
            weights.format.matrix_bytes(rows, cols),
        );
        self.with_pool(split_matvec_args(args, split)?, &[weights])
    }

    /// The arguments of a matrix-matrix product, split as a matrix-vector
    /// product of its shape under the policy of
    /// [`matvec_split_policy_of`](Self::matvec_split_policy_of), or unsplit
    /// on more shires than a barrier serves.
    fn matmul_launch_args(
        &self,
        weights: DeviceMatrix,
        input: TokenVectors,
        addend: Option<TokenVectors>,
        output: TokenVectors,
        shape: (u32, u32),
        tokens: u32,
    ) -> Result<MatmulArgs> {
        let args = MatmulArgs {
            prefetch_lead_bytes: self.matmul_prefetch_lead_bytes.get(),
            ..matmul_args(self.n_shires, weights, input, addend, output, shape, tokens)?
        };
        if self.n_shires > BARRIER_MAX_SHIRES {
            return Ok(args);
        }
        let (rows, cols) = shape;
        split_matmul_args(
            args,
            self.matvec_whole_groups(rows, cols),
            self.matmul_split_columns(weights.format, rows, cols),
            self.matmul_workspace,
        )
    }

    /// The whole row groups and the columns of each split of the product by
    /// the composite of `slots` matrices of `weights`: those of the policy of
    /// a product of the composite's shape
    /// ([`matvec_split_policy_of`](Self::matvec_split_policy_of)), except
    /// that a sum of several matrices leaves no row group whole and has the
    /// widest splits, no wider than the policy's, that divide the columns of
    /// one matrix.
    ///
    /// # Errors
    /// As [`RoutedCombination::composite`].
    pub fn routed_matvec_split(
        &self,
        weights: &MatrixArray,
        slots: u32,
        combination: RoutedCombination,
    ) -> Result<(u32, u32)> {
        let MatrixShape { format, rows, cols } = combination.composite(weights, slots)?;
        let split =
            self.matvec_split_policy_of(rows, cols)
                .split(format, rows, cols, self.n_shires);
        Ok(routed_split(weights, slots, combination, split))
    }

    /// The arguments of a routed product, split as
    /// [`routed_matvec_split`](Self::routed_matvec_split) gives, with a fresh
    /// epoch and the launcher's prefetch lead.
    fn routed_product_args(
        &self,
        weights: &MatrixArray,
        slots: u32,
        combination: RoutedCombination,
        buffers: &RoutedMatvecBuffers,
    ) -> Result<RoutedMatvecArgs> {
        let (whole_groups, columns) = self.routed_matvec_split(weights, slots, combination)?;
        let split = MatvecSplit {
            whole_groups,
            columns,
            epoch: next_launch_epoch(),
            workspace: self.matvec_workspace,
        };
        let mut args =
            routed_matvec_args(self.n_shires, weights, slots, combination, buffers, split)?;
        args.product.prefetch_lead_bytes = self.matvec_prefetch_lead_bytes.get();
        args.product.links = self.matvec_links();
        let reads = [
            Extent::new("weights", weights.matrix.address, weights.bytes()),
            Extent::new("routing", buffers.routing, ROUTING_BYTES),
        ];
        args.product = self.with_pool(args.product, &reads)?;
        Ok(args)
    }

    /// The arguments of a routed product over a batch, with the launcher's
    /// workspace and prefetch lead of matrix-matrix products.
    fn routed_matmul_launch_args(
        &self,
        weights: &MatrixArray,
        slots: u32,
        combination: RoutedCombination,
        buffers: &RoutedMatmulBuffers,
        tokens: u32,
    ) -> Result<RoutedMatmulArgs> {
        let workspace = self.matmul_workspace;
        Ok(RoutedMatmulArgs {
            prefetch_lead_bytes: self.matmul_prefetch_lead_bytes.get(),
            direct_tokens: self.routed_direct_tokens.get(),
            ..routed_matmul_args(
                self.n_shires,
                weights,
                slots,
                combination,
                buffers,
                workspace,
                tokens,
            )?
        })
    }

    /// An empty program of operators on the launcher's shires.
    pub fn program(&self) -> DecodeProgram<'_, 'a, Tr> {
        DecodeProgram {
            launcher: self,
            phases: Vec::new(),
            operators: Vec::new(),
            matrices: Vec::new(),
            last_products: Vec::new(),
        }
    }

    /// Launches `program`, which must be one of this launcher's.
    fn run_program(&self, program: &DecodeProgram<'_, 'a, Tr>) -> Result<LaunchResult> {
        if program.phases.is_empty() {
            return Err(limit("a program without phases".to_owned()));
        }
        check_barrier_shires(self.n_shires)?;
        let phases = program.phases.len() as u32;
        let phase_profile = self.phase_profile.get();
        let header = ProgramArgs {
            operator: DECODE_OPERATOR_PROGRAM,
            n_shires: self.n_shires,
            phases,
            advance_prefetch_bytes: self.advance_prefetch_bytes.get(),
            record: self.record_address(),
            phase_record: if phase_profile {
                self.phase_record_address()
            } else {
                0
            },
        };
        let result = self.launch_bytes(
            DecodeOperator::Program,
            program_args(&header, &program.phases),
        )?;
        if phase_profile {
            self.phase_profile_phases
                .set(self.phase_profile_phases.get().max(phases));
        }
        Ok(result)
    }

    /// [`DECODE_OPERATOR_BARRIER_PROBE`] with a fresh epoch; see
    /// [`barrier_probe_args`]. Returns the launch result and the epoch, from
    /// which the exchanged values follow
    /// ([`barrier_probe_value`](crate::abi::barrier_probe_value)).
    ///
    /// # Errors
    /// As [`barrier_probe_args`]; launch and transport errors, including a
    /// barrier timeout.
    pub fn barrier_probe(
        &self,
        barriers: u32,
        record: u64,
        exchange: Option<u64>,
    ) -> Result<(LaunchResult, u32)> {
        let epoch = next_launch_epoch();
        let args = barrier_probe_args(self.n_shires, barriers, epoch, record, exchange)?;
        let result = self.launch(DecodeOperator::BarrierProbe, &args)?;
        Ok((result, epoch))
    }

    /// [`DECODE_OPERATOR_CONVERT_F16`]; see [`convert_f16_args`].
    ///
    /// # Errors
    /// As [`convert_f16_args`]; launch and transport errors.
    pub fn convert_f16(
        &self,
        input: u64,
        direct: u64,
        low: u64,
        high: u64,
        words: u32,
    ) -> Result<LaunchResult> {
        self.launch(
            DecodeOperator::ConvertF16,
            &convert_f16_args(self.n_shires, input, direct, low, high, words)?,
        )
    }

    /// The matrix-vector product of `weights`' format, split as
    /// [`matvec_split_columns`](Self::matvec_split_columns) gives; see
    /// [`matvec_args`] and [`split_matvec_args`].
    ///
    /// # Errors
    /// As [`matvec_args`] and [`split_matvec_args`]; [`Error::Limit`] when a
    /// split given by [`MatvecSplitPolicy::Columns`] needs more than the
    /// launcher's workspace; launch and transport errors, including a kernel
    /// timeout waiting for a partial sum.
    pub fn matvec(
        &self,
        weights: DeviceMatrix,
        input: u64,
        addend: Option<u64>,
        output: u64,
        rows: u32,
        cols: u32,
    ) -> Result<LaunchResult> {
        let args = self.split_product_args(weights, input, addend, output, rows, cols)?;
        self.launch(weights.format.operator(), &args)
    }

    /// [`DECODE_OPERATOR_MATMUL`]: the product of the `(rows, cols)` matrix
    /// `weights` with the vector of each of `tokens` tokens; see
    /// [`matmul_args`] and [`split_matmul_args`]. The product is split over
    /// its columns under the policy of the matrix-vector product of its
    /// shape ([`matvec_split_policy_of`](Self::matvec_split_policy_of)), as
    /// [`matmul_split_columns`](Self::matmul_split_columns) gives.
    ///
    /// # Errors
    /// As [`matmul_args`] and [`split_matmul_args`]; [`Error::Limit`] when a
    /// split given by [`MatvecSplitPolicy::Columns`] needs more than the
    /// launcher's workspace ([`matmul_split_workspace_capacity`]); launch and
    /// transport errors.
    pub fn matmul(
        &self,
        weights: DeviceMatrix,
        input: TokenVectors,
        addend: Option<TokenVectors>,
        output: TokenVectors,
        shape: (u32, u32),
        tokens: u32,
    ) -> Result<LaunchResult> {
        let args = self.matmul_launch_args(weights, input, addend, output, shape, tokens)?;
        self.launch(DecodeOperator::Matmul, &args)
    }

    /// [`matvec`](Self::matvec) of the f16 matrix at `weights`
    /// ([`DECODE_OPERATOR_MATVEC_F16`]).
    ///
    /// # Errors
    /// As [`matvec`](Self::matvec).
    pub fn matvec_f16(
        &self,
        weights: u64,
        input: u64,
        addend: Option<u64>,
        output: u64,
        rows: u32,
        cols: u32,
    ) -> Result<LaunchResult> {
        self.matvec(
            DeviceMatrix::f16(weights),
            input,
            addend,
            output,
            rows,
            cols,
        )
    }

    /// [`DECODE_OPERATOR_RMS_NORM`]; see [`rms_norm_args`].
    ///
    /// # Errors
    /// As [`rms_norm_args`]; launch and transport errors.
    pub fn rms_norm(
        &self,
        input: u64,
        weight: u64,
        output: u64,
        length: u32,
        epsilon: f32,
    ) -> Result<LaunchResult> {
        self.rms_norm_vectors(input, weight, output, length, 1, epsilon)
    }

    /// [`DECODE_OPERATOR_RMS_NORM`] of several vectors; see
    /// [`rms_norm_vectors_args`].
    ///
    /// # Errors
    /// As [`rms_norm_vectors_args`]; launch and transport errors.
    pub fn rms_norm_vectors(
        &self,
        input: u64,
        weight: u64,
        output: u64,
        length: u32,
        vectors: u32,
        epsilon: f32,
    ) -> Result<LaunchResult> {
        let args = rms_norm_vectors_args(
            self.n_shires,
            input,
            weight,
            output,
            length,
            vectors,
            epsilon,
        )?;
        self.launch(DecodeOperator::RmsNorm, &self.rms_norm_launch_args(args)?)
    }

    /// `operator` for `tokens` tokens in one launch.
    ///
    /// # Errors
    /// [`Error::Limit`] when `tokens` is outside `1..=`[`MATMUL_MAX_TOKENS`]
    /// or the arguments are invalid (see [`BatchOperator`]); launch and
    /// transport errors.
    pub fn batch(&self, operator: &BatchOperator, tokens: u32) -> Result<LaunchResult> {
        let args = self.batch_launch_args(operator, tokens)?;
        self.launch_bytes(operator.operator(), args.as_bytes().to_vec())
    }

    /// The arguments of `operator` for `tokens` tokens, with the workspace and
    /// the prefetch lead of the launcher.
    fn batch_launch_args(&self, operator: &BatchOperator, tokens: u32) -> Result<BatchArgs> {
        Ok(
            match operator.args(self.n_shires, self.rms_norm_workspace, tokens)? {
                BatchArgs::RmsNorm(args) => BatchArgs::RmsNorm(self.rms_norm_launch_args(args)?),
                BatchArgs::DeltaRule(args) => {
                    BatchArgs::DeltaRule(self.delta_rule_launch_args(args))
                }
                args => args,
            },
        )
    }

    /// Whether single vectors normalised out of place, by
    /// [`rms_norm`](Self::rms_norm) or in a program, are normalised
    /// cooperatively ([`cooperative_rms_norm_args`]); true unless changed by
    /// [`set_cooperative_rms_norm`](Self::set_cooperative_rms_norm).
    pub fn cooperative_rms_norm(&self) -> bool {
        self.cooperative_rms_norm.get()
    }

    /// Selects the cooperative normalisation of single vectors (see
    /// [`cooperative_rms_norm`](Self::cooperative_rms_norm)), or, with
    /// `false`, that in which each worker reads the whole input.
    pub fn set_cooperative_rms_norm(&self, cooperative: bool) {
        self.cooperative_rms_norm.set(cooperative);
    }

    /// `args` with the launcher's workspace when the cooperative
    /// normalisation is selected.
    fn rms_norm_launch_args(&self, args: RmsNormArgs) -> Result<RmsNormArgs> {
        if self.cooperative_rms_norm.get() {
            cooperative_rms_norm_args(args, self.rms_norm_workspace)
        } else {
            Ok(args)
        }
    }

    /// [`DECODE_OPERATOR_ROPE_APPEND`]; see [`rope_append_args`].
    ///
    /// # Errors
    /// As [`rope_append_args`]; launch and transport errors.
    pub fn rope_append(
        &self,
        shape: &HeadShape,
        style: RopeStyle,
        rotated_dimensions: u32,
        buffers: &RopeAppendBuffers,
        position: u32,
    ) -> Result<LaunchResult> {
        self.launch(
            DecodeOperator::RopeAppend,
            &rope_append_args(
                self.n_shires,
                shape,
                style,
                rotated_dimensions,
                buffers,
                position,
            )?,
        )
    }

    /// [`DECODE_OPERATOR_SWIGLU`] of one vector; see [`swiglu_args`].
    ///
    /// # Errors
    /// As [`swiglu_args`]; launch and transport errors.
    pub fn swiglu(&self, gate_up: u64, output: u64, length: u32) -> Result<LaunchResult> {
        self.swiglu_vectors(gate_up, output, length, 1)
    }

    /// [`DECODE_OPERATOR_SWIGLU`] of `vectors` vectors; see [`swiglu_args`].
    ///
    /// # Errors
    /// As [`swiglu_args`]; launch and transport errors.
    pub fn swiglu_vectors(
        &self,
        gate_up: u64,
        output: u64,
        length: u32,
        vectors: u32,
    ) -> Result<LaunchResult> {
        self.launch(
            DecodeOperator::Swiglu,
            &swiglu_args(self.n_shires, gate_up, output, length, vectors)?,
        )
    }

    /// [`DECODE_OPERATOR_ROUTE`]; see [`route_args`].
    ///
    /// # Errors
    /// As [`route_args`]; launch and transport errors.
    pub fn route(&self, shape: &RouterShape, logits: u64, routing: u64) -> Result<LaunchResult> {
        self.launch(
            DecodeOperator::Route,
            &route_args(self.n_shires, shape, logits, routing)?,
        )
    }

    /// [`DECODE_OPERATOR_ROUTED_MATVEC`], split as
    /// [`routed_matvec_split`](Self::routed_matvec_split) gives; see
    /// [`routed_matvec_args`].
    ///
    /// # Errors
    /// As [`routed_matvec_args`]; launch and transport errors, including the
    /// failure of an index beyond the array and a kernel timeout waiting for
    /// a partial sum.
    pub fn routed_matvec(
        &self,
        weights: &MatrixArray,
        slots: u32,
        combination: RoutedCombination,
        buffers: &RoutedMatvecBuffers,
    ) -> Result<LaunchResult> {
        let args = self.routed_product_args(weights, slots, combination, buffers)?;
        self.launch(DecodeOperator::RoutedMatvec, &args)
    }

    /// Greatest number of tokens of one [`routed_matmul`](Self::routed_matmul)
    /// with the workspace of this launcher; see [`routed_matmul_tokens`].
    pub fn routed_matmul_tokens(
        &self,
        weights: &MatrixArray,
        slots: u32,
        combination: RoutedCombination,
    ) -> u32 {
        let workspace_bytes = self.matmul_workspace.size;
        routed_matmul_tokens(self.n_shires, weights, slots, combination, workspace_bytes)
    }

    /// [`DECODE_OPERATOR_ROUTED_MATMUL`]: the product of
    /// [`routed_matvec`](Self::routed_matvec) for each of `tokens` tokens, at
    /// most [`routed_matmul_tokens`](Self::routed_matmul_tokens); see
    /// [`routed_matmul_args`].
    ///
    /// # Errors
    /// As [`routed_matmul_args`]; launch and transport errors, including the
    /// failure of a record with a repeated index or one beyond the array.
    pub fn routed_matmul(
        &self,
        weights: &MatrixArray,
        slots: u32,
        combination: RoutedCombination,
        buffers: &RoutedMatmulBuffers,
        tokens: u32,
    ) -> Result<LaunchResult> {
        let args = self.routed_matmul_launch_args(weights, slots, combination, buffers, tokens)?;
        self.launch(DecodeOperator::RoutedMatmul, &args)
    }

    /// [`DECODE_OPERATOR_SCALED_SWIGLU`]; see [`scaled_swiglu_args`].
    ///
    /// # Errors
    /// As [`scaled_swiglu_args`]; launch and transport errors.
    pub fn scaled_swiglu(
        &self,
        gate_up: u64,
        output: u64,
        scales: u64,
        length: u32,
        vectors: u32,
    ) -> Result<LaunchResult> {
        let args = scaled_swiglu_args(self.n_shires, gate_up, output, scales, length, vectors)?;
        self.launch(DecodeOperator::ScaledSwiglu, &args)
    }

    /// [`DECODE_OPERATOR_STREAM_NORM`], with the launcher's workspace;
    /// see [`stream_norm_args`].
    ///
    /// # Errors
    /// As [`stream_norm_args`]; launch and transport errors.
    pub fn stream_norm(
        &self,
        buffers: &StreamNormBuffers,
        length: u32,
        n_streams: u32,
        epsilon: f32,
    ) -> Result<LaunchResult> {
        let workspace = self.rms_norm_workspace;
        let args = stream_norm_args(
            self.n_shires,
            buffers,
            workspace,
            length,
            n_streams,
            epsilon,
        )?;
        self.launch(DecodeOperator::StreamNorm, &args)
    }

    /// [`DECODE_OPERATOR_SCALED_SILU`]; see [`scaled_silu_args`].
    ///
    /// # Errors
    /// As [`scaled_silu_args`]; launch and transport errors.
    pub fn scaled_silu(
        &self,
        input: u64,
        output: u64,
        length: u32,
        scale: f32,
    ) -> Result<LaunchResult> {
        let args = scaled_silu_args(self.n_shires, input, output, length, scale)?;
        self.launch(DecodeOperator::ScaledSilu, &args)
    }

    /// [`DECODE_OPERATOR_STREAM_SUM`]; see [`stream_sum_args`].
    ///
    /// # Errors
    /// As [`stream_sum_args`]; launch and transport errors.
    pub fn stream_sum(
        &self,
        streams: u64,
        gates: u64,
        output: u64,
        length: u32,
        n_streams: u32,
        scale: f32,
    ) -> Result<LaunchResult> {
        let args = stream_sum_args(
            self.n_shires,
            streams,
            gates,
            output,
            length,
            n_streams,
            scale,
        )?;
        self.launch(DecodeOperator::StreamSum, &args)
    }

    /// [`DECODE_OPERATOR_NGRAM_GATE`], with the launcher's workspace;
    /// see [`ngram_gate_args`].
    ///
    /// # Errors
    /// As [`ngram_gate_args`]; launch and transport errors.
    pub fn ngram_gate(
        &self,
        buffers: &NgramGateBuffers,
        length: u32,
        n_streams: u32,
        epsilon: f32,
    ) -> Result<LaunchResult> {
        let workspace = self.rms_norm_workspace;
        let args = ngram_gate_args(
            self.n_shires,
            buffers,
            workspace,
            length,
            n_streams,
            epsilon,
        )?;
        self.launch(DecodeOperator::NgramGate, &args)
    }

    /// [`DECODE_OPERATOR_NGRAM_INJECT`]; see [`ngram_inject_args`].
    ///
    /// # Errors
    /// As [`ngram_inject_args`]; launch and transport errors.
    pub fn ngram_inject(
        &self,
        buffers: &NgramInjectBuffers,
        length: u32,
        n_streams: u32,
        convolution: &NgramConvolution,
        position: u32,
    ) -> Result<LaunchResult> {
        let args = ngram_inject_args(
            self.n_shires,
            buffers,
            length,
            n_streams,
            convolution,
            position,
        )?;
        self.launch(DecodeOperator::NgramInject, &args)
    }

    /// [`DECODE_OPERATOR_INDEX_APPEND`]; see [`index_append_args`].
    ///
    /// # Errors
    /// As [`index_append_args`]; launch and transport errors.
    pub fn index_append(
        &self,
        shape: &IndexerShape,
        style: RopeStyle,
        rotated_dimensions: u32,
        buffers: &IndexAppendBuffers,
        epsilon: f32,
        position: u32,
    ) -> Result<LaunchResult> {
        let args = index_append_args(
            self.n_shires,
            shape,
            style,
            rotated_dimensions,
            buffers,
            epsilon,
            position,
        )?;
        self.launch(DecodeOperator::IndexAppend, &args)
    }

    /// [`DECODE_OPERATOR_BLOCK_SCORES`]; see [`block_scores_args`]. The block
    /// keys are prefetched with the
    /// [`attention_prefetch_lead_bytes`](Self::attention_prefetch_lead_bytes).
    ///
    /// # Errors
    /// As [`block_scores_args`]; launch and transport errors.
    pub fn block_scores(
        &self,
        shape: &IndexerShape,
        buffers: &BlockSelectBuffers,
        position: u32,
    ) -> Result<LaunchResult> {
        let args = block_scores_args(self.n_shires, shape, buffers, position)?;
        let args = self.block_scores_launch_args(args);
        self.launch(DecodeOperator::BlockScores, &args)
    }

    /// [`DECODE_OPERATOR_BLOCK_SELECT`]; see [`block_select_args`].
    ///
    /// # Errors
    /// As [`block_select_args`]; launch and transport errors.
    pub fn block_select(
        &self,
        shape: &IndexerShape,
        buffers: &BlockSelectBuffers,
        position: u32,
    ) -> Result<LaunchResult> {
        let args = block_select_args(self.n_shires, shape, buffers, position)?;
        self.launch(DecodeOperator::BlockSelect, &args)
    }

    /// `args` with the prefetch lead of the caches of an attention.
    fn block_scores_launch_args(&self, args: BlockScoresArgs) -> BlockScoresArgs {
        BlockScoresArgs {
            prefetch_lead_bytes: self.attention_prefetch_lead_bytes.get(),
            ..args
        }
    }

    /// [`DECODE_OPERATOR_SHORT_CONVOLUTION`]; see [`short_convolution_args`].
    ///
    /// # Errors
    /// As [`short_convolution_args`]; launch and transport errors.
    pub fn short_convolution(
        &self,
        shape: &ConvolutionShape,
        projections: u64,
        weights: u64,
        output: u64,
        position: u32,
    ) -> Result<LaunchResult> {
        let args =
            short_convolution_args(self.n_shires, shape, projections, weights, output, position)?;
        self.launch(DecodeOperator::ShortConvolution, &args)
    }

    /// [`DECODE_OPERATOR_DELTA_RULE`]; see [`delta_rule_args`]. The state is
    /// prefetched with the launcher's lead
    /// ([`delta_rule_prefetch_lead_bytes`](Self::delta_rule_prefetch_lead_bytes)).
    ///
    /// # Errors
    /// As [`delta_rule_args`]; launch and transport errors.
    pub fn delta_rule(
        &self,
        shape: &DeltaRuleShape,
        epsilon: f32,
        buffers: &DeltaRuleBuffers,
        position: u32,
    ) -> Result<LaunchResult> {
        let args = delta_rule_args(self.n_shires, shape, epsilon, buffers, position)?;
        self.launch(
            DecodeOperator::DeltaRule,
            &self.delta_rule_launch_args(args),
        )
    }

    /// [`DECODE_OPERATOR_GATE`]; see [`gate_args`].
    ///
    /// # Errors
    /// As [`gate_args`]; launch and transport errors.
    pub fn gate(
        &self,
        activation: GateActivation,
        norm: Option<GateNorm>,
        buffers: &GateBuffers,
        length: u32,
        vectors: u32,
    ) -> Result<LaunchResult> {
        let args = gate_args(self.n_shires, activation, norm, buffers, length, vectors)?;
        self.launch(DecodeOperator::Gate, &args)
    }

    /// The L2 prefetch lead of the state in subsequent delta rules, by
    /// [`delta_rule`](Self::delta_rule) or in a program, in bytes; initially
    /// [`DEFAULT_DELTA_RULE_PREFETCH_LEAD_BYTES`], zero for none.
    pub fn delta_rule_prefetch_lead_bytes(&self) -> u32 {
        self.delta_rule_prefetch_lead_bytes.get()
    }

    /// Sets the L2 prefetch lead of the state in subsequent delta rules, in
    /// bytes; zero for none.
    pub fn set_delta_rule_prefetch_lead_bytes(&self, lead_bytes: u32) {
        self.delta_rule_prefetch_lead_bytes.set(lead_bytes);
    }

    /// `args` with the launcher's prefetch lead.
    fn delta_rule_launch_args(&self, args: DeltaRuleArgs) -> DeltaRuleArgs {
        DeltaRuleArgs {
            prefetch_lead_bytes: self.delta_rule_prefetch_lead_bytes.get(),
            ..args
        }
    }

    /// [`DECODE_OPERATOR_ATTENTION`]; see [`decode_attention_args`]. The
    /// positions are divided as the
    /// [`attention_split_policy`](Self::attention_split_policy) directs.
    ///
    /// # Errors
    /// As [`decode_attention_args`]; launch and transport errors.
    pub fn attention(
        &self,
        shape: &HeadShape,
        positions: u32,
        scale: f32,
        buffers: &DecodeAttentionBuffers,
    ) -> Result<LaunchResult> {
        let args = decode_attention_args(self.n_shires, shape, positions, scale, buffers)?;
        self.launch(
            DecodeOperator::Attention,
            &self.attention_launch_args(args)?,
        )
    }

    /// The division of the positions of subsequent attentions, by
    /// [`attention`](Self::attention) or in a program;
    /// [`AttentionSplitPolicy::Auto`] unless changed by
    /// [`set_attention_split_policy`](Self::set_attention_split_policy).
    pub fn attention_split_policy(&self) -> AttentionSplitPolicy {
        self.attention_split_policy.get()
    }

    /// Sets the division of the positions of subsequent attentions.
    pub fn set_attention_split_policy(&self, policy: AttentionSplitPolicy) {
        self.attention_split_policy.set(policy);
    }

    /// The L2 prefetch lead of the caches in subsequent attentions, by
    /// [`attention`](Self::attention) or in a program, in bytes (see
    /// [`DecodeAttentionArgs::prefetch_lead_bytes`]); initially
    /// [`DEFAULT_ATTENTION_PREFETCH_LEAD_BYTES`], zero for none.
    pub fn attention_prefetch_lead_bytes(&self) -> u32 {
        self.attention_prefetch_lead_bytes.get()
    }

    /// Sets the L2 prefetch lead of the caches in subsequent attentions, in
    /// bytes; zero for none.
    pub fn set_attention_prefetch_lead_bytes(&self, lead_bytes: u32) {
        self.attention_prefetch_lead_bytes.set(lead_bytes);
    }

    /// Which items issue the L2 prefetch of the caches in subsequent
    /// attentions, by [`attention`](Self::attention) or in a program;
    /// [`AttentionPrefetchScope::FirstHead`] unless changed by
    /// [`set_attention_prefetch_scope`](Self::set_attention_prefetch_scope).
    pub fn attention_prefetch_scope(&self) -> AttentionPrefetchScope {
        self.attention_prefetch_scope.get()
    }

    /// Sets which items issue the L2 prefetch of the caches in subsequent
    /// attentions.
    pub fn set_attention_prefetch_scope(&self, scope: AttentionPrefetchScope) {
        self.attention_prefetch_scope.set(scope);
    }

    /// When the items that prefetch request their value rows in subsequent
    /// attentions, by [`attention`](Self::attention) or in a program;
    /// [`AttentionValuePrefetch::WithOutput`] unless changed by
    /// [`set_attention_value_prefetch`](Self::set_attention_value_prefetch).
    pub fn attention_value_prefetch(&self) -> AttentionValuePrefetch {
        self.attention_value_prefetch.get()
    }

    /// Sets when the items that prefetch request their value rows in
    /// subsequent attentions.
    pub fn set_attention_value_prefetch(&self, value_prefetch: AttentionValuePrefetch) {
        self.attention_value_prefetch.set(value_prefetch);
    }

    /// `args` divided as the policy directs, under a fresh epoch, with the
    /// launcher's prefetch lead, scope and value prefetch.
    fn attention_launch_args(&self, args: DecodeAttentionArgs) -> Result<DecodeAttentionArgs> {
        let args = DecodeAttentionArgs {
            prefetch_lead_bytes: self.attention_prefetch_lead_bytes.get(),
            prefetch_scope: self.attention_prefetch_scope.get().code(),
            value_prefetch: self.attention_value_prefetch.get().code(),
            ..args
        };
        let chunk_blocks = match self.attention_split_policy.get() {
            AttentionSplitPolicy::Auto => decode_attention_chunk_blocks(
                args.query_heads,
                args.kv_heads,
                args.positions,
                self.n_shires,
            ),
            AttentionSplitPolicy::Unsplit => 0,
            AttentionSplitPolicy::ChunkBlocks(chunk_blocks) => chunk_blocks,
        };
        split_decode_attention_args(args, chunk_blocks, next_launch_epoch())
    }

    /// As [`attention_launch_args`](Self::attention_launch_args), for a batch.
    fn attention_batch_launch_args(&self, args: AttentionBatchArgs) -> Result<AttentionBatchArgs> {
        let args = AttentionBatchArgs {
            prefetch_lead_bytes: self.attention_prefetch_lead_bytes.get(),
            prefetch_scope: self.attention_prefetch_scope.get().code(),
            value_prefetch: self.attention_value_prefetch.get().code(),
            ..args
        };
        let chunk_blocks = match self.attention_split_policy.get() {
            AttentionSplitPolicy::Auto => attention_batch_chunk_blocks(
                args.query_heads,
                args.first_positions + args.tokens - 1,
                args.tokens,
                self.n_shires,
            ),
            AttentionSplitPolicy::Unsplit => 0,
            AttentionSplitPolicy::ChunkBlocks(chunk_blocks) => chunk_blocks,
        };
        split_attention_batch_args(args, chunk_blocks, next_launch_epoch())
    }

    /// [`DECODE_OPERATOR_ATTENTION_BATCH`]: the attention of
    /// [`attention`](Self::attention) for each of `tokens` tokens, the first
    /// over `first_positions` positions and each later one over one more; see
    /// [`attention_batch_args`]. The split policy, the prefetch lead and its
    /// options are those of [`attention`](Self::attention).
    ///
    /// # Errors
    /// As [`attention_batch_args`]; launch and transport errors.
    pub fn attention_batch(
        &self,
        shape: &HeadShape,
        first_positions: u32,
        scale: f32,
        buffers: &AttentionBatchBuffers,
        tokens: u32,
    ) -> Result<LaunchResult> {
        let args = attention_batch_args(
            self.n_shires,
            shape,
            first_positions,
            scale,
            buffers,
            tokens,
        )?;
        self.launch(
            DecodeOperator::AttentionBatch,
            &self.attention_batch_launch_args(args)?,
        )
    }

    /// [`DECODE_OPERATOR_EVICT`]; see [`evict_args`]. Run once over every
    /// weight buffer after it is uploaded: the operators read weights
    /// without invalidating them.
    ///
    /// # Errors
    /// As [`evict_args`]; launch and transport errors.
    pub fn evict(&self, address: u64, bytes: u64) -> Result<LaunchResult> {
        self.launch(
            DecodeOperator::Evict,
            &evict_args(self.n_shires, address, bytes)?,
        )
    }

    /// Evicts `region`, a newly allocated workspace, without adding the
    /// launch to the profile.
    pub(crate) fn evict_workspace(&self, region: DeviceRegion) -> Result<()> {
        evict_region(self.dev, self.kernel, self.n_shires, region)
    }
}

/// Evicts `region` from the caches of shires `0..n_shires` and from L3, by a
/// launch of [`DECODE_OPERATOR_EVICT`] of `kernel`.
fn evict_region<Tr: Transport>(
    dev: &Device<Tr>,
    kernel: &LoadedKernel,
    n_shires: u32,
    region: DeviceRegion,
) -> Result<()> {
    let args = evict_args(n_shires, region.addr, region.size)?;
    dev.launch_spmd(kernel, (1_u64 << n_shires) - 1, &args)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Programs
// ---------------------------------------------------------------------------

/// A sequence of operators to be run as one launch of
/// [`DECODE_OPERATOR_PROGRAM`] on the shires of a [`DecodeLauncher`]
/// ([`DecodeLauncher::program`]).
///
/// Each method validates its arguments as the launcher method of the same
/// name does and appends the operator as a phase; [`run`](Self::run)
/// launches the program. Each run gives every split matrix-vector product
/// and split attention an epoch of its own, so that the phases of one
/// program may share a workspace and a program may be run more than once.
pub struct DecodeProgram<'l, 'a, Tr: Transport> {
    launcher: &'l DecodeLauncher<'a, Tr>,
    phases: Vec<[u8; PROGRAM_PHASE_BYTES]>,
    operators: Vec<DecodeOperator>,
    matrices: Vec<Option<MatrixShape>>,
    /// The products at the end of the program that no barrier separates; empty
    /// unless the last phase is a matrix-vector product.
    last_products: Vec<ProgramProduct>,
}

impl<'l, 'a, Tr: Transport> DecodeProgram<'l, 'a, Tr> {
    /// Number of phases.
    pub fn len(&self) -> usize {
        self.phases.len()
    }

    /// Whether the program has no phases.
    pub fn is_empty(&self) -> bool {
        self.phases.is_empty()
    }

    /// The operator of each phase, in order.
    pub fn operators(&self) -> &[DecodeOperator] {
        &self.operators
    }

    /// The matrix of each phase, in order: that of a matrix-vector product,
    /// `None` for the other operators.
    pub fn matrices(&self) -> &[Option<MatrixShape>] {
        &self.matrices
    }

    /// Removes every phase.
    pub fn clear(&mut self) {
        self.phases.clear();
        self.operators.clear();
        self.matrices.clear();
        self.last_products.clear();
    }

    /// Moves the phases of `other`, a program of the same launcher, to the end
    /// of this one.
    ///
    /// # Errors
    /// [`Error::Limit`] when the phases of both exceed
    /// [`PROGRAM_MAX_PHASES`] or `other` belongs to another launcher; both
    /// programs are then unchanged.
    pub fn append(&mut self, other: &mut Self) -> Result<()> {
        if !core::ptr::eq(self.launcher, other.launcher) {
            return Err(limit("the programs belong to two launchers".to_owned()));
        }
        let phases = self.phases.len() + other.phases.len();
        if phases > PROGRAM_MAX_PHASES as usize {
            return Err(limit(format!(
                "{phases} phases, of which a program holds at most {PROGRAM_MAX_PHASES}"
            )));
        }
        let other_is_empty = other.is_empty();
        self.phases.append(&mut other.phases);
        self.operators.append(&mut other.operators);
        self.matrices.append(&mut other.matrices);
        if !other_is_empty {
            self.last_products = core::mem::take(&mut other.last_products);
        }
        Ok(())
    }

    /// Launches the program and waits for its completion.
    ///
    /// # Errors
    /// [`Error::Limit`] when the program has no phases or the launcher has
    /// more than [`BARRIER_MAX_SHIRES`] shires; launch and transport errors,
    /// including the failure of a phase and a barrier timeout.
    pub fn run(&self) -> Result<LaunchResult> {
        self.launcher.run_program(self)
    }

    /// Appends `args` as the next phase, of matrix `matrix` if a
    /// matrix-vector product.
    fn push<A: DeviceArgs>(
        &mut self,
        operator: DecodeOperator,
        args: &A,
        matrix: Option<MatrixShape>,
    ) -> Result<()> {
        self.push_bytes(operator, args.as_bytes(), matrix)
    }

    fn push_bytes(
        &mut self,
        operator: DecodeOperator,
        bytes: &[u8],
        matrix: Option<MatrixShape>,
    ) -> Result<()> {
        if self.phases.len() >= PROGRAM_MAX_PHASES as usize {
            return Err(limit(format!(
                "a program holds at most {PROGRAM_MAX_PHASES} phases"
            )));
        }
        debug_assert!(program_phase_allowed(operator.code()));
        debug_assert!(bytes.len() <= PROGRAM_PHASE_BYTES);
        let mut phase = [0_u8; PROGRAM_PHASE_BYTES];
        phase[..bytes.len()].copy_from_slice(bytes);
        self.phases.push(phase);
        self.operators.push(operator);
        self.matrices.push(matrix);
        self.last_products.clear();
        Ok(())
    }

    /// Appends [`DECODE_OPERATOR_CONVERT_F16`]; see [`convert_f16_args`].
    ///
    /// # Errors
    /// As [`convert_f16_args`]; [`Error::Limit`] when the program is full.
    pub fn convert_f16(
        &mut self,
        input: u64,
        direct: u64,
        low: u64,
        high: u64,
        words: u32,
    ) -> Result<()> {
        let args = convert_f16_args(self.launcher.n_shires, input, direct, low, high, words)?;
        self.push(DecodeOperator::ConvertF16, &args, None)
    }

    /// Appends the matrix-vector product of `weights`' format; see
    /// [`DecodeLauncher::matvec`]. The product is joined to the matrix-vector
    /// products immediately before it if its dependences admit it (see
    /// [`DecodeLauncher::set_joined_products`]).
    ///
    /// # Errors
    /// As [`DecodeLauncher::matvec`], before launch; [`Error::Limit`] when
    /// the program is full.
    pub fn matvec(
        &mut self,
        weights: DeviceMatrix,
        input: u64,
        addend: Option<u64>,
        output: u64,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        let args = self
            .launcher
            .split_product_args(weights, input, addend, output, rows, cols)?;
        let matrix = MatrixShape {
            format: weights.format,
            rows,
            cols,
        };
        let product = ProgramProduct::of_matrix(args);
        self.push_product(product, matrix, |args| {
            (weights.format.operator(), args.as_bytes().to_vec())
        })
    }

    /// Appends `product`, of matrix `matrix`, joined to the products at the end
    /// of the program if possible. `phase` gives the operator and the arguments
    /// of the phase from those of the product as placed.
    fn push_product(
        &mut self,
        product: ProgramProduct,
        matrix: MatrixShape,
        phase: impl FnOnce(MatvecArgs) -> (DecodeOperator, Vec<u8>),
    ) -> Result<()> {
        let mut group = self.last_products.clone();
        let joined = if self.launcher.joined_products() {
            let workspace = self.launcher.matvec_workspace;
            join_product(&mut group, product, workspace, self.launcher.n_shires)
        } else {
            None
        };
        let placed = joined.unwrap_or(product);
        let (operator, bytes) = phase(placed.args);
        self.push_bytes(operator, &bytes, Some(matrix))?;
        if joined.is_none() {
            group.clear();
        }
        if let Some(preceding) = group.last() {
            // Its links, line flags and epoch may have changed.
            let phase = self.phases.len() - 2;
            let operator = self.operators[phase].code();
            if let Some(offset) = phase_product_offset(operator) {
                let bytes = preceding.args.as_bytes();
                self.phases[phase][offset..offset + bytes.len()].copy_from_slice(bytes);
            }
        }
        group.push(placed);
        self.last_products = group;
        Ok(())
    }

    /// Appends [`DECODE_OPERATOR_MATMUL`]; see [`DecodeLauncher::matmul`].
    ///
    /// # Errors
    /// As [`DecodeLauncher::matmul`], before launch; [`Error::Limit`] when
    /// the program is full.
    pub fn matmul(
        &mut self,
        weights: DeviceMatrix,
        input: TokenVectors,
        addend: Option<TokenVectors>,
        output: TokenVectors,
        shape: (u32, u32),
        tokens: u32,
    ) -> Result<()> {
        let args = self
            .launcher
            .matmul_launch_args(weights, input, addend, output, shape, tokens)?;
        let matrix = MatrixShape {
            format: weights.format,
            rows: shape.0,
            cols: shape.1,
        };
        self.push(DecodeOperator::Matmul, &args, Some(matrix))
    }

    /// Appends [`DECODE_OPERATOR_MATVEC_F16`] of the f16 matrix at
    /// `weights`; see [`matvec`](Self::matvec).
    ///
    /// # Errors
    /// As [`matvec`](Self::matvec).
    pub fn matvec_f16(
        &mut self,
        weights: u64,
        input: u64,
        addend: Option<u64>,
        output: u64,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        self.matvec(
            DeviceMatrix::f16(weights),
            input,
            addend,
            output,
            rows,
            cols,
        )
    }

    /// Appends [`DECODE_OPERATOR_RMS_NORM`]; see [`rms_norm_args`].
    ///
    /// # Errors
    /// As [`rms_norm_args`]; [`Error::Limit`] when the program is full.
    pub fn rms_norm(
        &mut self,
        input: u64,
        weight: u64,
        output: u64,
        length: u32,
        epsilon: f32,
    ) -> Result<()> {
        self.rms_norm_vectors(input, weight, output, length, 1, epsilon)
    }

    /// Appends [`DECODE_OPERATOR_RMS_NORM`] of several vectors; see
    /// [`rms_norm_vectors_args`].
    ///
    /// # Errors
    /// As [`rms_norm_vectors_args`]; [`Error::Limit`] when the program is
    /// full.
    pub fn rms_norm_vectors(
        &mut self,
        input: u64,
        weight: u64,
        output: u64,
        length: u32,
        vectors: u32,
        epsilon: f32,
    ) -> Result<()> {
        let args = rms_norm_vectors_args(
            self.launcher.n_shires,
            input,
            weight,
            output,
            length,
            vectors,
            epsilon,
        )?;
        let args = self.launcher.rms_norm_launch_args(args)?;
        self.push(DecodeOperator::RmsNorm, &args, None)
    }

    /// Appends `operator` for `tokens` tokens as one phase.
    ///
    /// # Errors
    /// As [`DecodeLauncher::batch`]; [`Error::Limit`] when the program is full.
    pub fn batch(&mut self, operator: &BatchOperator, tokens: u32) -> Result<()> {
        let args = self.launcher.batch_launch_args(operator, tokens)?;
        self.push_bytes(operator.operator(), args.as_bytes(), None)
    }

    /// Appends [`DECODE_OPERATOR_ROPE_APPEND`]; see [`rope_append_args`].
    ///
    /// # Errors
    /// As [`rope_append_args`]; [`Error::Limit`] when the program is full.
    pub fn rope_append(
        &mut self,
        shape: &HeadShape,
        style: RopeStyle,
        rotated_dimensions: u32,
        buffers: &RopeAppendBuffers,
        position: u32,
    ) -> Result<()> {
        let args = rope_append_args(
            self.launcher.n_shires,
            shape,
            style,
            rotated_dimensions,
            buffers,
            position,
        )?;
        self.push(DecodeOperator::RopeAppend, &args, None)
    }

    /// Appends [`DECODE_OPERATOR_SWIGLU`] of one vector; see
    /// [`swiglu_args`].
    ///
    /// # Errors
    /// As [`swiglu_args`]; [`Error::Limit`] when the program is full.
    pub fn swiglu(&mut self, gate_up: u64, output: u64, length: u32) -> Result<()> {
        self.swiglu_vectors(gate_up, output, length, 1)
    }

    /// Appends [`DECODE_OPERATOR_SWIGLU`] of `vectors` vectors; see
    /// [`swiglu_args`].
    ///
    /// # Errors
    /// As [`swiglu_args`]; [`Error::Limit`] when the program is full.
    pub fn swiglu_vectors(
        &mut self,
        gate_up: u64,
        output: u64,
        length: u32,
        vectors: u32,
    ) -> Result<()> {
        let args = swiglu_args(self.launcher.n_shires, gate_up, output, length, vectors)?;
        self.push(DecodeOperator::Swiglu, &args, None)
    }

    /// Appends [`DECODE_OPERATOR_ROUTE`]; see [`route_args`].
    ///
    /// # Errors
    /// As [`route_args`]; [`Error::Limit`] when the program is full.
    pub fn route(&mut self, shape: &RouterShape, logits: u64, routing: u64) -> Result<()> {
        let args = route_args(self.launcher.n_shires, shape, logits, routing)?;
        self.push(DecodeOperator::Route, &args, None)
    }

    /// Appends [`DECODE_OPERATOR_ROUTED_MATVEC`]; see
    /// [`DecodeLauncher::routed_matvec`]. The phase's entry in
    /// [`matrices`](Self::matrices) is the composite. The product is joined to
    /// those before it as by [`matvec`](Self::matvec).
    ///
    /// # Errors
    /// As [`routed_matvec_args`]; [`Error::Limit`] when the program is full.
    pub fn routed_matvec(
        &mut self,
        weights: &MatrixArray,
        slots: u32,
        combination: RoutedCombination,
        buffers: &RoutedMatvecBuffers,
    ) -> Result<()> {
        let args = self
            .launcher
            .routed_product_args(weights, slots, combination, buffers)?;
        let composite = combination.composite(weights, slots)?;
        let product = ProgramProduct::routed(&args, weights);
        self.push_product(product, composite, |product| {
            let args = RoutedMatvecArgs { product, ..args };
            (DecodeOperator::RoutedMatvec, args.as_bytes().to_vec())
        })
    }

    /// Appends [`DECODE_OPERATOR_ROUTED_MATMUL`]; see
    /// [`DecodeLauncher::routed_matmul`]. The phase's entry in
    /// [`matrices`](Self::matrices) is the composite of one token.
    ///
    /// # Errors
    /// As [`routed_matmul_args`]; [`Error::Limit`] when the program is full.
    pub fn routed_matmul(
        &mut self,
        weights: &MatrixArray,
        slots: u32,
        combination: RoutedCombination,
        buffers: &RoutedMatmulBuffers,
        tokens: u32,
    ) -> Result<()> {
        let args = self.launcher.routed_matmul_launch_args(
            weights,
            slots,
            combination,
            buffers,
            tokens,
        )?;
        let composite = combination.composite(weights, slots)?;
        self.push(DecodeOperator::RoutedMatmul, &args, Some(composite))
    }

    /// Appends [`DECODE_OPERATOR_SCALED_SWIGLU`]; see [`scaled_swiglu_args`].
    ///
    /// # Errors
    /// As [`scaled_swiglu_args`]; [`Error::Limit`] when the program is full.
    pub fn scaled_swiglu(
        &mut self,
        gate_up: u64,
        output: u64,
        scales: u64,
        length: u32,
        vectors: u32,
    ) -> Result<()> {
        let n_shires = self.launcher.n_shires;
        let args = scaled_swiglu_args(n_shires, gate_up, output, scales, length, vectors)?;
        self.push(DecodeOperator::ScaledSwiglu, &args, None)
    }

    /// Appends [`DECODE_OPERATOR_STREAM_NORM`], with the launcher's workspace;
    /// see [`stream_norm_args`].
    ///
    /// # Errors
    /// As [`stream_norm_args`]; [`Error::Limit`] when the program is full.
    pub fn stream_norm(
        &mut self,
        buffers: &StreamNormBuffers,
        length: u32,
        n_streams: u32,
        epsilon: f32,
    ) -> Result<()> {
        let workspace = self.launcher.rms_norm_workspace;
        let args = stream_norm_args(
            self.launcher.n_shires,
            buffers,
            workspace,
            length,
            n_streams,
            epsilon,
        )?;
        self.push(DecodeOperator::StreamNorm, &args, None)
    }

    /// Appends [`DECODE_OPERATOR_SCALED_SILU`]; see [`scaled_silu_args`].
    ///
    /// # Errors
    /// As [`scaled_silu_args`]; [`Error::Limit`] when the program is full.
    pub fn scaled_silu(&mut self, input: u64, output: u64, length: u32, scale: f32) -> Result<()> {
        let args = scaled_silu_args(self.launcher.n_shires, input, output, length, scale)?;
        self.push(DecodeOperator::ScaledSilu, &args, None)
    }

    /// Appends [`DECODE_OPERATOR_STREAM_SUM`]; see [`stream_sum_args`].
    ///
    /// # Errors
    /// As [`stream_sum_args`]; [`Error::Limit`] when the program is full.
    pub fn stream_sum(
        &mut self,
        streams: u64,
        gates: u64,
        output: u64,
        length: u32,
        n_streams: u32,
        scale: f32,
    ) -> Result<()> {
        let args = stream_sum_args(
            self.launcher.n_shires,
            streams,
            gates,
            output,
            length,
            n_streams,
            scale,
        )?;
        self.push(DecodeOperator::StreamSum, &args, None)
    }

    /// Appends [`DECODE_OPERATOR_NGRAM_GATE`], with the launcher's workspace;
    /// see [`ngram_gate_args`].
    ///
    /// # Errors
    /// As [`ngram_gate_args`]; [`Error::Limit`] when the program is full.
    pub fn ngram_gate(
        &mut self,
        buffers: &NgramGateBuffers,
        length: u32,
        n_streams: u32,
        epsilon: f32,
    ) -> Result<()> {
        let workspace = self.launcher.rms_norm_workspace;
        let args = ngram_gate_args(
            self.launcher.n_shires,
            buffers,
            workspace,
            length,
            n_streams,
            epsilon,
        )?;
        self.push(DecodeOperator::NgramGate, &args, None)
    }

    /// Appends [`DECODE_OPERATOR_NGRAM_INJECT`]; see [`ngram_inject_args`].
    ///
    /// # Errors
    /// As [`ngram_inject_args`]; [`Error::Limit`] when the program is full.
    pub fn ngram_inject(
        &mut self,
        buffers: &NgramInjectBuffers,
        length: u32,
        n_streams: u32,
        convolution: &NgramConvolution,
        position: u32,
    ) -> Result<()> {
        let args = ngram_inject_args(
            self.launcher.n_shires,
            buffers,
            length,
            n_streams,
            convolution,
            position,
        )?;
        self.push(DecodeOperator::NgramInject, &args, None)
    }

    /// Appends [`DECODE_OPERATOR_INDEX_APPEND`]; see [`index_append_args`].
    ///
    /// # Errors
    /// As [`index_append_args`]; [`Error::Limit`] when the program is full.
    pub fn index_append(
        &mut self,
        shape: &IndexerShape,
        style: RopeStyle,
        rotated_dimensions: u32,
        buffers: &IndexAppendBuffers,
        epsilon: f32,
        position: u32,
    ) -> Result<()> {
        let args = index_append_args(
            self.launcher.n_shires,
            shape,
            style,
            rotated_dimensions,
            buffers,
            epsilon,
            position,
        )?;
        self.push(DecodeOperator::IndexAppend, &args, None)
    }

    /// Appends [`DECODE_OPERATOR_BLOCK_SCORES`]; see [`block_scores_args`].
    ///
    /// # Errors
    /// As [`block_scores_args`]; [`Error::Limit`] when the program is full.
    pub fn block_scores(
        &mut self,
        shape: &IndexerShape,
        buffers: &BlockSelectBuffers,
        position: u32,
    ) -> Result<()> {
        let args = block_scores_args(self.launcher.n_shires, shape, buffers, position)?;
        let args = self.launcher.block_scores_launch_args(args);
        self.push(DecodeOperator::BlockScores, &args, None)
    }

    /// Appends [`DECODE_OPERATOR_BLOCK_SELECT`]; see [`block_select_args`].
    ///
    /// # Errors
    /// As [`block_select_args`]; [`Error::Limit`] when the program is full.
    pub fn block_select(
        &mut self,
        shape: &IndexerShape,
        buffers: &BlockSelectBuffers,
        position: u32,
    ) -> Result<()> {
        let args = block_select_args(self.launcher.n_shires, shape, buffers, position)?;
        self.push(DecodeOperator::BlockSelect, &args, None)
    }

    /// Appends [`DECODE_OPERATOR_SHORT_CONVOLUTION`]; see [`short_convolution_args`].
    ///
    /// # Errors
    /// As [`short_convolution_args`]; [`Error::Limit`] when the program is full.
    pub fn short_convolution(
        &mut self,
        shape: &ConvolutionShape,
        projections: u64,
        weights: u64,
        output: u64,
        position: u32,
    ) -> Result<()> {
        let args = short_convolution_args(
            self.launcher.n_shires,
            shape,
            projections,
            weights,
            output,
            position,
        )?;
        self.push(DecodeOperator::ShortConvolution, &args, None)
    }

    /// Appends [`DECODE_OPERATOR_DELTA_RULE`]; see [`delta_rule_args`]. The state
    /// is prefetched with the launcher's lead.
    ///
    /// # Errors
    /// As [`delta_rule_args`]; [`Error::Limit`] when the program is full.
    pub fn delta_rule(
        &mut self,
        shape: &DeltaRuleShape,
        epsilon: f32,
        buffers: &DeltaRuleBuffers,
        position: u32,
    ) -> Result<()> {
        let args = delta_rule_args(self.launcher.n_shires, shape, epsilon, buffers, position)?;
        self.push(
            DecodeOperator::DeltaRule,
            &self.launcher.delta_rule_launch_args(args),
            None,
        )
    }

    /// Appends [`DECODE_OPERATOR_GATE`]; see [`gate_args`].
    ///
    /// # Errors
    /// As [`gate_args`]; [`Error::Limit`] when the program is full.
    pub fn gate(
        &mut self,
        activation: GateActivation,
        norm: Option<GateNorm>,
        buffers: &GateBuffers,
        length: u32,
        vectors: u32,
    ) -> Result<()> {
        let args = gate_args(
            self.launcher.n_shires,
            activation,
            norm,
            buffers,
            length,
            vectors,
        )?;
        self.push(DecodeOperator::Gate, &args, None)
    }

    /// Appends [`DECODE_OPERATOR_ATTENTION`]; see [`decode_attention_args`].
    /// The positions are divided as the launcher's
    /// [`attention_split_policy`](DecodeLauncher::attention_split_policy)
    /// directs, under an epoch distinct from that of every other phase.
    ///
    /// # Errors
    /// As [`decode_attention_args`]; [`Error::Limit`] when the program is
    /// full.
    pub fn attention(
        &mut self,
        shape: &HeadShape,
        positions: u32,
        scale: f32,
        buffers: &DecodeAttentionBuffers,
    ) -> Result<()> {
        let args = decode_attention_args(self.launcher.n_shires, shape, positions, scale, buffers)?;
        let args = self.launcher.attention_launch_args(args)?;
        self.push(DecodeOperator::Attention, &args, None)
    }

    /// Appends [`DECODE_OPERATOR_ATTENTION_BATCH`]; see
    /// [`DecodeLauncher::attention_batch`].
    ///
    /// # Errors
    /// As [`attention_batch_args`]; [`Error::Limit`] when the program is
    /// full.
    pub fn attention_batch(
        &mut self,
        shape: &HeadShape,
        first_positions: u32,
        scale: f32,
        buffers: &AttentionBatchBuffers,
        tokens: u32,
    ) -> Result<()> {
        let n_shires = self.launcher.n_shires;
        let args = attention_batch_args(n_shires, shape, first_positions, scale, buffers, tokens)?;
        let args = self.launcher.attention_batch_launch_args(args)?;
        self.push(DecodeOperator::AttentionBatch, &args, None)
    }

    /// Appends [`DECODE_OPERATOR_EVICT`]; see [`evict_args`].
    ///
    /// # Errors
    /// As [`evict_args`]; [`Error::Limit`] when the program is full.
    pub fn evict(&mut self, address: u64, bytes: u64) -> Result<()> {
        let args = evict_args(self.launcher.n_shires, address, bytes)?;
        self.push(DecodeOperator::Evict, &args, None)
    }
}

/// The operators of a decoding step, issued either as launches (through a
/// [`DecodeLauncher`]) or as the phases of a [`DecodeProgram`], so that
/// [`crate::decoder::Decoder`] describes the step once.
pub(crate) trait OperatorQueue {
    fn batch(&mut self, operator: &BatchOperator, tokens: u32) -> Result<()>;

    fn matvec(
        &mut self,
        weights: DeviceMatrix,
        input: u64,
        addend: Option<u64>,
        output: u64,
        rows: u32,
        cols: u32,
    ) -> Result<()>;

    fn matmul(
        &mut self,
        weights: DeviceMatrix,
        input: TokenVectors,
        addend: Option<TokenVectors>,
        output: TokenVectors,
        shape: (u32, u32),
        tokens: u32,
    ) -> Result<()>;

    fn swiglu(&mut self, gate_up: u64, output: u64, length: u32, vectors: u32) -> Result<()>;

    fn routed_matvec(
        &mut self,
        weights: &MatrixArray,
        slots: u32,
        combination: RoutedCombination,
        buffers: &RoutedMatvecBuffers,
    ) -> Result<()>;

    /// See [`DecodeLauncher::routed_matmul_tokens`].
    fn routed_matmul_tokens(
        &self,
        weights: &MatrixArray,
        slots: u32,
        combination: RoutedCombination,
    ) -> u32;

    fn routed_matmul(
        &mut self,
        weights: &MatrixArray,
        slots: u32,
        combination: RoutedCombination,
        buffers: &RoutedMatmulBuffers,
        tokens: u32,
    ) -> Result<()>;

    fn ngram_gate(
        &mut self,
        buffers: &NgramGateBuffers,
        length: u32,
        n_streams: u32,
        epsilon: f32,
    ) -> Result<()>;

    fn ngram_inject(
        &mut self,
        buffers: &NgramInjectBuffers,
        length: u32,
        n_streams: u32,
        convolution: &NgramConvolution,
        position: u32,
    ) -> Result<()>;

    fn index_append(
        &mut self,
        shape: &IndexerShape,
        style: RopeStyle,
        rotated_dimensions: u32,
        buffers: &IndexAppendBuffers,
        epsilon: f32,
        position: u32,
    ) -> Result<()>;

    fn block_scores(
        &mut self,
        shape: &IndexerShape,
        buffers: &BlockSelectBuffers,
        position: u32,
    ) -> Result<()>;

    fn block_select(
        &mut self,
        shape: &IndexerShape,
        buffers: &BlockSelectBuffers,
        position: u32,
    ) -> Result<()>;

    fn attention(
        &mut self,
        shape: &HeadShape,
        positions: u32,
        scale: f32,
        buffers: &DecodeAttentionBuffers,
    ) -> Result<()>;

    fn attention_batch(
        &mut self,
        shape: &HeadShape,
        first_positions: u32,
        scale: f32,
        buffers: &AttentionBatchBuffers,
        tokens: u32,
    ) -> Result<()>;
}

impl<Tr: Transport> OperatorQueue for &DecodeLauncher<'_, Tr> {
    fn batch(&mut self, operator: &BatchOperator, tokens: u32) -> Result<()> {
        DecodeLauncher::batch(*self, operator, tokens).map(drop)
    }

    fn matvec(
        &mut self,
        weights: DeviceMatrix,
        input: u64,
        addend: Option<u64>,
        output: u64,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        DecodeLauncher::matvec(*self, weights, input, addend, output, rows, cols).map(drop)
    }

    fn matmul(
        &mut self,
        weights: DeviceMatrix,
        input: TokenVectors,
        addend: Option<TokenVectors>,
        output: TokenVectors,
        shape: (u32, u32),
        tokens: u32,
    ) -> Result<()> {
        DecodeLauncher::matmul(*self, weights, input, addend, output, shape, tokens).map(drop)
    }

    fn swiglu(&mut self, gate_up: u64, output: u64, length: u32, vectors: u32) -> Result<()> {
        DecodeLauncher::swiglu_vectors(*self, gate_up, output, length, vectors).map(drop)
    }

    fn routed_matvec(
        &mut self,
        weights: &MatrixArray,
        slots: u32,
        combination: RoutedCombination,
        buffers: &RoutedMatvecBuffers,
    ) -> Result<()> {
        DecodeLauncher::routed_matvec(*self, weights, slots, combination, buffers).map(drop)
    }

    fn routed_matmul_tokens(
        &self,
        weights: &MatrixArray,
        slots: u32,
        combination: RoutedCombination,
    ) -> u32 {
        DecodeLauncher::routed_matmul_tokens(self, weights, slots, combination)
    }

    fn routed_matmul(
        &mut self,
        weights: &MatrixArray,
        slots: u32,
        combination: RoutedCombination,
        buffers: &RoutedMatmulBuffers,
        tokens: u32,
    ) -> Result<()> {
        DecodeLauncher::routed_matmul(*self, weights, slots, combination, buffers, tokens).map(drop)
    }

    fn ngram_gate(
        &mut self,
        buffers: &NgramGateBuffers,
        length: u32,
        n_streams: u32,
        epsilon: f32,
    ) -> Result<()> {
        DecodeLauncher::ngram_gate(*self, buffers, length, n_streams, epsilon).map(drop)
    }

    fn ngram_inject(
        &mut self,
        buffers: &NgramInjectBuffers,
        length: u32,
        n_streams: u32,
        convolution: &NgramConvolution,
        position: u32,
    ) -> Result<()> {
        DecodeLauncher::ngram_inject(*self, buffers, length, n_streams, convolution, position)
            .map(drop)
    }

    fn index_append(
        &mut self,
        shape: &IndexerShape,
        style: RopeStyle,
        rotated_dimensions: u32,
        buffers: &IndexAppendBuffers,
        epsilon: f32,
        position: u32,
    ) -> Result<()> {
        DecodeLauncher::index_append(
            *self,
            shape,
            style,
            rotated_dimensions,
            buffers,
            epsilon,
            position,
        )
        .map(drop)
    }

    fn block_scores(
        &mut self,
        shape: &IndexerShape,
        buffers: &BlockSelectBuffers,
        position: u32,
    ) -> Result<()> {
        DecodeLauncher::block_scores(*self, shape, buffers, position).map(drop)
    }

    fn block_select(
        &mut self,
        shape: &IndexerShape,
        buffers: &BlockSelectBuffers,
        position: u32,
    ) -> Result<()> {
        DecodeLauncher::block_select(*self, shape, buffers, position).map(drop)
    }

    fn attention(
        &mut self,
        shape: &HeadShape,
        positions: u32,
        scale: f32,
        buffers: &DecodeAttentionBuffers,
    ) -> Result<()> {
        DecodeLauncher::attention(*self, shape, positions, scale, buffers).map(drop)
    }

    fn attention_batch(
        &mut self,
        shape: &HeadShape,
        first_positions: u32,
        scale: f32,
        buffers: &AttentionBatchBuffers,
        tokens: u32,
    ) -> Result<()> {
        DecodeLauncher::attention_batch(*self, shape, first_positions, scale, buffers, tokens)
            .map(drop)
    }
}

impl<Tr: Transport> OperatorQueue for DecodeProgram<'_, '_, Tr> {
    fn batch(&mut self, operator: &BatchOperator, tokens: u32) -> Result<()> {
        DecodeProgram::batch(self, operator, tokens)
    }

    fn matvec(
        &mut self,
        weights: DeviceMatrix,
        input: u64,
        addend: Option<u64>,
        output: u64,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        DecodeProgram::matvec(self, weights, input, addend, output, rows, cols)
    }

    fn matmul(
        &mut self,
        weights: DeviceMatrix,
        input: TokenVectors,
        addend: Option<TokenVectors>,
        output: TokenVectors,
        shape: (u32, u32),
        tokens: u32,
    ) -> Result<()> {
        DecodeProgram::matmul(self, weights, input, addend, output, shape, tokens)
    }

    fn swiglu(&mut self, gate_up: u64, output: u64, length: u32, vectors: u32) -> Result<()> {
        DecodeProgram::swiglu_vectors(self, gate_up, output, length, vectors)
    }

    fn routed_matvec(
        &mut self,
        weights: &MatrixArray,
        slots: u32,
        combination: RoutedCombination,
        buffers: &RoutedMatvecBuffers,
    ) -> Result<()> {
        DecodeProgram::routed_matvec(self, weights, slots, combination, buffers)
    }

    fn routed_matmul_tokens(
        &self,
        weights: &MatrixArray,
        slots: u32,
        combination: RoutedCombination,
    ) -> u32 {
        self.launcher
            .routed_matmul_tokens(weights, slots, combination)
    }

    fn routed_matmul(
        &mut self,
        weights: &MatrixArray,
        slots: u32,
        combination: RoutedCombination,
        buffers: &RoutedMatmulBuffers,
        tokens: u32,
    ) -> Result<()> {
        DecodeProgram::routed_matmul(self, weights, slots, combination, buffers, tokens)
    }

    fn ngram_gate(
        &mut self,
        buffers: &NgramGateBuffers,
        length: u32,
        n_streams: u32,
        epsilon: f32,
    ) -> Result<()> {
        DecodeProgram::ngram_gate(self, buffers, length, n_streams, epsilon)
    }

    fn ngram_inject(
        &mut self,
        buffers: &NgramInjectBuffers,
        length: u32,
        n_streams: u32,
        convolution: &NgramConvolution,
        position: u32,
    ) -> Result<()> {
        DecodeProgram::ngram_inject(self, buffers, length, n_streams, convolution, position)
    }

    fn index_append(
        &mut self,
        shape: &IndexerShape,
        style: RopeStyle,
        rotated_dimensions: u32,
        buffers: &IndexAppendBuffers,
        epsilon: f32,
        position: u32,
    ) -> Result<()> {
        DecodeProgram::index_append(
            self,
            shape,
            style,
            rotated_dimensions,
            buffers,
            epsilon,
            position,
        )
    }

    fn block_scores(
        &mut self,
        shape: &IndexerShape,
        buffers: &BlockSelectBuffers,
        position: u32,
    ) -> Result<()> {
        DecodeProgram::block_scores(self, shape, buffers, position)
    }

    fn block_select(
        &mut self,
        shape: &IndexerShape,
        buffers: &BlockSelectBuffers,
        position: u32,
    ) -> Result<()> {
        DecodeProgram::block_select(self, shape, buffers, position)
    }

    fn attention(
        &mut self,
        shape: &HeadShape,
        positions: u32,
        scale: f32,
        buffers: &DecodeAttentionBuffers,
    ) -> Result<()> {
        DecodeProgram::attention(self, shape, positions, scale, buffers)
    }

    fn attention_batch(
        &mut self,
        shape: &HeadShape,
        first_positions: u32,
        scale: f32,
        buffers: &AttentionBatchBuffers,
        tokens: u32,
    ) -> Result<()> {
        DecodeProgram::attention_batch(self, shape, first_positions, scale, buffers, tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0x0080_0000_0000;

    fn is_limit<T>(result: Result<T>) -> bool {
        matches!(result, Err(Error::Limit(_)))
    }

    #[test]
    fn profiles_add_by_operator() {
        let [first, second] = [DecodeOperator::ALL[0], DecodeOperator::ALL[1]];
        let mut sum = LaunchProfile::default();
        sum.record(first, 5);
        let mut added = LaunchProfile::default();
        added.record(first, 7);
        added.record(second, 11);
        added.phase_totals[second.index()] = PhaseTotal {
            phases: 2,
            cycles: 13,
        };
        sum += added;
        sum += added;
        let total = |launches, cycles| OperatorTotal { launches, cycles };
        assert_eq!(sum.total(first), total(3, 19));
        assert_eq!(sum.total(second), total(2, 22));
        assert_eq!(sum.phase_total(first), PhaseTotal::default());
        assert_eq!(
            sum.phase_total(second),
            PhaseTotal {
                phases: 4,
                cycles: 26
            }
        );
    }

    #[test]
    fn profile_follows_operator_codes() {
        for (index, &operator) in DecodeOperator::ALL.iter().enumerate() {
            assert_eq!(operator.code() as usize, index);
        }
        let mut profile = LaunchProfile::default();
        profile.record(DecodeOperator::MatvecF16, 100);
        profile.record(DecodeOperator::MatvecF16, 50);
        profile.record(DecodeOperator::Evict, 7);
        assert_eq!(
            profile.total(DecodeOperator::MatvecF16),
            OperatorTotal {
                launches: 2,
                cycles: 150
            }
        );
        assert_eq!((profile.launches(), profile.cycles()), (3, 157));
        profile.phase_totals[DecodeOperator::Swiglu.index()] = PhaseTotal {
            phases: 4,
            cycles: 40,
        };
        assert_eq!(profile.phases(), 4);
        assert_eq!(profile.phase_total(DecodeOperator::Swiglu).cycles, 40);
    }

    #[test]
    fn each_run_of_a_program_has_fresh_epochs() {
        fn slot<A: DeviceArgs>(args: &A) -> [u8; PROGRAM_PHASE_BYTES] {
            let mut phase = [0; PROGRAM_PHASE_BYTES];
            phase[..args.as_bytes().len()].copy_from_slice(args.as_bytes());
            phase
        }
        let shape = HeadShape {
            query_heads: 4,
            kv_heads: 2,
            head_dim: 64,
            context: 64,
            cache_format: KvCacheFormat::F16,
        };
        let buffers = DecodeAttentionBuffers {
            query: BASE,
            key_cache: BASE + 0x10_0000,
            value_cache: BASE + 0x20_0000,
            output: BASE + 0x30_0000,
            workspace: DeviceRegion {
                addr: BASE + 0x40_0000,
                size: shape.attention_workspace_bytes(),
            },
            selection: None,
        };
        let unsplit = decode_attention_args(1, &shape, 64, 0.125, &buffers).unwrap();
        let split = split_decode_attention_args(unsplit, 1, 7).unwrap();
        let mut phases = vec![slot(&split), slot(&unsplit)];
        let matvec = MatvecArgs {
            operator: DECODE_OPERATOR_MATVEC_F16,
            n_shires: 1,
            weights: BASE,
            input: BASE,
            addend: 0,
            output: BASE,
            rows: 16,
            cols: 512,
            split_columns: 256,
            epoch: 7,
            workspace: BASE,
            whole_groups: 0,
            prefetch_lead_bytes: 0,
            first_worker: 0,
            links: 0,
            line_flags: 0,
        };
        for operator in [
            DECODE_OPERATOR_MATVEC_F16,
            DECODE_OPERATOR_MATVEC_Q8_0,
            DECODE_OPERATOR_MATVEC_Q4_K,
            DECODE_OPERATOR_MATVEC_Q6_K,
        ] {
            phases.push(slot(&MatvecArgs { operator, ..matvec }));
        }
        phases.push(slot(&swiglu_args(1, BASE, BASE, 64, 1).unwrap()));
        phases.push(slot(&RoutedMatvecArgs {
            operator: DECODE_OPERATOR_ROUTED_MATVEC,
            n_shires: 1,
            product: matvec,
            routing: BASE,
            matrix_stride: 64,
            matrix_rows: 16,
            matrix_columns: 256,
            matrices: 2,
            reserved: 0,
        }));
        let (batch_shape, batch_buffers) = attention_batch_fixture();
        let batch = attention_batch_args(1, &batch_shape, 33, 0.125, &batch_buffers, 32).unwrap();
        phases.push(slot(&split_attention_batch_args(batch, 1, 7).unwrap()));
        // A routed product that awaits the flags of the product before it.
        phases.push(slot(&MatvecArgs {
            links: MATVEC_JOINS_NEXT | MATVEC_RAISES_LINE_FLAGS,
            ..matvec
        }));
        let mut awaits = matvec;
        awaits.links = MATVEC_AWAITS_LINE_FLAGS;
        phases.push(slot(&RoutedMatvecArgs {
            operator: DECODE_OPERATOR_ROUTED_MATVEC,
            n_shires: 1,
            product: awaits,
            routing: BASE,
            matrix_stride: 64,
            matrix_rows: 16,
            matrix_columns: 256,
            matrices: 2,
            reserved: 0,
        }));
        let header = ProgramArgs {
            operator: DECODE_OPERATOR_PROGRAM,
            n_shires: 1,
            phases: phases.len() as u32,
            advance_prefetch_bytes: 0,
            record: 0,
            phase_record: 0,
        };

        let mut epochs = vec![7];
        for _ in 0..2 {
            let bytes = program_args(&header, &phases);
            for (index, phase) in phases.iter().enumerate() {
                let start = PROGRAM_TABLE_OFFSET + index * PROGRAM_PHASE_BYTES;
                let mut sent = bytes[start..start + PROGRAM_PHASE_BYTES].to_vec();
                // The unsplit attention (1) and the SwiGLU (6) are unchanged.
                if index != 1 && index != 6 {
                    let offset = match index {
                        0 => offset_of!(DecodeAttentionArgs, epoch),
                        7 | 10 => {
                            offset_of!(RoutedMatvecArgs, product) + offset_of!(MatvecArgs, epoch)
                        }
                        8 => offset_of!(AttentionBatchArgs, epoch),
                        _ => offset_of!(MatvecArgs, epoch),
                    };
                    let epoch = u32::from_ne_bytes(sent[offset..offset + 4].try_into().unwrap());
                    assert_ne!(epoch, 0);
                    if index == 10 {
                        assert_eq!(epochs.last(), Some(&epoch), "epochs of the pair");
                    } else {
                        assert!(!epochs.contains(&epoch), "epoch {epoch} is repeated");
                        epochs.push(epoch);
                    }
                    sent[offset..offset + 4].copy_from_slice(&7_u32.to_ne_bytes());
                }
                assert_eq!(sent, phase, "phase {index}");
            }
        }
        assert_eq!(epochs.len(), 1 + 2 * 8);
    }

    /// The down projections of the experts of Qwen3.6 and a split of their
    /// sum in a workspace after them.
    fn expert_down() -> (MatrixArray, RoutedMatvecBuffers, MatvecSplit) {
        let weights = MatrixArray::new(DeviceMatrix::q4_k(BASE), 2048, 512, 256);
        let buffers = RoutedMatvecBuffers {
            routing: BASE + weights.bytes(),
            input: BASE + weights.bytes() + 0x1000,
            addend: None,
            output: BASE + weights.bytes() + 0x1_0000,
        };
        let split = MatvecSplit {
            whole_groups: 0,
            columns: 512,
            epoch: 1,
            workspace: DeviceRegion {
                addr: BASE + weights.bytes() + 0x10_0000,
                size: matvec_split_workspace_capacity(32),
            },
        };
        (weights, buffers, split)
    }

    #[test]
    fn routed_products_compose_matrices_of_an_array() {
        let (down, buffers, split) = expert_down();
        assert_eq!(down.stride, 2048 * 512 / 16 * 9);
        let sum = RoutedCombination::Sum;
        let args = routed_matvec_args(32, &down, 8, sum, &buffers, split).unwrap();
        assert_eq!((args.product.rows, args.product.cols), (2048, 4096));
        assert_eq!((args.product.split_columns, args.matrices), (512, 256));
        assert_eq!(args.product.operator, DECODE_OPERATOR_MATVEC_Q4_K);

        let mut gate_up = MatrixArray::new(DeviceMatrix::q4_k(BASE), 1024, 2048, 256);
        gate_up.matrix.address -= gate_up.bytes();
        let unsplit = MatvecSplit {
            columns: 2048,
            ..split
        };
        let concatenate = RoutedCombination::Concatenate;
        let args = routed_matvec_args(32, &gate_up, 8, concatenate, &buffers, unsplit).unwrap();
        assert_eq!((args.product.rows, args.product.cols), (8192, 2048));
        assert_eq!((args.product.epoch, args.product.workspace), (0, 0));

        // The last matrix of the array may be selected: neither the output,
        // the record nor the workspace may overlap it.
        let last = BASE + down.bytes() - 64;
        let overlapping = RoutedMatvecBuffers {
            output: last & !0x3FFF,
            ..buffers
        };
        assert!(is_limit(routed_matvec_args(
            32,
            &down,
            8,
            sum,
            &overlapping,
            split
        )));
        let record_in_output = RoutedMatvecBuffers {
            routing: buffers.output + 64,
            ..buffers
        };
        assert!(is_limit(routed_matvec_args(
            32,
            &down,
            8,
            sum,
            &record_in_output,
            split
        )));
        let mut workspace_in_array = split;
        workspace_in_array.workspace.addr = last;
        assert!(is_limit(routed_matvec_args(
            32,
            &down,
            8,
            sum,
            &buffers,
            workspace_in_array
        )));
        for slots in [0, 17, 257] {
            assert!(is_limit(routed_matvec_args(
                32, &down, slots, sum, &buffers, split
            )));
        }
        for stride in [down.stride - 64, down.stride + 32] {
            let weights = MatrixArray { stride, ..down };
            assert!(is_limit(routed_matvec_args(
                32, &weights, 8, sum, &buffers, split
            )));
        }
        // A split that would span two matrices, and whole row groups.
        for (whole_groups, columns) in [(0, 1024), (0, 4096), (1, 512)] {
            let split = MatvecSplit {
                whole_groups,
                columns,
                ..split
            };
            assert!(is_limit(routed_matvec_args(
                32, &down, 8, sum, &buffers, split
            )));
        }
    }

    #[test]
    fn routed_batches_describe_every_token() {
        let (down, ..) = expert_down();
        let (sum, concatenate) = (RoutedCombination::Sum, RoutedCombination::Concatenate);
        let free = down.matrix.address + down.bytes().next_multiple_of(1 << 20);
        let vectors = |megabytes: u64, length| {
            TokenVectors::packed(free + (megabytes << 20), length).unwrap()
        };
        let workspace = DeviceRegion {
            addr: free + (64 << 20),
            size: matmul_split_workspace_capacity(32),
        };
        let buffers = RoutedMatmulBuffers {
            routing: free,
            input: vectors(1, 4096),
            addend: Some(vectors(8, 2048)),
            output: vectors(16, 2048),
        };
        let build = |weights: &MatrixArray, slots, combination, buffers: &_, tokens| {
            routed_matmul_args(32, weights, slots, combination, buffers, workspace, tokens)
        };
        let args = build(&down, 8, sum, &buffers, 128).unwrap();
        assert_eq!(args.operator, DecodeOperator::RoutedMatmul.code());
        assert_eq!(args.weight_operator, DecodeOperator::MatvecQ4_K.code());
        assert_eq!(
            (args.matrix_rows, args.matrix_columns, args.matrices),
            (down.rows, down.columns, down.count)
        );
        assert_eq!((args.slots, args.tokens), (8, 128));
        assert_eq!(
            (args.combination, args.workspace),
            (ROUTED_MATMUL_SUM, workspace.addr)
        );
        assert_eq!(
            (args.input_stride, args.addend_stride, args.output_stride),
            (16384, 8192, 8192)
        );
        // One matrix needs no sum, and products in place no other addend.
        let single = RoutedMatmulBuffers {
            addend: Some(buffers.output),
            ..buffers
        };
        let args = build(&down, 1, sum, &single, 5).unwrap();
        assert_eq!(
            (args.combination, args.workspace, args.addend),
            (ROUTED_MATMUL_CONCATENATE, 0, args.output)
        );

        // The workspace of the launcher holds every token on 32 shires, and
        // four on one.
        let tokens = |n_shires, combination| {
            let bytes = matmul_split_workspace_capacity(n_shires);
            routed_matmul_tokens(n_shires, &down, 8, combination, bytes)
        };
        assert_eq!((tokens(32, sum), tokens(1, sum)), (128, 4));
        assert_eq!((tokens(1, concatenate), tokens(63, sum)), (128, 0));
        let small = DeviceRegion {
            size: matmul_split_workspace_capacity(1),
            ..workspace
        };
        let with_small = |tokens| routed_matmul_args(1, &down, 8, sum, &buffers, small, tokens);
        assert!(with_small(4).is_ok() && is_limit(with_small(5)));

        for tokens in [0, 129] {
            assert!(is_limit(build(&down, 8, sum, &buffers, tokens)));
        }
        for slots in [0, 17, 257] {
            assert!(is_limit(build(&down, slots, sum, &buffers, 2)));
        }
        for weights in [
            MatrixArray {
                stride: down.stride - 64,
                ..down
            },
            MatrixArray {
                count: ROUTED_MATMUL_MAX_MATRICES + 1,
                ..down
            },
        ] {
            assert!(is_limit(build(&weights, 8, sum, &buffers, 2)));
        }
        // The last record, the array, the input, the addend and the workspace
        // within the output, and an input stride of less than a vector.
        for wrong in [
            RoutedMatmulBuffers {
                routing: buffers.output.address - ROUTING_BYTES,
                ..buffers
            },
            RoutedMatmulBuffers {
                output: buffers.input,
                ..buffers
            },
            RoutedMatmulBuffers {
                addend: Some(buffers.output.offset(64)),
                ..buffers
            },
            RoutedMatmulBuffers {
                output: buffers.output.offset(48 << 20),
                ..buffers
            },
            RoutedMatmulBuffers {
                input: buffers.output,
                ..buffers
            },
            RoutedMatmulBuffers {
                input: vectors(1, 2048),
                ..buffers
            },
        ] {
            assert!(is_limit(build(&down, 8, sum, &wrong, 2)));
        }
    }

    #[test]
    fn routed_sums_split_within_a_matrix() {
        let (down, ..) = expert_down();
        let sum = RoutedCombination::Sum;
        assert_eq!(routed_split(&down, 8, sum, (3, 4096)), (0, 512));
        assert_eq!(routed_split(&down, 8, sum, (0, 256)), (0, 256));
        assert_eq!(routed_split(&down, 1, sum, (3, 512)), (3, 512));
        let concatenate = RoutedCombination::Concatenate;
        assert_eq!(routed_split(&down, 8, concatenate, (3, 512)), (3, 512));
        // 1536 columns admit splits of 768, not of 1024.
        let wide = MatrixArray::new(DeviceMatrix::q4_k(BASE), 2048, 1536, 256);
        assert_eq!(routed_split(&wide, 8, sum, (0, 1024)), (0, 768));
        // The policy for the composite of Qwen3.6: one split per expert.
        let split = MatvecSplitPolicy::Auto.split(MatrixFormat::Q4_K, 2048, 4096, 32);
        assert_eq!(routed_split(&down, 8, sum, split), (0, 512));
        // The composite of its gate and up projections has as many row
        // groups as the saturation threshold, and occupies every worker.
        let split = MatvecSplitPolicy::Auto.split(MatrixFormat::Q4_K, 8192, 2048, 32);
        assert_eq!(split, (0, 1024));
        let split = MatvecSplitPolicy::Auto.split(MatrixFormat::Q4_K, 8208, 2048, 32);
        assert_eq!(split, (0, 2048));
    }

    #[test]
    fn route_selects_within_the_record() {
        let shape = RouterShape {
            experts: 256,
            used: 8,
            shared_gate: true,
        };
        let args = route_args(32, &shape, BASE, BASE + 0x1000).unwrap();
        assert_eq!((args.experts, args.used, args.shared_gate), (256, 8, 1));
        // The shared gate is element 256, in the seventeenth line.
        assert!(is_limit(route_args(32, &shape, BASE, BASE + 1024)));
        assert!(route_args(32, &shape, BASE, BASE + 1088).is_ok());
        for (experts, used) in [(256, 0), (4, 5), (256, 16)] {
            let shape = RouterShape {
                experts,
                used,
                ..shape
            };
            assert!(is_limit(route_args(32, &shape, BASE, BASE + 0x1000)));
        }
    }

    #[test]
    fn scaled_swiglu_output_is_disjoint_from_the_lines_of_its_scales() {
        let (output, scales) = (BASE + 0x1_0000, BASE + 0x2_0040);
        let build = |output, scales| scaled_swiglu_args(32, BASE, output, scales, 512, 9);
        assert!(build(output, scales).is_ok());
        assert!(build(output, scales + 32).is_ok());
        assert!(is_limit(build(output, scales + 2)));
        assert!(is_limit(build(BASE, scales)));
        assert!(is_limit(build(output, output + 9 * 512 * 4 - 4)));
        assert!(is_limit(build(scales - 4 + 64, scales + 32)));
        assert!(is_limit(scaled_swiglu_args(
            32, BASE, output, scales, 512, 0
        )));
    }

    #[test]
    fn stream_norm_buffers_are_disjoint_where_written() {
        // Four streams of 2048 elements: 32 KiB each buffer, 8 KiB the addend.
        let buffers = StreamNormBuffers {
            residual: BASE,
            weight: BASE + 0x1_0000,
            output: BASE + 0x2_0000,
            addend: Some(StreamAddend {
                vector: BASE + 0x3_0000,
                logits: BASE + 0x4_0400,
                scale: 0.25,
            }),
        };
        let workspace = DeviceRegion {
            addr: BASE + 0x5_0000,
            size: rms_norm_workspace_bytes(32),
        };
        let build = |buffers: &StreamNormBuffers, workspace| {
            stream_norm_args(32, buffers, workspace, 2048, 4, 1e-6)
        };
        let args = build(&buffers, workspace).unwrap();
        assert_eq!((args.length, args.n_streams), (2048, 4));
        assert_eq!(args.addend_logits, BASE + 0x4_0400);
        assert_eq!(f32::from_bits(args.addend_scale_bits), 0.25);
        assert_eq!(f32::from_bits(args.inverse_length_bits), 1.0 / 2048.0);

        let without = StreamNormBuffers {
            addend: None,
            ..buffers
        };
        let args = build(&without, workspace).unwrap();
        assert_eq!((args.addend, args.addend_logits), (0, 0));

        let with_addend = |vector, logits, scale| StreamNormBuffers {
            addend: Some(StreamAddend {
                vector,
                logits,
                scale,
            }),
            ..buffers
        };
        let (vector, logits) = (BASE + 0x3_0000, BASE + 0x4_0400);
        for invalid in [
            // In place, or over the last stream of the residual.
            StreamNormBuffers {
                output: BASE,
                ..without
            },
            StreamNormBuffers {
                weight: BASE + 0x7FC0,
                ..without
            },
            StreamNormBuffers {
                output: workspace.addr,
                ..without
            },
            with_addend(BASE + 0x2_0000, logits, 0.25),
            with_addend(vector, BASE + 0x7FFC, 0.25),
            with_addend(vector, logits + 2, 0.25),
            with_addend(vector, 0, 0.25),
            with_addend(0, logits, 0.25),
            with_addend(vector, logits, f32::NAN),
        ] {
            assert!(is_limit(build(&invalid, workspace)), "{invalid:?}");
        }
        let short = DeviceRegion {
            size: workspace.size - 64,
            ..workspace
        };
        assert!(is_limit(build(&buffers, short)));
        for (length, n_streams) in [(2048, 0), (2040, 4), (1 << 30, 4)] {
            assert!(is_limit(stream_norm_args(
                32, &without, workspace, length, n_streams, 1e-6
            )));
        }
    }

    #[test]
    fn stream_sum_output_is_disjoint_from_its_inputs() {
        let build = |output| stream_sum_args(32, BASE, BASE + 0x1_0000, output, 2048, 4, 0.25);
        let args = build(BASE + 0x8000).unwrap();
        assert_eq!(f32::from_bits(args.scale_bits), 0.25);
        assert!(is_limit(build(BASE + 0x6000)));
        assert!(is_limit(build(BASE + 0x1_0000)));
        assert!(is_limit(stream_sum_args(
            32,
            BASE,
            BASE + 0x1_0000,
            BASE + 0x8000,
            2048,
            0,
            0.25
        )));
    }

    #[test]
    fn ngram_gate_buffers_are_disjoint_where_written() {
        // Four streams of 2048 elements: 32 KiB each buffer, 40 KiB the
        // projections and 256 bytes the gates.
        let buffers = NgramGateBuffers {
            projections: BASE,
            queries: BASE + 0x1_0000,
            key_norm: BASE + 0x2_0000,
            convolution_norm: BASE + 0x3_0000,
            gates: BASE + 0x4_0000,
            output: BASE + 0x5_0000,
        };
        let workspace = DeviceRegion {
            addr: BASE + 0x6_0000,
            size: rms_norm_workspace_bytes(32),
        };
        let build = |buffers: &NgramGateBuffers, workspace| {
            ngram_gate_args(32, buffers, workspace, 2048, 4, 1e-6)
        };
        let args = build(&buffers, workspace).unwrap();
        assert_eq!((args.length, args.n_streams), (2048, 4));
        assert_eq!(f32::from_bits(args.inverse_length_bits), 1.0 / 2048.0);
        assert_eq!(
            f32::from_bits(args.score_scale_bits),
            (1.0 / 2048.0_f64.sqrt()) as f32
        );
        // One vector of weights may serve several normalisations.
        let shared = NgramGateBuffers {
            key_norm: buffers.convolution_norm,
            ..buffers
        };
        assert!(build(&shared, workspace).is_ok());
        for invalid in [
            // Over the value, which follows the keys.
            NgramGateBuffers {
                gates: BASE + 0x9FC0,
                ..buffers
            },
            NgramGateBuffers {
                output: BASE + 0x9FC0,
                ..buffers
            },
            NgramGateBuffers {
                output: buffers.queries,
                ..buffers
            },
            NgramGateBuffers {
                gates: buffers.output + 0x7FC0,
                ..buffers
            },
            NgramGateBuffers {
                convolution_norm: workspace.addr,
                ..buffers
            },
            NgramGateBuffers {
                key_norm: 0,
                ..buffers
            },
            NgramGateBuffers {
                queries: buffers.queries + 4,
                ..buffers
            },
        ] {
            assert!(is_limit(build(&invalid, workspace)), "{invalid:?}");
        }
        let short = DeviceRegion {
            size: workspace.size - 64,
            ..workspace
        };
        assert!(is_limit(build(&buffers, short)));
        for (length, n_streams, epsilon) in [
            (2048, 0, 1e-6),
            (2040, 4, 1e-6),
            (1 << 30, 3, 1e-6),
            (16, u32::MAX, 1e-6),
            (2048, 4, 0.0),
            (2048, 4, f32::NAN),
        ] {
            assert!(is_limit(ngram_gate_args(
                32, &buffers, workspace, length, n_streams, epsilon
            )));
        }
    }

    #[test]
    fn ngram_ring_spans_the_dilated_kernel() {
        let convolution = NgramConvolution::new(4, 3);
        assert_eq!((convolution.span(), convolution.ring_rows), (10, 10));
        assert_eq!(convolution.row_offset(13, 8192), 3 * 8192 * 4);
        assert_eq!(NgramConvolution::new(1, 3).ring_rows, 1);

        // A ring of ten rows of 32 KiB.
        let buffers = NgramInjectBuffers {
            residual: BASE,
            value: BASE + 0x1_0000,
            gates: BASE + 0x2_0000,
            ring: BASE + 0x10_0000,
            weights: BASE + 0x20_0000,
        };
        let build = |buffers: &NgramInjectBuffers, convolution: &NgramConvolution| {
            ngram_inject_args(32, buffers, 2048, 4, convolution, 7)
        };
        let args = build(&buffers, &convolution).unwrap();
        assert_eq!((args.kernel_length, args.dilation), (4, 3));
        assert_eq!((args.ring_rows, args.position), (10, 7));
        let at = |residual| NgramInjectBuffers {
            residual,
            ..buffers
        };
        assert!(build(&at(buffers.ring + 10 * 0x8000), &convolution).is_ok());
        for residual in [
            buffers.ring + 9 * 0x8000,
            buffers.value,
            buffers.gates,
            buffers.weights + 3 * 0x8000,
            0,
        ] {
            assert!(is_limit(build(&at(residual), &convolution)));
        }
        for (kernel_length, dilation, ring_rows) in [
            (4, 3, 9),
            (0, 3, 10),
            (4, 0, 10),
            (u32::MAX, u32::MAX, u32::MAX),
        ] {
            let invalid = NgramConvolution {
                kernel_length,
                dilation,
                ring_rows,
            };
            assert!(is_limit(build(&buffers, &invalid)));
        }
    }

    #[test]
    fn indexer_arguments_require_the_shape_and_disjoint_outputs() {
        let shape = IndexerShape {
            query_heads: 4,
            key_length: 128,
            block_length: 4,
            block_count: 512,
            context: 4096,
            open_blocks: 1,
        };
        // 1024 blocks: 64 lines of scores, and 128 lines of keys for each.
        assert_eq!(shape.selection_bytes(), 4096);
        assert_eq!(shape.block_key_bytes(), 0x8_0000);
        assert_eq!(shape.open_key_bytes(), 3 * 512);
        assert_eq!(shape.query_elements(), 512);
        let rope_table = DeviceRegion {
            addr: BASE + 0x100_0000,
            size: 4096 * 128 * 4,
        };
        let buffers = IndexAppendBuffers {
            key: BASE,
            query: BASE + 512,
            key_norm: BASE + 0x1000,
            query_norm: BASE + 0x1200,
            rope_table,
            open_keys: BASE + 0x2000,
            block_keys: BASE + 0x10_0000,
            rotated_query: BASE + 0x3000,
        };
        let build = |shape: &IndexerShape, buffers: &IndexAppendBuffers, rotated, position| {
            index_append_args(
                32,
                shape,
                RopeStyle::Interleaved,
                rotated,
                buffers,
                1e-6,
                position,
            )
        };
        let args = build(&shape, &buffers, 128, 4095).unwrap();
        assert_eq!((args.position, args.context), (4095, 4096));
        assert_eq!(f32::from_bits(args.inverse_length_bits), 1.0 / 128.0);
        assert!(is_limit(build(&shape, &buffers, 128, 4096)));
        for rotated in [0, 127, 130] {
            assert!(is_limit(build(&shape, &buffers, rotated, 0)));
        }
        for invalid in [
            IndexerShape {
                block_length: 3,
                ..shape
            },
            IndexerShape {
                block_length: 1,
                ..shape
            },
            IndexerShape {
                block_count: 0,
                ..shape
            },
            IndexerShape {
                query_heads: 0,
                ..shape
            },
            IndexerShape {
                key_length: 100,
                ..shape
            },
            IndexerShape {
                context: 4100,
                ..shape
            },
        ] {
            assert!(is_limit(build(&invalid, &buffers, 16, 0)));
        }
        let mut overlapping = buffers;
        overlapping.open_keys = buffers.query;
        assert!(is_limit(build(&shape, &overlapping, 128, 0)));
        overlapping = buffers;
        overlapping.rotated_query = buffers.block_keys + 0x7_FFC0;
        assert!(is_limit(build(&shape, &overlapping, 128, 0)));
        overlapping = buffers;
        overlapping.rope_table.size -= 4;
        assert!(is_limit(build(&shape, &overlapping, 128, 0)));
        for epsilon in [-1.0, f32::NAN, f32::INFINITY] {
            assert!(is_limit(index_append_args(
                32,
                &shape,
                RopeStyle::Interleaved,
                128,
                &buffers,
                epsilon,
                0
            )));
        }

        let select = BlockSelectBuffers {
            rotated_query: buffers.rotated_query,
            block_keys: buffers.block_keys,
            scores: BASE + 0x4000,
            selection: BASE + 0x5000,
        };
        let scores = block_scores_args(32, &shape, &select, 7).unwrap();
        assert_eq!((scores.block_count, scores.prefetch_lead_bytes), (512, 0));
        assert!(block_select_args(32, &shape, &select, 7).is_ok());
        assert!(is_limit(block_scores_args(32, &shape, &select, 4096)));
        assert!(is_limit(block_select_args(32, &shape, &select, 4096)));
        assert!(is_limit(block_scores_args(0, &shape, &select, 7)));
        assert!(is_limit(block_select_args(64, &shape, &select, 7)));
        let shared = BlockSelectBuffers {
            selection: select.scores + 0xFC0,
            ..select
        };
        assert!(is_limit(block_select_args(32, &shape, &shared, 7)));
        let shared = BlockSelectBuffers {
            scores: select.block_keys,
            ..select
        };
        assert!(is_limit(block_scores_args(32, &shape, &shared, 7)));
    }

    #[test]
    fn scaled_silu_is_in_place_or_disjoint() {
        assert!(scaled_silu_args(32, BASE, BASE, 256, 0.25).is_ok());
        assert!(scaled_silu_args(32, BASE, BASE + 1024, 256, 0.25).is_ok());
        assert!(is_limit(scaled_silu_args(32, BASE, BASE + 64, 256, 0.25)));
        assert!(is_limit(scaled_silu_args(32, BASE, BASE, 260, 0.25)));
        assert!(is_limit(scaled_silu_args(
            32,
            BASE,
            BASE,
            256,
            f32::INFINITY
        )));
    }

    #[test]
    fn program_arguments_place_each_phase_in_its_slot() {
        let header = ProgramArgs {
            operator: DECODE_OPERATOR_PROGRAM,
            n_shires: 2,
            phases: 2,
            advance_prefetch_bytes: 0,
            record: BASE,
            phase_record: BASE + 0x40000,
        };
        let header_bytes = header.as_bytes().len();
        let swiglu = swiglu_args(2, BASE + 0x10000, BASE + 0x20000, 32, 1).unwrap();
        let evict = evict_args(2, BASE + 0x30000, 4096).unwrap();
        let mut phases = [[0_u8; PROGRAM_PHASE_BYTES]; 2];
        phases[0][..32].copy_from_slice(swiglu.as_bytes());
        phases[1][..24].copy_from_slice(evict.as_bytes());
        let bytes = program_args(&header, &phases);
        assert_eq!(bytes.len(), program_args_bytes(2));
        assert_eq!(&bytes[..header_bytes], header.as_bytes());
        assert!(
            bytes[header_bytes..PROGRAM_TABLE_OFFSET]
                .iter()
                .all(|&byte| byte == 0)
        );
        let second = PROGRAM_TABLE_OFFSET + PROGRAM_PHASE_BYTES;
        assert_eq!(
            &bytes[PROGRAM_TABLE_OFFSET..PROGRAM_TABLE_OFFSET + 32],
            swiglu.as_bytes()
        );
        assert_eq!(&bytes[second..second + 24], evict.as_bytes());
        assert!(program_phase_allowed(DecodeOperator::Swiglu.code()));
        assert!(!program_phase_allowed(DecodeOperator::Program.code()));
    }

    #[test]
    fn barrier_probe_validates_shires_counts_epoch_and_buffers() {
        let record = BASE + 0x10000;
        let exchange = BASE + 0x20000;
        assert!(barrier_probe_args(2, 10, 1, record, Some(exchange)).is_ok());
        assert!(barrier_probe_args(2, 10, 1, record, None).is_ok());
        assert!(barrier_probe_args(BARRIER_MAX_SHIRES, 10, 1, record, None).is_ok());
        assert!(is_limit(barrier_probe_args(
            BARRIER_MAX_SHIRES + 1,
            10,
            1,
            record,
            None
        )));
        assert!(is_limit(barrier_probe_args(2, 0, 1, record, None)));
        assert!(is_limit(barrier_probe_args(
            2,
            PROGRAM_MAX_PHASES,
            1,
            record,
            None
        )));
        assert!(is_limit(barrier_probe_args(2, 10, 0, record, None)));
        // The records of 64 workers overlap the exchange lines.
        assert!(is_limit(barrier_probe_args(
            2,
            10,
            1,
            record,
            Some(record + 64 * 63)
        )));
        assert!(is_limit(barrier_probe_args(2, 10, 1, BASE + 32, None)));
    }

    #[test]
    fn f16_conversion_round_trips_every_pattern() {
        for bits in 0..=u16::MAX {
            let value = f32_from_f16_bits(bits);
            if value.is_nan() {
                assert!(f32_from_f16_bits(f16_bits_from_f32(value)).is_nan());
            } else {
                assert_eq!(f16_bits_from_f32(value), bits, "{bits:#06x}");
            }
        }
    }

    #[test]
    fn f16_conversion_decodes_known_values() {
        assert_eq!(f32_from_f16_bits(0x3c00), 1.0);
        assert_eq!(f32_from_f16_bits(0xc000), -2.0);
        assert_eq!(f32_from_f16_bits(0x7bff), 65504.0);
        assert_eq!(f32_from_f16_bits(0x0001), 2.0_f32.powi(-24));
        assert_eq!(f32_from_f16_bits(0x8001), -(2.0_f32.powi(-24)));
        assert_eq!(f32_from_f16_bits(0x0400), 2.0_f32.powi(-14));
        assert_eq!(f32_from_f16_bits(0x7c00), f32::INFINITY);
        assert!(f32_from_f16_bits(0x8000).is_sign_negative());
    }

    #[test]
    fn f16_conversion_rounds_to_nearest_even() {
        let unit = 2.0_f32.powi(-10);
        // Halfway between 1 and the next f16: ties to the even 1.
        assert_eq!(f16_bits_from_f32(1.0 + unit / 2.0), 0x3c00);
        // Halfway above 1 + unit: ties to the even 1 + 2 unit.
        assert_eq!(f16_bits_from_f32(1.0 + 1.5 * unit), 0x3c02);
        // Just above halfway rounds up.
        assert_eq!(f16_bits_from_f32(1.0 + unit / 2.0 + unit / 64.0), 0x3c01);
        // 65520 is halfway between 65504 and 65536 (infinity): ties to even.
        assert_eq!(f16_bits_from_f32(65520.0), 0x7c00);
        assert_eq!(f16_bits_from_f32(65519.0), 0x7bff);
        // Subnormal ties: 2^-25 to zero, 3 2^-25 to 2 2^-24.
        assert_eq!(f16_bits_from_f32(2.0_f32.powi(-25)), 0x0000);
        assert_eq!(f16_bits_from_f32(3.0 * 2.0_f32.powi(-25)), 0x0002);
        // The largest subnormal rounds up into the least normal.
        assert_eq!(
            f16_bits_from_f32(2.0_f32.powi(-14) - 2.0_f32.powi(-26)),
            0x0400
        );
    }

    #[test]
    fn flushing_replaces_subnormals_by_signed_zero() {
        assert_eq!(f16_bits_flushed(1e-6), 0x0000);
        assert_eq!(f16_bits_flushed(-1e-6), 0x8000);
        assert_eq!(f16_bits_flushed(2.0_f32.powi(-14)), 0x0400);
        assert_eq!(f16_round(0.1), f32_from_f16_bits(0x2e66));
    }

    #[test]
    fn packing_places_each_element_at_its_word_and_half() {
        let (rows, cols) = (32_u32, 16_u32);
        let values: Vec<f32> = (0..rows * cols).map(|index| index as f32).collect();
        let words = pack_f16_matrix(rows, cols, &values).unwrap();
        assert_eq!(words.len() as u64 * 4, f16_matrix_bytes(rows, cols));
        for row in 0..rows {
            for column in 0..cols {
                let (word, high) = f16_matrix_word_index(row, column, cols);
                let half = if high {
                    words[word as usize] >> 16
                } else {
                    words[word as usize] & 0xffff
                };
                assert_eq!(
                    f32_from_f16_bits(half as u16),
                    f16_round((row * cols + column) as f32)
                );
            }
        }
        assert!(is_limit(pack_f16_matrix(24, 16, &[0.0; 384])));
        assert!(is_limit(pack_f16_matrix(16, 16, &[0.0; 255])));
    }

    /// A GGUF Q8_0 tensor whose block `(row, block)` has scale bits
    /// `scale(row, block)` and quantised values `(row * cols + column) as
    /// i8`.
    fn q8_0_tensor(rows: u32, cols: u32, scale: impl Fn(u32, u32) -> u16) -> Vec<u8> {
        let mut tensor = Vec::new();
        for row in 0..rows {
            for block in 0..cols / Q8_0_BLOCK_COLUMNS {
                tensor.extend_from_slice(&scale(row, block).to_le_bytes());
                tensor.extend(
                    (0..Q8_0_BLOCK_COLUMNS)
                        .map(|index| (row * cols + block * Q8_0_BLOCK_COLUMNS + index) as u8),
                );
            }
        }
        tensor
    }

    #[test]
    fn q8_0_packing_places_biased_scales_and_quantised_values() {
        let (rows, cols) = (32_u32, 96_u32);
        let scale = |row: u32, block: u32| 0x2000 + (row * 3 + block) as u16;
        let tensor = q8_0_tensor(rows, cols, scale);
        assert_eq!(tensor.len() as u64, q8_0_matrix_bytes(rows, cols));
        let packed = pack_q8_0_matrix(rows, cols, &tensor).unwrap();
        assert_eq!(packed.len(), tensor.len());
        let bias = (1 << Q8_0_SCALE_EXPONENT_BIAS) as f32;
        let block_bytes = Q8_0_BLOCK_BYTES as usize;
        for row in 0..rows {
            for block in 0..cols / Q8_0_BLOCK_COLUMNS {
                let offset = q8_0_scale_byte_offset(row, block, cols) as usize;
                let biased = u16::from_le_bytes([packed[offset], packed[offset + 1]]);
                assert_eq!(
                    f32_from_f16_bits(biased),
                    f32_from_f16_bits(scale(row, block)) * bias
                );
                let start = (row * cols / Q8_0_BLOCK_COLUMNS + block) as usize * block_bytes;
                let gguf_block: &[u8; Q8_0_BLOCK_BYTES as usize] =
                    tensor[start..start + block_bytes].try_into().unwrap();
                for index in 0..Q8_0_BLOCK_COLUMNS {
                    let column = block * Q8_0_BLOCK_COLUMNS + index;
                    let quant = packed[q8_0_quant_byte_offset(row, column, cols) as usize];
                    assert_eq!(quant, (row * cols + column) as u8);
                    // The device product: biased scale times quant, unbiased.
                    let device = f32_from_f16_bits(biased) * f32::from(quant as i8) / bias;
                    assert_eq!(device, q8_0_block_value(gguf_block, index as usize));
                }
            }
        }
    }

    #[test]
    fn q8_0_packing_makes_subnormal_scales_normal_and_rejects_large_ones() {
        let pack_one = |bits: u16| {
            let tensor = q8_0_tensor(16, 32, |_, _| bits);
            pack_q8_0_matrix(16, 32, &tensor).map(|packed| {
                let offset = q8_0_scale_byte_offset(0, 0, 32) as usize;
                u16::from_le_bytes([packed[offset], packed[offset + 1]])
            })
        };
        // The least subnormal, 2^-24, becomes the least normal, 2^-14.
        assert_eq!(pack_one(0x0001).unwrap(), 0x0400);
        assert_eq!(pack_one(0x8001).unwrap(), 0x8400);
        // The largest subnormal stays exact.
        assert_eq!(pack_one(0x03ff).unwrap(), 0x2bfe);
        assert_eq!(pack_one(0x0000).unwrap(), 0x0000);
        assert_eq!(pack_one(0x8000).unwrap(), 0x8000);
        // 64 - 2^-4 is the largest admitted scale; 64, infinity and NaN fail.
        assert_eq!(pack_one(0x53ff).unwrap(), 0x7bff);
        assert!(is_limit(pack_one(0x5400)));
        assert!(is_limit(pack_one(0xd400)));
        assert!(is_limit(pack_one(0x7c00)));
        assert!(is_limit(pack_one(0x7e00)));
    }

    #[test]
    fn q8_0_packing_validates_the_shape_and_length() {
        assert!(is_limit(pack_q8_0_matrix(
            16,
            48,
            &vec![0; q8_0_matrix_bytes(16, 32) as usize * 3 / 2]
        )));
        assert!(is_limit(pack_q8_0_matrix(16, 0, &[])));
        assert!(is_limit(pack_q8_0_matrix(
            24,
            32,
            &vec![0; 24 * Q8_0_BLOCK_BYTES as usize]
        )));
        let bytes = q8_0_matrix_bytes(16, 64) as usize;
        assert!(is_limit(pack_q8_0_matrix(16, 64, &vec![0; bytes - 1])));
        assert!(is_limit(pack_q8_0_matrix(16, 64, &vec![0; bytes + 1])));
        assert!(pack_q8_0_matrix(16, 64, &vec![0; bytes]).is_ok());
    }

    /// A deterministic sequence of pseudo-random bytes (a 64-bit linear
    /// congruential generator, high bits).
    fn pseudo_random_bytes(seed: u64, count: usize) -> Vec<u8> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 56) as u8
            })
            .collect()
    }

    /// A GGUF tensor of `rows x cols / 256` super-blocks of `block_bytes`
    /// pseudo-random bytes, with each f16 factor at the offsets `factors`
    /// replaced by `factor(row, block, index)`.
    fn k_quant_tensor(
        rows: u32,
        cols: u32,
        block_bytes: usize,
        factors: &[usize],
        factor: impl Fn(u32, u32, usize) -> u16,
    ) -> Vec<u8> {
        let blocks = cols / 256;
        let mut tensor = pseudo_random_bytes(
            u64::from(rows) << 32 | u64::from(cols),
            (rows * blocks) as usize * block_bytes,
        );
        for row in 0..rows {
            for block in 0..blocks {
                let start = (row * blocks + block) as usize * block_bytes;
                for (index, &offset) in factors.iter().enumerate() {
                    let bits = factor(row, block, index).to_le_bytes();
                    tensor[start + offset..start + offset + 2].copy_from_slice(&bits);
                }
            }
        }
        tensor
    }

    /// llama.cpp `dequantize_row_q4_K` for one super-block, in its loop order.
    fn dequantise_q4_k_block(block: &[u8; Q4_K_BLOCK_BYTES as usize]) -> Vec<f32> {
        let d = f32_from_f16_bits(u16::from_le_bytes([block[0], block[1]]));
        let min = f32_from_f16_bits(u16::from_le_bytes([block[2], block[3]]));
        let (scales, quants) = (&block[4..16], &block[16..]);
        let mut values = Vec::with_capacity(256);
        for chunk in 0..4 {
            let q = &quants[32 * chunk..32 * chunk + 32];
            let (sc, m) = q4_k_scale_min(scales, 2 * chunk);
            let (d1, m1) = (d * f32::from(sc), min * f32::from(m));
            let (sc, m) = q4_k_scale_min(scales, 2 * chunk + 1);
            let (d2, m2) = (d * f32::from(sc), min * f32::from(m));
            values.extend(q.iter().map(|&byte| d1 * f32::from(byte & 0xf) - m1));
            values.extend(q.iter().map(|&byte| d2 * f32::from(byte >> 4) - m2));
        }
        values
    }

    /// llama.cpp `dequantize_row_q6_K` for one super-block, in its loop order.
    fn dequantise_q6_k_block(block: &[u8; Q6_K_BLOCK_BYTES as usize]) -> Vec<f32> {
        let d = f32_from_f16_bits(u16::from_le_bytes([block[208], block[209]]));
        let mut values = vec![0.0_f32; 256];
        for half in 0..2 {
            let ql = &block[64 * half..];
            let qh = &block[128 + 32 * half..];
            let sc = &block[192 + 8 * half..];
            let y = &mut values[128 * half..];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i8 - 32;
                let q2 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
                y[l] = d * f32::from(sc[is] as i8) * f32::from(q1);
                y[l + 32] = d * f32::from(sc[is + 2] as i8) * f32::from(q2);
                y[l + 64] = d * f32::from(sc[is + 4] as i8) * f32::from(q3);
                y[l + 96] = d * f32::from(sc[is + 6] as i8) * f32::from(q4);
            }
        }
        values
    }

    fn read_word(bytes: &[u8], offset: u64) -> u32 {
        let offset = offset as usize;
        u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
    }

    /// Small normal f16 factors of both signs, and zero.
    fn k_quant_factor(row: u32, block: u32, index: usize) -> u16 {
        match (row + block + index as u32) % 5 {
            0 => 0x0000,
            1 => 0x0001,
            2 => 0x8000 | (0x1800 + row as u16),
            _ => 0x2000 + (7 * row + 3 * block + index as u32) as u16,
        }
    }

    #[test]
    fn q4_k_packing_reproduces_the_reference_values() {
        let (rows, cols) = (32_u32, 512_u32);
        let tensor = k_quant_tensor(rows, cols, 144, &[0, 2], k_quant_factor);
        let packed = pack_q4_k_matrix(rows, cols, &tensor).unwrap();
        assert_eq!(packed.len() as u64, q4_k_matrix_bytes(rows, cols));
        let bias = f64::from(1_u32 << Q4_K_FACTOR_EXPONENT_BIAS);
        for row in 0..rows {
            for block in 0..cols / 256 {
                let start = (row * cols / 256 + block) as usize * 144;
                let gguf: &[u8; 144] = tensor[start..start + 144].try_into().unwrap();
                let reference = dequantise_q4_k_block(gguf);
                // The kernel's view: the factor word assembled from byte c
                // of each chunk word, then 6-bit fields per chunk.
                let chunk_words: Vec<u32> = (0..4)
                    .map(|chunk| {
                        read_word(&packed, q4_k_chunk_word_offset(row, block, chunk, cols))
                    })
                    .collect();
                let factors = chunk_words
                    .iter()
                    .enumerate()
                    .fold(0_u32, |word, (chunk, &s)| word | (s >> 24) << (8 * chunk));
                let d = f64::from(f32_from_f16_bits(factors as u16));
                let negated_dmin = f64::from(f32_from_f16_bits((factors >> 16) as u16));
                for (index, &expected) in reference.iter().enumerate() {
                    assert_eq!(q4_k_block_value(gguf, index), expected);
                    let (chunk, high) = (index / 64, index % 64 >= 32);
                    let s = chunk_words[chunk];
                    let field = |shift: u32| f64::from((s >> shift) & 63);
                    let (scale, minimum) = if high {
                        (field(6), field(18))
                    } else {
                        (field(0), field(12))
                    };
                    let byte = packed[q4_k_quant_byte_offset(
                        row,
                        block,
                        (32 * chunk + index % 32) as u32,
                        cols,
                    ) as usize];
                    let quant = f64::from(if high { byte >> 4 } else { byte & 0xf });
                    let device = (d * scale * quant + negated_dmin * minimum) / bias;
                    // Exact in f64; the reference rounds once or twice in f32.
                    let tolerance = f64::from(expected.abs()) * 1.0e-6 + 1.0e-30;
                    assert!(
                        (device - f64::from(expected)).abs() <= tolerance,
                        "({row}, {block}, {index}): {device} against {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn q6_k_packing_reproduces_the_reference_values() {
        let (rows, cols) = (32_u32, 512_u32);
        let tensor = k_quant_tensor(rows, cols, 210, &[208], k_quant_factor);
        let packed = pack_q6_k_matrix(rows, cols, &tensor).unwrap();
        assert_eq!(packed.len() as u64, q6_k_matrix_bytes(rows, cols));
        let bias = f64::from(1_u32 << Q6_K_FACTOR_EXPONENT_BIAS);
        for row in 0..rows {
            for block in 0..cols / 256 {
                let start = (row * cols / 256 + block) as usize * 210;
                let gguf: &[u8; 210] = tensor[start..start + 210].try_into().unwrap();
                let reference = dequantise_q6_k_block(gguf);
                let offset = q6_k_factor_byte_offset(row, block, cols) as usize;
                let d = f64::from(f32_from_f16_bits(u16::from_le_bytes([
                    packed[offset],
                    packed[offset + 1],
                ])));
                for group in 0..16 {
                    let scale = packed[q6_k_scale_byte_offset(row, block, group, cols) as usize];
                    let words: Vec<u32> = (0..3)
                        .map(|word| {
                            read_word(
                                &packed,
                                q6_k_quant_word_offset(row, block, group, word, cols),
                            )
                        })
                        .collect();
                    // The kernel's extraction: shifts with sign extension.
                    let mut values: Vec<i32> = (0..15)
                        .map(|within| {
                            let word = words[within / 5] as i32;
                            (word << (26 - 6 * (within % 5))) >> 26
                        })
                        .collect();
                    values.push(
                        (words[0] >> 30) as i32
                            | ((words[1] >> 30) as i32) << 2
                            | ((words[2] as i32) >> 30) << 4,
                    );
                    for (within, &value) in values.iter().enumerate() {
                        let index = 16 * group as usize + within;
                        let expected = reference[index];
                        assert_eq!(q6_k_block_value(gguf, index), expected);
                        assert_eq!(value, i32::from(q6_k_block_quant(gguf, index)) - 32);
                        let device = d * f64::from(scale as i8) * f64::from(value) / bias;
                        let tolerance = f64::from(expected.abs()) * 1.0e-6 + 1.0e-30;
                        assert!(
                            (device - f64::from(expected)).abs() <= tolerance,
                            "({row}, {block}, {index}): {device} against {expected}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn k_quant_packing_biases_the_factors_and_rejects_large_ones() {
        let q4_k_factors = |d: u16, dmin: u16| {
            let tensor = k_quant_tensor(
                16,
                256,
                144,
                &[0, 2],
                |_, _, index| {
                    if index == 0 { d } else { dmin }
                },
            );
            pack_q4_k_matrix(16, 256, &tensor).map(|packed| {
                (0..4).fold(0_u32, |word, chunk| {
                    word | (read_word(&packed, q4_k_chunk_word_offset(0, 0, chunk, 256)) >> 24)
                        << (8 * chunk)
                })
            })
        };
        // d is stored biased, dmin negated and biased.
        assert_eq!(q4_k_factors(0x0001, 0x0001).unwrap(), 0x8400_0400);
        assert_eq!(q4_k_factors(0x3c00, 0x0000).unwrap(), 0x8000_6400);
        assert_eq!(q4_k_factors(0x53ff, 0x8400).unwrap(), 0x2c00_7bff);
        assert!(is_limit(q4_k_factors(0x5400, 0)));
        assert!(is_limit(q4_k_factors(0, 0xd400)));
        assert!(is_limit(q4_k_factors(0x7e00, 0)));
        let q6_k_factor = |d: u16| {
            let tensor = k_quant_tensor(16, 256, 210, &[208], |_, _, _| d);
            pack_q6_k_matrix(16, 256, &tensor).map(|packed| {
                let offset = q6_k_factor_byte_offset(0, 0, 256) as usize;
                u16::from_le_bytes([packed[offset], packed[offset + 1]])
            })
        };
        assert_eq!(q6_k_factor(0x0001).unwrap(), 0x0400);
        assert_eq!(q6_k_factor(0x8001).unwrap(), 0x8400);
        assert!(is_limit(q6_k_factor(0x5400)));
        assert!(is_limit(q6_k_factor(0x7c00)));
    }

    #[test]
    fn k_quant_packing_validates_the_shape_and_length() {
        for (pack, block_bytes) in [
            (
                pack_q4_k_matrix as fn(u32, u32, &[u8]) -> Result<Vec<u8>>,
                144_usize,
            ),
            (pack_q6_k_matrix, 210),
        ] {
            let zeros = |blocks: usize| vec![0_u8; blocks * block_bytes];
            assert!(pack(16, 256, &zeros(16)).is_ok());
            assert!(pack(16, 512, &zeros(32)).is_ok());
            assert!(is_limit(pack(16, 128, &zeros(8))));
            assert!(is_limit(pack(16, 384, &zeros(24))));
            assert!(is_limit(pack(16, 0, &[])));
            assert!(is_limit(pack(24, 256, &zeros(24))));
            assert!(is_limit(pack(16, 256, &zeros(15))));
            assert!(is_limit(pack(16, 256, &zeros(17))));
        }
    }

    #[test]
    fn rope_table_holds_cosine_then_sine() {
        let table = rope_table(&[1.0, 0.5], 3);
        assert_eq!(table.len(), 12);
        let index = crate::abi::rope_table_index(2, 1, 4) as usize;
        assert_eq!(table[index], 1.0_f32.cos());
        assert_eq!(table[index + 1], 1.0_f32.sin());
    }

    #[test]
    fn split_policy_fills_the_workers_of_small_products() {
        // Qwen2.5 0.5B on 32 shires (1024 workers).
        assert_eq!(matvec_split_columns(896, 4864, 32), 304);
        assert_eq!(matvec_split_columns(896, 896, 32), 128);
        assert_eq!(matvec_split_columns(1152, 896, 32), 128);
        // Bandwidth-saturating (608 row groups): unsplit.
        assert_eq!(matvec_split_columns(9728, 896, 32), 896);
        assert_eq!(matvec_split_columns(16 * 513, 896, 32), 896);
        // Up to the threshold: as many splits as fit one round.
        assert_eq!(matvec_split_columns(16 * 512, 896, 32), 448);
        assert_eq!(matvec_split_columns(16 * 300, 896, 32), 304);
        // Whole rounds of row groups: unsplit.
        assert_eq!(matvec_split_columns(16 * 1024, 896, 32), 896);
        assert_eq!(matvec_split_columns(512, 896, 1), 896);
        // More row groups than workers: the 280 groups after the 9216
        // whole ones are split three ways.
        assert_eq!(matvec_split_columns(151_936, 896, 32), 304);
        // Invalid shapes are left to the argument builders.
        assert_eq!(matvec_split_columns(0, 896, 32), 896);
        assert_eq!(matvec_split_columns(896, 896, 0), 896);
    }

    #[test]
    fn split_policy_follows_the_combination_of_the_partial_sums() {
        // The stream mixers of a 35B-parameter model: 40 and 32 splits,
        // combined in two levels by the matrix-vector product, against 19
        // and 20 added by one worker in the matrix-matrix product.
        let (f16, q8_0) = (MatrixFormat::F16, MatrixFormat::Q8_0);
        assert_eq!(f16.split_columns(272, 8192, 32), 208);
        assert_eq!(q8_0.split_columns(272, 8192, 32), 256);
        assert_eq!(f16.matmul_split_columns(272, 8192, 32), 432);
        assert_eq!(q8_0.matmul_split_columns(272, 8192, 32), 416);
        // At most eight splits: one rule for both.
        for (rows, cols) in [(896, 896), (2048, 4096), (8192, 256), (4864, 896)] {
            assert_eq!(
                f16.split_columns(rows, cols, 32),
                f16.matmul_split_columns(rows, cols, 32)
            );
        }
        for splits in 1..=u64::from(MATVEC_COMBINE_FAN_IN) {
            assert_eq!(two_level_combine_cost(splits), serial_combine_cost(splits));
        }
        assert_eq!(two_level_combine_cost(9), 8 * 32);
        assert_eq!(two_level_combine_cost(40), 11 * 32);
    }

    #[test]
    fn q8_0_split_policy_divides_whole_blocks() {
        let format = MatrixFormat::Q8_0;
        // Qwen2.5 0.5B on 32 shires, as calibrated on aifoundry3.
        assert_eq!(format.split_columns(896, 896, 32), 128);
        assert_eq!(format.split_columns(1152, 896, 32), 128);
        assert_eq!(format.split_columns(896, 4864, 32), 320);
        assert_eq!(format.matmul_split_columns(896, 4864, 32), 288);
        assert_eq!(format.split_columns(9728, 896, 32), 896);
        assert_eq!(format.split_columns(512, 896, 1), 896);
        for n_shires in [1, 2, 7, 32] {
            let workers = n_shires * MINIONS_PER_SHIRE;
            for rows in (16..=4096).step_by(16 * 7) {
                for cols in [32, 64, 96, 896, 1152, 4864, 18_944] {
                    let columns = format.split_columns(rows, cols, n_shires);
                    assert!(columns.is_multiple_of(32) && columns > 0 && columns <= cols);
                    let splits = matvec_splits(cols, columns);
                    let split_rows = rows - 16 * matvec_whole_groups(rows, n_shires);
                    if splits > 1 {
                        assert!((split_rows / 16) * splits <= workers);
                    }
                    assert!(
                        matvec_workspace_bytes(split_rows, splits)
                            <= matvec_split_workspace_capacity(n_shires)
                    );
                }
            }
        }
        // The k-quant formats divide whole super-blocks.
        for format in [MatrixFormat::Q4_K, MatrixFormat::Q6_K] {
            assert_eq!(format.columns_granularity(), 256);
            for n_shires in [1, 2, 7, 32] {
                let workers = n_shires * MINIONS_PER_SHIRE;
                for rows in [256, 1536, 2048, 4096, 8960, 14_336] {
                    for cols in [256, 512, 1536, 4096, 8960, 14_336] {
                        let columns = format.split_columns(rows, cols, n_shires);
                        assert!(columns.is_multiple_of(256) && columns > 0 && columns <= cols);
                        let splits = matvec_splits(cols, columns);
                        let split_rows = rows - 16 * matvec_whole_groups(rows, n_shires);
                        if splits > 1 {
                            assert!((split_rows / 16) * splits <= workers);
                        }
                    }
                }
            }
        }
        // The f16 format follows the free function.
        for (rows, cols) in [(896, 4864), (896, 896), (1152, 896), (9728, 896)] {
            assert_eq!(
                MatrixFormat::F16.split_columns(rows, cols, 32),
                matvec_split_columns(rows, cols, 32)
            );
        }
    }

    #[test]
    fn q8_0_matvec_arguments_select_the_operator_and_whole_blocks() {
        let (rows, cols) = (64, 96);
        let (weights, input, output) = (BASE, BASE + 0x10000, BASE + 0x20000);
        let matrix = DeviceMatrix::q8_0(weights);
        let args = matvec_args(2, matrix, input, None, output, rows, cols).unwrap();
        assert_eq!(args.operator, DECODE_OPERATOR_MATVEC_Q8_0);
        assert_eq!(
            MatrixFormat::of_operator(args.operator),
            Some(MatrixFormat::Q8_0)
        );
        assert_eq!(
            matvec_args(
                2,
                DeviceMatrix::f16(weights),
                input,
                None,
                output,
                rows,
                cols
            )
            .unwrap()
            .operator,
            DECODE_OPERATOR_MATVEC_F16
        );
        assert_eq!(matrix.offset(64).address, weights + 64);
        assert_eq!(matrix.offset(64).format, MatrixFormat::Q8_0);
        // Columns of an f16 matrix that are not whole Q8_0 blocks.
        assert!(is_limit(matvec_args(
            2, matrix, input, None, output, rows, 80
        )));
        // The output may not overlap the Q8_0 weights' extent.
        let last_weight_line = weights + q8_0_matrix_bytes(rows, cols) - 64;
        assert!(is_limit(matvec_args(
            2,
            matrix,
            input,
            None,
            last_weight_line,
            rows,
            cols
        )));
        let workspace = DeviceRegion {
            addr: BASE + 0x30000,
            size: matvec_workspace_bytes(rows, 3),
        };
        let split = MatvecSplit {
            whole_groups: 0,
            columns: 32,
            epoch: 7,
            workspace,
        };
        let split_args = split_matvec_args(args, split).unwrap();
        assert_eq!(
            (split_args.operator, split_args.split_columns),
            (DECODE_OPERATOR_MATVEC_Q8_0, 32)
        );
        // The split keeps the prefetch lead, which is zero by default.
        assert_eq!(split_args.prefetch_lead_bytes, 0);
        let prefetched = MatvecArgs {
            prefetch_lead_bytes: 1024,
            ..args
        };
        assert_eq!(
            split_matvec_args(prefetched, split)
                .unwrap()
                .prefetch_lead_bytes,
            1024
        );
        // Sixteen columns divide an f16 matrix but not Q8_0 blocks.
        assert!(is_limit(split_matvec_args(
            args,
            MatvecSplit {
                columns: 16,
                ..split
            }
        )));
        assert!(is_limit(split_matvec_args(
            args,
            MatvecSplit {
                columns: 48,
                ..split
            }
        )));
        let not_a_product = MatvecArgs {
            operator: DECODE_OPERATOR_RMS_NORM,
            ..args
        };
        assert!(is_limit(split_matvec_args(not_a_product, split)));
    }

    #[test]
    fn k_quant_matvec_arguments_select_the_operator_and_whole_super_blocks() {
        let (rows, cols) = (64, 512);
        let (weights, input, output) = (BASE, BASE + 0x100000, BASE + 0x200000);
        for (matrix, operator, bytes) in [
            (
                DeviceMatrix::q4_k(weights),
                DECODE_OPERATOR_MATVEC_Q4_K,
                q4_k_matrix_bytes(rows, cols),
            ),
            (
                DeviceMatrix::q6_k(weights),
                DECODE_OPERATOR_MATVEC_Q6_K,
                q6_k_matrix_bytes(rows, cols),
            ),
        ] {
            let args = matvec_args(2, matrix, input, None, output, rows, cols).unwrap();
            assert_eq!(args.operator, operator);
            assert_eq!(MatrixFormat::of_operator(operator), Some(matrix.format));
            assert_eq!(matrix.format.operator().code(), operator);
            assert_eq!(matrix.format.matrix_bytes(rows, cols), bytes);
            assert!(is_limit(matvec_args(
                2, matrix, input, None, output, rows, 384
            )));
            let last_weight_line = weights + bytes - 64;
            assert!(is_limit(matvec_args(
                2,
                matrix,
                input,
                None,
                last_weight_line,
                rows,
                cols
            )));
            let workspace = DeviceRegion {
                addr: BASE + 0x300000,
                size: matvec_workspace_bytes(rows, 2),
            };
            let split = MatvecSplit {
                whole_groups: 0,
                columns: 256,
                epoch: 7,
                workspace,
            };
            assert_eq!(split_matvec_args(args, split).unwrap().split_columns, 256);
            assert!(is_limit(split_matvec_args(
                args,
                MatvecSplit {
                    columns: 128,
                    ..split
                }
            )));
        }
    }

    #[test]
    fn split_policy_respects_the_workspace_capacity() {
        for n_shires in [1, 2, 7, 32] {
            let workers = n_shires * MINIONS_PER_SHIRE;
            for rows in (16..=4096).step_by(16 * 7) {
                for cols in [16, 32, 48, 896, 1000, 4864, 18_944] {
                    let cols = cols / 16 * 16;
                    let columns = matvec_split_columns(rows, cols, n_shires);
                    assert!(columns.is_multiple_of(16) && columns > 0 && columns <= cols);
                    let splits = matvec_splits(cols, columns);
                    let split_rows = rows - 16 * matvec_whole_groups(rows, n_shires);
                    if splits > 1 {
                        assert!(split_rows / 16 <= MATVEC_SATURATION_GROUPS);
                        assert!((split_rows / 16) * splits <= workers);
                    }
                    assert!(
                        matvec_workspace_bytes(split_rows, splits)
                            <= matvec_split_workspace_capacity(n_shires)
                    );
                }
            }
        }
    }

    #[test]
    fn last_round_policy_splits_only_the_partial_round() {
        use MatvecSplitPolicy::{Auto, Columns, LastRound, Unsplit};
        let q4_k = MatrixFormat::Q4_K;
        // 28672 x 4096: Auto leaves the 768 row groups of the last round
        // unsplit, so the product is unsplit; LastRound(1024) splits them in
        // four, 3072 items, three per worker, within the workspace.
        assert_eq!(Auto.split(q4_k, 28_672, 4096, 32), (1024, 4096));
        assert_eq!(LastRound(1024).split(q4_k, 28_672, 4096, 32), (1024, 1024));
        let split_items = (28_672 / 16 - 1024) * matvec_splits(4096, 1024);
        assert_eq!(split_items, 3 * 1024);
        assert!(split_items <= 32 * MINIONS_PER_SHIRE * MATVEC_SPLIT_ITEMS_PER_WORKER);
        assert_eq!(Columns(1024).split(q4_k, 28_672, 4096, 32), (0, 1024));
        assert_eq!(Unsplit.split(q4_k, 28_672, 4096, 32), (0, 4096));
        // Wider than the product, or with no partial round: unsplit.
        assert_eq!(LastRound(8192).split(q4_k, 28_672, 4096, 32), (1024, 4096));
        assert_eq!(LastRound(256).split(q4_k, 16_384, 1536, 32).0, 1024);
        // 17920 x 1536: Auto already splits the 96 row groups of the last
        // round in six of 256 columns.
        assert_eq!(Auto.split(q4_k, 17_920, 1536, 32), (1024, 256));
        assert_eq!(LastRound(256).split(q4_k, 17_920, 1536, 32), (1024, 256));
    }

    #[test]
    fn whole_groups_fill_complete_rounds() {
        assert_eq!(matvec_whole_groups(16 * 1023, 32), 0);
        assert_eq!(matvec_whole_groups(16 * 1024, 32), 1024);
        assert_eq!(matvec_whole_groups(17_920, 32), 1024);
        assert_eq!(matvec_whole_groups(151_936, 32), 9216);
        assert_eq!(matvec_whole_groups(16 * 100, 1), 96);
        assert_eq!(matvec_whole_groups(17_920, 0), 0);
        // The Qwen2.5 1.5B gate and up projection on 32 shires: 1024 whole
        // row groups, then 96 split six ways, a cost of 256 + 16 columns
        // against 512 + 32 for three splits.
        assert_eq!(MatrixFormat::Q4_K.split_columns(17_920, 1536, 32), 256);
        assert_eq!(MatrixFormat::Q6_K.split_columns(17_920, 1536, 32), 256);
        assert_eq!(MatrixFormat::Q4_K.split_columns(16_384, 1536, 32), 1536);
    }

    /// The product of `rows x cols` f16 weights at `BASE`, divided as the
    /// launcher divides it, with its input at `input` and output at `output`.
    fn automatic_product(
        rows: u32,
        cols: u32,
        input: u64,
        output: u64,
        workspace: DeviceRegion,
    ) -> ProgramProduct {
        let args = matvec_f16_args(32, BASE, input, None, output, rows, cols).unwrap();
        let (whole_groups, columns) =
            MatvecSplitPolicy::Auto.split(MatrixFormat::F16, rows, cols, 32);
        let split = MatvecSplit {
            whole_groups,
            columns,
            epoch: 1,
            workspace,
        };
        ProgramProduct::of_matrix(split_matvec_args(args, split).unwrap())
    }

    #[test]
    fn joined_products_occupy_consecutive_workers_and_workspaces() {
        const OUTPUTS: u64 = BASE + (1 << 32);
        const INPUT: u64 = BASE + (2 << 32);
        let workspace = DeviceRegion {
            addr: BASE + (3 << 32),
            size: matvec_split_workspace_capacity(32),
        };
        let product = |rows, output| automatic_product(rows, 2048, INPUT, output, workspace);
        // 768 whole row groups leave 256 of 1024 workers idle.
        let first = product(12288, OUTPUTS);
        assert_eq!(product_items(&first.args), (768, 0));
        let second = product(64, OUTPUTS + 0x10_0000);
        let (second_items, second_bytes) = product_items(&second.args);
        assert!(second_items <= 256 && second_bytes > 0);
        let mut group = vec![first];
        let second = join_product(&mut group, second, workspace, 32).unwrap();
        assert_eq!(second.args.first_worker, 768);
        assert_eq!(second.args.workspace, workspace.addr);
        // The workers continue from the last of the preceding product, beyond
        // the end of the launch if necessary.
        group.push(second);
        let third = product(12288, OUTPUTS + 0x20_0000);
        let third = join_product(&mut group, third, workspace, 32).unwrap();
        assert_eq!(third.args.first_worker, 768 + second_items);
        group.push(third);
        let fourth = product(64, OUTPUTS + 0x30_0000);
        let fourth = join_product(&mut group, fourth, workspace, 32).unwrap();
        assert_eq!(fourth.args.first_worker, 768 + second_items - 256);
        assert_eq!(fourth.args.workspace, workspace.addr + second_bytes);
        // Every product but the last is joined to its successor, and none
        // depends on another.
        assert!(
            group
                .iter()
                .all(|product| product.args.links == MATVEC_JOINS_NEXT)
        );
        assert_eq!(fourth.args.links, 0);
    }

    #[test]
    fn products_are_joined_only_if_independent_and_within_the_workspace() {
        const OUTPUTS: u64 = BASE + (1 << 32);
        const INPUT: u64 = BASE + (2 << 32);
        let workspace = DeviceRegion {
            addr: BASE + (3 << 32),
            size: matvec_split_workspace_capacity(32),
        };
        let first = automatic_product(64, 2048, INPUT, OUTPUTS, workspace);
        let joins = |second, workspace| {
            let mut group = [first];
            let joined = join_product(&mut group, second, workspace, 32).is_some();
            // A product that is not joined leaves the others unchanged.
            assert_eq!(group[0] != first, joined);
            joined
        };
        let second = automatic_product(64, 2048, INPUT, OUTPUTS + 0x1000, workspace);
        assert!(joins(second, workspace));
        assert!(join_product(&mut [], second, workspace, 32).is_none());
        // The second reads or overwrites what the first writes, or writes what
        // the first reads.
        let reads_output = automatic_product(64, 2048, OUTPUTS, OUTPUTS + 0x10000, workspace);
        assert!(!joins(reads_output, workspace));
        assert!(!joins(
            automatic_product(64, 2048, INPUT, OUTPUTS, workspace),
            workspace
        ));
        let writes_input = automatic_product(64, 2048, OUTPUTS + 0x10000, INPUT, workspace);
        assert!(!joins(writes_input, workspace));
        // A workspace that holds the partial sums of either but not of both.
        let (_, bytes) = product_items(&first.args);
        let short = DeviceRegion {
            size: 2 * bytes - 1,
            ..workspace
        };
        assert!(!joins(second, short));
    }

    #[test]
    fn a_product_that_adds_the_output_of_the_preceding_one_awaits_its_lines() {
        const OUTPUTS: u64 = BASE + (1 << 32);
        const INPUT: u64 = BASE + (2 << 32);
        const RESIDUAL: u64 = OUTPUTS + 0x10_0000;
        let workspace = DeviceRegion {
            addr: BASE + (3 << 32),
            size: matvec_split_workspace_capacity(32),
        };
        let product = |rows, addend, output| {
            let mut product = automatic_product(rows, 2048, INPUT, output, workspace);
            product.args.addend = addend;
            product
        };
        let first = product(64, RESIDUAL, OUTPUTS);
        let (items, bytes) = product_items(&first.args);
        let flags = matvec_line_flags_bytes(64);
        // The output is separate, or replaces the addend or that of the first.
        for output in [OUTPUTS + 0x1000, OUTPUTS, RESIDUAL] {
            let mut group = [first];
            let second = product(64, OUTPUTS, output);
            let second = join_product(&mut group, second, workspace, 32).unwrap();
            let raises = group[0].args;
            assert_eq!(raises.links, MATVEC_JOINS_NEXT | MATVEC_RAISES_LINE_FLAGS);
            assert_eq!(second.args.links, MATVEC_AWAITS_LINE_FLAGS);
            // The flags are the second lines of slots between the workspaces.
            assert_eq!(raises.line_flags, workspace.addr + bytes + 64);
            assert_eq!(second.args.line_flags, raises.line_flags);
            assert_eq!(second.args.workspace, workspace.addr + bytes + flags);
            assert_eq!(second.args.first_worker, items);
            assert_eq!(second.args.epoch, raises.epoch);

            // A third may not await the second, which awaits the first, but
            // may be independent of both.
            let mut group = [group[0], second];
            let third = product(64, output, OUTPUTS + 0x2000);
            assert!(join_product(&mut group, third, workspace, 32).is_none());
            let third = product(64, 0, OUTPUTS + 0x2000);
            let third = join_product(&mut group, third, workspace, 32).unwrap();
            assert_eq!(third.args.workspace, second.args.workspace + bytes);
            assert_eq!(
                group[1].args.links,
                MATVEC_JOINS_NEXT | MATVEC_AWAITS_LINE_FLAGS
            );
        }

        // Unsplit products receive an epoch for the flags.
        let mut group = [product(16384, 0, OUTPUTS)];
        assert_eq!(product_items(&group[0].args), (1024, 0));
        group[0].args.epoch = 0;
        let mut second = product(16384, OUTPUTS, OUTPUTS);
        second.args.epoch = 0;
        let second = join_product(&mut group, second, workspace, 32).unwrap();
        assert_ne!(second.args.epoch, 0);
        assert_eq!(second.args.epoch, group[0].args.epoch);

        let joins = |second, workspace| join_product(&mut [first], second, workspace, 32).is_some();
        // An addend that is another part of the output, or an output that
        // overlaps the addend of the first product at other lines.
        assert!(!joins(product(32, OUTPUTS, OUTPUTS + 0x1000), workspace));
        assert!(!joins(
            product(64, OUTPUTS + 64, OUTPUTS + 0x1000),
            workspace
        ));
        assert!(!joins(product(64, OUTPUTS, RESIDUAL + 64), workspace));
        // The addend may be the output, but the input may not.
        let mut reads = product(64, OUTPUTS, OUTPUTS + 0x1000);
        reads.args.input = OUTPUTS;
        assert!(!joins(reads, workspace));
        // A workspace without room for the flags.
        let short = DeviceRegion {
            size: 2 * bytes + flags - 1,
            ..workspace
        };
        assert!(!joins(product(64, OUTPUTS, OUTPUTS), short));
        // The routing record and every matrix of a routed product count.
        let mut routed = product(64, 0, OUTPUTS + 0x1000);
        routed.routing = Some(OUTPUTS);
        assert!(!joins(routed, workspace));
        routed.routing = None;
        routed.weights_bytes = OUTPUTS - BASE + 1;
        assert!(!joins(routed, workspace));
    }

    #[test]
    fn pools_claim_whole_blocks_of_equal_splits() {
        // Products of two splits per row group, one for each worker.
        let product = |rows, cols, split_columns| MatvecArgs {
            split_columns,
            ..matvec_f16_args(32, BASE, BASE, None, BASE + 0x1000_0000, rows, cols).unwrap()
        };
        let columns = |percent, chunks, format, args: &MatvecArgs| {
            MatvecPool { percent, chunks }.chunk_columns(args, format)
        };
        let args = product(8192, 2048, 1024);
        assert_eq!(columns(25, 1, MatrixFormat::F16, &args), 256);
        assert_eq!(columns(25, 3, MatrixFormat::F16, &args), 80);
        assert_eq!(columns(25, 3, MatrixFormat::Q8_0, &args), 96);
        assert_eq!(columns(25, 1, MatrixFormat::Q4_K, &args), 256);
        // At least one block per chunk, but never the whole of a split.
        assert_eq!(columns(25, 3, MatrixFormat::Q4_K, &args), 256);
        assert_eq!(columns(25, 7, MatrixFormat::Q4_K, &args), 0);
        assert_eq!(MatvecPool::NONE.chunk_columns(&args, MatrixFormat::F16), 0);
        // Half of the workers have no item: the pool includes their load.
        let args = product(4096, 2048, 1024);
        assert_eq!(columns(25, 1, MatrixFormat::F16, &args), 640);
        // Splits of unequal width, whole groups, more items than workers.
        assert_eq!(
            columns(25, 1, MatrixFormat::F16, &product(272, 8192, 208)),
            0
        );
        let whole = MatvecArgs {
            whole_groups: 1,
            ..args
        };
        assert_eq!(columns(25, 1, MatrixFormat::F16, &whole), 0);
        assert_eq!(
            columns(25, 1, MatrixFormat::F16, &product(16_384, 2048, 1024)),
            0
        );
    }

    #[test]
    fn pools_are_encoded_in_the_links_and_occupy_a_counter_per_shire() {
        for (chunks, columns) in [(1, 16), (3, 256), (7, 255 * 16)] {
            let links = matvec_pool_links(chunks, columns) | MATVEC_SPREADS_ITEMS;
            assert_eq!(matvec_pool(links), (chunks, columns));
        }
        assert_eq!(
            matvec_pool(MATVEC_JOINS_NEXT | MATVEC_SPREADS_ITEMS),
            (0, 0)
        );
        assert_eq!(matvec_pool_links(0, 256), 0);
        let args = MatvecArgs {
            split_columns: 128,
            links: matvec_pool_links(3, 16),
            ..matvec_f16_args(2, BASE, BASE, None, BASE + 0x10_0000, 32, 256).unwrap()
        };
        // Two row groups of two splits, each split of four parts.
        assert_eq!(
            product_items(&args),
            (4, matvec_workspace_bytes(32, 8) + 2 * MATVEC_SLOT_BYTES)
        );
    }

    #[test]
    fn split_arguments_size_the_workspace_for_the_split_row_groups() {
        let (rows, cols) = (160, 96);
        let (weights, input, output) = (BASE, BASE + 0x10000, BASE + 0x20000);
        let args = matvec_f16_args(2, weights, input, Some(output), output, rows, cols).unwrap();
        // Eight whole row groups, then two split three ways.
        let workspace = DeviceRegion {
            addr: BASE + 0x30000,
            size: matvec_workspace_bytes(32, 3),
        };
        let split = MatvecSplit {
            whole_groups: 8,
            columns: 32,
            epoch: 7,
            workspace,
        };
        let split_args = split_matvec_f16_args(args, split).unwrap();
        assert_eq!(
            (
                split_args.whole_groups,
                split_args.split_columns,
                split_args.workspace
            ),
            (8, 32, workspace.addr)
        );
        // Three split row groups need more workspace.
        assert!(is_limit(split_matvec_f16_args(
            args,
            MatvecSplit {
                whole_groups: 7,
                ..split
            }
        )));
        // More whole groups than row groups are rejected; all of them is
        // the unsplit product.
        assert!(is_limit(split_matvec_f16_args(
            args,
            MatvecSplit {
                whole_groups: 11,
                ..split
            }
        )));
        let whole = split_matvec_f16_args(
            args,
            MatvecSplit {
                whole_groups: 10,
                ..split
            },
        )
        .unwrap();
        assert_eq!(
            (whole.whole_groups, whole.split_columns, whole.workspace),
            (0, cols, 0)
        );
    }

    #[test]
    fn matmul_arguments_are_validated() {
        let (rows, cols, tokens) = (64, 96, 5);
        let weights = DeviceMatrix::f16(BASE);
        let input = TokenVectors::packed(BASE + 0x10000, cols).unwrap();
        let output = TokenVectors::packed(BASE + 0x20000, rows).unwrap();
        let args = |input, addend, output, tokens| {
            matmul_args(2, weights, input, addend, output, (rows, cols), tokens)
        };
        let valid = args(input, Some(output), output, tokens).unwrap();
        assert_eq!(
            (valid.input_stride, valid.addend_stride, valid.output_stride),
            (384, 256, 256)
        );
        assert_eq!((valid.split_columns, valid.workspace), (cols, 0));
        let shared = TokenVectors::shared(BASE + 0x30000);
        assert_eq!(
            args(input, Some(shared), output, tokens)
                .unwrap()
                .addend_stride,
            0
        );
        assert!(args(input, None, output, MATMUL_MAX_TOKENS).is_ok());
        assert!(is_limit(args(input, None, output, 0)));
        assert!(is_limit(args(input, None, output, MATMUL_MAX_TOKENS + 1)));
        // Neither the input nor the output admits a shared vector, nor a
        // stride that is less than a vector or not of whole lines.
        assert!(is_limit(args(
            TokenVectors::shared(input.address),
            None,
            output,
            2
        )));
        assert!(is_limit(args(
            input,
            None,
            TokenVectors::shared(output.address),
            2
        )));
        for stride_bytes in [320, 400] {
            let input = TokenVectors {
                stride_bytes,
                ..input
            };
            assert!(is_limit(args(input, None, output, tokens)));
        }
        // The vector of the last token reaches into the output.
        let near = TokenVectors {
            address: output.address - 4 * 384,
            ..input
        };
        assert!(args(near, None, output, 4).is_ok());
        assert!(is_limit(args(near, None, output, 5)));
        // An addend within the output is not the output itself.
        let within = TokenVectors::shared(output.address);
        assert!(is_limit(args(input, Some(within), output, tokens)));
    }

    #[test]
    fn matmul_splits_require_a_sufficient_disjoint_workspace() {
        let (rows, cols, tokens) = (64, 96, 5);
        let args = |n_shires| {
            matmul_args(
                n_shires,
                DeviceMatrix::f16(BASE),
                TokenVectors::packed(BASE + 0x10000, cols).unwrap(),
                None,
                TokenVectors::packed(BASE + 0x20000, rows).unwrap(),
                (rows, cols),
                tokens,
            )
            .unwrap()
        };
        let workspace = DeviceRegion {
            addr: BASE + 0x30000,
            size: matmul_workspace_bytes(rows - 16, tokens, 3),
        };
        assert_eq!(workspace.size, 3 * 5 * 3 * 64);
        let split = split_matmul_args(args(2), 1, 32, workspace).unwrap();
        assert_eq!(
            (split.whole_groups, split.split_columns, split.workspace),
            (1, 32, workspace.addr)
        );
        // One split, or no split row group, uses no workspace.
        for (whole_groups, split_columns) in [(0, 96), (0, 128), (4, 32)] {
            let whole = split_matmul_args(args(2), whole_groups, split_columns, workspace);
            assert_eq!(whole.unwrap(), args(2));
        }
        assert!(is_limit(split_matmul_args(args(2), 0, 32, workspace)));
        assert!(is_limit(split_matmul_args(args(2), 5, 32, workspace)));
        assert!(is_limit(split_matmul_args(args(2), 1, 24, workspace)));
        assert!(is_limit(split_matmul_args(args(33), 1, 32, workspace)));
        let last_output_line = DeviceRegion {
            addr: BASE + 0x20000 + 5 * 256 - 64,
            ..workspace
        };
        assert!(is_limit(split_matmul_args(
            args(2),
            1,
            32,
            last_output_line
        )));
    }

    #[test]
    fn matmul_capacity_covers_the_automatic_splits() {
        for n_shires in [1, 8, 32] {
            for format in [MatrixFormat::F16, MatrixFormat::Q8_0, MatrixFormat::Q4_K] {
                for (rows, cols) in [(256, 1024), (1024, 4096), (4864, 768), (17408, 1024)] {
                    let split_rows = rows - matvec_whole_groups(rows, n_shires) * DECODE_BLOCK;
                    let splits =
                        matvec_splits(cols, format.matmul_split_columns(rows, cols, n_shires));
                    assert!(
                        matmul_workspace_bytes(split_rows, MATMUL_MAX_TOKENS, splits)
                            <= matmul_split_workspace_capacity(n_shires)
                    );
                }
            }
        }
    }

    #[test]
    fn split_arguments_require_an_epoch_and_a_disjoint_workspace() {
        let (rows, cols) = (64, 96);
        let (weights, input, output) = (BASE, BASE + 0x10000, BASE + 0x20000);
        let args = matvec_f16_args(2, weights, input, Some(output), output, rows, cols).unwrap();
        assert_eq!(
            (args.split_columns, args.epoch, args.workspace),
            (cols, 0, 0)
        );
        let workspace = DeviceRegion {
            addr: BASE + 0x30000,
            size: matvec_workspace_bytes(rows, 3),
        };
        let split = MatvecSplit {
            whole_groups: 0,
            columns: 32,
            epoch: 7,
            workspace,
        };
        let split_args = split_matvec_f16_args(args, split).unwrap();
        assert_eq!(
            (
                split_args.split_columns,
                split_args.epoch,
                split_args.workspace
            ),
            (32, 7, workspace.addr)
        );
        // One split: unsplit, whatever the workspace.
        let whole = split_matvec_f16_args(
            args,
            MatvecSplit {
                whole_groups: 0,
                columns: 128,
                epoch: 0,
                workspace: DeviceRegion { addr: 0, size: 0 },
            },
        )
        .unwrap();
        assert_eq!((whole.split_columns, whole.workspace), (cols, 0));
        assert!(is_limit(split_matvec_f16_args(
            args,
            MatvecSplit { epoch: 0, ..split }
        )));
        assert!(is_limit(split_matvec_f16_args(
            args,
            MatvecSplit {
                columns: 24,
                ..split
            }
        )));
        let small = DeviceRegion {
            size: workspace.size - 1,
            ..workspace
        };
        assert!(is_limit(split_matvec_f16_args(
            args,
            MatvecSplit {
                workspace: small,
                ..split
            }
        )));
        let overlapping = DeviceRegion {
            addr: output,
            ..workspace
        };
        assert!(is_limit(split_matvec_f16_args(
            args,
            MatvecSplit {
                workspace: overlapping,
                ..split
            }
        )));
    }

    #[test]
    fn matvec_accepts_in_place_addend_and_rejects_overlap() {
        let (rows, cols) = (64, 32);
        let weights = BASE;
        let input = BASE + 0x10000;
        let output = BASE + 0x20000;
        let args = matvec_f16_args(2, weights, input, Some(output), output, rows, cols).unwrap();
        assert_eq!(args.addend, output);
        assert_eq!(args.operator, DECODE_OPERATOR_MATVEC_F16);
        assert_eq!(
            matvec_f16_args(2, weights, input, None, output, rows, cols)
                .unwrap()
                .addend,
            0
        );
        // An addend that overlaps the output partially.
        assert!(is_limit(matvec_f16_args(
            2,
            weights,
            input,
            Some(output + 64),
            output,
            rows,
            cols
        )));
        // An output that overlaps the input.
        assert!(is_limit(matvec_f16_args(
            2, weights, input, None, input, rows, cols
        )));
        assert!(is_limit(matvec_f16_args(
            2,
            weights,
            input + 4,
            None,
            output,
            rows,
            cols
        )));
        assert!(is_limit(matvec_f16_args(
            0, weights, input, None, output, rows, cols
        )));
        assert!(is_limit(matvec_f16_args(
            2, weights, input, None, output, 24, cols
        )));
    }

    #[test]
    fn rms_norm_records_epsilon_and_inverse_length() {
        let args = rms_norm_args(1, BASE, BASE + 0x1000, BASE, 896, 1e-6).unwrap();
        assert_eq!(f32::from_bits(args.epsilon_bits), 1e-6);
        assert_eq!(f32::from_bits(args.inverse_length_bits), 1.0 / 896.0);
        // An output over the weight.
        assert!(is_limit(rms_norm_args(
            1,
            BASE,
            BASE + 0x1000,
            BASE + 0x1000,
            896,
            1e-6
        )));
        assert!(is_limit(rms_norm_args(
            1,
            BASE,
            BASE + 0x1000,
            BASE + 0x2000,
            896,
            f32::NAN
        )));
        assert_eq!(args.vectors, 1);
    }

    #[test]
    fn cooperative_rms_norm_takes_a_disjoint_workspace_of_one_line_per_minion() {
        let args = rms_norm_args(2, BASE, BASE + 0x2000, BASE + 0x4000, 1536, 1e-6).unwrap();
        assert_eq!(args.workspace, 0);
        let required = rms_norm_workspace_bytes(2);
        assert_eq!(required, 2 * 32 * 64);
        let workspace = DeviceRegion {
            addr: BASE + 0x8000,
            size: required,
        };
        let cooperative = cooperative_rms_norm_args(args, workspace).unwrap();
        assert_eq!(
            cooperative,
            RmsNormArgs {
                workspace: BASE + 0x8000,
                ..args
            }
        );
        // A workspace one line short of the shires.
        assert!(is_limit(cooperative_rms_norm_args(
            args,
            DeviceRegion {
                size: required - 64,
                ..workspace
            }
        )));
        // A workspace that is unaligned, or over the input, weight or output.
        for addr in [BASE + 0x8004, BASE + 0x1000, BASE + 0x2800, BASE + 0x5000] {
            assert!(is_limit(cooperative_rms_norm_args(
                args,
                DeviceRegion {
                    addr,
                    size: required,
                }
            )));
        }
        // Normalisations in place, or of several vectors, take no workspace.
        let in_place = rms_norm_args(2, BASE, BASE + 0x2000, BASE, 1536, 1e-6).unwrap();
        assert_eq!(
            cooperative_rms_norm_args(in_place, workspace)
                .unwrap()
                .workspace,
            0
        );
        let heads = rms_norm_vectors_args(2, BASE, BASE + 0x2000, BASE, 128, 16, 1e-6).unwrap();
        assert_eq!(
            cooperative_rms_norm_args(heads, workspace)
                .unwrap()
                .workspace,
            0
        );
        let other = RmsNormArgs {
            operator: DECODE_OPERATOR_SWIGLU,
            ..args
        };
        assert!(is_limit(cooperative_rms_norm_args(other, workspace)));
    }

    #[test]
    fn rms_norm_of_vectors_covers_every_vector() {
        // Sixteen query heads of 128 normalised in place.
        let args = rms_norm_vectors_args(1, BASE, BASE + 0x2000, BASE, 128, 16, 1e-6).unwrap();
        assert_eq!((args.length, args.vectors), (128, 16));
        assert_eq!(f32::from_bits(args.inverse_length_bits), 1.0 / 128.0);
        assert!(is_limit(rms_norm_vectors_args(
            1,
            BASE,
            BASE + 0x2000,
            BASE,
            128,
            0,
            1e-6
        )));
        // The weight inside the vectors, though beyond the first.
        assert!(is_limit(rms_norm_vectors_args(
            1,
            BASE,
            BASE + 0x1000,
            BASE,
            128,
            16,
            1e-6
        )));
        // An output that overlaps the input without equalling it.
        assert!(is_limit(rms_norm_vectors_args(
            1,
            BASE,
            BASE + 0x4000,
            BASE + 0x200,
            128,
            16,
            1e-6
        )));
    }

    #[test]
    fn size_overflow_saturates_and_is_rejected() {
        // Shapes whose sizes in bytes are at least 2^64 and would wrap to
        // zero or to a small extent.
        fn overflows<T>(result: Result<T>) -> bool {
            matches!(result, Err(Error::Limit(message)) if message.contains("overflows"))
        }
        // Buffers far enough apart that only an overflow is at fault.
        let [first, second, third, fourth] = [1 << 50, 1 << 52, 1 << 54, 1 << 56];
        let whole = DeviceRegion {
            addr: 64,
            size: u64::MAX,
        };
        let half = 1 << 31;
        assert!(overflows(rms_norm_vectors_args(
            1, BASE, 64, BASE, half, half, 1e-6
        )));

        for (format, rows, cols) in [
            (MatrixFormat::F16, half, u32::MAX - 15),
            (MatrixFormat::F16, u32::MAX - 15, u32::MAX - 15),
            (MatrixFormat::Q8_0, u32::MAX - 15, u32::MAX - 31),
        ] {
            let exact = match format {
                MatrixFormat::Q8_0 => u128::from(rows) * u128::from(cols / 32) * 34,
                _ => u128::from(rows) * u128::from(cols) * 2,
            };
            let expected = u64::try_from(exact).unwrap_or(u64::MAX);
            assert_eq!(format.matrix_bytes(rows, cols), expected);
            let weights = DeviceMatrix {
                address: BASE,
                format,
            };
            if expected == u64::MAX {
                assert!(overflows(matvec_args(
                    1, weights, first, None, second, rows, cols
                )));
            }
        }
        // The K-quant sizes fit in 64 bits for every shape.
        for (format, block_bytes) in [
            (MatrixFormat::Q4_K, Q4_K_BLOCK_BYTES),
            (MatrixFormat::Q6_K, Q6_K_BLOCK_BYTES),
        ] {
            let blocks = u32::MAX / 256;
            assert_eq!(
                u128::from(format.matrix_bytes(u32::MAX, u32::MAX)),
                u128::from(u32::MAX) * u128::from(blocks) * u128::from(block_bytes)
            );
        }

        for cache_format in [KvCacheFormat::F32, KvCacheFormat::F16] {
            // Caches of 2^65 or 2^66 bytes and a workspace above 2^66; the
            // projections and the rotation table fit.
            let shape = HeadShape {
                query_heads: 1 << 24,
                kv_heads: 1 << 20,
                head_dim: 1 << 22,
                context: 1 << 22,
                cache_format,
            };
            assert_eq!(shape.cache_bytes(), u64::MAX);
            assert_eq!(shape.attention_workspace_bytes(), u64::MAX);
            let buffers = RopeAppendBuffers {
                qkv: first,
                rope_table: whole,
                key_cache: second,
                value_cache: third,
            };
            assert!(overflows(rope_append_args(
                1,
                &shape,
                RopeStyle::Halves,
                16,
                &buffers,
                0
            )));
            let mut buffers = DecodeAttentionBuffers {
                query: first,
                key_cache: second,
                value_cache: third,
                output: fourth,
                workspace: whole,
                selection: None,
            };
            assert!(overflows(decode_attention_args(
                1, &shape, 1, 1.0, &buffers
            )));
            buffers.workspace.size -= 1;
            assert!(is_limit(decode_attention_args(1, &shape, 1, 1.0, &buffers)));
        }

        // The rotation table and the projections alone overflow.
        let shape = HeadShape {
            query_heads: half,
            kv_heads: half,
            head_dim: half,
            context: half,
            cache_format: KvCacheFormat::F16,
        };
        assert_eq!(shape.qkv_elements(), 3 << 62);
        let buffers = RopeAppendBuffers {
            qkv: BASE,
            rope_table: DeviceRegion {
                addr: BASE,
                size: 0,
            },
            key_cache: BASE,
            value_cache: BASE,
        };
        assert!(is_limit(rope_append_args(
            1,
            &shape,
            RopeStyle::Halves,
            half,
            &buffers,
            0
        )));
        let widest = HeadShape {
            query_heads: u32::MAX,
            kv_heads: u32::MAX,
            head_dim: u32::MAX - 15,
            ..shape
        };
        assert_eq!(widest.qkv_elements(), u64::MAX);
        assert_eq!(DeviceMatrix::f16(BASE).offset(u64::MAX).address, u64::MAX);
    }

    #[test]
    fn rope_append_validates_shape_position_and_table() {
        let shape = HeadShape {
            query_heads: 14,
            kv_heads: 2,
            head_dim: 64,
            context: 128,
            cache_format: KvCacheFormat::F32,
        };
        let buffers = RopeAppendBuffers {
            qkv: BASE,
            rope_table: DeviceRegion {
                addr: BASE + 0x10000,
                size: 128 * 64 * 4,
            },
            key_cache: BASE + 0x20000,
            value_cache: BASE + 0x40000,
        };
        let args = rope_append_args(1, &shape, RopeStyle::Halves, 64, &buffers, 127).unwrap();
        assert_eq!(args.style, DECODE_ROPE_HALVES);
        assert!(is_limit(rope_append_args(
            1,
            &shape,
            RopeStyle::Halves,
            64,
            &buffers,
            128
        )));
        assert!(is_limit(rope_append_args(
            1,
            &shape,
            RopeStyle::Halves,
            63,
            &buffers,
            0
        )));
        let mut short_table = buffers;
        short_table.rope_table.size -= 4;
        assert!(is_limit(rope_append_args(
            1,
            &shape,
            RopeStyle::Halves,
            64,
            &short_table,
            0
        )));
        let mut uneven = shape;
        uneven.query_heads = 13;
        assert!(is_limit(rope_append_args(
            1,
            &uneven,
            RopeStyle::Halves,
            64,
            &buffers,
            0
        )));
        assert_eq!(args.cache_format, DECODE_CACHE_F32);
        let f16_shape = HeadShape {
            cache_format: KvCacheFormat::F16,
            ..shape
        };
        let f16_args = rope_append_args(1, &f16_shape, RopeStyle::Halves, 64, &buffers, 0).unwrap();
        assert_eq!(f16_args.cache_format, DECODE_CACHE_F16);
    }

    #[test]
    fn f16_caches_halve_the_bytes_and_store_rounded_elements() {
        let shape = HeadShape {
            query_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            context: 4096,
            cache_format: KvCacheFormat::F32,
        };
        let f16_shape = HeadShape {
            cache_format: KvCacheFormat::F16,
            ..shape
        };
        assert_eq!(shape.cache_bytes(), 8 * 128 * 4096 * 4);
        assert_eq!(f16_shape.cache_bytes(), shape.cache_bytes() / 2);
        assert_eq!(
            (KvCacheFormat::F32.code(), KvCacheFormat::F16.code()),
            (DECODE_CACHE_F32, DECODE_CACHE_F16)
        );
        assert_eq!(KvCacheFormat::default(), KvCacheFormat::F32);
        for value in [0.1_f32, -3.7, 65504.0, 1e-3, 1e-6, -1e-7, 7e4] {
            assert_eq!(KvCacheFormat::F32.round(value).to_bits(), value.to_bits());
            let rounded = KvCacheFormat::F16.round(value);
            assert_eq!(
                rounded.to_bits(),
                f32_from_f16_bits(f16_bits_flushed(value)).to_bits()
            );
            assert_eq!(
                KvCacheFormat::F16.round(rounded).to_bits(),
                rounded.to_bits()
            );
        }
        // Subnormal results flush to a zero of the same sign; overflow
        // reaches infinity.
        assert_eq!(
            KvCacheFormat::F16.round(-1e-7).to_bits(),
            (-0.0_f32).to_bits()
        );
        assert_eq!(KvCacheFormat::F16.round(7e4), f32::INFINITY);
    }

    #[test]
    fn swiglu_allows_output_over_the_gate_half_only() {
        assert!(swiglu_args(1, BASE, BASE, 64, 1).is_ok());
        assert!(swiglu_args(1, BASE, BASE + 0x1000, 64, 1).is_ok());
        assert!(is_limit(swiglu_args(1, BASE, BASE + 256, 64, 1)));
        // Several vectors admit no output in place.
        assert!(is_limit(swiglu_args(1, BASE, BASE, 64, 2)));
        assert!(is_limit(swiglu_args(1, BASE, BASE + 0x1000, 64, 0)));
        assert!(swiglu_args(1, BASE, BASE + 0x400, 64, 2).is_ok());
        assert!(is_limit(swiglu_args(1, BASE, BASE + 0x400, 64, 3)));
    }

    #[test]
    fn short_convolution_validates_ring_and_buffers() {
        let shape = ConvolutionShape {
            channels: 32,
            stride: 48,
            kernel_length: 4,
            ring_rows: 4,
        };
        let (ring, weights, output) = (BASE, BASE + 0x1000, BASE + 0x2000);
        let args = short_convolution_args(2, &shape, ring, weights, output, 9).unwrap();
        assert_eq!((args.tokens, args.position), (1, 9));
        assert_eq!(shape.row_offset(9), 48 * 4);
        for invalid in [
            ConvolutionShape {
                channels: 24,
                ..shape
            },
            ConvolutionShape {
                stride: 16,
                ..shape
            },
            ConvolutionShape {
                kernel_length: 0,
                ..shape
            },
            ConvolutionShape {
                ring_rows: 3,
                ..shape
            },
        ] {
            assert!(is_limit(short_convolution_args(
                2, &invalid, ring, weights, output, 0
            )));
        }
        // The ring occupies 768 bytes, its last row included.
        assert!(is_limit(short_convolution_args(
            2,
            &shape,
            ring,
            weights,
            ring + 704,
            0
        )));
        assert!(short_convolution_args(2, &shape, ring, weights, ring + 768, 0).is_ok());
        assert!(is_limit(short_convolution_args(
            2, &shape, ring, weights, weights, 0
        )));
    }

    #[test]
    fn convolution_kernel_is_transposed_to_taps() {
        // Channel c, tap j holds 10 c + j.
        let weights = [0.0, 1.0, 2.0, 10.0, 11.0, 12.0];
        assert_eq!(
            pack_convolution_kernel(&weights, 3).unwrap(),
            [0.0, 10.0, 1.0, 11.0, 2.0, 12.0]
        );
        assert!(is_limit(pack_convolution_kernel(&weights, 4)));
        assert!(is_limit(pack_convolution_kernel(&weights, 0)));
    }

    #[test]
    fn delta_rule_validates_heads_epsilon_and_buffers() {
        let shape = DeltaRuleShape {
            key_heads: 2,
            value_heads: 4,
            head_length: 32,
        };
        assert_eq!(shape.qkv_elements(), 8 * 32);
        assert_eq!(shape.state_bytes(), 4 * 32 * 32 * 4);
        let buffers = DeltaRuleBuffers {
            qkv: BASE,
            alpha: BASE + 0x1000,
            beta: BASE + 0x2000,
            decay_rate: BASE + 0x3000,
            decay_offset: BASE + 0x4000,
            state: BASE + 0x1_0000,
            output: BASE + 0x5000,
        };
        let args = delta_rule_args(1, &shape, 1e-6, &buffers, 3).unwrap();
        assert_eq!(args.scale_bits, (1.0 / 32.0_f32.sqrt()).to_bits());
        for (key_heads, value_heads, head_length) in
            [(0, 4, 32), (2, 0, 32), (3, 4, 32), (2, 4, 24)]
        {
            let invalid = DeltaRuleShape {
                key_heads,
                value_heads,
                head_length,
            };
            assert!(is_limit(delta_rule_args(1, &invalid, 1e-6, &buffers, 0)));
        }
        for epsilon in [0.0, -1e-6, f32::NAN, f32::INFINITY, 1e-40] {
            assert!(is_limit(delta_rule_args(1, &shape, epsilon, &buffers, 0)));
        }
        // Neither the state nor the output may overlap an input or each
        // other.
        for invalid in [
            DeltaRuleBuffers {
                output: buffers.qkv,
                ..buffers
            },
            DeltaRuleBuffers {
                output: buffers.state + shape.state_bytes() - 64,
                ..buffers
            },
            DeltaRuleBuffers {
                beta: buffers.state,
                ..buffers
            },
            DeltaRuleBuffers {
                decay_offset: buffers.decay_offset + 4,
                ..buffers
            },
        ] {
            assert!(is_limit(delta_rule_args(1, &shape, 1e-6, &invalid, 0)));
        }
    }

    #[test]
    fn gate_allows_output_over_either_input() {
        let buffers = |output| GateBuffers {
            value: BASE,
            gate: BASE + 0x1000,
            output,
        };
        let norm = Some(GateNorm {
            weight: BASE + 0x2000,
            epsilon: 1e-6,
        });
        let build = |norm, output, vectors| {
            gate_args(1, GateActivation::Silu, norm, &buffers(output), 64, vectors)
        };
        assert_eq!(build(None, BASE, 2).unwrap().weight, 0);
        assert!(build(norm, BASE, 2).is_ok());
        assert!(build(norm, BASE + 0x1000, 2).is_ok());
        assert!(is_limit(build(norm, BASE + 0x40, 2)));
        assert!(is_limit(build(norm, BASE + 0x2000, 2)));
        assert!(is_limit(build(None, BASE, 0)));
        let invalid = Some(GateNorm {
            weight: BASE + 0x2000,
            epsilon: f32::NAN,
        });
        assert!(is_limit(build(invalid, BASE, 1)));
    }

    /// A shape and buffers of attentions of up to 32 tokens over 64 positions.
    fn attention_batch_fixture() -> (HeadShape, AttentionBatchBuffers) {
        let shape = HeadShape {
            query_heads: 8,
            kv_heads: 2,
            head_dim: 128,
            context: 64,
            cache_format: KvCacheFormat::F16,
        };
        let vectors = |address| TokenVectors {
            address,
            stride_bytes: 8 * 128 * 4 + 64,
        };
        let buffers = AttentionBatchBuffers {
            query: vectors(BASE),
            key_cache: BASE + 0x10_0000,
            value_cache: BASE + 0x20_0000,
            output: vectors(BASE + 0x30_0000),
            workspace: DeviceRegion {
                addr: BASE + 0x100_0000,
                size: attention_batch_workspace_bytes(8, 128, 64, 32),
            },
            selection: None,
        };
        (shape, buffers)
    }

    #[test]
    fn attention_batches_validate_every_token() {
        let (shape, buffers) = attention_batch_fixture();
        let build = |first_positions, scale, buffers: &_, tokens| {
            attention_batch_args(4, &shape, first_positions, scale, buffers, tokens)
        };
        let args = build(33, 0.125, &buffers, 32).unwrap();
        assert_eq!(args.operator, DecodeOperator::AttentionBatch.code());
        assert_eq!((args.first_positions, args.tokens), (33, 32));
        assert_eq!((args.query_stride, args.output_stride), (4160, 4160));
        assert_eq!((args.selection, args.selection_stride), (0, 0));
        assert_eq!((args.chunk_blocks, args.epoch), (0, 0));

        // No token, too many, or a last one beyond the context.
        for (first_positions, tokens) in [(0, 1), (1, 0), (1, 129), (34, 32), (65, 1)] {
            assert!(is_limit(build(first_positions, 0.125, &buffers, tokens)));
        }
        assert!(is_limit(build(u32::MAX, 0.125, &buffers, 2)));
        for scale in [0.0, f32::NAN, f32::INFINITY] {
            assert!(is_limit(build(1, scale, &buffers, 1)));
        }

        // The workspace holds the scores of every token.
        let mut small = buffers;
        small.workspace.size -= 4;
        assert!(is_limit(build(33, 0.125, &small, 32)));
        assert!(build(33, 0.125, &small, 31).is_ok());

        // Only the last token reaches the key cache.
        let mut overlapping = buffers;
        overlapping.query.address = buffers.key_cache - 31 * 4160;
        assert!(build(1, 0.125, &overlapping, 31).is_ok());
        assert!(is_limit(build(1, 0.125, &overlapping, 32)));
        // Vectors closer together than their length.
        let mut dense = buffers;
        dense.output.stride_bytes = 4032;
        assert!(is_limit(build(1, 0.125, &dense, 2)));
    }

    #[test]
    fn attention_batches_select_positions_for_each_token() {
        let (shape, buffers) = attention_batch_fixture();
        let select = |masks, block_length| AttentionBatchBuffers {
            selection: Some(PositionSelection {
                masks,
                block_length,
            }),
            ..buffers
        };
        // One line of masks holds the 64 positions in blocks of four.
        let masks = BASE + 0x80_0000;
        let selected = select(masks, 4);
        let args = attention_batch_args(4, &shape, 33, 0.125, &selected, 32).unwrap();
        assert_eq!(
            (
                args.selection,
                args.selection_block_length,
                args.selection_stride
            ),
            (masks, 4, 64)
        );
        // The selection of the last token would lie within the key cache.
        let near = select(buffers.key_cache - 31 * 64, 4);
        assert!(attention_batch_args(4, &shape, 33, 0.125, &near, 31).is_ok());
        assert!(is_limit(attention_batch_args(
            4, &shape, 33, 0.125, &near, 32
        )));
        assert!(is_limit(attention_batch_args(
            4,
            &shape,
            33,
            0.125,
            &select(masks, 3),
            32
        )));

        // The later tokens of a batch are a batch themselves.
        let rest = selected.from_token(&shape, 5);
        let rest = attention_batch_args(4, &shape, 38, 0.125, &rest, 27).unwrap();
        assert_eq!(rest.query, args.query + 5 * 4160);
        assert_eq!(rest.output, args.output + 5 * 4160);
        assert_eq!(rest.selection, args.selection + 5 * 64);
        assert_eq!(rest.key_cache, args.key_cache);
    }

    #[test]
    fn attention_batches_fill_their_workspace() {
        let (shape, buffers) = attention_batch_fixture();
        let bytes = buffers.workspace.size;
        assert_eq!(attention_batch_tokens(&shape, 64, bytes), 32);
        assert_eq!(attention_batch_tokens(&shape, 64, bytes - 1), 31);
        assert_eq!(attention_batch_tokens(&shape, 16, bytes), 128);
        assert_eq!(attention_batch_tokens(&shape, 64, 0), 0);
        assert_eq!(attention_batch_tokens(&shape, 64, u64::MAX), 128);
    }

    #[test]
    fn attention_batches_split_into_at_most_four_items_per_worker() {
        // 448 and 896 attentions on 1024 workers: 8 chunks (the least length
        // governs) and 4 (the records govern).
        assert_eq!(attention_batch_chunk_blocks(14, 512, 32, 32), 4);
        assert_eq!(attention_batch_chunk_blocks(14, 512, 64, 32), 8);
        // 448 attentions on 32 workers.
        assert_eq!(attention_batch_chunk_blocks(14, 512, 32, 1), 0);
        // Chunks of at least four blocks.
        assert_eq!(attention_batch_chunk_blocks(8, 128, 2, 32), 4);
        assert_eq!(attention_batch_chunk_blocks(8, 112, 2, 32), 0);
        assert_eq!(attention_batch_chunk_blocks(8, 2048, 32, 32), 8);
    }

    #[test]
    fn split_attention_batches_fit_their_records() {
        let (shape, buffers) = attention_batch_fixture();
        let args = attention_batch_args(4, &shape, 33, 0.125, &buffers, 32).unwrap();
        // 8 heads of 32 tokens admit 16 chunks, the 4 blocks at most 4.
        let split = split_attention_batch_args(args, 1, 7).unwrap();
        assert_eq!((split.chunk_blocks, split.epoch), (1, 7));
        assert!(is_limit(split_attention_batch_args(args, 1, 0)));
        for chunk_blocks in [0, 4] {
            let whole = split_attention_batch_args(args, chunk_blocks, 7).unwrap();
            assert_eq!((whole.chunk_blocks, whole.epoch), (0, 0));
        }
        // 128 blocks of 16 heads and 32 tokens: 8 chunks at most.
        let many = AttentionBatchArgs {
            query_heads: 16,
            first_positions: 2017,
            context: 2048,
            ..args
        };
        let split = split_attention_batch_args(many, 1, 7).unwrap();
        assert_eq!(split.chunk_blocks, 16);
        let other = AttentionBatchArgs {
            operator: DECODE_OPERATOR_MATMUL,
            ..args
        };
        assert!(is_limit(split_attention_batch_args(other, 1, 7)));
    }

    #[test]
    fn attention_validates_positions_scale_and_workspace() {
        let shape = HeadShape {
            query_heads: 8,
            kv_heads: 2,
            head_dim: 128,
            context: 64,
            cache_format: KvCacheFormat::F32,
        };
        let buffers = DecodeAttentionBuffers {
            query: BASE,
            key_cache: BASE + 0x10000,
            value_cache: BASE + 0x20000,
            output: BASE + 0x30000,
            workspace: DeviceRegion {
                addr: BASE + 0x40000,
                size: shape.attention_workspace_bytes(),
            },
            selection: None,
        };
        let args = decode_attention_args(4, &shape, 33, 0.125, &buffers).unwrap();
        assert_eq!((args.selection, args.selection_block_length), (0, 0));
        // One line of masks holds the 64 positions in blocks of four.
        let select = |masks, block_length| DecodeAttentionBuffers {
            selection: Some(PositionSelection {
                masks,
                block_length,
            }),
            ..buffers
        };
        let selected =
            decode_attention_args(4, &shape, 33, 0.125, &select(BASE + 0x80000, 4)).unwrap();
        assert_eq!(
            (selected.selection, selected.selection_block_length),
            (BASE + 0x80000, 4)
        );
        assert!(decode_attention_args(4, &shape, 33, 0.125, &select(BASE - 64, 4)).is_ok());
        for (masks, block_length) in [
            (BASE - 64, 2),
            (BASE, 4),
            (BASE + 0x40000, 4),
            (BASE + 0x80004, 4),
            (0, 4),
            (BASE + 0x80000, 0),
            (BASE + 0x80000, 3),
            (BASE + 0x80000, 32),
        ] {
            let invalid = select(masks, block_length);
            assert!(is_limit(decode_attention_args(
                4, &shape, 33, 0.125, &invalid
            )));
        }
        assert_eq!(args.positions, 33);
        assert_eq!(
            f32::from_bits(args.scale_log2_bits),
            0.125 * core::f32::consts::LOG2_E
        );
        assert!(is_limit(decode_attention_args(
            4, &shape, 0, 0.125, &buffers
        )));
        assert!(is_limit(decode_attention_args(
            4, &shape, 65, 0.125, &buffers
        )));
        assert!(is_limit(decode_attention_args(4, &shape, 1, 0.0, &buffers)));
        let mut small = buffers;
        small.workspace.size -= 4;
        assert!(is_limit(decode_attention_args(4, &shape, 1, 0.125, &small)));

        // Unsplit by default; a split needs a nonzero epoch, and one chunk
        // leaves the arguments unsplit.
        assert_eq!((args.chunk_blocks, args.epoch), (0, 0));
        let split = split_decode_attention_args(args, 1, 7).unwrap();
        assert_eq!((split.chunk_blocks, split.epoch), (1, 7));
        // No prefetch by default; a split keeps the lead and scope.
        assert_eq!(
            (
                args.prefetch_lead_bytes,
                args.cache_format,
                args.prefetch_scope,
                args.value_prefetch
            ),
            (
                0,
                DECODE_CACHE_F32,
                DECODE_ATTENTION_PREFETCH_EVERY_HEAD,
                DECODE_ATTENTION_VALUES_WITH_SCORES
            )
        );
        let prefetched = DecodeAttentionArgs {
            prefetch_lead_bytes: 1024,
            prefetch_scope: AttentionPrefetchScope::FirstHead.code(),
            value_prefetch: AttentionValuePrefetch::WithOutput.code(),
            ..args
        };
        let split_prefetched = split_decode_attention_args(prefetched, 1, 7).unwrap();
        assert_eq!(
            (
                split_prefetched.prefetch_lead_bytes,
                split_prefetched.prefetch_scope,
                split_prefetched.value_prefetch
            ),
            (
                1024,
                DECODE_ATTENTION_PREFETCH_FIRST_HEAD,
                DECODE_ATTENTION_VALUES_WITH_OUTPUT
            )
        );
        assert!(is_limit(split_decode_attention_args(args, 1, 0)));
        assert_eq!(split_decode_attention_args(args, 3, 0).unwrap(), args);
        assert_eq!(split_decode_attention_args(args, 0, 7).unwrap(), args);
        let rms = rms_norm_args(4, BASE, BASE + 0x1000, BASE + 0x2000, 64, 1e-6).unwrap();
        let mut not_attention = args;
        not_attention.operator = rms.operator;
        assert!(is_limit(split_decode_attention_args(not_attention, 1, 7)));
    }

    #[test]
    fn attention_chunks_give_each_worker_at_most_one_item() {
        for (query_heads, kv_heads, n_shires) in [(12, 2, 32), (14, 2, 32), (32, 8, 32), (64, 1, 4)]
        {
            for positions in [1, 16, 17, 37, 100, 1000, 4096, 32768] {
                let chunk_blocks =
                    decode_attention_chunk_blocks(query_heads, kv_heads, positions, n_shires);
                let chunks = decode_attention_chunks(positions, chunk_blocks);
                let blocks = positions.div_ceil(DECODE_BLOCK);
                assert!(chunk_blocks < blocks || chunk_blocks == 0);
                let group = query_heads / kv_heads;
                let capacity = n_shires * decode_attention_pairs_per_shire(group);
                assert!(chunks == 1 || kv_heads * chunks <= capacity);
                // One block fewer per chunk would exceed the capacity, unless
                // the cost of combining the chunks determined the division.
                let balanced_blocks = (f64::from(blocks) / 12.0).sqrt().round() as u32;
                if chunk_blocks > balanced_blocks.max(1) {
                    let finer = decode_attention_chunks(positions, chunk_blocks - 1);
                    assert!(kv_heads * finer > capacity);
                }
                assert!(chunk_blocks == 0 || chunk_blocks >= balanced_blocks);
            }
        }
        // Qwen2.5 1.5B on 32 shires: one block per chunk up to 26 blocks.
        assert_eq!(decode_attention_chunk_blocks(12, 2, 416, 32), 1);
        assert_eq!(decode_attention_chunk_blocks(12, 2, 417, 32), 2);
        assert_eq!(decode_attention_chunk_blocks(12, 2, 1000, 32), 2);
        assert_eq!(decode_attention_chunk_blocks(12, 2, 16, 32), 0);
        assert_eq!(decode_attention_chunk_blocks(12, 2, 4096, 32), 5);
        // On fewer shires the number of workers determines the division.
        assert_eq!(decode_attention_chunk_blocks(12, 2, 4096, 4), 26);
    }

    #[test]
    fn evict_requires_an_aligned_region() {
        assert!(evict_args(32, BASE, 100).is_ok());
        assert!(is_limit(evict_args(32, BASE + 4, 100)));
        assert!(is_limit(evict_args(32, 0, 100)));
    }
}
