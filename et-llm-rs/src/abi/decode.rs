//! Launch arguments and layouts of the single-token decoding operators, which
//! share one kernel image, `decode-rs`.
//!
//! # One image, many operators
//!
//! A kernel image is linked at the fixed base of user DRAM, so that loading
//! one replaces any other. The operators of a decoding step are therefore
//! compiled into one image and selected by the first field of their
//! arguments, [`DecodeHeader::operator`]. Every argument struct begins with
//! the same two fields, `operator` and `n_shires`, so that the kernel reads
//! the header before it knows which struct it has been given.
//!
//! # Workers
//!
//! Only the even hart of each Minion works, as in `attention-rs`. Worker `w`
//! of a launch on `n_shires` shires is Minion `w % 32` of shire `w / 32`, and
//! there are `32 n_shires` workers.
//!
//! # Vectors
//!
//! Every vector is f32, 64-byte aligned, and of a length that is a multiple of
//! [`DECODE_BLOCK`], so that it occupies whole cache lines and no line is
//! shared between workers.
//!
//! # f16 matrices
//!
//! The weights of a matrix-vector product are f16 in a layout prepared by the
//! host at load time ([`f16_matrix_word_index`]). The rows are taken in groups
//! of 16; for group `g` and column `c` a 32-byte block at byte offset
//! `g S + 32 c` holds eight 32-bit words, word `i` holding row
//! `16 g + i` in its low half and row `16 g + 8 + i` in its high half. One
//! 32-byte load thus delivers one column of a row group, and the worker that
//! owns the group reads its weights as one contiguous stream of `32 cols`
//! bytes. Each output lane accumulates one row, so the product needs no
//! reduction across lanes. The stride `S` of the row groups of a matrix, in
//! this format and in those below, is the size of a group with the padding
//! that spreads the groups over the channels and banks of the DRAM
//! ([`row_group_stride`]).
//!
//! # Q8_0 matrices
//!
//! The weights of [`DECODE_OPERATOR_MATVEC_Q8_0`] are those of a GGUF Q8_0
//! tensor, rearranged by the host ([`q8_0_scale_byte_offset`],
//! [`q8_0_quant_byte_offset`]). GGUF stores each row as blocks of
//! [`Q8_0_BLOCK_COLUMNS`] consecutive elements, a block being an f16 scale
//! `d` followed by 32 signed bytes `q`, with element `d q`. On the device,
//! row group `g` and column block `b` occupy [`Q8_0_GROUP_BLOCK_BYTES`]
//! contiguous bytes at offset `g S + 544 b`, the 16 GGUF blocks of
//! the group's rows over those columns:
//!
//! - a 32-byte scale block whose word `i` holds the scale of row `16 g + i`
//!   in its low half and that of row `16 g + 8 + i` in its high half, each
//!   multiplied by `2^`[`Q8_0_SCALE_EXPONENT_BIAS`];
//! - for `k = 0..8`, 64 bytes for columns `32 b + 4 k .. 32 b + 4 k + 4`:
//!   32 bytes whose word `i` holds, in byte `j`, `q` of row `16 g + i` and
//!   column `32 b + 4 k + j`, followed by 32 bytes holding rows `16 g + 8 +
//!   i` likewise.
//!
//! A row group is thus one contiguous stream of `17 cols` bytes, 1.0625
//! bytes per weight. The kernel forms each `q` by shifts, converts it to f32
//! and multiplies it by the scale of its row, both exactly, so that every
//! product `d q x` is that of the dequantised weight. The bias makes every
//! f16 scale normal, since FCVT.PS.F16 flushes subnormal inputs to zero; the
//! kernel removes it, exactly, from each partial sum.
//!
//! # Q4_K matrices
//!
//! The weights of [`DECODE_OPERATOR_MATVEC_Q4_K`] are those of a GGUF Q4_K
//! tensor, rearranged by the host. GGUF stores each row as super-blocks of
//! [`Q4_K_BLOCK_COLUMNS`] elements in [`Q4_K_BLOCK_BYTES`] bytes: f16
//! factors `d` and `dmin`, a 6-bit scale `sc` and minimum `m` for each of
//! eight sub-blocks of 32 elements (packed in 12 bytes), and 128 bytes `qs`
//! of 4-bit values `q`. Element `64 c + 32 h + l` (`c < 4`, `h < 2`, `l <
//! 32`) is held by byte `32 c + l` of `qs`, in its low nibble for `h = 0`
//! and its high nibble for `h = 1`, and has the value `d sc q - dmin m` with
//! the scale and minimum of sub-block `2 c + h`. On the device, row group
//! `g` and super-block `b` occupy [`Q4_K_GROUP_BLOCK_BYTES`] contiguous
//! bytes at offset `g S + 2304 b`, the 16 GGUF super-blocks of
//! the group's rows over those columns, as four *chunks* of
//! [`Q4_K_CHUNK_BYTES`] bytes, chunk `c` being
//!
//! - for `p = 0..8`, 64 bytes: 32 bytes whose word `i` holds bytes `32 c +
//!   4 p .. 32 c + 4 p + 4` of `qs` of row `16 g + i`, as stored, followed
//!   by 32 bytes holding rows `16 g + 8 + i` likewise
//!   ([`q4_k_quant_byte_offset`]);
//! - 64 bytes of *chunk words*, word `i` of each half belonging to the rows
//!   as above ([`q4_k_chunk_word_offset`]). The chunk word of a row holds,
//!   in bits `0..6`, `6..12`, `12..18` and `18..24`, the scales of
//!   sub-blocks `2 c` and `2 c + 1` and their minima, and in bits `24..32`
//!   byte `c` of the row's *factor word* `d' | n' << 16`. Here `d'` and
//!   `n'` are the f16 patterns of `d` and `-dmin`, each multiplied by
//!   `2^`[`Q4_K_FACTOR_EXPONENT_BIAS`].
//!
//! A row group is thus one contiguous stream of `9 cols` bytes, 0.5625
//! bytes per weight, as in GGUF. For each sub-block and row the kernel
//! accumulates `A = sum q x` and the sum `X` of the inputs; at each chunk's
//! words it adds `sc A` and `m X` to sums `T` and `U` over the super-block,
//! and at the super-block's end, the factor word being then complete, adds
//! `d' T + n' U` to the partial sum, from which it finally removes the
//! factor `2^`[`Q4_K_FACTOR_EXPONENT_BIAS`], exactly. The factor, as that of
//! Q8_0, makes every f16 factor normal.
//!
//! # Q6_K matrices
//!
//! The weights of [`DECODE_OPERATOR_MATVEC_Q6_K`] are those of a GGUF Q6_K
//! tensor, decoded and rearranged by the host. GGUF stores each row as
//! super-blocks of [`Q6_K_BLOCK_COLUMNS`] elements in [`Q6_K_BLOCK_BYTES`]
//! bytes: the low four bits (`ql`, 128 bytes) and the high two bits (`qh`,
//! 64 bytes) of a 6-bit value `q` for each element, a signed byte scale `sc`
//! for each *scale group* of 16 consecutive elements, and an f16 factor
//! `d`. Element `e` has the value `d sc (q - 32)`, with the scale of group
//! `e / 16`. The host stores `v = q - 32` of each element as a 6-bit two's
//! complement field. On the device, row group `g` and super-block `b`
//! occupy [`Q6_K_GROUP_BLOCK_BYTES`] contiguous bytes at offset `g S +
//! 3360 b`: four *quarters* of [`Q6_K_QUARTER_BYTES`] bytes followed
//! by a 32-byte factor block. Quarter `k` holds
//!
//! - 64 bytes of scale words: 32 bytes whose word `i` holds bytes `4 k ..
//!   4 k + 4` of `sc` of row `16 g + i`, so that byte `j` is the scale of
//!   group `4 k + j`, followed by 32 bytes holding rows `16 g + 8 + i`
//!   likewise ([`q6_k_scale_byte_offset`]);
//! - for each group `s = 4 k + j` (`j < 4`) and `t = 0..3`, 64 bytes of
//!   quantised words in the same arrangement of rows. The word of a row
//!   holds `v` of column `16 s + 5 t + u` in bits `6 u .. 6 u + 6` for `u =
//!   0..5`, and bits `2 t` and `2 t + 1` of `v` of column `16 s + 15` in its
//!   bits 30 and 31 ([`q6_k_quant_word_offset`]).
//!
//! The factor block ([`q6_k_factor_byte_offset`]) holds, in word `i`, `d`
//! of row `16 g + i` in its low half and that of row `16 g + 8 + i` in its
//! high half, each multiplied by `2^`[`Q6_K_FACTOR_EXPONENT_BIAS`]. A row
//! group is one contiguous stream of `105 cols / 8` bytes, 0.8203125 bytes
//! per weight, as in GGUF, in which each super-block begins 32-byte aligned.
//! For each group and row the kernel accumulates `A = sum v x`, `v` formed
//! by shifts with sign extension, adds `sc A` to a sum `T` over the
//! super-block, and adds `d' T` to the partial sum at the super-block's end.
//!
//! # Key and value caches
//!
//! The caches hold f32 ([`DECODE_CACHE_F32`]) or f16
//! ([`DECODE_CACHE_F16`]) elements, the format being given by the
//! `cache_format` field of [`RopeAppendArgs`] and [`DecodeAttentionArgs`].
//! For a cache of `context` positions (a multiple of 16), key/value head `k`
//! occupies `context head_dim` elements of each:
//!
//! - keys are stored in blocks of 16 positions, transposed within the block
//!   ([`key_cache_index`]): the 16 elements of dimension `j` of positions
//!   `16 b .. 16 b + 16` are contiguous, so that the scores of 16 positions
//!   accumulate in the lanes of two PS registers;
//! - values are stored by position ([`value_cache_index`]), as rows of
//!   `head_dim` elements.
//!
//! In f32 a line holds one dimension of a key block, or 16 dimensions of a
//! value row. In f16 ([`key_cache_f16_index`], [`value_cache_f16_index`])
//! the 16 elements of a key dimension, or of a group of 16 consecutive
//! dimensions of a value row, occupy 32 bytes in which word `i` holds
//! element `i` in its low half and element `8 + i` in its high half
//! ([`f16_cache_lane`]). One 32-byte load thus delivers the 16 elements, and
//! FCVT.PS.F16, which converts the low half of each word, gives elements `0
//! .. 8` from the word and elements `8 .. 16` from the word shifted right
//! by 16. A line then holds two dimensions of a key block, or 32 dimensions
//! of a value row. The f16 elements are the f32 values rounded by
//! [`f16_bits_flushed_from_f32_bits`], so that none is subnormal: the
//! conversion of the device flushes subnormal inputs to zero.
//!
//! # Recurrent state
//!
//! A Gated DeltaNet layer keeps two states between tokens: the projections
//! of the latest tokens, in a ring ([`ShortConvolutionArgs`]), and one
//! matrix for each value head ([`DeltaRuleArgs`]), whose layout is that of
//! [`delta_rule_state_index`]. Neither is read at position 0, so that a new
//! sequence begins without a reset. Unlike a key/value cache, the state of
//! an earlier position cannot be recovered from that of a later one. The
//! injection of an n-gram embedding keeps a ring of the same kind
//! ([`NgramInjectArgs`]). The block indexer of a sparse attention keeps the
//! keys of the tokens of its incomplete block, in a ring, and one key for
//! each complete block ([`IndexAppendArgs`]).
//!
//! # Sparse attention
//!
//! The positions of a sequence are divided into blocks of `block_length`
//! tokens. An indexer keeps one short key for each complete block
//! ([`IndexAppendArgs`]), scores it against a query of the present token
//! ([`BlockScoresArgs`]) and selects the `block_count` blocks of the
//! greatest score ([`BlockSelectArgs`]); the attention then reads the
//! tokens of the selected blocks and those of the incomplete last block
//! alone ([`DecodeAttentionArgs::selection`]). The selection is a mask of
//! 16 bits for each cache block of [`DECODE_BLOCK`] positions, at
//! [`selection_mask_offset`], so that one line of it and one line of the
//! block scores describe the same positions.
//!
//! # Matrix-matrix products
//!
//! [`DECODE_OPERATOR_MATMUL`] applies one matrix, in any of the layouts
//! above, to a batch of up to [`MATMUL_MAX_TOKENS`] tokens ([`MatmulArgs`]).
//! In every layout one column of a row group converts to 16 f32, one line,
//! which is a row of the second operand of TensorFMA32; the first operand is
//! the token vectors as they lie in memory.
//!
//! [`DECODE_OPERATOR_ATTENTION_BATCH`] computes the attentions of a batch of
//! tokens in one phase ([`AttentionBatchArgs`]). The work is divided by
//! key/value head and chunk of the positions before it is divided by token,
//! so that the workers of a shire share the keys and values that they read.
//!
//! [`DECODE_OPERATOR_ROUTED_MATMUL`] applies the experts that the routing
//! records of a batch select ([`RoutedMatmulArgs`]). The work is divided by
//! expert rather than by token, so that the weights of an expert are read
//! once for all the tokens that use it.
//!
//! # Products divided between two cards
//!
//! Each of two cards holds half of the columns of a matrix and computes a
//! partial sum of the product. [`DECODE_OPERATOR_EXCHANGE_SUM`] adds the
//! partial sum of the other card, which the host transfers while the kernels
//! run ([`ExchangeSumArgs`]).
//!
//! # Coherence
//!
//! The ET-SoC-1 caches are not coherent. Every operator invalidates the
//! lines it reads (to memory) before reading them and writes back every line
//! it writes, so that consecutive launches, which may place a producer and a
//! consumer on different shires, communicate through memory. Weights are
//! read without invalidation: after upload they are evicted once from every
//! shire with [`DECODE_OPERATOR_EVICT`].

use et_abi::{DeviceArgs, MINIONS_PER_SHIRE};

/// Granularity of every vector dimension of the decoding operators (one
/// 64-byte line of f32) and the number of rows in a group of an f16 matrix.
pub const DECODE_BLOCK: u32 = 16;

/// Diagnostic: converts every f16 value pattern to f32 in three ways, to
/// establish which half of a 32-bit lane FCVT.PS.F16 reads and to check the
/// half-replicating conversion of [`DECODE_OPERATOR_MATVEC_F16`]
/// ([`ConvertF16Args`]).
pub const DECODE_OPERATOR_CONVERT_F16: u32 = 0;
/// `y = W x (+ a)` with W f16 and f32 accumulation ([`MatvecF16Args`]).
pub const DECODE_OPERATOR_MATVEC_F16: u32 = 1;
/// Root-mean-square normalisation with a weight vector ([`RmsNormArgs`]).
pub const DECODE_OPERATOR_RMS_NORM: u32 = 2;
/// Rotary position embedding of the queries and keys of one token, and the
/// appending of its keys and values to the caches ([`RopeAppendArgs`]).
pub const DECODE_OPERATOR_ROPE_APPEND: u32 = 3;
/// `h = silu(gate) * up` ([`SwigluArgs`]).
pub const DECODE_OPERATOR_SWIGLU: u32 = 4;
/// Attention of one query per head over the cached keys and values, with
/// grouped-query sharing of key/value heads ([`DecodeAttentionArgs`]).
pub const DECODE_OPERATOR_ATTENTION: u32 = 5;
/// Evicts a region from every cache level of every launched shire
/// ([`EvictArgs`]).
pub const DECODE_OPERATOR_EVICT: u32 = 6;
/// Diagnostic: streams f16 weights through one hart per stream in one of
/// several ways and records the cycles each stream takes, to measure the
/// rate at which a hart can consume weights ([`StreamProbeArgs`]).
pub const DECODE_OPERATOR_STREAM_PROBE: u32 = 7;
/// Diagnostic: passes every worker through a sequence of device-wide
/// barriers, exchanging a value with a worker of another shire at each, and
/// records the cycles taken ([`BarrierProbeArgs`]).
pub const DECODE_OPERATOR_BARRIER_PROBE: u32 = 8;
/// Runs a sequence of operators in one launch, separated by device-wide
/// barriers ([`ProgramArgs`]).
pub const DECODE_OPERATOR_PROGRAM: u32 = 9;
/// `y = W x (+ a)` with W in the Q8_0 layout and f32 accumulation
/// ([`MatvecArgs`]).
pub const DECODE_OPERATOR_MATVEC_Q8_0: u32 = 10;
/// `y = W x (+ a)` with W in the Q4_K layout and f32 accumulation
/// ([`MatvecArgs`]).
pub const DECODE_OPERATOR_MATVEC_Q4_K: u32 = 11;
/// `y = W x (+ a)` with W in the Q6_K layout and f32 accumulation
/// ([`MatvecArgs`]).
pub const DECODE_OPERATOR_MATVEC_Q6_K: u32 = 12;
/// Causal depthwise convolution of the projections of the latest tokens,
/// followed by SiLU ([`ShortConvolutionArgs`]).
pub const DECODE_OPERATOR_SHORT_CONVOLUTION: u32 = 13;
/// One step of the gated delta rule: retrieval from, and update of, the
/// state matrix of each value head ([`DeltaRuleArgs`]).
pub const DECODE_OPERATOR_DELTA_RULE: u32 = 14;
/// Product of a vector, optionally RMS-normalised by heads, and an
/// activation of a gate ([`GateArgs`]).
pub const DECODE_OPERATOR_GATE: u32 = 15;
/// Selection of the experts of a mixture and of their weights from the
/// router's logits ([`RouteArgs`]).
pub const DECODE_OPERATOR_ROUTE: u32 = 16;
/// `y = W x (+ a)` with `W` composed of the matrices of the selected
/// experts ([`RoutedMatvecArgs`]).
pub const DECODE_OPERATOR_ROUTED_MATVEC: u32 = 17;
/// `h_v = scale_v silu(gate_v) * up_v` for several vectors
/// ([`ScaledSwigluArgs`]).
pub const DECODE_OPERATOR_SCALED_SWIGLU: u32 = 18;
/// RMS normalisation of each stream of a residual with a weight vector of
/// its own, optionally after the weighted addition of one vector to every
/// stream ([`StreamNormArgs`]).
pub const DECODE_OPERATOR_STREAM_NORM: u32 = 19;
/// `y = silu(scale x)` ([`ScaledSiluArgs`]).
pub const DECODE_OPERATOR_SCALED_SILU: u32 = 20;
/// Sum of the streams of a residual, each element weighted by the sigmoid
/// of its gate ([`StreamSumArgs`]).
pub const DECODE_OPERATOR_STREAM_SUM: u32 = 21;
/// Gate of an n-gram embedding for each stream of a residual, and the
/// normalised gated value that the convolution of its injection reads
/// ([`NgramGateArgs`]).
pub const DECODE_OPERATOR_NGRAM_GATE: u32 = 22;
/// Addition of a gated n-gram embedding, and of its dilated causal
/// convolution, to every stream of a residual ([`NgramInjectArgs`]).
pub const DECODE_OPERATOR_NGRAM_INJECT: u32 = 23;
/// Appends the present token to the block keys of a sparse attention and
/// rotates the query of its indexer ([`IndexAppendArgs`]).
pub const DECODE_OPERATOR_INDEX_APPEND: u32 = 24;
/// Score of every complete block against the query of the indexer
/// ([`BlockScoresArgs`]).
pub const DECODE_OPERATOR_BLOCK_SCORES: u32 = 25;
/// Selection of the blocks of the greatest score ([`BlockSelectArgs`]).
pub const DECODE_OPERATOR_BLOCK_SELECT: u32 = 26;
/// Matrix-matrix product over a batch of tokens, in any of the weight
/// formats of the matrix-vector products ([`MatmulArgs`]).
pub const DECODE_OPERATOR_MATMUL: u32 = 27;
/// Products of a batch of tokens with the matrices that the routing record of
/// each token selects, grouped by matrix ([`RoutedMatmulArgs`]).
pub const DECODE_OPERATOR_ROUTED_MATMUL: u32 = 28;
/// Attention of a batch of consecutive tokens over the key/value cache, each
/// token over the positions up to its own ([`AttentionBatchArgs`]).
pub const DECODE_OPERATOR_ATTENTION_BATCH: u32 = 29;
/// Sum of a vector and its counterpart on another card, which the host
/// carries between the cards during the launch ([`ExchangeSumArgs`]).
pub const DECODE_OPERATOR_EXCHANGE_SUM: u32 = 30;
/// Number of operator codes; every code is below it.
pub const DECODE_OPERATORS: u32 = 31;

/// [`GateArgs::activation`]: `silu(x) = x / (1 + e^-x)`.
pub const DECODE_GATE_SILU: u32 = 0;
/// [`GateArgs::activation`]: `sigmoid(x) = 1 / (1 + e^-x)`.
pub const DECODE_GATE_SIGMOID: u32 = 1;

/// [`RopeAppendArgs::style`]: dimensions `2 i` and `2 i + 1` form pair `i`
/// (the original Llama arrangement; GGUF `llama` models).
pub const DECODE_ROPE_INTERLEAVED: u32 = 0;
/// [`RopeAppendArgs::style`]: dimensions `i` and `i + r / 2` form pair `i`,
/// for `r` rotated dimensions (GPT-NeoX arrangement; GGUF `qwen2` models).
pub const DECODE_ROPE_HALVES: u32 = 1;

/// `cache_format` of [`RopeAppendArgs`] and [`DecodeAttentionArgs`]: f32
/// key and value caches ([`key_cache_index`], [`value_cache_index`],
/// [`kv_cache_bytes`]).
pub const DECODE_CACHE_F32: u32 = 0;
/// `cache_format` of [`RopeAppendArgs`] and [`DecodeAttentionArgs`]: f16
/// key and value caches ([`key_cache_f16_index`],
/// [`value_cache_f16_index`], [`kv_cache_f16_bytes`]), half the bytes of
/// [`DECODE_CACHE_F32`].
pub const DECODE_CACHE_F16: u32 = 1;

/// `prefetch_scope` of [`DecodeAttentionArgs`]: the item of every query
/// head requests its keys and values by PrefetchVA, so that each line of a
/// group's keys and values is requested once by each Minion of the group.
pub const DECODE_ATTENTION_PREFETCH_EVERY_HEAD: u32 = 0;
/// `prefetch_scope` of [`DecodeAttentionArgs`]: only the item of the first
/// query head of each group (`head % (query_heads / kv_heads) == 0`)
/// requests its keys and values by PrefetchVA. The items of the other heads
/// of the group read the same lines, on the same shire, and find them in its
/// L2 once requested, so each line is requested once per shire.
pub const DECODE_ATTENTION_PREFETCH_FIRST_HEAD: u32 = 1;

/// `value_prefetch` of [`DecodeAttentionArgs`]: the value rows are
/// requested by PrefetchVA while the scores are computed, at the offset of
/// the key loads from the item's first key line, and the rows not yet
/// requested when the scores are complete, so that every value row of the
/// item is requested before the output accumulates.
pub const DECODE_ATTENTION_VALUES_WITH_SCORES: u32 = 0;
/// `value_prefetch` of [`DecodeAttentionArgs`]: the value rows are
/// requested by PrefetchVA while the output accumulates, to at least
/// `prefetch_lead_bytes` beyond the rows read, so that the lines held in L2
/// for an item are those of the lead rather than all of its value rows.
pub const DECODE_ATTENTION_VALUES_WITH_OUTPUT: u32 = 1;

/// The two fields that begin every decoding argument struct.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeHeader {
    /// One of the `DECODE_OPERATOR_*` codes.
    pub operator: u32,
    /// Participating shires; shires `0..n_shires` must all be launched.
    pub n_shires: u32,
}

// SAFETY: repr(C), two u32 fields, no padding.
unsafe impl DeviceArgs for DecodeHeader {}
const _: () = assert!(core::mem::size_of::<DecodeHeader>() == 8);

/// Arguments of [`DECODE_OPERATOR_CONVERT_F16`].
///
/// For each 32-bit input word `w`, the kernel writes three f32 results:
///
/// - `direct`: FCVT.PS.F16 applied to `w` itself;
/// - `low`: FCVT.PS.F16 applied to `w` with its low half copied into both
///   halves, as the matrix-vector product does for rows `16 g + i`;
/// - `high`: likewise with the high half, as for rows `16 g + 8 + i`.
///
/// `low` and `high` must equal the f32 values of the two halves whichever
/// half the instruction reads; `direct` equals one of them and identifies it.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvertF16Args {
    /// [`DECODE_OPERATOR_CONVERT_F16`].
    pub operator: u32,
    /// Participating shires.
    pub n_shires: u32,
    /// Device address of the input words.
    pub input: u64,
    /// Device address of the `direct` results, `words` f32.
    pub direct: u64,
    /// Device address of the `low` results, `words` f32.
    pub low: u64,
    /// Device address of the `high` results, `words` f32.
    pub high: u64,
    /// Number of input words; a nonzero multiple of [`DECODE_BLOCK`].
    pub words: u32,
    /// Zero.
    pub reserved: u32,
}

// SAFETY: repr(C), two u32, four u64 and two u32 fields, no padding.
unsafe impl DeviceArgs for ConvertF16Args {}
const _: () = assert!(core::mem::size_of::<ConvertF16Args>() == 48);

/// Arguments of the matrix-vector products [`DECODE_OPERATOR_MATVEC_F16`],
/// [`DECODE_OPERATOR_MATVEC_Q8_0`], [`DECODE_OPERATOR_MATVEC_Q4_K`] and
/// [`DECODE_OPERATOR_MATVEC_Q6_K`]: `output = W input + addend`, with `W` a
/// `rows x cols` matrix in the layout of [`f16_matrix_word_index`] or of the
/// quantised matrices (see the module documentation).
///
/// # Distribution
/// The first `whole_groups` row groups (rows `16 g .. 16 g + 16`) are
/// *whole*: each is one item over every column. The columns of each further
/// row group are divided into [`matvec_splits`] consecutive *splits* of
/// `split_columns` columns (the last may be shorter). With `W = whole_groups`
/// and `S` splits, item `i < W` is whole row group `i`, and item `i >= W`
/// is row group `W + (i - W) / S` over split `(i - W) % S`; item `i` is
/// computed by worker `(first_worker + i) % (32 n_shires)`. With one split
/// every row group is whole. The worker of a whole row group writes its output
/// line directly. Of a split row group, the worker of split `s > 0` *publishes*
/// its 16 partial sums: it writes them to slot `s - 1` of split row group
/// `g - W` in the workspace ([`matvec_partial_offset`]), writes the slot
/// back to L3, then writes `epoch` to the slot's flag line and writes that
/// back. The partial sums are *combined* in two levels, so that the serial
/// chain of L3 reads grows with `S / F + F` rather than `S`, with `F` =
/// [`MATVEC_COMBINE_FAN_IN`]. The worker of a split `h > 0` that is a multiple
/// of `F` adds to its own partial sums those of splits `h + 1 .. h + F`, in
/// that order, once each flag holds `epoch`, and publishes the total. The
/// worker of split 0 adds to its own those of splits `1 .. F` and then the
/// totals of splits `F, 2 F, ..`, adds the addend and writes the output line.
/// The order of summation is fixed, so the result does not depend on the
/// order of arrival; with at most `F` splits it is that of the splits.
///
/// Every worker computes its whole items and publishes all of its items that
/// await no other, then those of the splits `F, 2 F, ..`, and then combines
/// those of split 0. An item thus awaits only items of earlier stages, which
/// every worker completes before it waits in a later one: the schedule is free
/// of deadlock for any number of items per worker.
///
/// Whole row groups serve products of more row groups than workers: the
/// rounds in which every worker has a row group are left whole, and only
/// the row groups of the last, partial round are split, so that its items
/// are shorter and occupy more workers.
///
/// # Aliasing
/// `addend` may equal `output` (an in-place residual addition); `input` must
/// not overlap `output`, and the workspace overlaps no other buffer.
///
/// # Quantised matrices
/// With [`DECODE_OPERATOR_MATVEC_Q8_0`], `cols` and `split_columns` must be
/// multiples of [`Q8_0_BLOCK_COLUMNS`]; with [`DECODE_OPERATOR_MATVEC_Q4_K`]
/// and [`DECODE_OPERATOR_MATVEC_Q6_K`], of [`Q4_K_BLOCK_COLUMNS`] and
/// [`Q6_K_BLOCK_COLUMNS`] (256).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatvecArgs {
    /// One of the matrix-vector product codes.
    pub operator: u32,
    /// Participating shires.
    pub n_shires: u32,
    /// Device address of the matrix: [`f16_matrix_bytes`],
    /// [`q8_0_matrix_bytes`], [`q4_k_matrix_bytes`] or
    /// [`q6_k_matrix_bytes`] bytes.
    pub weights: u64,
    /// Device address of the input vector, `cols` f32.
    pub input: u64,
    /// Device address of the vector added to the product (a bias or the
    /// residual stream), `rows` f32; zero for none.
    pub addend: u64,
    /// Device address of the output vector, `rows` f32.
    pub output: u64,
    /// Rows of the matrix; a nonzero multiple of [`DECODE_BLOCK`].
    pub rows: u32,
    /// Columns of the matrix; a nonzero multiple of [`DECODE_BLOCK`].
    pub cols: u32,
    /// Columns of each split; a nonzero multiple of [`DECODE_BLOCK`] no
    /// greater than `cols`, and equal to `cols` for an unsplit product.
    pub split_columns: u32,
    /// Launch epoch written to the flags of published partial sums; nonzero,
    /// and distinct from that of the previous launch that used the
    /// workspace. Ignored with one split.
    pub epoch: u32,
    /// Device address of the workspace, [`matvec_workspace_bytes`] bytes
    /// for the `rows - 16 whole_groups` rows of the split row groups; zero,
    /// and ignored, with one split.
    pub workspace: u64,
    /// Row groups computed whole ahead of the split ones; at most `rows /
    /// 16`. Ignored with one split.
    pub whole_groups: u32,
    /// Lead of the L2 prefetch of the weights, in bytes; zero for none.
    /// Each worker keeps requested, by PrefetchVA to L2 in prefetches of
    /// [`MATVEC_PREFETCH_LINES`] lines, the lines of its item's weights from
    /// its loads to at least this many bytes beyond them, and prefetches no
    /// line outside the item's weights but the first, which may begin
    /// before them.
    pub prefetch_lead_bytes: u32,
    /// Worker of item 0, below `32 n_shires`: item `i` is computed by worker
    /// `(first_worker + i) % (32 n_shires)`.
    pub first_worker: u32,
    /// The relation to the adjacent products of a program, a union of
    /// [`MATVEC_JOINS_NEXT`], [`MATVEC_RAISES_LINE_FLAGS`] and
    /// [`MATVEC_AWAITS_LINE_FLAGS`], of which the last two exclude each
    /// other and all three are zero outside a program (see [`ProgramArgs`]).
    pub links: u32,
    /// Device address of the line flags, that of row group `g` being the line
    /// `g` [`MATVEC_SLOT_BYTES`] beyond it; zero, and ignored, for a product
    /// that neither raises nor awaits them.
    pub line_flags: u64,
}

/// [`MatvecArgs::links`]: no barrier separates the product from the phase
/// that follows, which must be a matrix-vector product as well
/// ([`program_phase_joinable`]).
pub const MATVEC_JOINS_NEXT: u32 = 1;
/// [`MatvecArgs::links`]: the worker that writes an output line then writes
/// `epoch`, which must be nonzero, to the line flag of the row group.
pub const MATVEC_RAISES_LINE_FLAGS: u32 = 2;
/// [`MatvecArgs::links`]: the worker that writes an output line first waits
/// until the line flag of the row group holds `epoch`, which must be that of
/// the product that raises it, and only then reads the addend.
pub const MATVEC_AWAITS_LINE_FLAGS: u32 = 4;

/// Splits whose partial sums one worker of a matrix-vector product combines
/// at the first level, its own included (see [`MatvecArgs`]).
pub const MATVEC_COMBINE_FAN_IN: u32 = 8;

/// Bytes of the line flags of a product of `rows` rows (see
/// [`MatvecArgs::line_flags`]): a slot for each row group, of which the
/// second line is the flag, as in the workspace. A line of the workspace of
/// a launcher therefore never serves both as a flag and for partial sums.
pub const fn matvec_line_flags_bytes(rows: u32) -> u64 {
    (rows / DECODE_BLOCK) as u64 * MATVEC_SLOT_BYTES
}

/// Lines of each L2 prefetch of a matrix-vector product with a nonzero
/// [`MatvecArgs::prefetch_lead_bytes`]: 1 KB, the largest PrefetchVA.
pub const MATVEC_PREFETCH_LINES: u32 = 16;

// SAFETY: repr(C), two u32, four u64, four u32, one u64, four u32 and one
// u64 fields, no padding.
unsafe impl DeviceArgs for MatvecArgs {}
const _: () = assert!(core::mem::size_of::<MatvecArgs>() == 88);

/// The name of [`MatvecArgs`] before et-llm 0.6, when it served the f16
/// product alone.
pub type MatvecF16Args = MatvecArgs;

/// Number of column splits of a matrix-vector product of `cols` columns with
/// `split_columns` columns per split (see [`MatvecArgs`]).
/// `split_columns` must be nonzero.
pub const fn matvec_splits(cols: u32, split_columns: u32) -> u32 {
    cols.div_ceil(split_columns)
}

/// Bytes of the workspace of a matrix-vector product of `rows` rows split
/// `splits` ways: two lines (the partial sums and the flag) for each split
/// after the first of each row group.
pub const fn matvec_workspace_bytes(rows: u32, splits: u32) -> u64 {
    let groups = (rows / DECODE_BLOCK) as u64;
    groups * (splits as u64).saturating_sub(1) * MATVEC_SLOT_BYTES
}

/// Bytes of one workspace slot of a split matrix-vector product: a line of
/// 16 partial sums followed by a flag line.
pub const MATVEC_SLOT_BYTES: u64 = 128;

/// Byte offset, within the workspace, of the partial sums that split `split`
/// (at least 1) of split row group `group` publishes, row groups being
/// counted from the first split one (see [`MatvecArgs`]); its flag is the
/// line that follows.
pub const fn matvec_partial_offset(group: u32, split: u32, splits: u32) -> u64 {
    (group as u64 * (splits as u64 - 1) + split as u64 - 1) * MATVEC_SLOT_BYTES
}

/// Arguments of [`DECODE_OPERATOR_MATMUL`]: `output_t = W input_t +
/// addend_t` for each token `t < tokens`, with `W` a `rows x cols` matrix in
/// one of the layouts of the matrix-vector products (see [`MatvecArgs`]).
///
/// # Arithmetic
/// Each worker converts the weights of a row group to f32 in strips of at
/// most [`MATMUL_STRIP_COLUMNS`] columns, once for the whole batch, and
/// accumulates `input W^T` by TensorFMA32 over tiles of 16 tokens, 16
/// columns and 16 rows. The weights are thus read from memory once per batch
/// rather than once per token. Each output element is accumulated over the
/// columns of its item in increasing order by fused operations.
///
/// # Distribution
/// Row groups are whole or split over their columns into the items of
/// [`MatvecArgs`]. The worker of a whole row group writes its output line of
/// every token directly. Of a split row group, the worker of every split,
/// the first included, writes one line of partial sums per token to the
/// workspace ([`matmul_partial_offset`]). When every partial sum has been
/// written, a barrier of the device separates this first stage from a
/// second, in which line `(g, t)` of split row group `g` and token `t` is
/// computed by worker `(g tokens + t) % (32 n_shires)`: it adds the partial
/// sums in the order of the splits, then the addend. The order of summation
/// is fixed, and no flag or epoch is held in the workspace.
///
/// # Scratchpad
/// Each worker uses [`MATMUL_SCRATCHPAD_LINES`] lines of the L2 scratchpad of
/// its shire from [`matmul_scratchpad_line`], whose former contents are lost.
///
/// # Aliasing
/// `addend` may equal `output` with equal strides (an in-place residual
/// addition); `input` must not overlap `output`, and the workspace overlaps
/// no other buffer.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatmulArgs {
    /// [`DECODE_OPERATOR_MATMUL`].
    pub operator: u32,
    /// Participating shires; at most [`BARRIER_MAX_SHIRES`] for a split
    /// product.
    pub n_shires: u32,
    /// Device address of the matrix, as [`MatvecArgs::weights`].
    pub weights: u64,
    /// Device address of the input vectors, each of `cols` f32.
    pub input: u64,
    /// Device address of the vectors added to the products, each of `rows`
    /// f32; zero for none.
    pub addend: u64,
    /// Device address of the output vectors, each of `rows` f32.
    pub output: u64,
    /// Device address of the workspace, [`matmul_workspace_bytes`] bytes for
    /// the `rows - 16 whole_groups` rows of the split row groups; zero, and
    /// ignored, with one split.
    pub workspace: u64,
    /// Operator code of the matrix-vector product whose weight layout the
    /// matrix has.
    pub weight_operator: u32,
    /// Rows of the matrix; a nonzero multiple of [`DECODE_BLOCK`].
    pub rows: u32,
    /// Columns of the matrix, as [`MatvecArgs::cols`].
    pub cols: u32,
    /// Tokens of the batch, from 1 to [`MATMUL_MAX_TOKENS`].
    pub tokens: u32,
    /// Bytes from one input vector to the next; whole lines, at least `4
    /// cols`.
    pub input_stride: u32,
    /// Bytes from one addend vector to the next; whole lines, and zero for
    /// one vector shared by all tokens.
    pub addend_stride: u32,
    /// Bytes from one output vector to the next; whole lines, at least `4
    /// rows`.
    pub output_stride: u32,
    /// Columns of each split, as [`MatvecArgs::split_columns`].
    pub split_columns: u32,
    /// Row groups computed whole ahead of the split ones; at most `rows /
    /// 16`. Ignored with one split.
    pub whole_groups: u32,
    /// Lead of the L2 prefetch of the weights, in bytes, as
    /// [`MatvecArgs::prefetch_lead_bytes`]; zero for none.
    pub prefetch_lead_bytes: u32,
}

// SAFETY: repr(C), two u32, five u64 and ten u32 fields, no padding.
unsafe impl DeviceArgs for MatmulArgs {}
const _: () = assert!(core::mem::size_of::<MatmulArgs>() == 88);

/// Greatest number of tokens of one matrix-matrix product ([`MatmulArgs`]).
pub const MATMUL_MAX_TOKENS: u32 = 128;

/// Columns of the weights that a matrix-matrix product converts to f32 at a
/// time ([`MatmulArgs`]).
pub const MATMUL_STRIP_COLUMNS: u32 = 64;

/// First line, within the L2 scratchpad of each shire, of those used by a
/// matrix-matrix product.
pub const MATMUL_SCRATCHPAD_FIRST_LINE: u32 = 32512;

/// Lines of the L2 scratchpad used by each Minion in a matrix-matrix
/// product: [`MATMUL_STRIP_COLUMNS`] lines of converted weights,
/// [`MATMUL_MAX_TOKENS`] lines of accumulators, lines of constants and, for
/// routed experts, the indices of every record of a batch as u16.
pub const MATMUL_SCRATCHPAD_LINES: u32 = 264;

/// First scratchpad line of Minion `minion` of a shire in a matrix-matrix
/// product, counted from the start of the scratchpad of that shire.
pub const fn matmul_scratchpad_line(minion: u32) -> u32 {
    MATMUL_SCRATCHPAD_FIRST_LINE + minion * MATMUL_SCRATCHPAD_LINES
}

/// Bytes of the workspace of a matrix-matrix product of `rows` split rows
/// over `tokens` tokens with `splits` splits: one line of 16 partial sums
/// for each row group, token and split, and none for an unsplit product.
pub const fn matmul_workspace_bytes(rows: u32, tokens: u32, splits: u32) -> u64 {
    if splits <= 1 {
        return 0;
    }
    matmul_partial_offset(rows / DECODE_BLOCK, 0, 0, tokens, splits)
}

/// Byte offset, within the workspace of a matrix-matrix product, of the
/// partial sums of split `split` for token `token` of split row group
/// `group`, row groups being counted from the first split one. The lines of
/// one row group and token are consecutive.
pub const fn matmul_partial_offset(
    group: u32,
    token: u32,
    split: u32,
    tokens: u32,
    splits: u32,
) -> u64 {
    ((group as u64 * tokens as u64 + token as u64) * splits as u64 + split as u64) * 64
}

/// Arguments of [`DECODE_OPERATOR_RMS_NORM`]: for each of `vectors`
/// consecutive vectors `x` of `length` elements,
/// `output[i] = x[i] / sqrt(mean(x^2) + epsilon) * weight[i]`, with one
/// weight vector shared by all.
///
/// A single vector (`vectors = 1`) is divided by lines. When `output` is
/// disjoint from `input` and `workspace` is nonzero, the shires cooperate:
/// line `l` of the output is computed by Minion `l % 32` of shire `(l /
/// 32) % n_shires`, and each shire that computes a line forms the mean
/// square of the whole input itself. Minion `m` of such a shire sums the
/// squares of input lines `m, m + 32, ..` into the eight lanes of a line of
/// the workspace ([`rms_norm_partial_offset`]), writes it back to memory
/// and joins the shire-local barrier of [`RMS_NORM_FLB_SHIRE`]; each
/// Minion that computes output lines then adds the 32 lines of its shire in
/// Minion order, so that every shire obtains the same factor, and scales
/// input lines it summed. When
/// `output` is disjoint from `input` and `workspace` is zero, line `l` is
/// computed by worker `l % (32 n_shires)`, and every such worker computes
/// the mean square of the whole input itself, in the same order, so that
/// all obtain the same factor; when `output` equals `input`, worker 0
/// computes every line alone, whatever `workspace`.
/// Several vectors (the heads of a query or key projection, normalised
/// before the rotary embedding) are divided whole: vector `v` is computed by
/// worker `v % (32 n_shires)`, which reads all of it before writing any of
/// it, so that `output` may equal `input` without restriction.
///
/// With several tokens, the vectors of token `t` begin `t` strides after those
/// of the first, and `v` counts the vectors of all the tokens in order: even
/// one vector for each token is divided whole. The reciprocal square root is
/// formed from FLOG.PS and FEXP.PS, refined by one Newton step, since FSQRT.PS
/// and FDIV.PS trap to emulation.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RmsNormArgs {
    /// [`DECODE_OPERATOR_RMS_NORM`].
    pub operator: u32,
    /// Participating shires.
    pub n_shires: u32,
    /// Device address of the input vectors, `vectors length` f32.
    pub input: u64,
    /// Device address of the weight vector, `length` f32.
    pub weight: u64,
    /// Device address of the output vectors, `vectors length` f32.
    pub output: u64,
    /// Elements of each vector; a nonzero multiple of [`DECODE_BLOCK`].
    pub length: u32,
    /// Bit pattern of the f32 `epsilon`.
    pub epsilon_bits: u32,
    /// Bit pattern of the f32 `1 / length`.
    pub inverse_length_bits: u32,
    /// Vectors, nonzero (zero in et-llm 0.5, where the field was reserved,
    /// and now rejected).
    pub vectors: u32,
    /// Device address of the workspace of the cooperative normalisation of
    /// one vector of one token, at least
    /// [`rms_norm_workspace_bytes`]`(n_shires)` bytes, line-aligned and
    /// disjoint from the vectors; zero for the normalisation without it.
    /// Ignored for several vectors and in place.
    pub workspace: u64,
    /// Tokens evaluated; nonzero.
    pub tokens: u32,
    /// Bytes from the first input vector of one token to that of the next;
    /// whole lines.
    pub input_stride_bytes: u32,
    /// Bytes from the first output vector of one token to that of the next;
    /// whole lines.
    pub output_stride_bytes: u32,
    /// Zero.
    pub reserved: u32,
}

// SAFETY: repr(C), two u32, three u64, four u32, one u64 and four u32 fields,
// no padding.
unsafe impl DeviceArgs for RmsNormArgs {}
const _: () = assert!(core::mem::size_of::<RmsNormArgs>() == 72);

/// FLB counter of each shire at which the Minions of a cooperative
/// [`DECODE_OPERATOR_RMS_NORM`] ([`RmsNormArgs`]), of a
/// [`DECODE_OPERATOR_STREAM_NORM`] ([`StreamNormArgs`]), of a
/// [`DECODE_OPERATOR_NGRAM_GATE`] ([`NgramGateArgs`]), of a
/// [`DECODE_OPERATOR_BLOCK_SELECT`] ([`BlockSelectArgs`]) or of a
/// [`DECODE_OPERATOR_MATMUL`] ([`MatmulArgs`]) meet. The last to arrive
/// sends one credit to FCC [`BARRIER_FCC_RELEASE`] of every Minion of its
/// shire, and each waits for that credit. The credit cannot be confused
/// with a release of the device-wide barrier: that release follows the
/// arrival of every worker, and this credit is sent only once every
/// Minion of the shire has passed the preceding device-wide barrier.
pub const RMS_NORM_FLB_SHIRE: u32 = 2;
const _: () = assert!(
    RMS_NORM_FLB_SHIRE < 32
        && RMS_NORM_FLB_SHIRE != BARRIER_FLB_SHIRE
        && RMS_NORM_FLB_SHIRE != BARRIER_FLB_COLLECTORS
);

/// Bytes of the workspace of a cooperative [`DECODE_OPERATOR_RMS_NORM`], of a
/// [`DECODE_OPERATOR_STREAM_NORM`] or of a [`DECODE_OPERATOR_NGRAM_GATE`], on
/// `n_shires` shires: one line per Minion.
pub const fn rms_norm_workspace_bytes(n_shires: u32) -> u64 {
    n_shires as u64 * MINIONS_PER_SHIRE as u64 * 64
}

/// Byte offset, within the workspace of [`rms_norm_workspace_bytes`], of the
/// line of partial sums of Minion `minion` of shire `shire`.
pub const fn rms_norm_partial_offset(shire: u32, minion: u32) -> u64 {
    (shire as u64 * MINIONS_PER_SHIRE as u64 + minion as u64) * 64
}

/// Arguments of [`DECODE_OPERATOR_ROPE_APPEND`] for `tokens` tokens from
/// `position`.
///
/// `qkv` holds the query (`query_heads head_dim`), key (`kv_heads
/// head_dim`) and value (`kv_heads head_dim`) projections of the token,
/// contiguously. The queries are rotated in place; the keys are rotated and
/// stored into the key cache, and the values copied into the value cache, at
/// `position`. The key projection in `qkv` is left unrotated.
///
/// The rotation of pair `p` at position `t` uses `cos` and `sin` from
/// `rope_table[(t rotated_dimensions / 2 + p) 2 ..]` ([`rope_table_index`]),
/// which the host computes, so that host and device rotate by identical
/// factors. Only the first `rotated_dimensions` dimensions of each head are
/// rotated.
///
/// The keys and values are stored in the format of `cache_format`. Each
/// rotated key is computed in f32, as the query is, and rounded to f16, if
/// the format is f16, by [`f16_bits_flushed_from_f32_bits`]; so are the
/// values.
///
/// Computed in scalar f32 arithmetic, in units dealt to the workers in
/// turn: each query head; each key cache line of each key head (one
/// dimension in f32, two in f16); and each line of each value row in f32,
/// or in f16 each line of the row when `head_dim` is a multiple of 32 and
/// otherwise the whole row; in that order. The units write disjoint lines:
/// with several tokens, one unit writes a key cache line for all the tokens
/// whose positions share it, and likewise a value row that does not occupy
/// whole lines.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RopeAppendArgs {
    /// [`DECODE_OPERATOR_ROPE_APPEND`].
    pub operator: u32,
    /// Participating shires.
    pub n_shires: u32,
    /// Device address of the query, key and value projections.
    pub qkv: u64,
    /// Device address of the rotation table, `context rotated_dimensions`
    /// f32.
    pub rope_table: u64,
    /// Device address of this layer's key cache,
    /// [`kv_cache_bytes`]`(kv_heads, head_dim, context)` bytes in f32 and
    /// [`kv_cache_f16_bytes`] in f16.
    pub key_cache: u64,
    /// Device address of this layer's value cache, of the same size.
    pub value_cache: u64,
    /// Position of the first token; less than `context`.
    pub position: u32,
    /// Capacity of the caches in positions; a nonzero multiple of
    /// [`DECODE_BLOCK`].
    pub context: u32,
    /// Head dimension; a nonzero multiple of [`DECODE_BLOCK`].
    pub head_dim: u32,
    /// Rotated dimensions of each head; even, nonzero and at most
    /// `head_dim`.
    pub rotated_dimensions: u32,
    /// Query heads; a multiple of `kv_heads`.
    pub query_heads: u32,
    /// Key/value heads.
    pub kv_heads: u32,
    /// [`DECODE_ROPE_INTERLEAVED`] or [`DECODE_ROPE_HALVES`].
    pub style: u32,
    /// [`DECODE_CACHE_F32`] or [`DECODE_CACHE_F16`].
    pub cache_format: u32,
    /// Tokens at consecutive positions from `position`; nonzero, the last
    /// below `context`.
    pub tokens: u32,
    /// Bytes from the projections of one token to that of the next; whole
    /// lines.
    pub qkv_stride_bytes: u32,
}

// SAFETY: repr(C), two u32, four u64 and ten u32 fields, no padding.
unsafe impl DeviceArgs for RopeAppendArgs {}
const _: () = assert!(core::mem::size_of::<RopeAppendArgs>() == 80);

/// Arguments of [`DECODE_OPERATOR_SWIGLU`]:
/// `output[i] = silu(gate[i]) up[i]` for each of `vectors` vectors, with
/// `gate` the first and `up` the second `length` elements of the part of
/// `gate_up` of the vector and `silu(x) = x / (1 + e^-x)`.
///
/// Line `l` of the output, counted over all the vectors, is computed by
/// worker `l % (32 n_shires)`. With one vector, `output` may equal `gate_up`
/// (the result then replaces the gate half).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwigluArgs {
    /// [`DECODE_OPERATOR_SWIGLU`].
    pub operator: u32,
    /// Participating shires.
    pub n_shires: u32,
    /// Device address of the gate and up projections, `2 length` f32 for
    /// each vector in turn.
    pub gate_up: u64,
    /// Device address of the output, `length` f32 for each vector in turn.
    pub output: u64,
    /// Elements of the output of one vector; a nonzero multiple of
    /// [`DECODE_BLOCK`].
    pub length: u32,
    /// Number of vectors; nonzero.
    pub vectors: u32,
}

// SAFETY: repr(C), two u32, two u64 and two u32 fields, no padding.
unsafe impl DeviceArgs for SwigluArgs {}
const _: () = assert!(core::mem::size_of::<SwigluArgs>() == 32);

/// Arguments of [`DECODE_OPERATOR_SHORT_CONVOLUTION`]: for each channel `c`
/// and a token at position `t`,
///
/// ```text
/// output[c] = silu(sum_{j < K} weights[j, c] x_{t - K + 1 + j}[c])
/// ```
///
/// with `K = kernel_length` and `x_s[c]` the projection of channel `c` of
/// the token at position `s`, zero for `s < 0`.
///
/// # Ring
/// The projections of the latest tokens form a ring of `ring_rows` rows of
/// `stride` f32: that of the token at position `s` is row `s % ring_rows`
/// ([`convolution_ring_row_offset`]), of which the leading `channels`
/// elements are convolved. The producer writes the row of the current token
/// before this operator runs, so that the history is never copied, and the
/// elements beyond `channels` are free for other projections of the same
/// product. The operator does not read the rows of positions below zero;
/// the ring therefore needs no initialisation at the start of a sequence.
///
/// # Weights
/// `kernel_length` rows of `channels` f32, row 0 applying to the oldest
/// token: the transpose of the GGUF tensor, which holds the `kernel_length`
/// weights of each channel consecutively.
///
/// # Tokens
/// The rows of all the `tokens` tokens precede the operator, so that the
/// ring holds at least `kernel_length + tokens - 1` rows. Line `l` of the
/// output, counted over the tokens in order, is computed by worker
/// `l % (32 n_shires)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShortConvolutionArgs {
    /// [`DECODE_OPERATOR_SHORT_CONVOLUTION`].
    pub operator: u32,
    /// Participating shires.
    pub n_shires: u32,
    /// Device address of the ring, `ring_rows stride` f32.
    pub projections: u64,
    /// Device address of the weights, `kernel_length channels` f32.
    pub weights: u64,
    /// Device address of the output, `channels` f32 for each token in turn.
    pub output: u64,
    /// Channels; a nonzero multiple of [`DECODE_BLOCK`].
    pub channels: u32,
    /// Elements of one row of the ring; a multiple of [`DECODE_BLOCK`] and
    /// at least `channels`.
    pub stride: u32,
    /// Tokens spanned by the kernel; nonzero.
    pub kernel_length: u32,
    /// Rows of the ring; at least `kernel_length + tokens - 1`.
    pub ring_rows: u32,
    /// Position of the first token within its sequence.
    pub position: u32,
    /// Tokens at consecutive positions; nonzero.
    pub tokens: u32,
}

// SAFETY: repr(C), two u32, three u64 and six u32 fields, no padding.
unsafe impl DeviceArgs for ShortConvolutionArgs {}
const _: () = assert!(core::mem::size_of::<ShortConvolutionArgs>() == 56);

/// Arguments of [`DECODE_OPERATOR_DELTA_RULE`]: for each value head `v`,
/// with key head `h = v % key_heads`, `n = head_length` and
/// `l2(x) = x / sqrt(sum x^2 + epsilon)`,
///
/// ```text
/// q = l2(query_h),   k = l2(key_h)
/// gamma = exp(decay_rate[v] softplus(alpha[v] + decay_offset[v]))
/// beta' = sigmoid(beta[v])
/// S'       = gamma S
/// d        = beta' (value_v - S' k)
/// S        = S' + d k^T
/// output_v = S q / sqrt(n)
/// ```
///
/// where `S` is the `n x n` state matrix of the head, held between tokens
/// in `state`, and `softplus(x) = ln(1 + e^x)`. At position 0 the state is
/// taken as zero and is not read, so that it needs no initialisation at the
/// start of a sequence.
///
/// # Evaluation
/// Since `S q = gamma (S_0 q) + d (k . q)` for the state `S_0` of the
/// previous token, both products with the state are formed in one pass over
/// `S_0`, and a second pass writes the updated state. The normalisations
/// enter as scalar factors, so that `q` and `k` are not copied.
///
/// With several tokens, the pass that writes the state of one token also
/// forms its products with the query and key of the next, so that the state
/// passes once through the worker for each token and is read from memory and
/// written back once for all. The operations and their order are those of
/// the tokens evaluated one at a time, and so are the results.
///
/// # Work items
/// The unit of work is 16 consecutive rows of the state of one value head,
/// which yield one line of the output and occupy `64 n` contiguous bytes of
/// the state ([`delta_rule_state_index`]). The `value_heads n / 16` units
/// are dealt to the workers in turn, in the order that visits every shire
/// before a second Minion of any.
///
/// # Deferred updates
/// With `records` nonzero the tokens are provisional: the state is not
/// updated by them, and what their updates consist of, `d / |k|`, the
/// unnormalised key and `gamma`, is recorded instead
/// ([`delta_rule_record_bytes`]). The state then lags behind the sequence. It
/// is that before the token at `position - pending`, and the updates of the
/// `pending` tokens that precede `position` are read from their records and
/// applied first, the leading `settled` of them to the state in memory and
/// the others, as those of the tokens evaluated, to a copy of the unit in the
/// workspace of the worker. A later evaluation may therefore resume after any
/// of the provisional tokens, without a copy of the state. The records form a
/// ring, that of the token at position `p` being row `p % record_rows`.
///
/// An evaluation of one token with one pending update that it settles, as in
/// generation token by token, passes over the state once and not twice,
/// since the products with the state are formed as the update is applied.
/// With no tokens, the operator settles pending updates alone. The results
/// are those of tokens that are not provisional, bit for bit.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaRuleArgs {
    /// [`DECODE_OPERATOR_DELTA_RULE`].
    pub operator: u32,
    /// Participating shires.
    pub n_shires: u32,
    /// Device address of the queries and keys of the key heads, then the
    /// values of the value heads: `(2 key_heads + value_heads) n` f32 for
    /// each token in turn.
    pub qkv: u64,
    /// Device address of the decay inputs, `value_heads` f32.
    pub alpha: u64,
    /// Device address of the update-rate inputs, before the sigmoid,
    /// `value_heads` f32.
    pub beta: u64,
    /// Device address of the decay rates, `value_heads` f32, negative in a
    /// state that decays.
    pub decay_rate: u64,
    /// Device address of the offsets added to `alpha`, `value_heads` f32.
    pub decay_offset: u64,
    /// Device address of the state, [`delta_rule_state_bytes`] bytes.
    pub state: u64,
    /// Device address of the output, `value_heads n` f32 for each token in
    /// turn.
    pub output: u64,
    /// Elements of each head; a nonzero multiple of [`DECODE_BLOCK`].
    pub head_length: u32,
    /// Heads of the queries and keys; nonzero.
    pub key_heads: u32,
    /// Heads of the values and states; a nonzero multiple of `key_heads`.
    pub value_heads: u32,
    /// Position of the first token within its sequence.
    pub position: u32,
    /// Bit pattern of the f32 epsilon; positive.
    pub epsilon_bits: u32,
    /// Bit pattern of the f32 scale of the output, `1 / sqrt(n)`.
    pub scale_bits: u32,
    /// Bytes of the state requested in L2 ahead of the loads of the first
    /// pass; zero for no prefetch.
    pub prefetch_lead_bytes: u32,
    /// Tokens at consecutive positions; nonzero unless `settled` is.
    pub tokens: u32,
    /// Bytes from the decay inputs of one token to those of the next, and
    /// between its update-rate inputs; whole lines.
    pub gate_stride_bytes: u32,
    /// Rows of the ring of records, at least `pending + tokens`; zero without
    /// records.
    pub record_rows: u32,
    /// Device address of the records, `record_rows`
    /// [`delta_rule_record_bytes`] bytes; zero when every token updates the
    /// state.
    pub records: u64,
    /// Device address of the workspace, [`delta_rule_workspace_bytes`] bytes;
    /// zero without records.
    pub workspace: u64,
    /// Recorded updates, those of the tokens before `position`, that the state
    /// lacks; at most `position`, and zero without records.
    pub pending: u32,
    /// Leading pending updates that are applied to the state in memory; at
    /// most `pending`.
    pub settled: u32,
}

// SAFETY: repr(C), two u32, seven u64, ten u32, two u64 and two u32 fields, no
// padding.
unsafe impl DeviceArgs for DeltaRuleArgs {}
const _: () = assert!(core::mem::size_of::<DeltaRuleArgs>() == 128);

/// Arguments of [`DECODE_OPERATOR_GATE`]: for each of `vectors` vectors `x`
/// of `value` and `z` of `gate`, consecutive and of `length` elements,
///
/// ```text
/// output = y activation(z)
/// y = x                                           without a weight
/// y = weight x / sqrt(sum x^2 / length + epsilon)  with one
/// ```
///
/// Without a weight, line `l` of the output is computed by worker
/// `l % (32 n_shires)`; with one, vector `i` is computed by worker
/// `i % (32 n_shires)`, both counted over the vectors of all the tokens in
/// order. `output` may equal `value` or `gate`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GateArgs {
    /// [`DECODE_OPERATOR_GATE`].
    pub operator: u32,
    /// Participating shires.
    pub n_shires: u32,
    /// Device address of the values, `vectors length` f32.
    pub value: u64,
    /// Device address of the gates before the activation, `vectors length`
    /// f32.
    pub gate: u64,
    /// Device address of the weight of the RMS normalisation, `length` f32,
    /// shared by the vectors; zero for no normalisation.
    pub weight: u64,
    /// Device address of the output, `vectors length` f32.
    pub output: u64,
    /// Elements of each vector; a nonzero multiple of [`DECODE_BLOCK`].
    pub length: u32,
    /// Vectors; nonzero.
    pub vectors: u32,
    /// Bit pattern of the f32 epsilon of the normalisation.
    pub epsilon_bits: u32,
    /// Bit pattern of the f32 `1 / length`.
    pub inverse_length_bits: u32,
    /// [`DECODE_GATE_SILU`] or [`DECODE_GATE_SIGMOID`].
    pub activation: u32,
    /// Tokens evaluated; nonzero.
    pub tokens: u32,
    /// Bytes from the values of one token to that of the next; whole lines.
    pub value_stride_bytes: u32,
    /// Bytes from the gates of one token to that of the next; whole lines.
    pub gate_stride_bytes: u32,
    /// Bytes from the output of one token to that of the next; whole lines.
    pub output_stride_bytes: u32,
    /// Zero.
    pub reserved: u32,
}

// SAFETY: repr(C), two u32, four u64 and ten u32 fields, no padding.
unsafe impl DeviceArgs for GateArgs {}
const _: () = assert!(core::mem::size_of::<GateArgs>() == 80);

/// Slots of the routing record of [`RouteArgs`]: the largest number of
/// experts selected for a token, the shared expert included.
pub const ROUTING_SLOTS: usize = 16;
/// Byte offset of the f32 scales within the routing record; the u32 expert
/// indices precede them.
pub const ROUTING_SCALES_OFFSET: u64 = 64;
/// Bytes of the routing record.
pub const ROUTING_BYTES: u64 = 128;
const _: () = assert!(ROUTING_SLOTS * 4 == ROUTING_SCALES_OFFSET as usize);
const _: () = assert!(ROUTING_BYTES == 2 * ROUTING_SCALES_OFFSET);

/// Arguments of [`DECODE_OPERATOR_ROUTE`]: selects the `used` experts of
/// largest logit and computes their weights
///
/// ```text
/// weight_s = e^logit(expert_s) / sum_{t < used} e^logit(expert_t)
/// ```
///
/// which equal the probabilities of a softmax over all experts divided by
/// the sum of those selected.
///
/// # Routing record
/// The result is a record of [`ROUTING_BYTES`] bytes. Its first line holds
/// the indices of the selected experts as u32, in descending order of logit
/// ([`select_experts`]); the line at [`ROUTING_SCALES_OFFSET`] holds the f32
/// scale of each slot: the weights in slots `0 .. used` and, with a shared
/// expert, `sigmoid(logits[experts])` in slot `used`. The remaining elements
/// of both lines are zero.
///
/// One worker computes the record of a token, that of token `t` being Minion
/// `(t / n_shires) % 32` of shire `t % n_shires`. The logits are the output of
/// a matrix-vector product whose rows are the experts, followed by the gate of
/// the shared expert when there is one.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouteArgs {
    /// [`DECODE_OPERATOR_ROUTE`].
    pub operator: u32,
    /// Participating shires.
    pub n_shires: u32,
    /// Device address of the logits, `experts + shared_gate` f32.
    pub logits: u64,
    /// Device address of the routing records, [`ROUTING_BYTES`] bytes for
    /// each token in turn.
    pub routing: u64,
    /// Experts of the mixture; nonzero.
    pub experts: u32,
    /// Experts selected; nonzero, at most `experts`, and with `shared_gate`
    /// at most [`ROUTING_SLOTS`].
    pub used: u32,
    /// One when the logit of a shared expert's gate follows those of the
    /// experts, otherwise zero.
    pub shared_gate: u32,
    /// Tokens evaluated; nonzero.
    pub tokens: u32,
    /// Bytes from the logits of one token to that of the next; whole lines.
    pub logits_stride_bytes: u32,
    /// Zero.
    pub reserved: u32,
}

// SAFETY: repr(C), two u32, two u64 and six u32 fields, no padding.
unsafe impl DeviceArgs for RouteArgs {}
const _: () = assert!(core::mem::size_of::<RouteArgs>() == 48);

/// Arguments of [`DECODE_OPERATOR_ROUTED_MATVEC`]: the matrix-vector product
/// `product`, whose matrix is composed of matrices selected by a routing
/// record from an array of `matrices` matrices of `matrix_rows x
/// matrix_columns`, matrix `m` beginning `m matrix_stride` bytes from
/// `product.weights` in the layout of the product's format.
///
/// With `W_s` the matrix of the expert in slot `s` of the record, the
/// composite is one of
///
/// - *concatenated*: `product.cols == matrix_columns` and `product.rows ==
///   S matrix_rows`; rows `s matrix_rows ..` of the output are `W_s input`;
/// - *summed*: `product.rows == matrix_rows` and `product.cols == S
///   matrix_columns`; the output is `sum_s W_s input_s`, with `input_s` the
///   elements of the input from `s matrix_columns`.
///
/// The work items are those of [`MatvecArgs`] for the composite. Each reads
/// the weights of one matrix: in the summed composite `whole_groups` must be
/// zero and `product.split_columns` a divisor of `matrix_columns`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoutedMatvecArgs {
    /// [`DECODE_OPERATOR_ROUTED_MATVEC`].
    pub operator: u32,
    /// Participating shires.
    pub n_shires: u32,
    /// The composite product; `product.operator` is the code of the
    /// matrix-vector product of the weight format.
    pub product: MatvecArgs,
    /// Device address of the routing record of [`RouteArgs`].
    pub routing: u64,
    /// Bytes between consecutive matrices of the array; a multiple of 64.
    pub matrix_stride: u64,
    /// Rows of each matrix; a nonzero multiple of [`DECODE_BLOCK`].
    pub matrix_rows: u32,
    /// Columns of each matrix; a nonzero multiple of the granularity of the
    /// format.
    pub matrix_columns: u32,
    /// Matrices of the array; an index beyond them fails the launch.
    pub matrices: u32,
    /// Zero.
    pub reserved: u32,
}

// SAFETY: repr(C), two u32, an 88-byte struct without padding, two u64 and
// four u32 fields, no padding.
unsafe impl DeviceArgs for RoutedMatvecArgs {}
const _: () = assert!(core::mem::size_of::<RoutedMatvecArgs>() == 128);

/// Matrices `S` composed by [`RoutedMatvecArgs`] from matrices of
/// `matrix_rows x matrix_columns` into one of `rows x cols`; zero when the
/// shapes admit neither composite or `S` exceeds [`ROUTING_SLOTS`].
pub const fn routed_matvec_slots(
    rows: u32,
    cols: u32,
    matrix_rows: u32,
    matrix_columns: u32,
) -> u32 {
    if matrix_rows == 0 || matrix_columns == 0 {
        return 0;
    }
    let slots = if cols == matrix_columns && rows.is_multiple_of(matrix_rows) {
        rows / matrix_rows
    } else if rows == matrix_rows && cols.is_multiple_of(matrix_columns) {
        cols / matrix_columns
    } else {
        0
    };
    if slots <= ROUTING_SLOTS as u32 {
        slots
    } else {
        0
    }
}

/// [`RoutedMatmulArgs::combination`]: the products of the slots of a token
/// are concatenated in the order of its record.
pub const ROUTED_MATMUL_CONCATENATE: u32 = 0;
/// [`RoutedMatmulArgs::combination`]: the products of the slots of a token
/// are summed.
pub const ROUTED_MATMUL_SUM: u32 = 1;

/// Greatest number of matrices in the array of a [`RoutedMatmulArgs`].
pub const ROUTED_MATMUL_MAX_MATRICES: u32 = 1024;

/// Arguments of [`DECODE_OPERATOR_ROUTED_MATMUL`]: for each token `t <
/// tokens`, the product of [`RoutedMatvecArgs`] with the matrices that the
/// first `slots` indices of routing record `t` select.
///
/// With `W_s` the matrix of slot `s` of token `t`, `R` and `C` the
/// `matrix_rows` and `matrix_columns`, the output of token `t` is
///
/// - [`ROUTED_MATMUL_CONCATENATE`]: `W_s input_t` in elements `s R ..`, for
///   an output of `slots R` elements and an input of `C`;
/// - [`ROUTED_MATMUL_SUM`]: `sum_s W_s input_ts`, with `input_ts` the
///   elements of `input_t` from `s C`, for an output of `R` elements and an
///   input of `slots C`;
///
/// plus the addend of the token, if any.
///
/// # Distribution
/// Every worker reads all the records and numbers the matrices that they
/// name, `d`, in the order of their first appearance (token by token, slot by
/// slot). Item `d G + g`, with `G = R / 16`, is row group `g` of matrix `d`
/// for every token and slot that names it, and belongs to worker `(d G + g) %
/// (32 n_shires)`. The arithmetic of an item is that of [`MatmulArgs`], its
/// batch being those tokens.
///
/// Concatenated products are written to the output directly. Summed ones are
/// written to the workspace, as the partial sums of split `s`
/// ([`matmul_partial_offset`] with `slots` splits); after a barrier of the
/// device, line `(g, t)` of the output is computed by worker `(g tokens + t)
/// % (32 n_shires)`, which adds them in the order of the slots, then the
/// addend. The result does not depend on the other tokens of the batch.
///
/// # Records
/// The indices of the first `slots` slots of a record must be distinct, as
/// those of [`RouteArgs`] are, and less than `matrices`; otherwise the launch
/// fails.
///
/// # Scratchpad and aliasing
/// As for [`MatmulArgs`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoutedMatmulArgs {
    /// [`DECODE_OPERATOR_ROUTED_MATMUL`].
    pub operator: u32,
    /// Participating shires; at most [`BARRIER_MAX_SHIRES`] for a sum.
    pub n_shires: u32,
    /// Device address of the first matrix of the array.
    pub weights: u64,
    /// Device address of the input vectors.
    pub input: u64,
    /// Device address of the vectors added to the products, of the length of
    /// an output vector; zero for none.
    pub addend: u64,
    /// Device address of the output vectors.
    pub output: u64,
    /// Device address of the workspace of a sum, [`matmul_workspace_bytes`]
    /// bytes for `matrix_rows` rows and `slots` splits; zero, and ignored,
    /// for concatenated products.
    pub workspace: u64,
    /// Device address of the routing records, [`ROUTING_BYTES`] bytes for
    /// each token in turn.
    pub routing: u64,
    /// Bytes between consecutive matrices of the array; a multiple of 64.
    pub matrix_stride: u64,
    /// Rows of each matrix; a nonzero multiple of [`DECODE_BLOCK`].
    pub matrix_rows: u32,
    /// Columns of each matrix; a nonzero multiple of the granularity of the
    /// format.
    pub matrix_columns: u32,
    /// Matrices of the array, at most [`ROUTED_MATMUL_MAX_MATRICES`].
    pub matrices: u32,
    /// Matrices selected for each token, from 1 to [`ROUTING_SLOTS`].
    pub slots: u32,
    /// Tokens of the batch, from 1 to [`MATMUL_MAX_TOKENS`].
    pub tokens: u32,
    /// Operator code of the matrix-vector product whose weight layout the
    /// matrices have.
    pub weight_operator: u32,
    /// [`ROUTED_MATMUL_CONCATENATE`] or [`ROUTED_MATMUL_SUM`].
    pub combination: u32,
    /// Bytes from one input vector to the next, as
    /// [`MatmulArgs::input_stride`].
    pub input_stride: u32,
    /// Bytes from one addend vector to the next, as
    /// [`MatmulArgs::addend_stride`].
    pub addend_stride: u32,
    /// Bytes from one output vector to the next, as
    /// [`MatmulArgs::output_stride`].
    pub output_stride: u32,
    /// Lead of the L2 prefetch of the weights, in bytes, as
    /// [`MatvecArgs::prefetch_lead_bytes`]; zero for none.
    pub prefetch_lead_bytes: u32,
    /// Greatest number of tokens naming a matrix for which its products are
    /// those of the matrix-vector product, one token after another; zero for
    /// none. The conversion of the weights for the tensor operations takes
    /// about as many instructions as such a product, and is repaid only by
    /// several tokens. The results of the two differ in rounding.
    pub direct_tokens: u32,
}

// SAFETY: repr(C), two u32, seven u64 and twelve u32 fields, no padding.
unsafe impl DeviceArgs for RoutedMatmulArgs {}
const _: () = assert!(core::mem::size_of::<RoutedMatmulArgs>() == 112);

/// Arguments of [`DECODE_OPERATOR_SCALED_SWIGLU`]: for each of `vectors`
/// vectors `v`,
///
/// ```text
/// output_v[i] = scales[v] silu(gate_v[i]) up_v[i]
/// ```
///
/// with `gate_v` and `up_v` the `length` elements of `gate_up` from `2 v
/// length` and `(2 v + 1) length`, and `output_v` those of the output from
/// `v length`.
///
/// Line `l` of the output, counted over the vectors of all the tokens in
/// order, is computed by worker `l % (32 n_shires)`. The output overlaps
/// neither `gate_up` nor the scales.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScaledSwigluArgs {
    /// [`DECODE_OPERATOR_SCALED_SWIGLU`].
    pub operator: u32,
    /// Participating shires.
    pub n_shires: u32,
    /// Device address of the gate and up projections, `2 vectors length`
    /// f32.
    pub gate_up: u64,
    /// Device address of the output, `vectors length` f32.
    pub output: u64,
    /// Device address of the scales, `vectors` f32; 4-byte aligned.
    pub scales: u64,
    /// Elements of each output vector; a nonzero multiple of
    /// [`DECODE_BLOCK`].
    pub length: u32,
    /// Vectors; nonzero.
    pub vectors: u32,
    /// Tokens evaluated; nonzero.
    pub tokens: u32,
    /// Bytes from the projections of one token to that of the next; whole
    /// lines.
    pub gate_up_stride_bytes: u32,
    /// Bytes from the output of one token to that of the next; whole lines.
    pub output_stride_bytes: u32,
    /// Bytes from the scales of one token to that of the next; whole lines.
    pub scales_stride_bytes: u32,
}

// SAFETY: repr(C), two u32, three u64 and six u32 fields, no padding.
unsafe impl DeviceArgs for ScaledSwigluArgs {}
const _: () = assert!(core::mem::size_of::<ScaledSwigluArgs>() == 56);

/// Arguments of [`DECODE_OPERATOR_STREAM_NORM`]: for each stream `s` of the
/// `n_streams` consecutive vectors `x_s` of `length` elements at `residual`,
/// each with a weight vector `w_s` of its own,
///
/// ```text
/// x_s      = x_s + 2 sigmoid(addend_scale z_s) a        with an addend a
/// output_s = w_s x_s / sqrt(sum x_s^2 / length + epsilon)
/// ```
///
/// with `z` the `n_streams` elements at `addend_logits`. The sums `x_s` are
/// written back to `residual`; without an addend the residual is only read.
///
/// The streams of the tokens follow one another, in the residual and in the
/// output alike, and `s` counts those of all the tokens; the weights of a
/// stream are the same for every token.
///
/// Stream `s` is evaluated by the 32 Minions of shire `s % n_shires`; Minion
/// `m` updates lines `m, m + 32, ..` of the stream, sums their squares into
/// its line of the workspace ([`rms_norm_partial_offset`]), and normalises
/// the same lines after the shire-local barrier of [`RMS_NORM_FLB_SHIRE`].
/// Each line of the residual is thus read once, for the addition and the
/// normalisation together. The other shires are idle.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamNormArgs {
    /// [`DECODE_OPERATOR_STREAM_NORM`].
    pub operator: u32,
    /// Participating shires.
    pub n_shires: u32,
    /// Device address of the streams, `n_streams length` f32.
    pub residual: u64,
    /// Device address of the weights, `n_streams length` f32.
    pub weight: u64,
    /// Device address of the normalised streams, `n_streams length` f32;
    /// disjoint from every other buffer.
    pub output: u64,
    /// Device address of the vector added to every stream, `length` f32;
    /// zero for none.
    pub addend: u64,
    /// Device address of the logits of the weights of the addend,
    /// `n_streams` f32, 4-byte aligned; zero without an addend.
    pub addend_logits: u64,
    /// Device address of the workspace, at least
    /// [`rms_norm_workspace_bytes`]`(n_shires)` bytes, line-aligned.
    pub workspace: u64,
    /// Elements of each stream; a nonzero multiple of [`DECODE_BLOCK`].
    pub length: u32,
    /// Streams; nonzero.
    pub n_streams: u32,
    /// Bit pattern of the f32 `epsilon`.
    pub epsilon_bits: u32,
    /// Bit pattern of the f32 `1 / length`.
    pub inverse_length_bits: u32,
    /// Bit pattern of the f32 `addend_scale`.
    pub addend_scale_bits: u32,
    /// Tokens evaluated; nonzero.
    pub tokens: u32,
    /// Bytes from the addend of one token to that of the next; whole lines.
    pub addend_stride_bytes: u32,
    /// Bytes from the logits of one token to that of the next; whole lines.
    pub logits_stride_bytes: u32,
}

// SAFETY: repr(C), two u32, six u64 and eight u32 fields, no padding.
unsafe impl DeviceArgs for StreamNormArgs {}
const _: () = assert!(core::mem::size_of::<StreamNormArgs>() == 88);

/// Arguments of [`DECODE_OPERATOR_SCALED_SILU`]:
/// `output[i] = silu(scale input[i])`.
///
/// Line `l` of the output, counted over the tokens in order, is computed by
/// worker `l % (32 n_shires)`.
/// `output` may equal `input`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScaledSiluArgs {
    /// [`DECODE_OPERATOR_SCALED_SILU`].
    pub operator: u32,
    /// Participating shires.
    pub n_shires: u32,
    /// Device address of the input, `length` f32.
    pub input: u64,
    /// Device address of the output, `length` f32.
    pub output: u64,
    /// Elements; a nonzero multiple of [`DECODE_BLOCK`].
    pub length: u32,
    /// Bit pattern of the f32 `scale`.
    pub scale_bits: u32,
    /// Tokens evaluated; nonzero.
    pub tokens: u32,
    /// Bytes from the input of one token to that of the next; whole lines.
    pub input_stride_bytes: u32,
    /// Bytes from the output of one token to that of the next; whole lines.
    pub output_stride_bytes: u32,
    /// Zero.
    pub reserved: u32,
}

// SAFETY: repr(C), two u32, two u64 and six u32 fields, no padding.
unsafe impl DeviceArgs for ScaledSiluArgs {}
const _: () = assert!(core::mem::size_of::<ScaledSiluArgs>() == 48);

/// Arguments of [`DECODE_OPERATOR_STREAM_SUM`]: for the `n_streams`
/// consecutive vectors `x_s` of `streams` and `z_s` of `gates`, of `length`
/// elements,
///
/// ```text
/// output[i] = scale sum_s x_s[i] sigmoid(z_s[i])
/// ```
///
/// The streams, the gates and the output of the tokens follow one another.
/// Line `l` of the output, counted over the tokens in order, is computed by
/// worker `l % (32 n_shires)`, in ascending order of the streams. The output
/// overlaps neither input.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamSumArgs {
    /// [`DECODE_OPERATOR_STREAM_SUM`].
    pub operator: u32,
    /// Participating shires.
    pub n_shires: u32,
    /// Device address of the streams, `n_streams length` f32.
    pub streams: u64,
    /// Device address of the gates before the sigmoid, `n_streams length`
    /// f32.
    pub gates: u64,
    /// Device address of the output, `length` f32.
    pub output: u64,
    /// Elements of each stream; a nonzero multiple of [`DECODE_BLOCK`].
    pub length: u32,
    /// Streams; nonzero.
    pub n_streams: u32,
    /// Bit pattern of the f32 `scale`.
    pub scale_bits: u32,
    /// Tokens evaluated; nonzero.
    pub tokens: u32,
}

// SAFETY: repr(C), two u32, three u64 and four u32 fields, no padding.
unsafe impl DeviceArgs for StreamSumArgs {}
const _: () = assert!(core::mem::size_of::<StreamSumArgs>() == 48);

/// Arguments of [`DECODE_OPERATOR_NGRAM_GATE`]: for each stream `s` of a
/// residual, with `K_s` and `v` the projections of an n-gram embedding to
/// the key of the stream and to the value common to all streams, and `q_s`
/// the stream normalised with the weights of the queries,
///
/// ```text
/// k_s      = key_norm_s K_s / sqrt(sum K_s^2 / length + epsilon)
/// score_s  = score_scale (k_s . q_s)
/// g_s      = sigmoid(sign(score_s) sqrt(max(|score_s|, 1e-6)))
/// output_s = convolution_norm_s (g_s v) / sqrt(sum (g_s v)^2 / length + epsilon)
/// ```
///
/// and `g_s` one half when the score is zero. `score_scale` is conventionally
/// `1 / sqrt(length)`.
///
/// The gate `g_s` is stored in each of the first eight elements of line `s`
/// of `gates`, and the output is the row of the current token in the ring of
/// [`NgramInjectArgs`].
///
/// Stream `s` is evaluated by the 32 Minions of shire `s % n_shires`, which
/// divide its lines as in [`StreamNormArgs`]. Minion `m` sums `K_s^2`,
/// `(key_norm_s K_s) q_s` and `v^2` over its lines, and stores the three sums
/// as the first three f32 of its line of the workspace, whose other elements
/// are zero.
/// After the shire-local barrier of [`RMS_NORM_FLB_SHIRE`] every Minion forms
/// the gate and writes the same lines of the output; Minion 0 writes the gate.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramGateArgs {
    /// [`DECODE_OPERATOR_NGRAM_GATE`].
    pub operator: u32,
    /// Participating shires.
    pub n_shires: u32,
    /// Device address of the projections: the keys, `n_streams length` f32,
    /// followed by the value, `length` f32.
    pub projections: u64,
    /// Device address of the normalised streams `q`, `n_streams length` f32.
    pub queries: u64,
    /// Device address of the weights of the normalisation of the keys,
    /// `n_streams length` f32.
    pub key_norm: u64,
    /// Device address of the weights of the normalisation of the gated
    /// value, `n_streams length` f32.
    pub convolution_norm: u64,
    /// Device address of the gates, `16 n_streams` f32.
    pub gates: u64,
    /// Device address of the output, `n_streams length` f32.
    pub output: u64,
    /// Device address of the workspace, at least
    /// [`rms_norm_workspace_bytes`]`(n_shires)` bytes, line-aligned.
    pub workspace: u64,
    /// Elements of each stream; a nonzero multiple of [`DECODE_BLOCK`].
    pub length: u32,
    /// Streams; nonzero.
    pub n_streams: u32,
    /// Bit pattern of the f32 `epsilon`.
    pub epsilon_bits: u32,
    /// Bit pattern of the f32 `1 / length`.
    pub inverse_length_bits: u32,
    /// Bit pattern of the f32 `score_scale`.
    pub score_scale_bits: u32,
    /// Zero.
    pub reserved: u32,
}

// SAFETY: repr(C), two u32, seven u64 and six u32 fields, no padding.
unsafe impl DeviceArgs for NgramGateArgs {}
const _: () = assert!(core::mem::size_of::<NgramGateArgs>() == 88);

/// Byte offset, within [`NgramGateArgs::gates`], of the line that holds the
/// gate of stream `stream`.
pub const fn ngram_gate_offset(stream: u32) -> u64 {
    stream as u64 * 64
}

/// Arguments of [`DECODE_OPERATOR_NGRAM_INJECT`]: for each element `c` of the
/// `n_streams length` elements of a residual `x`, of stream `s` and of
/// element `i` within it, and a token at position `t`,
///
/// ```text
/// x[c] = x[c] + g_s v[i] + silu(sum_{j < K} weights[j, c] r_{t - (K - 1 - j) dilation}[c])
/// ```
///
/// with `K = kernel_length`, `g_s` the gate of the stream ([`NgramGateArgs`]),
/// `v` the value projection of the n-gram embedding, and `r_p` the output of
/// [`DECODE_OPERATOR_NGRAM_GATE`] for the token at position `p`, zero for
/// `p < 0`.
///
/// The outputs of the latest tokens form a ring of `ring_rows` rows of
/// `n_streams length` f32, that of position `p` being row `p % ring_rows`
/// ([`convolution_ring_row_offset`]). The rows of positions below zero are
/// not read, so that the ring needs no initialisation at the start of a
/// sequence.
///
/// The weights are `kernel_length` rows of `n_streams length` f32, row 0
/// applying to the oldest token, as in [`ShortConvolutionArgs`].
///
/// Line `l` of the residual is updated by worker `l % (32 n_shires)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramInjectArgs {
    /// [`DECODE_OPERATOR_NGRAM_INJECT`].
    pub operator: u32,
    /// Participating shires.
    pub n_shires: u32,
    /// Device address of the streams, `n_streams length` f32; updated in
    /// place, and disjoint from every other buffer.
    pub residual: u64,
    /// Device address of the value `v`, `length` f32.
    pub value: u64,
    /// Device address of the gates, `16 n_streams` f32.
    pub gates: u64,
    /// Device address of the ring, `ring_rows n_streams length` f32.
    pub ring: u64,
    /// Device address of the weights, `kernel_length n_streams length` f32.
    pub weights: u64,
    /// Elements of each stream; a nonzero multiple of [`DECODE_BLOCK`].
    pub length: u32,
    /// Streams; nonzero.
    pub n_streams: u32,
    /// Weights of each channel; nonzero.
    pub kernel_length: u32,
    /// Tokens between the positions to which consecutive weights apply;
    /// nonzero.
    pub dilation: u32,
    /// Rows of the ring; at least `(kernel_length - 1) dilation + 1`.
    pub ring_rows: u32,
    /// Position of the token within its sequence.
    pub position: u32,
}

// SAFETY: repr(C), two u32, five u64 and six u32 fields, no padding.
unsafe impl DeviceArgs for NgramInjectArgs {}
const _: () = assert!(core::mem::size_of::<NgramInjectArgs>() == 72);

/// Whether the blocks of a sparse attention may hold `block_length` tokens:
/// 2, 4, 8 or 16, so that every block lies within one cache block of
/// [`DECODE_BLOCK`] positions.
pub const fn selection_block_length_allowed(block_length: u32) -> bool {
    matches!(block_length, 2 | 4 | 8 | 16)
}

/// Arguments of [`DECODE_OPERATOR_INDEX_APPEND`]. With `L = block_length`
/// and the token at position `p`:
///
/// * when `p + 1` is not a multiple of `L`, `key` is copied to row `p % L`
///   of the open keys;
/// * otherwise the block `p / L` is complete. The mean of its `L` keys (the
///   open keys and `key`, summed in the order of the positions from zero)
///   is normalised by the root of its mean square, weighted by `key_norm`,
///   rotated at the position of the first token of the block, and stored in
///   the block keys at [`block_key_index`].
///
/// The open keys have room for `open_blocks` blocks, block `b` occupying the
/// rows of place `b % open_blocks`. With more than one, the tokens at the
/// latest positions may be evaluated again, as after a rejected draft: the
/// keys of a block remain until `open_blocks` further blocks have begun.
///
/// When more than `block_count` blocks are complete, each head of `query`
/// is normalised, weighted by `query_norm`, rotated at `p` and stored in
/// `rotated_query`; no later operator reads `rotated_query` otherwise, and
/// it is then left unchanged. The rotation is that of [`RopeAppendArgs`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexAppendArgs {
    /// [`DECODE_OPERATOR_INDEX_APPEND`].
    pub operator: u32,
    /// Participating shires.
    pub n_shires: u32,
    /// Device address of the key of the token, `key_length` f32.
    pub key: u64,
    /// Device address of the queries, `query_heads key_length` f32.
    pub query: u64,
    /// Device address of the weights of the key normalisation, `key_length`
    /// f32.
    pub key_norm: u64,
    /// Device address of the weights of the query normalisation,
    /// `key_length` f32, common to the heads.
    pub query_norm: u64,
    /// Device address of the rotation table, `context rotated_dimensions`
    /// f32 ([`rope_table_index`]).
    pub rope_table: u64,
    /// Device address of the open keys, `open_blocks (block_length - 1)
    /// key_length` f32.
    pub open_keys: u64,
    /// Device address of the block keys, [`block_key_bytes`] bytes.
    pub block_keys: u64,
    /// Device address of the rotated queries, `query_heads key_length` f32.
    pub rotated_query: u64,
    /// Heads of the query; nonzero.
    pub query_heads: u32,
    /// Elements of a key; a nonzero multiple of [`DECODE_BLOCK`].
    pub key_length: u32,
    /// Tokens of a block ([`selection_block_length_allowed`]).
    pub block_length: u32,
    /// Blocks that an attention reads at most; nonzero.
    pub block_count: u32,
    /// Position of the token within its sequence; below `context`.
    pub position: u32,
    /// Capacity in positions; a nonzero multiple of [`DECODE_BLOCK`].
    pub context: u32,
    /// [`DECODE_ROPE_INTERLEAVED`] or [`DECODE_ROPE_HALVES`].
    pub style: u32,
    /// Dimensions that are rotated; even, nonzero and at most `key_length`.
    pub rotated_dimensions: u32,
    /// Bit pattern of the epsilon added to the mean square.
    pub epsilon_bits: u32,
    /// Bit pattern of `1 / key_length`.
    pub inverse_length_bits: u32,
    /// Blocks for which the open keys have room; nonzero.
    pub open_blocks: u32,
    /// Zero.
    pub reserved: u32,
}

// SAFETY: repr(C), two u32, eight u64 and twelve u32 fields, no padding.
unsafe impl DeviceArgs for IndexAppendArgs {}
const _: () = assert!(core::mem::size_of::<IndexAppendArgs>() == 120);

/// Arguments of [`DECODE_OPERATOR_BLOCK_SCORES`]: the score of each
/// complete block is `sum_h max(0, q_h . k)` over the heads `h` of the
/// query, with `k` the key of the block. The operator does nothing when at
/// most `block_count` blocks are complete.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockScoresArgs {
    /// [`DECODE_OPERATOR_BLOCK_SCORES`].
    pub operator: u32,
    /// Participating shires.
    pub n_shires: u32,
    /// Device address of the rotated queries, `query_heads key_length` f32.
    pub rotated_query: u64,
    /// Device address of the block keys, [`block_key_bytes`] bytes.
    pub block_keys: u64,
    /// Device address of the scores, [`selection_bytes`] bytes: one f32 for
    /// each block. The scores of incomplete blocks within a written line
    /// are -1.
    pub scores: u64,
    /// Heads of the query; nonzero.
    pub query_heads: u32,
    /// Elements of a key; a nonzero multiple of [`DECODE_BLOCK`].
    pub key_length: u32,
    /// Tokens of a block ([`selection_block_length_allowed`]).
    pub block_length: u32,
    /// Blocks that an attention reads at most; nonzero.
    pub block_count: u32,
    /// Position of the token within its sequence; below `context`.
    pub position: u32,
    /// Capacity in positions; a nonzero multiple of [`DECODE_BLOCK`].
    pub context: u32,
    /// Lead of the L2 prefetch of the block keys, in bytes; zero for none.
    pub prefetch_lead_bytes: u32,
    /// Zero.
    pub reserved: u32,
}

// SAFETY: repr(C), two u32, three u64 and eight u32 fields, no padding.
unsafe impl DeviceArgs for BlockScoresArgs {}
const _: () = assert!(core::mem::size_of::<BlockScoresArgs>() == 64);

/// Arguments of [`DECODE_OPERATOR_BLOCK_SELECT`]: marks the tokens of the
/// `block_count` complete blocks of the greatest score, of which the earlier
/// precedes among equals, and those of the incomplete last block up to
/// `position`. Every complete block is selected when there are at most
/// `block_count`, and the scores are then not read. The masks of the cache
/// blocks up to that of `position`, and the remainder of their last line,
/// are written.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockSelectArgs {
    /// [`DECODE_OPERATOR_BLOCK_SELECT`].
    pub operator: u32,
    /// Participating shires.
    pub n_shires: u32,
    /// Device address of the scores ([`BlockScoresArgs::scores`]); none is
    /// negative or NaN among those of the complete blocks.
    pub scores: u64,
    /// Device address of the selection, [`selection_bytes`] bytes: the mask
    /// of cache block `c` is the u16 at [`selection_mask_offset`], and its
    /// bit `i` stands for position `16 c + i`.
    pub selection: u64,
    /// Tokens of a block ([`selection_block_length_allowed`]).
    pub block_length: u32,
    /// Blocks that an attention reads at most; nonzero.
    pub block_count: u32,
    /// Position of the token within its sequence; below `context`.
    pub position: u32,
    /// Capacity in positions; a nonzero multiple of [`DECODE_BLOCK`].
    pub context: u32,
}

// SAFETY: repr(C), two u32, two u64 and four u32 fields, no padding.
unsafe impl DeviceArgs for BlockSelectArgs {}
const _: () = assert!(core::mem::size_of::<BlockSelectArgs>() == 40);

/// Key of the f32 bit pattern `bits` whose order as a signed integer is that
/// of the f32 values: the two zeros are equal, and every NaN is above
/// infinity, so that a NaN logit is selected and its weights expose it.
const fn logit_order_key(bits: u32) -> i32 {
    let magnitude = bits & 0x7FFF_FFFF;
    if magnitude > 0x7F80_0000 {
        i32::MAX
    } else if bits == magnitude {
        magnitude as i32
    } else {
        -(magnitude as i32)
    }
}

/// Writes to `selected` the indices of its length's number of largest logits
/// in descending order, equal logits in ascending order of index, given the
/// f32 bit patterns of the logits. The selection of
/// [`DECODE_OPERATOR_ROUTE`]; it uses no floating point.
///
/// `selected` must be no longer than `logit_bits` and [`ROUTING_SLOTS`];
/// elements beyond either are left unchanged.
pub fn select_experts(logit_bits: &[u32], selected: &mut [u32]) {
    let mut keys = [0_i32; ROUTING_SLOTS];
    let mut filled = 0;
    let capacity = selected.len().min(ROUTING_SLOTS);
    for (expert, &bits) in logit_bits.iter().enumerate() {
        let key = logit_order_key(bits);
        // Slot of the expert after every one selected so far whose key is
        // no smaller.
        let mut slot = filled;
        while slot > 0 && keys[slot - 1] < key {
            slot -= 1;
        }
        if slot == capacity {
            continue;
        }
        filled = (filled + 1).min(capacity);
        for moved in (slot + 1..filled).rev() {
            keys[moved] = keys[moved - 1];
            selected[moved] = selected[moved - 1];
        }
        keys[slot] = key;
        selected[slot] = expert as u32;
    }
}

/// Arguments of [`DECODE_OPERATOR_ATTENTION`]: for each query head `h`,
///
/// ```text
/// output_h = softmax(q_h K_k^T scale) V_k,   k = h / (query_heads / kv_heads)
/// ```
///
/// over cache positions `0 .. positions`.
///
/// # Work items
/// The positions are taken in blocks of [`DECODE_BLOCK`], and the blocks in
/// chunks of `chunk_blocks`, the last chunk possibly shorter;
/// [`decode_attention_chunks`] gives their number `S`, which is 1 when
/// `chunk_blocks` is zero or covers every block. Each pair of a query head
/// and a chunk is one work item, computed by the worker that
/// [`decode_attention_worker`] names; [`DecodeAttentionItems`] enumerates
/// the items of a worker.
///
/// # Algorithm
/// An item computes the scores of its positions, 16 at a time from the
/// transposed key blocks, as the product of the query with the keys
/// multiplied by `scale log2(e)` (the factor `log2(e)` because FEXP.PS
/// computes `2^x`). It then forms their maximum `m`, the exponentials
/// `p = 2^(s - m)` (FEXP.PS) and their sum `l`, and the weighted sum `o`
/// of the value rows. The scores and exponentials occupy the item's lines
/// of the head's score region ([`decode_attention_scores_offset`]).
///
/// When `S = 1` the item writes `o FRCP(l)` to the output. Otherwise it
/// publishes `m`, `l` and `o` in its record
/// ([`decode_attention_record_offset`]), writes the record back to L3 and
/// then raises the record's flag, the nonzero launch `epoch`, also written
/// back to L3. After every item of a worker has been published, the worker
/// of item `(h, c)` combines the output lines `r = c, c + S, ..` of head
/// `h`: it waits for the flags of all `S` records of the head and forms
///
/// ```text
/// M = max_c m_c,   L = sum_c l_c 2^(m_c - M),   O_r = sum_c o_c,r 2^(m_c - M)
/// output line r = O_r FRCP(L)
/// ```
///
/// incrementally over `c = 0, 1, ..`, rescaling the running sums whenever
/// the running maximum rises. Every worker publishes all of its items
/// before it waits for any flag, so no wait is circular.
///
/// The caches are read in the format of `cache_format`; f16 elements are
/// converted exactly to f32, and the arithmetic is the same in both
/// formats.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeAttentionArgs {
    /// [`DECODE_OPERATOR_ATTENTION`].
    pub operator: u32,
    /// Participating shires.
    pub n_shires: u32,
    /// Device address of the rotated queries, `query_heads head_dim` f32.
    pub query: u64,
    /// Device address of the layer's key cache.
    pub key_cache: u64,
    /// Device address of the layer's value cache.
    pub value_cache: u64,
    /// Device address of the output, `query_heads head_dim` f32.
    pub output: u64,
    /// Device address of the workspace,
    /// [`decode_attention_workspace_bytes`] bytes.
    pub workspace: u64,
    /// Query heads; a nonzero multiple of `kv_heads`.
    pub query_heads: u32,
    /// Key/value heads; nonzero.
    pub kv_heads: u32,
    /// Head dimension; a nonzero multiple of [`DECODE_BLOCK`].
    pub head_dim: u32,
    /// Cache positions attended to; nonzero and at most `context`.
    pub positions: u32,
    /// Capacity of the caches in positions; a nonzero multiple of
    /// [`DECODE_BLOCK`].
    pub context: u32,
    /// Bit pattern of the f32 `scale log2(e)`.
    pub scale_log2_bits: u32,
    /// Blocks of [`DECODE_BLOCK`] positions in each chunk; zero for one
    /// chunk of every position.
    pub chunk_blocks: u32,
    /// Launch epoch, distinct from that of the previous use of the
    /// workspace; nonzero when there is more than one chunk.
    pub epoch: u32,
    /// Lead of the L2 prefetch of the caches, in bytes; zero for none.
    /// Each item that `prefetch_scope` names, after invalidating its key
    /// block range and value rows, requests them by PrefetchVA to L2 in
    /// prefetches of [`MATVEC_PREFETCH_LINES`] lines: the keys to at least
    /// this many bytes beyond its key loads, and the values as
    /// `value_prefetch` directs.
    pub prefetch_lead_bytes: u32,
    /// [`DECODE_CACHE_F32`] or [`DECODE_CACHE_F16`].
    pub cache_format: u32,
    /// [`DECODE_ATTENTION_PREFETCH_EVERY_HEAD`] or
    /// [`DECODE_ATTENTION_PREFETCH_FIRST_HEAD`]: which items issue the
    /// prefetch of `prefetch_lead_bytes`.
    pub prefetch_scope: u32,
    /// [`DECODE_ATTENTION_VALUES_WITH_SCORES`] or
    /// [`DECODE_ATTENTION_VALUES_WITH_OUTPUT`]: when the items of
    /// `prefetch_scope` request their value rows. The value rows of a
    /// `selection` are requested with the output in either case.
    pub value_prefetch: u32,
    /// Device address of the selection of the positions attended to
    /// ([`BlockSelectArgs::selection`]), common to the heads; zero to attend
    /// to all of `positions`.
    pub selection: u64,
    /// Tokens of a block of the selection
    /// ([`selection_block_length_allowed`]); zero without a selection.
    pub selection_block_length: u32,
    /// Zero.
    pub reserved: u32,
}

// SAFETY: repr(C), two u32, five u64, twelve u32, one u64 and two u32
// fields; the u64 is at offset 96, so that there is no padding.
unsafe impl DeviceArgs for DecodeAttentionArgs {}
const _: () = assert!(core::mem::size_of::<DecodeAttentionArgs>() == 112);

/// Arguments of [`DECODE_OPERATOR_ATTENTION_BATCH`]: for each token `t <
/// tokens`, the attention of [`DecodeAttentionArgs`] over the cache positions
/// `0 .. first_positions + t`.
///
/// The caches hold the keys and values of the whole batch beforehand; a token
/// does not read those of the tokens after it. The output of a token is, bit
/// for bit, that of [`DECODE_OPERATOR_ATTENTION`] with the same
/// `chunk_blocks`, whatever the other tokens of the batch.
///
/// # Work items
/// The positions form the chunks of [`DecodeAttentionArgs`]: `S` chunks
/// ([`decode_attention_chunks`]) for the last token, and `S_t <= S` for token
/// `t`. An item is a query head, a chunk and a token. The items are numbered
/// by key/value head, then chunk, then token, then query head of the group,
/// and each worker takes a contiguous range of them
/// ([`AttentionBatchItems`]): the ranges differ in length by at most one
/// item, and a shire reads the keys and values of as few pairs of a key/value
/// head and a chunk as the division allows. The items of the chunks `S_t ..
/// S` of token `t` are empty.
///
/// The arithmetic of an item, the records of a token with several chunks and
/// their combination are those of [`DecodeAttentionArgs`]. Every worker
/// publishes all of its items before it waits for any flag.
///
/// # Workspace
/// First [`ATTENTION_BATCH_RECORDS`] records
/// ([`attention_batch_record_offset`]), then the scores of every token and
/// query head ([`attention_batch_scores_offset`]). The offsets of the flags
/// of the records depend on `head_dim` alone, so that a flag is overwritten
/// only by another flag; launches with a different `head_dim` must not share
/// a workspace.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionBatchArgs {
    /// [`DECODE_OPERATOR_ATTENTION_BATCH`].
    pub operator: u32,
    /// Participating shires.
    pub n_shires: u32,
    /// Device address of the rotated queries of the first token,
    /// `query_heads head_dim` f32.
    pub query: u64,
    /// Device address of the layer's key cache.
    pub key_cache: u64,
    /// Device address of the layer's value cache.
    pub value_cache: u64,
    /// Device address of the output of the first token, `query_heads
    /// head_dim` f32.
    pub output: u64,
    /// Device address of the workspace,
    /// [`attention_batch_workspace_bytes`] bytes.
    pub workspace: u64,
    /// Device address of the selection of the first token, as
    /// [`DecodeAttentionArgs::selection`]; zero to attend to all of the
    /// positions.
    pub selection: u64,
    /// Query heads; a nonzero multiple of `kv_heads`.
    pub query_heads: u32,
    /// Key/value heads; nonzero.
    pub kv_heads: u32,
    /// Head dimension; a nonzero multiple of [`DECODE_BLOCK`].
    pub head_dim: u32,
    /// Cache positions attended to by the first token; nonzero. Each later
    /// token attends to one more than its predecessor, the last to at most
    /// `context`.
    pub first_positions: u32,
    /// Capacity of the caches in positions; a nonzero multiple of
    /// [`DECODE_BLOCK`].
    pub context: u32,
    /// Tokens of the batch, from 1 to [`MATMUL_MAX_TOKENS`].
    pub tokens: u32,
    /// Bit pattern of the f32 `scale log2(e)`.
    pub scale_log2_bits: u32,
    /// As [`DecodeAttentionArgs::chunk_blocks`]. With more than one chunk,
    /// `tokens query_heads S` is at most [`ATTENTION_BATCH_RECORDS`].
    pub chunk_blocks: u32,
    /// Launch epoch, distinct from that of the previous use of the
    /// workspace; nonzero when there is more than one chunk.
    pub epoch: u32,
    /// As [`DecodeAttentionArgs::prefetch_lead_bytes`].
    pub prefetch_lead_bytes: u32,
    /// [`DECODE_CACHE_F32`] or [`DECODE_CACHE_F16`].
    pub cache_format: u32,
    /// As [`DecodeAttentionArgs::prefetch_scope`], for the items of each
    /// token.
    pub prefetch_scope: u32,
    /// As [`DecodeAttentionArgs::value_prefetch`].
    pub value_prefetch: u32,
    /// Tokens of a block of the selections
    /// ([`selection_block_length_allowed`]); zero without selections.
    pub selection_block_length: u32,
    /// Bytes from the queries of one token to those of the next; a multiple
    /// of 64.
    pub query_stride: u32,
    /// Bytes from the output of one token to that of the next; a multiple of
    /// 64 and at least the bytes of an output.
    pub output_stride: u32,
    /// Bytes from the selection of one token to that of the next; a multiple
    /// of 64.
    pub selection_stride: u32,
    /// Zero.
    pub reserved: u32,
}

// SAFETY: repr(C), two u32, six u64 and eighteen u32 fields, no padding.
unsafe impl DeviceArgs for AttentionBatchArgs {}
const _: () = assert!(core::mem::size_of::<AttentionBatchArgs>() == 128);

/// Arguments of [`DECODE_OPERATOR_EVICT`]: every launched shire evicts
/// `[address, address + bytes)` from its L1 and L2 caches and from L3, its
/// Minions taking contiguous shares of the range. Run once over the weights
/// after they are uploaded, so that no line left by an earlier process at
/// the same address can be read in place of the uploaded data.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvictArgs {
    /// [`DECODE_OPERATOR_EVICT`].
    pub operator: u32,
    /// Participating shires.
    pub n_shires: u32,
    /// Device address of the region; 64-byte aligned.
    pub address: u64,
    /// Bytes of the region.
    pub bytes: u64,
}

// SAFETY: repr(C), two u32 and two u64 fields, no padding.
unsafe impl DeviceArgs for EvictArgs {}
const _: () = assert!(core::mem::size_of::<EvictArgs>() == 24);

// ---------------------------------------------------------------------------
// Stream probe
// ---------------------------------------------------------------------------

/// [`StreamProbeArgs::mode`]: sixteen FLQ2 loads per 512 bytes, alternately
/// into f8..f15 and f16..f23, with no arithmetic: the rate of the loads
/// alone. The output line is not meaningful.
pub const STREAM_PROBE_LOAD: u32 = 0;
/// [`StreamProbeArgs::mode`]: the inner loop of [`DECODE_OPERATOR_MATVEC_F16`],
/// four columns (128 bytes) per iteration, each iteration's loads issued
/// together and consumed at once.
pub const STREAM_PROBE_MATVEC: u32 = 1;
/// [`StreamProbeArgs::mode`]: as [`STREAM_PROBE_MATVEC`], but the loads of
/// each block of four columns are issued before the arithmetic of the
/// previous block, so that one block of loads is always in flight. Reads up
/// to 256 bytes past the end of the stream.
pub const STREAM_PROBE_MATVEC_PIPELINED: u32 = 2;
/// [`StreamProbeArgs::mode`]: as [`STREAM_PROBE_MATVEC`], with each
/// iteration also issuing integer loads of the two lines `lead_bytes` ahead,
/// whose values are discarded. Reads up to `lead_bytes` past the end of the
/// stream.
pub const STREAM_PROBE_MATVEC_TOUCH: u32 = 3;
/// [`StreamProbeArgs::mode`]: [`STREAM_PROBE_MATVEC`] on the even hart, which
/// publishes its progress every 512 bytes, whilst the odd hart of the same
/// Minion loads one word of each line of the stream, keeping at most
/// `lead_bytes` ahead of the even hart. Reads up to `lead_bytes` past the end
/// of the stream.
pub const STREAM_PROBE_MATVEC_COMPANION: u32 = 4;
/// [`StreamProbeArgs::mode`]: the weights are copied by TensorLoadL2Scp, 1 KB
/// at a time with one copy in flight ahead of the arithmetic, into a ring of
/// buffers in the shire's L2 scratchpad, from which [`STREAM_PROBE_MATVEC`]'s
/// loop reads them.
pub const STREAM_PROBE_MATVEC_L2SCP: u32 = 5;
/// [`StreamProbeArgs::mode`]: TensorFMA16A32 with the input as matrix A (one
/// row of 32 f16 in the L1 scratchpad) and the weights as matrix B, loaded by
/// TensorLoadB 1 KB at a time, in the layout of
/// [`stream_probe_tensor_word_index`]; the hart waits for each FMA before
/// issuing the next load.
pub const STREAM_PROBE_TENSOR: u32 = 6;
/// [`StreamProbeArgs::mode`]: as [`STREAM_PROBE_TENSOR`], but the TensorLoadB
/// and TensorFMA16A32 pairs of up to 16 chunks are issued without waiting
/// for the preceding FMA. Whether the hardware accepts this is part of what
/// is measured: a wrong result or a nonzero tensor error status refutes it.
pub const STREAM_PROBE_TENSOR_PIPELINED: u32 = 7;
/// [`StreamProbeArgs::mode`]: as [`STREAM_PROBE_MATVEC`], with a PrefetchVA
/// (CSR 0x81F) to the L1 data cache of [`STREAM_PROBE_PREFETCH_L1_LINES`]
/// lines `lead_bytes` ahead issued before each block of four columns. The
/// first `lead_bytes` of the stream are prefetched before the first block;
/// no line beyond the stream is prefetched.
pub const STREAM_PROBE_MATVEC_PREFETCH_L1: u32 = 8;
/// [`StreamProbeArgs::mode`]: as [`STREAM_PROBE_MATVEC_PREFETCH_L1`], with
/// PrefetchVA to the shire's L2 cache of [`STREAM_PROBE_PREFETCH_LINES`] lines
/// issued before each 1 KB of the stream.
pub const STREAM_PROBE_MATVEC_PREFETCH_L2: u32 = 9;
/// [`StreamProbeArgs::mode`]: as [`STREAM_PROBE_MATVEC_PREFETCH_L2`], with
/// L3 as the destination of the prefetches.
pub const STREAM_PROBE_MATVEC_PREFETCH_L3: u32 = 10;
/// Number of stream probe modes.
pub const STREAM_PROBE_MODES: u32 = 11;

/// Lines of one PrefetchVA of [`STREAM_PROBE_MATVEC_PREFETCH_L1`]: the 128
/// bytes of one block of four columns. The L1 data cache of a hart may hold
/// as few as eight lines (two sets of four ways, with the L1 scratchpad
/// enabled), so its prefetches are short and close.
pub const STREAM_PROBE_PREFETCH_L1_LINES: u32 = 2;
/// Lines of one PrefetchVA of [`STREAM_PROBE_MATVEC_PREFETCH_L2`] and
/// [`STREAM_PROBE_MATVEC_PREFETCH_L3`]: 1 KB, the most that one operation
/// covers.
pub const STREAM_PROBE_PREFETCH_LINES: u32 = 16;

/// Bytes covered by one PrefetchVA in `mode`, or zero if the mode issues
/// none.
pub const fn stream_probe_prefetch_bytes(mode: u32) -> u32 {
    match mode {
        STREAM_PROBE_MATVEC_PREFETCH_L1 => STREAM_PROBE_PREFETCH_L1_LINES * 64,
        STREAM_PROBE_MATVEC_PREFETCH_L2 | STREAM_PROBE_MATVEC_PREFETCH_L3 => {
            STREAM_PROBE_PREFETCH_LINES * 64
        }
        _ => 0,
    }
}

/// [`StreamProbeArgs::placement`]: stream position `p` is Minion `p % 32` of
/// shire `p / 32`, filling one shire before the next.
pub const STREAM_PROBE_PACKED: u32 = 0;
/// [`StreamProbeArgs::placement`]: stream position `p` is Minion
/// `p / n_shires` of shire `p % n_shires`, taking one Minion of every shire
/// before a second of any.
pub const STREAM_PROBE_SPREAD: u32 = 1;

/// Granularity of [`StreamProbeArgs::cols`]: one TensorFMA16A32 chunk of
/// K = 32 columns, 1 KB of weights.
pub const STREAM_PROBE_COLUMNS: u32 = 32;
/// Largest [`StreamProbeArgs::lead_bytes`].
pub const STREAM_PROBE_MAX_LEAD_BYTES: u32 = 32768;
/// Bytes that must be readable after the weights of the last stream: the
/// largest overrun of any mode.
pub const STREAM_PROBE_PADDING_BYTES: u64 = STREAM_PROBE_MAX_LEAD_BYTES as u64 + 256;

/// Bytes of the record of one stream: four lines.
pub const STREAM_PROBE_RECORD_BYTES: u64 = 256;
/// Index, among the u64 words of a record, of the cycle counter read by the
/// hart of the stream before its first weight load.
pub const STREAM_PROBE_RECORD_START: usize = 0;
/// Index of the cycle counter read after the output line is written back.
pub const STREAM_PROBE_RECORD_END: usize = 1;
/// Index of the tensor error status (`tensor_error` CSR) read after the
/// stream; zero in modes that issue no tensor or prefetch instruction. A
/// PrefetchVA of memory that is not cacheable, or whose read would fault,
/// sets bit 7.
pub const STREAM_PROBE_RECORD_TENSOR_ERROR: usize = 2;
/// Index of the number of lines that the companion hart loaded
/// ([`STREAM_PROBE_MATVEC_COMPANION`]; second line of the record).
pub const STREAM_PROBE_RECORD_LINES_TOUCHED: usize = 8;
/// Index of the number of times the companion hart found itself
/// `lead_bytes` ahead and waited for the even hart.
pub const STREAM_PROBE_RECORD_WAITS: usize = 9;
/// Index of a flag, nonzero if the companion hart abandoned the stream after
/// observing no progress for about a second.
pub const STREAM_PROBE_RECORD_TIMED_OUT: usize = 10;
/// Index of the progress word that the even hart publishes to the companion
/// hart (third line of the record), `epoch << 32 | bytes consumed`. It is
/// shared through the L1 cache of the Minion and not written back.
pub const STREAM_PROBE_RECORD_PROGRESS: usize = 16;

/// Arguments of [`DECODE_OPERATOR_STREAM_PROBE`].
///
/// Each of `streams` harts reads one stream: the weights of one row group of
/// an f16 matrix of `cols` columns, `32 cols` bytes beginning at `weights +
/// 32 cols s` for stream `s`. In every mode but [`STREAM_PROBE_LOAD`] it
/// computes the 16 outputs of the group, `W x`, writes them to the line at
/// `output + 64 s` and writes the line back; the host checks them, so a
/// mode that loses or reorders data is detected.
///
/// # Placement
/// Stream position `p` is placed on a Minion by `placement`
/// ([`stream_probe_stream`]). With `harts = 1` stream `p` runs on the even
/// hart of position `p`; with `harts = 2` streams `2 p` and `2 p + 1` run on
/// its even and odd harts.
///
/// # Records
/// The hart of stream `s` writes cycle counts to the record at `record +
/// STREAM_PROBE_RECORD_BYTES s` (words `STREAM_PROBE_RECORD_*`) and writes
/// it back. Cycle counters of different shires are not known to be
/// synchronised, so durations are meaningful per stream; the aggregate rate
/// is best bounded by the total bytes over the longest duration.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamProbeArgs {
    /// [`DECODE_OPERATOR_STREAM_PROBE`].
    pub operator: u32,
    /// Participating shires.
    pub n_shires: u32,
    /// One of the `STREAM_PROBE_*` modes, below [`STREAM_PROBE_MODES`].
    pub mode: u32,
    /// [`STREAM_PROBE_PACKED`] or [`STREAM_PROBE_SPREAD`].
    pub placement: u32,
    /// Number of streams; nonzero, and at most `32 n_shires harts`.
    pub streams: u32,
    /// Streams per Minion: 1, or 2 in modes [`STREAM_PROBE_LOAD`],
    /// [`STREAM_PROBE_MATVEC`], [`STREAM_PROBE_MATVEC_PIPELINED`],
    /// [`STREAM_PROBE_MATVEC_TOUCH`] and the three prefetch modes.
    pub harts: u32,
    /// Columns of each stream; a nonzero multiple of [`STREAM_PROBE_COLUMNS`].
    pub cols: u32,
    /// Distance ahead, in bytes, of the loads of [`STREAM_PROBE_MATVEC_TOUCH`]
    /// and [`STREAM_PROBE_MATVEC_COMPANION`] and of the prefetches of the
    /// prefetch modes. In those modes it is nonzero, no greater than
    /// [`STREAM_PROBE_MAX_LEAD_BYTES`] and a multiple of 64, or in the
    /// prefetch modes of [`stream_probe_prefetch_bytes`]; it is ignored in
    /// the others.
    pub lead_bytes: u32,
    /// Device address of the weights of stream 0: the layout of
    /// [`f16_matrix_word_index`], or of [`stream_probe_tensor_word_index`] in
    /// the tensor modes, followed by [`STREAM_PROBE_PADDING_BYTES`] readable
    /// bytes.
    pub weights: u64,
    /// Device address of the input vector, `cols` f32.
    pub input: u64,
    /// Device address of the input vector rounded to f16, `cols` f16; read
    /// in the tensor modes only.
    pub input_f16: u64,
    /// Device address of the outputs, one line per stream.
    pub output: u64,
    /// Device address of the records, [`STREAM_PROBE_RECORD_BYTES`] per
    /// stream.
    pub record: u64,
    /// Launch epoch, nonzero and distinct from that of the previous launch;
    /// it marks the progress published to the companion hart.
    pub epoch: u32,
    /// Zero.
    pub reserved: u32,
}

// SAFETY: repr(C), eight u32, five u64 and two u32 fields, no padding.
unsafe impl DeviceArgs for StreamProbeArgs {}
const _: () = assert!(core::mem::size_of::<StreamProbeArgs>() == 80);

/// Stream of hart `odd` (the odd hart if `true`) of Minion `minion` of shire
/// `shire` in a [`DECODE_OPERATOR_STREAM_PROBE`] launch on `n_shires` shires
/// with `harts` streams per Minion; the caller compares it with
/// [`StreamProbeArgs::streams`]. With `harts = 1` the odd hart is given the
/// stream of its Minion, which it serves only as the companion of
/// [`STREAM_PROBE_MATVEC_COMPANION`].
pub const fn stream_probe_stream(
    shire: u32,
    minion: u32,
    odd: bool,
    placement: u32,
    n_shires: u32,
    harts: u32,
) -> u32 {
    let position = if placement == STREAM_PROBE_SPREAD {
        minion * n_shires + shire
    } else {
        shire * MINIONS_PER_SHIRE + minion
    };
    if harts == 2 {
        2 * position + odd as u32
    } else {
        position
    }
}

// ---------------------------------------------------------------------------
// Programs and barriers
// ---------------------------------------------------------------------------

/// Largest number of shires that a barrier serves: one collector Minion of
/// shire 0 per shire (see [`DECODE_OPERATOR_PROGRAM`]).
///
/// # Protocol
/// The device-wide barrier between the phases of a program, and that of
/// [`DECODE_OPERATOR_BARRIER_PROBE`], uses the synchronisation hardware of
/// the ET-SoC-1 rather than memory: the fast local barrier counters of each
/// shire (FLB, CSR 0x820) and the fast credit counters of each hart (FCC,
/// CSRs 0x821 and 0xCC0), to which any hart adds credits by writing the
/// CREDINC ESRs of the receiving shire. Only thread 0 of each Minion takes
/// part, the same worker set as the operators.
///
/// At each barrier every worker executes a fence and joins FLB
/// [`BARRIER_FLB_SHIRE`] of its shire with 32 participants; the last to
/// join, for shire `s`, sends one credit to FCC [`BARRIER_FCC_COLLECT`] of
/// Minion `s` of shire 0, the collector of shire `s`. Each collector
/// (Minion `m < n_shires` of shire 0) waits for that credit, joins FLB
/// [`BARRIER_FLB_COLLECTORS`] of shire 0 with `n_shires` participants, and
/// the last collector to join sends one credit to FCC
/// [`BARRIER_FCC_COLLECT`] of every collector. Each collector then waits
/// for that credit and sends one credit to FCC [`BARRIER_FCC_RELEASE`] of
/// every worker of its shire. Every worker, collectors included, waits for
/// that credit and executes a fence. The operators themselves write back
/// their outputs and invalidate their inputs, so that the data of one phase
/// is visible to the next.
///
/// A worker waits by polling FCCNB rather than blocking on the FCC CSR, so
/// that a worker that waits more than about 2^31 cycles abandons the launch,
/// which then fails. The firmware zeroes every FLB counter and empties every
/// credit counter before each launch, so that no state survives a failed
/// one.
pub const BARRIER_MAX_SHIRES: u32 = 32;
/// FLB counter at which the workers of a shire arrive.
pub const BARRIER_FLB_SHIRE: u32 = 0;
/// FLB counter of shire 0 at which the collectors arrive.
pub const BARRIER_FLB_COLLECTORS: u32 = 1;
/// Credit counter that carries arrivals to the collectors and the
/// collectors' own release.
pub const BARRIER_FCC_COLLECT: u32 = 1;
/// Credit counter that releases the workers.
pub const BARRIER_FCC_RELEASE: u32 = 0;

// One collector Minion of shire 0 per shire; 32 FLB counters per shire, whose
// eight-bit match field holds the participants less one; two credit counters
// per hart.
const _: () = assert!(BARRIER_MAX_SHIRES <= MINIONS_PER_SHIRE);
const _: () = assert!(MINIONS_PER_SHIRE <= 256);
const _: () = assert!(BARRIER_FLB_SHIRE < 32 && BARRIER_FLB_COLLECTORS < 32);
const _: () = assert!(BARRIER_FLB_SHIRE != BARRIER_FLB_COLLECTORS);
const _: () = assert!(BARRIER_FCC_COLLECT < 2 && BARRIER_FCC_RELEASE < 2);
const _: () = assert!(BARRIER_FCC_COLLECT != BARRIER_FCC_RELEASE);

/// Arguments of [`DECODE_OPERATOR_BARRIER_PROBE`].
///
/// Every worker passes `barriers + 1` barriers, numbered from 1: the first
/// aligns the workers and the others are timed. Before barrier `k` it writes
/// [`barrier_probe_value`]`(epoch, k)` to every word of its exchange
/// line `k % 2` ([`barrier_probe_exchange_offset`]) and writes the line
/// back; after the barrier it invalidates and reads line `k % 2` of its
/// partner ([`barrier_probe_partner`]), a worker of another shire when there
/// is one, and counts the words that differ. Double buffering ensures that a
/// partner does not overwrite a line before it has been read: a worker
/// writes line `k % 2` again only after barrier `k + 1`, which its readers
/// reach only after reading.
///
/// Each worker writes its record ([`BARRIER_PROBE_RECORD_BYTES`] at `record
/// + 64 index`) and writes it back.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BarrierProbeArgs {
    /// [`DECODE_OPERATOR_BARRIER_PROBE`].
    pub operator: u32,
    /// Participating shires; at most [`BARRIER_MAX_SHIRES`].
    pub n_shires: u32,
    /// Timed barriers; nonzero and less than [`PROGRAM_MAX_PHASES`].
    pub barriers: u32,
    /// Launch epoch; nonzero and distinct from that of the previous launch,
    /// so that values exchanged by an earlier launch are not mistaken for
    /// those of this one.
    pub epoch: u32,
    /// Device address of the records, [`BARRIER_PROBE_RECORD_BYTES`] per
    /// worker.
    pub record: u64,
    /// Device address of the exchange lines,
    /// [`BARRIER_PROBE_EXCHANGE_BYTES`] per worker; zero for none, in which
    /// case the probe times the barriers alone.
    pub exchange: u64,
}

// SAFETY: repr(C), four u32 and two u64 fields, no padding.
unsafe impl DeviceArgs for BarrierProbeArgs {}
const _: () = assert!(core::mem::size_of::<BarrierProbeArgs>() == 32);

/// Bytes of the record of one worker of [`DECODE_OPERATOR_BARRIER_PROBE`].
pub const BARRIER_PROBE_RECORD_BYTES: u64 = 64;
/// Index, among the u64 words of a record, of the cycle counter read after
/// barrier 1: the start of the timed barriers.
pub const BARRIER_PROBE_RECORD_START: usize = 0;
/// Index of the cycle counter read after barrier `barriers + 1`.
pub const BARRIER_PROBE_RECORD_END: usize = 1;
/// Index of the number of exchanged words that differed from the expected
/// value.
pub const BARRIER_PROBE_RECORD_MISMATCHES: usize = 2;
/// Index of the worker's status as an i64: zero, or the negative status of
/// a barrier that timed out.
pub const BARRIER_PROBE_RECORD_STATUS: usize = 3;
/// Index of the number of barriers the worker passed.
pub const BARRIER_PROBE_RECORD_PASSED: usize = 4;
/// Bytes of the exchange lines of one worker: two lines.
pub const BARRIER_PROBE_EXCHANGE_BYTES: u64 = 128;

/// Value that every worker writes to its exchange line before barrier
/// `barrier` of [`DECODE_OPERATOR_BARRIER_PROBE`]: `epoch` in the high half
/// and `barrier` in the low half.
pub const fn barrier_probe_value(epoch: u32, barrier: u32) -> u64 {
    (epoch as u64) << 32 | barrier as u64
}

/// Byte offset, within the exchange region, of line `barrier % 2` of worker
/// `index`.
pub const fn barrier_probe_exchange_offset(index: u32, barrier: u32) -> u64 {
    index as u64 * BARRIER_PROBE_EXCHANGE_BYTES + (barrier as u64 % 2) * 64
}

/// Worker whose exchange line worker `32 shire + minion` reads after barrier
/// `barrier` of a launch on `n_shires` shires: on another shire when
/// `n_shires > 1`, otherwise another Minion of the same shire. For each
/// barrier the map is a permutation of the workers without fixed points.
pub const fn barrier_probe_partner(shire: u32, minion: u32, n_shires: u32, barrier: u32) -> u32 {
    if n_shires > 1 {
        let partner_shire = (shire + 1 + barrier % (n_shires - 1)) % n_shires;
        let partner_minion = (minion + barrier) % MINIONS_PER_SHIRE;
        partner_shire * MINIONS_PER_SHIRE + partner_minion
    } else {
        (minion + 1 + barrier % (MINIONS_PER_SHIRE - 1)) % MINIONS_PER_SHIRE
    }
}

/// Word that marks an element of an exchanged vector as not yet written. As an
/// f32 it is a NaN with every bit set, which no arithmetic instruction returns:
/// these return the canonical NaN, `0x7FC0_0000`.
pub const EXCHANGE_ABSENT: u32 = u32::MAX;
/// Message buffers of each direction, used in rotation: exchange `k` occupies
/// buffer `k % EXCHANGE_SLOTS` (see [`ExchangeSumArgs`]).
pub const EXCHANGE_SLOTS: u32 = 4;

/// Arguments of [`DECODE_OPERATOR_EXCHANGE_SUM`]:
///
/// ```text
/// output[i] = partial[i] + incoming[i]
/// ```
///
/// where `incoming` is the `partial` of the other card. Since the addition
/// commutes, both cards obtain the same bits.
///
/// # Protocol
///
/// The host reads `partial` of each card by DMA, repeatedly, until it holds no
/// word equal to [`EXCHANGE_ABSENT`], and then writes it to `incoming` of the
/// other card. A worker polls each of its lines of `incoming` in memory until
/// it, too, holds no such word. Neither direction has a flag: the data show
/// for themselves that they are complete, whatever the order in which a DMA
/// transfers them, and an exchange takes one transfer from each card and one
/// to it. The preceding operator writes `partial` in place.
///
/// Every message buffer must therefore be absent in full before it is used
/// again. During exchange `k` the workers reset
///
/// - `incoming`, each line after its use. The other card writes the buffer
///   again in exchange `k + EXCHANGE_SLOTS`, which follows its receipt of
///   message `k + 1` of this card, and so the end of this operator here.
/// - `spent`, the `partial` of exchange `k - 2`. The host has read it, since
///   message `k - 1` of the other card, already consumed, followed the receipt
///   of message `k - 2` there. The host polls the buffer again for exchange
///   `k + 2`, after it has received message `k + 1`, which this card writes
///   after the end of exchange `k`.
///
/// Line `l` of the sum, and line `l` of `spent`, is assigned to Minion
/// `(l / n_shires) % 32` of shire `l % n_shires`. A worker abandons the
/// launch if a line does not arrive within half of the limit of a barrier, so
/// that the barrier after the operator does not expire first.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExchangeSumArgs {
    /// [`DECODE_OPERATOR_EXCHANGE_SUM`].
    pub operator: u32,
    /// Participating shires.
    pub n_shires: u32,
    /// Device address of the vector of this card, `length` f32, which the host
    /// sends to the other card.
    pub partial: u64,
    /// Device address at which the host writes the vector of the other card,
    /// `length` f32.
    pub incoming: u64,
    /// Device address of the sum, `length` f32; disjoint from the messages.
    pub output: u64,
    /// Device address of the vector sent two exchanges earlier, reset to
    /// [`EXCHANGE_ABSENT`]; zero for none.
    pub spent: u64,
    /// Elements of the sum; a nonzero multiple of [`DECODE_BLOCK`].
    pub length: u32,
    /// Elements of `spent`; a multiple of [`DECODE_BLOCK`], zero only if
    /// `spent` is zero.
    pub spent_length: u32,
}

// SAFETY: repr(C), two u32, four u64 and two u32 fields, no padding.
unsafe impl DeviceArgs for ExchangeSumArgs {}
const _: () = assert!(core::mem::size_of::<ExchangeSumArgs>() == 48);

/// Arguments of [`DECODE_OPERATOR_PROGRAM`]: the header of a program, a
/// sequence of `phases` operators run in one launch.
///
/// # Table
/// The launch arguments are this header followed, at byte offset
/// [`PROGRAM_TABLE_OFFSET`], by `phases` slots of [`PROGRAM_PHASE_BYTES`],
/// each holding the argument struct of one operator at its start. Phase `p`
/// is the operator whose arguments begin at `PROGRAM_TABLE_OFFSET +
/// PROGRAM_PHASE_BYTES p`; its code must satisfy [`program_phase_allowed`]
/// and its `n_shires` must equal the program's.
///
/// # Execution
/// Every worker runs the phases in order, passing a device-wide barrier
/// ([`BARRIER_MAX_SHIRES`]) between consecutive phases, so that each phase
/// begins once every worker has finished the one before; when `record` or
/// `phase_record` is nonzero a barrier also follows the last phase. A phase that fails on a
/// worker ends that worker's execution of phases, but the worker still
/// passes the remaining barriers, so that the others complete; the launch
/// then fails with the status of the first failure. A barrier that times
/// out fails the launch at once.
///
/// Split phases may share a workspace, as the barrier between them orders
/// their use of it, provided each has an epoch distinct from that of every
/// earlier use of the workspace, in this launch or a previous one.
///
/// # Record
/// When `record` is nonzero, worker 0 adds, for each phase, one to the
/// phase count and the cycles from the start of the phase to its exit from
/// the barrier that follows to the cycle total of the phase's operator
/// ([`program_record_offset`]), and writes the record back. When
/// `phase_record` is nonzero, worker 0 adds the same count and cycles to
/// the entry of the phase's index ([`program_phase_record_offset`]), so that
/// phases of one operator but different arguments (the matrix-vector
/// products of different shapes) are distinguished, and writes back the
/// `program_phase_record_bytes(phases)` bytes of that record. Both records
/// accumulate over launches until the host clears them.
///
/// # Joined products
/// The barrier after a matrix-vector product, routed or not, with
/// [`MATVEC_JOINS_NEXT`] in its [`MatvecArgs::links`] is omitted: a worker that
/// has completed its items of the product begins those of the next. The host
/// assigns the first item of each to the worker after that of the last item of
/// the preceding one, so that workers without an item of one product serve the
/// next, and gives them disjoint workspaces. The cycles recorded for a joined
/// product are those of the items of worker 0; the last product of the group
/// accounts for the remainder up to the barrier.
///
/// None of the joined products may read or write what another writes, with one
/// exception: the addend of a product may be the output of the product
/// immediately before it. The latter then has [`MATVEC_RAISES_LINE_FLAGS`] and
/// the former [`MATVEC_AWAITS_LINE_FLAGS`], with the same epoch and line flags,
/// so that each line of the addend is read once it is final. A worker completes
/// its items of a product before it begins the next, and the items of a product
/// that raises flags await only partial sums of that product, so that no wait
/// is circular.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramArgs {
    /// [`DECODE_OPERATOR_PROGRAM`].
    pub operator: u32,
    /// Participating shires; at most [`BARRIER_MAX_SHIRES`].
    pub n_shires: u32,
    /// Phases; nonzero and at most [`PROGRAM_MAX_PHASES`].
    pub phases: u32,
    /// Reserved; zero.
    pub reserved: u32,
    /// Device address of the record, [`PROGRAM_RECORD_BYTES`] bytes; zero
    /// for none.
    pub record: u64,
    /// Device address of the phase record,
    /// [`program_phase_record_bytes`]`(phases)` bytes, 64-byte aligned;
    /// zero for none.
    pub phase_record: u64,
}

// SAFETY: repr(C), four u32 and two u64 fields, no padding.
unsafe impl DeviceArgs for ProgramArgs {}
const _: () = assert!(core::mem::size_of::<ProgramArgs>() == 32);

/// Byte offset of the phase table within the arguments of a program.
pub const PROGRAM_TABLE_OFFSET: usize = 64;
/// Bytes of one slot of the phase table: room for the largest phase
/// argument struct.
pub const PROGRAM_PHASE_BYTES: usize = 128;
/// Largest number of phases in a program.
pub const PROGRAM_MAX_PHASES: u32 = 2048;
/// Bytes of the record of a program: a phase count and a cycle total (two
/// u64) for each operator code, rounded up to whole lines.
pub const PROGRAM_RECORD_BYTES: u64 = (DECODE_OPERATORS as u64 * 16).div_ceil(64) * 64;
/// Bytes of the phase record of a program of `phases` phases: a phase count
/// and a cycle total (two u64) for each phase index, rounded up to whole
/// lines.
pub const fn program_phase_record_bytes(phases: u32) -> u64 {
    (phases as u64 * 16).div_ceil(64) * 64
}

const _: () = assert!(core::mem::size_of::<ConvertF16Args>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<MatvecArgs>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<RmsNormArgs>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<RopeAppendArgs>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<SwigluArgs>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<DecodeAttentionArgs>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<EvictArgs>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<ShortConvolutionArgs>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<DeltaRuleArgs>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<GateArgs>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<RouteArgs>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<RoutedMatvecArgs>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<ScaledSwigluArgs>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<StreamNormArgs>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<ScaledSiluArgs>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<StreamSumArgs>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<NgramGateArgs>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<NgramInjectArgs>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<IndexAppendArgs>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<BlockScoresArgs>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<BlockSelectArgs>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<MatmulArgs>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<RoutedMatmulArgs>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<AttentionBatchArgs>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<ExchangeSumArgs>() <= PROGRAM_PHASE_BYTES);
const _: () = assert!(core::mem::size_of::<ProgramArgs>() <= PROGRAM_TABLE_OFFSET);

/// Bytes of the arguments of a program of `phases` phases.
pub const fn program_args_bytes(phases: u32) -> usize {
    PROGRAM_TABLE_OFFSET + phases as usize * PROGRAM_PHASE_BYTES
}

/// Whether operator `operator` may be a phase of a program: the operators
/// of a decoding step and the eviction, but not the diagnostics that
/// coordinate harts of their own (the stream and barrier probes) or a
/// program.
pub const fn program_phase_allowed(operator: u32) -> bool {
    matches!(
        operator,
        DECODE_OPERATOR_CONVERT_F16
            | DECODE_OPERATOR_MATVEC_F16
            | DECODE_OPERATOR_MATVEC_Q8_0
            | DECODE_OPERATOR_MATVEC_Q4_K
            | DECODE_OPERATOR_MATVEC_Q6_K
            | DECODE_OPERATOR_RMS_NORM
            | DECODE_OPERATOR_ROPE_APPEND
            | DECODE_OPERATOR_SWIGLU
            | DECODE_OPERATOR_ATTENTION
            | DECODE_OPERATOR_EVICT
            | DECODE_OPERATOR_SHORT_CONVOLUTION
            | DECODE_OPERATOR_DELTA_RULE
            | DECODE_OPERATOR_GATE
            | DECODE_OPERATOR_ROUTE
            | DECODE_OPERATOR_ROUTED_MATVEC
            | DECODE_OPERATOR_SCALED_SWIGLU
            | DECODE_OPERATOR_STREAM_NORM
            | DECODE_OPERATOR_SCALED_SILU
            | DECODE_OPERATOR_STREAM_SUM
            | DECODE_OPERATOR_NGRAM_GATE
            | DECODE_OPERATOR_NGRAM_INJECT
            | DECODE_OPERATOR_INDEX_APPEND
            | DECODE_OPERATOR_BLOCK_SCORES
            | DECODE_OPERATOR_BLOCK_SELECT
            | DECODE_OPERATOR_MATMUL
            | DECODE_OPERATOR_ROUTED_MATMUL
            | DECODE_OPERATOR_ATTENTION_BATCH
            | DECODE_OPERATOR_EXCHANGE_SUM
    )
}

/// Whether a phase of operator `operator` may be joined to its neighbour
/// without a barrier (see [`ProgramArgs`]): the matrix-vector products, which
/// hold no barrier of their own.
pub const fn program_phase_joinable(operator: u32) -> bool {
    matches!(
        operator,
        DECODE_OPERATOR_MATVEC_F16
            | DECODE_OPERATOR_MATVEC_Q8_0
            | DECODE_OPERATOR_MATVEC_Q4_K
            | DECODE_OPERATOR_MATVEC_Q6_K
            | DECODE_OPERATOR_ROUTED_MATVEC
    )
}

/// Byte offset, within the record of a program, of the phase count of
/// operator `operator`; its cycle total is the u64 that follows.
pub const fn program_record_offset(operator: u32) -> u64 {
    operator as u64 * 16
}

/// Byte offset, within the phase record of a program, of the phase count
/// of phase `phase`; its cycle total follows at `+ 8`.
pub const fn program_phase_record_offset(phase: u32) -> u64 {
    phase as u64 * 16
}

// ---------------------------------------------------------------------------
// Layouts
// ---------------------------------------------------------------------------

/// Byte offset, within the ring of [`ShortConvolutionArgs`] or of
/// [`NgramInjectArgs`], of the row that holds the elements of the token at
/// `position`, for `ring_rows` rows of `stride` f32.
pub const fn convolution_ring_row_offset(position: u32, ring_rows: u32, stride: u32) -> u64 {
    (position % ring_rows) as u64 * stride as u64 * 4
}

/// Index of the f32 that holds element `(row, column)` of the state matrix
/// of value head `value_head` in the state of [`DeltaRuleArgs`]. The rows
/// are taken in groups of 16; the 16 elements of one column of a group are
/// contiguous and form one line, and the columns of a group follow one
/// another, so that a pass over a group yields one element of 16 rows in the
/// lanes of two PS registers and needs no reduction across lanes.
pub const fn delta_rule_state_index(
    value_head: u32,
    row: u32,
    column: u32,
    head_length: u32,
) -> u64 {
    let block = DECODE_BLOCK as u64;
    let length = head_length as u64;
    let group = value_head as u64 * (length / block) + row as u64 / block;
    (group * length + column as u64) * block + row as u64 % block
}

/// Bytes of the state of [`DeltaRuleArgs`]: `value_heads` matrices of
/// `head_length x head_length` f32. Saturates at `u64::MAX`.
pub const fn delta_rule_state_bytes(value_heads: u32, head_length: u32) -> u64 {
    (head_length as u64 * head_length as u64)
        .saturating_mul(value_heads as u64)
        .saturating_mul(4)
}

/// Byte offset, within the record of one token in the ring of
/// [`DeltaRuleArgs::records`], of the unnormalised keys: `key_heads` vectors of
/// `head_length` f32. The record begins with the update vectors `d / |k|` of
/// the value heads, `value_heads` vectors of as many f32.
pub const fn delta_rule_record_key_offset(value_heads: u32, head_length: u32) -> u64 {
    value_heads as u64 * head_length as u64 * 4
}

/// Byte offset, within the record of one token, of the decays: one line for
/// each value head, which holds the decay in every element.
pub const fn delta_rule_record_decay_offset(
    key_heads: u32,
    value_heads: u32,
    head_length: u32,
) -> u64 {
    (value_heads as u64 + key_heads as u64) * head_length as u64 * 4
}

/// Bytes of the record of the update of one token in
/// [`DeltaRuleArgs::records`], a whole number of lines. Saturates at
/// `u64::MAX`.
pub const fn delta_rule_record_bytes(key_heads: u32, value_heads: u32, head_length: u32) -> u64 {
    (value_heads as u64 + key_heads as u64)
        .saturating_mul(head_length as u64 * 4)
        .saturating_add(value_heads as u64 * 64)
}

/// Bytes of the workspace of [`DeltaRuleArgs`] on `n_shires` shires: one unit
/// of the state for each worker.
pub const fn delta_rule_workspace_bytes(n_shires: u32, head_length: u32) -> u64 {
    n_shires as u64 * MINIONS_PER_SHIRE as u64 * head_length as u64 * 64
}

/// Residue and modulus, in lines, of the distance between consecutive row
/// groups of a packed matrix (see [`row_group_stride`]). The variable
/// `ET_LLM_ROW_SPREAD` of the build, which must be the same for the host and
/// the kernel, selects another rule for measurements.
const ROW_GROUP_STRIDE_LINES: (u64, u64) = match option_env!("ET_LLM_ROW_SPREAD") {
    None => (1, 2),
    Some(rule) => match rule.as_bytes() {
        b"none" => (0, 1),
        b"line" => (1, 2),
        b"bank" => (16, 32),
        b"both" => (17, 32),
        _ => panic!("ET_LLM_ROW_SPREAD must be none, line, bank or both"),
    },
};

/// Bytes from one row group of a packed matrix to the next, for row groups of
/// `bytes` bytes: the least odd number of lines that is no smaller than
/// `bytes`. Address bits 6 to 9 select the DRAM channel and bits 10 to 12 the
/// bank, so that of any 128 consecutive row groups no two begin in the same
/// bank of the same channel; at multiples of 8 KB all of them would. The
/// padding, at most one line beyond the last one in use, is never read.
/// Saturates at the greatest multiple of 64.
///
/// Padding to 17 lines modulo 32, which also changes the bank from each row
/// group to the next, needed 0.4 % fewer cycles per token of Qwen 4 on the
/// ET-SoC-1, but 7.6 % more memory for the weights in place of 0.6 %.
pub const fn row_group_stride(bytes: u64) -> u64 {
    let (residue, modulus) = ROW_GROUP_STRIDE_LINES;
    let lines = bytes.div_ceil(64);
    let padding = (residue + modulus - lines % modulus) % modulus;
    match (lines + padding).checked_mul(64) {
        Some(stride) => stride,
        None => u64::MAX - 63,
    }
}

/// Bytes of a packed matrix of `rows` rows whose row groups have `bytes` bytes
/// without padding; `u64::MAX` if the count overflows.
const fn packed_matrix_bytes(rows: u32, bytes: u64) -> u64 {
    (rows.div_ceil(DECODE_BLOCK) as u64).saturating_mul(row_group_stride(bytes))
}

/// Index of the 32-bit word, and the half within it (`false` for the low
/// half), that holds element `(row, column)` of an f16 matrix of `cols`
/// columns in the layout of [`MatvecArgs`].
pub const fn f16_matrix_word_index(row: u32, column: u32, cols: u32) -> (u64, bool) {
    let block = DECODE_BLOCK as u64;
    let group = row as u64 / block;
    let within = row as u64 % block;
    let half = block / 2;
    let word = group * (f16_row_group_stride(cols) / 4) + column as u64 * half + within % half;
    (word, within >= half)
}

/// Bytes from one row group of an f16 matrix of `cols` columns to the next
/// ([`row_group_stride`]).
pub const fn f16_row_group_stride(cols: u32) -> u64 {
    row_group_stride(cols as u64 * DECODE_BLOCK as u64 * 2)
}

/// Bytes of a packed `rows x cols` f16 matrix; `u64::MAX` if the count
/// overflows.
pub const fn f16_matrix_bytes(rows: u32, cols: u32) -> u64 {
    packed_matrix_bytes(rows, cols as u64 * DECODE_BLOCK as u64 * 2)
}

/// Elements of a Q8_0 block, and the granularity of the columns of a Q8_0
/// matrix and of its column splits.
pub const Q8_0_BLOCK_COLUMNS: u32 = 32;
/// Bytes of a GGUF Q8_0 block: an f16 scale and [`Q8_0_BLOCK_COLUMNS`]
/// signed bytes.
pub const Q8_0_BLOCK_BYTES: u32 = 2 + Q8_0_BLOCK_COLUMNS;
/// Bytes of the weights of one row group over one column block of a Q8_0
/// matrix: the GGUF blocks of its 16 rows.
pub const Q8_0_GROUP_BLOCK_BYTES: u32 = DECODE_BLOCK * Q8_0_BLOCK_BYTES;
/// Base-2 logarithm of the factor by which the device layout multiplies
/// every Q8_0 scale, so that no scale is an f16 subnormal; scales whose
/// product would exceed the f16 range (about 64 and above) are not
/// representable.
pub const Q8_0_SCALE_EXPONENT_BIAS: u32 = 10;

/// Bytes of a `rows x cols` Q8_0 tensor in GGUF; `cols` must be a multiple of
/// [`Q8_0_BLOCK_COLUMNS`]. `u64::MAX` if the count overflows.
pub const fn q8_0_tensor_bytes(rows: u32, cols: u32) -> u64 {
    (rows as u64 * (cols / Q8_0_BLOCK_COLUMNS) as u64).saturating_mul(Q8_0_BLOCK_BYTES as u64)
}

/// Bytes from one row group of a Q8_0 matrix of `cols` columns to the next
/// ([`row_group_stride`]).
pub const fn q8_0_row_group_stride(cols: u32) -> u64 {
    row_group_stride((cols / Q8_0_BLOCK_COLUMNS) as u64 * Q8_0_GROUP_BLOCK_BYTES as u64)
}

/// Bytes of a `rows x cols` Q8_0 matrix in the device layout, the padding of its
/// row groups included; `cols` must be a multiple of
/// [`Q8_0_BLOCK_COLUMNS`]. `u64::MAX` if the count overflows.
pub const fn q8_0_matrix_bytes(rows: u32, cols: u32) -> u64 {
    packed_matrix_bytes(
        rows,
        (cols / Q8_0_BLOCK_COLUMNS) as u64 * Q8_0_GROUP_BLOCK_BYTES as u64,
    )
}

/// Byte offset of the device block of row group `row / 16` and column block
/// `block` of a Q8_0 matrix of `cols` columns.
const fn q8_0_group_block_offset(row: u32, block: u32, cols: u32) -> u64 {
    (row / DECODE_BLOCK) as u64 * q8_0_row_group_stride(cols)
        + block as u64 * Q8_0_GROUP_BLOCK_BYTES as u64
}

/// Byte offset, in the device layout of a Q8_0 matrix of `cols` columns, of
/// the biased f16 scale of row `row` over column block `block` (columns
/// `32 block .. 32 block + 32`).
pub const fn q8_0_scale_byte_offset(row: u32, block: u32, cols: u32) -> u64 {
    let lane = row % DECODE_BLOCK;
    let half = DECODE_BLOCK / 2;
    q8_0_group_block_offset(row, block, cols) + (lane % half) as u64 * 4 + (lane / half) as u64 * 2
}

/// Byte offset, in the device layout of a Q8_0 matrix of `cols` columns, of
/// the quantised value of element `(row, column)`.
pub const fn q8_0_quant_byte_offset(row: u32, column: u32, cols: u32) -> u64 {
    let lane = row % DECODE_BLOCK;
    let half = DECODE_BLOCK / 2;
    let within = column % Q8_0_BLOCK_COLUMNS;
    q8_0_group_block_offset(row, column / Q8_0_BLOCK_COLUMNS, cols)
        + 32
        + (within / 4) as u64 * 64
        + (lane / half) as u64 * 32
        + (lane % half) as u64 * 4
        + (within % 4) as u64
}

/// Byte offset, within a 64-byte entry of a quantised layout, of the word
/// of row `row`: rows `16 g .. 16 g + 8` in the first 32 bytes, rows `16 g
/// + 8 .. 16 g + 16` in the second.
const fn row_word_offset(row: u32) -> u64 {
    let lane = row % DECODE_BLOCK;
    let half = DECODE_BLOCK / 2;
    (lane / half) as u64 * 32 + (lane % half) as u64 * 4
}

/// Elements of a Q4_K super-block, and the granularity of the columns of a
/// Q4_K matrix and of its column splits.
pub const Q4_K_BLOCK_COLUMNS: u32 = 256;
/// Bytes of a GGUF Q4_K super-block: f16 `d` and `dmin`, 12 bytes of packed
/// 6-bit scales and minima, and 128 bytes of 4-bit values.
pub const Q4_K_BLOCK_BYTES: u32 = 4 + 12 + Q4_K_BLOCK_COLUMNS / 2;
/// Bytes of the weights of one row group over one super-block of a Q4_K
/// matrix: the GGUF super-blocks of its 16 rows.
pub const Q4_K_GROUP_BLOCK_BYTES: u32 = DECODE_BLOCK * Q4_K_BLOCK_BYTES;
/// Bytes of one chunk (64 columns) of a row group's super-block in the Q4_K
/// device layout: eight entries of quantised values and one of chunk words.
pub const Q4_K_CHUNK_BYTES: u32 = Q4_K_GROUP_BLOCK_BYTES / 4;
/// Base-2 logarithm of the factor by which the device layout multiplies
/// the Q4_K factors `d` and `-dmin`, so that neither is an f16 subnormal;
/// factors whose product would exceed the f16 range are not representable.
pub const Q4_K_FACTOR_EXPONENT_BIAS: u32 = 10;

/// Bytes of a `rows x cols` Q4_K tensor in GGUF; `cols` must be a multiple of
/// [`Q4_K_BLOCK_COLUMNS`]. `u64::MAX` if the count overflows.
pub const fn q4_k_tensor_bytes(rows: u32, cols: u32) -> u64 {
    (rows as u64 * (cols / Q4_K_BLOCK_COLUMNS) as u64).saturating_mul(Q4_K_BLOCK_BYTES as u64)
}

/// Bytes from one row group of a Q4_K matrix of `cols` columns to the next
/// ([`row_group_stride`]).
pub const fn q4_k_row_group_stride(cols: u32) -> u64 {
    row_group_stride((cols / Q4_K_BLOCK_COLUMNS) as u64 * Q4_K_GROUP_BLOCK_BYTES as u64)
}

/// Bytes of a `rows x cols` Q4_K matrix in the device layout, the padding of its
/// row groups included; `cols` must be a multiple of
/// [`Q4_K_BLOCK_COLUMNS`]. `u64::MAX` if the count overflows.
pub const fn q4_k_matrix_bytes(rows: u32, cols: u32) -> u64 {
    packed_matrix_bytes(
        rows,
        (cols / Q4_K_BLOCK_COLUMNS) as u64 * Q4_K_GROUP_BLOCK_BYTES as u64,
    )
}

/// Byte offset of the device super-block of row group `row / 16` and
/// super-block `block` of a Q4_K matrix of `cols` columns.
const fn q4_k_group_block_offset(row: u32, block: u32, cols: u32) -> u64 {
    (row / DECODE_BLOCK) as u64 * q4_k_row_group_stride(cols)
        + block as u64 * Q4_K_GROUP_BLOCK_BYTES as u64
}

/// Byte offset, in the device layout of a Q4_K matrix of `cols` columns, of
/// byte `quant_byte` (below 128) of the 4-bit values `qs` of the GGUF
/// super-block of row `row` over super-block `block`, which the layout
/// holds as stored.
pub const fn q4_k_quant_byte_offset(row: u32, block: u32, quant_byte: u32, cols: u32) -> u64 {
    let chunk = quant_byte / 32;
    let within = quant_byte % 32;
    q4_k_group_block_offset(row, block, cols)
        + (chunk * Q4_K_CHUNK_BYTES) as u64
        + (within / 4) as u64 * 64
        + row_word_offset(row)
        + (within % 4) as u64
}

/// Byte offset, in the device layout of a Q4_K matrix of `cols` columns, of
/// the chunk word of row `row` for chunk `chunk` (below 4) of super-block
/// `block` (see the module documentation).
pub const fn q4_k_chunk_word_offset(row: u32, block: u32, chunk: u32, cols: u32) -> u64 {
    q4_k_group_block_offset(row, block, cols)
        + (chunk * Q4_K_CHUNK_BYTES) as u64
        + 8 * 64
        + row_word_offset(row)
}

/// Elements of a Q6_K super-block, and the granularity of the columns of a
/// Q6_K matrix and of its column splits.
pub const Q6_K_BLOCK_COLUMNS: u32 = 256;
/// Bytes of a GGUF Q6_K super-block: 128 bytes of low four bits, 64 bytes
/// of high two bits, 16 signed byte scales and an f16 factor `d`.
pub const Q6_K_BLOCK_BYTES: u32 = Q6_K_BLOCK_COLUMNS / 2 + Q6_K_BLOCK_COLUMNS / 4 + 16 + 2;
/// Bytes of the weights of one row group over one super-block of a Q6_K
/// matrix: the GGUF super-blocks of its 16 rows.
pub const Q6_K_GROUP_BLOCK_BYTES: u32 = DECODE_BLOCK * Q6_K_BLOCK_BYTES;
/// Bytes of one quarter (64 columns) of a row group's super-block in the
/// Q6_K device layout: one entry of scale words and twelve of quantised
/// words.
pub const Q6_K_QUARTER_BYTES: u32 = 13 * 64;
/// Base-2 logarithm of the factor by which the device layout multiplies
/// the Q6_K factor `d`, so that it is not an f16 subnormal; factors whose
/// product would exceed the f16 range are not representable.
pub const Q6_K_FACTOR_EXPONENT_BIAS: u32 = 10;

/// Bytes of a `rows x cols` Q6_K tensor in GGUF; `cols` must be a multiple of
/// [`Q6_K_BLOCK_COLUMNS`]. `u64::MAX` if the count overflows.
pub const fn q6_k_tensor_bytes(rows: u32, cols: u32) -> u64 {
    (rows as u64 * (cols / Q6_K_BLOCK_COLUMNS) as u64).saturating_mul(Q6_K_BLOCK_BYTES as u64)
}

/// Bytes from one row group of a Q6_K matrix of `cols` columns to the next
/// ([`row_group_stride`]).
pub const fn q6_k_row_group_stride(cols: u32) -> u64 {
    row_group_stride((cols / Q6_K_BLOCK_COLUMNS) as u64 * Q6_K_GROUP_BLOCK_BYTES as u64)
}

/// Bytes of a `rows x cols` Q6_K matrix in the device layout, the padding of its
/// row groups included; `cols` must be a multiple of
/// [`Q6_K_BLOCK_COLUMNS`]. `u64::MAX` if the count overflows.
pub const fn q6_k_matrix_bytes(rows: u32, cols: u32) -> u64 {
    packed_matrix_bytes(
        rows,
        (cols / Q6_K_BLOCK_COLUMNS) as u64 * Q6_K_GROUP_BLOCK_BYTES as u64,
    )
}

/// Byte offset of the device super-block of row group `row / 16` and
/// super-block `block` of a Q6_K matrix of `cols` columns.
const fn q6_k_group_block_offset(row: u32, block: u32, cols: u32) -> u64 {
    (row / DECODE_BLOCK) as u64 * q6_k_row_group_stride(cols)
        + block as u64 * Q6_K_GROUP_BLOCK_BYTES as u64
}

/// Byte offset, in the device layout of a Q6_K matrix of `cols` columns, of
/// the signed scale of row `row` for scale group `group` (below 16; columns
/// `256 block + 16 group ..` and the following 15) of super-block `block`.
pub const fn q6_k_scale_byte_offset(row: u32, block: u32, group: u32, cols: u32) -> u64 {
    q6_k_group_block_offset(row, block, cols)
        + ((group / 4) * Q6_K_QUARTER_BYTES) as u64
        + row_word_offset(row)
        + (group % 4) as u64
}

/// Byte offset, in the device layout of a Q6_K matrix of `cols` columns, of
/// quantised word `word` (below 3) of row `row` for scale group `group`
/// (below 16) of super-block `block` (see the module documentation).
pub const fn q6_k_quant_word_offset(row: u32, block: u32, group: u32, word: u32, cols: u32) -> u64 {
    q6_k_group_block_offset(row, block, cols)
        + ((group / 4) * Q6_K_QUARTER_BYTES) as u64
        + 64
        + (group % 4) as u64 * 192
        + word as u64 * 64
        + row_word_offset(row)
}

/// Byte offset, in the device layout of a Q6_K matrix of `cols` columns, of
/// the biased f16 factor `d` of row `row` over super-block `block`.
pub const fn q6_k_factor_byte_offset(row: u32, block: u32, cols: u32) -> u64 {
    let lane = row % DECODE_BLOCK;
    let half = DECODE_BLOCK / 2;
    q6_k_group_block_offset(row, block, cols)
        + (4 * Q6_K_QUARTER_BYTES) as u64
        + (lane % half) as u64 * 4
        + (lane / half) as u64 * 2
}

/// Element index, within one layer's key cache, of dimension `dimension` of
/// the key of head `kv_head` at `position`.
pub const fn key_cache_index(
    kv_head: u32,
    position: u32,
    dimension: u32,
    head_dim: u32,
    context: u32,
) -> u64 {
    let block = DECODE_BLOCK as u64;
    let head_base = kv_head as u64 * context as u64 * head_dim as u64;
    let line = (position as u64 / block) * head_dim as u64 + dimension as u64;
    head_base + line * block + position as u64 % block
}

/// Element index, within the block keys of an indexer, of dimension
/// `dimension` of the key of block `block`: the keys of [`DECODE_BLOCK`]
/// consecutive blocks are transposed, so that one line holds one dimension
/// of each.
pub const fn block_key_index(block: u32, dimension: u32, key_length: u32) -> u64 {
    let lanes = DECODE_BLOCK as u64;
    let line = (block as u64 / lanes) * key_length as u64 + dimension as u64;
    line * lanes + block as u64 % lanes
}

/// Bytes of the block keys of an indexer over `context` positions in blocks
/// of `block_length` tokens.
pub const fn block_key_bytes(context: u32, block_length: u32, key_length: u32) -> u64 {
    selection_bytes(context, block_length) * key_length as u64
}

/// Byte offset, within a selection of blocks of `block_length` tokens, of
/// the u16 mask of cache block `cache_block`. A line holds the masks of
/// `block_length` cache blocks, which are the positions of the
/// [`DECODE_BLOCK`] blocks of one line of scores.
pub const fn selection_mask_offset(cache_block: u32, block_length: u32) -> u64 {
    (cache_block / block_length) as u64 * 64 + (cache_block % block_length) as u64 * 2
}

/// Bytes of the selection, and of the block scores, over `context` positions
/// in blocks of `block_length` tokens.
pub const fn selection_bytes(context: u32, block_length: u32) -> u64 {
    (context as u64).div_ceil(block_length as u64 * DECODE_BLOCK as u64) * 64
}

/// Element index, within one layer's value cache, of dimension `dimension`
/// of the value of head `kv_head` at `position`.
pub const fn value_cache_index(
    kv_head: u32,
    position: u32,
    dimension: u32,
    head_dim: u32,
    context: u32,
) -> u64 {
    (kv_head as u64 * context as u64 + position as u64) * head_dim as u64 + dimension as u64
}

/// Bytes of one layer's f32 key cache, and of its value cache; `u64::MAX`
/// if the count overflows.
pub const fn kv_cache_bytes(kv_heads: u32, head_dim: u32, context: u32) -> u64 {
    (kv_heads as u64 * head_dim as u64)
        .saturating_mul(context as u64)
        .saturating_mul(4)
}

/// Offset, in f16 elements within 32 bytes, of element `element` (below
/// [`DECODE_BLOCK`]) of a key dimension or of a group of 16 value
/// dimensions in an f16 cache: word `element % 8`, in its low half for
/// `element < 8` and its high half otherwise.
pub const fn f16_cache_lane(element: u32) -> u32 {
    let half = DECODE_BLOCK / 2;
    (element % half) * 2 + element / half
}

/// Element index, within one layer's f16 key cache, of dimension
/// `dimension` of the key of head `kv_head` at `position`: that of
/// [`key_cache_index`] with the position within its block placed by
/// [`f16_cache_lane`].
pub const fn key_cache_f16_index(
    kv_head: u32,
    position: u32,
    dimension: u32,
    head_dim: u32,
    context: u32,
) -> u64 {
    let lane = position % DECODE_BLOCK;
    key_cache_index(kv_head, position - lane, dimension, head_dim, context)
        + f16_cache_lane(lane) as u64
}

/// Element index, within one layer's f16 value cache, of dimension
/// `dimension` of the value of head `kv_head` at `position`: that of
/// [`value_cache_index`] with the dimension within its group of 16 placed
/// by [`f16_cache_lane`].
pub const fn value_cache_f16_index(
    kv_head: u32,
    position: u32,
    dimension: u32,
    head_dim: u32,
    context: u32,
) -> u64 {
    let lane = dimension % DECODE_BLOCK;
    value_cache_index(kv_head, position, dimension - lane, head_dim, context)
        + f16_cache_lane(lane) as u64
}

/// Bytes of one layer's f16 key cache, and of its value cache; `u64::MAX`
/// if the count overflows.
pub const fn kv_cache_f16_bytes(kv_heads: u32, head_dim: u32, context: u32) -> u64 {
    (kv_heads as u64 * head_dim as u64)
        .saturating_mul(context as u64)
        .saturating_mul(2)
}

/// Converts the f32 of bit pattern `bits` to the nearest IEEE 754 binary16
/// value (round to nearest, ties to even), returned as its bit pattern.
/// Values beyond the f16 range become infinities; a NaN becomes a quiet NaN
/// that keeps the sign and the leading bits of the payload. Subnormal
/// results are produced. The arithmetic is integer, so that the device and
/// the host round identically.
pub const fn f16_bits_from_f32_bits(bits: u32) -> u16 {
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0xff {
        let payload = if mantissa == 0 {
            0
        } else {
            0x0200 | (mantissa >> 13) as u16
        };
        return sign | 0x7c00 | payload;
    }
    let unbiased = exponent - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased >= -14 {
        // Normal range: the carry of a round-up propagates into the
        // exponent, and from the largest finite value into infinity.
        let truncated = (((unbiased + 15) as u32) << 10) | (mantissa >> 13);
        let remainder = mantissa & 0x1fff;
        let round_up = remainder > 0x1000 || (remainder == 0x1000 && truncated & 1 == 1);
        return sign | (truncated + round_up as u32) as u16;
    }
    if unbiased < -25 {
        return sign;
    }
    // Subnormal range: the significand in units of 2^-24, the least f16
    // subnormal. A round-up from the largest subnormal yields the least
    // normal value, whose encoding follows it.
    let significand = if exponent == 0 {
        mantissa
    } else {
        mantissa | 0x0080_0000
    };
    let shift = (-unbiased - 1) as u32;
    let truncated = significand >> shift;
    let remainder = significand & ((1 << shift) - 1);
    let halfway = 1 << (shift - 1);
    let round_up = remainder > halfway || (remainder == halfway && truncated & 1 == 1);
    sign | (truncated + round_up as u32) as u16
}

/// [`f16_bits_from_f32_bits`] with a subnormal result replaced by a zero of
/// the same sign: the f16 element of a cache, and of a packed matrix.
pub const fn f16_bits_flushed_from_f32_bits(bits: u32) -> u16 {
    let rounded = f16_bits_from_f32_bits(bits);
    if rounded & 0x7c00 == 0 {
        rounded & 0x8000
    } else {
        rounded
    }
}

/// Index in the rotation table of the cosine for pair `pair` at `position`;
/// the sine follows it.
pub const fn rope_table_index(position: u32, pair: u32, rotated_dimensions: u32) -> u64 {
    (position as u64 * (rotated_dimensions as u64 / 2) + pair as u64) * 2
}

/// Chunks of the positions `0 .. positions` of
/// [`DECODE_OPERATOR_ATTENTION`] when each holds `chunk_blocks` blocks of
/// [`DECODE_BLOCK`] positions: 1 when `chunk_blocks` is zero.
pub const fn decode_attention_chunks(positions: u32, chunk_blocks: u32) -> u32 {
    if chunk_blocks == 0 {
        1
    } else {
        positions.div_ceil(DECODE_BLOCK).div_ceil(chunk_blocks)
    }
}

/// Lines of one record of [`DECODE_OPERATOR_ATTENTION`] for heads of
/// dimension `head_dim`: the statistics line (the maximum `m` in lanes
/// `0 .. 8`, the sum `l` in lanes `8 .. 16`), the `head_dim / 16` lines of
/// the unnormalised output `o`, and the flag line, whose first word holds
/// the epoch of the launch that published the record.
pub const fn decode_attention_record_lines(head_dim: u32) -> u32 {
    head_dim / DECODE_BLOCK + 2
}

/// Bytes of the workspace region of one query head of
/// [`DECODE_OPERATOR_ATTENTION`]: the score region (`context` f32), then
/// one record ([`decode_attention_record_lines`]) for each of the at most
/// `context / 16` chunks.
pub const fn decode_attention_workspace_bytes_per_head(head_dim: u32, context: u32) -> u64 {
    let records = (context / DECODE_BLOCK) as u64;
    context as u64 * 4 + records * decode_attention_record_lines(head_dim) as u64 * 64
}

/// Bytes of the workspace of [`DECODE_OPERATOR_ATTENTION`]: one
/// [`decode_attention_workspace_bytes_per_head`] region for each query head,
/// head `h` at offset `h` times that size; `u64::MAX` if the count
/// overflows.
pub const fn decode_attention_workspace_bytes(
    query_heads: u32,
    head_dim: u32,
    context: u32,
) -> u64 {
    (query_heads as u64)
        .saturating_mul(decode_attention_workspace_bytes_per_head(head_dim, context))
}

/// Byte offset, within the workspace of [`DECODE_OPERATOR_ATTENTION`], of
/// the score region of query head `query_head`; the scores of position `t`
/// lie at `4 t` from it, so that chunks occupy disjoint lines.
pub const fn decode_attention_scores_offset(query_head: u32, head_dim: u32, context: u32) -> u64 {
    query_head as u64 * decode_attention_workspace_bytes_per_head(head_dim, context)
}

/// Byte offset, within the workspace of [`DECODE_OPERATOR_ATTENTION`], of
/// the record of chunk `chunk` of query head `query_head`.
pub const fn decode_attention_record_offset(
    query_head: u32,
    chunk: u32,
    head_dim: u32,
    context: u32,
) -> u64 {
    decode_attention_scores_offset(query_head, head_dim, context)
        + context as u64 * 4
        + chunk as u64 * decode_attention_record_lines(head_dim) as u64 * 64
}

/// Pairs of a key/value head and a chunk that one shire of
/// [`DECODE_OPERATOR_ATTENTION`] holds at a time, for `group` (nonzero)
/// query heads per key/value head: the Minions of a shire take whole
/// groups, at least one group even when it exceeds the 32 Minions.
pub const fn decode_attention_pairs_per_shire(group: u32) -> u32 {
    if group >= MINIONS_PER_SHIRE {
        1
    } else {
        MINIONS_PER_SHIRE / group
    }
}

/// Shire and Minion that compute chunk `chunk` of query head `query_head`
/// in [`DECODE_OPERATOR_ATTENTION`], when the positions form `chunks`
/// chunks ([`decode_attention_chunks`]).
///
/// The query heads of key/value head `k` read the same keys and values, so
/// for each chunk `c` they are placed together, on Minions `q group ..
/// (q + 1) group` of one shire, where they are served by one L2 cache. Pair
/// `p = k chunks + c` lies on shire `p % n_shires`, in place `q = (p /
/// n_shires) % (32 / group)`: consecutive pairs occupy consecutive shires,
/// and a shire holds `32 / group` pairs before any Minion receives a second
/// item. When `group` exceeds 32, a shire holds one pair, query head `i`
/// of the group falling on Minion `i % 32`.
///
/// `query_heads`, `kv_heads`, `chunks` and `n_shires` must be nonzero, and
/// `query_heads` a multiple of `kv_heads`.
pub const fn decode_attention_worker(
    query_head: u32,
    chunk: u32,
    chunks: u32,
    query_heads: u32,
    kv_heads: u32,
    n_shires: u32,
) -> (u32, u32) {
    let group = query_heads / kv_heads;
    let pair = (query_head / group) * chunks + chunk;
    let place = (pair / n_shires) % decode_attention_pairs_per_shire(group);
    let head_in_group = query_head % group;
    let minion = if group >= MINIONS_PER_SHIRE {
        head_in_group % MINIONS_PER_SHIRE
    } else {
        place * group + head_in_group
    };
    (pair % n_shires, minion)
}

/// The work items `(query head, chunk)` of [`DECODE_OPERATOR_ATTENTION`]
/// that [`decode_attention_worker`] assigns to one Minion, in ascending
/// order of pair and, within a pair, of query head.
#[derive(Clone, Debug)]
pub struct DecodeAttentionItems {
    group: u32,
    chunks: u32,
    pairs: u32,
    /// Distance between the successive pairs of the Minion.
    pair_stride: u32,
    /// Distance between the successive query heads of a pair that the
    /// Minion computes, and the first of them.
    head_stride: u32,
    first_head_in_group: u32,
    pair: u32,
    head_in_group: u32,
}

impl DecodeAttentionItems {
    /// The items of Minion `minion` of shire `shire`, under the
    /// requirements of [`decode_attention_worker`]; `shire` must be below
    /// `n_shires` and `minion` below 32.
    pub const fn new(
        shire: u32,
        minion: u32,
        chunks: u32,
        query_heads: u32,
        kv_heads: u32,
        n_shires: u32,
    ) -> Self {
        let group = query_heads / kv_heads;
        let pairs = kv_heads * chunks;
        let pairs_per_shire = decode_attention_pairs_per_shire(group);
        let (place, first_head_in_group, head_stride) = if group >= MINIONS_PER_SHIRE {
            (0, minion, MINIONS_PER_SHIRE)
        } else {
            (minion / group, minion % group, group)
        };
        // A Minion beyond the last whole group of its shire holds nothing.
        let pair = if place < pairs_per_shire {
            place * n_shires + shire
        } else {
            pairs
        };
        Self {
            group,
            chunks,
            pairs,
            pair_stride: pairs_per_shire * n_shires,
            head_stride,
            first_head_in_group,
            pair,
            head_in_group: first_head_in_group,
        }
    }
}

impl Iterator for DecodeAttentionItems {
    type Item = (u32, u32);

    fn next(&mut self) -> Option<(u32, u32)> {
        while self.pair < self.pairs {
            if self.head_in_group < self.group {
                let query_head = (self.pair / self.chunks) * self.group + self.head_in_group;
                let chunk = self.pair % self.chunks;
                self.head_in_group += self.head_stride;
                return Some((query_head, chunk));
            }
            self.pair = self.pair.saturating_add(self.pair_stride);
            self.head_in_group = self.first_head_in_group;
        }
        None
    }
}

/// Records in the workspace of [`DECODE_OPERATOR_ATTENTION_BATCH`]: the
/// greatest number of items of a batch whose positions form several chunks.
pub const ATTENTION_BATCH_RECORDS: u32 = 4096;

/// Byte offset, within the workspace of [`DECODE_OPERATOR_ATTENTION_BATCH`],
/// of record `record`. The record of chunk `c` of query head `h` of token `t`
/// is `(t query_heads + h) S + c`, with `S` the chunks of the last token.
pub const fn attention_batch_record_offset(record: u32, head_dim: u32) -> u64 {
    record as u64 * decode_attention_record_lines(head_dim) as u64 * 64
}

/// Bytes of the scores of one query head of one token in the workspace of
/// [`DECODE_OPERATOR_ATTENTION_BATCH`], for a batch whose last token attends
/// to `last_positions` positions.
pub const fn attention_batch_score_bytes(last_positions: u32) -> u64 {
    last_positions.div_ceil(DECODE_BLOCK) as u64 * 64
}

/// Byte offset, within the workspace of [`DECODE_OPERATOR_ATTENTION_BATCH`],
/// of the scores of region `region`, that of query head `h` of token `t`
/// being `t query_heads + h`; the scores of position `p` lie at `4 p` from
/// it.
pub const fn attention_batch_scores_offset(region: u32, head_dim: u32, last_positions: u32) -> u64 {
    attention_batch_record_offset(ATTENTION_BATCH_RECORDS, head_dim)
        + region as u64 * attention_batch_score_bytes(last_positions)
}

/// Bytes of the workspace of [`DECODE_OPERATOR_ATTENTION_BATCH`] for `tokens`
/// tokens, the last of which attends to `last_positions` positions;
/// `u64::MAX` if the count overflows.
pub const fn attention_batch_workspace_bytes(
    query_heads: u32,
    head_dim: u32,
    last_positions: u32,
    tokens: u32,
) -> u64 {
    (tokens as u64 * query_heads as u64)
        .saturating_mul(attention_batch_score_bytes(last_positions))
        .saturating_add(attention_batch_record_offset(
            ATTENTION_BATCH_RECORDS,
            head_dim,
        ))
}

/// One item of [`DECODE_OPERATOR_ATTENTION_BATCH`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionBatchItem {
    /// Query head.
    pub query_head: u32,
    /// Chunk of the positions.
    pub chunk: u32,
    /// Token of the batch.
    pub token: u32,
}

/// The items of [`DECODE_OPERATOR_ATTENTION_BATCH`] that belong to one
/// worker, in ascending order: with `N = kv_heads S tokens group` items and
/// `W = 32 n_shires` workers, worker `w = 32 shire + minion` takes the items
/// `w N / W .. (w + 1) N / W`, rounded down, those of consecutive tokens and
/// query heads for one key/value head and chunk after another.
#[derive(Clone, Debug)]
pub struct AttentionBatchItems {
    group: u32,
    chunks: u32,
    tokens: u32,
    next: u32,
    end: u32,
}

impl AttentionBatchItems {
    /// The items of Minion `minion` of shire `shire`, when the positions of
    /// the last token form `chunks` chunks. `query_heads`, `kv_heads`,
    /// `chunks`, `tokens` and `n_shires` must be nonzero, `query_heads` a
    /// multiple of `kv_heads`, `query_heads chunks tokens` less than 2^32,
    /// `shire` below `n_shires` and `minion` below 32.
    pub const fn new(
        shire: u32,
        minion: u32,
        chunks: u32,
        tokens: u32,
        query_heads: u32,
        kv_heads: u32,
        n_shires: u32,
    ) -> Self {
        let items = query_heads as u64 * chunks as u64 * tokens as u64;
        let workers = n_shires as u64 * MINIONS_PER_SHIRE as u64;
        let worker = shire as u64 * MINIONS_PER_SHIRE as u64 + minion as u64;
        Self {
            group: query_heads / kv_heads,
            chunks,
            tokens,
            next: (worker * items / workers) as u32,
            end: ((worker + 1) * items / workers) as u32,
        }
    }
}

impl Iterator for AttentionBatchItems {
    type Item = AttentionBatchItem;

    fn next(&mut self) -> Option<AttentionBatchItem> {
        if self.next >= self.end {
            return None;
        }
        let item = self.next;
        self.next += 1;
        let (row, head_in_group) = (item / self.group, item % self.group);
        let (pair, token) = (row / self.tokens, row % self.tokens);
        Some(AttentionBatchItem {
            query_head: pair / self.chunks * self.group + head_in_group,
            chunk: pair % self.chunks,
            token,
        })
    }
}

/// Index of the 32-bit word, and the half within it (`false` for the low
/// half), that holds element `(row, column)` of an f16 matrix of `cols`
/// columns in the layout of the tensor modes of
/// [`DECODE_OPERATOR_STREAM_PROBE`].
///
/// Row group `g` (rows `16 g .. 16 g + 16`) occupies `32 cols` contiguous
/// bytes, as in [`f16_matrix_word_index`], divided into 1 KB chunks of 32
/// columns. Line `l` of chunk `k` is the TensorFMA16A32 B operand for
/// columns `32 k + 2 l` and `32 k + 2 l + 1`: its word `j` holds element
/// `(16 g + j, 32 k + 2 l)` in its low half and `(16 g + j, 32 k + 2 l + 1)`
/// in its high half. `cols` must be a multiple of [`STREAM_PROBE_COLUMNS`].
pub const fn stream_probe_tensor_word_index(row: u32, column: u32, cols: u32) -> (u64, bool) {
    let block = DECODE_BLOCK as u64;
    let group = row as u64 / block;
    let lane = row as u64 % block;
    let chunks = (cols / STREAM_PROBE_COLUMNS) as u64;
    let chunk = (column / STREAM_PROBE_COLUMNS) as u64;
    let line = (column % STREAM_PROBE_COLUMNS) as u64 / 2;
    let word = ((group * chunks + chunk) * block + line) * block + lane;
    (word, column % 2 == 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_partials_tile_the_workspace() {
        for n_shires in [1, 3, 32] {
            let bytes = rms_norm_workspace_bytes(n_shires);
            let mut offsets = Vec::new();
            for shire in 0..n_shires {
                for minion in 0..MINIONS_PER_SHIRE {
                    offsets.push(rms_norm_partial_offset(shire, minion));
                }
            }
            let expected: Vec<u64> = (0..bytes / 64).map(|line| line * 64).collect();
            assert_eq!(offsets, expected);
        }
    }

    #[test]
    fn barrier_probe_values_of_a_later_epoch_exceed_those_of_an_earlier() {
        assert!(barrier_probe_value(2, 0) > barrier_probe_value(1, u32::MAX));
    }

    #[test]
    fn barrier_probe_partners_are_permutations_without_fixed_points() {
        for n_shires in [1, 2, 3, 32] {
            let count = n_shires * MINIONS_PER_SHIRE;
            for barrier in 1..70 {
                let mut seen = vec![false; count as usize];
                for shire in 0..n_shires {
                    for minion in 0..MINIONS_PER_SHIRE {
                        let index = shire * MINIONS_PER_SHIRE + minion;
                        let partner = barrier_probe_partner(shire, minion, n_shires, barrier);
                        assert!(partner < count && partner != index);
                        if n_shires > 1 {
                            assert_ne!(partner / MINIONS_PER_SHIRE, shire);
                        }
                        assert!(!seen[partner as usize]);
                        seen[partner as usize] = true;
                    }
                }
            }
        }
        assert_eq!(barrier_probe_exchange_offset(3, 5), 3 * 128 + 64);
    }

    #[test]
    fn selected_experts_are_the_largest_logits_in_order() {
        let select = |logits: &[f32], used: usize| {
            let bits: std::vec::Vec<u32> = logits.iter().map(|x| x.to_bits()).collect();
            let mut selected = std::vec![u32::MAX; used];
            select_experts(&bits, &mut selected);
            selected
        };
        assert_eq!(select(&[1.0, -2.0, 3.0, 0.5], 2), [2, 0]);
        assert_eq!(select(&[-3.0, -1.0, -2.0], 3), [1, 2, 0]);
        // Equal logits, the two zeros among them, in ascending order.
        assert_eq!(select(&[0.0, 1.0, -0.0, 1.0, 0.0], 4), [1, 3, 0, 2]);
        assert_eq!(select(&[-0.0, 0.0], 1), [0]);
        // A NaN of either sign precedes infinity.
        assert_eq!(select(&[f32::INFINITY, 1.0, -f32::NAN], 2), [2, 0]);
        assert_eq!(select(&[f32::NEG_INFINITY; 3], 2), [0, 1]);

        // Against a stable sort, for logits with many ties.
        let mut state = 0x9E37_79B9_u32;
        for used in 1..=ROUTING_SLOTS {
            let logits: std::vec::Vec<f32> = (0..256)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((state >> 24) as f32 - 128.0) / 8.0
                })
                .collect();
            let mut order: std::vec::Vec<u32> = (0..256).collect();
            order.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
            assert_eq!(select(&logits, used), order[..used]);
        }
    }

    #[test]
    fn routed_composites_have_one_dimension_of_the_matrix() {
        assert_eq!(routed_matvec_slots(8192, 2048, 1024, 2048), 8);
        assert_eq!(routed_matvec_slots(2048, 4096, 2048, 512), 8);
        assert_eq!(routed_matvec_slots(1024, 2048, 1024, 2048), 1);
        assert_eq!(routed_matvec_slots(2048, 4096, 1024, 2048), 0);
        assert_eq!(routed_matvec_slots(1000, 2048, 1024, 2048), 0);
        assert_eq!(routed_matvec_slots(17 * 1024, 2048, 1024, 2048), 0);
        assert_eq!(routed_matvec_slots(1024, 2048, 0, 2048), 0);
    }

    #[test]
    fn program_phases_exclude_the_coordinating_operators() {
        let allowed: std::vec::Vec<u32> = (0..DECODE_OPERATORS + 2)
            .filter(|&code| program_phase_allowed(code))
            .collect();
        assert_eq!(
            allowed,
            [
                0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
                25, 26, 27, 28, 29, 30
            ]
        );
        assert_eq!(
            program_record_offset(DECODE_OPERATORS - 1) + 16,
            u64::from(DECODE_OPERATORS) * 16
        );
        assert!(u64::from(DECODE_OPERATORS) * 16 <= PROGRAM_RECORD_BYTES);
        assert_eq!(PROGRAM_RECORD_BYTES % 64, 0);
        assert_eq!(program_args_bytes(2), 64 + 256);
    }

    #[test]
    fn delta_rule_state_layout_is_a_bijection() {
        let (value_heads, head_length) = (3_u32, 48_u32);
        let elements = delta_rule_state_bytes(value_heads, head_length) / 4;
        assert_eq!(elements, u64::from(value_heads * head_length * head_length));
        let mut seen = vec![false; elements as usize];
        for value_head in 0..value_heads {
            for row in 0..head_length {
                for column in 0..head_length {
                    let index = delta_rule_state_index(value_head, row, column, head_length);
                    let slot = &mut seen[index as usize];
                    assert!(!*slot, "({value_head}, {row}, {column}) collides");
                    *slot = true;
                }
            }
        }
        assert!(seen.iter().all(|&element| element));
        // The 16 rows of a group share a line in each column.
        assert_eq!(delta_rule_state_index(0, 5, 2, head_length), 2 * 16 + 5);
        assert_eq!(delta_rule_state_bytes(u32::MAX, u32::MAX), u64::MAX);
    }

    #[test]
    fn convolution_ring_rows_repeat_with_the_ring() {
        assert_eq!(convolution_ring_row_offset(0, 4, 32), 0);
        assert_eq!(convolution_ring_row_offset(3, 4, 32), 3 * 128);
        assert_eq!(convolution_ring_row_offset(6, 4, 32), 2 * 128);
    }

    #[test]
    fn phase_record_holds_whole_lines_of_entries() {
        assert_eq!(program_phase_record_offset(0), 0);
        assert_eq!(program_phase_record_offset(3), 48);
        assert_eq!(program_phase_record_bytes(1), 64);
        assert_eq!(program_phase_record_bytes(4), 64);
        assert_eq!(program_phase_record_bytes(5), 128);
        assert_eq!(
            program_phase_record_bytes(PROGRAM_MAX_PHASES),
            program_phase_record_offset(PROGRAM_MAX_PHASES)
        );
        assert_eq!(PROGRAM_RECORD_BYTES % 64, 0);
    }

    #[test]
    fn stream_probe_tensor_layout_is_a_bijection_onto_the_words() {
        let (rows, cols) = (48_u32, 96_u32);
        let mut seen = vec![[false; 2]; (rows * cols / 2) as usize];
        for row in 0..rows {
            for column in 0..cols {
                let (word, high) = stream_probe_tensor_word_index(row, column, cols);
                let slot = &mut seen[word as usize][usize::from(high)];
                assert!(!*slot, "({row}, {column}) collides");
                *slot = true;
            }
        }
        assert!(seen.iter().all(|halves| halves[0] && halves[1]));
        // A row group occupies the same 32 cols bytes in both layouts.
        let (first, _) = stream_probe_tensor_word_index(16, 0, cols);
        assert_eq!(first, 16 * u64::from(cols) / 2);
    }

    #[test]
    fn stream_probe_streams_cover_the_harts_once() {
        for (n_shires, placement, harts) in [
            (1, STREAM_PROBE_PACKED, 1),
            (3, STREAM_PROBE_PACKED, 2),
            (3, STREAM_PROBE_SPREAD, 1),
            (32, STREAM_PROBE_SPREAD, 2),
        ] {
            let mut seen = vec![false; (n_shires * MINIONS_PER_SHIRE * harts) as usize];
            for shire in 0..n_shires {
                for minion in 0..MINIONS_PER_SHIRE {
                    for odd in [false, true].into_iter().take(harts as usize) {
                        let stream =
                            stream_probe_stream(shire, minion, odd, placement, n_shires, harts);
                        assert!(!seen[stream as usize]);
                        seen[stream as usize] = true;
                    }
                }
            }
            assert!(seen.iter().all(|&taken| taken));
        }
        // The first streams of the spread placement lie on distinct shires.
        assert_eq!(
            stream_probe_stream(2, 0, false, STREAM_PROBE_SPREAD, 4, 1),
            2
        );
        assert_eq!(
            stream_probe_stream(0, 1, false, STREAM_PROBE_SPREAD, 4, 1),
            4
        );
    }

    #[test]
    fn stream_probe_prefetch_spans() {
        // The L1 prefetch covers one block of four columns; the L2 and L3
        // prefetches the most that one PrefetchVA covers, which divides the
        // granularity of `cols`.
        assert_eq!(
            stream_probe_prefetch_bytes(STREAM_PROBE_MATVEC_PREFETCH_L1),
            128
        );
        for mode in [
            STREAM_PROBE_MATVEC_PREFETCH_L2,
            STREAM_PROBE_MATVEC_PREFETCH_L3,
        ] {
            assert_eq!(stream_probe_prefetch_bytes(mode), 1024);
            assert!((STREAM_PROBE_COLUMNS * 32).is_multiple_of(stream_probe_prefetch_bytes(mode)));
        }
        for mode in 0..STREAM_PROBE_MATVEC_PREFETCH_L1 {
            assert_eq!(stream_probe_prefetch_bytes(mode), 0);
        }
        assert_eq!(STREAM_PROBE_MATVEC_PREFETCH_L3 + 1, STREAM_PROBE_MODES);
        assert!(STREAM_PROBE_MAX_LEAD_BYTES.is_multiple_of(1024));
    }

    #[test]
    fn row_group_strides_are_the_least_of_their_residue() {
        let (residue, modulus) = ROW_GROUP_STRIDE_LINES;
        for bytes in [1, 64, 1087, 1088, 1089, 8192, 18432, 34816, 65536, 139_264] {
            let stride = row_group_stride(bytes);
            assert_eq!(stride % 64, 0);
            assert_eq!(stride / 64 % modulus, residue);
            assert!(stride >= bytes && stride < bytes + 64 * modulus);
        }
        assert_eq!(row_group_stride(u64::MAX), u64::MAX - 63);
    }

    #[test]
    fn matrix_layout_is_a_bijection_onto_the_words() {
        let (rows, cols) = (48_u32, 32_u32);
        let stride = f16_row_group_stride(cols) as usize / 4;
        assert_eq!(f16_matrix_bytes(rows, cols), 3 * 4 * stride as u64);
        let mut seen = vec![[false; 2]; 3 * stride];
        for row in 0..rows {
            for column in 0..cols {
                let (word, high) = f16_matrix_word_index(row, column, cols);
                let slot = &mut seen[word as usize][usize::from(high)];
                assert!(!*slot, "({row}, {column}) collides");
                *slot = true;
            }
        }
        let values = cols as usize * 8;
        assert!(
            seen.iter()
                .enumerate()
                .all(|(word, halves)| { *halves == [word % stride < values; 2] })
        );
    }

    #[test]
    fn q8_0_layout_is_a_bijection_onto_the_bytes() {
        let (rows, cols) = (48_u32, 96_u32);
        let bytes = q8_0_matrix_bytes(rows, cols);
        let tensor_bytes = u64::from(rows * cols) / 32 * 34;
        assert_eq!(q8_0_tensor_bytes(rows, cols), tensor_bytes);
        let stride = q8_0_row_group_stride(cols);
        assert_eq!(bytes, 3 * stride);
        let mut seen = vec![false; bytes as usize];
        let mut mark = |offset: u64, width: u64| {
            for byte in offset..offset + width {
                assert!(!seen[byte as usize], "byte {byte} collides");
                seen[byte as usize] = true;
            }
        };
        for row in 0..rows {
            for block in 0..cols / Q8_0_BLOCK_COLUMNS {
                mark(q8_0_scale_byte_offset(row, block, cols), 2);
            }
            for column in 0..cols {
                mark(q8_0_quant_byte_offset(row, column, cols), 1);
            }
        }
        // Every byte but the padding of the row groups is taken once.
        assert!(
            seen.iter()
                .enumerate()
                .all(|(byte, &taken)| { taken == ((byte as u64) % stride < tensor_bytes / 3) })
        );
    }

    #[test]
    fn q8_0_layout_places_four_columns_of_a_row_in_one_word() {
        // Row 16 g + 8 + i, columns 32 b + 4 k + j: byte j of word i of the
        // high half of sub-block k, after the 32-byte scale block.
        let cols = 64;
        let (row, column) = (16 + 8 + 3, 32 + 4 * 5 + 2);
        let block = q8_0_row_group_stride(cols) + 544;
        assert_eq!(
            q8_0_quant_byte_offset(row, column, cols),
            block + 32 + 5 * 64 + 32 + 3 * 4 + 2
        );
        assert_eq!(q8_0_scale_byte_offset(row, 1, cols), block + 3 * 4 + 2);
        assert_eq!(q8_0_scale_byte_offset(16 + 3, 1, cols), block + 3 * 4);
    }

    #[test]
    fn q4_k_layout_is_a_bijection_onto_the_bytes() {
        let (rows, cols) = (48_u32, 512_u32);
        let bytes = q4_k_matrix_bytes(rows, cols);
        let tensor_bytes = u64::from(rows * cols) / 256 * 144;
        assert_eq!(q4_k_tensor_bytes(rows, cols), tensor_bytes);
        let stride = q4_k_row_group_stride(cols);
        assert_eq!(bytes, 3 * stride);
        let mut seen = vec![false; bytes as usize];
        let mut mark = |offset: u64, width: u64| {
            for byte in offset..offset + width {
                assert!(!seen[byte as usize], "byte {byte} collides");
                seen[byte as usize] = true;
            }
        };
        for row in 0..rows {
            for block in 0..cols / Q4_K_BLOCK_COLUMNS {
                for chunk in 0..4 {
                    let offset = q4_k_chunk_word_offset(row, block, chunk, cols);
                    assert_eq!(offset % 4, 0);
                    mark(offset, 4);
                }
                for quant_byte in 0..128 {
                    mark(q4_k_quant_byte_offset(row, block, quant_byte, cols), 1);
                }
            }
        }
        // Every byte but the padding of the row groups is taken once.
        assert!(
            seen.iter()
                .enumerate()
                .all(|(byte, &taken)| { taken == ((byte as u64) % stride < tensor_bytes / 3) })
        );
    }

    #[test]
    fn q4_k_layout_is_one_stream_of_entries() {
        // Entry 9 c + p (p < 8) of a super-block holds quantised bytes
        // 32 c + 4 p .. of every row; entry 9 c + 8 holds the chunk words.
        let cols = 512;
        let tile = q4_k_row_group_stride(cols) + 2304;
        let row = 16 + 8 + 5;
        assert_eq!(
            q4_k_quant_byte_offset(row, 1, 2 * 32 + 4 * 3 + 1, cols),
            tile + (9 * 2 + 3) * 64 + 32 + 5 * 4 + 1
        );
        assert_eq!(
            q4_k_chunk_word_offset(row, 1, 3, cols),
            tile + (9 * 3 + 8) * 64 + 32 + 5 * 4
        );
        assert_eq!(Q4_K_GROUP_BLOCK_BYTES, 36 * 64);
    }

    #[test]
    fn q6_k_layout_is_a_bijection_onto_the_bytes() {
        let (rows, cols) = (48_u32, 512_u32);
        let bytes = q6_k_matrix_bytes(rows, cols);
        let tensor_bytes = u64::from(rows * cols) / 256 * 210;
        assert_eq!(q6_k_tensor_bytes(rows, cols), tensor_bytes);
        let stride = q6_k_row_group_stride(cols);
        assert_eq!(bytes, 3 * stride);
        let mut seen = vec![false; bytes as usize];
        let mut mark = |offset: u64, width: u64| {
            for byte in offset..offset + width {
                assert!(!seen[byte as usize], "byte {byte} collides");
                seen[byte as usize] = true;
            }
        };
        for row in 0..rows {
            for block in 0..cols / Q6_K_BLOCK_COLUMNS {
                mark(q6_k_factor_byte_offset(row, block, cols), 2);
                for group in 0..16 {
                    mark(q6_k_scale_byte_offset(row, block, group, cols), 1);
                    for word in 0..3 {
                        let offset = q6_k_quant_word_offset(row, block, group, word, cols);
                        assert_eq!(offset % 4, 0);
                        mark(offset, 4);
                    }
                }
            }
        }
        // Every byte but the padding of the row groups is taken once.
        assert!(
            seen.iter()
                .enumerate()
                .all(|(byte, &taken)| { taken == ((byte as u64) % stride < tensor_bytes / 3) })
        );
    }

    #[test]
    fn q6_k_layout_is_one_stream_of_entries() {
        // Quarter k: entry 13 k holds the scale words, entry 13 k + 1 + 3 j +
        // t word t of group 4 k + j; the factor block follows entry 51.
        let cols = 512;
        let tile = q6_k_row_group_stride(cols) + 3360;
        let row = 16 + 2;
        assert_eq!(
            q6_k_scale_byte_offset(row, 1, 4 * 2 + 3, cols),
            tile + 13 * 2 * 64 + 2 * 4 + 3
        );
        assert_eq!(
            q6_k_quant_word_offset(row, 1, 4 * 3 + 1, 2, cols),
            tile + (13 * 3 + 1 + 3 + 2) * 64 + 2 * 4
        );
        assert_eq!(
            q6_k_factor_byte_offset(row, 1, cols),
            tile + 52 * 64 + 2 * 4
        );
        assert_eq!(Q6_K_GROUP_BLOCK_BYTES, 52 * 64 + 32);
    }

    #[test]
    fn matrix_layout_places_a_column_of_a_group_in_one_block() {
        // Rows 16 g + i (low) and 16 g + 8 + i (high) share word i of the
        // 32-byte block of column c.
        let cols = 64;
        for i in 0..8 {
            let (low, low_high) = f16_matrix_word_index(32 + i, 5, cols);
            let (high, high_high) = f16_matrix_word_index(40 + i, 5, cols);
            assert_eq!(low, high);
            assert!(!low_high && high_high);
            assert_eq!(
                low,
                2 * f16_row_group_stride(cols) / 4 + 5 * 8 + u64::from(i)
            );
        }
    }

    #[test]
    fn matmul_partial_sums_fill_the_workspace_and_the_scratchpad_is_partitioned() {
        let (groups, tokens, splits) = (3, 5, 4);
        let mut offset = 0;
        for group in 0..groups {
            for token in 0..tokens {
                for split in 0..splits {
                    assert_eq!(
                        matmul_partial_offset(group, token, split, tokens, splits),
                        offset
                    );
                    offset += 64;
                }
            }
        }
        assert_eq!(
            matmul_workspace_bytes(groups * DECODE_BLOCK, tokens, splits),
            offset
        );
        assert_eq!(matmul_workspace_bytes(groups * DECODE_BLOCK, tokens, 1), 0);
        // 40960 lines of 64 bytes: the 2.5 MB of L2 scratchpad of a shire.
        assert_eq!(matmul_scratchpad_line(MINIONS_PER_SHIRE), 40960);
        const {
            assert!(MATMUL_STRIP_COLUMNS + MATMUL_MAX_TOKENS < MATMUL_SCRATCHPAD_LINES);
        }
    }

    #[test]
    fn matvec_slots_are_disjoint_and_fill_the_workspace() {
        let (rows, cols, split_columns) = (48_u32, 80_u32, 32_u32);
        let splits = matvec_splits(cols, split_columns);
        assert_eq!(splits, 3);
        let bytes = matvec_workspace_bytes(rows, splits);
        let mut offsets = std::vec::Vec::new();
        for group in 0..rows / DECODE_BLOCK {
            for split in 1..splits {
                offsets.push(matvec_partial_offset(group, split, splits));
            }
        }
        offsets.sort_unstable();
        offsets.dedup();
        assert_eq!(offsets.len() as u64 * MATVEC_SLOT_BYTES, bytes);
        assert_eq!(*offsets.last().unwrap() + MATVEC_SLOT_BYTES, bytes);
        assert_eq!(matvec_workspace_bytes(rows, 1), 0);
        assert_eq!(matvec_splits(cols, cols), 1);
    }

    #[test]
    fn key_cache_lines_hold_sixteen_positions_of_one_dimension() {
        let (head_dim, context) = (64, 256);
        let base = key_cache_index(1, 32, 7, head_dim, context);
        for lane in 0..16 {
            assert_eq!(
                key_cache_index(1, 32 + lane, 7, head_dim, context),
                base + u64::from(lane)
            );
        }
        assert_eq!(base % 16, 0);
        assert_eq!(
            key_cache_index(1, 0, 0, head_dim, context),
            u64::from(head_dim * context)
        );
        assert_eq!(
            value_cache_index(1, 3, 2, head_dim, context),
            u64::from((context + 3) * head_dim + 2)
        );
    }

    #[test]
    fn f16_caches_place_sixteen_elements_in_thirty_two_bytes() {
        let (head_dim, context) = (64, 256);
        // Each key dimension of a block occupies 16 consecutive elements,
        // word i holding positions i and 8 + i.
        let base = key_cache_f16_index(1, 32, 7, head_dim, context);
        assert_eq!(base, key_cache_index(1, 32, 7, head_dim, context));
        for lane in 0..16 {
            let expected = base + u64::from(lane % 8 * 2 + lane / 8);
            assert_eq!(
                key_cache_f16_index(1, 32 + lane, 7, head_dim, context),
                expected
            );
        }
        // Dimensions 2 m and 2 m + 1 of a block share one line of 32 f16.
        let line = |dimension| key_cache_f16_index(0, 17, dimension, head_dim, context) * 2 / 64;
        assert_eq!(line(6), line(7));
        assert_ne!(line(7), line(8));
        // Value rows: the dimensions of each group of 16 are interleaved.
        let row = value_cache_f16_index(1, 3, 0, head_dim, context);
        assert_eq!(row, u64::from((context + 3) * head_dim));
        assert_eq!(value_cache_f16_index(1, 3, 8, head_dim, context), row + 1);
        assert_eq!(value_cache_f16_index(1, 3, 1, head_dim, context), row + 2);
        assert_eq!(value_cache_f16_index(1, 3, 31, head_dim, context), row + 31);
        assert_eq!(
            kv_cache_f16_bytes(2, head_dim, context) * 2,
            kv_cache_bytes(2, head_dim, context)
        );
        // Every element of a cache has one index.
        let (heads, head_dim, context) = (2, 32, 32);
        let elements = (heads * head_dim * context) as usize;
        let mut keys = std::vec![false; elements];
        let mut values = std::vec![false; elements];
        for kv_head in 0..heads {
            for position in 0..context {
                for dimension in 0..head_dim {
                    let key = key_cache_f16_index(kv_head, position, dimension, head_dim, context);
                    let value =
                        value_cache_f16_index(kv_head, position, dimension, head_dim, context);
                    assert!(!core::mem::replace(&mut keys[key as usize], true));
                    assert!(!core::mem::replace(&mut values[value as usize], true));
                }
            }
        }
    }

    #[test]
    fn f16_rounding_is_to_nearest_even_and_flushes_subnormals() {
        let round = |value: f32| f16_bits_from_f32_bits(value.to_bits());
        let flushed = |value: f32| f16_bits_flushed_from_f32_bits(value.to_bits());
        assert_eq!(round(1.0), 0x3c00);
        assert_eq!(round(-2.0), 0xc000);
        assert_eq!(round(65504.0), 0x7bff);
        assert_eq!(round(65520.0), 0x7c00);
        assert_eq!(round(f32::INFINITY), 0x7c00);
        assert_eq!(round(f32::NAN) & 0x7e00, 0x7e00);
        // 1 + 2^-11 lies halfway between 1 and 1 + 2^-10: to even.
        assert_eq!(round(1.0 + 2.0_f32.powi(-11)), 0x3c00);
        assert_eq!(round(1.0 + 3.0 * 2.0_f32.powi(-11)), 0x3c02);
        // The least subnormal, kept by the rounding and flushed after it.
        assert_eq!(round(2.0_f32.powi(-24)), 0x0001);
        assert_eq!(flushed(2.0_f32.powi(-24)), 0x0000);
        assert_eq!(flushed(-2.0_f32.powi(-20)), 0x8000);
        // The least normal value is kept.
        assert_eq!(flushed(2.0_f32.powi(-14)), 0x0400);
        // Every f16 value is converted back to itself.
        for bits in 0..=u16::MAX {
            let exponent = (bits >> 10) & 0x1f;
            let mantissa = bits & 0x3ff;
            if exponent == 0x1f && mantissa != 0 {
                continue;
            }
            let magnitude = if exponent == 0 {
                f32::from(mantissa) * 2.0_f32.powi(-24)
            } else {
                f32::from(1024 + mantissa) * 2.0_f32.powi(i32::from(exponent) - 25)
            };
            let value = if bits & 0x8000 == 0 {
                magnitude
            } else {
                -magnitude
            };
            assert_eq!(round(value), bits, "pattern {bits:#06x}");
        }
    }

    #[test]
    fn attention_items_cover_every_head_and_chunk_once() {
        for (query_heads, kv_heads, n_shires) in [
            (14, 2, 32),
            (12, 2, 32),
            (32, 8, 32),
            (32, 8, 3),
            (64, 64, 1),
            (14, 2, 1),
            (64, 1, 2),
            (40, 1, 3),
            (24, 1, 5),
        ] {
            let group = query_heads / kv_heads;
            for chunks in [1, 2, 3, 7, 64] {
                let mut seen = std::collections::HashMap::new();
                for shire in 0..n_shires {
                    for minion in 0..MINIONS_PER_SHIRE {
                        let items: Vec<_> = DecodeAttentionItems::new(
                            shire,
                            minion,
                            chunks,
                            query_heads,
                            kv_heads,
                            n_shires,
                        )
                        .collect();
                        for &(head, chunk) in &items {
                            assert!(head < query_heads && chunk < chunks);
                            assert_eq!(
                                decode_attention_worker(
                                    head,
                                    chunk,
                                    chunks,
                                    query_heads,
                                    kv_heads,
                                    n_shires
                                ),
                                (shire, minion),
                                "{query_heads}:{kv_heads} on {n_shires} shires, {chunks} chunks"
                            );
                            assert!(seen.insert((head, chunk), (shire, minion)).is_none());
                        }
                        // No Minion holds more items than the rounds of
                        // pairs on its shire require.
                        let pairs = kv_heads * chunks;
                        let per_shire = decode_attention_pairs_per_shire(group);
                        let rounds = pairs.div_ceil(n_shires).div_ceil(per_shire);
                        let heads = group.div_ceil(MINIONS_PER_SHIRE);
                        assert!(items.len() as u32 <= rounds * heads);
                    }
                }
                assert_eq!(seen.len() as u32, query_heads * chunks);
                // The query heads of a pair share one shire.
                for (&(head, chunk), &(shire, _)) in &seen {
                    let first = head - head % group;
                    assert_eq!(seen[&(first, chunk)].0, shire);
                }
            }
        }
    }

    #[test]
    fn block_key_layout_is_a_bijection() {
        let (context, block_length, key_length) = (176_u32, 4_u32, 32_u32);
        let elements = block_key_bytes(context, block_length, key_length) / 4;
        assert_eq!(elements, 48 * 32);
        let mut seen = vec![false; elements as usize];
        for block in 0..48 {
            for dimension in 0..key_length {
                let index = block_key_index(block, dimension, key_length) as usize;
                assert!(!std::mem::replace(&mut seen[index], true));
            }
        }
    }

    #[test]
    fn selection_lines_match_the_score_lines() {
        for block_length in [2_u32, 4, 8, 16] {
            assert!(selection_block_length_allowed(block_length));
            for context in [16_u32, 128, 176, 1024] {
                let bytes = selection_bytes(context, block_length);
                assert!(bytes >= u64::from(context.div_ceil(block_length)) * 4);
                let mut previous = None;
                for cache_block in 0..context / 16 {
                    let offset = selection_mask_offset(cache_block, block_length);
                    assert!(offset + 2 <= bytes);
                    assert!(previous < Some(offset));
                    previous = Some(offset);
                    let first_block = cache_block * 16 / block_length;
                    let last_block = (cache_block * 16 + 15) / block_length;
                    assert_eq!(offset / 64, u64::from(first_block / 16));
                    assert_eq!(offset / 64, u64::from(last_block / 16));
                }
            }
        }
        for block_length in [0, 1, 3, 6, 12, 32] {
            assert!(!selection_block_length_allowed(block_length));
        }
    }

    #[test]
    fn attention_batch_items_are_dealt_once_in_equal_ranges() {
        for (query_heads, kv_heads) in [(14, 2), (4, 4), (64, 1), (32, 8)] {
            for (chunks, tokens, n_shires) in [(1, 1, 1), (3, 5, 2), (2, 32, 32), (1, 128, 32)] {
                let mut counts = std::collections::HashMap::new();
                let mut lengths = Vec::new();
                let mut pairs_of_shires = 0;
                for shire in 0..n_shires {
                    let mut pairs = std::collections::HashSet::new();
                    for minion in 0..MINIONS_PER_SHIRE {
                        let items: Vec<_> = AttentionBatchItems::new(
                            shire,
                            minion,
                            chunks,
                            tokens,
                            query_heads,
                            kv_heads,
                            n_shires,
                        )
                        .collect();
                        lengths.push(items.len());
                        for item in items {
                            assert!(item.query_head < query_heads);
                            assert!(item.chunk < chunks && item.token < tokens);
                            *counts
                                .entry((item.query_head, item.chunk, item.token))
                                .or_insert(0) += 1;
                            pairs.insert((item.query_head / (query_heads / kv_heads), item.chunk));
                        }
                    }
                    pairs_of_shires += pairs.len();
                }
                assert_eq!(counts.len() as u32, query_heads * chunks * tokens);
                assert!(counts.values().all(|&count| count == 1));
                let (least, most) = (lengths.iter().min(), lengths.iter().max());
                assert!(most.unwrap() - least.unwrap() <= 1);
                // Contiguous ranges: each further shire adds at most one pair
                // that another shire also reads.
                assert!((pairs_of_shires as u32) < kv_heads * chunks + n_shires);
            }
        }
    }

    #[test]
    fn attention_batch_scores_follow_the_records() {
        let (query_heads, head_dim, last_positions, tokens) = (14, 64, 33, 5);
        let records = attention_batch_record_offset(ATTENTION_BATCH_RECORDS, head_dim);
        assert_eq!(records, 4096 * 6 * 64);
        assert_eq!(
            attention_batch_scores_offset(0, head_dim, last_positions),
            records
        );
        assert_eq!(attention_batch_score_bytes(last_positions), 3 * 64);
        assert_eq!(
            attention_batch_scores_offset(tokens * query_heads, head_dim, last_positions),
            attention_batch_workspace_bytes(query_heads, head_dim, last_positions, tokens)
        );
        assert_eq!(
            attention_batch_workspace_bytes(u32::MAX, 16, u32::MAX, 128),
            u64::MAX
        );
    }

    #[test]
    fn attention_chunks_cover_the_blocks() {
        assert_eq!(decode_attention_chunks(1000, 0), 1);
        assert_eq!(decode_attention_chunks(1, 1), 1);
        assert_eq!(decode_attention_chunks(16, 1), 1);
        assert_eq!(decode_attention_chunks(17, 1), 2);
        assert_eq!(decode_attention_chunks(1000, 1), 63);
        assert_eq!(decode_attention_chunks(1000, 2), 32);
        assert_eq!(decode_attention_chunks(1000, 63), 1);
        assert_eq!(decode_attention_chunks(1000, 100), 1);
    }

    #[test]
    fn attention_workspace_regions_tile_the_workspace() {
        for (query_heads, head_dim, context) in [(14, 64, 1024), (12, 128, 64), (1, 16, 16)] {
            let record_bytes = u64::from(decode_attention_record_lines(head_dim)) * 64;
            let mut end = 0;
            for head in 0..query_heads {
                let scores = decode_attention_scores_offset(head, head_dim, context);
                assert_eq!(scores, end);
                assert_eq!(scores % 64, 0);
                end = scores + u64::from(context) * 4;
                for chunk in 0..context / DECODE_BLOCK {
                    let record = decode_attention_record_offset(head, chunk, head_dim, context);
                    assert_eq!(record, end);
                    end = record + record_bytes;
                }
            }
            assert_eq!(
                end,
                decode_attention_workspace_bytes(query_heads, head_dim, context)
            );
        }
    }
}
