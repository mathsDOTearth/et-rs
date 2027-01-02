# Changelog

All notable changes to `et-llm-rs` and `et-llm-k-rs` are documented here. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
the crates use [Semantic Versioning](https://semver.org/spec/v2.0.0/). The two
crates are released together and share a version, which is independent of the
version of the ET-SoC-1 SDK crates (`et-abi`, `et-rs`, `et-k-rs`).

## [Unreleased]

The layout of packed weight matrices on the device has changed, so that the host
crate and the kernel image must both be of this version.

### Added

- Matrix-vector products divided between two cards within one launch. Each card
  computes the product with half of the columns, and the new operator
  `DECODE_OPERATOR_EXCHANGE_SUM` (`DecodeProgram::exchange_sum`) adds the partial
  sum of the other card, which the host carries while the kernels run
  (`ExchangeLink`, `ExchangePeer`). A program with exchanges is run by
  `ExchangeLink::run`.
- Decoders of which every layer is divided between two cards
  (`Decoder::with_exchange`, `Decoder::set_exchange_timeout`): each card holds
  half of the heads and of the feed-forward elements, and the partial sums of the
  attention, the Gated DeltaNet and the feed-forward network are exchanged
  within the program of a step. Mixtures of experts, the prediction layer and
  `DecodeSchedule::Launches` are refused.
- The example `divided_matvec`, which verifies the divided products on two cards,
  or on one with the host in place of the other, and measures the cost of an
  exchange and the size of matrix from which the division saves time.

### Changed

- The number of value heads of a Gated DeltaNet need not be a multiple of 16. The
  alpha and beta matrices have `DeltaNetShape::head_rows` rows, the number of
  value heads rounded up to a multiple of 16; the further rows are ignored.
- The row groups of packed weight matrices in every format begin an odd number of
  64-byte lines apart (`row_group_stride`), so that those read in step are spread
  over the channels and banks of the DRAM. Results are identical. On aifoundry3
  (32 shires) Qwen4-35B-A3B Q4_K_M needs 3.2 % fewer cycles per token, and its
  weights 0.6 % more memory. The environment variable `ET_LLM_ROW_SPREAD`
  (`none`, `line`, `bank`, `both`) at the build of both selects another distance
  for measurements.
- `q8_0_matrix_bytes`, `q4_k_matrix_bytes` and `q6_k_matrix_bytes` return the
  size of a matrix in the device layout, with this padding. The size of the
  tensor in the GGUF file is given by the new `q8_0_tensor_bytes`,
  `q4_k_tensor_bytes` and `q6_k_tensor_bytes`.

## [0.13.0] - 2027-01-01

Version 0.13.0, requiring the SDK crates at 0.7.1: the evaluation of a prompt
in batches of tokens, speculative decoding with the prediction layer of Qwen 4,
and decoders over a range of layers, for a model divided between cards. The
arguments of most operators of `decode-rs` have changed, so that the host crate
and the kernel image must both be of this version. Source changes are required
where a `DecoderWeights`, `DeltaNetShape`, `NgramShape`, `IndexerShape` or an
argument struct is written, and where `DecoderActivations::alloc` or
`swiglu_args` is called.

On aifoundry3 (32 shires), through et-llama, batches of 128 tokens raise the
prompt rate of Qwen4-35B-A3B Q4_K_M from 14.5 to 126.4 tokens/s, and that of
Qwen2.5 0.5B Q8_0 from 102.0 to 1333.3. Qwen 4 generates 13.2 tokens/s, and 14
to 19 with the proposals of its prediction layer, depending on the text.

### Added

- Matrix-matrix products over a batch of 1 to 128 tokens, in every weight
  format of the matrix-vector products (`DECODE_OPERATOR_MATMUL`,
  `MatmulArgs`, `DecodeLauncher::matmul`, `DecodeProgram::matmul`): each
  weight is read from DRAM and converted to f32 once for the batch, and
  multiplied by the activations of 16 tokens at a time with TensorFMA32. The
  vectors of the tokens may lie at any stride of whole lines
  (`TokenVectors`), and the addend may be absent, one vector for all tokens,
  one per token, or the output. The products are split over their columns
  under the policy of the matrix-vector products. On aifoundry3 (32 shires) a
  product for 16 tokens takes 7.8 to 12.1 times fewer cycles per token than the
  matrix-vector product, and one for 32 tokens 10.1 to 19.5 times fewer,
  depending on the format and shape, with the default prefetch lead of 2048
  bytes (`DEFAULT_MATMUL_PREFETCH_LEAD_BYTES`).
- `Decoder::step_batch`: the evaluation of several tokens of a prompt in one
  step, and `Decoder::with_batch_capacity`, which sizes the activations for it.
  The products of the model are matrix-matrix products over the batch, those of
  routed experts included; SwiGLU and the operators of `BatchOperator` are each
  one phase for all the tokens, as is attention. The selection of the positions
  of a sparse attention and the injection of an n-gram embedding run once per
  token. The logits are those of the last token. Verified in the emulator
  and on aifoundry3 through et-llama, where batches of 128 tokens raise the
  prompt rate of Qwen2.5 0.5B from 102.0 to 1333.3 tokens/s, of Qwen3.5 0.8B
  from 77.3 to 680.7 (726.2 in batches of 64, at a higher clock), and of Qwen 4
  35B-A3B from 14.5 to 126.4.
- Attention of a batch of 1 to 128 consecutive tokens in one phase, each token
  over the positions up to its own (`DECODE_OPERATOR_ATTENTION_BATCH`,
  `AttentionBatchArgs`, `AttentionBatchBuffers`, `attention_batch` of
  `DecodeLauncher` and `DecodeProgram`), after the keys and values of the whole
  batch have been written. The work is divided by key/value head and chunk of
  the positions before it is divided by token, so that a shire reads few of
  the keys and values and reuses them for many tokens. The outputs equal those
  of `attention` with the same division of the positions, bit for bit.
  `attention_batch_tokens` gives the number of tokens that a workspace admits.
  Verified in the emulator and on aifoundry3 (32 shires), where 32 tokens
  from position 513 take 2.9 to 5.9 times fewer cycles per token than one phase
  for each. `attention_batch_chunk_blocks` chooses the division of the
  positions under `AttentionSplitPolicy::Auto`.
- Products of a batch of 1 to 128 tokens with the matrices that their routing
  records select (`DECODE_OPERATOR_ROUTED_MATMUL`, `RoutedMatmulArgs`,
  `RoutedMatmulBuffers`, `routed_matmul` of `DecodeLauncher` and
  `DecodeProgram`, `DecodeLauncher::routed_matmul_tokens`), concatenated or
  summed over the slots as those of `routed_matvec`. The tokens are grouped by matrix, so that the
  weights of a matrix are read once for all the tokens that name it. The
  indices of a record must be distinct; a launch with a repeated index fails.
  On aifoundry3 the products of the experts of Qwen 4 take 3.2 to 3.7 times
  fewer cycles per token for 32 tokens than for one, and 5.1 to 5.7 times
  fewer for 64. `DecodeLauncher::set_routed_direct_tokens`
  (`RoutedMatmulArgs::direct_tokens`) selects matrix-vector products for the
  matrices that at most a given number of tokens name. The default of two
  (`DEFAULT_ROUTED_DIRECT_TOKENS`) takes 0.83, 0.72 and 0.85 of the cycles of
  the matrix-matrix products alone at 2, 3 and 4 tokens on aifoundry3.
- `BatchOperator`, with `DecodeLauncher::batch` and `DecodeProgram::batch`: the
  RMS normalisation, the rotation of a token's queries and keys with the
  addition to the caches, the router, the scaled SwiGLU, the normalisation and
  the gated sum of streams, the scaled SiLU, the short convolution, the delta
  rule and the gate, each over a batch of 1 to 128 tokens in one phase. The
  results equal those for the tokens one at a time, bit for bit, except those
  of the cooperative RMS normalisation, which a batch does not use. The `decode`
  example compares the two forms, and passes in the emulator and on aifoundry3.
- Steps whose last tokens can be withdrawn, for speculative decoding:
  `Decoder::with_capacity` with a `DecoderCapacity`, whose `trial_tokens` is the
  greatest number of tokens of such a step. `Decoder::step_trial` computes the
  logits after every token, and the next step may begin at any position within
  the last one. The delta rule of the Gated DeltaNet layers then defers its
  updates of the state matrices (`DeltaRuleDeferral`): their factors are
  recorded, take effect in the outputs at once, and are applied to the matrices
  by a later step, or by `Decoder::settle` before the state is copied.
- The multi-token prediction layer of Qwen 4 (`PredictionWeights`,
  `Decoder::with_prediction`, `Decoder::predict`), which proposes the token
  after the next from the embedding of the next and the residual of the
  decoder, or from the residual of its own last proposal (`PrecedingResidual`).
  It may be restricted to the first tokens of the vocabulary, whose rows are
  then the only ones of the output matrix that a proposal reads.
- Joined matrix-vector products: `DecodeProgram::matvec` and
  `DecodeProgram::routed_matvec` omit the barrier before a product that neither
  reads nor writes what the preceding products of the program write, nor writes
  what they read. The addend of a product may also be the output of the product
  immediately before it, as for the down projections of the shared expert and of
  the routed ones: the worker that writes a line of that output then raises a
  flag, which the worker of the same line of the sum awaits. The items of each product
  begin at the worker after the last item of the preceding one, so that workers
  that one product leaves idle serve the next. The outputs are unchanged, bit for
  bit. `DecodeLauncher::set_joined_products` disables the joining. In the
  per-phase cycle record the last product of a group accounts for the time to
  its barrier. The group `joined` of the `decode` example compares the products
  with and without the barrier. On aifoundry3 (32 shires), with the weights
  evicted before each run, the joined products take 0.92 of the cycles of the
  separate ones for the projections of a Gated DeltaNet layer of Qwen 4, 0.94
  for those of its attention and indexer, 0.82 for the router and the shared
  expert, and 0.92 for the down projections of the shared and the routed
  experts.
- Decoders over a range of the layers of a model, for a model divided between
  cards. A `DecoderWeights` whose `output` is `None` is a range that others
  follow: its steps leave the residual after its last layer in
  `DecoderActivations::residual`, from which the caller copies it to that of the
  next range. `AddAssign` for `LaunchProfile` sums the profiles of the ranges.
- SwiGLU over the vectors of several tokens (`swiglu_vectors` of
  `DecodeLauncher` and `DecodeProgram`), and `DecodeProgram::append`, which
  joins two programs.
- The feature `emu`, with which the `decode` example runs in the software
  emulator of the SDK, and an argument that selects the matrix-matrix
  products and SwiGLU over several vectors (`matmul`), the products of a batch
  with the matrices of its routing records (`routed`), the operators over a
  batch of tokens (`batch`), the attentions of a batch (`attention`) or the
  deferred updates of the delta rule and the indexer (`deferred`). The arguments
  `joined`, `divisions` and `distributions` select the groups described
  under those changes, and `programs` the programs of a mixture of experts and
  of a residual of several streams.

### Changed

- The partial sums of a matrix-vector product of more than
  `MATVEC_COMBINE_FAN_IN` (8) splits are combined in two levels, which shortens
  the serial chain of reads from L3 of a product of many splits. The order of
  summation, and hence the rounding of such a product, differs from before;
  products of at most 8 splits are unaffected.
- `MatvecSplitPolicy::Auto` accounts for the two-level combination, and
  thereby changes the splits of most products formerly divided into more than
  8: a 272 x 8192 product on 32 shires has splits of 208 columns in f16 and 256
  in Q8_0, in place of 432 and 416. In whole tokens on aifoundry3, splits of
  160 to 320 columns took 13 to 15 % fewer cycles than the former ones in f16,
  and between 11 % fewer and 1 % more in Q8_0. With the new default a token of
  Qwen 4 as a whole takes as many cycles as with the former splits, within the
  variation between runs. Matrix-matrix products retain
  the former splits, which `MatrixFormat::matmul_split_columns`,
  `MatvecSplitPolicy::matmul_split` and `DecodeLauncher::matmul_split_columns`
  give.
- `DecoderWeights::output` is an `Option<OutputWeights>`, which holds the
  `input` and the `projection` that were the fields `output_input` and
  `output`. A step that requires logits of a decoder without it fails with
  `Error::Limit` before the first launch.
- `decode_attention_chunk_blocks`, which divides the attention of one token
  under `AttentionSplitPolicy::Auto`, gives chunks of at least
  `sqrt(blocks / 12)` blocks, rounded to the nearest integer: at least 2
  from 27 blocks of 16 positions, where one block sufficed before if no worker
  received a second item. The outputs differ in rounding from those of the
  former division. On aifoundry3 (32 shires), over
  1000 positions, chunks of two blocks take 0.87 and 0.88 of the cycles of
  chunks of one in the shapes of the 0.5B- and 1.5B-parameter models. The group
  `divisions` of the `decode` example measures the division of other shapes.
- `MatvecArgs` has the fields `first_worker`, `links` and `line_flags`, and with
  it `RoutedMatvecArgs` grows. The matrix-vector products require the `decode-rs`
  of this version.
- `Decoder` issues the projections of the block indexer directly after those of
  the attention, and the first product of a shared expert directly after that of
  the router, so that they can be joined.
- `DeltaNetShape::ring_rows`: the number of rows of the ring of a Gated
  DeltaNet layer, previously `convolution_length`. A batch of `n` tokens
  requires at least `convolution_length + n - 1`.
- `NgramShape::ring_rows` and `IndexerShape::open_blocks`: the rows of the ring
  of the n-gram embedding and the blocks of open keys that the indexer retains,
  previously the span of the convolution and one block. They are to be larger
  where tokens can be withdrawn.
- `DeltaRuleArgs` and `IndexAppendArgs` have fields for the deferred updates and
  the open blocks. Both operators require the `decode-rs` of this version.
- `DecoderActivations::batch_capacity`, and the parameter `batch_capacity` of
  `DecoderActivations::alloc`.
- `swiglu_args` takes a number of vectors, and `SwigluArgs::vectors` replaces
  its reserved field. SwiGLU requires the `decode-rs` of this version.
- The arguments of the operators of `BatchOperator` have the number of tokens
  and the strides between their vectors: `RmsNormArgs`, `RopeAppendArgs`,
  `RouteArgs`, `ScaledSwigluArgs`, `StreamNormArgs`, `StreamSumArgs`,
  `ScaledSiluArgs`, `ShortConvolutionArgs`, `DeltaRuleArgs` and `GateArgs`. They
  require the `decode-rs` of this version, which rejects a count of zero. The
  functions that construct them are unchanged, and give those of one token.
- The normalisation and the sum of streams, the cooperative RMS normalisation,
  SwiGLU, the output gates, the gate of the n-gram embedding and the router
  evict, write back and request their lines with one strided cache operation per
  vector and one wait, in place of a wait for each line, and prefetch the lines
  that they read to L2, so that the misses overlap. The outputs are unchanged.
  Launched alone on aifoundry3, where the launch accounts for most of the
  time, the effect is small and not uniform: the normalisation of four streams
  takes 53.9 k cycles in place of 58.5 k with an addend and 50.8 k in place of
  50.5 k without, and that of 65 streams 86.8 k in place of 78.2 k.
- The flags with which a Minion announces a partial result to another
  (attention divided over positions, products split over columns, and
  `attention-rs`) are raised by a global atomic swap in L3 instead of a store
  and a write-back. A reader that polled the flag could evict its unmodified copy
  while the L1 cache of the writer held the new value. No data was lost, but the
  coherence checker of the emulator ended the run.

### Fixed

- The example `barrier_probe` requires the feature `host`, without which the
  examples of the crate did not build.

## [0.12.0] - 2026-12-28

Version 0.12.0, requiring the SDK crates at 0.7.0: the operators of Qwen 4,
namely the residual of several streams (hyper-connections), the injection of
an n-gram embedding, and sparse attention. They require the `decode-rs` of
this version, as does the attention, whose arguments have grown; those of the
other existing operators, and the programs of models with one residual stream,
are unchanged. Source changes are required where a `DecoderShape`,
`DecoderActivations`, `DecoderWeights`, `DecoderLayer`, `AttentionLayer` or
`DecodeAttentionBuffers` is written.

On aifoundry3 (32 shires) the `decode` example passes, and et-llama evaluates
Qwen4-35B-A3B Q4_K_M in agreement with its host reference: with an f32
key/value cache the logits differ by at most 2.2e-5 where attention reads
every position, and by at most 1.5e-5 where it reads 4 selected blocks. Over a
prompt of 2328 tokens, with the 512 blocks of the model, the 16 greedy choices
compared agree, and the logits differ by at most 1.25; noise of the order of
f32 rounding in the host reference alone causes differences of that size, by
altering the choice between experts of nearly equal router logits. It
generates 13.2 tokens/s after a short prompt and 12.5 after that of 2328
tokens, with an f16 cache.

### Added

- `DECODE_OPERATOR_STREAM_NORM` (`stream_norm`): RMS normalisation of each
  stream with its own weights, optionally after the addition of the output of
  the preceding part of a layer, weighted by `2 sigmoid(scale i_s)` for each
  stream `s`.
- `DECODE_OPERATOR_SCALED_SILU` (`scaled_silu`): `silu(scale x)`, in place or
  into another buffer.
- `DECODE_OPERATOR_STREAM_SUM` (`stream_sum`): the scaled sum of the streams,
  each times the sigmoid of its gates.
- `DecoderShape::streams` (`StreamShape`), `StreamMixer`, `ResidualInput` and
  `DecoderActivations::streams` (`StreamActivations`): decoders whose residual
  has several streams.
- `DECODE_OPERATOR_NGRAM_GATE` (`ngram_gate`): the gate of an n-gram embedding
  for each stream, the sigmoid of the signed square root of the scaled product
  of its normalised key and query, and the normalised gated value, which is
  written to a ring of the latest tokens.
- `DECODE_OPERATOR_NGRAM_INJECT` (`ngram_inject`): the addition of the gated
  value, and of the SiLU of a dilated causal convolution over the ring, to the
  streams. `NgramConvolution` gives the kernel, the dilation and the ring.
- `DecoderShape::ngram` (`NgramShape`), `DecoderLayer::injection`
  (`NgramInjection`) and `DecoderActivations::ngram` (`NgramActivations`):
  layers that begin with the injection of an embedding, which the caller
  writes to `NgramActivations::embedding` before each step.
- `DECODE_OPERATOR_INDEX_APPEND` (`index_append`, `IndexerShape`,
  `IndexAppendBuffers`): the state of a block indexer. The keys of the tokens
  of a block are kept until it is complete, then averaged, normalised and
  rotated to one block key; the query of the token is normalised by heads and
  rotated.
- `DECODE_OPERATOR_BLOCK_SCORES` (`block_scores`, `BlockSelectBuffers`): the
  score of each complete block, the sum over the query heads of the positive
  part of the product with the block key.
- `DECODE_OPERATOR_BLOCK_SELECT` (`block_select`): the masks of the positions
  of the `block_count` blocks of the greatest scores, the earlier of two equal
  ones first, and of the incomplete last block.
- `DecodeAttentionBuffers::selection` (`PositionSelection`): attention over
  the positions of such masks.
- `DecoderShape::indexer`, `AttentionLayer::indexer` (`IndexerLayer`) and
  `DecoderActivations::indexer` (`IndexerActivations`): decoders with sparse
  attention. Such a decoder may return to an earlier position only if that is
  the first of a block.
- `decode` example: the operators above, matrix-vector products with the
  shapes of the stream mixers of Qwen 4, two of its mixers and the injection
  of its n-gram embedding as one program each, attention over selected
  positions, and a sparse attention with its indexer as one program.

### Changed

- `DecoderShape` and `DecoderActivations` have the additional fields
  `streams`, `None` for a single stream, and `ngram`, and `DecoderLayer` the
  additional field `injection`, both `None` without an n-gram embedding.
- `DecoderShape`, `DecoderActivations` and `AttentionLayer` have the
  additional field `indexer`, and `DecodeAttentionBuffers` the additional
  field `selection`, all `None` for an attention that reads every position.
  `abi::DecodeAttentionArgs` grows from 96 to 112 bytes, so that a `decode-rs`
  of an earlier version must not be used with this host crate.
- `DecoderLayer::mixer_norm` and `feed_forward_norm`, and
  `DecoderWeights::output_norm`, are replaced by `mixer_input`,
  `feed_forward_input` and `output_input` of type `ResidualInput`. For a
  single stream, an address `norm` becomes `ResidualInput::Norm(norm)`.

## [0.11.0] - 2026-12-26

Version 0.11.0, requiring the SDK crates at 0.7.0: the operators of mixtures
of experts (Qwen3.6-35B-A3B). They require the `decode-rs` of this version; the
arguments of the existing operators are unchanged. Source changes are required
where a `DecoderShape` or `DecoderActivations` is written.

On aifoundry3 (32 shires) the `decode` example passes, and et-llama evaluates
Qwen3.6-35B-A3B Q4_K_M in agreement with its host reference: the logits differ
by at most 2.4e-5 over 45 positions with an f32 key/value cache. It generates
17.4 tokens/s with an f16 cache.

### Added

- `DECODE_OPERATOR_ROUTE` (`route` of `DecodeLauncher` and `DecodeProgram`,
  `RouterShape`): selects the experts of largest router logit and computes
  their weights, the softmax over all experts divided by its sum over those
  selected, with the sigmoid of the gate of a shared expert if there is one.
  The result is a routing record of `abi::ROUTING_BYTES` bytes, of at most
  `abi::ROUTING_SLOTS` experts, the shared one included.
- `DECODE_OPERATOR_ROUTED_MATVEC` (`routed_matvec`, `MatrixArray`,
  `RoutedCombination`, `RoutedMatvecBuffers`): a matrix-vector product whose
  matrix is composed, on the device, of those that a routing record selects
  from an array of constant stride. The outputs of the matrices are either
  concatenated (gate and up projections) or summed (down projections, each
  applied to its own part of the input). The weight formats, the column split
  and the L2 prefetch are those of the ordinary product.
- `DECODE_OPERATOR_SCALED_SWIGLU` (`scaled_swiglu`): SwiGLU of several
  vectors, each multiplied by a scale read from the device.
- `Decoder` evaluates mixtures of experts (`FeedForward::Mixture`,
  `MixtureLayer`, `SharedExpert`, `MixtureShape`), in some or all layers of a
  model.
- The `decode` example checks the three operators, separately and as the
  mixture of a 35B-parameter model in one program.

### Changed

- `DecoderShape` gains `mixture`, `None` for a model without mixtures;
  `feed_forward_length` may be zero if every layer has a mixture.
- `DecoderActivations` gains `mixture`.
- The automatic split of matrix-vector products includes those of exactly
  `MATVEC_SATURATION_GROUPS` (512) row groups, such as the gate and up
  projections of eight experts of length 512: 141 k cycles in two splits,
  against 177 k to 183 k unsplit.
- The `decode` example reports each largest error also as a fraction of its
  tolerance.

## [0.10.0] - 2026-12-24

Version 0.10.0, requiring the SDK crates at 0.7.0: the operators of the hybrid
layers of Qwen3.5 (Gated DeltaNet and attention with a gated output), and a
`Decoder` whose layers each have one of several token mixers. The arguments of
the existing operators are unchanged, but the new operators require the
`decode-rs` of this version. Source changes are required where a
`DecoderShape`, `DecoderLayer` or `DecoderWeights` is written, and where
`DecoderActivations::attention`, `qkv_products` or `QkvProduct` is used.

### Added

- `DECODE_OPERATOR_SHORT_CONVOLUTION` (`short_convolution` of
  `DecodeLauncher` and `DecodeProgram`, `ConvolutionShape`,
  `pack_convolution_kernel`): the causal depthwise convolution of the
  projections of the latest tokens, followed by SiLU. The history is a ring
  of rows, into which the matrix-vector product of a token writes directly,
  so that it is never copied; a row may be longer than the channels
  convolved and hold the other projections of the token.
- `DECODE_OPERATOR_DELTA_RULE` (`delta_rule`, `DeltaRuleShape`,
  `DeltaRuleBuffers`): one token of the gated delta rule of Gated DeltaNet,
  with any whole number of value heads for each key head. Retrieval and
  update take two passes over an f32 state laid out by groups of 16 rows
  (`abi::delta_rule_state_index`), with a rolling L2 prefetch of the state
  (`DecodeLauncher::set_delta_rule_prefetch_lead_bytes`, initially 2 KB). At
  position 0 the state is not read, so that a sequence begins without a
  reset.
- `DECODE_OPERATOR_GATE` (`gate`, `GateActivation`, `GateNorm`,
  `GateBuffers`): the product of a vector and the SiLU or the sigmoid of a
  gate, the vector optionally RMS-normalised by heads in the same pass.
- `Decoder` evaluates Gated DeltaNet layers (`TokenMixer::DeltaNet`,
  `DeltaNetLayer`, `DecoderShape::delta_net`) and attentions with a gated
  output (`AttentionLayer::output_gate`), mixed in one model. A model with
  recurrent layers must be given consecutive positions from zero.
- The `decode` example checks the three operators, the state after every
  token included, separately and as the phases of one program, and compares
  the prefetch leads of the state.
- The `attention_timing` example and the features `attention-timing` and
  `attention-late-chunk` of `et-llm-k-rs`: a diagnostic of sporadically slow
  attentions over a long context. The features are off by default and leave
  the ordinary image unchanged.

### Changed

- `DecoderLayer` holds the token mixer (`TokenMixer`) and the feed-forward
  network (`FeedForward`) of the layer as enums, both `#[non_exhaustive]`,
  in place of the fields of the Llama form, which move to `AttentionLayer`
  and `FeedForward::Dense`; `attention_norm` becomes `mixer_norm`.
- `DecoderShape` gains `delta_net`, `None` for a model without recurrent
  layers.
- `DecoderActivations::attention` becomes `mixed`.
- `qkv_products` and `QkvProduct` become `adjacent_products` and
  `RowsProduct`, over any list of matrices of one column count.

### Fixed

- Workers waiting for the flag of a late chunk polled it without a pause,
  which could delay the shire computing that chunk. Attention over a long
  context sporadically took up to hundreds of millions of cycles, with correct
  results. A diagnostic image that starts one chunk late in half of the
  launches stalled in 62 of 288 launches with f32 caches under continuous
  polling, and in none of 288 with a pause of 1024 cycles between polls. A
  worker now pauses between polls for a quarter of the time already waited, up
  to 1024 cycles, in the decode attention, the split matrix-vector products
  and the fused attention. The present form gave no stall in 672 late launches
  and left the cycles of ordinary launches unchanged. Continuous polling in
  the same image did not stall either, for a reason not established, so the
  effect of the present form is inferred from the test of the fixed pause.

### Performance

Measured on aifoundry3 with 32 shires, in `et-llama-rs` with f16 key/value
caches and one program per token. The logits agree with those of the host
reference within 1.1e-3 (0.8B) and 5.5e-4 (4B).

| Model | Generation | Program phases per token |
|---|---|---|
| Qwen3.5 0.8B Q8_0 | 59.5 tokens/s | 254 |
| Qwen3.5 4B Q8_0 | 13.8 tokens/s | 338 |

The firmware varies the Minion clock with power and temperature: the boot
frequency is 600 MHz, and three runs on the 4B averaged at least 766 to 791 MHz.
Cycles and bytes per cycle are therefore comparable only between launches of
similar clock.

## [0.9.0] - 2026-12-23

Version 0.9.0, requiring the SDK crates at 0.7.0: key/value caches in f16,
which halve the memory of the caches and the bytes that attention reads,
and a faster attention over long contexts, by a value loop over four output
lines per pass, one prefetch per shire of each line, and value rows
requested with the output rather than with the scores. The caches remain
f32 unless `HeadShape::cache_format` selects `KvCacheFormat::F16`. Four
faults are corrected, among them wrong results from a `DecodeProgram` run
more than once. `DecodeAttentionArgs` grows from 88 to 96 bytes, so
`decode-rs` and the host crate must be of the same version. Source changes
are required where a `HeadShape` literal is written, which must give
`cache_format`, and where a `match` covers one of the format and policy
enums, which are now `#[non_exhaustive]`.

### Added

- f16 key/value caches: `KvCacheFormat` (`F32`, the default, or `F16`)
  selects the element format of a layer's caches, which halves their bytes
  and the bytes that attention reads per position. An f16 element is the
  f32 value rounded to nearest even with subnormal results flushed to a
  zero of the same sign (`abi::f16_bits_flushed_from_f32_bits`, integer
  code shared by the host and `decode-rs`). The f16 layouts keep the f32
  blocks: `abi::key_cache_f16_index` and `abi::value_cache_f16_index` place
  the 16 elements of a key dimension of a block, and of a group of 16 value
  dimensions, in 32 bytes, word `i` holding element `i` in its low half
  and element `8 + i` in its high half, so that one load, one shift and
  two FCVT.PS.F16 conversions give the f32 registers of the f32 layout;
  `abi::kv_cache_f16_bytes` gives the size. `KvCacheFormat::round` is the
  value as stored, for host references.
- `DECODE_OPERATOR_ROPE_APPEND` with an f16 cache appends a key line (two
  dimensions, each rotated with its own pair) per unit, and a value line of
  32 dimensions, or the whole row when `head_dim` is not a multiple of 32;
  `DECODE_OPERATOR_ATTENTION` reads either format, with the prefetch
  advanced in proportion.
- The `decode` example checks the f16 caches bit for bit after ROPE_APPEND
  (among them a head dimension of 80), attention over f16 caches under
  several divisions, and the prefetch leads with f16 caches at long
  contexts, among them the 32:8, `head_dim` 128 shape of Llama 3.1 8B at
  4000 of 4096 positions, which is also timed with f32 caches.
- The scope of the attention prefetch: `AttentionPrefetchScope`
  (`EveryHead`, the behaviour of 0.8.0, or `FirstHead`), set by
  `DecodeLauncher::set_attention_prefetch_scope`. With `FirstHead` only
  the item of the first query head of each group issues the L2 prefetch
  of the keys and values; the items of the group's other heads read the
  same lines on the same shire, so each line is requested once per shire
  rather than once per Minion of the group.
- The placement of the value prefetch: `AttentionValuePrefetch`
  (`WithScores`, the behaviour of 0.8.0, or `WithOutput`), set by
  `DecodeLauncher::set_attention_value_prefetch`. With `WithOutput` the
  value rows are requested ahead of the value loop rather than during the
  scores, so that a long context does not request every value line of the
  shire before the first is used.
- The `decode` example times the prefetch scopes and value placements at
  several leads.

### Changed

- `KvCacheFormat`, `MatvecSplitPolicy`, `AttentionSplitPolicy`,
  `AttentionPrefetchScope` and `AttentionValuePrefetch` are
  `#[non_exhaustive]`, so that variants can be added in minor releases; a
  `match` over one of them outside the crate requires a wildcard arm.
- `HeadShape` gains the field `cache_format`, which every literal must
  now give; `HeadShape::cache_bytes` follows the format.
- The `reserved` field of `RopeAppendArgs` and of `DecodeAttentionArgs`
  becomes `cache_format` (`DECODE_CACHE_F32` or `DECODE_CACHE_F16`); the
  sizes of the arguments are unchanged, and a value of zero keeps the f32
  caches, so arguments built by 0.8.0 keep their meaning. `decode-rs`
  rejects any other value.
- `DecodeAttentionArgs` grows from 88 to 96 bytes, gaining
  `prefetch_scope` (`DECODE_ATTENTION_PREFETCH_EVERY_HEAD`, zero, or
  `DECODE_ATTENTION_PREFETCH_FIRST_HEAD`) and `value_prefetch`
  (`DECODE_ATTENTION_VALUES_WITH_SCORES`, zero, or
  `DECODE_ATTENTION_VALUES_WITH_OUTPUT`), so `decode-rs` and the host
  crate must be of the same version. `decode-rs` rejects any other value
  of either field.
- The launcher's attention prefetch scope defaults to `FirstHead`. On
  aifoundry3 it took 0.93 of the cycles of `EveryHead` for the 32:8,
  `head_dim` 128 shape at 4000 positions with f16 caches, 0.97 with f32
  caches, and 0.97 to 1.00 on the shapes of Qwen2.5 0.5B and 1.5B, never
  more.
- The launcher's value prefetch defaults to `WithOutput`. On aifoundry3,
  with the new value loop, the scope `FirstHead` and a lead of 512 bytes,
  it took 0.81 of the cycles of `WithScores` for the 32:8, `head_dim` 128
  shape at 4000 positions with f16 caches (324,565 against 398,829, about
  50 bytes a cycle) and 0.90 with f32 caches, 0.94 to 1.00 on the shapes
  of Qwen2.5 0.5B and 1.5B at 1000 positions, and 1.01 to 1.02 at 32 to
  100 positions. Against the defaults of 0.8.0 (`EveryHead`, `WithScores`, the
  former value loop) the f16 attention of that shape takes 0.74 of the
  cycles.
- The value loop of `DECODE_OPERATOR_ATTENTION` accumulates four output
  lines of 16 dimensions per pass over the positions, the remainder one
  line at a time, rather than one line per pass. Each value line is then
  loaded once per item rather than once per output line it holds, so an
  f16 cache, whose value line holds two output lines, halves the value
  misses of L1 rather than leaving them unchanged. Without prefetch, the
  32:8, `head_dim` 128 shape at 4000 positions took 0.78 of the cycles of
  0.8.0 with f16 caches and 0.65 with f32 caches.
- `decode::f16_bits_from_f32` and `decode::f16_bits_flushed` delegate to
  the integer conversions of the ABI; their results are unchanged.

### Fixed

- A `DecodeProgram` run more than once launched every run under the epochs
  assigned when its phases were appended. The flags left in the workspace
  by the first run then satisfied the combining workers of the next, which
  could read partial results before they were recomputed and return wrong
  results without an error. Each run now gives every split matrix-vector
  product and split attention a fresh epoch. Programs built anew for each
  run, as `Decoder` builds them, were not affected.
- `attention::attention_args`, and with it `attention::attention`, accepted
  zero addresses and overlapping buffers, and extents that overflow 64
  bits. An output over K or V, or a workspace over any other buffer, was
  then overwritten while in use, giving wrong results without an error.
  These arguments are now rejected with `Error::Limit`. The output may
  still coincide with Q, and Q, K and V may overlap one another.
- Buffer sizes that exceed 64 bits wrapped to small values in release
  builds, so that the argument builders of `decode` accepted shapes no
  buffer can hold, and panicked in debug builds. The size functions
  (`MatrixFormat::matrix_bytes`, `HeadShape::cache_bytes`,
  `HeadShape::qkv_elements`, `HeadShape::attention_workspace_bytes`,
  `AttentionShape::q_elements` and `kv_elements`, and those of `abi`
  beneath them) now saturate, and the builders reject such shapes with
  `Error::Limit`. No size that fits in 64 bits changes.
- `DecodeLauncher::new` evicts the workspace of the split matrix-vector
  products once, as it already did that of the cooperative normalisations,
  and `Decoder::new` that of the split attentions. A dirty line left at
  those addresses by an earlier process could otherwise have been written
  back over the partial results; this has not been observed. Callers that
  allocate an attention workspace themselves are to evict it once with
  `DecodeLauncher::evict`.

## [0.8.0] - 2026-12-22

Version 0.8.0, requiring the SDK crates at 0.7.0: a per-phase cycle
record of the program operator, which attributes the cycles of a decoding
step to each phase with its operator and matrix shape, and split policies
per matrix shape, with `MatvecSplitPolicy::LastRound`, which splits only
the last, partial round of a product. `ProgramArgs` grows from 24 to 32
bytes, so `decode-rs` and the host crate must be of the same version.
`DecodeLauncher::matvec_whole_groups` takes the columns as well as the
rows, and the new variant of `MatvecSplitPolicy` breaks exhaustive
matches over it. The default policies are unchanged: in the gate and up
projections of Llama 3.1 8B and Qwen2.5 1.5B, the best alternative found
(2 splits of 2048 columns in 8B) shortened the phase by 2.1 per cent and
the token by 0.7 per cent.

### Added

- A per-phase cycle record of the program operator: `ProgramArgs` gains
  `phase_record`, the device address of one entry (phase count and cycles,
  16 bytes) per phase index of the program, to which worker 0 adds the
  cycles of each phase from its start to its exit from the barrier that
  follows it. `program_phase_record_bytes` and
  `program_phase_record_offset` give the size and layout of the record.
  `ProgramArgs` grows from 24 to 32 bytes, so `decode-rs` and the host
  must be built from the same version.
- `DecodeLauncher::set_phase_profile` and `DecodeLauncher::phase_profile`
  enable the phase record and return its totals; `clear_profile` clears
  it with the operator record.
- `MatrixShape` (format, rows and columns of the weights of a
  matrix-vector product), and `DecodeProgram::matrices`, the shape of each
  phase that is a matrix-vector product.
- `Decoder::program`, the program of one step, and
  `Decoder::set_phase_profile` and `Decoder::phase_profile`, which return
  the totals of each phase index with its operator and matrix shape
  (`StepPhaseTotal`).
- The barrier probe reruns the program with the phase record and checks
  that it holds one phase per index and that its cycles sum to those of
  the operator record.
- `MatvecSplitPolicy::LastRound(columns)`: the row groups of the full
  rounds whole, as under `Auto`, and those of the last, partial round in
  splits of `columns`, whether or not their items fit in one round (28672
  x 4096 in 4 splits of 1024 columns: one whole row group and three
  quarters per worker on 32 shires). `MatvecSplitPolicy::split` gives the
  whole row groups and split width of any policy.
- Split policies per shape: `DecodeLauncher::set_matvec_split_override`,
  `matvec_split_overrides` and `matvec_split_policy_of`. An override
  applies to the products of its shape in every format, in launches and in
  the programs built after it is set.

### Changed

- `DecodeLauncher::matvec_whole_groups` takes the columns as well as the
  rows, since the policy may depend on the shape.
- The decode example checks `LastRound` products (Q4_K and Q6_K, 28672 x
  1024 in 4 splits of 256 columns) and times 28672 x 4096 with
  `LastRound(1024)` beside the swept widths.
- The decode example times the Q4_K and Q6_K products of the Llama 3.1 8B
  shapes (4096 x 4096, 1024 x 4096, 28672 x 4096 and 4096 x 14336) in both
  formats, in split-width sweeps and in the prefetch comparison, so that
  the bytes per cycle of the two formats compare shape for shape. The
  prefetch comparison uses leads of 0, 512, 1024 and 2048 bytes (from 0,
  1024, 2048 and 4096), and timings report bytes per cycle besides GB/s.

## [0.7.0] - 2026-12-22

Version 0.7.0, requiring the SDK crates at 0.7.0: the Q4_K and Q6_K
matrix-vector products, for GGUF K-quant weights uploaded in their stored
size (0.5625 and 0.8203125 bytes per weight), and the work distribution
and memory traffic of the decoding step: whole row groups in split
products, a cooperative RMS normalisation, attention split over blocks of
positions, the QKV projection of mixed-format layers in the stored
formats, and rolling L2 prefetches of the weights and of the key/value
cache. `decode-rs` gains operators 11 and 12, and `MatvecArgs`,
`RmsNormArgs` and `DecodeAttentionArgs` change size, so it and the host
crate must be of the same version. `MatvecArgs::reserved` is renamed
`prefetch_lead_bytes` and `DecoderLayer::qkv` is replaced by `query`,
`key` and `value`. The launcher prefetches the key/value cache by default
(lead 512 bytes) and the weights only on request.

### Added

- **`et-llm-k-rs`**: `DECODE_OPERATOR_MATVEC_Q4_K` (code 11) and
  `DECODE_OPERATOR_MATVEC_Q6_K` (code 12) in `decode-rs`: the
  matrix-vector products of GGUF Q4_K and Q6_K matrices, with the addend,
  column splits (multiples of 256) and program phases of `MATVEC_F16`. The
  partial sums, in the new module `kquant`, follow the factorisation of
  llama.cpp: per row, `d sum sc A - dmin sum m X` for Q4_K and `d sum sc A`
  for Q6_K, with `A` the sum of the quantised values times the inputs over
  a sub-block or scale group and `X` that of the inputs. Values, scales and
  minima are extracted by shifts and converted exactly by FCVT.PS.PW; the
  loads run one 64-byte entry ahead, as in the Q8_0 product.
- **`et-llm-rs`**: the ABI of the two products (`DECODE_OPERATOR_MATVEC_Q4_K`,
  `DECODE_OPERATOR_MATVEC_Q6_K`, `q4_k_matrix_bytes`, `q6_k_matrix_bytes`
  and the layout functions `q4_k_quant_byte_offset`,
  `q4_k_chunk_word_offset`, `q6_k_scale_byte_offset`,
  `q6_k_quant_word_offset` and `q6_k_factor_byte_offset`); the packing
  functions `pack_q4_k_matrix` and `pack_q6_k_matrix`, which keep the
  stored size (0.5625 and 0.8203125 bytes per weight) and bias the f16
  factors by `2^10` so that subnormal factors are converted exactly; the
  reference functions `q4_k_scale_min`, `q4_k_block_value`,
  `q6_k_block_quant` and `q6_k_block_value`; `MatrixFormat::Q4_K` and
  `Q6_K`, `DecodeOperator::MatvecQ4_K` and `MatvecQ6_K`, and
  `DeviceMatrix::q4_k` and `q6_k`.
- **`et-llm-rs`**: Q4_K and Q6_K cases and split-width sweeps in the
  `decode` example, over the shapes of 1.5B-parameter and 8B-parameter
  models.
- **`et-llm-rs`**: whole row groups. A product of more row groups than
  workers computes the row groups of its complete rounds over every column
  and splits only those of the last, partial round, which otherwise occupy
  a fraction of the workers for the time of a full round. `MatvecArgs`
  gains `whole_groups` (and a reserved word), `MatvecSplit` gains
  `whole_groups`, and `matvec_whole_groups` and
  `DecodeLauncher::matvec_whole_groups` give the number chosen by the
  automatic policy: whole rounds of the workers. On aifoundry3 the 96 row
  groups after the 1024 of the first round of the 17920 x 1536 Q4_K
  product (the gate and up projection of Qwen2.5 1.5B) cost 80k of its
  274k cycles unsplit; with whole groups the product takes 231k cycles
  (Q6_K: 268k against 315k unsplit and 302k for the best even split).
- **`et-llm-k-rs`**: the cooperative RMS normalisation of one vector out
  of place. Only the shires that hold an output line take part; Minion `m`
  of each sums the squares of input lines `m, m + 32, ..` into a line of a
  workspace, and after a shire-local barrier (FLB counter
  `RMS_NORM_FLB_SHIRE` and a credit to every Minion of the shire) each
  Minion with output lines adds the 32 partial sums of its shire in Minion
  order. Each worker thus misses on one input line in 32 rather than on
  every line. On aifoundry3 single launches of the normalisation take
  44.6k cycles for 1536 elements (76.7k with each worker reading the whole
  input), 47.6k for 896 (59.9k) and 50.7k for 4864 (140.0k), against about
  37k for a launch of negligible work: about 8k cycles of work in place of
  40k for the width of Qwen2.5 1.5B, of which each token has 57 phases.
- **`et-llm-rs`**: `RMS_NORM_FLB_SHIRE`, `rms_norm_workspace_bytes`,
  `rms_norm_partial_offset` and `cooperative_rms_norm_args`; the
  `DecodeLauncher` allocates the workspace and uses it for single vectors
  out of place, in launches and in programs, unless
  `DecodeLauncher::set_cooperative_rms_norm(false)` selects the former
  normalisation. The `decode` example times both.
- **`et-llm-k-rs`**: attention split over positions in
  `DECODE_OPERATOR_ATTENTION`. The positions are divided into chunks of
  whole blocks of 16, and each pair of a query head and a chunk is one item:
  the item publishes its maximum, sum and unnormalised output in a record of
  the workspace, written back to L3 under the launch epoch, and the worker
  of item `(h, c)` then combines output lines `c, c + S, ..` of head `h`
  from the `S` records, rescaling incrementally to the running maximum. The
  scale is now applied to each block of scores rather than to the query.
  One chunk reproduces the former computation, writing the output
  directly. On aifoundry3 single launches over 1000 of 1024 cached
  positions take 174.9k cycles for 12:2 heads of dimension 128 (the shape
  of Qwen2.5 1.5B), against 3405.6k unsplit, and 128.7k for 14:2 heads of
  dimension 64, against 1766.4k; at 32 positions the 12:2 shape takes
  107.4k against 154.0k, and 32:8 heads of dimension 128 at 100 positions
  110.6k against 400.3k. Chunks of two or four blocks were slower than the
  single-block chunks of the automatic policy (193.4k and 131.0k, 166.6k at
  1000 positions). In `et-llama`, Qwen2.5 1.5B Q4_K_M generates 40.4
  tokens/s against 38.1, attention taking 1.58M cycles per token against
  2.16M within prompts of about 32 positions.
- **`et-llm-rs`**: `decode_attention_chunks`,
  `decode_attention_record_lines`, `decode_attention_scores_offset`,
  `decode_attention_record_offset`, `decode_attention_pairs_per_shire` and
  the item iterator `DecodeAttentionItems`; `AttentionSplitPolicy`,
  `decode_attention_chunk_blocks` (the automatic policy: the fewest blocks
  per chunk for which no worker receives a second item) and
  `split_decode_attention_args`; `DecodeLauncher::attention_split_policy`
  and `set_attention_split_policy`, applied to launches and to program
  phases, each under a fresh epoch. The `decode` example times each
  attention shape split and unsplit, and adds the shapes of Qwen2.5 1.5B
  (12:2, head dimension 128) at 32 and 1000 positions.
- **`et-llm-rs`**: `qkv_products` and `QkvProduct` in `decoder`: the
  matrix-vector products by which `Decoder` computes the QKV projection of
  a layer, one for each maximal run of the query, key and value matrices
  in which each matrix has the format of its predecessor and begins where
  the packed rows of its predecessor end.
- **`et-llm-k-rs`**: stream probe modes `MATVEC_PREFETCH_L1`,
  `MATVEC_PREFETCH_L2` and `MATVEC_PREFETCH_L3` (codes 8 to 10): the
  matrix-vector loop with PrefetchVA (CSR 0x81F) of the lines `lead_bytes`
  ahead, two lines per block of four columns to L1 or 16 lines per 1 KB to
  L2 or L3, one or two streams per Minion. The tensor error status is
  recorded in these modes, since a prefetch of uncacheable or unreadable
  memory sets its bit 7. On aifoundry3 (32 shires, 64 KB per stream) one
  stream reads 0.65-0.71 B/cycle with L2 prefetch (lead 1 KB) against
  0.29-0.31 for the matrix-vector loop, 0.40-0.45 with L3 and 0.34-0.39
  with L1 (lead 256 bytes); no tensor error was recorded. The aggregate
  peaks at 103.3 B/cycle with 256 streams (two per Minion on 128 Minions)
  against 97.3 for the matrix-vector loop with 1024, but with 1024 or more
  streams L2 prefetch lowers it to 46-94 B/cycle, with very unequal
  stream durations. With 16 KB and 4 KB streams, closer to the shares of the
  decoder, one stream reads 0.56-0.63 and 0.40-0.47 B/cycle (lead 1 KB)
  against 0.27-0.30 and 0.24-0.27, and with 512 or 1024 streams the
  aggregate is 47-98 B/cycle against 41-74 (4 KB streams: 62-87 against
  55-74, higher in every configuration).
- **`et-llm-rs`**: `STREAM_PROBE_MATVEC_PREFETCH_L1`,
  `STREAM_PROBE_MATVEC_PREFETCH_L2`, `STREAM_PROBE_MATVEC_PREFETCH_L3`,
  `STREAM_PROBE_PREFETCH_L1_LINES`, `STREAM_PROBE_PREFETCH_LINES` and
  `stream_probe_prefetch_bytes`; `STREAM_PROBE_MODES` is 11. The
  `stream_probe` example sweeps the new modes as `prefetch-l1` (leads 256
  and 512 bytes), `prefetch-l2` and `prefetch-l3` (leads 1, 4 and 16 KB),
  and reports the first nonzero tensor error status.
- **`et-llm-k-rs`**: a rolling L2 prefetch of the weights in the
  matrix-vector products of every format. With a nonzero lead, each worker
  requests the lines of its item by PrefetchVA (CSR 0x81F) to L2, in
  prefetches of up to 16 lines, so that before each four-column block
  (f16), group block (Q8_0), 576-byte chunk (Q4_K) or quarter super-block
  (Q6_K) the lines up to at least the lead beyond its start have been
  requested; the first lead is requested at the start of the item. The
  worker never waits for a prefetch. The stream probe showed a lead of 1
  to 4 KB to raise the aggregate rate of 4 and 16 KB streams at full
  occupancy (4 KB streams: 62-87 B/cycle against 55-74). `isa` gains
  `prefetch_va` and `PREFETCH_MAX_LINES`, which the stream probe now uses.
  Since each prefetch is of 16 lines, a lead `L` keeps between `L` and
  `L + 1024` bytes requested ahead of the loads. On aifoundry3, in the
  decode example (median of three runs, interleaved), a lead of 1 KB
  takes 0.930 of the cycles without prefetch for Q4_K 17920 x 1536 (195.4k
  against 210.1k), 0.953 for 8960 x 1536, 0.973 for 1536 x 8960, 0.955 for
  Q6_K 256 x 1536, 0.981 for Q8_0 9728 x 896 and 0.870 for f16 896 x 896,
  but 1.018 for Q6_K 1536 x 8960 and 1.110 for f16 9728 x 896. A lead of
  2 KB is slower than one of 1 KB in 8 of the 11 products, and one of 4 KB
  in 10.
  In `et-llama`, with Qwen2.5 1.5B Q4_K_M and the haiku prompt, leads of
  256, 512 and 1024 bytes take 12.57M, 12.56M and 12.57M cycles per token
  against 12.74M without prefetch (0.986 at 512: 42.8 tokens/s against
  42.2), and 2048 bytes 12.89M. The launcher's default remains zero.
- **`et-llm-rs`**: `MatvecArgs::prefetch_lead_bytes` and
  `MATVEC_PREFETCH_LINES`; `DecodeLauncher::matvec_prefetch_lead_bytes`
  and `set_matvec_prefetch_lead_bytes`, which set the lead of the
  launcher's products (launched or in programs), zero by default.
- **`et-llm-rs`**: a prefetch comparison in the `decode` example: products
  of each format under the launcher's split policy, without prefetch and
  with leads of 1, 2 and 4 KB, interleaved over three repeats, each run
  checked, reporting the minimum, median and maximum cycle counts of each
  lead.
- **`et-llm-k-rs`**: an L2 prefetch of the key/value cache in
  `DECODE_OPERATOR_ATTENTION`. With a nonzero lead, each item, after
  invalidating its keys and values, requests them by PrefetchVA to L2 in
  prefetches of 16 lines: before each group of 16 dimensions of a key
  block (1 KB of keys), the keys to at least the lead beyond the group and
  the values to the same offset from the item's first value row. The key
  and value bytes of an item are equal but for a final partial block, so
  the values, read only after the scores, are requested during the score
  pass; the remainder is requested when the scores are complete. The
  rolling prefetch of the matrix-vector products moves to the module
  `prefetch` as `RollingPrefetch`, shared by both operators. On
  aifoundry3, in the decode example (median of three runs, interleaved),
  a lead of 512 bytes takes 0.688 of the cycles without prefetch for 12:2
  d 128 at 32 positions (72.6k against 105.6k, a launch included), 0.809
  at 1000, 0.781 for 14:2 d 64 at 37, 0.867 at 1000 and 0.707 for 32:8
  d 128 at 100; leads of 1 and 2 KB are within 0.02 of it. In `et-llama`,
  with Qwen2.5 1.5B Q4_K_M and the haiku prompt, leads of 256 to 1024
  bytes reduce the attention phases from 1.56M to 0.82M cycles per token
  and the token from 12.46M to 11.71M cycles (0.940: 45.9 tokens/s against
  43.0); 2048 bytes 11.72M.
- **`et-llm-rs`**: `DecodeAttentionArgs::prefetch_lead_bytes`;
  `DecodeLauncher::attention_prefetch_lead_bytes` and
  `set_attention_prefetch_lead_bytes`, which set the lead of the
  launcher's attentions (launched or in programs), initially
  `DEFAULT_ATTENTION_PREFETCH_LEAD_BYTES` (512); zero disables the
  prefetch.
- **`et-llm-rs`**: an attention prefetch comparison in the `decode`
  example: shapes of the 0.5B- and 1.5B-parameter models at 32 to 37 and
  at 1000 positions, and 32:8 d 128 at 100, under the launcher's split
  policy, without prefetch and with leads of 512 bytes, 1 KB and 2 KB,
  interleaved over three repeats, each run checked.

### Changed

- **`et-llm-rs`**: `DECODE_OPERATORS` is 13, so `PROGRAM_RECORD_BYTES`
  grows accordingly; `decode-rs` and the host crate must be of the same
  version.
- **`et-llm-rs`**: `MatvecArgs` is 72 bytes; the workspace of a split
  product covers its split row groups only, and the split policy
  (`matvec_split_columns`, `MatrixFormat::split_columns`) considers only
  the row groups after the whole ones, so that products of at least one
  row group per worker, formerly always unsplit, have their last round
  split.
- **`et-llm-rs`** (breaking): `MatvecArgs::reserved` is renamed
  `prefetch_lead_bytes`; `matvec_args` sets it to zero, as before.
- **`et-llm-rs`**: `RmsNormArgs` is 56 bytes, with the workspace address
  as its last field (zero selects the normalisation without it).
- **`et-llm-rs`**: `DecodeAttentionArgs` is 88 bytes, gaining
  `chunk_blocks` (zero for one chunk), `epoch`, `prefetch_lead_bytes` and
  a reserved word, which `decode-rs` requires to be zero;
  `decode_attention_args` leaves the positions unsplit and sets the lead
  to zero.
  `decode_attention_worker` takes the chunk and the number of chunks, and
  places the query heads of a key/value head and chunk on whole groups of
  Minions of one shire. The workspace of each head holds the scores of
  every position followed by one record of `head_dim / 16 + 2` lines for
  each block of 16 cache positions, in place of the scaled query and the
  scores, so `decode_attention_workspace_bytes` is larger.
- **`et-llm-k-rs`**: in a split product, the first `whole_groups` items of
  `MATVEC_*` are whole row groups, and workspace slots are indexed from the
  first split row group.
- **`et-llm-rs`** (breaking): `DecoderLayer::qkv` is replaced by `query`,
  `key` and `value`, which need not share a format, so that a layer of a
  K-quant mixture whose value matrix is held at a higher precision than
  its query and key matrices (in a Q4_K_M file, Q6_K against Q4_K) keeps
  every matrix in its stored format rather than converting the
  concatenation to f16. `Decoder` computes the projection as the products
  of `qkv_products`, each adding its rows of the bias and writing its rows
  of the output; a layer whose three matrices are packed as their
  concatenation in one format costs one product, as before.
  On aifoundry3, in `et-llama`, the 14 layers of Qwen2.5 1.5B Q4_K_M
  whose value matrix is Q6_K run a Q4_K product of 1792 x 1536 (23.1k
  cycles) and a Q6_K product of 256 x 1536 (22.7k) in place of an f16
  product of 2048 x 1536 (73.4k): 41.5 tokens/s against 40.5, 12.97M
  cycles per token against 13.36M, and 62 MB less weight memory.
- **`et-llm-k-rs`**: the value step of `MATVEC_Q4_K` is 72 instructions per
  64-byte entry in place of 80, and a chunk 622 in place of 686. Each byte
  of a value word is shifted once for both of its nibbles, which FANDI.PI
  (opcode 0x3f) isolates with the masks 15 and 240; the high nibble is
  thereby held as 16 times its value, the scale of the low sub-block is
  extracted at 16 times its value to match, the minimum factor `n'` is
  multiplied by 16 once per super-block, and the partial sums are scaled
  back by `2^-4` together with the factor bias. The accumulation order is
  unchanged and the scaling is by powers of two, so the partial sums are
  bitwise identical to those of the previous kernel outside the f32
  subnormal range. On aifoundry3, in the decode example, 17920 x 1536 in
  whole row groups takes 212.9k cycles against 219.0k, 8960 x 1536 132.3k
  against 136.1k and 4096 x 4096 147.2k against 156.4k; the Q6_K products,
  unchanged, vary by up to 2% between the two runs.

### Performance

Measured on aifoundry3 with 32 shires: Qwen2.5 1.5B Instruct Q4_K_M in
`et-llama-rs`, one program per token, generating from the haiku prompt.
With every matrix converted to f16 the model generates 15.0 tokens/s
(36.86 M cycles per token).

| Step | Generation | Device cycles per token |
|---|---|---|
| Q4_K and Q6_K products | 31.0 tokens/s | 17.43 M |
| Whole row groups | 34.1 tokens/s | 15.67 M |
| Cooperative RMS normalisation | 38.1 tokens/s | 13.82 M |
| Attention split over positions | 40.4 tokens/s | 13.39 M |
| QKV of mixed layers in the stored formats | 41.5 tokens/s | 12.97 M |
| Q4_K instruction cut | 42.3 tokens/s | 12.73 M |
| Weight prefetch, lead 512 bytes | 42.8 tokens/s | 12.56 M |
| Key/value prefetch, lead 512 bytes | 45.9 tokens/s | 11.72 M |

In the last, the Q4_K products take 7.11 M cycles per token (61.5%), the
Q6_K products 2.77 M (23.9%), attention 0.82 M (7.1%), RMS normalisation
0.46 M (3.9%), RoPE with the cache append 0.32 M (2.8%) and SwiGLU 0.09 M
(0.8%). The products read their weights at about 99 bytes per cycle,
close to the measured DRAM ceiling of about 100.

## [0.6.0] - 2026-12-20

Version 0.6.0, requiring the SDK crates at 0.7.0: the Q8_0 matrix-vector
product, for GGUF Q8_0 weights uploaded without dequantisation (1.0625
bytes per weight, against 2 in f16), and the per-head RMS normalisation of
the query and key vectors of Qwen3. `decode-rs` gains operator 10, and the
reserved field of `RmsNormArgs` now holds the number of vectors, so it and
the host crate must be of the same version. `MatrixFormat` and
`DecodeOperator` are now `#[non_exhaustive]`, so that further formats and
operators can be added in minor releases. On aifoundry3, Qwen2.5 0.5B
Q8_0 generates 67.8 tokens/s in `et-llama`, against 45.0 with f16 weights
and et-llm 0.5.0.

### Added

- **`et-llm-k-rs`**: `DECODE_OPERATOR_MATVEC_Q8_0` (code 10) in
  `decode-rs`: the matrix-vector product of a Q8_0 matrix, with the
  addend, column splits and program phases of `MATVEC_F16`. Each scale is
  converted by FCVT.PS.F16 and each signed byte by FCVT.PS.PW; their
  product is exact, so the result equals the f32 product of the
  dequantised weights apart from the order of summation.
- **`et-llm-rs`**: the Q8_0 device layout (`Q8_0_BLOCK_COLUMNS`,
  `Q8_0_BLOCK_BYTES`, `Q8_0_GROUP_BLOCK_BYTES`, `Q8_0_SCALE_EXPONENT_BIAS`,
  `q8_0_matrix_bytes`, `q8_0_scale_byte_offset`, `q8_0_quant_byte_offset`):
  for each row group and block of 32 columns, 544 bytes holding the 16
  scales and then the signed bytes, four columns of a row to a word. The
  matrix has the size of the GGUF tensor.
- **`et-llm-rs`**: `pack_q8_0_matrix`, which packs the bytes of a GGUF
  Q8_0 tensor into that layout, storing each scale multiplied by `2^10`.
  The product is exact and normal for every finite scale below `2^6`, so
  that subnormal scales, which FCVT.PS.F16 flushes to zero, are honoured;
  the kernel multiplies each partial sum by `2^-10`. Larger, infinite and
  NaN scales are rejected. `q8_0_block_value` gives the value of an
  element of a GGUF block.
- **`et-llm-rs`**: `MatrixFormat` (`F16`, `Q8_0`) and `DeviceMatrix` (the
  address and format of a packed matrix); `matvec_args` and
  `split_matvec_args`, for either format; `DecodeLauncher::matvec` and
  `DecodeProgram::matvec`, which select the operator from the format;
  `MatrixFormat::split_columns`, the split policy in units of the format's
  column block (16 columns in f16, 32 in Q8_0); the
  `DecodeOperator::MatvecQ8_0` variant (`DecodeOperator::ALL` now has 11
  entries).
- **`et-llm-rs`**: Q8_0 cases in the `decode` example: the shapes,
  splits and split-width sweeps of the f16 cases, from tensors whose rows
  have only subnormal scales, the largest admitted scale or random normal
  scales, against an f64 product of the exact weights.
- **`et-llm-rs`**: RMS normalisation of several vectors with one weight
  vector, the per-head norm of Qwen3: `RmsNormArgs::vectors`,
  `rms_norm_vectors_args`, `DecodeLauncher::rms_norm_vectors` and
  `DecodeProgram::rms_norm_vectors`; the former functions normalise one
  vector. In `decode-rs`, each worker normalises whole vectors in turn
  when there are several, and the output may be the input.
- **`et-llm-rs`**: `DecoderLayer::query_norm` and `DecoderLayer::key_norm`,
  optional weights of `head_dim` f32 elements; when present,
  `Decoder::layers` normalises each query and key head after the QKV
  product, before the rotary embedding.
- **`et-llm-rs`**: multi-vector RMS normalisation cases in the `decode`
  example (16 heads of 128 in place, 8 heads of 128, 40 vectors of 16, and
  2500 vectors of 64, more than one per worker), and wider split sweeps of
  the Q8_0 shapes.

### Changed

- **`et-llm-k-rs`**: the Q8_0 product loads ahead: the weights and inputs
  of the next four columns, and at the end of a block the scales, weights
  and inputs of the next block, are loaded into a second register bank
  before the arithmetic of the current four columns, so that the latency
  of each load overlaps the arithmetic rather than following it. On
  aifoundry3, 896 x 4864 unsplit takes 340.7 k cycles against 548.9 k, and
  a Qwen2.5 0.5B Q8_0 decoding step 8.04 M cycles against 9.32 M.
- **`et-llm-rs`**: the split policy estimates the combining cost of a
  partial sum as 16 columns rather than one column block, so that f16
  choices are unchanged and a Q8_0 product is divided more finely: 7 splits
  of 128 columns rather than 4 of 224 for 896 x 896 and 1152 x 896 (53.4 k
  against 59.2 k and 54.3 k against 57.6 k cycles on aifoundry3).
- **`et-llm-rs`** (breaking): `MatrixFormat` and `DecodeOperator` are
  `#[non_exhaustive]`; `DecodeOperator::ALL` is a slice rather than an
  array of fixed length; the `totals` and `phase_totals` fields of
  `LaunchProfile` are private (`LaunchProfile::total` and
  `LaunchProfile::phase_total` give their entries).
- **`et-llm-rs`** (breaking): the `reserved` field of `RmsNormArgs` is
  `vectors`, the number of vectors normalised, which must be nonzero; zero,
  the value of the reserved field in 0.5, is rejected by `decode-rs`.
- **`et-llm-rs`** (breaking): `DecoderLayer` has the fields `query_norm`
  and `key_norm` (`None` gives the former behaviour).

- **`et-llm-rs`** (breaking): the matrices of `DecoderLayer` (`qkv`,
  `attention_output`, `gate_up`, `down`) and `DecoderWeights::output` are
  `DeviceMatrix` values rather than addresses, so that each may be f16 or
  Q8_0 (`DeviceMatrix::f16(address)` gives the former behaviour).
- **`et-llm-rs`** (breaking): `DecodeLauncher::matvec_split_columns` takes
  the format of the matrix.
- **`et-llm-rs`**: `MatvecF16Args` is renamed `MatvecArgs`, as the
  arguments of both products; `MatvecF16Args` remains as an alias, and
  `matvec_f16_args`, `split_matvec_f16_args`, `DecodeLauncher::matvec_f16`
  and `DecodeProgram::matvec_f16` remain as f16 forms of the new functions.
- **`et-llm-rs`**: `DECODE_OPERATORS` is 11; `PROGRAM_RECORD_BYTES`
  remains 192.

## [0.5.0] - 2026-12-20

Version 0.5.0, requiring the SDK crates at 0.7.0: programs, which run a whole
decoding step in one launch with its phases separated by a device-wide
barrier, and the decoding step itself (`et_llm::decoder`), moved from
`et-llama-rs`. The arguments of the existing operators are unchanged, but
`decode-rs` gains operators 7 to 9, so it and the host crate must be of the
same version. `DecodeLauncher::profile` and `clear_profile` now return
`Result`.

### Added

- **`et-llm-rs`**: module `decoder`, one decoding step of a Llama-family
  transformer, moved from `et-llama-rs` so that the launch sequence is
  defined beside its operators. `DecoderShape` (dimensions, rotary
  parameters, epsilon and attention scale), `DecoderLayer` and
  `DecoderWeights` (device addresses of the weights and caches, placed by
  the caller), `DecoderActivations` (the shared activation buffers) and
  `Decoder`, whose `layers` runs every layer for the token at a position
  and whose `logits` applies the final normalisation and output
  projection.
- **`et-llm-rs`**: `DecodeOperator`, `OperatorTotal` and `LaunchProfile`:
  `DecodeLauncher` records the launches and execution cycles of each
  operator (`profile`, `clear_profile`). Also moved from `et-llama-rs`.
- **`et-llm-rs`**: `DecodeLauncher::device`.
- **`et-llm-rs`**: `DECODE_OPERATOR_STREAM_PROBE` (code 7) with
  `StreamProbeArgs`, its `STREAM_PROBE_*` modes, placements and record
  layout, `stream_probe_stream` and `stream_probe_tensor_word_index`; the
  `DecodeOperator::StreamProbe` variant (`DecodeOperator::ALL` now has eight
  entries).
- **`et-llm-k-rs`**: `decode-rs` `STREAM_PROBE`, a diagnostic operator that
  measures the rate at which one hart, and many, read f16 weights from DRAM
  under eight loading schemes: FLQ2 loads alone, the matrix-vector inner
  loop as is, with the next block's loads issued ahead of the arithmetic,
  with integer loads of lines further ahead, with the odd hart of the Minion
  loading ahead as a companion, through TensorLoadL2Scp copies into the L2
  scratchpad, and through TensorLoadB with TensorFMA16A32 (waiting for each
  FMA, and not). Every mode except the bare loads computes the products of
  its row group, so the host can check them; each hart records its own
  start and end cycle counts.
- **`et-llm-rs`**: example `stream_probe`, which sweeps the modes, the
  number of streams (1 to every hart), one or two streams per Minion, and
  packed or spread placement, checks every product, and reports per-stream
  and aggregate rates.
- **`et-llm-rs`**: programs, which run many operators in one launch.
  `DECODE_OPERATOR_PROGRAM` (code 9) with `ProgramArgs`, a header followed
  by a table of up to `PROGRAM_MAX_PHASES` (2048) phases of
  `PROGRAM_PHASE_BYTES` (128) bytes, each the arguments of one of the
  operators 0 to 6 (`program_phase_allowed`), and `program_args_bytes`;
  `DecodeLauncher::program` returns a `DecodeProgram`, to which the
  operators are issued as to the launcher and whose `run` launches them.
  Worker 0 records the phases and cycles of each operator
  (`program_record_offset`, `PROGRAM_RECORD_BYTES`); `LaunchProfile` reports
  them as `PhaseTotal` (`phase_total`, `phases`).
- **`et-llm-rs`**: the device-wide barrier that separates phases, built
  from the shire synchronisation hardware rather than memory: each shire
  gathers its workers on a fast local barrier (`BARRIER_FLB_SHIRE`), whose
  last arrival sends a credit to a collector Minion of shire 0
  (`BARRIER_FCC_COLLECT`); the collectors gather on a second local barrier
  (`BARRIER_FLB_COLLECTORS`) and release every Minion of their shire with
  a credit (`BARRIER_FCC_RELEASE`). At most `BARRIER_MAX_SHIRES` (32)
  shires take part. The firmware reinitialises the local barriers and
  empties the credit counters at every launch, so a failed launch leaves no
  state behind. Also `DECODE_OPERATOR_BARRIER_PROBE` (code 8) with
  `BarrierProbeArgs`, the `BARRIER_PROBE_*` record layout,
  `barrier_probe_value`, `barrier_probe_exchange_offset`,
  `barrier_probe_partner` and `barrier_probe_args`. `DecodeLauncher`
  allocates and zeroes a program record at creation and gives each probe
  launch a new epoch, which distinguishes its exchanged values from those
  of earlier launches; `DecodeLauncher::barrier_probe` runs the probe.
  `DecodeOperator::ALL` now has ten entries.
- **`et-llm-rs`**: `DecodeSchedule` and `Decoder::step`, which runs the
  layers of a token and, if requested, the logits, either as one launch per
  operator (`DecodeSchedule::Launches`, the default) or as one program
  (`DecodeSchedule::Program`); `Decoder::schedule`, `Decoder::set_schedule`.
- **`et-llm-k-rs`**: `decode-rs` `BARRIER_PROBE`, which passes a number of
  barriers, exchanging values between workers of different shires through
  memory at each, and records the cycles per barrier and any stale value
  read; and `PROGRAM`, which validates every phase, then runs the phases in
  order with a barrier after each. Every worker passes every barrier, even
  after an operator has failed, so that the workers do not diverge; the
  first negative status is returned. A barrier not passed within 2^31
  cycles fails the launch with status -4.
- **`et-llm-rs`**: example `barrier_probe`, which checks the barrier on 1,
  2, 4, .. shires for several barrier counts, with and without the
  exchange, reports the cycles per barrier, and compares the cost of a
  program phase with that of a launch.

### Changed

- **`et-llm-k-rs`**: `decode-rs` `RMS_NORM` and `ROPE_APPEND` run on every
  worker rather than worker 0 alone, which made them about 53k and 86k
  cycles per phase in the decoding step of Qwen2.5 0.5B on 32 shires,
  their misses serialised on one Minion. `RMS_NORM` deals the output lines
  to the workers, each of which computes the mean square of the whole
  input itself in the same order, so the results are unchanged; in place
  (`output` equal to `input`) it remains on worker 0. `ROPE_APPEND` deals
  units that write disjoint lines: each query head, each rotated pair and
  each unrotated dimension of each key head, and each line of each value
  head. The arithmetic of both, and so their results, are unchanged.
- **`et-llm-rs`**: example `decode` adds a disjoint `RMS_NORM` case of 4864
  elements.
- **`et-llm-k-rs`**: `decode-rs` reads the argument header on every hart.
  Odd harts return at once for every operator except `STREAM_PROBE`, as
  before; the other operators are unchanged.
- **`et-llm-rs`**: `DecodeLauncher::profile` and `clear_profile`, and the
  same methods of `Decoder`, return `Result`, since they read and clear the
  program record on the device.
- **`et-llm-k-rs`**: the matrix-vector inner loop is divided into a load
  step and an arithmetic step (`load_four_columns`,
  `accumulate_loaded_columns`), with accumulator initialisation and
  reduction as separate functions, so that the stream probe can reuse
  them. The instruction sequence of `MATVEC_F16` is unchanged.

### Performance

Measured on aifoundry3 with 32 shires. The barrier costs about 800 cycles
(about 2.6 k when values are exchanged through memory between barriers, 512
on one shire), and a program phase about 1.3 k to 1.7 k cycles, against at
least 58 k cycles (97 us) for a separate launch.

Qwen2.5 0.5B in `et-llama-rs` (f16 weights), one program per token against
one launch per operator (217 per token):

| Schedule | Generation | Prompt | Device cycles per token |
|---|---|---|---|
| Launches | 21.3 tokens/s | 21.7 tokens/s | 24.2 M |
| Program, `RMS_NORM` and `ROPE_APPEND` on worker 0 | 38.6 tokens/s | 45.4 tokens/s | 16.2 M |
| Program, both on every worker | 45.0 tokens/s | 57.9 tokens/s | 11.4 M |

In the last, the matrix-vector products take 8.87 M cycles per token (78%),
reading about 988 MB of weights at close to the measured DRAM ceiling;
`RMS_NORM` takes 22.8 k cycles per phase (from 53 k) and `ROPE_APPEND`
11.9 k (from 86 k). The device executes for 97% of the wall-clock time.
Both schedules give identical logits, and greedy decoding agrees with the
host reference on 15 of 15 choices (largest logit difference 1e-4).

## [0.4.0] - 2026-12-19

Version 0.4.0, requiring the SDK crates at 0.7.0: split-K matrix-vector
products, so that products with too few row groups of 16 to occupy the
workers or saturate the DRAM bandwidth occupy every Minion. The `MatvecF16Args` ABI changes, so `decode-rs` and the
host crate must be of the same version; the other operators are unchanged.

### Changed

- **`et-llm-rs`**: `MatvecF16Args` grows from 48 to 64 bytes with
  `split_columns`, `epoch` and `workspace`. `matvec_f16_args` builds unsplit
  arguments (`split_columns = cols`), as before.
- **`et-llm-rs`**: `DecodeLauncher::new` allocates a workspace of
  `matvec_split_workspace_capacity(n_shires)` bytes (512 KiB on 32 shires),
  and `DecodeLauncher::matvec_f16` splits the columns of a product as
  `matvec_split_columns` chooses, unless `set_matvec_split_policy` says
  otherwise.
- **`et-llm-k-rs`**: `decode-rs` `MATVEC_F16` distributes (row group,
  column split) items. The worker of each split after the first publishes
  its 16 partial sums and a flag holding the launch epoch through L3; the
  worker of split 0 adds them in split order, so the result does not depend
  on the order of arrival. Every worker publishes before it combines, so no
  wait is circular. A partial sum not seen within 2^31 cycles leaves its
  output line NaN and fails the launch with status -3.

### Added

- **`et-llm-rs`**: `MatvecSplit`, `split_matvec_f16_args`,
  `matvec_split_columns` (the policy: the split width that minimises an
  estimate of the critical path, the split width plus the combining of the
  partial sums, with at most one item per worker, for products of fewer row
  groups than both the workers and `MATVEC_SATURATION_GROUPS`),
  `MatvecSplitPolicy` (`Auto`, `Unsplit`, `Columns`),
  `MATVEC_SATURATION_GROUPS` (512, measured),
  `MATVEC_SPLIT_ITEMS_PER_WORKER` and `matvec_split_workspace_capacity`; in
  `abi`, `matvec_splits`, `matvec_workspace_bytes`, `matvec_partial_offset`
  and `MATVEC_SLOT_BYTES`.
- **`et-llm-rs`**: the `decode` example checks an uneven split and a split
  with two items per worker, and sweeps the split width over the products of
  Qwen2.5 0.5B (896 x 4864, 896 x 896, 1152 x 896, 9728 x 896), checking
  each product and reporting its cycles.

### Performance

Launch cycles on aifoundry3 (32 shires, 600 MHz), each including the fixed
launch cost of about 40 k cycles:

| Product | Row groups | Unsplit | Policy | Speed-up |
|---|---|---|---|---|
| down, 896 x 4864 | 56 | 559.9 k | 16 splits of 304: 117.2 k (44.6 GB/s) | 4.8 |
| Wo, 896 x 896 | 56 | 136.4 k | 7 splits of 128: 61.6 k to 64.5 k | 2.1 |
| QKV, 1152 x 896 | 72 | 138.5 k | 7 splits of 128: 64.2 k to 66.0 k | 2.1 |
| gate and up, 9728 x 896 | 608 | 205.7 k (50.8 GB/s) | unsplit | 1.0 |

In each of the first three the policy chose the fastest width of the sweep
or one within 5% of it. Splitting the bandwidth-bound gate and up product
into 2 to 4 splits took 210.1 k to 223.4 k cycles, hence
`MATVEC_SATURATION_GROUPS`; every split measured in more than one round of
items was slower than its single-round neighbours, hence the limit of one
item per worker.

End to end, Qwen2.5 0.5B in `et-llama-rs` on aifoundry3 (f16 weights, 217
launches per token) fell from 39.1 M to 22.5 M device cycles per token, the
matrix-vector products from 28.8 M to 12.6 M (300 k to 131 k cycles per
launch, 20.6 to 47 GB/s on average), and generation rose from 13.8 to 20.3
tokens per second, with unchanged agreement with the host reference.

## [0.3.0] - 2026-12-18

Version 0.3.0, requiring the SDK crates at 0.7.0: the operators of a
single-token decode step (milestone 2 of `et-llama-rs`). The attention ABI is
unchanged, and `attention-rs` changes only its status codes.

### Changed

- **`et-llm-k-rs`**: `attention-rs` returns -1 for invalid arguments and -2
  for a combine timeout, in place of 1 and 2. On aifoundry3 the firmware
  completes a launch normally whatever positive value the kernel returns, so
  a timeout in 0.2.0 was visible only as NaN output; a negative value fails
  the launch with `Error::KernelLaunch` (status 1).

### Added

- **`et-llm-k-rs`**: `decode-rs` (`src/bin/decode/`), one kernel image that
  holds every decode operator and dispatches on the operator code at the head
  of its arguments, since only one kernel image is resident at a time. The
  operators are `CONVERT_F16` (a probe of `FCVT.PS.F16`), `MATVEC_F16` (an f16
  weight matrix times an f32 vector, with an optional addend that carries
  the bias or the residual), `RMS_NORM` (`FLOG.PS` and `FEXP.PS` with one
  Newton step for the inverse square root), `ROPE_APPEND` (rotary embedding
  of the query and key heads from a host-computed table, fused with the
  append of K and V to the cache), `SWIGLU`, `ATTENTION` (one query per head,
  one Minion per query head, the heads of a GQA group in one shire) and
  `EVICT` (writes back and invalidates a weight region after upload). Every
  operator invalidates its vector inputs before reading and writes back every
  line it writes; workers are the even harts. Unknown operators return status
  -2 and invalid arguments status -1 (negative, since the firmware completes
  a launch normally whatever positive value the kernel returns).
- **`et-llm-k-rs`**: wrappers for `FCVT.PS.F16`, `FSLLI.PI`, `FSRLI.PI`,
  `FOR.PI` and the memory form of `FBC.PS`, local to `decode-rs` until they
  move to `et-k-rs`.
- **`et-llm-rs`**: `abi::DecodeHeader`, `ConvertF16Args`, `MatvecF16Args`,
  `RmsNormArgs`, `RopeAppendArgs`, `SwigluArgs`, `DecodeAttentionArgs`,
  `EvictArgs`, the `DECODE_*` constants, and the layout functions of the f16
  weight matrix (eight rows of a column per group of words, the low and high
  halves holding rows `r` and `r + 8`), the f32 KV cache (K transposed in
  blocks of 16 positions, V row-major by position), the RoPE table and the
  attention workspace.
- **`et-llm-rs`**: the host module `decode`, with `DecodeLauncher`,
  `HeadShape`, `RopeStyle`, `rope_table`, `pack_f16_matrix`, the f16
  conversions (`f16_bits_from_f32`, `f32_from_f16_bits`, `f16_round`,
  `f16_bits_flushed`) and argument builders that validate shapes, alignment,
  extents and aliasing before launch.
- **Examples**: `decode` checks every operator against a host reference:
  the f16 conversion over all 65536 patterns, matrix-vector products up to
  the Qwen2-0.5B shapes with and without addends, eviction of stale weights,
  RMS normalisation and SwiGLU in and out of place, RoPE with cache append in
  both styles bit for bit, decode attention over several GQA shapes and
  context lengths, and the rejection of an unknown operator. On aifoundry3
  (32 shires) every check passed: `FCVT.PS.F16` converts the low half of each
  word and flushes f16 subnormals to zero, and the 9728 x 896 product reached
  50 GB/s. Products with 896 rows reached 7 to 9 GB/s, since their 56 groups
  of 16 rows occupy 56 of the 1024 workers.

## [0.2.0] - 2026-12-18

Version 0.2.0, requiring the SDK crates at 0.7.0. The launch arguments and the
workspace layout change, so `et-llm-rs` and `et-llm-k-rs` 0.2.0 must be used
together.

### Changed

- **`et-llm-k-rs`**: `attention-rs` distributes its work by a lockstep
  schedule (`AttentionArgs::schedule`). In 0.1.0 a causal launch with one
  item per Minion lasted as long as the last query block of a head, which
  visits every key block. The causal schedules balance the load while keeping
  the Minions of a shire on the same key block at each step (`t` or `n - t`),
  which the kernel's speed depends on: a diagnostic case in which every
  Minion streams its own K and V ran 5.4 times slower than the same work
  with K and V shared in the shire L2 cache. A first design, dividing the
  (query block, key block) pairs into equal contiguous ranges, was correct
  on aifoundry3 but no faster than 0.1.0 for that reason, and was not
  released.
  - *items*: one task per query block, as in 0.1.0; the only non-causal
    schedule.
  - *pairs* (causal): query blocks `p` and `n - 1 - p` in one task of
    `n + 1` key blocks, the second visited in descending order.
  - *split pairs* (causal, at most one task per Minion): each pair divided
    at key block `n / 2 + 1` between two Minions. One publishes its
    unnormalised partial result (`OT`, `m`, `l`) through L3 behind an epoch
    flag; the other merges it (`m' = max(m, m_c)`, rescaling both sides by
    `2^(m - m')` and `2^(m_c - m')`) and writes the output. Publishers never
    wait, so no wait is circular. On 32 shires the critical path of the
    causal 32-head 512 x 512 case falls from 32 key blocks to 17, and on
    aifoundry3 its time from 1,342,908 cycles (items, same run) to
    1,039,464, 1.29 times faster; pairs took 1,219,601. Split pairs took
    0.92 times as long as items at 16 query blocks per head but 1.08 times
    at 8, so the launcher chooses a pair schedule only from 16 query blocks
    (`PAIR_SCHEDULE_MIN_QUERY_BLOCKS`). A flag
    that does not arrive within 2^31 cycles makes the query block's output
    NaN, and the kernel returns status 2.
- **`et-llm-rs`**: `AttentionArgs` gains `schedule` and `epoch` (80 bytes);
  the per-Minion workspace grows by `head_dim + 3` lines for the published
  partial result and its flag (`ATTENTION_WORKSPACE_FIXED_LINES` is 55).
- **`et-llm-rs`**: `attention_args` takes the launch epoch, and rejects a zero
  epoch or a schedule that does not apply to the shape.

### Added

- **`et-llm-rs`**: `abi::AttentionSchedule`, `AttentionTask`,
  `AttentionSegment`, `AttentionSegmentEnd` and the `ATTENTION_SCHEDULE_*`
  codes, the `no_std` schedule shared by the kernel and the host, with unit
  tests of its coverage, lockstep and wait properties, and of every schedule
  in an f64 model against the exact softmax.
- **`et-llm-rs`**: `attention::Schedule`, `AttentionShape::schedule` (`None`
  selects items without causal masking or below 16 query blocks, then split
  pairs when every task has a Minion, and pairs otherwise),
  `attention::PAIR_SCHEDULE_MIN_QUERY_BLOCKS`, `AttentionShape::resolved_schedule`,
  `AttentionShape::attention_schedule`, `AttentionShape::block_pairs` and
  `attention::next_launch_epoch`.
- **Examples**: `attention` adds causal cases under each schedule, with even
  and odd numbers of query blocks, the causal throughput case under all three
  schedules, a non-causal case with more items than Minions, and a
  diagnostic non-causal case without K and V sharing; it reports the
  schedule and critical path of each case.

## [0.1.0] - 2026-12-18

First release, requiring the SDK crates at 0.7.0.

### Added

- **`et-llm-k-rs`**: `attention-rs`, a fused scaled-dot-product attention
  kernel with an online softmax. Both matrix products run on TensorFMA32 with
  the scores held transposed, so that the per-query softmax statistics are
  reductions across PS registers (`FMAX.PS`, `FADD.PS`); the exponential is
  `FEXP.PS` with the log2(e) factor folded into the scale, the rescaling of
  the running sum and output is `FMADD.PS`, and the normalisation is
  `FRCP.PS` and `FMUL.PS`. Supports causal masking and row-major or
  transposed V (row-major V is transposed on load by TensorLoadTranspose32).
  Work items (a head and 16 queries) are shire-blocked, then cyclic over the
  Minions of a shire.
- **`et-llm-rs`**: `abi::AttentionArgs` with the `ATTENTION_*` constants and
  `attention_workspace_bytes`; `no_std`, and usable without `et-rs` under
  `default-features = false`.
- **`et-llm-rs`**: the host launcher `attention::attention`, with
  `AttentionShape`, `AttentionBuffers`, `VLayout`, `alloc_workspace` and
  `attention_args`, which validates the shape, scale, alignment, buffer
  extents, workspace size and shire mask before launch.
- **Examples**: `attention` checks single-tile, multi-block, causal,
  sharp-softmax and `head_dim` 128 cases in both V layouts against an f64
  reference, and reports the throughput of two 32-head 512 x 512 cases. On
  aifoundry3 (32 shires) every case passed with a largest absolute error of
  5.9e-6, and the non-causal throughput case (`head_dim` 64) reached
  1,039 GFLOP/s. The causal case took the same time, because with one
  16-query item per Minion the last query block still visits every key
  block.

[Unreleased]: https://github.com/mathsDOTearth/et-rs/compare/et-llm-v0.13.0...HEAD
[0.13.0]: https://github.com/mathsDOTearth/et-rs/compare/et-llm-v0.12.0...et-llm-v0.13.0
[0.12.0]: https://github.com/mathsDOTearth/et-rs/compare/et-llm-v0.11.0...et-llm-v0.12.0
[0.11.0]: https://github.com/mathsDOTearth/et-rs/compare/et-llm-v0.10.0...et-llm-v0.11.0
[0.10.0]: https://github.com/mathsDOTearth/et-rs/compare/et-llm-v0.9.0...et-llm-v0.10.0
[0.9.0]: https://github.com/mathsDOTearth/et-rs/compare/et-llm-v0.8.0...et-llm-v0.9.0
[0.8.0]: https://github.com/mathsDOTearth/et-rs/compare/et-llm-v0.7.0...et-llm-v0.8.0
[0.7.0]: https://github.com/mathsDOTearth/et-rs/compare/et-llm-v0.6.0...et-llm-v0.7.0
[0.6.0]: https://github.com/mathsDOTearth/et-rs/compare/et-llm-v0.5.0...et-llm-v0.6.0
[0.5.0]: https://github.com/mathsDOTearth/et-rs/compare/et-llm-v0.4.0...et-llm-v0.5.0
[0.4.0]: https://github.com/mathsDOTearth/et-rs/compare/et-llm-v0.3.0...et-llm-v0.4.0
[0.3.0]: https://github.com/mathsDOTearth/et-rs/compare/et-llm-v0.2.0...et-llm-v0.3.0
[0.2.0]: https://github.com/mathsDOTearth/et-rs/compare/et-llm-v0.1.0...et-llm-v0.2.0
[0.1.0]: https://github.com/mathsDOTearth/et-rs/releases/tag/et-llm-v0.1.0
