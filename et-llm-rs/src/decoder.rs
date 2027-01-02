//! One decoding step of a decoder-only language model of the Llama family,
//! or of the hybrid Qwen3.5 family, issued as the operator launches of
//! [`crate::decode`].
//!
//! For each token, the caller writes the embedding to
//! [`DecoderActivations::residual`] and calls [`Decoder::layers`] at the
//! token's position, which runs every layer of the model. A layer is a token
//! mixer followed by a feed-forward network, each with its normalisation
//! and residual connection:
//!
//! ```text
//! RMS_NORM     x -> h               norm of the token mixer
//! ...          h -> x    (+ x)      token mixer
//! RMS_NORM     x -> h               feed-forward norm
//! MATVEC       h -> gate_up         concatenated gate and up rows
//! SWIGLU       gate_up -> g
//! MATVEC       g -> x    (+ x)      down projection and residual
//! ```
//!
//! The mixer ([`TokenMixer`]) is chosen for each layer. An attention is
//!
//! ```text
//! MATVEC       h -> qkv  (+ bias)   Q, K, V and gate rows, one product per
//!                                   run of adjacent matrices of a format
//! RMS_NORM     q -> q, k -> k       head norms, where the layer has them
//! ROPE_APPEND  qkv -> caches        rotates q in place, appends k and v
//! ATTENTION    q, caches -> a       grouped-query, positions 0 ..= t
//! GATE         a, gate -> a         a sigmoid(gate), where the layer has one
//! MATVEC       a -> x    (+ x)      output projection and residual
//! ```
//!
//! An attention with a block indexer ([`IndexerLayer`]) reads the blocks of
//! positions that the indexer chooses, for which it issues before ATTENTION
//!
//! ```text
//! MATVEC        h -> k_i, q_i     key and query of the indexer
//! INDEX_APPEND  k_i, q_i -> keys, q_r  key of a completed block, and
//!                                      rotated query
//! BLOCK_SCORES  q_r, keys -> s    score of each complete block
//! BLOCK_SELECT  s -> masks        blocks of the greatest scores
//! ```
//!
//! A Gated DeltaNet is
//!
//! ```text
//! MATVEC       h -> ring row        QKV, gate, alpha and beta rows, one
//!                                   product per run as above
//! SHORT_CONV.  ring -> qkv          convolution over the latest tokens
//! DELTA_RULE   qkv, state -> a      retrieval and update of the state
//! GATE         a, gate -> a         head norm and activation of the gate
//! MATVEC       a -> x    (+ x)      output projection and residual
//! ```
//!
//! The feed-forward network ([`FeedForward`]) of a layer may instead be a
//! mixture of experts, of which the router selects a few for each token:
//!
//! ```text
//! MATVEC         h -> logits             router and gate of the shared expert
//! ROUTE          logits -> routing       experts selected and their weights
//! ROUTED_MATVEC  h, routing -> gate_up   gate and up rows of each expert
//! MATVEC         h -> gate_up            those of the shared expert
//! SCALED_SWIGLU  gate_up, routing -> g   times the weight of the expert
//! MATVEC         g -> x    (+ x)         down projection of the shared expert
//! ROUTED_MATVEC  g, routing -> x  (+ x)  sum of the down projections
//! ```
//!
//! A model with hyper-connections ([`StreamShape`]) has several residual
//! streams `x_s` in place of `x`. Each normalisation is replaced by a mixer
//! ([`StreamMixer`]) that reads a gated mean of the normalised streams, and
//! the output `y` of each part of a layer, written in place of `x` above, is
//! added to every stream with a weight that the mixer has predicted:
//!
//! ```text
//! STREAM_NORM  x_s, y, i -> x_s, n_s   x_s += 2 sigmoid(i_s / n) y, then norm
//! MATVEC       n -> r, i               bottleneck and logits of the weights
//! SCALED_SILU  r -> r                  silu(r / n)
//! MATVEC       r -> z                  gate of each element of each stream
//! STREAM_SUM   n_s, z_s -> h           mean of n_s sigmoid(z_s)
//! ```
//!
//! with `n` the number of streams. The addition of the output of one part is
//! issued with the normalisation that the next part begins with, or with
//! that of the logits, as the two read the same lines. The first mixer of
//! the first layer adds nothing.
//!
//! In such a model a layer may begin with the injection ([`NgramInjection`])
//! of an embedding `e` of the latest tokens, which the caller writes to
//! [`NgramActivations::embedding`] before each step:
//!
//! ```text
//! STREAM_NORM   x_s, y, i -> x_s, q_s  addition of the pending output, then
//!                                      norm of the queries
//! MATVEC        e -> k, v              key of each stream, and value
//! NGRAM_GATE    k_s, q_s, v -> g_s, r_s  gate, and row of the ring
//! NGRAM_INJECT  g_s, v, ring -> x_s    x_s += g_s v + silu(convolution)
//! ```
//!
//! The mixer of the layer then adds nothing before it normalises the streams.
//!
//! The recurrent state of a Gated DeltaNet layer, and the ring of an
//! injection, are those of the latest token evaluated. A model with either
//! must therefore be given the tokens of a sequence at consecutive positions
//! from zero, each once; position zero begins a new sequence without a
//! reset. A model of attentions alone may also return to an earlier position,
//! which overwrites the caches from there; with a block indexer that position
//! must be the first of a block. A decoder with room for trials
//! ([`DecoderCapacity::trial_tokens`]) may moreover withdraw the latest tokens
//! of its last step, whatever the model: the updates of the recurrent states are
//! recorded, and applied by the next step to the tokens that remain.
//!
//! [`Decoder::step_batch`] evaluates several tokens at consecutive positions,
//! as those of a prompt, of which it computes the logits of the last alone.
//! Each activation buffer then holds one vector per token, consecutively, and
//! the products with the matrices of the model become matrix-matrix products
//! ([`DecodeLauncher::matmul`], and [`DecodeLauncher::routed_matmul`] for the
//! experts of a mixture), which read each weight once for the batch.
//! The other operators are issued as one phase for the batch, except those of
//! the injections and of the block indexers, which are issued for one token
//! after another in the order of their positions.
//!
//! [`Decoder::step_trial`] computes the logits of every token of a batch, by
//! which tokens proposed in advance are accepted or withdrawn. A model with a
//! multi-token prediction layer ([`Decoder::with_prediction`]) proposes them
//! itself: [`Decoder::predict`] forms the residual of the layer from the
//! embedding `e` of a token and the residual `r_s` that the model, or the layer,
//! has left for the token before it,
//!
//! ```text
//! RMS_NORM     e -> h                norm of the embedding
//! RMS_NORM     r -> n                norm over all streams
//! MATVEC       h -> y                projection of the embedding
//! MATVEC       n_s -> x_s   (+ y)    projection of each stream
//! ```
//!
//! and then runs the layer and the output projection as those of a model of one
//! layer.
//!
//! [`Decoder::logits`] then applies the final normalisation and the output
//! projection, leaving the logits in [`DecoderActivations::logits`].
//!
//! [`Decoder::step`] issues the same operators according to the decoder's
//! [`DecodeSchedule`]: as one launch each, or as the phases of a single
//! [`DecodeProgram`] per token, which replaces
//! some 200 launches of about 100 us by one launch and as many device-wide
//! barriers. Each `MATVEC` is `MATVEC_F16`, `MATVEC_Q8_0`, `MATVEC_Q4_K`
//! or `MATVEC_Q6_K`, according to the format of its matrix.
//!
//! The programs of every step have the same phases, apart from the two of
//! the logits, so that the cycles of each phase index
//! ([`Decoder::phase_profile`]) are those of one operation of the model:
//! the product of one matrix shape, in one layer.
//!
//! The query, key and value matrices of an attention
//! ([`AttentionLayer::query`], [`key`](AttentionLayer::key) and
//! [`value`](AttentionLayer::value)), and the projections of a Gated
//! DeltaNet, need not share a format: in llama.cpp's K-quant mixtures the
//! value matrix of some layers is held at a higher precision than the query
//! and key matrices.
//! Consecutive matrices of one format placed adjacently, each beginning
//! where the packed rows of the previous one end, form one product, so that
//! a layer whose matrices share a format and are packed as their
//! concatenation costs one `MATVEC`; each further run of matrices costs
//! another (see [`adjacent_products`]).
//!
//! The placement of the weights is the caller's: [`DecoderWeights`] holds
//! their device addresses, as [`DeviceMatrix`] values for the matrices, each
//! f16 ([`pack_f16_matrix`]), Q8_0 ([`pack_q8_0_matrix`]), Q4_K
//! ([`pack_q4_k_matrix`]) or Q6_K ([`pack_q6_k_matrix`]), and in f32 for
//! the norm weights and biases. The weights are to be evicted from the
//! device caches once after upload ([`DecodeLauncher::evict`]), since the
//! operators read them without invalidating them.
//!
//! # Ranges of layers
//!
//! A model may be divided into consecutive ranges of layers, each evaluated by
//! a decoder of its own, on one device or on several. The first range takes the
//! embeddings of the tokens. Every range but the last is given no output
//! projection ([`DecoderWeights::output`]), and its steps leave in
//! [`DecoderActivations::residual`] the residual that the next range takes
//! there in place of the embeddings: [`DecoderShape::residual_length`] f32 for
//! each token, copied by the caller. In a model of several streams the
//! addition of the output of the last part of such a range is issued as a
//! phase of its own, a `STREAM_NORM` whose normalised streams are not used, so
//! that nothing else is handed over. The operators are otherwise those of the
//! undivided model, and the logits equal its logits bit for bit under the same
//! division of the work of each operator.
//!
//! Each range has the caches and the recurrent states of its own layers alone,
//! and must evaluate every token of the sequence at the same positions. A
//! range without an injection needs no [`DecoderShape::ngram`], and the
//! prediction layer belongs to the last range. For a trial, every range but the
//! last evaluates the tokens with [`Decoder::step_batch`].
//!
//! # Layers divided between two cards
//!
//! Every layer may instead be divided between two cards, each of which holds
//! half of the heads and half of the feed-forward length and is driven by a
//! decoder of its own in a host thread of its own
//! ([`Decoder::with_exchange`]). The [`DecoderShape`] of a card states its own
//! share: half of the query heads and of the key/value heads, of the heads of
//! the Gated DeltaNet and of [`DecoderShape::feed_forward_length`], with the
//! embedding length of the model. The projections that read the residual have
//! the rows of the share, and the projection that forms the output of each part
//! of a layer has its columns. The latter product is a partial sum, to which
//! the partial sum of the other card is added within the program:
//!
//! ```text
//! MATVEC        a -> p (+ x)         half of the columns; x on one card alone
//! EXCHANGE_SUM  p, p' -> x           p' from the other card
//! ```
//!
//! so that a layer has two exchanges. Both cards then hold the same residual bit
//! for bit, and everything that depends on the residual alone, such as the
//! normalisations, the hyper-connections, the injections and the block
//! indexers, is computed by each. The output projection may be divided by its
//! rows, each card computing the logits of half of the vocabulary, without an
//! exchange. The logits equal those of the undivided model up to the rounding
//! of the divided sums.
//!
//! [`pack_f16_matrix`]: crate::decode::pack_f16_matrix
//! [`pack_q8_0_matrix`]: crate::decode::pack_q8_0_matrix
//! [`pack_q4_k_matrix`]: crate::decode::pack_q4_k_matrix
//! [`pack_q6_k_matrix`]: crate::decode::pack_q6_k_matrix

use core::cell::{Cell, RefCell};
use core::ops::Range;
use std::time::Duration;

use et_soc1::transport::Transport;
use et_soc1::{Device, DeviceBuffer, DeviceRegion, Result};

use crate::abi::{
    DECODE_BLOCK, MATMUL_MAX_TOKENS, PROGRAM_MAX_PHASES, ROUTING_BYTES, ROUTING_SCALES_OFFSET,
    attention_batch_workspace_bytes,
};
use crate::decode::{
    AttentionBatchBuffers, BatchOperator, BlockSelectBuffers, ConvolutionShape,
    DecodeAttentionBuffers, DecodeLauncher, DecodeOperator, DecodeProgram, DeltaRuleBuffers,
    DeltaRuleDeferral, DeltaRuleShape, DeviceMatrix, Exchange, ExchangeLink, ExchangePeer,
    GateActivation, GateNorm, HeadShape, IndexAppendBuffers, IndexerShape, LaunchProfile,
    MatrixArray, MatrixShape, NgramConvolution, NgramGateBuffers, NgramInjectBuffers,
    OperatorQueue, PhaseTotal, PositionSelection, RopeAppendBuffers, RopeStyle, RoutedCombination,
    RoutedMatmulBuffers, RouterShape, StreamAddend, StreamNormBuffers, TokenVectors,
    attention_batch_tokens, check_whole_lines, limit,
};

/// How [`Decoder::step`] issues the operators of a token.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DecodeSchedule {
    /// One launch per operator.
    #[default]
    Launches,
    /// One program per token, its operators separated by device-wide
    /// barriers ([`crate::abi::DECODE_OPERATOR_PROGRAM`]).
    Program,
}

/// Dimensions and constants of the Gated DeltaNet layers of a model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeltaNetShape {
    /// Head counts and head length.
    pub heads: DeltaRuleShape,
    /// Tokens spanned by the short convolution.
    pub convolution_length: u32,
    /// Rows of the ring that holds the projections of the latest tokens, at
    /// least [`convolution_length`](Self::convolution_length), which suffices
    /// for the evaluation of one token at a time. A batch of `n` tokens writes
    /// its projections before the first convolution, and requires
    /// `n + convolution_length - 1` rows; with a multiple of `n` rows, a batch
    /// that begins at a multiple of `n` writes consecutive rows.
    pub ring_rows: u32,
    /// Epsilon under the square roots of the norms of queries and keys.
    pub epsilon: f32,
    /// Activation of the gate of the output: SiLU in Qwen3.5.
    pub gate_activation: GateActivation,
}

impl DeltaNetShape {
    /// Rows of the projections of one token: the queries, keys and values,
    /// the gate, and the inputs of the decay and of the update rate
    /// ([`head_rows`](Self::head_rows) each).
    pub fn projection_length(&self) -> u64 {
        self.heads
            .qkv_elements()
            .saturating_add(self.heads.output_elements())
            .saturating_add(2 * self.head_rows())
    }

    /// Rows of a projection to one element per value head, padded with rows of
    /// zeros to a multiple of [`DECODE_BLOCK`].
    pub fn head_rows(&self) -> u64 {
        u64::from(self.heads.value_heads).next_multiple_of(u64::from(DECODE_BLOCK))
    }

    /// The short convolution, over a ring of [`ring_rows`](Self::ring_rows)
    /// rows of [`projection_length`](Self::projection_length) elements.
    pub fn convolution(&self) -> ConvolutionShape {
        ConvolutionShape {
            channels: self.heads.qkv_elements() as u32,
            stride: self.projection_length() as u32,
            kernel_length: self.convolution_length,
            ring_rows: self.ring_rows,
        }
    }

    /// Bytes of the ring of projections of one layer.
    pub fn ring_bytes(&self) -> u64 {
        self.convolution().ring_elements().saturating_mul(4)
    }

    /// Bytes of the state matrices of one layer.
    pub fn state_bytes(&self) -> u64 {
        self.heads.state_bytes()
    }

    fn validate(&self) -> Result<()> {
        check_whole_lines("head_length", self.heads.head_length)?;
        if self.heads.key_heads == 0
            || self.heads.value_heads == 0
            || !self.heads.value_heads.is_multiple_of(self.heads.key_heads)
        {
            return Err(limit(format!(
                "value_heads ({}) must be a nonzero multiple of key_heads ({})",
                self.heads.value_heads, self.heads.key_heads
            )));
        }
        if self.convolution_length == 0 {
            return Err(limit("convolution_length must be nonzero".to_owned()));
        }
        if self.ring_rows < self.convolution_length {
            return Err(limit(format!(
                "ring_rows ({}) must be at least convolution_length ({})",
                self.ring_rows, self.convolution_length
            )));
        }
        if self.projection_length() > u64::from(u32::MAX) {
            return Err(limit(
                "the projection length of a Gated DeltaNet exceeds u32".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Dimensions of the mixtures of experts of a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MixtureShape {
    /// Experts of each mixture.
    pub experts: u32,
    /// Experts applied to a token, those of largest router logit.
    pub used: u32,
    /// Length of the gate, of the up projection and of the SwiGLU output of
    /// one expert; a nonzero multiple of [`DECODE_BLOCK`].
    pub expert_length: u32,
    /// The same length of the shared expert, which is applied to every token
    /// and scaled by the sigmoid of its own gate; `None` when the mixtures
    /// have none.
    pub shared_length: Option<u32>,
}

impl MixtureShape {
    /// The selection of the experts.
    pub fn router(&self) -> RouterShape {
        RouterShape {
            experts: self.experts,
            used: self.used,
            shared_gate: self.shared_length.is_some(),
        }
    }

    /// Rows of the router matrix: one for each expert, then the gate of the
    /// shared expert if there is one, then rows of zeros up to a multiple of
    /// [`DECODE_BLOCK`]. `u32::MAX` if the count overflows.
    pub fn router_rows(&self) -> u32 {
        self.router()
            .logits()
            .checked_next_multiple_of(DECODE_BLOCK)
            .unwrap_or(u32::MAX)
    }

    /// f32 elements of the SwiGLU outputs of the experts of one token, the
    /// shared one last.
    pub fn gated_length(&self) -> u64 {
        u64::from(self.used) * u64::from(self.expert_length)
            + u64::from(self.shared_length.unwrap_or(0))
    }

    /// The gate and up projections of the experts, packed from `matrix` at
    /// the stride of [`MatrixArray::new`]: for each, `2 expert_length` rows
    /// of `embedding_length` columns.
    pub fn gate_up_array(&self, matrix: DeviceMatrix, embedding_length: u32) -> MatrixArray {
        let rows = self.expert_length.saturating_mul(2);
        MatrixArray::new(matrix, rows, embedding_length, self.experts)
    }

    /// The down projections of the experts, packed likewise: for each,
    /// `embedding_length` rows of `expert_length` columns.
    pub fn down_array(&self, matrix: DeviceMatrix, embedding_length: u32) -> MatrixArray {
        MatrixArray::new(matrix, embedding_length, self.expert_length, self.experts)
    }

    fn validate(&self) -> Result<()> {
        self.router().validate()?;
        check_whole_lines("expert_length", self.expert_length)?;
        if let Some(shared_length) = self.shared_length {
            check_whole_lines("shared_length", shared_length)?;
        }
        if self.router_rows() == u32::MAX || 2 * self.gated_length() > u64::from(u32::MAX) {
            return Err(limit(
                "the router or gate/up projections of a mixture exceed u32".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Dimensions of a residual of several streams (hyper-connections).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamShape {
    /// Number of streams, each of [`DecoderShape::embedding_length`].
    pub count: u32,
    /// Rank of the bottleneck from which the gates of the streams are
    /// computed; a nonzero multiple of [`DECODE_BLOCK`].
    pub rank: u32,
}

impl StreamShape {
    /// Rows of [`StreamMixer::down`] for a part of a layer: the bottleneck,
    /// then the logit of the weight of each stream, then rows of zeros up to a
    /// multiple of [`DECODE_BLOCK`]. `u32::MAX` if the count overflows.
    pub fn down_rows(&self) -> u32 {
        self.rank
            .checked_add(self.count)
            .and_then(|rows| rows.checked_next_multiple_of(DECODE_BLOCK))
            .unwrap_or(u32::MAX)
    }

    /// The factor `1 / count` of the mean over the streams, by which the
    /// projections of the bottleneck are scaled also.
    pub fn mean_scale(&self) -> f32 {
        1.0 / self.count as f32
    }

    fn validate(&self, embedding_length: u32) -> Result<()> {
        check_whole_lines("the rank of the stream mixers", self.rank)?;
        if self.count == 0
            || self.down_rows() == u32::MAX
            || embedding_length.checked_mul(self.count).is_none()
        {
            return Err(limit(format!(
                "{} streams of {embedding_length} elements and rank {} must be nonzero and \
                 within u32",
                self.count, self.rank
            )));
        }
        Ok(())
    }
}

/// Dimensions of the injection of an n-gram embedding into a residual of
/// several streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramShape {
    /// Length of the embedding; a nonzero multiple of [`DECODE_BLOCK`].
    pub input_length: u32,
    /// Weights of each channel of the convolution.
    pub kernel_length: u32,
    /// Tokens between the positions to which consecutive weights apply.
    pub dilation: u32,
    /// Rows of the ring that holds the gated values of the latest tokens, at
    /// least [`NgramConvolution::span`]. A decoder with a
    /// [`trial_tokens`](DecoderCapacity::trial_tokens) of `n` requires `n - 1`
    /// further rows, so that no token withdrawn has replaced the history of
    /// those that remain.
    pub ring_rows: u32,
}

impl NgramShape {
    /// The convolution, over a ring of [`ring_rows`](Self::ring_rows) rows.
    pub fn convolution(&self) -> NgramConvolution {
        NgramConvolution {
            ring_rows: self.ring_rows,
            ..NgramConvolution::new(self.kernel_length, self.dilation)
        }
    }

    /// Bytes of the ring of one injection into a residual of
    /// `residual_length` f32 ([`DecoderShape::residual_length`]).
    pub fn ring_bytes(&self, residual_length: u32) -> u64 {
        (u64::from(self.convolution().ring_rows) * u64::from(residual_length)).saturating_mul(4)
    }

    fn validate(&self) -> Result<()> {
        check_whole_lines("the length of the n-gram embedding", self.input_length)?;
        self.convolution().validate()
    }
}

/// Dimensions and constants of a model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecoderShape {
    /// Head counts, head dimension and cache capacity of the attentions.
    pub heads: HeadShape,
    /// Length of the residual stream; a nonzero multiple of
    /// [`DECODE_BLOCK`].
    pub embedding_length: u32,
    /// Length of the gate, of the up projection and of the SwiGLU output of
    /// a dense feed-forward network; a multiple of
    /// [`DECODE_BLOCK`], zero only in a model all of
    /// whose networks are mixtures.
    pub feed_forward_length: u32,
    /// Number of logits; a nonzero multiple of
    /// [`DECODE_BLOCK`].
    pub vocabulary_size: u32,
    /// Pairing of the rotated dimensions.
    pub rope_style: RopeStyle,
    /// Leading dimensions of each head that are rotated.
    pub rotated_dimensions: u32,
    /// Epsilon of the RMS normalisations.
    pub rms_norm_epsilon: f32,
    /// Scale of the attention scores, conventionally `1 / sqrt(head_dim)`.
    pub attention_scale: f32,
    /// The block indexers of the attentions, whose context is that of
    /// [`heads`](Self::heads); `None` when every attention reads all
    /// positions.
    pub indexer: Option<IndexerShape>,
    /// The Gated DeltaNet layers; `None` when the model has none.
    pub delta_net: Option<DeltaNetShape>,
    /// The mixtures of experts; `None` when the model has none.
    pub mixture: Option<MixtureShape>,
    /// The streams of the residual; `None` for the usual single one, to
    /// which the output of each part of a layer is added unscaled.
    pub streams: Option<StreamShape>,
    /// The injection of an n-gram embedding, in a model with
    /// [`streams`](Self::streams); `None` when no layer has one.
    pub ngram: Option<NgramShape>,
}

impl DecoderShape {
    /// f32 elements of the residual: `embedding_length` for each stream.
    pub fn residual_length(&self) -> u32 {
        self.embedding_length
            .saturating_mul(self.streams.map_or(1, |streams| streams.count))
    }

    /// f32 elements of the concatenated query, key and value projections.
    pub fn qkv_length(&self) -> u32 {
        self.heads.qkv_elements() as u32
    }

    /// f32 elements of the attention output, one row of `head_dim` per
    /// query head.
    pub fn attention_length(&self) -> u32 {
        self.heads.query_elements() as u32
    }

    /// Validates the dimensions. The rotary parameters, epsilon and scale
    /// are validated by the argument builders at each launch.
    ///
    /// # Errors
    /// [`et_soc1::Error::Limit`] when `heads` is invalid, a length is not a
    /// nonzero multiple of [`DECODE_BLOCK`], a projection length exceeds
    /// `u32`, the context of [`indexer`](Self::indexer) is not that of
    /// `heads`, or [`ngram`](Self::ngram) is given without
    /// [`streams`](Self::streams).
    pub fn validate(&self) -> Result<()> {
        self.heads.validate()?;
        check_whole_lines("embedding_length", self.embedding_length)?;
        if self.feed_forward_length != 0 || self.mixture.is_none() {
            check_whole_lines("feed_forward_length", self.feed_forward_length)?;
        }
        check_whole_lines("vocabulary_size", self.vocabulary_size)?;
        if self.heads.qkv_elements() > u64::from(u32::MAX)
            || self.feed_forward_length > u32::MAX / 2
        {
            return Err(limit(
                "the QKV or gate/up projection length exceeds u32".to_owned(),
            ));
        }
        if let Some(indexer) = &self.indexer {
            indexer.validate()?;
            if indexer.context != self.heads.context {
                return Err(limit(format!(
                    "the context of the block indexer ({}) must be that of the attentions ({})",
                    indexer.context, self.heads.context
                )));
            }
            if indexer
                .query_elements()
                .checked_add(indexer.key_length)
                .is_none()
            {
                return Err(limit(
                    "the projections of the block indexer exceed u32".to_owned(),
                ));
            }
        }
        if let Some(delta_net) = &self.delta_net {
            delta_net.validate()?;
        }
        if let Some(mixture) = &self.mixture {
            mixture.validate()?;
        }
        if let Some(streams) = &self.streams {
            streams.validate(self.embedding_length)?;
        }
        if let Some(ngram) = &self.ngram {
            ngram.validate()?;
            if self.streams.is_none() {
                return Err(limit(
                    "the injection of an n-gram embedding requires residual streams".to_owned(),
                ));
            }
            if self
                .residual_length()
                .checked_add(self.embedding_length)
                .is_none()
            {
                return Err(limit(
                    "the projections of the n-gram embedding exceed u32".to_owned(),
                ));
            }
        }
        Ok(())
    }
}

/// Device addresses of the weights and the state of the block indexer of an
/// attention. The projections have `embedding_length` columns; when they have
/// one format and `query` begins where the packed rows of `key` end, the two
/// form one product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexerLayer {
    /// Packed projection of the key of a token: `key_length` rows.
    pub key: DeviceMatrix,
    /// Packed projection of the query: [`IndexerShape::query_elements`]
    /// rows.
    pub query: DeviceMatrix,
    /// Weight of the RMS normalisation of the block keys, `key_length` f32.
    pub key_norm: u64,
    /// Weight of the RMS normalisation of each query head, `key_length` f32.
    pub query_norm: u64,
    /// Keys of the tokens of the incomplete block,
    /// [`IndexerShape::open_key_bytes`] bytes, evicted once before their
    /// first use, as the block keys.
    pub open_keys: u64,
    /// Block keys, [`IndexerShape::block_key_bytes`] bytes.
    pub block_keys: u64,
}

/// Device addresses of the weights and the key/value cache of an attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionLayer {
    /// Packed query projection: [`HeadShape::query_elements`] rows of
    /// `embedding_length` columns.
    pub query: DeviceMatrix,
    /// Packed key projection: [`HeadShape::kv_elements`] rows of
    /// `embedding_length` columns. When it has the format of
    /// [`query`](Self::query) and begins where the packed rows of `query`
    /// end, the two form one product.
    pub key: DeviceMatrix,
    /// Packed value projection: [`HeadShape::kv_elements`] rows of
    /// `embedding_length` columns, forming one product with
    /// [`key`](Self::key) under the same condition.
    pub value: DeviceMatrix,
    /// Packed projection of the gate of the output:
    /// [`HeadShape::query_elements`] rows of `embedding_length` columns, in
    /// the order of the attention output, forming one product with
    /// [`value`](Self::value) under the same condition. The output is
    /// multiplied by the sigmoid of the gate. `None` when the layer has
    /// none.
    pub output_gate: Option<DeviceMatrix>,
    /// Concatenated Q, K and V biases, [`DecoderShape::qkv_length`] f32,
    /// followed by those of the gate when the layer has one; zero where a
    /// bias is absent. `None` when the layer has none.
    pub qkv_bias: Option<u64>,
    /// Weight of the RMS normalisation of each query head before the rotary
    /// embedding, `head_dim` f32 (Qwen3); `None` when the layer has none.
    pub query_norm: Option<u64>,
    /// Weight of the RMS normalisation of each key head before the rotary
    /// embedding, `head_dim` f32 (Qwen3); `None` when the layer has none.
    pub key_norm: Option<u64>,
    /// Packed output projection: `embedding_length` rows of
    /// [`DecoderShape::attention_length`] columns.
    pub output: DeviceMatrix,
    /// Key cache, [`HeadShape::cache_bytes`] bytes.
    pub key_cache: u64,
    /// Value cache, [`HeadShape::cache_bytes`] bytes.
    pub value_cache: u64,
    /// The block indexer, by which the attention reads only the positions of
    /// the blocks that it chooses and those of the incomplete last block;
    /// `None` when the attention reads every position.
    pub indexer: Option<IndexerLayer>,
}

/// Device addresses of the weights and the recurrent state of a Gated
/// DeltaNet. The projections `qkv`, `gate`, `alpha` and `beta` have
/// `embedding_length` columns; those that follow one another in one format,
/// each beginning where the packed rows of its predecessor end, form one
/// product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaNetLayer {
    /// Packed projection of the queries, keys and values:
    /// [`DeltaRuleShape::qkv_elements`] rows.
    pub qkv: DeviceMatrix,
    /// Packed projection of the gate of the output:
    /// [`DeltaRuleShape::output_elements`] rows.
    pub gate: DeviceMatrix,
    /// Packed projection of the inputs of the decay:
    /// [`DeltaNetShape::head_rows`] rows.
    pub alpha: DeviceMatrix,
    /// Packed projection of the inputs of the update rate:
    /// [`DeltaNetShape::head_rows`] rows.
    pub beta: DeviceMatrix,
    /// Weights of the short convolution
    /// ([`pack_convolution_kernel`](crate::decode::pack_convolution_kernel)),
    /// [`ConvolutionShape::weight_elements`] f32.
    pub convolution: u64,
    /// Decay rates, `value_heads` f32.
    pub decay_rate: u64,
    /// Offsets of the inputs of the decay, `value_heads` f32.
    pub decay_offset: u64,
    /// Weight of the RMS normalisation of each head of the output,
    /// `head_length` f32.
    pub output_norm: u64,
    /// Packed output projection: `embedding_length` rows of
    /// [`DeltaRuleShape::output_elements`] columns.
    pub output: DeviceMatrix,
    /// Ring of the projections of the latest tokens,
    /// [`DeltaNetShape::ring_bytes`] bytes.
    pub ring: u64,
    /// State matrices, [`DeltaNetShape::state_bytes`] bytes, evicted once
    /// before their first use, as the ring.
    pub state: u64,
}

/// The token mixer of a layer. Further mixers may be added in minor
/// releases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TokenMixer {
    /// Grouped-query attention over a key/value cache.
    Attention(AttentionLayer),
    /// Gated DeltaNet: a linear attention with a recurrent state.
    DeltaNet(DeltaNetLayer),
}

/// Device addresses of the weights of a mixture of experts. The packed
/// matrices of the experts form arrays at a constant stride
/// ([`MatrixArray::packed_stride`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MixtureLayer {
    /// Packed router: [`MixtureShape::router_rows`] rows of
    /// `embedding_length` columns.
    pub router: DeviceMatrix,
    /// First of the packed gate and up projections of the experts
    /// ([`MixtureShape::gate_up_array`]).
    pub gate_up: DeviceMatrix,
    /// First of the packed down projections of the experts
    /// ([`MixtureShape::down_array`]).
    pub down: DeviceMatrix,
    /// The shared expert; present if and only if the shape has a
    /// [`shared_length`](MixtureShape::shared_length).
    pub shared: Option<SharedExpert>,
}

/// Device addresses of the weights of the shared expert of a mixture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedExpert {
    /// Packed rows of the gate and then the up projection: `2 shared_length`
    /// rows of `embedding_length` columns.
    pub gate_up: DeviceMatrix,
    /// Packed down projection: `embedding_length` rows of `shared_length`
    /// columns.
    pub down: DeviceMatrix,
}

/// The feed-forward network of a layer. Further networks may be added in
/// minor releases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FeedForward {
    /// The SwiGLU network `down (silu(gate h) * up h)`.
    Dense {
        /// Packed rows of the gate and then the up projection:
        /// `2 feed_forward_length` rows of `embedding_length` columns.
        gate_up: DeviceMatrix,
        /// Packed down projection: `embedding_length` rows of
        /// `feed_forward_length` columns.
        down: DeviceMatrix,
    },
    /// A mixture of SwiGLU networks,
    /// `sum_s weight_s down_s (silu(gate_s h) * up_s h)`.
    Mixture(MixtureLayer),
}

/// Device addresses of the weights with which one part of a model reads a
/// residual of several streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamMixer {
    /// Weights of the RMS normalisations of the streams,
    /// [`DecoderShape::residual_length`] f32.
    pub norm: u64,
    /// Packed projection of the normalised streams, of
    /// [`DecoderShape::residual_length`] columns: for a part of a layer,
    /// [`StreamShape::down_rows`] rows, and for the logits, which add nothing
    /// to the streams, the [`rank`](StreamShape::rank) rows of the bottleneck
    /// alone.
    pub down: DeviceMatrix,
    /// Packed projection of the bottleneck to the gates of the streams:
    /// [`DecoderShape::residual_length`] rows of
    /// [`rank`](StreamShape::rank) columns.
    pub up: DeviceMatrix,
}

/// How a part of a model reads its input from the residual. Further ways may
/// be added in minor releases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResidualInput {
    /// The RMS normalisation of a residual of one stream, with the address of
    /// its weight of `embedding_length` f32.
    Norm(u64),
    /// The gated mean of the normalised streams; in a model with
    /// [`DecoderShape::streams`].
    Streams(StreamMixer),
}

/// Device addresses of the weights and the recurrent state of the injection
/// of an n-gram embedding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramInjection {
    /// Packed projection of the embedding to the keys of the streams:
    /// [`DecoderShape::residual_length`] rows of
    /// [`input_length`](NgramShape::input_length) columns.
    pub key: DeviceMatrix,
    /// Packed projection of the embedding to the value: `embedding_length`
    /// rows of as many columns, forming one product with
    /// [`key`](Self::key) when it has the format of `key` and begins where the
    /// packed rows of `key` end.
    pub value: DeviceMatrix,
    /// Weights of the RMS normalisations of the keys,
    /// [`DecoderShape::residual_length`] f32.
    pub key_norm: u64,
    /// Weights of the RMS normalisations of the streams that form the
    /// queries, as many f32.
    pub query_norm: u64,
    /// Weights of the RMS normalisations of the gated value, as many f32.
    pub convolution_norm: u64,
    /// Weights of the convolution
    /// ([`pack_convolution_kernel`](crate::decode::pack_convolution_kernel)),
    /// [`kernel_length`](NgramShape::kernel_length) rows of as many f32.
    pub convolution: u64,
    /// Ring of the normalised gated values of the latest tokens,
    /// [`NgramShape::ring_bytes`] bytes, evicted once before its first use.
    pub ring: u64,
}

/// Device addresses of the weights and the sequence state of one layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecoderLayer {
    /// The injection of an n-gram embedding at the beginning of the layer, in
    /// a model with [`DecoderShape::ngram`]; `None` when the layer has none.
    pub injection: Option<NgramInjection>,
    /// Input of the token mixer.
    pub mixer_input: ResidualInput,
    /// The token mixer.
    pub mixer: TokenMixer,
    /// Input of the feed-forward network.
    pub feed_forward_input: ResidualInput,
    /// The feed-forward network.
    pub feed_forward: FeedForward,
}

/// Device addresses of the weights that follow the last layer of a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutputWeights {
    /// Input of the output projection.
    pub input: ResidualInput,
    /// Packed output projection: `vocabulary_size` rows of
    /// `embedding_length` columns.
    pub projection: DeviceMatrix,
}

/// Device addresses of the weights of a model, or of a range of its layers
/// (see the [module documentation](self)).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecoderWeights {
    /// Rotation table of [`rope_table`](crate::decode::rope_table) for
    /// `heads.context` positions.
    pub rope_table: DeviceRegion,
    /// The layers, in order of evaluation.
    pub layers: Vec<DecoderLayer>,
    /// The final normalisation and the output projection; `None` for a range
    /// of layers that others follow, whose steps leave the complete residual of
    /// every token in [`DecoderActivations::residual`] and compute no logits.
    pub output: Option<OutputWeights>,
}

impl DecoderWeights {
    /// The weights that follow the last layer.
    ///
    /// # Errors
    /// [`et_soc1::Error::Limit`] when the decoder has none.
    fn output_weights(&self) -> Result<&OutputWeights> {
        self.output
            .as_ref()
            .ok_or_else(|| limit("logits of a decoder without an output projection".to_owned()))
    }
}

/// Device addresses of the weights of a multi-token prediction layer, which
/// proposes the token after the next from the residual of the model
/// ([`Decoder::with_prediction`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PredictionWeights {
    /// Weight of the RMS normalisation of the token embedding,
    /// `embedding_length` f32.
    pub embedding_norm: u64,
    /// Weight of the RMS normalisation of the preceding residual, whose mean
    /// square extends over all streams: [`DecoderShape::residual_length`] f32.
    pub residual_norm: u64,
    /// Packed projection of the normalised embedding, of `embedding_length`
    /// rows and columns.
    pub embedding_projection: DeviceMatrix,
    /// Packed projection of each stream of the normalised residual, of the
    /// same dimensions. The sum of the two products is the residual of that
    /// stream at the beginning of [`layer`](Self::layer).
    pub residual_projection: DeviceMatrix,
    /// The layer, with an attention of its own caches and without an
    /// injection.
    pub layer: DecoderLayer,
    /// Input of the output projection, which is that of the model.
    pub output_input: ResidualInput,
}

/// Activation buffers of the prediction layer, beside those of the model, which
/// it shares except for the residual and the logits. Each has room for
/// [`batch_capacity`](DecoderActivations::batch_capacity) tokens, except
/// [`logits`](Self::logits).
#[derive(Clone, Copy, Debug)]
pub struct PredictionActivations {
    /// The token embeddings, `embedding_length` f32 for each token, which the
    /// caller writes before [`Decoder::predict`].
    pub embedding: DeviceBuffer<f32>,
    /// The residual of the layer, [`DecoderShape::residual_length`] f32 for
    /// each token.
    pub residual: DeviceBuffer<f32>,
    /// The logits of the last token evaluated, for the tokens of the vocabulary
    /// that the layer may propose ([`Decoder::with_prediction`]).
    pub logits: DeviceBuffer<f32>,
    /// The residual that precedes the first token of a sequence: zero.
    zero_residual: DeviceBuffer<f32>,
}

/// The residuals from which [`Decoder::predict`] proposes: for each token, that
/// of the token before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrecedingResidual {
    /// Zero, for the first token of a sequence alone.
    Zero,
    /// Those that the last step of the model left in
    /// [`DecoderActivations::residual`], from that of the token of this index
    /// within the step onwards.
    Model(u32),
    /// That which the last [`Decoder::predict`] left for the token of this
    /// index within its batch, for one token.
    Prediction(u32),
}

/// Activation buffers of the mixtures of experts, for each token of a batch.
#[derive(Clone, Copy, Debug)]
pub struct MixtureActivations {
    /// Router logits, [`MixtureShape::router_rows`] f32.
    pub logits: DeviceBuffer<f32>,
    /// Routing record of [`RouteArgs`](crate::abi::RouteArgs), as u32 words.
    pub routing: DeviceBuffer<u32>,
}

/// Activation buffers of the block indexers. The projections and the masks are
/// held for each token of a batch; the other buffers serve one token after
/// another.
#[derive(Clone, Copy, Debug)]
pub struct IndexerActivations {
    /// The key projection, then the query projection: `key_length` and
    /// [`IndexerShape::query_elements`] f32.
    pub projections: DeviceBuffer<f32>,
    /// The normalised and rotated query, [`IndexerShape::query_elements`]
    /// f32.
    pub rotated_query: DeviceBuffer<f32>,
    /// Scores of the complete blocks, [`IndexerShape::selection_bytes`]
    /// bytes.
    pub scores: DeviceRegion,
    /// Masks of the positions chosen, [`IndexerShape::selection_bytes`]
    /// bytes for each token of a batch.
    pub selection: DeviceRegion,
}

/// Activation buffers of a residual of several streams, for each token of a
/// batch.
#[derive(Clone, Copy, Debug)]
pub struct StreamActivations {
    /// The normalised streams, [`DecoderShape::residual_length`] f32.
    pub normalised: DeviceBuffer<f32>,
    /// The bottleneck, then the logits of the weights with which the output
    /// of the current part of a layer is to be added to the streams,
    /// [`StreamShape::down_rows`] f32.
    pub bottleneck: DeviceBuffer<f32>,
    /// Gates of the streams before the sigmoid,
    /// [`DecoderShape::residual_length`] f32; during an injection, the gate of
    /// the n-gram embedding for each stream in a line of its own.
    pub gates: DeviceBuffer<f32>,
    /// Output of the latest part of a layer, `embedding_length` f32.
    pub part_output: DeviceBuffer<f32>,
}

/// Activation buffers of the injection of an n-gram embedding, for each token
/// of a batch.
#[derive(Clone, Copy, Debug)]
pub struct NgramActivations {
    /// The embedding, [`NgramShape::input_length`] f32, which the caller
    /// writes before each step.
    pub embedding: DeviceBuffer<f32>,
    /// The key projection of each stream, then the value projection:
    /// [`DecoderShape::residual_length`] and `embedding_length` f32.
    pub projections: DeviceBuffer<f32>,
}

/// Activation buffers shared by every layer.
///
/// The lengths given are those of one token. Each buffer, except
/// [`logits`](Self::logits) and [`workspace`](Self::workspace), has room for
/// [`batch_capacity`](Self::batch_capacity) tokens, whose vectors follow one
/// another without gaps.
#[derive(Clone, Copy, Debug)]
pub struct DecoderActivations {
    /// Tokens that [`Decoder::step_batch`] may evaluate together.
    pub batch_capacity: u32,
    /// Tokens of which [`logits`](Self::logits) holds the logits.
    pub logit_tokens: u32,
    /// The residual `x`, [`DecoderShape::residual_length`] f32, into every
    /// stream of which the caller writes the embedding.
    pub residual: DeviceBuffer<f32>,
    /// The normalised residual `h`, or the gated mean of the normalised
    /// streams.
    pub normalised: DeviceBuffer<f32>,
    /// Query, key, value and gate projections of an attention, or the
    /// convolved queries, keys and values of a Gated DeltaNet.
    pub qkv: DeviceBuffer<f32>,
    /// Output `a` of the token mixer before its output projection, one row
    /// per query head of an attention or value head of a Gated DeltaNet.
    pub mixed: DeviceBuffer<f32>,
    /// Gate and up projections; in a mixture, those of each expert selected
    /// and then of the shared one.
    pub gate_up: DeviceBuffer<f32>,
    /// SwiGLU output `g`; in a mixture, that of each expert in the same
    /// order.
    pub gated: DeviceBuffer<f32>,
    /// Buffers of the block indexers; `None` when the model has none.
    pub indexer: Option<IndexerActivations>,
    /// Buffers of the mixtures; `None` when the model has none.
    pub mixture: Option<MixtureActivations>,
    /// Buffers of the streams; `None` when the residual is a single one.
    pub streams: Option<StreamActivations>,
    /// Buffers of the injection of an n-gram embedding; `None` when the model
    /// has none.
    pub ngram: Option<NgramActivations>,
    /// Logits, `vocabulary_size` f32 for each of
    /// [`logit_tokens`](Self::logit_tokens) tokens, written by
    /// [`Decoder::logits`] and by the steps: those of the last token of a step
    /// come first, except after [`Decoder::step_trial`].
    pub logits: DeviceBuffer<f32>,
    /// Workspace of the attention operator.
    pub workspace: DeviceRegion,
    /// Workspace of the attention over a batch; `None` for a capacity of one
    /// token. Where it does not hold a whole batch, the attention is issued
    /// for as many tokens at a time as it holds.
    pub batch_workspace: Option<DeviceRegion>,
}

/// The numbers of tokens for which a [`Decoder`] has room.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecoderCapacity {
    /// Tokens that one step may evaluate, from 1 to [`MATMUL_MAX_TOKENS`].
    pub batch_tokens: u32,
    /// Tokens of a step that may afterwards be withdrawn
    /// ([`Decoder::step_trial`]), at most
    /// [`batch_tokens`](Self::batch_tokens); zero for none.
    pub trial_tokens: u32,
}

impl DecoderCapacity {
    /// Room for batches of `tokens` tokens, none of which can be withdrawn.
    pub const fn batch(tokens: u32) -> Self {
        Self {
            batch_tokens: tokens,
            trial_tokens: 0,
        }
    }
}

/// Bytes above which the scores of an attention over a batch are not
/// allocated for the whole batch at the full context.
const BATCH_SCORE_BYTES: u64 = 64 << 20;

/// Bytes of the workspace of an attention of `heads` over a batch of up to
/// `batch_capacity` tokens: those of the whole batch at the full context, or
/// if its scores exceed [`BATCH_SCORE_BYTES`], of the tokens whose scores do
/// not, one at least.
fn batch_workspace_bytes(heads: &HeadShape, batch_capacity: u32) -> u64 {
    let bytes = |tokens| {
        attention_batch_workspace_bytes(heads.query_heads, heads.head_dim, heads.context, tokens)
    };
    let score_bytes = BATCH_SCORE_BYTES.max(bytes(1) - bytes(0));
    bytes(batch_capacity).min(bytes(0).saturating_add(score_bytes))
}

impl DecoderActivations {
    /// Allocates the buffers of `shape` for steps of `capacity` on the device
    /// of `launcher`.
    ///
    /// # Errors
    /// [`et_soc1::Error::Limit`] when
    /// [`batch_tokens`](DecoderCapacity::batch_tokens) is outside
    /// `1..=`[`MATMUL_MAX_TOKENS`]; allocation errors; launch and transport
    /// errors evicting the attention workspace.
    pub fn alloc<Tr: Transport>(
        launcher: &DecodeLauncher<'_, Tr>,
        shape: &DecoderShape,
        capacity: DecoderCapacity,
    ) -> Result<Self> {
        let activations = Self::allocate(launcher.device(), shape, capacity)?;
        // As for the workspaces of the launcher, no dirty line left by an
        // earlier process may be written back over the partial results of a
        // split attention.
        launcher.evict_workspace(activations.workspace)?;
        if let Some(workspace) = activations.batch_workspace {
            launcher.evict_workspace(workspace)?;
        }
        Ok(activations)
    }

    /// Allocates the buffers of `shape` on `dev`, without evicting the
    /// attention workspace.
    fn allocate<Tr: Transport>(
        dev: &Device<Tr>,
        shape: &DecoderShape,
        capacity: DecoderCapacity,
    ) -> Result<Self> {
        let batch_capacity = capacity.batch_tokens;
        let logit_tokens = capacity.trial_tokens.max(1);
        if batch_capacity == 0 || batch_capacity > MATMUL_MAX_TOKENS {
            return Err(limit(format!(
                "a batch capacity of {batch_capacity} tokens is not from 1 to {MATMUL_MAX_TOKENS}"
            )));
        }
        let tokens = batch_capacity as usize;
        let embedding_length = shape.embedding_length as usize;
        let mut gated_length = u64::from(shape.feed_forward_length);
        let mut mixture_activations = None;
        if let Some(mixture) = &shape.mixture {
            gated_length = gated_length.max(mixture.gated_length());
            mixture_activations = Some(MixtureActivations {
                logits: dev.alloc_array(tokens * mixture.router_rows() as usize)?,
                routing: dev.alloc_array(tokens * ROUTING_BYTES as usize / 4)?,
            });
        }
        let mut indexer_activations = None;
        if let Some(indexer) = &shape.indexer {
            let query_elements = indexer.query_elements() as usize;
            indexer_activations = Some(IndexerActivations {
                projections: dev
                    .alloc_array(tokens * (indexer.key_length as usize + query_elements))?,
                rotated_query: dev.alloc_array(query_elements)?,
                scores: dev.alloc(indexer.selection_bytes())?,
                selection: dev.alloc(indexer.selection_bytes() * u64::from(batch_capacity))?,
            });
        }
        let residual_length = shape.residual_length() as usize;
        let mut stream_activations = None;
        if let Some(streams) = &shape.streams {
            stream_activations = Some(StreamActivations {
                normalised: dev.alloc_array(tokens * residual_length)?,
                bottleneck: dev.alloc_array(tokens * streams.down_rows() as usize)?,
                gates: dev.alloc_array(tokens * residual_length)?,
                part_output: dev.alloc_array(tokens * embedding_length)?,
            });
        }
        let mut ngram_activations = None;
        if let Some(ngram) = &shape.ngram {
            ngram_activations = Some(NgramActivations {
                embedding: dev.alloc_array(tokens * ngram.input_length as usize)?,
                projections: dev.alloc_array(tokens * (residual_length + embedding_length))?,
            });
        }
        let workspace = dev.alloc(shape.heads.attention_workspace_bytes())?;
        let batch_workspace = if batch_capacity > 1 {
            Some(dev.alloc(batch_workspace_bytes(&shape.heads, batch_capacity))?)
        } else {
            None
        };
        // The gate projection of an attention has the length of its output.
        let mut qkv_length = shape.heads.qkv_elements() + shape.heads.query_elements();
        let mut mixed_length = shape.heads.query_elements();
        if let Some(delta_net) = &shape.delta_net {
            qkv_length = qkv_length.max(delta_net.heads.qkv_elements());
            mixed_length = mixed_length.max(delta_net.heads.output_elements());
        }
        Ok(Self {
            batch_capacity,
            logit_tokens,
            residual: dev.alloc_array(tokens * residual_length)?,
            normalised: dev.alloc_array(tokens * embedding_length)?,
            qkv: dev.alloc_array(tokens * qkv_length as usize)?,
            mixed: dev.alloc_array(tokens * mixed_length as usize)?,
            gate_up: dev.alloc_array(tokens * 2 * gated_length as usize)?,
            gated: dev.alloc_array(tokens * gated_length as usize)?,
            indexer: indexer_activations,
            mixture: mixture_activations,
            streams: stream_activations,
            ngram: ngram_activations,
            logits: dev.alloc_array(logit_tokens as usize * shape.vocabulary_size as usize)?,
            workspace,
            batch_workspace,
        })
    }
}

/// A model on the device, evaluated through a [`DecodeLauncher`], one token or
/// one batch of tokens at a time.
///
/// The decoder holds no sequence state of its own: the caller supplies the
/// position of each token and the addresses of the caches and recurrent
/// states. Attention reads the cache positions `0 ..= position`; a model
/// with Gated DeltaNet layers or an [`NgramInjection`] requires consecutive
/// positions from zero, and one with a block indexer may return only to the
/// first position of a block (see the module documentation). Neither rule can
/// be checked here, and a violation yields wrong logits without an error.
pub struct Decoder<'a, Tr: Transport> {
    launcher: DecodeLauncher<'a, Tr>,
    shape: DecoderShape,
    weights: DecoderWeights,
    activations: DecoderActivations,
    schedule: DecodeSchedule,
    trials: Option<Trials>,
    prediction: Option<Prediction>,
    division: Option<CardDivision<'a, Tr>>,
}

/// The division of every layer of a [`Decoder`] with that of another card.
struct CardDivision<'a, Tr: Transport> {
    link: RefCell<ExchangeLink<'a, Tr>>,
    /// Whether the partial sums of this card include the residual.
    adds_residual: bool,
}

/// The source of the exchanges that an [`OperatorIssuer`] issues.
trait ExchangeSource {
    /// The next exchange, of `length` elements.
    fn exchange(&self, length: u32) -> Result<Exchange>;
}

impl<Tr: Transport> ExchangeSource for RefCell<ExchangeLink<'_, Tr>> {
    fn exchange(&self, length: u32) -> Result<Exchange> {
        self.borrow_mut().exchange(length)
    }
}

/// Exchanges of a program that is not run, which are not reserved.
struct UnreservedExchanges<'d, 'a, Tr: Transport>(&'d RefCell<ExchangeLink<'a, Tr>>);

impl<Tr: Transport> ExchangeSource for UnreservedExchanges<'_, '_, Tr> {
    fn exchange(&self, length: u32) -> Result<Exchange> {
        self.0.borrow().next_exchange(length)
    }
}

/// The records by which the updates of the states of the Gated DeltaNet layers
/// are deferred until the tokens are known to remain.
struct Trials {
    /// Tokens of a step that may be withdrawn.
    capacity: u32,
    /// The rings of the records of each layer; zero for one without a state.
    records: Vec<u64>,
    /// The workspace of the deferred updates, shared by the layers.
    workspace: u64,
    /// The updates of the state of each layer.
    updates: Vec<Cell<StateUpdates>>,
}

/// The tokens whose updates the state of a Gated DeltaNet layer holds, or its
/// records.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct StateUpdates {
    /// The state in memory is that of the tokens before this position.
    settled: u32,
    /// The records hold the updates from there to this position.
    evaluated: u32,
}

/// How the state of a Gated DeltaNet layer is updated by a step.
#[derive(Clone, Copy)]
struct DeferredState {
    /// The records and the workspace; `pending` and `settled` are the updates
    /// before the first token of the step.
    deferral: DeltaRuleDeferral,
    /// Whether the updates of the step are deferred in their turn.
    defers: bool,
}

impl Trials {
    /// Allocates the records of the layers of `weights` for `capacity` tokens
    /// to be withdrawn, and evicts them once.
    fn alloc<Tr: Transport>(
        launcher: &DecodeLauncher<'_, Tr>,
        shape: &DecoderShape,
        weights: &DecoderWeights,
        capacity: u32,
    ) -> Result<Self> {
        let mut records = vec![0; weights.layers.len()];
        let mut workspace = 0;
        if let Some(delta_net) = &shape.delta_net {
            let ring_bytes =
                u64::from(Self::record_rows(capacity)) * delta_net.heads.record_bytes();
            let evicted = |bytes| -> Result<u64> {
                let region = launcher.device().alloc(bytes)?;
                launcher.evict_workspace(region)?;
                Ok(region.addr)
            };
            workspace = evicted(delta_net.heads.workspace_bytes(launcher.n_shires()))?;
            for (records, layer) in records.iter_mut().zip(&weights.layers) {
                if matches!(layer.mixer, TokenMixer::DeltaNet(_)) {
                    *records = evicted(ring_bytes)?;
                }
            }
        }
        Ok(Self {
            capacity,
            updates: vec![Cell::default(); records.len()],
            records,
            workspace,
        })
    }

    /// Rows of the ring of records: the updates pending from one step, and
    /// those of the next.
    const fn record_rows(capacity: u32) -> u32 {
        2 * capacity
    }

    /// How a step of `tokens` tokens from `position` updates the state of layer
    /// `index`.
    ///
    /// # Errors
    /// [`et_soc1::Error::Limit`] when the state holds the update of a token at
    /// or after `position`, or lacks one that is not recorded.
    fn deferred_state(&self, index: usize, position: u32, tokens: u32) -> Result<DeferredState> {
        let StateUpdates { settled, evaluated } = match position {
            0 => StateUpdates::default(),
            _ => self.updates[index].get(),
        };
        if position < settled || position > evaluated {
            return Err(limit(format!(
                "a step from position {position} where the last permits one from {settled} to \
                 {evaluated}"
            )));
        }
        let pending = position - settled;
        Ok(DeferredState {
            deferral: DeltaRuleDeferral {
                records: self.records[index],
                record_rows: Self::record_rows(self.capacity),
                workspace: self.workspace,
                pending,
                settled: pending,
            },
            defers: tokens <= self.capacity,
        })
    }

    /// Records that a step of `tokens` tokens from `position` has updated the
    /// states of `layers`.
    fn advance(&self, layers: Range<usize>, position: u32, tokens: u32) {
        let evaluated = position + tokens;
        let settled = if tokens <= self.capacity {
            position
        } else {
            evaluated
        };
        for layer in &self.updates[layers] {
            layer.set(StateUpdates { settled, evaluated });
        }
    }

    /// Records that the states of all layers are those of the tokens before
    /// `position`.
    fn set_settled(&self, position: u32) {
        for layer in &self.updates {
            layer.set(StateUpdates {
                settled: position,
                evaluated: position,
            });
        }
    }
}

/// The prediction layer of a decoder.
struct Prediction {
    weights: PredictionWeights,
    /// The shape of the model with the part of the vocabulary that the layer
    /// may propose.
    shape: DecoderShape,
    /// The layer as a model of its own.
    model: DecoderWeights,
    activations: PredictionActivations,
    /// The activation buffers of the model with the residual and the logits of
    /// the prediction layer.
    model_activations: DecoderActivations,
}

impl Prediction {
    /// Allocates the buffers of the prediction layer `weights` on `dev`, for the
    /// model `model` of `shape` with the buffers `shared`, to propose the first
    /// `vocabulary_size` tokens of the vocabulary. The residual that precedes a
    /// sequence remains to be written.
    ///
    /// # Errors
    /// [`et_soc1::Error::Limit`] when `model` has no output projection, which
    /// the prediction layer shares, or `vocabulary_size` is zero, exceeds that
    /// of `shape` or is not that of whole cache lines; allocation errors.
    fn allocate<Tr: Transport>(
        dev: &Device<Tr>,
        shape: &DecoderShape,
        model: &DecoderWeights,
        shared: &DecoderActivations,
        weights: PredictionWeights,
        vocabulary_size: u32,
    ) -> Result<Self> {
        check_whole_lines("vocabulary_size of the prediction layer", vocabulary_size)?;
        if vocabulary_size > shape.vocabulary_size {
            return Err(limit(format!(
                "a prediction layer that proposes {vocabulary_size} tokens of a vocabulary of {}",
                shape.vocabulary_size
            )));
        }
        // The layouts of a matrix store its groups of 16 rows consecutively, so
        // that the first rows are a matrix at the same address.
        let shape = DecoderShape {
            vocabulary_size,
            ..*shape
        };
        let projection = model
            .output
            .ok_or_else(|| {
                limit("a prediction layer in a decoder without an output projection".to_owned())
            })?
            .projection;
        let tokens = shared.batch_capacity as usize;
        let residual_length = shape.residual_length() as usize;
        let activations = PredictionActivations {
            embedding: dev.alloc_array(tokens * shape.embedding_length as usize)?,
            residual: dev.alloc_array(tokens * residual_length)?,
            logits: dev.alloc_array(shape.vocabulary_size as usize)?,
            zero_residual: dev.alloc_array(residual_length)?,
        };
        Ok(Self {
            weights,
            shape,
            model: DecoderWeights {
                rope_table: model.rope_table,
                layers: vec![weights.layer],
                output: Some(OutputWeights {
                    input: weights.output_input,
                    projection,
                }),
            },
            activations,
            model_activations: DecoderActivations {
                residual: activations.residual,
                logits: activations.logits,
                logit_tokens: 1,
                ..*shared
            },
        })
    }

    /// The issuer of the operators of the layer, as a model of its own.
    fn issuer(&self) -> OperatorIssuer<'_> {
        OperatorIssuer {
            shape: &self.shape,
            weights: &self.model,
            activations: &self.model_activations,
            trials: None,
            completes_residual: true,
            division: None,
        }
    }
}

/// Checks that the rings and the open keys of a model of `shape` hold, when all
/// of `tokens` tokens of a step are withdrawn, what the tokens before them
/// left.
fn check_trial(shape: &DecoderShape, tokens: u32) -> Result<()> {
    let later_tokens = tokens.saturating_sub(1);
    if let Some(ngram) = &shape.ngram {
        let rows = ngram.convolution().span() + u64::from(later_tokens);
        if u64::from(ngram.ring_rows) < rows {
            return Err(limit(format!(
                "ring_rows ({}) of the n-gram embedding must be at least {rows} for {tokens} \
                 tokens to be withdrawn",
                ngram.ring_rows
            )));
        }
    }
    if let Some(indexer) = &shape.indexer {
        let blocks = 1 + later_tokens.div_ceil(indexer.block_length);
        if indexer.open_blocks < blocks {
            return Err(limit(format!(
                "open_blocks ({}) of the block indexer must be at least {blocks} for {tokens} \
                 tokens to be withdrawn",
                indexer.open_blocks
            )));
        }
    }
    Ok(())
}

/// Checks that `input`, that of the part of a model named `part`, reads a
/// residual of the kind that `shape` has.
fn check_input(shape: &DecoderShape, part: &str, input: &ResidualInput) -> Result<()> {
    if matches!(input, ResidualInput::Streams(_)) == shape.streams.is_some() {
        Ok(())
    } else {
        Err(limit(format!(
            "{part} and the shape of the model differ in having several residual streams"
        )))
    }
}

/// Checks that `shape` has the dimensions of the networks of `layer`, of
/// index `index`, and a residual of the kind that they read.
fn check_layer(shape: &DecoderShape, index: usize, layer: &DecoderLayer) -> Result<()> {
    for input in [&layer.mixer_input, &layer.feed_forward_input] {
        check_input(shape, &format!("layer {index}"), input)?;
    }
    if layer.injection.is_some() && shape.ngram.is_none() {
        return Err(limit(format!(
            "layer {index} injects an n-gram embedding, of which the model has no shape"
        )));
    }
    if let TokenMixer::Attention(attention) = &layer.mixer
        && attention.indexer.is_some()
        && shape.indexer.is_none()
    {
        return Err(limit(format!(
            "layer {index} has a block indexer, of which the model has no shape"
        )));
    }
    if matches!(layer.mixer, TokenMixer::DeltaNet(_)) && shape.delta_net.is_none() {
        return Err(limit(format!(
            "layer {index} is a Gated DeltaNet, of which the model has no shape"
        )));
    }
    match &layer.feed_forward {
        FeedForward::Dense { .. } if shape.feed_forward_length == 0 => Err(limit(format!(
            "layer {index} has a dense feed-forward network, of which the model has no length"
        ))),
        FeedForward::Dense { .. } => Ok(()),
        FeedForward::Mixture(mixture) => {
            let mixture_shape = shape.mixture.as_ref().ok_or_else(|| {
                limit(format!(
                    "layer {index} is a mixture of experts, of which the model has no shape"
                ))
            })?;
            if mixture.shared.is_some() != mixture_shape.shared_length.is_some() {
                return Err(limit(format!(
                    "layer {index} and the shape of its mixture differ in having a shared expert"
                )));
            }
            Ok(())
        }
    }
}

/// Checks that the rings of the Gated DeltaNet layers hold the projections of
/// `tokens` tokens together with the history of the first of them.
fn check_ring_rows(shape: &DecoderShape, tokens: u32) -> Result<()> {
    if let Some(delta_net) = &shape.delta_net {
        let rows = u64::from(delta_net.convolution_length) + u64::from(tokens.saturating_sub(1));
        if u64::from(delta_net.ring_rows) < rows {
            return Err(limit(format!(
                "ring_rows ({}) of a Gated DeltaNet must be at least {rows} for batches of \
                 {tokens} tokens",
                delta_net.ring_rows
            )));
        }
    }
    Ok(())
}

impl<'a, Tr: Transport> Decoder<'a, Tr> {
    /// A decoder of the model `shape` whose weights are at `weights`, with
    /// activation buffers allocated on the device of `launcher` and the
    /// attention workspace evicted from its caches once. It evaluates one token
    /// at a time; see [`with_batch_capacity`](Self::with_batch_capacity).
    ///
    /// # Errors
    /// As [`DecoderShape::validate`]; [`et_soc1::Error::Limit`] when
    /// `weights` has no layers, a Gated DeltaNet layer for which `shape`
    /// has no [`delta_net`](DecoderShape::delta_net), a block indexer for which
    /// it has no [`indexer`](DecoderShape::indexer), an injection for which it
    /// has no [`ngram`](DecoderShape::ngram), a mixture for which it
    /// has no [`mixture`](DecoderShape::mixture) or which differs from it in
    /// having a shared expert, a dense network of zero
    /// [`feed_forward_length`](DecoderShape::feed_forward_length), or an input
    /// that differs from [`streams`](DecoderShape::streams) in the kind of
    /// residual; allocation
    /// errors; launch and transport errors evicting the attention workspace.
    pub fn new(
        launcher: DecodeLauncher<'a, Tr>,
        shape: DecoderShape,
        weights: DecoderWeights,
    ) -> Result<Self> {
        Self::with_capacity(launcher, shape, weights, DecoderCapacity::batch(1))
    }

    /// As [`new`](Self::new), with activation buffers for batches of up to
    /// `batch_capacity` tokens ([`step_batch`](Self::step_batch)).
    ///
    /// # Errors
    /// As [`new`](Self::new); [`et_soc1::Error::Limit`] when `batch_capacity`
    /// is outside `1..=`[`MATMUL_MAX_TOKENS`], or the rings of the Gated
    /// DeltaNet layers have too few rows for it
    /// ([`DeltaNetShape::ring_rows`]).
    pub fn with_batch_capacity(
        launcher: DecodeLauncher<'a, Tr>,
        shape: DecoderShape,
        weights: DecoderWeights,
        batch_capacity: u32,
    ) -> Result<Self> {
        let capacity = DecoderCapacity::batch(batch_capacity);
        Self::with_capacity(launcher, shape, weights, capacity)
    }

    /// As [`new`](Self::new), for steps of `capacity`, whose
    /// [`trial_tokens`](DecoderCapacity::trial_tokens) may be withdrawn
    /// ([`step_trial`](Self::step_trial)).
    ///
    /// For these the decoder records which updates the states of the Gated
    /// DeltaNet layers hold. The states must then be advanced by this decoder
    /// alone; see [`settle`](Self::settle) and
    /// [`set_settled`](Self::set_settled) for copies of them.
    ///
    /// # Errors
    /// As [`with_batch_capacity`](Self::with_batch_capacity);
    /// [`et_soc1::Error::Limit`] when `trial_tokens` exceeds `batch_tokens`, or
    /// the ring of the n-gram embedding ([`NgramShape::ring_rows`]) or the open
    /// blocks of the indexers ([`IndexerShape::open_blocks`]) are too few for
    /// it.
    pub fn with_capacity(
        launcher: DecodeLauncher<'a, Tr>,
        shape: DecoderShape,
        weights: DecoderWeights,
        capacity: DecoderCapacity,
    ) -> Result<Self> {
        shape.validate()?;
        check_ring_rows(&shape, capacity.batch_tokens)?;
        if capacity.trial_tokens > capacity.batch_tokens {
            return Err(limit(format!(
                "{} tokens to be withdrawn exceed a batch of {}",
                capacity.trial_tokens, capacity.batch_tokens
            )));
        }
        check_trial(&shape, capacity.trial_tokens)?;
        if weights.layers.is_empty() {
            return Err(limit("a model without layers".to_owned()));
        }
        for (index, layer) in weights.layers.iter().enumerate() {
            check_layer(&shape, index, layer)?;
        }
        if let Some(output) = &weights.output {
            check_input(&shape, "the output projection", &output.input)?;
        }
        let activations = DecoderActivations::alloc(&launcher, &shape, capacity)?;
        let trials = match capacity.trial_tokens {
            0 => None,
            tokens => Some(Trials::alloc(&launcher, &shape, &weights, tokens)?),
        };
        Ok(Self {
            launcher,
            shape,
            weights,
            activations,
            schedule: DecodeSchedule::default(),
            trials,
            prediction: None,
            division: None,
        })
    }

    /// The decoder as that of one of two cards between which every layer is
    /// divided; see "Layers divided between two cards" in the
    /// [module documentation](self). `peer` is connected to the thread that
    /// drives the other card, which must run the same steps in the same order.
    /// The decoder of exactly one of the two cards `adds_residual`.
    ///
    /// The steps are run as programs ([`DecodeSchedule::Program`]); an error of
    /// one of them leaves the exchanges in an unknown state, after which the
    /// decoder runs no further step.
    ///
    /// # Errors
    /// [`et_soc1::Error::Limit`] for a model with mixtures of experts or a
    /// decoder with a prediction layer, whose division is not supported;
    /// otherwise as [`ExchangeLink::new`].
    pub fn with_exchange(mut self, peer: ExchangePeer, adds_residual: bool) -> Result<Self> {
        if self.shape.mixture.is_some() || self.prediction.is_some() {
            return Err(divided_layers_lack(
                "mixtures of experts and prediction layers",
            ));
        }
        let length = self.activations.batch_capacity * self.shape.embedding_length;
        self.division = Some(CardDivision {
            link: RefCell::new(ExchangeLink::new(&self.launcher, peer, length)?),
            adds_residual,
        });
        Ok(self)
    }

    /// Limits the time from one exchange of a step to the next; see
    /// [`ExchangeLink::set_timeout`]. Without effect on a decoder that is not
    /// divided.
    pub fn set_exchange_timeout(&mut self, timeout: Duration) {
        if let Some(division) = &mut self.division {
            division.link.get_mut().set_timeout(timeout);
        }
    }

    /// Checks that the layers are not divided, as `operation` requires.
    fn check_undivided(&self, operation: &str) -> Result<()> {
        match self.division {
            Some(_) => Err(divided_layers_lack(operation)),
            None => Ok(()),
        }
    }

    /// The decoder with the prediction layer `weights`, whose activation
    /// buffers are allocated ([`predict`](Self::predict)). The steps of the
    /// model then leave the complete residual of every token in
    /// [`DecoderActivations::residual`], for which those of a model of several
    /// streams have one further phase when they compute no logits.
    ///
    /// The layer proposes the first `vocabulary_size` tokens of the vocabulary
    /// alone, a multiple of 16: its output projection reads only these rows of
    /// that of the model. Where the later tokens are the rarer ones, as in a
    /// vocabulary of byte pairs in the order of their merges, a part of the
    /// vocabulary proposes nearly as well at a fraction of the cycles.
    ///
    /// # Errors
    /// [`et_soc1::Error::Limit`] when the decoder has no output projection,
    /// `vocabulary_size` is zero, exceeds that of the model or is not a
    /// multiple of 16, or the layer has an injection or a recurrent state, or
    /// differs from the shape of the model as in [`new`](Self::new);
    /// allocation and transport errors.
    pub fn with_prediction(
        mut self,
        weights: PredictionWeights,
        vocabulary_size: u32,
    ) -> Result<Self> {
        self.check_undivided("a prediction layer")?;
        let shape = &self.shape;
        check_layer(shape, 0, &weights.layer)?;
        check_input(shape, "the prediction layer", &weights.output_input)?;
        if weights.layer.injection.is_some()
            || !matches!(weights.layer.mixer, TokenMixer::Attention(_))
        {
            return Err(limit(
                "a prediction layer with a recurrent state is not supported".to_owned(),
            ));
        }
        let dev = self.launcher.device();
        let prediction = Prediction::allocate(
            dev,
            shape,
            &self.weights,
            &self.activations,
            weights,
            vocabulary_size,
        )?;
        let zeros = vec![0.0; shape.residual_length() as usize];
        dev.write_buffer(&prediction.activations.zero_residual, &zeros)?;
        self.prediction = Some(prediction);
        Ok(self)
    }

    /// The activation buffers of the prediction layer; `None` without one.
    pub fn prediction_activations(&self) -> Option<&PredictionActivations> {
        self.prediction
            .as_ref()
            .map(|prediction| &prediction.activations)
    }

    /// Tokens of a step that may be withdrawn
    /// ([`DecoderCapacity::trial_tokens`]).
    pub fn trial_capacity(&self) -> u32 {
        self.trials.as_ref().map_or(0, |trials| trials.capacity)
    }

    /// How [`step`](Self::step) issues the operators.
    pub fn schedule(&self) -> DecodeSchedule {
        self.schedule
    }

    /// Sets how [`step`](Self::step) issues the operators.
    pub fn set_schedule(&mut self, schedule: DecodeSchedule) {
        self.schedule = schedule;
    }

    /// The launcher of the operators.
    pub fn launcher(&self) -> &DecodeLauncher<'a, Tr> {
        &self.launcher
    }

    /// The dimensions of the model.
    pub fn shape(&self) -> &DecoderShape {
        &self.shape
    }

    /// The device addresses of the weights.
    pub fn weights(&self) -> &DecoderWeights {
        &self.weights
    }

    /// The activation buffers.
    pub fn activations(&self) -> &DecoderActivations {
        &self.activations
    }

    /// Launches and execution cycles of each operator, and the phases and
    /// cycles of each within programs; see [`DecodeLauncher::profile`].
    ///
    /// # Errors
    /// As [`DecodeLauncher::profile`].
    pub fn profile(&self) -> Result<LaunchProfile> {
        self.launcher.profile()
    }

    /// Clears the launch profile and the phase record.
    ///
    /// # Errors
    /// As [`DecodeLauncher::clear_profile`].
    pub fn clear_profile(&self) -> Result<()> {
        self.launcher.clear_profile()
    }

    /// Sets whether the programs of later steps add the cycles of each phase
    /// to the phase record; see [`DecodeLauncher::set_phase_profile`].
    pub fn set_phase_profile(&self, enabled: bool) {
        self.launcher.set_phase_profile(enabled);
    }

    /// The phases and cycles of each phase index of the programs of the
    /// steps run with the phase record ([`set_phase_profile`]), with the
    /// operator and matrix of that phase in the program of a step with
    /// logits; empty when no such program has run. Entries beyond the
    /// phases of that program (from programs not built by the decoder) are
    /// omitted.
    ///
    /// [`set_phase_profile`]: Self::set_phase_profile
    ///
    /// # Errors
    /// As [`DecodeLauncher::phase_profile`] and [`program`](Self::program).
    pub fn phase_profile(&self) -> Result<Vec<StepPhaseTotal>> {
        let totals = self.launcher.phase_profile()?;
        if totals.is_empty() {
            return Ok(Vec::new());
        }
        // The phases of a step do not depend on its position.
        let logits = self.weights.output.is_some();
        let program = match &self.division {
            Some(division) => {
                let exchanges = UnreservedExchanges(&division.link);
                self.token_program(self.issuer_with(Some(&exchanges)), 0, logits)?
            }
            None => self.token_program(self.issuer(), 0, logits)?,
        };
        Ok(totals
            .into_iter()
            .zip(program.operators().iter().zip(program.matrices()))
            .enumerate()
            .map(|(phase, (total, (&operator, &matrix)))| StepPhaseTotal {
                phase: phase as u32,
                operator,
                matrix,
                total,
            })
            .collect())
    }

    /// The program of the step at `position` ([`step`](Self::step) with
    /// [`DecodeSchedule::Program`]), built but not run. A decoder with
    /// [`trial_tokens`](DecoderCapacity::trial_tokens) does not learn that the
    /// caller has run it, for which [`step`](Self::step) must be used instead.
    ///
    /// # Errors
    /// As [`layers`](Self::layers) and [`logits`](Self::logits), before
    /// launch; [`et_soc1::Error::Limit`] when the step exceeds
    /// [`crate::abi::PROGRAM_MAX_PHASES`] phases, or the layers are divided
    /// between two cards ([`with_exchange`](Self::with_exchange)).
    pub fn program(&self, position: u32, logits: bool) -> Result<DecodeProgram<'_, 'a, Tr>> {
        self.check_undivided("a program run by the caller")?;
        self.token_program(self.issuer(), position, logits)
    }

    /// The program of the step of one token at `position`, by `issuer`.
    fn token_program(
        &self,
        issuer: OperatorIssuer<'_>,
        position: u32,
        logits: bool,
    ) -> Result<DecodeProgram<'_, 'a, Tr>> {
        let mut program = self.launcher.program();
        issuer.issue_step(&mut program, position, 1, last_logits(1, logits))?;
        Ok(program)
    }

    /// Runs `program`, with its exchanges if the layers are divided.
    fn run_program(&self, program: &DecodeProgram<'_, 'a, Tr>) -> Result<()> {
        match &self.division {
            Some(division) => division.link.borrow_mut().run(program)?,
            None => program.run()?,
        };
        Ok(())
    }

    /// The programs of a batch of tokens, to be run in order: the layers, and
    /// then the logits of the tokens in the range `logits`, each issued into the last program that has room for all
    /// of its phases.
    fn batch_programs(
        &self,
        position: u32,
        tokens: u32,
        logits: Range<u32>,
    ) -> Result<Vec<DecodeProgram<'_, 'a, Tr>>> {
        let issuer = self.issuer();
        let layers = self.weights.layers.len();
        let mut programs: Vec<DecodeProgram<'_, 'a, Tr>> = Vec::new();
        for index in 0..=layers {
            let mut part = self.launcher.program();
            if index < layers {
                issuer.issue_layer(&mut part, index, position, tokens)?;
            } else {
                issuer.issue_output(&mut part, tokens, logits.clone())?;
            }
            match programs.last_mut() {
                Some(last) if last.len() + part.len() <= PROGRAM_MAX_PHASES as usize => {
                    last.append(&mut part)?;
                }
                _ => programs.push(part),
            }
        }
        Ok(programs)
    }

    /// Runs every layer on the residual stream for the token at `position`,
    /// appending its keys and values to the caches, and then, if `logits`,
    /// the final normalisation and output projection; the operators are
    /// issued as [`schedule`](Self::schedule) gives.
    ///
    /// # Errors
    /// [`et_soc1::Error::Limit`] when `logits` are required of a decoder
    /// without an output projection ([`DecoderWeights::output`]), before the
    /// first launch; as [`layers`](Self::layers) and
    /// [`logits`](Self::logits); with [`DecodeSchedule::Program`], as
    /// [`DecodeProgram::run`](crate::decode::DecodeProgram::run).
    pub fn step(&self, position: u32, logits: bool) -> Result<()> {
        self.run_step(position, 1, last_logits(1, logits))
    }

    /// Runs the step of `tokens` tokens from `position` with the logits of
    /// those in the range `logits`, and records the updates of the states.
    fn run_step(&self, position: u32, tokens: u32, logits: Range<u32>) -> Result<()> {
        if !logits.is_empty() {
            // Reported before the first launch under every schedule.
            self.weights.output_weights()?;
        }
        match self.schedule {
            DecodeSchedule::Launches => {
                self.check_undivided("a step of single launches")?;
                self.issuer()
                    .issue_step(&mut &self.launcher, position, tokens, logits)?;
            }
            DecodeSchedule::Program if tokens == 1 => {
                let program = self.token_program(self.issuer(), position, !logits.is_empty())?;
                self.run_program(&program)?;
            }
            DecodeSchedule::Program => {
                let programs = self.batch_programs(position, tokens, logits)?;
                self.run_unrecorded(&programs)?;
            }
        }
        if let Some(trials) = &self.trials {
            trials.advance(0..self.weights.layers.len(), position, tokens);
        }
        Ok(())
    }

    /// Runs `programs`, whose phases are not those of a step, without the phase
    /// record.
    fn run_unrecorded(&self, programs: &[DecodeProgram<'_, 'a, Tr>]) -> Result<()> {
        let phase_profile = self.launcher.phase_profile_enabled();
        self.launcher.set_phase_profile(false);
        let result = programs
            .iter()
            .try_for_each(|program| self.run_program(program));
        self.launcher.set_phase_profile(phase_profile);
        result
    }

    /// Checks that a step of `tokens` tokens from `position` is within
    /// `capacity` tokens and the context.
    fn check_step(&self, position: u32, tokens: u32, capacity: u32) -> Result<()> {
        if tokens == 0 || tokens > capacity {
            return Err(limit(format!(
                "a batch of {tokens} tokens is not from 1 to {capacity}"
            )));
        }
        let context = self.shape.heads.context;
        if position
            .checked_add(tokens)
            .is_none_or(|positions| positions > context)
        {
            return Err(limit(format!(
                "{tokens} tokens from position {position} exceed a context of {context}"
            )));
        }
        Ok(())
    }

    /// Runs every layer on the residuals of `tokens` tokens, the first of which
    /// is at `position` and the others at the positions that follow, and then,
    /// if `logits`, the final normalisation and output projection for the last
    /// of them. The caller has written the embeddings of the tokens one after
    /// another to [`DecoderActivations::residual`], and in a model with an
    /// [`NgramInjection`] likewise to [`NgramActivations::embedding`].
    ///
    /// The result is that of as many calls of [`step`](Self::step), up to the
    /// rounding of the products and of the RMS normalisations, which sum their
    /// terms in another order. One token is evaluated by [`step`](Self::step)
    /// itself.
    ///
    /// With [`DecodeSchedule::Program`] the batch is one program or, where it
    /// has more than [`PROGRAM_MAX_PHASES`] phases, several. Their phases are
    /// not those of a step, and are left out of the phase record
    /// ([`phase_profile`](Self::phase_profile)); [`profile`](Self::profile)
    /// includes them.
    ///
    /// # Errors
    /// [`et_soc1::Error::Limit`] when `tokens` is zero or exceeds
    /// [`DecoderActivations::batch_capacity`], a position is not below the
    /// cache capacity, or the phases of one layer exceed
    /// [`PROGRAM_MAX_PHASES`], all before the first launch; otherwise as
    /// [`step`](Self::step).
    pub fn step_batch(&self, position: u32, tokens: u32, logits: bool) -> Result<()> {
        self.check_step(position, tokens, self.activations.batch_capacity)?;
        self.run_step(position, tokens, last_logits(tokens, logits))
    }

    /// As [`step_batch`](Self::step_batch), with the logits of every token,
    /// consecutively in [`DecoderActivations::logits`], for the trial of tokens
    /// that have been proposed and may be rejected.
    ///
    /// After a step of at most [`trial_tokens`](DecoderCapacity::trial_tokens)
    /// tokens, whether by this function or by another, the next step may begin
    /// at any position from that of its first token to that after its last,
    /// which withdraws the tokens from that position onwards. After a step of
    /// more tokens the next must follow the last of them.
    ///
    /// # Errors
    /// [`et_soc1::Error::Limit`] when `tokens` exceeds `trial_tokens`;
    /// otherwise as [`step_batch`](Self::step_batch).
    pub fn step_trial(&self, position: u32, tokens: u32) -> Result<()> {
        self.check_step(position, tokens, self.trial_capacity())?;
        self.run_step(position, tokens, 0..tokens)
    }

    /// Applies the updates of the tokens before `position` that are pending to
    /// the states of the Gated DeltaNet layers, so that a copy of the states is
    /// that of the sequence up to `position`. None of these tokens can then be
    /// withdrawn. The states of a decoder without
    /// [`trial_tokens`](DecoderCapacity::trial_tokens) are always complete.
    ///
    /// # Errors
    /// [`et_soc1::Error::Limit`] when a step could not begin at `position`;
    /// launch and transport errors.
    pub fn settle(&self, position: u32) -> Result<()> {
        let Some(trials) = &self.trials else {
            return Ok(());
        };
        let mut program = self.launcher.program();
        self.issuer().issue_settlement(&mut program, position)?;
        if !program.is_empty() {
            self.run_unrecorded(&[program])?;
        }
        trials.set_settled(position);
        Ok(())
    }

    /// Records that the caller has written the states of the Gated DeltaNet
    /// layers of the sequence up to `position`, from a copy made after
    /// [`settle`](Self::settle) at that position.
    pub fn set_settled(&self, position: u32) {
        if let Some(trials) = &self.trials {
            trials.set_settled(position);
        }
    }

    /// Runs the prediction layer for `tokens` tokens from `position`, whose
    /// embeddings the caller has written to
    /// [`PredictionActivations::embedding`], each with the residual of the
    /// token before it that `preceding` gives; and then, if `logits`, computes
    /// the logits of the last token to [`PredictionActivations::logits`]. Those
    /// of the token at position `p` propose the token at `p + 1`.
    ///
    /// The layer appends to the caches of its own, and must evaluate every
    /// token of a sequence. It may return to an earlier position as the model
    /// may after a step ([`step_trial`](Self::step_trial)), which overwrites
    /// the caches from there. The phases are left out of the phase record.
    ///
    /// # Errors
    /// [`et_soc1::Error::Limit`] without a prediction layer, when `tokens` is
    /// zero or exceeds [`DecoderActivations::batch_capacity`], a position is
    /// not below the cache capacity, or `preceding` does not have a residual
    /// for each token; launch and transport errors.
    pub fn predict(
        &self,
        position: u32,
        tokens: u32,
        preceding: PrecedingResidual,
        logits: bool,
    ) -> Result<()> {
        let prediction = self
            .prediction
            .as_ref()
            .ok_or_else(|| limit("a decoder without a prediction layer".to_owned()))?;
        let capacity = self.activations.batch_capacity;
        self.check_step(position, tokens, capacity)?;
        let residual_length = self.shape.residual_length();
        let (buffer, first, count) = match preceding {
            PrecedingResidual::Zero => (prediction.activations.zero_residual, 0, 1),
            PrecedingResidual::Model(first) => (self.activations.residual, first, capacity),
            PrecedingResidual::Prediction(token) => {
                let count = token.saturating_add(1).min(capacity);
                (prediction.activations.residual, token, count)
            }
        };
        if first
            .checked_add(tokens)
            .is_none_or(|residuals| residuals > count)
        {
            return Err(limit(format!(
                "{tokens} tokens from the residual {first} of {count}"
            )));
        }
        let residuals = TokenVectors::packed(buffer.addr(), residual_length)?.from_token(first);
        let issuer = prediction.issuer();
        let queue = &mut &self.launcher;
        let logits = last_logits(tokens, logits);
        match self.schedule {
            DecodeSchedule::Launches => {
                issuer.issue_prediction_input(queue, prediction, residuals, tokens)?;
                issuer.issue_step(queue, position, tokens, logits)
            }
            DecodeSchedule::Program => {
                let mut program = self.launcher.program();
                issuer.issue_prediction_input(&mut program, prediction, residuals, tokens)?;
                issuer.issue_step(&mut program, position, tokens, logits)?;
                self.run_unrecorded(&[program])
            }
        }
    }

    /// Runs every layer on the residual stream for the token at `position`,
    /// appending its keys and values to the caches.
    ///
    /// # Errors
    /// As the argument builders of [`crate::decode`], in particular when
    /// `position` is not below the cache capacity; launch and transport
    /// errors.
    pub fn layers(&self, position: u32) -> Result<()> {
        self.check_undivided("a step of single launches")?;
        self.issuer()
            .issue_step(&mut &self.launcher, position, 1, 0..0)?;
        if let Some(trials) = &self.trials {
            trials.advance(0..self.weights.layers.len(), position, 1);
        }
        Ok(())
    }

    /// Runs layer `index` on the residual stream for the token at
    /// `position`.
    ///
    /// In a model of several streams, the output of the feed-forward network
    /// remains in [`StreamActivations::part_output`], and is added to the
    /// streams by the next layer or by [`logits`](Self::logits); layer 0
    /// begins a token, and adds nothing at its beginning.
    ///
    /// # Errors
    /// [`et_soc1::Error::Limit`] when `index` is out of range; as
    /// [`layers`](Self::layers).
    pub fn layer(&self, index: usize, position: u32) -> Result<()> {
        self.check_undivided("a step of single launches")?;
        self.issuer()
            .issue_layer(&mut &self.launcher, index, position, 1)?;
        if let Some(trials) = &self.trials {
            trials.advance(index..index + 1, position, 1);
        }
        Ok(())
    }

    /// Applies the final normalisation, or stream mixer, and the output
    /// projection to the residual of one token, the first of
    /// [`DecoderActivations::residual`], writing
    /// [`DecoderActivations::logits`].
    ///
    /// # Errors
    /// [`et_soc1::Error::Limit`] for a decoder without an output projection; as
    /// the argument builders of [`crate::decode`]; launch and transport errors.
    pub fn logits(&self) -> Result<()> {
        self.issuer().issue_logits(&mut &self.launcher, 0..1, 0..1)
    }

    /// The issuer of the operators of this decoder.
    fn issuer(&self) -> OperatorIssuer<'_> {
        self.issuer_with(
            self.division
                .as_ref()
                .map(|division| &division.link as &dyn ExchangeSource),
        )
    }

    /// The issuer of the operators of this decoder, which takes the exchanges
    /// of divided layers from `exchanges`.
    fn issuer_with<'d>(&'d self, exchanges: Option<&'d dyn ExchangeSource>) -> OperatorIssuer<'d> {
        let division = self.division.as_ref().zip(exchanges);
        OperatorIssuer {
            division: division.map(|(division, exchanges)| LayerDivision {
                exchanges,
                adds_residual: division.adds_residual,
            }),
            shape: &self.shape,
            weights: &self.weights,
            activations: &self.activations,
            trials: self.trials.as_ref(),
            completes_residual: self.prediction.is_some() || self.weights.output.is_none(),
        }
    }
}

/// The error of `operation`, which divided layers do not admit.
fn divided_layers_lack(operation: &str) -> et_soc1::Error {
    limit(format!(
        "layers divided between two cards do not admit {operation}"
    ))
}

/// The range of the last of `tokens` tokens if `logits` are to be computed, and
/// otherwise an empty one.
fn last_logits(tokens: u32, logits: bool) -> Range<u32> {
    if logits { tokens - 1..tokens } else { 0..0 }
}

/// The normalisation by `weight` of the streams `residual` of the tokens of a
/// batch to `output`, both of consecutive vectors of all the streams and
/// beginning with token `first`. The output of the latest part of a layer, if
/// the normalisation `follows` one, is first added with the logits of its
/// weights.
#[derive(Clone, Copy)]
struct StreamRead {
    residual: TokenVectors,
    weight: u64,
    output: TokenVectors,
    follows: bool,
    first: u32,
}

impl StreamRead {
    fn operator(self, shape: &DecoderShape, buffers: &StreamActivations) -> Result<BatchOperator> {
        let streams = shape
            .streams
            .as_ref()
            .ok_or_else(|| limit("residual streams in a model without their shape".to_owned()))?;
        let length = shape.embedding_length;
        let bottleneck = TokenVectors::packed(buffers.bottleneck.addr(), streams.down_rows())?;
        let vectors = TokenVectors::packed(buffers.part_output.addr(), length)?;
        let logits = bottleneck.offset(u64::from(streams.rank) * 4);
        Ok(BatchOperator::StreamNorm {
            buffers: StreamNormBuffers {
                residual: self.residual.from_token(self.first).address,
                weight: self.weight,
                output: self.output.from_token(self.first).address,
                addend: self.follows.then(|| StreamAddend {
                    vector: vectors.from_token(self.first).address,
                    logits: logits.from_token(self.first).address,
                    scale: streams.mean_scale(),
                }),
            },
            addend_stride_bytes: vectors.stride_bytes,
            logits_stride_bytes: logits.stride_bytes,
            length,
            n_streams: streams.count,
            epsilon: shape.rms_norm_epsilon,
        })
    }
}

/// Issues the product of the `(rows, cols)` matrix `weights` with the vector
/// of each of `tokens` tokens to `queue`: a matrix-vector product for one
/// token, and otherwise a matrix-matrix product.
fn issue_product<Q: OperatorQueue>(
    queue: &mut Q,
    weights: DeviceMatrix,
    input: TokenVectors,
    addend: Option<TokenVectors>,
    output: TokenVectors,
    shape: (u32, u32),
    tokens: u32,
) -> Result<()> {
    if tokens == 1 {
        let (rows, cols) = shape;
        let addend = addend.map(|vectors| vectors.address);
        queue.matvec(weights, input.address, addend, output.address, rows, cols)
    } else {
        queue.matmul(weights, input, addend, output, shape, tokens)
    }
}

/// Issues the products of `tokens` tokens with the `slots` matrices of
/// `weights` that the routing record of each selects to `queue`: as
/// matrix-matrix products over as many tokens as the queue admits, and as a
/// matrix-vector product for a token alone.
fn issue_routed_product<Q: OperatorQueue>(
    queue: &mut Q,
    weights: &MatrixArray,
    slots: u32,
    combination: RoutedCombination,
    buffers: RoutedMatmulBuffers,
    tokens: u32,
) -> Result<()> {
    let greatest = queue
        .routed_matmul_tokens(weights, slots, combination)
        .max(1);
    let mut token = 0;
    while token < tokens {
        let count = greatest.min(tokens - token);
        let buffers = buffers.from_token(token);
        if count == 1 {
            queue.routed_matvec(weights, slots, combination, &buffers.first())?;
        } else {
            queue.routed_matmul(weights, slots, combination, &buffers, count)?;
        }
        token += count;
    }
    Ok(())
}

/// Issues the products of `matrices`, given with their rows, and the vectors
/// of `columns` f32 of `tokens` tokens at `input` to `queue`, one for each run
/// of adjacent matrices ([`adjacent_products`]), the outputs of each token
/// concatenated at its vector of `output` and the addends of every token, if
/// any, at `bias`.
fn issue_projections<Q: OperatorQueue>(
    queue: &mut Q,
    matrices: &[(DeviceMatrix, u32)],
    input: TokenVectors,
    columns: u32,
    bias: Option<u64>,
    output: TokenVectors,
    tokens: u32,
) -> Result<()> {
    for product in adjacent_products(matrices, columns) {
        let offset = u64::from(product.first_row) * 4;
        issue_product(
            queue,
            product.weights,
            input,
            bias.map(|bias| TokenVectors::shared(bias + offset)),
            output.offset(offset),
            (product.rows, columns),
            tokens,
        )?;
    }
    Ok(())
}

/// Issues the operators of a decoding step to an [`OperatorQueue`], for one
/// token or for a batch of tokens at consecutive positions. It holds no
/// launcher, so that the sequence of operators can be examined without a
/// device.
struct OperatorIssuer<'d> {
    shape: &'d DecoderShape,
    weights: &'d DecoderWeights,
    activations: &'d DecoderActivations,
    /// The deferral of the updates of the states, if any.
    trials: Option<&'d Trials>,
    /// Whether every step adds the output of the last layer to the streams of
    /// every token.
    completes_residual: bool,
    /// The division of every layer with another card, if any.
    division: Option<LayerDivision<'d>>,
}

/// How an [`OperatorIssuer`] forms the outputs of the parts of divided layers.
#[derive(Clone, Copy)]
struct LayerDivision<'d> {
    exchanges: &'d dyn ExchangeSource,
    /// Whether the partial sums of this card include the residual.
    adds_residual: bool,
}

impl OperatorIssuer<'_> {
    /// Issues the operators of [`Decoder::step_batch`] to `queue`, which for
    /// one token are those of [`Decoder::step`], with the logits of the tokens
    /// in the range `logits`.
    fn issue_step<Q: OperatorQueue>(
        &self,
        queue: &mut Q,
        position: u32,
        tokens: u32,
        logits: Range<u32>,
    ) -> Result<()> {
        for index in 0..self.weights.layers.len() {
            self.issue_layer(queue, index, position, tokens)?;
        }
        self.issue_output(queue, tokens, logits)
    }

    /// Issues the operators that follow the last layer in a step of `tokens`
    /// tokens to `queue`: the logits of those in the range `logits`, and the
    /// completion of the residual of all where it is required.
    fn issue_output<Q: OperatorQueue>(
        &self,
        queue: &mut Q,
        tokens: u32,
        logits: Range<u32>,
    ) -> Result<()> {
        if self.weights.output.is_none() && logits.is_empty() {
            return self.issue_completion(queue, tokens);
        }
        let completed = if self.completes_residual {
            0..tokens
        } else {
            logits.clone()
        };
        self.issue_logits(queue, completed, logits)
    }

    /// Issues the operators by which the prediction layer forms the residual of
    /// `tokens` tokens from their embeddings and the residuals `preceding` to
    /// `queue`.
    fn issue_prediction_input<Q: OperatorQueue>(
        &self,
        queue: &mut Q,
        prediction: &Prediction,
        preceding: TokenVectors,
        tokens: u32,
    ) -> Result<()> {
        let shape = self.shape;
        let length = shape.embedding_length;
        let residual_length = shape.residual_length();
        let epsilon = shape.rms_norm_epsilon;
        let weights = &prediction.weights;
        let square = (length, length);
        let embedding = TokenVectors::packed(prediction.activations.embedding.addr(), length)?;
        let residual = TokenVectors::packed(self.activations.residual.addr(), residual_length)?;
        // In a model of one stream, the normalised residual takes the place of
        // the embedding, and the projected embedding that of the residual,
        // each after its last use.
        let (normalised, projected) = match &self.activations.streams {
            Some(streams) => (
                TokenVectors::packed(streams.normalised.addr(), residual_length)?,
                TokenVectors::packed(streams.part_output.addr(), length)?,
            ),
            None => (embedding, residual),
        };
        let norm = |input, weight, output, length| BatchOperator::RmsNorm {
            input,
            weight,
            output,
            length,
            vectors: 1,
            epsilon,
        };

        let input = self.normalised()?;
        queue.batch(
            &norm(embedding, weights.embedding_norm, input, length),
            tokens,
        )?;
        let residual_norm = norm(
            preceding,
            weights.residual_norm,
            normalised,
            residual_length,
        );
        queue.batch(&residual_norm, tokens)?;
        issue_product(
            queue,
            weights.embedding_projection,
            input,
            None,
            projected,
            square,
            tokens,
        )?;

        // The products of all streams of one token, or of one stream of all
        // tokens, whichever are fewer.
        let n_streams = residual_length / length;
        let stream_bytes = u64::from(length) * 4;
        if tokens < n_streams {
            for token in 0..tokens {
                issue_product(
                    queue,
                    weights.residual_projection,
                    TokenVectors::packed(normalised.from_token(token).address, length)?,
                    Some(TokenVectors::shared(projected.from_token(token).address)),
                    TokenVectors::packed(residual.from_token(token).address, length)?,
                    square,
                    n_streams,
                )?;
            }
        } else {
            for stream in 0..n_streams {
                let offset = u64::from(stream) * stream_bytes;
                issue_product(
                    queue,
                    weights.residual_projection,
                    normalised.offset(offset),
                    Some(projected),
                    residual.offset(offset),
                    square,
                    tokens,
                )?;
            }
        }
        Ok(())
    }

    /// Issues to `queue` the application of the updates pending before
    /// `position` to the state of every Gated DeltaNet layer.
    fn issue_settlement<Q: OperatorQueue>(&self, queue: &mut Q, position: u32) -> Result<()> {
        let (Some(trials), Some(shape)) = (self.trials, &self.shape.delta_net) else {
            return Ok(());
        };
        for (index, layer) in self.weights.layers.iter().enumerate() {
            if let TokenMixer::DeltaNet(layer) = &layer.mixer {
                let state = trials.deferred_state(index, position, 0)?;
                self.issue_settled_updates(queue, shape, layer, position, state.deferral)?;
            }
        }
        Ok(())
    }

    /// Issues to `queue` the application of the updates of `deferral` to the
    /// state of `layer`, without a token.
    fn issue_settled_updates<Q: OperatorQueue>(
        &self,
        queue: &mut Q,
        shape: &DeltaNetShape,
        layer: &DeltaNetLayer,
        position: u32,
        deferral: DeltaRuleDeferral,
    ) -> Result<()> {
        if deferral.pending == 0 {
            return Ok(());
        }
        // The operator reads none of the vectors of a token, whose addresses
        // are those of a batch from the first row of the ring.
        let rows = TokenVectors::packed(layer.ring, shape.convolution().stride)?;
        let settlement = delta_rule(
            shape,
            layer,
            TokenVectors::packed(self.activations.qkv.addr(), shape.convolution().channels)?,
            rows,
            TokenVectors::packed(
                self.activations.mixed.addr(),
                shape.heads.output_elements() as u32,
            )?,
            position,
            Some(deferral),
        );
        queue.batch(&settlement, 0)
    }

    /// The vectors of [`DecoderActivations::normalised`].
    fn normalised(&self) -> Result<TokenVectors> {
        TokenVectors::packed(
            self.activations.normalised.addr(),
            self.shape.embedding_length,
        )
    }

    /// Issues to `queue` the operators by which a part of the model reads
    /// `input` from the residuals of the tokens of the batch in the range
    /// `tokens` into [`DecoderActivations::normalised`].
    ///
    /// With several streams, the output of the preceding part, if `follows`
    /// one, is first added to them; and the logits of the weights of the
    /// output of this part are computed if it `adds` one. This addition and
    /// the normalisation extend to the tokens in the range `read`, which
    /// includes `tokens`.
    fn issue_input<Q: OperatorQueue>(
        &self,
        queue: &mut Q,
        input: &ResidualInput,
        follows: bool,
        adds: bool,
        read: Range<u32>,
        tokens: Range<u32>,
    ) -> Result<()> {
        let shape = self.shape;
        let length = shape.embedding_length;
        let first = tokens.start;
        let count = tokens.end - first;
        let residual_length = shape.residual_length();
        let residual = TokenVectors::packed(self.activations.residual.addr(), residual_length)?;
        let output = self.normalised()?;
        let mixer = match input {
            ResidualInput::Norm(_) if count == 0 => return Ok(()),
            ResidualInput::Norm(weight) => {
                let normalisation = BatchOperator::RmsNorm {
                    input: residual.from_token(first),
                    weight: *weight,
                    output: output.from_token(first),
                    length,
                    vectors: 1,
                    epsilon: shape.rms_norm_epsilon,
                };
                return queue.batch(&normalisation, count);
            }
            ResidualInput::Streams(mixer) => mixer,
        };
        let (Some(streams), Some(buffers)) = (&shape.streams, &self.activations.streams) else {
            return Err(limit(
                "a mixer of residual streams in a model without their shape".to_owned(),
            ));
        };
        let normalised = TokenVectors::packed(buffers.normalised.addr(), residual_length)?;
        let bottleneck = TokenVectors::packed(buffers.bottleneck.addr(), streams.down_rows())?;
        let gates = TokenVectors::packed(buffers.gates.addr(), residual_length)?;
        let scale = streams.mean_scale();

        let read_count = read.end - read.start;
        let read = StreamRead {
            residual,
            weight: mixer.norm,
            output: normalised,
            follows,
            first: read.start,
        };
        queue.batch(&read.operator(shape, buffers)?, read_count)?;
        if count == 0 {
            return Ok(());
        }
        let down_rows = if adds {
            streams.down_rows()
        } else {
            streams.rank
        };
        issue_product(
            queue,
            mixer.down,
            normalised.from_token(first),
            None,
            bottleneck.from_token(first),
            (down_rows, residual_length),
            count,
        )?;
        let activation = BatchOperator::ScaledSilu {
            input: bottleneck.from_token(first),
            output: bottleneck.from_token(first),
            length: streams.rank,
            scale,
        };
        queue.batch(&activation, count)?;
        issue_product(
            queue,
            mixer.up,
            bottleneck.from_token(first),
            None,
            gates.from_token(first),
            (residual_length, streams.rank),
            count,
        )?;
        let sum = BatchOperator::StreamSum {
            streams: normalised.from_token(first).address,
            gates: gates.from_token(first).address,
            output: output.from_token(first).address,
            length,
            n_streams: streams.count,
            scale,
        };
        queue.batch(&sum, count)
    }

    /// Issues the operators of `injection` to `queue`, for `tokens` tokens from
    /// `position`. The output of the preceding part, if the injection
    /// `follows` one, is first added to the streams.
    fn issue_injection<Q: OperatorQueue>(
        &self,
        queue: &mut Q,
        injection: &NgramInjection,
        follows: bool,
        position: u32,
        tokens: u32,
    ) -> Result<()> {
        let shape = self.shape;
        let length = shape.embedding_length;
        let residual_length = shape.residual_length();
        let epsilon = shape.rms_norm_epsilon;
        let (Some(streams), Some(buffers), Some(ngram), Some(ngram_buffers)) = (
            &shape.streams,
            &self.activations.streams,
            &shape.ngram,
            &self.activations.ngram,
        ) else {
            return Err(limit(
                "an injection of an n-gram embedding in a model without its shape".to_owned(),
            ));
        };
        let residual = TokenVectors::packed(self.activations.residual.addr(), residual_length)?;
        let queries = TokenVectors::packed(buffers.normalised.addr(), residual_length)?;
        let gates = TokenVectors::packed(buffers.gates.addr(), residual_length)?;
        let embedding = TokenVectors::packed(ngram_buffers.embedding.addr(), ngram.input_length)?;
        let projections =
            TokenVectors::packed(ngram_buffers.projections.addr(), residual_length + length)?;
        let convolution = ngram.convolution();

        let read = StreamRead {
            residual,
            weight: injection.query_norm,
            output: queries,
            follows,
            first: 0,
        };
        queue.batch(&read.operator(shape, buffers)?, tokens)?;
        issue_projections(
            queue,
            &[(injection.key, residual_length), (injection.value, length)],
            embedding,
            ngram.input_length,
            None,
            projections,
            tokens,
        )?;
        // The ring holds the history of one token, so that the row of each is
        // written after the convolution of its predecessor.
        for token in 0..tokens {
            let position = position + token;
            let projections = projections.from_token(token).address;
            let gates = gates.from_token(token).address;
            queue.ngram_gate(
                &NgramGateBuffers {
                    projections,
                    queries: queries.from_token(token).address,
                    key_norm: injection.key_norm,
                    convolution_norm: injection.convolution_norm,
                    gates,
                    output: injection.ring + convolution.row_offset(position, residual_length),
                },
                length,
                streams.count,
                epsilon,
            )?;
            queue.ngram_inject(
                &NgramInjectBuffers {
                    residual: residual.from_token(token).address,
                    value: projections + u64::from(residual_length) * 4,
                    gates,
                    ring: injection.ring,
                    weights: injection.convolution,
                },
                length,
                streams.count,
                &convolution,
                position,
            )?;
        }
        Ok(())
    }

    /// The addends and the outputs of the products that form the output of a
    /// part of a layer: the residuals for both when each is a single stream,
    /// and otherwise no addend and the buffer from which the next part adds
    /// the output to the streams.
    fn part_output(&self) -> Result<(Option<TokenVectors>, TokenVectors)> {
        let length = self.shape.embedding_length;
        Ok(match &self.activations.streams {
            Some(streams) => (
                None,
                TokenVectors::packed(streams.part_output.addr(), length)?,
            ),
            None => {
                let residual = TokenVectors::packed(self.activations.residual.addr(), length)?;
                (Some(residual), residual)
            }
        })
    }

    /// Issues to `queue` the product of `weights` with the vectors `input` of
    /// `columns` f32 of `tokens` tokens that forms the output of a part of a
    /// layer ([`part_output`]). In divided layers it is a partial sum, and its
    /// sum with that of the other card follows.
    ///
    /// [`part_output`]: Self::part_output
    fn issue_part_output<Q: OperatorQueue>(
        &self,
        queue: &mut Q,
        weights: DeviceMatrix,
        input: TokenVectors,
        columns: u32,
        tokens: u32,
    ) -> Result<()> {
        let length = self.shape.embedding_length;
        let (addend, output) = self.part_output()?;
        let size = (length, columns);
        let Some(division) = self.division else {
            return issue_product(queue, weights, input, addend, output, size, tokens);
        };
        let exchange = division.exchanges.exchange(tokens * length)?;
        let partial = TokenVectors::packed(exchange.partial(), length)?;
        let addend = addend.filter(|_| division.adds_residual);
        issue_product(queue, weights, input, addend, partial, size, tokens)?;
        queue.exchange_sum(&exchange, output.address)
    }

    /// Issues the operators of layer `index` to `queue`, for `tokens` tokens
    /// from `position`.
    fn issue_layer<Q: OperatorQueue>(
        &self,
        queue: &mut Q,
        index: usize,
        position: u32,
        tokens: u32,
    ) -> Result<()> {
        let layer = self.weights.layers.get(index).ok_or_else(|| {
            limit(format!(
                "layer {index} of a model of {} layers",
                self.weights.layers.len()
            ))
        })?;
        let shape = self.shape;
        let activations = self.activations;
        let normalised = self.normalised()?;

        // The output of the preceding layer enters the streams once: at the
        // injection, if there is one, and otherwise at the mixer.
        let mut pending = index > 0;
        if let Some(injection) = &layer.injection {
            self.issue_injection(queue, injection, pending, position, tokens)?;
            pending = false;
        }
        self.issue_input(
            queue,
            &layer.mixer_input,
            pending,
            true,
            0..tokens,
            0..tokens,
        )?;
        let (output, mixed_length) = match &layer.mixer {
            TokenMixer::Attention(attention) => {
                self.issue_attention(queue, attention, position, tokens)?;
                (attention.output, shape.attention_length())
            }
            TokenMixer::DeltaNet(delta_net) => {
                let delta_shape = shape.delta_net.as_ref().ok_or_else(|| {
                    limit(format!("layer {index} is a Gated DeltaNet without a shape"))
                })?;
                let state = self
                    .trials
                    .map(|trials| trials.deferred_state(index, position, tokens))
                    .transpose()?;
                self.issue_delta_net(queue, delta_shape, delta_net, state, position, tokens)?;
                (delta_net.output, delta_shape.heads.output_elements() as u32)
            }
        };
        let mixed = TokenVectors::packed(activations.mixed.addr(), mixed_length)?;
        self.issue_part_output(queue, output, mixed, mixed_length, tokens)?;

        self.issue_input(
            queue,
            &layer.feed_forward_input,
            true,
            true,
            0..tokens,
            0..tokens,
        )?;
        match layer.feed_forward {
            FeedForward::Dense {
                gate_up: gate_up_weights,
                down,
            } => {
                let length = shape.feed_forward_length;
                let gate_up = TokenVectors::packed(activations.gate_up.addr(), 2 * length)?;
                let gated = TokenVectors::packed(activations.gated.addr(), length)?;
                issue_product(
                    queue,
                    gate_up_weights,
                    normalised,
                    None,
                    gate_up,
                    (2 * length, shape.embedding_length),
                    tokens,
                )?;
                queue.swiglu(gate_up.address, gated.address, length, tokens)?;
                self.issue_part_output(queue, down, gated, length, tokens)
            }
            FeedForward::Mixture(mixture) => {
                let (Some(mixture_shape), Some(buffers)) = (&shape.mixture, &activations.mixture)
                else {
                    return Err(limit(format!(
                        "layer {index} is a mixture of experts without a shape"
                    )));
                };
                self.issue_mixture(queue, mixture_shape, &mixture, buffers, tokens)
            }
        }
    }

    /// Issues the operators of the mixture `layer` to `queue`, from the
    /// normalised residuals of `tokens` tokens to the outputs of the part
    /// ([`part_output`]). Each token has experts of its own, by which the
    /// products of a batch are grouped.
    ///
    /// [`part_output`]: Self::part_output
    fn issue_mixture<Q: OperatorQueue>(
        &self,
        queue: &mut Q,
        shape: &MixtureShape,
        layer: &MixtureLayer,
        buffers: &MixtureActivations,
        tokens: u32,
    ) -> Result<()> {
        let embedding_length = self.shape.embedding_length;
        let (mut addend, output) = self.part_output()?;
        let normalised = self.normalised()?;
        let gated_length = shape.gated_length() as u32;
        let gate_up = TokenVectors::packed(self.activations.gate_up.addr(), 2 * gated_length)?;
        let gated = TokenVectors::packed(self.activations.gated.addr(), gated_length)?;
        let logits = TokenVectors::packed(buffers.logits.addr(), shape.router_rows())?;
        let routing = TokenVectors {
            address: buffers.routing.addr(),
            stride_bytes: ROUTING_BYTES as u32,
        };
        let scales = routing.offset(ROUTING_SCALES_OFFSET);
        let expert_length = shape.expert_length;
        let experts_bytes = u64::from(shape.used) * u64::from(expert_length) * 4;
        // The shared expert with its length, and its projections and outputs,
        // which follow those of the experts of each token.
        let shared = layer.shared.as_ref().zip(shape.shared_length);
        let shared_gate_up = gate_up.offset(2 * experts_bytes);
        let shared_gated = gated.offset(experts_bytes);

        issue_product(
            queue,
            layer.router,
            normalised,
            None,
            logits,
            (shape.router_rows(), embedding_length),
            tokens,
        )?;
        // Independent of the routing, and so next to the product of the
        // router, to which a program joins it.
        if let Some((expert, length)) = shared {
            issue_product(
                queue,
                expert.gate_up,
                normalised,
                None,
                shared_gate_up,
                (2 * length, embedding_length),
                tokens,
            )?;
        }
        let route = BatchOperator::Route {
            shape: shape.router(),
            logits,
            routing: routing.address,
        };
        queue.batch(&route, tokens)?;
        issue_routed_product(
            queue,
            &shape.gate_up_array(layer.gate_up, embedding_length),
            shape.used,
            RoutedCombination::Concatenate,
            RoutedMatmulBuffers {
                routing: routing.address,
                input: normalised,
                addend: None,
                output: gate_up,
            },
            tokens,
        )?;
        // Vectors of one length form one operator.
        let one_length = shape.shared_length == Some(expert_length);
        let vectors = shape.used + u32::from(one_length);
        let activation = BatchOperator::ScaledSwiglu {
            gate_up,
            output: gated,
            scales,
            length: expert_length,
            vectors,
        };
        queue.batch(&activation, tokens)?;
        if let Some(length) = shape.shared_length.filter(|_| !one_length) {
            let activation = BatchOperator::ScaledSwiglu {
                gate_up: shared_gate_up,
                output: shared_gated,
                scales: scales.offset(u64::from(shape.used) * 4),
                length,
                vectors: 1,
            };
            queue.batch(&activation, tokens)?;
        }
        if let Some((expert, length)) = shared {
            issue_product(
                queue,
                expert.down,
                shared_gated,
                addend,
                output,
                (embedding_length, length),
                tokens,
            )?;
            addend = Some(output);
        }
        issue_routed_product(
            queue,
            &shape.down_array(layer.down, embedding_length),
            shape.used,
            RoutedCombination::Sum,
            RoutedMatmulBuffers {
                routing: routing.address,
                input: gated,
                addend,
                output,
            },
            tokens,
        )
    }

    /// Issues the operators of the attention `layer` to `queue`, from the
    /// normalised residuals of `tokens` tokens from `position` to
    /// [`DecoderActivations::mixed`].
    fn issue_attention<Q: OperatorQueue>(
        &self,
        queue: &mut Q,
        layer: &AttentionLayer,
        position: u32,
        tokens: u32,
    ) -> Result<()> {
        let shape = self.shape;
        let heads = &shape.heads;
        let activations = self.activations;

        let query_rows = heads.query_elements() as u32;
        let kv_rows = heads.kv_elements() as u32;
        let mut matrices = vec![
            (layer.query, query_rows),
            (layer.key, kv_rows),
            (layer.value, kv_rows),
        ];
        matrices.extend(layer.output_gate.map(|gate| (gate, query_rows)));
        let projection_rows = matrices.iter().map(|(_, rows)| rows).sum();
        let qkv = TokenVectors::packed(activations.qkv.addr(), projection_rows)?;
        let mixed = TokenVectors::packed(activations.mixed.addr(), query_rows)?;
        issue_projections(
            queue,
            &matrices,
            self.normalised()?,
            shape.embedding_length,
            layer.qkv_bias,
            qkv,
            tokens,
        )?;
        // Next to the projections of the attention, to which a program joins
        // them.
        let index_keys = match &layer.indexer {
            Some(indexer) => Some(self.issue_index_projections(queue, indexer, tokens)?),
            None => None,
        };
        let keys = qkv.offset(heads.query_elements() * 4);
        for (weight, projections, vectors) in [
            (layer.query_norm, qkv, heads.query_heads),
            (layer.key_norm, keys, heads.kv_heads),
        ] {
            if let Some(weight) = weight {
                let normalisation = BatchOperator::RmsNorm {
                    input: projections,
                    weight,
                    output: projections,
                    length: heads.head_dim,
                    vectors,
                    epsilon: shape.rms_norm_epsilon,
                };
                queue.batch(&normalisation, tokens)?;
            }
        }
        let append = BatchOperator::RopeAppend {
            shape: *heads,
            style: shape.rope_style,
            rotated_dimensions: shape.rotated_dimensions,
            buffers: RopeAppendBuffers {
                qkv: qkv.address,
                rope_table: self.weights.rope_table,
                key_cache: layer.key_cache,
                value_cache: layer.value_cache,
            },
            qkv_stride_bytes: qkv.stride_bytes,
            position,
        };
        queue.batch(&append, tokens)?;
        // The positions that each token attends to, in one selection after
        // another.
        let mut selection = None;
        if let Some((indexer, keys)) = layer.indexer.as_ref().zip(index_keys) {
            for token in 0..tokens {
                let key = keys.from_token(token).address;
                let selected =
                    self.issue_selection(queue, indexer, key, position + token, token)?;
                selection.get_or_insert(selected);
            }
        }
        match activations.batch_workspace.filter(|_| tokens > 1) {
            Some(workspace) => {
                // The caches hold the keys and values of the whole batch;
                // each token reads those up to its own position.
                let buffers = AttentionBatchBuffers {
                    query: qkv,
                    key_cache: layer.key_cache,
                    value_cache: layer.value_cache,
                    output: mixed,
                    workspace,
                    selection,
                };
                let most = attention_batch_tokens(heads, position + tokens, workspace.size).max(1);
                for first in (0..tokens).step_by(most as usize) {
                    queue.attention_batch(
                        heads,
                        position + first + 1,
                        shape.attention_scale,
                        &buffers.from_token(heads, first),
                        most.min(tokens - first),
                    )?;
                }
            }
            None => queue.attention(
                heads,
                position + 1,
                shape.attention_scale,
                &DecodeAttentionBuffers {
                    query: qkv.address,
                    key_cache: layer.key_cache,
                    value_cache: layer.value_cache,
                    output: mixed.address,
                    workspace: activations.workspace,
                    selection,
                },
            )?,
        }
        if layer.output_gate.is_some() {
            let gate = BatchOperator::Gate {
                activation: GateActivation::Sigmoid,
                norm: None,
                value: mixed,
                gate: qkv.offset(heads.qkv_elements() * 4),
                output: mixed,
                length: heads.head_dim,
                vectors: heads.query_heads,
            };
            queue.batch(&gate, tokens)?;
        }
        Ok(())
    }

    /// Issues the projections of the block indexer `layer` to `queue`, for the
    /// normalised residuals of `tokens` tokens, and returns them: for each
    /// token its key, then its query.
    fn issue_index_projections<Q: OperatorQueue>(
        &self,
        queue: &mut Q,
        layer: &IndexerLayer,
        tokens: u32,
    ) -> Result<TokenVectors> {
        let (Some(indexer), Some(buffers)) = (&self.shape.indexer, &self.activations.indexer)
        else {
            unreachable!("the shapes of the layers are checked on construction");
        };
        let query_elements = indexer.query_elements();
        let keys = TokenVectors::packed(
            buffers.projections.addr(),
            indexer.key_length + query_elements,
        )?;
        issue_projections(
            queue,
            &[
                (layer.key, indexer.key_length),
                (layer.query, query_elements),
            ],
            self.normalised()?,
            self.shape.embedding_length,
            None,
            keys,
            tokens,
        )?;
        Ok(keys)
    }

    /// Issues to `queue` the operators of the block indexer `layer` for the
    /// token `token` of a batch, at `position`, from its projections at `key`
    /// to its selection, which it returns. They are the same at every position, also where all
    /// blocks are chosen.
    fn issue_selection<Q: OperatorQueue>(
        &self,
        queue: &mut Q,
        layer: &IndexerLayer,
        key: u64,
        position: u32,
        token: u32,
    ) -> Result<PositionSelection> {
        let shape = self.shape;
        let (Some(indexer), Some(buffers)) = (&shape.indexer, &self.activations.indexer) else {
            unreachable!("the shapes of the layers are checked on construction");
        };
        let rotated_query = buffers.rotated_query.addr();
        let masks = buffers.selection.addr + u64::from(token) * indexer.selection_bytes();
        queue.index_append(
            indexer,
            shape.rope_style,
            shape.rotated_dimensions,
            &IndexAppendBuffers {
                key,
                query: key + u64::from(indexer.key_length) * 4,
                key_norm: layer.key_norm,
                query_norm: layer.query_norm,
                rope_table: self.weights.rope_table,
                open_keys: layer.open_keys,
                block_keys: layer.block_keys,
                rotated_query,
            },
            shape.rms_norm_epsilon,
            position,
        )?;
        let select = BlockSelectBuffers {
            rotated_query,
            block_keys: layer.block_keys,
            scores: buffers.scores.addr,
            selection: masks,
        };
        queue.block_scores(indexer, &select, position)?;
        queue.block_select(indexer, &select, position)?;
        Ok(PositionSelection {
            masks,
            block_length: indexer.block_length,
        })
    }

    /// Issues the operators of the Gated DeltaNet `layer` to `queue`, from
    /// the normalised residuals of `tokens` tokens from `position` to
    /// [`DecoderActivations::mixed`]. The updates of the state are deferred as
    /// `state` gives, if at all.
    fn issue_delta_net<Q: OperatorQueue>(
        &self,
        queue: &mut Q,
        shape: &DeltaNetShape,
        layer: &DeltaNetLayer,
        state: Option<DeferredState>,
        position: u32,
        tokens: u32,
    ) -> Result<()> {
        let heads = &shape.heads;
        let convolution = shape.convolution();
        let qkv = TokenVectors::packed(self.activations.qkv.addr(), convolution.channels)?;
        let mixed = TokenVectors::packed(
            self.activations.mixed.addr(),
            heads.output_elements() as u32,
        )?;
        let normalised = self.normalised()?;

        // The projections of each token, in the order of the matrices, are its
        // row of the ring: one product for each run of consecutive rows.
        let matrices = [
            (layer.qkv, heads.qkv_elements() as u32),
            (layer.gate, heads.output_elements() as u32),
            (layer.alpha, shape.head_rows() as u32),
            (layer.beta, shape.head_rows() as u32),
        ];
        let rows = TokenVectors::packed(layer.ring, convolution.stride)?;
        let mut runs = Vec::new();
        let mut token = 0;
        while token < tokens {
            let row = (position + token) % convolution.ring_rows;
            let count = (convolution.ring_rows - row).min(tokens - token);
            runs.push((token, rows.from_token(row), count));
            token += count;
        }
        for &(token, rows, count) in &runs {
            issue_projections(
                queue,
                &matrices,
                normalised.from_token(token),
                self.shape.embedding_length,
                None,
                rows,
                count,
            )?;
        }
        let short_convolution = BatchOperator::ShortConvolution {
            shape: convolution,
            projections: layer.ring,
            weights: layer.convolution,
            output: qkv.address,
            position,
        };
        queue.batch(&short_convolution, tokens)?;
        // The updates that precede a step of too many tokens to defer.
        let mut deferral = match state {
            Some(state) if state.defers => Some(state.deferral),
            Some(state) => {
                self.issue_settled_updates(queue, shape, layer, position, state.deferral)?;
                None
            }
            None => None,
        };
        // The gates of the output, the decays and the update rates are read
        // from the ring, by the runs in which the projections are written.
        for (token, rows, count) in runs {
            let gate = rows.offset(heads.qkv_elements() * 4);
            let mixed = mixed.from_token(token);
            let delta_rule = delta_rule(
                shape,
                layer,
                qkv.from_token(token),
                rows,
                mixed,
                position + token,
                deferral,
            );
            queue.batch(&delta_rule, count)?;
            // The updates of one run are pending in the next.
            if let Some(deferral) = &mut deferral {
                deferral.pending = count;
                deferral.settled = 0;
            }
            let output_gate = BatchOperator::Gate {
                activation: shape.gate_activation,
                norm: Some(GateNorm {
                    weight: layer.output_norm,
                    epsilon: self.shape.rms_norm_epsilon,
                }),
                value: mixed,
                gate,
                output: mixed,
                length: heads.head_length,
                vectors: heads.value_heads,
            };
            queue.batch(&output_gate, count)?;
        }
        Ok(())
    }

    /// Issues to `queue` the addition of the output of the last layer to the
    /// streams of `tokens` tokens, by a normalisation of which the result is not
    /// used; nothing in a model of one stream, whose residual is complete.
    fn issue_completion<Q: OperatorQueue>(&self, queue: &mut Q, tokens: u32) -> Result<()> {
        let Some(buffers) = &self.activations.streams else {
            return Ok(());
        };
        // Any weight of a normalisation of the streams serves.
        let Some(DecoderLayer {
            feed_forward_input: ResidualInput::Streams(mixer),
            ..
        }) = self.weights.layers.last()
        else {
            return Err(limit(
                "a range of layers without a mixer of its residual streams".to_owned(),
            ));
        };
        let residual_length = self.shape.residual_length();
        let read = StreamRead {
            residual: TokenVectors::packed(self.activations.residual.addr(), residual_length)?,
            weight: mixer.norm,
            output: TokenVectors::packed(buffers.normalised.addr(), residual_length)?,
            follows: true,
            first: 0,
        };
        queue.batch(&read.operator(self.shape, buffers)?, tokens)
    }

    /// Issues the operators of [`Decoder::logits`] to `queue`, for the tokens
    /// of the batch in the range `tokens`, whose logits are written
    /// consecutively from the first. The output of the last layer is added to
    /// the streams of the tokens in the range `read`, which includes `tokens`.
    fn issue_logits<Q: OperatorQueue>(
        &self,
        queue: &mut Q,
        read: Range<u32>,
        tokens: Range<u32>,
    ) -> Result<()> {
        let shape = self.shape;
        if read.is_empty() {
            return Ok(());
        }
        let output = self.weights.output_weights()?;
        self.issue_input(queue, &output.input, true, false, read, tokens.clone())?;
        if tokens.is_empty() {
            return Ok(());
        }
        let count = tokens.end - tokens.start;
        if count > self.activations.logit_tokens {
            return Err(limit(format!(
                "the logits of {count} tokens exceed the buffer of {}",
                self.activations.logit_tokens
            )));
        }
        issue_product(
            queue,
            output.projection,
            self.normalised()?.from_token(tokens.start),
            None,
            TokenVectors::packed(self.activations.logits.addr(), shape.vocabulary_size)?,
            (shape.vocabulary_size, shape.embedding_length),
            count,
        )
    }
}

/// The delta rule of `layer` for the tokens from `position`, whose convolved
/// projections are `qkv` and whose rows of the ring are `rows`, with the
/// retrievals written to `output`.
fn delta_rule(
    shape: &DeltaNetShape,
    layer: &DeltaNetLayer,
    qkv: TokenVectors,
    rows: TokenVectors,
    output: TokenVectors,
    position: u32,
    deferral: Option<DeltaRuleDeferral>,
) -> BatchOperator {
    let heads = &shape.heads;
    let alpha = rows.offset((heads.qkv_elements() + heads.output_elements()) * 4);
    let beta = alpha.offset(shape.head_rows() * 4);
    BatchOperator::DeltaRule {
        shape: *heads,
        epsilon: shape.epsilon,
        buffers: DeltaRuleBuffers {
            qkv: qkv.address,
            alpha: alpha.address,
            beta: beta.address,
            decay_rate: layer.decay_rate,
            decay_offset: layer.decay_offset,
            state: layer.state,
            output: output.address,
        },
        gate_stride_bytes: rows.stride_bytes,
        position,
        deferral,
    }
}

/// The phases and cycles of one phase index of the decoding programs
/// ([`Decoder::phase_profile`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepPhaseTotal {
    /// Index of the phase within the program of a step.
    pub phase: u32,
    /// Operator of the phase.
    pub operator: DecodeOperator,
    /// Matrix of the phase when a matrix-vector product.
    pub matrix: Option<MatrixShape>,
    /// Phases run and their cycles, each including the barrier that
    /// follows it.
    pub total: PhaseTotal,
}

/// One matrix-vector product of the projections of one vector: `rows`
/// rows of their concatenated outputs from `first_row`, whose packed weights
/// begin at `weights`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowsProduct {
    /// Packed weights of the rows.
    pub weights: DeviceMatrix,
    /// First row within the concatenated outputs.
    pub first_row: u32,
    /// Number of rows.
    pub rows: u32,
}

/// The products by which [`Decoder`] computes the concatenated outputs of
/// `matrices`, each given with its rows and of `cols` columns: one for each
/// maximal run in which every matrix has the format of its predecessor and
/// begins at the address at which the packed rows of its predecessor end
/// ([`MatrixFormat::matrix_bytes`]). The products are in row order and cover
/// every row once.
///
/// [`MatrixFormat::matrix_bytes`]: crate::decode::MatrixFormat::matrix_bytes
pub fn adjacent_products(matrices: &[(DeviceMatrix, u32)], cols: u32) -> Vec<RowsProduct> {
    let mut products: Vec<RowsProduct> = Vec::with_capacity(matrices.len());
    let mut first_row = 0;
    for &(weights, rows) in matrices {
        match products.last_mut() {
            Some(run)
                if weights
                    == run
                        .weights
                        .offset(run.weights.format.matrix_bytes(run.rows, cols)) =>
            {
                run.rows += rows;
            }
            _ => products.push(RowsProduct {
                weights,
                first_row,
                rows,
            }),
        }
        first_row += rows;
    }
    products
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::rms_norm_workspace_bytes;
    use crate::decode::{
        KvCacheFormat, MatrixFormat, RoutedMatvecBuffers, block_scores_args, block_select_args,
        exchange_sum_args, index_append_args, matmul_args, ngram_gate_args, ngram_inject_args,
        routed_matmul_args,
    };
    use et_soc1::Error;
    use et_soc1::transport::{DramInfo, PoppedResponse};

    fn qwen2_shape() -> DecoderShape {
        DecoderShape {
            heads: HeadShape {
                query_heads: 14,
                kv_heads: 2,
                head_dim: 64,
                context: 1024,
                cache_format: KvCacheFormat::F32,
            },
            embedding_length: 896,
            feed_forward_length: 4864,
            vocabulary_size: 151_936,
            rope_style: RopeStyle::Halves,
            rotated_dimensions: 64,
            rms_norm_epsilon: 1e-6,
            attention_scale: 0.125,
            indexer: None,
            delta_net: None,
            mixture: None,
            streams: None,
            ngram: None,
        }
    }

    #[test]
    fn projection_lengths() {
        let shape = qwen2_shape();
        assert_eq!(shape.qkv_length(), 1152);
        assert_eq!(shape.attention_length(), 896);
        assert!(shape.validate().is_ok());
    }

    #[test]
    fn adjacent_matrices_of_one_format_form_one_product() {
        let cols = 1536;
        let (query_rows, kv_rows) = (896, 128);
        let query_bytes = |format: MatrixFormat| format.matrix_bytes(query_rows, cols);
        let kv_bytes = |format: MatrixFormat| format.matrix_bytes(kv_rows, cols);
        let projections = |query, key, value| {
            adjacent_products(
                &[(query, query_rows), (key, kv_rows), (value, kv_rows)],
                cols,
            )
        };
        let product = |weights, first_row, rows| RowsProduct {
            weights,
            first_row,
            rows,
        };

        // One packed concatenation: one product.
        let query = DeviceMatrix::q8_0(0x1000);
        let key = query.offset(query_bytes(MatrixFormat::Q8_0));
        let value = key.offset(kv_bytes(MatrixFormat::Q8_0));
        assert_eq!(projections(query, key, value), [product(query, 0, 1152)]);

        // The value matrix in another format: two products.
        let query = DeviceMatrix::q4_k(0x1000);
        let key = query.offset(query_bytes(MatrixFormat::Q4_K));
        let value = DeviceMatrix::q6_k(0x10_0000);
        assert_eq!(
            projections(query, key, value),
            [product(query, 0, 1024), product(value, 1024, 128)]
        );

        // Adjacent addresses but differing formats, and one format at
        // separate addresses: three products.
        let key = DeviceMatrix::q6_k(query.address + query_bytes(MatrixFormat::Q4_K));
        let value = DeviceMatrix::q4_k(key.address + kv_bytes(MatrixFormat::Q6_K) + 64);
        assert_eq!(
            projections(query, key, value),
            [
                product(query, 0, 896),
                product(key, 896, 128),
                product(value, 1024, 128)
            ]
        );
    }

    fn qwen35_shape() -> DecoderShape {
        DecoderShape {
            delta_net: Some(DeltaNetShape {
                heads: DeltaRuleShape {
                    key_heads: 16,
                    value_heads: 16,
                    head_length: 128,
                },
                convolution_length: 4,
                ring_rows: 4,
                epsilon: 1e-6,
                gate_activation: GateActivation::Silu,
            }),
            ..qwen2_shape()
        }
    }

    #[test]
    fn delta_net_projections_fill_one_ring_row() {
        let shape = qwen35_shape();
        assert!(shape.validate().is_ok());
        let delta_net = shape.delta_net.unwrap();
        assert_eq!(delta_net.projection_length(), 6144 + 2048 + 16 + 16);
        let convolution = delta_net.convolution();
        assert_eq!((convolution.channels, convolution.stride), (6144, 8224));
        assert_eq!(delta_net.ring_bytes(), 4 * 8224 * 4);
        assert_eq!(delta_net.state_bytes(), 16 * 128 * 128 * 4);
    }

    #[test]
    fn rejects_invalid_delta_net_shapes() {
        for change in [
            |shape: &mut DeltaNetShape| shape.heads.head_length = 120,
            |shape: &mut DeltaNetShape| shape.heads.value_heads = 8,
            |shape: &mut DeltaNetShape| shape.heads.value_heads = 0,
            |shape: &mut DeltaNetShape| shape.heads.key_heads = 0,
            |shape: &mut DeltaNetShape| shape.heads.key_heads = 12,
            |shape: &mut DeltaNetShape| shape.convolution_length = 0,
            |shape: &mut DeltaNetShape| shape.ring_rows = 3,
        ] {
            let mut shape = qwen35_shape();
            change(shape.delta_net.as_mut().unwrap());
            assert!(matches!(shape.validate(), Err(Error::Limit(_))));
        }
    }

    fn qwen36_mixture() -> MixtureShape {
        MixtureShape {
            experts: 256,
            used: 8,
            expert_length: 512,
            shared_length: Some(512),
        }
    }

    #[test]
    fn mixture_dimensions() {
        let mixture = qwen36_mixture();
        assert_eq!(mixture.router_rows(), 272);
        assert_eq!(mixture.gated_length(), 9 * 512);
        let matrix = DeviceMatrix::q4_k(0x1000);
        let gate_up = mixture.gate_up_array(matrix, 2048);
        assert_eq!((gate_up.rows, gate_up.columns), (1024, 2048));
        assert_eq!(
            (gate_up.count, gate_up.stride),
            (256, matrix.format.matrix_bytes(1024, 2048))
        );
        let down = mixture.down_array(matrix, 2048);
        assert_eq!((down.rows, down.columns), (2048, 512));

        let unshared = MixtureShape {
            shared_length: None,
            ..mixture
        };
        assert_eq!(unshared.router_rows(), 256);
        assert_eq!(unshared.gated_length(), 8 * 512);

        // A model of mixtures alone has no dense length.
        let shape = DecoderShape {
            feed_forward_length: 0,
            mixture: Some(mixture),
            ..qwen35_shape()
        };
        assert!(shape.validate().is_ok());
    }

    #[test]
    fn rejects_invalid_mixture_shapes() {
        for change in [
            |shape: &mut MixtureShape| shape.used = 0,
            |shape: &mut MixtureShape| shape.used = 16,
            |shape: &mut MixtureShape| shape.experts = 7,
            |shape: &mut MixtureShape| shape.experts = u32::MAX,
            |shape: &mut MixtureShape| shape.expert_length = 500,
            |shape: &mut MixtureShape| shape.expert_length = 0,
            |shape: &mut MixtureShape| shape.shared_length = Some(0),
        ] {
            let mut mixture = qwen36_mixture();
            change(&mut mixture);
            let shape = DecoderShape {
                mixture: Some(mixture),
                ..qwen2_shape()
            };
            assert!(matches!(shape.validate(), Err(Error::Limit(_))));
        }
    }

    #[test]
    fn layers_require_the_shape_of_their_networks() {
        let matrix = DeviceMatrix::q4_k(0x1000);
        let attention = AttentionLayer {
            query: matrix,
            key: matrix,
            value: matrix,
            output_gate: None,
            qkv_bias: None,
            query_norm: None,
            key_norm: None,
            output: matrix,
            key_cache: 0x1000,
            value_cache: 0x1000,
            indexer: None,
        };
        let layer = |feed_forward| DecoderLayer {
            injection: None,
            mixer_input: ResidualInput::Norm(0x1000),
            mixer: TokenMixer::Attention(attention),
            feed_forward_input: ResidualInput::Norm(0x1000),
            feed_forward,
        };
        let mixture = |shared: bool| {
            layer(FeedForward::Mixture(MixtureLayer {
                router: matrix,
                gate_up: matrix,
                down: matrix,
                shared: shared.then_some(SharedExpert {
                    gate_up: matrix,
                    down: matrix,
                }),
            }))
        };
        let dense = layer(FeedForward::Dense {
            gate_up: matrix,
            down: matrix,
        });
        let dense_shape = qwen2_shape();
        let mixture_shape = DecoderShape {
            feed_forward_length: 0,
            mixture: Some(qwen36_mixture()),
            ..dense_shape
        };
        assert!(check_layer(&dense_shape, 0, &dense).is_ok());
        assert!(check_layer(&mixture_shape, 0, &mixture(true)).is_ok());
        let indexed = DecoderLayer {
            mixer: TokenMixer::Attention(AttentionLayer {
                indexer: Some(INDEXER_LAYER),
                ..attention
            }),
            ..dense
        };
        for (shape, layer) in [
            (&dense_shape, mixture(true)),
            (&mixture_shape, mixture(false)),
            (&mixture_shape, dense),
            (&dense_shape, indexed),
        ] {
            assert!(matches!(
                check_layer(shape, 0, &layer),
                Err(Error::Limit(_))
            ));
        }
    }

    #[test]
    fn stream_dimensions() {
        let streams = StreamShape {
            count: 4,
            rank: 256,
        };
        assert_eq!(streams.down_rows(), 272);
        assert_eq!(streams.mean_scale(), 0.25);
        let shape = DecoderShape {
            streams: Some(streams),
            ..qwen2_shape()
        };
        assert!(shape.validate().is_ok());
        assert_eq!(shape.residual_length(), 4 * 896);
        assert_eq!(qwen2_shape().residual_length(), 896);
        for (count, rank) in [
            (0, 256),
            (4, 0),
            (4, 250),
            (1 << 30, 256),
            (4, u32::MAX - 15),
        ] {
            let shape = DecoderShape {
                streams: Some(StreamShape { count, rank }),
                ..shape
            };
            assert!(matches!(shape.validate(), Err(Error::Limit(_))));
        }
    }

    /// A model of four streams with the n-gram embedding of Qwen 4.
    fn ngram_model_shape() -> DecoderShape {
        DecoderShape {
            streams: Some(StreamShape {
                count: 4,
                rank: 256,
            }),
            ngram: Some(NgramShape {
                input_length: 2048,
                kernel_length: 4,
                dilation: 3,
                ring_rows: 10,
            }),
            ..qwen2_shape()
        }
    }

    #[test]
    fn ngram_dimensions() {
        let shape = ngram_model_shape();
        assert!(shape.validate().is_ok());
        let ngram = shape.ngram.unwrap();
        assert_eq!(ngram.convolution().ring_rows, 10);
        assert_eq!(ngram.ring_bytes(8192), 320 << 10);
        let without_streams = DecoderShape {
            streams: None,
            ..shape
        };
        assert!(matches!(without_streams.validate(), Err(Error::Limit(_))));
        for change in [
            |ngram: &mut NgramShape| ngram.input_length = 0,
            |ngram: &mut NgramShape| ngram.input_length = 2040,
            |ngram: &mut NgramShape| ngram.kernel_length = 0,
            |ngram: &mut NgramShape| ngram.dilation = 0,
            |ngram: &mut NgramShape| ngram.dilation = u32::MAX,
        ] {
            let mut shape = shape;
            change(shape.ngram.as_mut().unwrap());
            assert!(matches!(shape.validate(), Err(Error::Limit(_))));
        }
    }

    #[test]
    fn an_injection_takes_the_pending_output_of_the_preceding_layer() {
        let matrix = DeviceMatrix::q8_0(0x1000);
        let mixer = ResidualInput::Streams(StreamMixer {
            norm: 0x10_0000,
            down: matrix,
            up: matrix,
        });
        let dense = FeedForward::Dense {
            gate_up: matrix,
            down: matrix,
        };
        let shape = ngram_model_shape();
        let key = DeviceMatrix::q8_0(0x100_0000);
        let key_bytes = MatrixFormat::Q8_0.matrix_bytes(4 * 896, 2048);
        let ring = 0x20_0000;
        let adjacent = NgramInjection {
            key,
            value: key.offset(key_bytes),
            key_norm: 0x10_0000,
            query_norm: 0x10_0000,
            convolution_norm: 0x10_0000,
            convolution: 0x11_0000,
            ring,
        };
        let separate = NgramInjection {
            value: DeviceMatrix::f16(0x200_0000),
            ..adjacent
        };
        let (plain, _) = issue_token(&shape, mixer, dense, [None; 2]);
        let layer_operators = (plain.len() - 6) / 2;
        for (index, injection, products) in [(0, adjacent, 1), (1, adjacent, 1), (1, separate, 2)] {
            let mut injections = [None; 2];
            injections[index] = Some(injection);
            let (issued, activations) = issue_token(&shape, mixer, dense, injections);
            let part_output = activations.streams.unwrap().part_output.addr();
            let first = index * layer_operators;
            let count = 3 + products;
            let injected = &issued[first..first + count];
            let mut operators = vec![DecodeOperator::StreamNorm];
            operators.extend(vec![DecodeOperator::MatvecF16; products]);
            operators.extend([DecodeOperator::NgramGate, DecodeOperator::NgramInject]);
            assert_eq!(
                injected
                    .iter()
                    .map(|issued| issued.operator)
                    .collect::<Vec<_>>(),
                operators
            );
            // The injection adds the pending output, and the mixer after it
            // nothing.
            assert_eq!(injected[0].addend, (index > 0).then_some(part_output));
            assert_eq!(injected[count - 1].output, activations.residual.addr());
            // The row of position 13 in a ring of ten rows.
            assert_eq!(injected[count - 2].output, ring + 3 * 4 * 896 * 4);
            assert_eq!(issued[first + count].operator, DecodeOperator::StreamNorm);
            assert_eq!(issued[first + count].addend, None);

            // Every other operator is that of the model without an injection.
            let mut others = issued.clone();
            others.drain(first..first + count);
            assert_eq!(others.len(), plain.len());
            for (other, plain) in others.iter().zip(&plain) {
                assert_eq!(other.operator, plain.operator);
            }
        }

        let model_without = DecoderShape {
            ngram: None,
            ..shape
        };
        let layer = DecoderLayer {
            injection: Some(adjacent),
            mixer_input: mixer,
            mixer: TokenMixer::DeltaNet(DeltaNetLayer {
                qkv: matrix,
                gate: matrix,
                alpha: matrix,
                beta: matrix,
                convolution: 0x1000,
                decay_rate: 0x1000,
                decay_offset: 0x1000,
                output_norm: 0x1000,
                output: matrix,
                ring: 0x1000,
                state: 0x1000,
            }),
            feed_forward_input: mixer,
            feed_forward: dense,
        };
        assert!(matches!(
            check_layer(&model_without, 1, &layer),
            Err(Error::Limit(message)) if message.contains("n-gram")
        ));
    }

    #[test]
    fn inputs_require_the_residual_that_they_read() {
        let single = qwen2_shape();
        let several = DecoderShape {
            streams: Some(StreamShape {
                count: 4,
                rank: 256,
            }),
            ..single
        };
        let norm = ResidualInput::Norm(0x1000);
        let mixer = ResidualInput::Streams(StreamMixer {
            norm: 0x1000,
            down: DeviceMatrix::q8_0(0x2000),
            up: DeviceMatrix::q8_0(0x3000),
        });
        assert!(check_input(&single, "part", &norm).is_ok());
        assert!(check_input(&several, "part", &mixer).is_ok());
        assert!(check_input(&single, "part", &mixer).is_err());
        assert!(check_input(&several, "part", &norm).is_err());
    }

    #[test]
    fn rejects_partial_blocks() {
        for change in [
            |shape: &mut DecoderShape| shape.embedding_length = 900,
            |shape: &mut DecoderShape| shape.feed_forward_length = 0,
            |shape: &mut DecoderShape| shape.vocabulary_size = 151_937,
            |shape: &mut DecoderShape| shape.heads.kv_heads = 3,
        ] {
            let mut shape = qwen2_shape();
            change(&mut shape);
            assert!(matches!(shape.validate(), Err(Error::Limit(_))));
        }
    }

    /// Position of the token whose operators the tests examine.
    const POSITION: u32 = 13;

    /// An indexer whose two projections are apart.
    const INDEXER_LAYER: IndexerLayer = IndexerLayer {
        key: DeviceMatrix::f16(0x20_0000),
        query: DeviceMatrix::f16(0x40_0000),
        key_norm: 0x60_0000,
        query_norm: 0x60_1000,
        open_keys: 0x60_2000,
        block_keys: 0x70_0000,
    };

    /// A transport of a device that can only allocate.
    struct AllocationTransport;

    impl Transport for AllocationTransport {
        fn dram_info(&self) -> Result<DramInfo> {
            Ok(DramInfo {
                base: 0x80_0000_0000,
                size: 1 << 30,
                dma_max_elem_size: 1 << 16,
                dma_max_elem_count: 4,
                dma_alignment: 64,
            })
        }
        fn fw_update(&self, _: &[u8]) -> Result<()> {
            unreachable!("no firmware is loaded")
        }
        fn sq_count(&self) -> Result<u16> {
            Ok(1)
        }
        fn sq_max_msg_size(&self) -> Result<u16> {
            Ok(4096)
        }
        fn push_sq(&self, _: u16, _: &[u8], _: u8) -> Result<bool> {
            unreachable!("no command is issued")
        }
        fn pop_cq(&self) -> Result<Option<PoppedResponse>> {
            Ok(None)
        }
        fn extract_trace(&self, _: u8) -> Result<Vec<u8>> {
            Ok(Vec::new())
        }
    }

    /// An operator that a decoder has issued.
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Issued {
        operator: DecodeOperator,
        /// The vector that the operator adds, if any.
        addend: Option<u64>,
        output: u64,
    }

    /// The position and tokens of a delta rule, with the pending updates and
    /// those settled if it defers its own.
    type IssuedDeltaRule = (u32, u32, Option<(u32, u32)>);

    /// A queue that records the operators, and checks the arguments of most of
    /// them with their builders.
    struct Recorder {
        issued: Vec<Issued>,
        delta_rules: Vec<IssuedDeltaRule>,
        /// Greatest number of tokens of a routed matrix-matrix product.
        routed_tokens: u32,
    }

    impl Default for Recorder {
        fn default() -> Self {
            Self {
                issued: Vec::new(),
                delta_rules: Vec::new(),
                routed_tokens: MATMUL_MAX_TOKENS,
            }
        }
    }

    impl Recorder {
        fn push(
            &mut self,
            operator: DecodeOperator,
            addend: Option<u64>,
            output: u64,
        ) -> Result<()> {
            self.issued.push(Issued {
                operator,
                addend,
                output,
            });
            Ok(())
        }
    }

    impl OperatorQueue for Recorder {
        fn batch(&mut self, operator: &BatchOperator, tokens: u32) -> Result<()> {
            let workspace = DeviceRegion {
                addr: 0x1_0000,
                size: rms_norm_workspace_bytes(32),
            };
            operator.args(32, workspace, tokens)?;
            let mut added = None;
            let output = match operator {
                BatchOperator::RmsNorm { output, .. }
                | BatchOperator::ScaledSwiglu { output, .. }
                | BatchOperator::ScaledSilu { output, .. }
                | BatchOperator::Gate { output, .. } => output.address,
                BatchOperator::RopeAppend { buffers, .. } => buffers.key_cache,
                BatchOperator::Route { routing, .. } => *routing,
                BatchOperator::StreamNorm { buffers, .. } => {
                    added = buffers.addend.map(|addend| addend.vector);
                    buffers.output
                }
                BatchOperator::StreamSum { output, .. }
                | BatchOperator::ShortConvolution { output, .. } => *output,
                BatchOperator::DeltaRule {
                    buffers,
                    position,
                    deferral,
                    ..
                } => {
                    let updates = deferral.map(|deferral| (deferral.pending, deferral.settled));
                    self.delta_rules.push((*position, tokens, updates));
                    buffers.output
                }
            };
            self.push(operator.operator(), added, output)
        }
        fn matvec(
            &mut self,
            _: DeviceMatrix,
            _: u64,
            addend: Option<u64>,
            output: u64,
            _: u32,
            _: u32,
        ) -> Result<()> {
            self.push(DecodeOperator::MatvecF16, addend, output)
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
            matmul_args(1, weights, input, addend, output, shape, tokens)?;
            self.push(
                DecodeOperator::Matmul,
                addend.map(|vectors| vectors.address),
                output.address,
            )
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
            index_append_args(
                32,
                shape,
                style,
                rotated_dimensions,
                buffers,
                epsilon,
                position,
            )?;
            self.push(DecodeOperator::IndexAppend, None, buffers.rotated_query)
        }
        fn block_scores(
            &mut self,
            shape: &IndexerShape,
            buffers: &BlockSelectBuffers,
            position: u32,
        ) -> Result<()> {
            block_scores_args(32, shape, buffers, position)?;
            self.push(DecodeOperator::BlockScores, None, buffers.scores)
        }
        fn block_select(
            &mut self,
            shape: &IndexerShape,
            buffers: &BlockSelectBuffers,
            position: u32,
        ) -> Result<()> {
            block_select_args(32, shape, buffers, position)?;
            self.push(DecodeOperator::BlockSelect, None, buffers.selection)
        }
        fn exchange_sum(&mut self, exchange: &Exchange, output: u64) -> Result<()> {
            exchange_sum_args(
                32,
                exchange.partial,
                exchange.incoming,
                output,
                exchange.length,
                exchange.spent,
            )?;
            // The addend records the partial sum of this card.
            self.push(DecodeOperator::ExchangeSum, Some(exchange.partial), output)
        }
        fn swiglu(&mut self, _: u64, output: u64, _: u32, _: u32) -> Result<()> {
            self.push(DecodeOperator::Swiglu, None, output)
        }
        fn routed_matvec(
            &mut self,
            _: &MatrixArray,
            _: u32,
            _: RoutedCombination,
            buffers: &RoutedMatvecBuffers,
        ) -> Result<()> {
            self.push(DecodeOperator::RoutedMatvec, buffers.addend, buffers.output)
        }
        fn routed_matmul_tokens(&self, _: &MatrixArray, _: u32, _: RoutedCombination) -> u32 {
            self.routed_tokens
        }
        fn routed_matmul(
            &mut self,
            weights: &MatrixArray,
            slots: u32,
            combination: RoutedCombination,
            buffers: &RoutedMatmulBuffers,
            tokens: u32,
        ) -> Result<()> {
            let workspace = DeviceRegion {
                addr: 0x90_0000_0000,
                size: 1 << 20,
            };
            routed_matmul_args(32, weights, slots, combination, buffers, workspace, tokens)?;
            self.push(
                DecodeOperator::RoutedMatmul,
                buffers.addend.map(|vectors| vectors.address),
                buffers.output.address,
            )
        }
        fn ngram_gate(
            &mut self,
            buffers: &NgramGateBuffers,
            length: u32,
            n_streams: u32,
            epsilon: f32,
        ) -> Result<()> {
            let workspace = DeviceRegion {
                addr: 0x1_0000,
                size: rms_norm_workspace_bytes(32),
            };
            ngram_gate_args(32, buffers, workspace, length, n_streams, epsilon)?;
            self.push(DecodeOperator::NgramGate, None, buffers.output)
        }
        fn ngram_inject(
            &mut self,
            buffers: &NgramInjectBuffers,
            length: u32,
            n_streams: u32,
            convolution: &NgramConvolution,
            position: u32,
        ) -> Result<()> {
            ngram_inject_args(32, buffers, length, n_streams, convolution, position)?;
            self.push(DecodeOperator::NgramInject, None, buffers.residual)
        }
        fn attention(
            &mut self,
            _: &HeadShape,
            _: u32,
            _: f32,
            buffers: &DecodeAttentionBuffers,
        ) -> Result<()> {
            // The addend records the selection, of which an attention has at
            // most one.
            let selection = buffers.selection.map(|selection| selection.masks);
            self.push(DecodeOperator::Attention, selection, buffers.output)
        }
        fn attention_batch(
            &mut self,
            shape: &HeadShape,
            first_positions: u32,
            scale: f32,
            buffers: &AttentionBatchBuffers,
            tokens: u32,
        ) -> Result<()> {
            crate::decode::attention_batch_args(
                32,
                shape,
                first_positions,
                scale,
                buffers,
                tokens,
            )?;
            let selection = buffers.selection.map(|selection| selection.masks);
            self.push(
                DecodeOperator::AttentionBatch,
                selection,
                buffers.output.address,
            )
        }
    }

    /// The operators of one token, with logits, of a model of two attention
    /// layers with the feed-forward network `feed_forward`, and the
    /// activation buffers that they use.
    fn issue_token(
        shape: &DecoderShape,
        input: ResidualInput,
        feed_forward: FeedForward,
        injections: [Option<NgramInjection>; 2],
    ) -> (Vec<Issued>, DecoderActivations) {
        issue_batch(shape, input, feed_forward, injections, 1)
    }

    /// As [`issue_token`], for a batch of `tokens` tokens.
    fn issue_batch(
        shape: &DecoderShape,
        input: ResidualInput,
        feed_forward: FeedForward,
        injections: [Option<NgramInjection>; 2],
        tokens: u32,
    ) -> (Vec<Issued>, DecoderActivations) {
        issue_divided(shape, input, feed_forward, injections, tokens, None)
    }

    /// As [`issue_batch`], with the layers divided as `division` gives.
    fn issue_divided(
        shape: &DecoderShape,
        input: ResidualInput,
        feed_forward: FeedForward,
        injections: [Option<NgramInjection>; 2],
        tokens: u32,
        division: Option<LayerDivision<'_>>,
    ) -> (Vec<Issued>, DecoderActivations) {
        let matrix = DeviceMatrix::q8_0(0x1000);
        let layer = DecoderLayer {
            injection: None,
            mixer_input: input,
            mixer: TokenMixer::Attention(AttentionLayer {
                query: matrix,
                key: matrix,
                value: matrix,
                output_gate: None,
                qkv_bias: None,
                query_norm: None,
                key_norm: None,
                output: matrix,
                key_cache: 0x10_0000_0000,
                value_cache: 0x20_0000_0000,
                indexer: shape.indexer.map(|_| INDEXER_LAYER),
            }),
            feed_forward_input: input,
            feed_forward,
        };
        let layers = injections.map(|injection| DecoderLayer { injection, ..layer });
        for layer in &layers {
            check_layer(shape, 0, layer).unwrap();
        }
        let weights = DecoderWeights {
            rope_table: DeviceRegion {
                addr: 0x1000,
                size: 1 << 20,
            },
            layers: layers.to_vec(),
            output: Some(OutputWeights {
                input,
                projection: matrix,
            }),
        };
        let device = Device::with_transport(AllocationTransport).unwrap();
        let activations =
            DecoderActivations::allocate(&device, shape, DecoderCapacity::batch(tokens)).unwrap();
        let mut recorder = Recorder::default();
        OperatorIssuer {
            shape,
            weights: &weights,
            activations: &activations,
            trials: None,
            completes_residual: false,
            division,
        }
        .issue_step(&mut recorder, POSITION, tokens, last_logits(tokens, true))
        .unwrap();
        (recorder.issued, activations)
    }

    /// Exchanges of a link that does not exist, each with buffers of its own.
    #[derive(Default)]
    struct ExchangeCounter(Cell<u64>);

    impl ExchangeCounter {
        const PARTIALS: u64 = 0x50_0000_0000;
        const BYTES: u64 = 1 << 20;
    }

    impl ExchangeSource for ExchangeCounter {
        fn exchange(&self, length: u32) -> Result<Exchange> {
            assert!(u64::from(length) * 4 <= Self::BYTES);
            let sequence = self.0.get();
            self.0.set(sequence + 1);
            let partial = Self::PARTIALS + 2 * sequence * Self::BYTES;
            Ok(Exchange {
                sequence,
                partial,
                incoming: partial + Self::BYTES,
                spent: None,
                length,
            })
        }
    }

    #[test]
    fn divided_layers_exchange_the_output_of_every_part() {
        let matrix = DeviceMatrix::q8_0(0x1000);
        let dense = FeedForward::Dense {
            gate_up: matrix,
            down: matrix,
        };
        let input = ResidualInput::Norm(0x1000);
        let shape = qwen2_shape();
        for (tokens, adds_residual) in [(1, true), (1, false), (3, true), (3, false)] {
            let (whole, buffers) = issue_batch(&shape, input, dense, [None; 2], tokens);
            let whole_residual = buffers.residual.addr();
            let exchanges = ExchangeCounter::default();
            let division = LayerDivision {
                exchanges: &exchanges,
                adds_residual,
            };
            let (issued, buffers) =
                issue_divided(&shape, input, dense, [None; 2], tokens, Some(division));
            let residual = buffers.residual.addr();
            // Two for each of the two layers.
            assert_eq!(exchanges.0.get(), 4);

            let mut partial = ExchangeCounter::PARTIALS;
            let mut remaining = issued.iter();
            for expected in &whole {
                let issued = remaining.next().unwrap();
                assert_eq!(issued.operator, expected.operator);
                if expected.output != whole_residual {
                    continue;
                }
                assert_eq!(issued.output, partial);
                assert_eq!(issued.addend, adds_residual.then_some(residual));
                let sum = remaining.next().unwrap();
                assert_eq!(sum.operator, DecodeOperator::ExchangeSum);
                assert_eq!((sum.addend, sum.output), (Some(partial), residual));
                partial += 2 * ExchangeCounter::BYTES;
            }
            assert!(remaining.next().is_none());
        }
    }

    #[test]
    fn rows_of_a_divided_delta_net_are_padded() {
        let mut shape = qwen35_shape();
        let delta_net = shape.delta_net.as_mut().unwrap();
        delta_net.heads.key_heads = 8;
        delta_net.heads.value_heads = 8;
        let delta_net = *delta_net;
        assert!(shape.validate().is_ok());
        assert_eq!(delta_net.head_rows(), 16);
        assert_eq!(delta_net.projection_length(), 3072 + 1024 + 16 + 16);
    }

    #[test]
    fn an_indexer_selects_the_positions_of_its_attention() {
        let matrix = DeviceMatrix::q8_0(0x1000);
        let dense = FeedForward::Dense {
            gate_up: matrix,
            down: matrix,
        };
        let input = ResidualInput::Norm(0x1000);
        let full_shape = qwen2_shape();
        let shape = DecoderShape {
            indexer: Some(IndexerShape {
                query_heads: 4,
                key_length: 128,
                block_length: 4,
                block_count: 2,
                context: full_shape.heads.context,
                open_blocks: 1,
            }),
            ..full_shape
        };
        assert!(shape.validate().is_ok());
        let (full, _) = issue_token(&full_shape, input, dense, [None; 2]);
        let (issued, activations) = issue_token(&shape, input, dense, [None; 2]);
        let buffers = activations.indexer.unwrap();
        let projections = buffers.projections.addr();
        let selection = buffers.selection.addr;
        let index_projections = [
            (DecodeOperator::MatvecF16, projections),
            (DecodeOperator::MatvecF16, projections + 128 * 4),
        ];
        let index_selection = [
            (DecodeOperator::IndexAppend, buffers.rotated_query.addr()),
            (DecodeOperator::BlockScores, buffers.scores.addr),
            (DecodeOperator::BlockSelect, selection),
        ];

        // The operators of the model without indexers, with the projections of
        // the indexer after those of each attention, which the rotation
        // follows, and its selection before the attention.
        let mut remaining = issued.iter();
        for expected in &full {
            let selected = expected.operator == DecodeOperator::Attention;
            let inserted = match expected.operator {
                DecodeOperator::RopeAppend => &index_projections[..],
                DecodeOperator::Attention => &index_selection[..],
                _ => &[],
            };
            for &operator in inserted {
                let issued = remaining.next().unwrap();
                assert_eq!((issued.operator, issued.output), operator);
                assert_eq!(issued.addend, None);
            }
            let issued = remaining.next().unwrap();
            assert_eq!(issued.operator, expected.operator);
            if selected {
                assert_eq!(expected.addend, None);
                assert_eq!(issued.addend, Some(selection));
            }
        }
        assert!(remaining.next().is_none());

        let mut other_context = shape;
        other_context.indexer.as_mut().unwrap().context /= 2;
        assert!(matches!(other_context.validate(), Err(Error::Limit(_))));
    }

    #[test]
    fn every_part_output_enters_the_streams_once() {
        let matrix = DeviceMatrix::q8_0(0x1000);
        let mixer = ResidualInput::Streams(StreamMixer {
            norm: 0x10_0000,
            down: matrix,
            up: matrix,
        });
        let dense = FeedForward::Dense {
            gate_up: matrix,
            down: matrix,
        };
        let mixture = |shared: bool| {
            FeedForward::Mixture(MixtureLayer {
                router: matrix,
                gate_up: matrix,
                down: matrix,
                shared: shared.then_some(SharedExpert {
                    gate_up: matrix,
                    down: matrix,
                }),
            })
        };
        let mixture_shape = |shared: bool| {
            let mixture = qwen36_mixture();
            Some(MixtureShape {
                shared_length: mixture.shared_length.filter(|_| shared),
                ..mixture
            })
        };
        for (feed_forward, mixture) in [
            (dense, None),
            (mixture(true), mixture_shape(true)),
            (mixture(false), mixture_shape(false)),
        ] {
            let single_shape = DecoderShape {
                mixture,
                ..qwen2_shape()
            };
            let shape = DecoderShape {
                streams: Some(StreamShape {
                    count: 4,
                    rank: 256,
                }),
                ..single_shape
            };
            let (issued, activations) = issue_token(&shape, mixer, feed_forward, [None; 2]);
            let (single, single_activations) = issue_token(
                &single_shape,
                ResidualInput::Norm(0x1000),
                feed_forward,
                [None; 2],
            );
            let residual = activations.residual.addr();
            let part_output = activations.streams.unwrap().part_output.addr();
            let single_residual = single_activations.residual.addr();

            // Two parts in each of the two layers, and the logits: each read
            // of the streams takes the place of one normalisation.
            let mut remaining = issued.as_slice();
            let mut reads = 0;
            for expected in &single {
                if expected.operator == DecodeOperator::RmsNorm {
                    let (read, rest) = remaining.split_at(5);
                    let operators: Vec<_> = read.iter().map(|issued| issued.operator).collect();
                    assert_eq!(
                        operators,
                        [
                            DecodeOperator::StreamNorm,
                            DecodeOperator::MatvecF16,
                            DecodeOperator::ScaledSilu,
                            DecodeOperator::MatvecF16,
                            DecodeOperator::StreamSum,
                        ]
                    );
                    assert_eq!(read[0].addend, (reads > 0).then_some(part_output));
                    assert_eq!(read[4].output, activations.normalised.addr());
                    reads += 1;
                    remaining = rest;
                } else {
                    let (issued, rest) = remaining.split_first().unwrap();
                    assert_eq!(issued.operator, expected.operator);
                    // The products that end a part of a layer: the first adds
                    // nothing to the output of the part, and those after it
                    // add to that output.
                    if expected.output == single_residual {
                        assert_eq!(expected.addend, Some(single_residual));
                        assert_eq!(issued.output, part_output);
                    } else {
                        assert_ne!(issued.output, part_output);
                    }
                    remaining = rest;
                }
            }
            assert!(remaining.is_empty());
            assert_eq!(reads, 5);

            let mut written = false;
            for issued in &issued {
                assert_ne!(issued.output, residual);
                if issued.operator == DecodeOperator::StreamNorm {
                    assert_eq!(issued.addend.is_some(), written);
                    written = false;
                } else if issued.output == part_output {
                    assert_eq!(issued.addend, written.then_some(part_output));
                    written = true;
                }
            }
            assert!(!written);
        }
    }

    /// A batch has the operators of one token, each for all tokens except those
    /// of the logits, apart from the injections, which are issued once per token.
    #[test]
    fn a_batch_shares_its_products() {
        const TOKENS: usize = 3;
        let matrix = DeviceMatrix::q8_0(0x1000);
        let mixer = ResidualInput::Streams(StreamMixer {
            norm: 0x10_0000,
            down: matrix,
            up: matrix,
        });
        let mixture = FeedForward::Mixture(MixtureLayer {
            router: matrix,
            gate_up: matrix,
            down: matrix,
            shared: Some(SharedExpert {
                gate_up: matrix,
                down: matrix,
            }),
        });
        let dense = FeedForward::Dense {
            gate_up: matrix,
            down: matrix,
        };
        let norm = ResidualInput::Norm(0x1000);
        let with_mixture = DecoderShape {
            mixture: Some(qwen36_mixture()),
            ..qwen2_shape()
        };
        let with_streams = DecoderShape {
            mixture: Some(qwen36_mixture()),
            ..ngram_model_shape()
        };
        let injection = NgramInjection {
            key: matrix,
            value: matrix,
            key_norm: 0x10_0000,
            query_norm: 0x10_0000,
            convolution_norm: 0x10_0000,
            convolution: 0x11_0000,
            ring: 0x20_0000,
        };
        for (shape, input, feed_forward, injections) in [
            (qwen2_shape(), norm, dense, [None; 2]),
            (with_mixture, norm, mixture, [None; 2]),
            (with_streams, mixer, mixture, [None, Some(injection)]),
        ] {
            let (single, _) = issue_batch(&shape, input, feed_forward, injections, 1);
            let (batch, activations) =
                issue_batch(&shape, input, feed_forward, injections, TOKENS as u32);
            let outputs = |issued: &[Issued], operator: DecodeOperator| -> Vec<u64> {
                let of_operator = issued.iter().filter(|issued| issued.operator == operator);
                of_operator.map(|issued| issued.output).collect()
            };
            // The input of the logits is read for the last token alone.
            let logit_operators = if shape.streams.is_some() { 5 } else { 1 };
            let layers = |issued: &[Issued]| issued[..issued.len() - 1 - logit_operators].to_vec();
            let (single_layers, batch_layers) = (layers(&single), layers(&batch));
            assert_eq!(batch.last().unwrap().output, activations.logits.addr());
            assert_eq!(
                batch[batch_layers.len()..]
                    .iter()
                    .map(|issued| issued.operator)
                    .collect::<Vec<_>>(),
                single[single_layers.len()..]
                    .iter()
                    .map(|issued| issued.operator)
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                batch[batch.len() - 2].output,
                activations.normalised.addr() + (TOKENS as u64 - 1) * 896 * 4
            );

            assert!(outputs(&batch_layers, DecodeOperator::MatvecF16).is_empty());
            assert_eq!(
                outputs(&batch_layers, DecodeOperator::Matmul).len(),
                outputs(&single_layers, DecodeOperator::MatvecF16).len()
            );
            assert!(outputs(&batch_layers, DecodeOperator::RoutedMatvec).is_empty());
            assert_eq!(
                outputs(&batch_layers, DecodeOperator::RoutedMatmul).len(),
                outputs(&single_layers, DecodeOperator::RoutedMatvec).len()
            );
            for operator in [
                DecodeOperator::RmsNorm,
                DecodeOperator::RopeAppend,
                DecodeOperator::Route,
                DecodeOperator::Swiglu,
                DecodeOperator::ScaledSwiglu,
                DecodeOperator::StreamNorm,
                DecodeOperator::ScaledSilu,
                DecodeOperator::StreamSum,
            ] {
                assert_eq!(
                    outputs(&batch_layers, operator).len(),
                    outputs(&single_layers, operator).len()
                );
            }
            for operator in [DecodeOperator::NgramGate, DecodeOperator::NgramInject] {
                assert_eq!(
                    outputs(&batch_layers, operator).len(),
                    TOKENS * outputs(&single_layers, operator).len(),
                    "{operator:?}"
                );
            }
            assert!(outputs(&batch_layers, DecodeOperator::Attention).is_empty());
            let attentions = outputs(&batch_layers, DecodeOperator::AttentionBatch);
            assert_eq!(
                attentions.len(),
                outputs(&single_layers, DecodeOperator::Attention).len()
            );
            assert!(
                attentions
                    .iter()
                    .all(|&output| output == activations.mixed.addr())
            );
        }
    }

    /// A routed product is divided into batches of the tokens that the queue
    /// admits, and a token alone is a matrix-vector product.
    #[test]
    fn a_routed_product_is_divided_as_its_workspace_requires() {
        let weights = MatrixArray::new(DeviceMatrix::q4_k(0x100_0000), 2048, 512, 256);
        let buffers = RoutedMatmulBuffers {
            routing: 0x20_0000,
            input: TokenVectors::packed(0x30_0000, 4096).unwrap(),
            addend: Some(TokenVectors::packed(0x50_0000, 2048).unwrap()),
            output: TokenVectors::packed(0x60_0000, 2048).unwrap(),
        };
        let (matmul, matvec) = (DecodeOperator::RoutedMatmul, DecodeOperator::RoutedMatvec);
        for (routed_tokens, tokens, expected) in [
            (4, 9, vec![(matmul, 0), (matmul, 4), (matvec, 8)]),
            (128, 9, vec![(matmul, 0)]),
            (128, 1, vec![(matvec, 0)]),
            (0, 2, vec![(matvec, 0), (matvec, 1)]),
        ] {
            let mut recorder = Recorder {
                routed_tokens,
                ..Recorder::default()
            };
            issue_routed_product(
                &mut recorder,
                &weights,
                8,
                RoutedCombination::Sum,
                buffers,
                tokens,
            )
            .unwrap();
            let expected: Vec<Issued> = expected
                .into_iter()
                .map(|(operator, token)| Issued {
                    operator,
                    addend: Some(0x50_0000 + token * 2048 * 4),
                    output: 0x60_0000 + token * 2048 * 4,
                })
                .collect();
            assert_eq!(recorder.issued, expected);
        }
    }

    /// The projections of a batch are the rows of the ring, in two products
    /// where they pass its end.
    #[test]
    fn a_batch_of_a_delta_net_writes_its_ring() {
        let mut shape = qwen35_shape();
        shape.delta_net.as_mut().unwrap().ring_rows = 8;
        assert!(check_ring_rows(&shape, 5).is_ok());
        assert!(matches!(check_ring_rows(&shape, 6), Err(Error::Limit(_))));

        let delta_net = shape.delta_net.unwrap();
        let row_bytes = delta_net.projection_length() * 4;
        let ring = 0x4000_0000;
        let qkv = DeviceMatrix::q8_0(0x100_0000);
        let after = |matrix: DeviceMatrix, rows| {
            matrix.offset(MatrixFormat::Q8_0.matrix_bytes(rows, shape.embedding_length))
        };
        let gate = after(qkv, 6144);
        let alpha = after(gate, 2048);
        let layer = DeltaNetLayer {
            qkv,
            gate,
            alpha,
            beta: after(alpha, 16),
            convolution: 0x1000,
            decay_rate: 0x1000,
            decay_offset: 0x1000,
            output_norm: 0x1000,
            output: qkv,
            ring,
            state: 0x5000_0000,
        };
        let weights = DecoderWeights {
            rope_table: DeviceRegion {
                addr: 0x1000,
                size: 1 << 20,
            },
            layers: Vec::new(),
            output: Some(OutputWeights {
                input: ResidualInput::Norm(0x1000),
                projection: qkv,
            }),
        };
        let device = Device::with_transport(AllocationTransport).unwrap();
        let activations =
            DecoderActivations::allocate(&device, &shape, DecoderCapacity::batch(5)).unwrap();
        let issuer = OperatorIssuer {
            shape: &shape,
            weights: &weights,
            activations: &activations,
            trials: None,
            completes_residual: false,
            division: None,
        };
        for (position, tokens, products) in [
            (0, 1, vec![(DecodeOperator::MatvecF16, 0)]),
            (3, 5, vec![(DecodeOperator::Matmul, 3)]),
            (
                6,
                4,
                vec![(DecodeOperator::Matmul, 6), (DecodeOperator::Matmul, 0)],
            ),
            (
                15,
                2,
                vec![
                    (DecodeOperator::MatvecF16, 7),
                    (DecodeOperator::MatvecF16, 0),
                ],
            ),
        ] {
            let mut recorder = Recorder::default();
            issuer
                .issue_delta_net(&mut recorder, &delta_net, &layer, None, position, tokens)
                .unwrap();
            let (first, others) = recorder.issued.split_at(products.len());
            let expected: Vec<_> = products
                .iter()
                .map(|&(operator, row)| (operator, ring + row * row_bytes))
                .collect();
            let issued: Vec<_> = first
                .iter()
                .map(|issued| (issued.operator, issued.output))
                .collect();
            assert_eq!(issued, expected);
            let mut expected = vec![(DecodeOperator::ShortConvolution, activations.qkv.addr())];
            let mut token = 0;
            for &(_, row) in &products {
                let output =
                    activations.mixed.addr() + token * delta_net.heads.output_elements() * 4;
                expected.push((DecodeOperator::DeltaRule, output));
                expected.push((DecodeOperator::Gate, output));
                token += u64::from(delta_net.ring_rows) - row;
            }
            let issued: Vec<_> = others
                .iter()
                .map(|issued| (issued.operator, issued.output))
                .collect();
            assert_eq!(issued, expected);
        }
    }

    /// Trials of three tokens for a model of `layers` layers, whose records are
    /// not allocated.
    fn trials(layers: usize) -> Trials {
        Trials {
            capacity: 3,
            records: vec![0x6000_0000; layers],
            workspace: 0x7000_0000,
            updates: vec![Cell::default(); layers],
        }
    }

    #[test]
    fn a_step_may_withdraw_only_the_recorded_tokens() {
        let trials = trials(2);
        // The updates pending before a step of two tokens at the position.
        let pending = |position| {
            trials
                .deferred_state(1, position, 2)
                .ok()
                .map(|state| (state.deferral.pending, state.deferral.settled))
        };
        assert_eq!(pending(0), Some((0, 0)));
        assert_eq!(pending(1), None);
        trials.advance(0..2, 0, 2);
        assert_eq!(
            [0, 1, 2, 3].map(pending),
            [Some((0, 0)), Some((1, 1)), Some((2, 2)), None]
        );
        // One of the two tokens is withdrawn.
        trials.advance(0..2, 1, 3);
        assert_eq!(
            [1, 2, 4, 5].map(pending),
            [Some((0, 0)), Some((1, 1)), Some((3, 3)), None]
        );
        // A step of more tokens than can be recorded updates the state itself.
        trials.advance(0..2, 4, 5);
        assert_eq!([8, 9, 10].map(pending), [None, Some((0, 0)), None]);
        // The start of a sequence requires nothing of the state.
        assert_eq!(pending(0), Some((0, 0)));
        trials.set_settled(6);
        assert_eq!([5, 6, 7].map(pending), [None, Some((0, 0)), None]);
        assert!(trials.deferred_state(0, 6, 3).unwrap().defers);
        assert!(!trials.deferred_state(0, 6, 4).unwrap().defers);
        // The layers advance separately.
        trials.advance(0..1, 6, 1);
        assert!(trials.deferred_state(0, 7, 1).is_ok());
        assert_eq!(pending(7), None);
    }

    #[test]
    fn trials_require_the_history_of_every_token() {
        let shape = ngram_model_shape();
        assert!(check_trial(&shape, 0).is_ok());
        assert!(check_trial(&shape, 1).is_ok());
        assert!(matches!(
            check_trial(&shape, 2),
            Err(Error::Limit(message)) if message.contains("at least 11")
        ));
        let mut longer = shape;
        longer.ngram.as_mut().unwrap().ring_rows = 12;
        assert!(check_trial(&longer, 3).is_ok());
        assert!(check_trial(&longer, 4).is_err());
    }

    /// The updates of a step are deferred across the end of the ring of the
    /// projections; a step of more tokens first settles those pending.
    #[test]
    fn a_delta_net_defers_its_updates() {
        let mut shape = qwen35_shape();
        shape.delta_net.as_mut().unwrap().ring_rows = 8;
        let delta_net = shape.delta_net.unwrap();
        let matrix = DeviceMatrix::q8_0(0x100_0000);
        let layer = DeltaNetLayer {
            qkv: matrix,
            gate: matrix,
            alpha: matrix,
            beta: matrix,
            convolution: 0x1000,
            decay_rate: 0x1000,
            decay_offset: 0x1000,
            output_norm: 0x1000,
            output: matrix,
            ring: 0x4000_0000,
            state: 0x5000_0000,
        };
        let weights = DecoderWeights {
            rope_table: DeviceRegion {
                addr: 0x1000,
                size: 1 << 20,
            },
            layers: vec![
                DecoderLayer {
                    injection: None,
                    mixer_input: ResidualInput::Norm(0x1000),
                    mixer: TokenMixer::DeltaNet(layer),
                    feed_forward_input: ResidualInput::Norm(0x1000),
                    feed_forward: FeedForward::Dense {
                        gate_up: matrix,
                        down: matrix,
                    },
                };
                2
            ],
            output: Some(OutputWeights {
                input: ResidualInput::Norm(0x1000),
                projection: matrix,
            }),
        };
        let device = Device::with_transport(AllocationTransport).unwrap();
        let activations =
            DecoderActivations::allocate(&device, &shape, DecoderCapacity::batch(5)).unwrap();
        let trials = trials(2);
        trials.advance(0..2, 5, 2);
        let issuer = OperatorIssuer {
            shape: &shape,
            weights: &weights,
            activations: &activations,
            trials: Some(&trials),
            completes_residual: false,
            division: None,
        };
        let delta_rules = |position, tokens| {
            let mut recorder = Recorder::default();
            let state = trials.deferred_state(0, position, tokens).unwrap();
            issuer
                .issue_delta_net(
                    &mut recorder,
                    &delta_net,
                    &layer,
                    Some(state),
                    position,
                    tokens,
                )
                .unwrap();
            recorder.delta_rules
        };
        assert_eq!(delta_rules(6, 1), [(6, 1, Some((1, 1)))]);
        // Two tokens before the end of the ring, whose updates are pending for
        // the third.
        assert_eq!(
            delta_rules(6, 3),
            [(6, 2, Some((1, 1))), (8, 1, Some((2, 0)))]
        );
        assert_eq!(
            delta_rules(7, 5),
            [(7, 0, Some((2, 2))), (7, 1, None), (8, 4, None)]
        );
        assert_eq!(delta_rules(5, 5)[0], (5, 3, None));

        let settlement = |position| {
            let mut recorder = Recorder::default();
            issuer
                .issue_settlement(&mut recorder, position)
                .map(|()| recorder.delta_rules)
        };
        assert_eq!(settlement(7).unwrap(), [(7, 0, Some((2, 2))); 2]);
        assert_eq!(settlement(5).unwrap(), []);
        assert!(settlement(8).is_err());
        assert!(settlement(4).is_err());
    }

    /// The residual of a prediction layer is the sum of two projections, of
    /// which no operator overwrites what a later one reads; the layer and its
    /// logits follow in the buffers of the prediction.
    #[test]
    fn a_prediction_begins_with_two_projections() {
        const CAPACITY: u32 = 6;
        let matrix = DeviceMatrix::q8_0(0x1000);
        let streams = ResidualInput::Streams(StreamMixer {
            norm: 0x10_0000,
            down: matrix,
            up: matrix,
        });
        for (shape, input) in [
            (qwen2_shape(), ResidualInput::Norm(0x1000)),
            (ngram_model_shape(), streams),
        ] {
            let layer = DecoderLayer {
                injection: None,
                mixer_input: input,
                mixer: TokenMixer::Attention(AttentionLayer {
                    query: matrix,
                    key: matrix,
                    value: matrix,
                    output_gate: None,
                    qkv_bias: None,
                    query_norm: None,
                    key_norm: None,
                    output: matrix,
                    key_cache: 0x10_0000_0000,
                    value_cache: 0x20_0000_0000,
                    indexer: None,
                }),
                feed_forward_input: input,
                feed_forward: FeedForward::Dense {
                    gate_up: matrix,
                    down: matrix,
                },
            };
            let model = DecoderWeights {
                rope_table: DeviceRegion {
                    addr: 0x1000,
                    size: 1 << 20,
                },
                layers: vec![layer; 2],
                output: Some(OutputWeights {
                    input,
                    projection: matrix,
                }),
            };
            let device = Device::with_transport(AllocationTransport).unwrap();
            let capacity = DecoderCapacity {
                batch_tokens: CAPACITY,
                trial_tokens: 3,
            };
            let shared = DecoderActivations::allocate(&device, &shape, capacity).unwrap();
            let weights = PredictionWeights {
                embedding_norm: 0x1000,
                residual_norm: 0x1000,
                embedding_projection: matrix,
                residual_projection: matrix,
                layer,
                output_input: input,
            };
            let allocate = |vocabulary_size| {
                Prediction::allocate(&device, &shape, &model, &shared, weights, vocabulary_size)
            };
            for refused in [0, 40, shape.vocabulary_size + 16] {
                assert!(allocate(refused).is_err());
            }
            let proposed = shape.vocabulary_size / 32 * 16;
            let prediction = allocate(proposed).unwrap();
            let issuer = prediction.issuer();
            let n_streams = shape.residual_length() / shape.embedding_length;
            let preceding =
                TokenVectors::packed(shared.residual.addr(), shape.residual_length()).unwrap();
            for tokens in [1, 2, CAPACITY] {
                let mut recorder = Recorder::default();
                issuer
                    .issue_prediction_input(&mut recorder, &prediction, preceding, tokens)
                    .unwrap();
                let issued = &recorder.issued;
                assert_eq!(issued.len() as u32, 3 + tokens.min(n_streams));
                assert_eq!(issued[0].operator, DecodeOperator::RmsNorm);
                assert_eq!(issued[0].output, shared.normalised.addr());
                assert_eq!(issued[1].operator, DecodeOperator::RmsNorm);
                let projected = issued[2];
                assert_eq!(projected.addend, None);
                let residual = prediction.activations.residual.addr();
                let vector_bytes = u64::from(shape.embedding_length) * 4;
                for (index, product) in issued[3..].iter().enumerate() {
                    let index = index as u64;
                    let (addend, output) = if tokens < n_streams {
                        (index, index * u64::from(n_streams))
                    } else {
                        (0, index)
                    };
                    assert_eq!(
                        product.addend,
                        Some(projected.output + addend * vector_bytes)
                    );
                    assert_eq!(product.output, residual + output * vector_bytes);
                }
                // The residuals of the model remain for a later prediction.
                let model_residual = shared.residual.addr();
                let end = model_residual + u64::from(CAPACITY * shape.residual_length()) * 4;
                assert!(
                    issued
                        .iter()
                        .all(|issued| !(model_residual..end).contains(&issued.output))
                );

                let mut recorder = Recorder::default();
                issuer
                    .issue_step(&mut recorder, POSITION, tokens, last_logits(tokens, true))
                    .unwrap();
                let projected = recorder.issued.last().unwrap();
                assert_eq!(projected.output, prediction.activations.logits.addr());
                assert_eq!(prediction.activations.logits.len(), proposed as usize);
            }
        }
    }

    /// Two ranges of layers issue the operators of the undivided model, apart
    /// from the addition of the pending output, which ends the first range
    /// where there are several streams and otherwise begins the second.
    #[test]
    fn ranges_of_layers_issue_the_operators_of_the_model() {
        let matrix = DeviceMatrix::q8_0(0x1000);
        let streams = ResidualInput::Streams(StreamMixer {
            norm: 0x10_0000,
            down: matrix,
            up: matrix,
        });
        let injection = NgramInjection {
            key: matrix,
            value: matrix,
            key_norm: 0x1000,
            query_norm: 0x1000,
            convolution_norm: 0x1000,
            convolution: 0x1000,
            ring: 0x20_0000,
        };
        for (shape, input, injection) in [
            (qwen2_shape(), ResidualInput::Norm(0x1000), None),
            (ngram_model_shape(), streams, None),
            (ngram_model_shape(), streams, Some(injection)),
        ] {
            // The caches distinguish the layers.
            let layer = |index: u64| DecoderLayer {
                injection: injection.filter(|_| index == 1),
                mixer_input: input,
                mixer: TokenMixer::Attention(AttentionLayer {
                    query: matrix,
                    key: matrix,
                    value: matrix,
                    output_gate: None,
                    qkv_bias: None,
                    query_norm: None,
                    key_norm: None,
                    output: matrix,
                    key_cache: (1 + index) << 36,
                    value_cache: (9 + index) << 36,
                    indexer: None,
                }),
                feed_forward_input: input,
                feed_forward: FeedForward::Dense {
                    gate_up: matrix,
                    down: matrix,
                },
            };
            let output = Some(OutputWeights {
                input,
                projection: matrix,
            });
            let range = |layers: Range<u64>, output| DecoderWeights {
                rope_table: DeviceRegion {
                    addr: 0x1000,
                    size: 1 << 20,
                },
                layers: layers.map(layer).collect(),
                output,
            };
            let device = Device::with_transport(AllocationTransport).unwrap();
            let activations =
                DecoderActivations::allocate(&device, &shape, DecoderCapacity::batch(4)).unwrap();
            let issue = |weights: &DecoderWeights, tokens, logits| {
                let mut recorder = Recorder::default();
                OperatorIssuer {
                    shape: &shape,
                    weights,
                    activations: &activations,
                    trials: None,
                    completes_residual: weights.output.is_none(),
                    division: None,
                }
                .issue_step(&mut recorder, POSITION, tokens, logits)
                .map(|()| recorder.issued)
            };
            let (whole, first, second) =
                (range(0..3, output), range(0..1, None), range(1..3, output));
            for tokens in [1, 4] {
                let logits = last_logits(tokens, true);
                assert!(matches!(
                    issue(&first, tokens, logits.clone()),
                    Err(Error::Limit(_))
                ));
                let whole = issue(&whole, tokens, logits.clone()).unwrap();
                let mut first = issue(&first, tokens, 0..0).unwrap();
                let mut second = issue(&second, tokens, logits).unwrap();
                if let Some(streams) = &activations.streams {
                    let completion = first.pop().unwrap();
                    let addend = Some(streams.part_output.addr());
                    assert_eq!(completion.operator, DecodeOperator::StreamNorm);
                    assert_eq!(completion.addend, addend);
                    assert_eq!(second[0].operator, DecodeOperator::StreamNorm);
                    assert_eq!(second[0].addend, None);
                    second[0].addend = addend;
                }
                first.append(&mut second);
                assert_eq!(first, whole);
            }
        }
    }

    /// A trial has the logits of every token in one product, and a step whose
    /// residuals a prediction layer reads completes them without logits.
    #[test]
    fn a_step_computes_the_logits_requested() {
        let shape = ngram_model_shape();
        let matrix = DeviceMatrix::q8_0(0x1000);
        let weights = DecoderWeights {
            rope_table: DeviceRegion {
                addr: 0x1000,
                size: 1 << 20,
            },
            layers: Vec::new(),
            output: Some(OutputWeights {
                input: ResidualInput::Streams(StreamMixer {
                    norm: 0x10_0000,
                    down: matrix,
                    up: matrix,
                }),
                projection: matrix,
            }),
        };
        let device = Device::with_transport(AllocationTransport).unwrap();
        let capacity = DecoderCapacity {
            batch_tokens: 4,
            trial_tokens: 3,
        };
        let activations = DecoderActivations::allocate(&device, &shape, capacity).unwrap();
        let issue = |completes_residual, tokens, logits| {
            let mut recorder = Recorder::default();
            OperatorIssuer {
                shape: &shape,
                weights: &weights,
                activations: &activations,
                trials: None,
                completes_residual,
                division: None,
            }
            .issue_step(&mut recorder, 0, tokens, logits)
            .map(|()| recorder.issued)
        };
        let logits = activations.logits.addr();
        for completes_residual in [false, true] {
            let trial = issue(completes_residual, 3, 0..3).unwrap();
            assert_eq!(trial.len(), 6);
            assert_eq!(trial[5].operator, DecodeOperator::Matmul);
            assert_eq!(trial[5].output, logits);
            let last = issue(completes_residual, 4, 3..4).unwrap();
            assert_eq!(last.len(), 6);
            assert_eq!(last[5].operator, DecodeOperator::MatvecF16);
            assert_eq!(last[5].output, logits);
        }
        assert!(issue(false, 4, 0..4).is_err());
        assert!(issue(false, 4, 0..0).unwrap().is_empty());
        let completion = issue(true, 4, 0..0).unwrap();
        assert_eq!(completion.len(), 1);
        assert_eq!(completion[0].operator, DecodeOperator::StreamNorm);
        assert_eq!(
            completion[0].addend,
            Some(activations.streams.unwrap().part_output.addr())
        );
    }
}
