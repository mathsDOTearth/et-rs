//! One decoding step of a decoder-only transformer of the Llama family,
//! issued as the operator launches of [`crate::decode`].
//!
//! For each token, the caller writes the embedding to
//! [`DecoderActivations::residual`] and calls [`Decoder::layers`] at the
//! token's position, which runs every layer of the model:
//!
//! ```text
//! RMS_NORM     x -> h               attention norm
//! MATVEC       h -> qkv  (+ bias)   Q, K and V rows, one product per
//!                                   run of adjacent matrices of a format
//! ROPE_APPEND  qkv -> caches        rotates q in place, appends k and v
//! ATTENTION    q, caches -> a       grouped-query, positions 0 ..= t
//! MATVEC       a -> x    (+ x)      output projection and residual
//! RMS_NORM     x -> h               feed-forward norm
//! MATVEC       h -> gate_up         concatenated gate and up rows
//! SWIGLU       gate_up -> g
//! MATVEC       g -> x    (+ x)      down projection and residual
//! ```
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
//! The query, key and value matrices of a layer ([`DecoderLayer::query`],
//! [`key`](DecoderLayer::key) and [`value`](DecoderLayer::value)) need not
//! share a format: in llama.cpp's K-quant mixtures the value matrix of some
//! layers is held at a higher precision than the query and key matrices.
//! Consecutive matrices of one format placed adjacently, each beginning
//! where the packed rows of the previous one end, form one product, so that
//! a layer whose three matrices share a format and are packed as their
//! concatenation costs one `MATVEC`; each further run of matrices costs
//! another (see [`qkv_products`]).
//!
//! The placement of the weights is the caller's: [`DecoderWeights`] holds
//! their device addresses, as [`DeviceMatrix`] values for the matrices, each
//! f16 ([`pack_f16_matrix`]), Q8_0 ([`pack_q8_0_matrix`]), Q4_K
//! ([`pack_q4_k_matrix`]) or Q6_K ([`pack_q6_k_matrix`]), and in f32 for
//! the norm weights and biases. The weights are to be evicted from the
//! device caches once after upload ([`DecodeLauncher::evict`]), since the
//! operators read them without invalidating them.
//!
//! [`pack_f16_matrix`]: crate::decode::pack_f16_matrix
//! [`pack_q8_0_matrix`]: crate::decode::pack_q8_0_matrix
//! [`pack_q4_k_matrix`]: crate::decode::pack_q4_k_matrix
//! [`pack_q6_k_matrix`]: crate::decode::pack_q6_k_matrix

use et_soc1::transport::Transport;
use et_soc1::{DeviceBuffer, DeviceRegion, Result};

use crate::decode::{
    DecodeAttentionBuffers, DecodeLauncher, DecodeOperator, DecodeProgram, DeviceMatrix, HeadShape,
    LaunchProfile, MatrixShape, OperatorQueue, PhaseTotal, RopeAppendBuffers, RopeStyle,
    check_whole_lines, limit,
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

/// Dimensions and constants of a model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecoderShape {
    /// Head counts, head dimension and cache capacity.
    pub heads: HeadShape,
    /// Length of the residual stream; a nonzero multiple of
    /// [`DECODE_BLOCK`](crate::abi::DECODE_BLOCK).
    pub embedding_length: u32,
    /// Length of the gate, of the up projection and of the SwiGLU output; a
    /// nonzero multiple of [`DECODE_BLOCK`](crate::abi::DECODE_BLOCK).
    pub feed_forward_length: u32,
    /// Number of logits; a nonzero multiple of
    /// [`DECODE_BLOCK`](crate::abi::DECODE_BLOCK).
    pub vocabulary_size: u32,
    /// Pairing of the rotated dimensions.
    pub rope_style: RopeStyle,
    /// Leading dimensions of each head that are rotated.
    pub rotated_dimensions: u32,
    /// Epsilon of the RMS normalisations.
    pub rms_norm_epsilon: f32,
    /// Scale of the attention scores, conventionally `1 / sqrt(head_dim)`.
    pub attention_scale: f32,
}

impl DecoderShape {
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
    /// nonzero multiple of [`DECODE_BLOCK`](crate::abi::DECODE_BLOCK), or a
    /// projection length exceeds `u32`.
    pub fn validate(&self) -> Result<()> {
        self.heads.validate()?;
        check_whole_lines("embedding_length", self.embedding_length)?;
        check_whole_lines("feed_forward_length", self.feed_forward_length)?;
        check_whole_lines("vocabulary_size", self.vocabulary_size)?;
        if self.heads.qkv_elements() > u64::from(u32::MAX)
            || self.feed_forward_length > u32::MAX / 2
        {
            return Err(limit(
                "the QKV or gate/up projection length exceeds u32".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Device addresses of the weights and the key/value cache of one layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecoderLayer {
    /// Attention norm weight, `embedding_length` f32.
    pub attention_norm: u64,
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
    /// Concatenated Q, K and V biases, [`DecoderShape::qkv_length`] f32,
    /// zero where a bias is absent; `None` when the model has none.
    pub qkv_bias: Option<u64>,
    /// Weight of the RMS normalisation of each query head before the rotary
    /// embedding, `head_dim` f32 (Qwen3); `None` when the model has none.
    pub query_norm: Option<u64>,
    /// Weight of the RMS normalisation of each key head before the rotary
    /// embedding, `head_dim` f32 (Qwen3); `None` when the model has none.
    pub key_norm: Option<u64>,
    /// Packed output projection: `embedding_length` rows of
    /// [`DecoderShape::attention_length`] columns.
    pub attention_output: DeviceMatrix,
    /// Feed-forward norm weight, `embedding_length` f32.
    pub feed_forward_norm: u64,
    /// Packed rows of the gate and then the up projection:
    /// `2 feed_forward_length` rows of `embedding_length` columns.
    pub gate_up: DeviceMatrix,
    /// Packed down projection: `embedding_length` rows of
    /// `feed_forward_length` columns.
    pub down: DeviceMatrix,
    /// Key cache, [`HeadShape::cache_bytes`] bytes.
    pub key_cache: u64,
    /// Value cache, [`HeadShape::cache_bytes`] bytes.
    pub value_cache: u64,
}

/// Device addresses of the weights of a model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecoderWeights {
    /// Rotation table of [`rope_table`](crate::decode::rope_table) for
    /// `heads.context` positions.
    pub rope_table: DeviceRegion,
    /// The layers, in order of evaluation.
    pub layers: Vec<DecoderLayer>,
    /// Final norm weight, `embedding_length` f32.
    pub output_norm: u64,
    /// Packed output projection: `vocabulary_size` rows of
    /// `embedding_length` columns.
    pub output: DeviceMatrix,
}

/// Activation buffers shared by every layer.
#[derive(Clone, Copy, Debug)]
pub struct DecoderActivations {
    /// The residual stream `x`, into which the caller writes the embedding.
    pub residual: DeviceBuffer<f32>,
    /// The normalised residual `h`.
    pub normalised: DeviceBuffer<f32>,
    /// Query, key and value projections.
    pub qkv: DeviceBuffer<f32>,
    /// Attention output `a`, one row of `head_dim` per query head.
    pub attention: DeviceBuffer<f32>,
    /// Gate and up projections.
    pub gate_up: DeviceBuffer<f32>,
    /// SwiGLU output `g`.
    pub gated: DeviceBuffer<f32>,
    /// Logits, written by [`Decoder::logits`].
    pub logits: DeviceBuffer<f32>,
    /// Workspace of the attention operator.
    pub workspace: DeviceRegion,
}

impl DecoderActivations {
    /// Allocates the buffers of `shape` on the device of `launcher`.
    ///
    /// # Errors
    /// Allocation errors.
    pub fn alloc<Tr: Transport>(
        launcher: &DecodeLauncher<'_, Tr>,
        shape: &DecoderShape,
    ) -> Result<Self> {
        let dev = launcher.device();
        let embedding_length = shape.embedding_length as usize;
        let feed_forward_length = shape.feed_forward_length as usize;
        // As for the workspaces of the launcher, no dirty line left by an
        // earlier process may be written back over the partial results of a
        // split attention.
        let workspace = dev.alloc(shape.heads.attention_workspace_bytes())?;
        launcher.evict_workspace(workspace)?;
        Ok(Self {
            residual: dev.alloc_array(embedding_length)?,
            normalised: dev.alloc_array(embedding_length)?,
            qkv: dev.alloc_array(shape.qkv_length() as usize)?,
            attention: dev.alloc_array(shape.attention_length() as usize)?,
            gate_up: dev.alloc_array(2 * feed_forward_length)?,
            gated: dev.alloc_array(feed_forward_length)?,
            logits: dev.alloc_array(shape.vocabulary_size as usize)?,
            workspace,
        })
    }
}

/// A model on the device, evaluated one token at a time through a
/// [`DecodeLauncher`].
///
/// The decoder holds no sequence state: the caller supplies the position
/// of each token, and attention reads the cache positions `0 ..= position`.
pub struct Decoder<'a, Tr: Transport> {
    launcher: DecodeLauncher<'a, Tr>,
    shape: DecoderShape,
    weights: DecoderWeights,
    activations: DecoderActivations,
    schedule: DecodeSchedule,
}

impl<'a, Tr: Transport> Decoder<'a, Tr> {
    /// A decoder of the model `shape` whose weights are at `weights`, with
    /// activation buffers allocated on the device of `launcher` and the
    /// attention workspace evicted from its caches once.
    ///
    /// # Errors
    /// As [`DecoderShape::validate`]; [`et_soc1::Error::Limit`] when
    /// `weights` has no layers; allocation errors; launch and transport
    /// errors evicting the attention workspace.
    pub fn new(
        launcher: DecodeLauncher<'a, Tr>,
        shape: DecoderShape,
        weights: DecoderWeights,
    ) -> Result<Self> {
        shape.validate()?;
        if weights.layers.is_empty() {
            return Err(limit("a model without layers".to_owned()));
        }
        let activations = DecoderActivations::alloc(&launcher, &shape)?;
        Ok(Self {
            launcher,
            shape,
            weights,
            activations,
            schedule: DecodeSchedule::default(),
        })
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
        let program = self.program(0, true)?;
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
    /// [`DecodeSchedule::Program`]), built but not run.
    ///
    /// # Errors
    /// As [`layers`](Self::layers) and [`logits`](Self::logits), before
    /// launch; [`et_soc1::Error::Limit`] when the step exceeds
    /// [`crate::abi::PROGRAM_MAX_PHASES`] phases.
    pub fn program(&self, position: u32, logits: bool) -> Result<DecodeProgram<'_, 'a, Tr>> {
        let mut program = self.launcher.program();
        self.issue_step(&mut program, position, logits)?;
        Ok(program)
    }

    /// Runs every layer on the residual stream for the token at `position`,
    /// appending its keys and values to the caches, and then, if `logits`,
    /// the final normalisation and output projection; the operators are
    /// issued as [`schedule`](Self::schedule) gives.
    ///
    /// # Errors
    /// As [`layers`](Self::layers) and [`logits`](Self::logits); with
    /// [`DecodeSchedule::Program`], as
    /// [`DecodeProgram::run`](crate::decode::DecodeProgram::run).
    pub fn step(&self, position: u32, logits: bool) -> Result<()> {
        match self.schedule {
            DecodeSchedule::Launches => {
                let mut queue = &self.launcher;
                self.issue_step(&mut queue, position, logits)
            }
            DecodeSchedule::Program => self.program(position, logits)?.run().map(drop),
        }
    }

    /// Issues the operators of [`step`](Self::step) to `queue`.
    fn issue_step<Q: OperatorQueue>(
        &self,
        queue: &mut Q,
        position: u32,
        logits: bool,
    ) -> Result<()> {
        for index in 0..self.weights.layers.len() {
            self.issue_layer(queue, index, position)?;
        }
        if logits {
            self.issue_logits(queue)?;
        }
        Ok(())
    }

    /// Runs every layer on the residual stream for the token at `position`,
    /// appending its keys and values to the caches.
    ///
    /// # Errors
    /// As the argument builders of [`crate::decode`], in particular when
    /// `position` is not below the cache capacity; launch and transport
    /// errors.
    pub fn layers(&self, position: u32) -> Result<()> {
        self.issue_step(&mut &self.launcher, position, false)
    }

    /// Runs layer `index` on the residual stream for the token at
    /// `position`.
    ///
    /// # Errors
    /// [`et_soc1::Error::Limit`] when `index` is out of range; as
    /// [`layers`](Self::layers).
    pub fn layer(&self, index: usize, position: u32) -> Result<()> {
        self.issue_layer(&mut &self.launcher, index, position)
    }

    /// Issues the operators of layer `index` to `queue`.
    fn issue_layer<Q: OperatorQueue>(
        &self,
        queue: &mut Q,
        index: usize,
        position: u32,
    ) -> Result<()> {
        let layer = self.weights.layers.get(index).ok_or_else(|| {
            limit(format!(
                "layer {index} of a model of {} layers",
                self.weights.layers.len()
            ))
        })?;
        let shape = &self.shape;
        let activations = &self.activations;
        let residual = activations.residual.addr();
        let normalised = activations.normalised.addr();
        let qkv = activations.qkv.addr();
        let attention = activations.attention.addr();
        let gate_up = activations.gate_up.addr();
        let gated = activations.gated.addr();

        queue.rms_norm(
            residual,
            layer.attention_norm,
            normalised,
            shape.embedding_length,
            1,
            shape.rms_norm_epsilon,
        )?;
        let heads = &shape.heads;
        for product in qkv_products(layer, heads, shape.embedding_length) {
            let offset = u64::from(product.first_row) * 4;
            queue.matvec(
                product.weights,
                normalised,
                layer.qkv_bias.map(|bias| bias + offset),
                qkv + offset,
                product.rows,
                shape.embedding_length,
            )?;
        }
        if let Some(query_norm) = layer.query_norm {
            queue.rms_norm(
                qkv,
                query_norm,
                qkv,
                heads.head_dim,
                heads.query_heads,
                shape.rms_norm_epsilon,
            )?;
        }
        if let Some(key_norm) = layer.key_norm {
            let keys = qkv + heads.query_elements() * 4;
            queue.rms_norm(
                keys,
                key_norm,
                keys,
                heads.head_dim,
                heads.kv_heads,
                shape.rms_norm_epsilon,
            )?;
        }
        queue.rope_append(
            &shape.heads,
            shape.rope_style,
            shape.rotated_dimensions,
            &RopeAppendBuffers {
                qkv,
                rope_table: self.weights.rope_table,
                key_cache: layer.key_cache,
                value_cache: layer.value_cache,
            },
            position,
        )?;
        queue.attention(
            &shape.heads,
            position + 1,
            shape.attention_scale,
            &DecodeAttentionBuffers {
                query: qkv,
                key_cache: layer.key_cache,
                value_cache: layer.value_cache,
                output: attention,
                workspace: activations.workspace,
            },
        )?;
        queue.matvec(
            layer.attention_output,
            attention,
            Some(residual),
            residual,
            shape.embedding_length,
            shape.attention_length(),
        )?;
        queue.rms_norm(
            residual,
            layer.feed_forward_norm,
            normalised,
            shape.embedding_length,
            1,
            shape.rms_norm_epsilon,
        )?;
        queue.matvec(
            layer.gate_up,
            normalised,
            None,
            gate_up,
            2 * shape.feed_forward_length,
            shape.embedding_length,
        )?;
        queue.swiglu(gate_up, gated, shape.feed_forward_length)?;
        queue.matvec(
            layer.down,
            gated,
            Some(residual),
            residual,
            shape.embedding_length,
            shape.feed_forward_length,
        )?;
        Ok(())
    }

    /// Applies the final normalisation and the output projection to the
    /// residual stream, writing [`DecoderActivations::logits`].
    ///
    /// # Errors
    /// As the argument builders of [`crate::decode`]; launch and transport
    /// errors.
    pub fn logits(&self) -> Result<()> {
        self.issue_logits(&mut &self.launcher)
    }

    /// Issues the operators of [`logits`](Self::logits) to `queue`.
    fn issue_logits<Q: OperatorQueue>(&self, queue: &mut Q) -> Result<()> {
        let shape = &self.shape;
        let activations = &self.activations;
        queue.rms_norm(
            activations.residual.addr(),
            self.weights.output_norm,
            activations.normalised.addr(),
            shape.embedding_length,
            1,
            shape.rms_norm_epsilon,
        )?;
        queue.matvec(
            self.weights.output,
            activations.normalised.addr(),
            None,
            activations.logits.addr(),
            shape.vocabulary_size,
            shape.embedding_length,
        )?;
        Ok(())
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

/// One matrix-vector product of the QKV projection of a layer: `rows`
/// rows of the concatenated Q, K and V outputs from `first_row`, whose
/// packed weights begin at `weights`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QkvProduct {
    /// Packed weights of the rows.
    pub weights: DeviceMatrix,
    /// First row within the concatenated Q, K and V outputs.
    pub first_row: u32,
    /// Number of rows.
    pub rows: u32,
}

/// The products by which [`Decoder`] computes the QKV projection of
/// `layer` for heads `heads` and `cols` input columns: one for each maximal
/// run of [`DecoderLayer::query`], [`key`](DecoderLayer::key) and
/// [`value`](DecoderLayer::value) in which every matrix has the format of
/// its predecessor and begins at the address at which the packed rows of
/// its predecessor end ([`MatrixFormat::matrix_bytes`]). The products are
/// in row order and cover the [`HeadShape::qkv_elements`] rows once.
///
/// [`MatrixFormat::matrix_bytes`]: crate::decode::MatrixFormat::matrix_bytes
pub fn qkv_products(layer: &DecoderLayer, heads: &HeadShape, cols: u32) -> Vec<QkvProduct> {
    let query_rows = heads.query_elements() as u32;
    let kv_rows = heads.kv_elements() as u32;
    let matrices = [
        (layer.query, query_rows),
        (layer.key, kv_rows),
        (layer.value, kv_rows),
    ];
    let mut products: Vec<QkvProduct> = Vec::with_capacity(matrices.len());
    let mut first_row = 0;
    for (weights, rows) in matrices {
        match products.last_mut() {
            Some(run)
                if weights
                    == run
                        .weights
                        .offset(run.weights.format.matrix_bytes(run.rows, cols)) =>
            {
                run.rows += rows;
            }
            _ => products.push(QkvProduct {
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
    use crate::decode::{KvCacheFormat, MatrixFormat};
    use et_soc1::Error;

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
        let heads = qwen2_shape().heads;
        let cols = 1536;
        let (query_rows, kv_rows) = (896, 128);
        let query_bytes = |format: MatrixFormat| format.matrix_bytes(query_rows, cols);
        let kv_bytes = |format: MatrixFormat| format.matrix_bytes(kv_rows, cols);
        let layer = |query: DeviceMatrix, key: DeviceMatrix, value: DeviceMatrix| DecoderLayer {
            attention_norm: 0,
            query,
            key,
            value,
            qkv_bias: None,
            query_norm: None,
            key_norm: None,
            attention_output: query,
            feed_forward_norm: 0,
            gate_up: query,
            down: query,
            key_cache: 0,
            value_cache: 0,
        };
        let product = |weights, first_row, rows| QkvProduct {
            weights,
            first_row,
            rows,
        };

        // One packed concatenation: one product.
        let query = DeviceMatrix::q8_0(0x1000);
        let key = query.offset(query_bytes(MatrixFormat::Q8_0));
        let value = key.offset(kv_bytes(MatrixFormat::Q8_0));
        assert_eq!(
            qkv_products(&layer(query, key, value), &heads, cols),
            [product(query, 0, 1152)]
        );

        // The value matrix in another format: two products.
        let query = DeviceMatrix::q4_k(0x1000);
        let key = query.offset(query_bytes(MatrixFormat::Q4_K));
        let value = DeviceMatrix::q6_k(0x10_0000);
        assert_eq!(
            qkv_products(&layer(query, key, value), &heads, cols),
            [product(query, 0, 1024), product(value, 1024, 128)]
        );

        // Adjacent addresses but differing formats, and one format at
        // separate addresses: three products.
        let key = DeviceMatrix::q6_k(query.address + query_bytes(MatrixFormat::Q4_K));
        let value = DeviceMatrix::q4_k(key.address + kv_bytes(MatrixFormat::Q6_K) + 64);
        assert_eq!(
            qkv_products(&layer(query, key, value), &heads, cols),
            [
                product(query, 0, 896),
                product(key, 896, 128),
                product(value, 1024, 128)
            ]
        );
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
}
