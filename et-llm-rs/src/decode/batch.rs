//! Operators over the vectors of a batch of tokens in one phase.
//!
//! Each operator of [`BatchOperator`] gives, for every token of the batch, the
//! results that the operator of the same name of [`DecodeLauncher`] gives for
//! that token alone, bit for bit, since the kernels perform the same operations
//! in the same order. The exception is the RMS normalisation, whose cooperative
//! form for a single vector ([`DecodeLauncher::cooperative_rms_norm`]) adds the
//! squares in another order than the form that a batch takes.
//!
//! One phase for all the tokens has one device-wide barrier in place of one for
//! each token, and divides the work of all the tokens between the workers, which
//! matters for operators of fewer lines than the device has workers.

use super::*;

/// An operator over the vectors of a batch of tokens, launched by
/// [`DecodeLauncher::batch`] or appended to a program by
/// [`DecodeProgram::batch`]. Further operators may be added in minor releases.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum BatchOperator {
    /// [`DECODE_OPERATOR_RMS_NORM`]; see [`rms_norm_vectors_args`].
    RmsNorm {
        /// The `vectors` consecutive vectors of each token.
        input: TokenVectors,
        /// The weight, one vector for all.
        weight: u64,
        /// The normalised vectors; may equal `input`.
        output: TokenVectors,
        /// Elements of each vector.
        length: u32,
        /// Vectors of each token.
        vectors: u32,
        /// Added to the mean square.
        epsilon: f32,
    },
    /// [`DECODE_OPERATOR_ROPE_APPEND`] for the tokens at consecutive positions
    /// from `position`; see [`rope_append_args`].
    RopeAppend {
        /// Dimensions of the heads and of the caches.
        shape: HeadShape,
        /// Pairing of the rotated dimensions.
        style: RopeStyle,
        /// Dimensions of each head that are rotated.
        rotated_dimensions: u32,
        /// The buffers, `qkv` being the projections of the first token.
        buffers: RopeAppendBuffers,
        /// Bytes from the projections of one token to those of the next.
        qkv_stride_bytes: u32,
        /// Position of the first token.
        position: u32,
    },
    /// [`DECODE_OPERATOR_ROUTE`]; see [`route_args`].
    Route {
        /// The mixture.
        shape: RouterShape,
        /// The logits of each token.
        logits: TokenVectors,
        /// The routing records, [`ROUTING_BYTES`] bytes for each token in turn.
        routing: u64,
    },
    /// [`DECODE_OPERATOR_SCALED_SWIGLU`]; see [`scaled_swiglu_args`].
    ScaledSwiglu {
        /// The projections of each token.
        gate_up: TokenVectors,
        /// The output of each token.
        output: TokenVectors,
        /// The scales of each token, 4-byte aligned, at a stride of whole
        /// lines.
        scales: TokenVectors,
        /// Elements of each output vector.
        length: u32,
        /// Output vectors of each token.
        vectors: u32,
    },
    /// [`DECODE_OPERATOR_STREAM_NORM`]; see [`stream_norm_args`].
    StreamNorm {
        /// The buffers. The streams of the residual and of the output are
        /// consecutive over the tokens; the vector and the logits of the
        /// addend are those of the first token.
        buffers: StreamNormBuffers,
        /// Bytes from the addend of one token to that of the next; ignored
        /// without an addend.
        addend_stride_bytes: u32,
        /// Bytes from the logits of one token to those of the next; ignored
        /// without an addend.
        logits_stride_bytes: u32,
        /// Elements of each stream.
        length: u32,
        /// Streams of each token.
        n_streams: u32,
        /// Added to the mean square.
        epsilon: f32,
    },
    /// [`DECODE_OPERATOR_SCALED_SILU`]; see [`scaled_silu_args`].
    ScaledSilu {
        /// The input of each token.
        input: TokenVectors,
        /// The output of each token; may equal `input`.
        output: TokenVectors,
        /// Elements of each vector.
        length: u32,
        /// Factor of the output.
        scale: f32,
    },
    /// [`DECODE_OPERATOR_STREAM_SUM`]; see [`stream_sum_args`]. The streams,
    /// the gates and the output are each consecutive over the tokens.
    StreamSum {
        /// The streams.
        streams: u64,
        /// The gates.
        gates: u64,
        /// The gated sums.
        output: u64,
        /// Elements of each stream.
        length: u32,
        /// Streams of each token.
        n_streams: u32,
        /// Factor of the sums.
        scale: f32,
    },
    /// [`DECODE_OPERATOR_SHORT_CONVOLUTION`] for the tokens at consecutive
    /// positions from `position`, whose rows of the ring have all been written;
    /// see [`short_convolution_args`].
    ShortConvolution {
        /// Dimensions of the convolution. The ring has at least `tokens - 1`
        /// rows more than the kernel, so that no token of the batch overwrites
        /// the history of another.
        shape: ConvolutionShape,
        /// The ring of projections.
        projections: u64,
        /// The weights.
        weights: u64,
        /// The output, `channels` f32 for each token in turn.
        output: u64,
        /// Position of the first token.
        position: u32,
    },
    /// [`DECODE_OPERATOR_DELTA_RULE`] for the tokens at consecutive positions
    /// from `position`, with the prefetch lead of the launcher; see
    /// [`delta_rule_args`].
    DeltaRule {
        /// Dimensions of the heads.
        shape: DeltaRuleShape,
        /// Added under the square roots of the norms.
        epsilon: f32,
        /// The buffers. `qkv` and `output` are consecutive over the tokens;
        /// `alpha` and `beta` are those of the first token.
        buffers: DeltaRuleBuffers,
        /// Bytes from the decay inputs of one token to those of the next, and
        /// likewise between the update-rate inputs.
        gate_stride_bytes: u32,
        /// Position of the first token.
        position: u32,
        /// The deferral of the updates of the state, by which the tokens are
        /// provisional; `None` to update it by every token. With updates to
        /// settle, the batch may have no tokens, and then settles those alone.
        deferral: Option<DeltaRuleDeferral>,
    },
    /// [`DECODE_OPERATOR_GATE`]; see [`gate_args`].
    Gate {
        /// The activation of the gates.
        activation: GateActivation,
        /// The normalisation of the values, if any.
        norm: Option<GateNorm>,
        /// The values of each token.
        value: TokenVectors,
        /// The gates of each token before the activation.
        gate: TokenVectors,
        /// The output of each token; may equal either input.
        output: TokenVectors,
        /// Elements of each vector.
        length: u32,
        /// Vectors of each token.
        vectors: u32,
    },
}

/// The arguments of a [`BatchOperator`].
#[derive(Clone, Copy)]
pub(crate) enum BatchArgs {
    RmsNorm(RmsNormArgs),
    RopeAppend(RopeAppendArgs),
    Route(RouteArgs),
    ScaledSwiglu(ScaledSwigluArgs),
    StreamNorm(StreamNormArgs),
    ScaledSilu(ScaledSiluArgs),
    StreamSum(StreamSumArgs),
    ShortConvolution(ShortConvolutionArgs),
    DeltaRule(DeltaRuleArgs),
    Gate(GateArgs),
}

impl BatchArgs {
    /// The bytes of the arguments.
    pub(super) fn as_bytes(&self) -> &[u8] {
        match self {
            BatchArgs::RmsNorm(args) => args.as_bytes(),
            BatchArgs::RopeAppend(args) => args.as_bytes(),
            BatchArgs::Route(args) => args.as_bytes(),
            BatchArgs::ScaledSwiglu(args) => args.as_bytes(),
            BatchArgs::StreamNorm(args) => args.as_bytes(),
            BatchArgs::ScaledSilu(args) => args.as_bytes(),
            BatchArgs::StreamSum(args) => args.as_bytes(),
            BatchArgs::ShortConvolution(args) => args.as_bytes(),
            BatchArgs::DeltaRule(args) => args.as_bytes(),
            BatchArgs::Gate(args) => args.as_bytes(),
        }
    }
}

/// Bytes of `elements` f32 for each of `tokens` tokens in turn; `u64::MAX`,
/// which [`Extent::check`] rejects, if the count overflows.
fn packed_bytes(elements: u64, tokens: u32) -> u64 {
    elements.saturating_mul(4).saturating_mul(u64::from(tokens))
}

/// Checks that the last of `tokens` positions from `position` is a `u32`.
fn check_positions(position: u32, tokens: u32) -> Result<()> {
    match position.checked_add(tokens - 1) {
        Some(_) => Ok(()),
        None => Err(limit(format!(
            "{tokens} positions from {position} exceed u32"
        ))),
    }
}

/// Checks the counts of `deferral` for `tokens` tokens from `position`.
fn check_deferral(deferral: &DeltaRuleDeferral, position: u32, tokens: u32) -> Result<()> {
    let DeltaRuleDeferral {
        record_rows,
        pending,
        settled,
        ..
    } = *deferral;
    if settled > pending || pending > position {
        return Err(limit(format!(
            "of the {pending} pending updates before position {position}, {settled} cannot be \
             settled"
        )));
    }
    if u64::from(record_rows) < u64::from(pending) + u64::from(tokens) {
        return Err(limit(format!(
            "{record_rows} records are fewer than {pending} pending updates and {tokens} tokens"
        )));
    }
    Ok(())
}

/// The lines from the first to the last of `tokens` groups of `elements` f32,
/// which need only be 4-byte aligned.
fn strided_lines(
    name: &'static str,
    vectors: TokenVectors,
    elements: u32,
    tokens: u32,
) -> Result<Extent> {
    let stride = u64::from(vectors.stride_bytes);
    if !stride.is_multiple_of(CACHE_LINE as u64) {
        return Err(limit(format!(
            "{name} stride of {stride} bytes is not a multiple of {CACHE_LINE} bytes"
        )));
    }
    let first = Extent::lines_of(name, vectors.address, elements)?;
    let bytes = first.bytes.saturating_add(u64::from(tokens - 1) * stride);
    Extent::new(name, first.address, bytes).check()
}

impl BatchOperator {
    /// The operator that evaluates the batch.
    pub const fn operator(&self) -> DecodeOperator {
        match self {
            BatchOperator::RmsNorm { .. } => DecodeOperator::RmsNorm,
            BatchOperator::RopeAppend { .. } => DecodeOperator::RopeAppend,
            BatchOperator::Route { .. } => DecodeOperator::Route,
            BatchOperator::ScaledSwiglu { .. } => DecodeOperator::ScaledSwiglu,
            BatchOperator::StreamNorm { .. } => DecodeOperator::StreamNorm,
            BatchOperator::ScaledSilu { .. } => DecodeOperator::ScaledSilu,
            BatchOperator::StreamSum { .. } => DecodeOperator::StreamSum,
            BatchOperator::ShortConvolution { .. } => DecodeOperator::ShortConvolution,
            BatchOperator::DeltaRule { .. } => DecodeOperator::DeltaRule,
            BatchOperator::Gate { .. } => DecodeOperator::Gate,
        }
    }

    /// The arguments for `tokens` tokens on `n_shires` shires, without
    /// prefetch, `workspace` holding the partial sums of
    /// [`StreamNorm`](Self::StreamNorm). The arguments of one token check the
    /// dimensions; the extents of all the tokens are then checked in place of
    /// those of one.
    ///
    /// # Errors
    /// [`Error::Limit`] when `tokens` is outside
    /// `1..=`[`MATMUL_MAX_TOKENS`] (or `0` for deferred updates that are to be
    /// settled), a dimension or the first token is invalid
    /// for the operator of one token, a stride is not of whole lines or is less
    /// than the vectors of a token, a buffer of the batch overflows or overlaps
    /// another as the operator does not admit, or the positions of the batch
    /// exceed the context or the ring.
    pub(crate) fn args(
        &self,
        n_shires: u32,
        workspace: DeviceRegion,
        tokens: u32,
    ) -> Result<BatchArgs> {
        let settles = matches!(
            self,
            BatchOperator::DeltaRule {
                deferral: Some(DeltaRuleDeferral { settled: 1.., .. }),
                ..
            }
        );
        if (tokens == 0 && !settles) || tokens > MATMUL_MAX_TOKENS {
            return Err(limit(format!(
                "tokens ({tokens}) must be from 1 to {MATMUL_MAX_TOKENS}"
            )));
        }
        match *self {
            BatchOperator::RmsNorm {
                input,
                weight,
                output,
                length,
                vectors,
                epsilon,
            } => {
                let args = rms_norm_vectors_args(
                    n_shires,
                    input.address,
                    weight,
                    output.address,
                    length,
                    vectors,
                    epsilon,
                )?;
                let elements = u64::from(length) * u64::from(vectors);
                let output_extent = output.extent("output", tokens, elements)?;
                output_extent.check_same_or_disjoint(input.extent("input", tokens, elements)?)?;
                output_extent.check_disjoint(Extent::new(
                    "weight",
                    weight,
                    u64::from(length) * 4,
                ))?;
                Ok(BatchArgs::RmsNorm(RmsNormArgs {
                    tokens,
                    input_stride_bytes: input.stride_bytes,
                    output_stride_bytes: output.stride_bytes,
                    ..args
                }))
            }
            BatchOperator::RopeAppend {
                shape,
                style,
                rotated_dimensions,
                buffers,
                qkv_stride_bytes,
                position,
            } => {
                let args = rope_append_args(
                    n_shires,
                    &shape,
                    style,
                    rotated_dimensions,
                    &buffers,
                    position,
                )?;
                if tokens > shape.context - position {
                    return Err(limit(format!(
                        "{tokens} positions from {position} exceed the context ({})",
                        shape.context
                    )));
                }
                let qkv = TokenVectors {
                    address: buffers.qkv,
                    stride_bytes: qkv_stride_bytes,
                }
                .extent("qkv", tokens, shape.qkv_elements())?;
                let table_bytes = u64::from(shape.context) * u64::from(rotated_dimensions) * 4;
                for (name, address, bytes) in [
                    ("rope_table", buffers.rope_table.addr, table_bytes),
                    ("key_cache", buffers.key_cache, shape.cache_bytes()),
                    ("value_cache", buffers.value_cache, shape.cache_bytes()),
                ] {
                    qkv.check_disjoint(Extent::new(name, address, bytes))?;
                }
                Ok(BatchArgs::RopeAppend(RopeAppendArgs {
                    tokens,
                    qkv_stride_bytes,
                    ..args
                }))
            }
            BatchOperator::Route {
                shape,
                logits,
                routing,
            } => {
                let args = route_args(n_shires, &shape, logits.address, routing)?;
                let logits_extent = logits.extent("logits", tokens, u64::from(shape.logits()))?;
                Extent::new("routing", routing, u64::from(tokens) * ROUTING_BYTES)
                    .check()?
                    .check_disjoint(logits_extent)?;
                Ok(BatchArgs::Route(RouteArgs {
                    tokens,
                    logits_stride_bytes: logits.stride_bytes,
                    ..args
                }))
            }
            BatchOperator::ScaledSwiglu {
                gate_up,
                output,
                scales,
                length,
                vectors,
            } => {
                let args = scaled_swiglu_args(
                    n_shires,
                    gate_up.address,
                    output.address,
                    scales.address,
                    length,
                    vectors,
                )?;
                let elements = u64::from(length) * u64::from(vectors);
                let read = [
                    gate_up.extent("gate_up", tokens, 2 * elements)?,
                    strided_lines("scales", scales, vectors, tokens)?,
                ];
                check_written_disjoint(&[output.extent("output", tokens, elements)?], &read)?;
                Ok(BatchArgs::ScaledSwiglu(ScaledSwigluArgs {
                    tokens,
                    gate_up_stride_bytes: gate_up.stride_bytes,
                    output_stride_bytes: output.stride_bytes,
                    scales_stride_bytes: scales.stride_bytes,
                    ..args
                }))
            }
            BatchOperator::StreamNorm {
                buffers,
                addend_stride_bytes,
                logits_stride_bytes,
                length,
                n_streams,
                epsilon,
            } => {
                let args =
                    stream_norm_args(n_shires, &buffers, workspace, length, n_streams, epsilon)?;
                let elements = u64::from(length) * u64::from(n_streams);
                let bytes = packed_bytes(elements, tokens);
                let written = [
                    Extent::new("residual", buffers.residual, bytes).check()?,
                    Extent::new("output", buffers.output, bytes).check()?,
                    check_sum_workspace(n_shires, workspace)?,
                ];
                let mut read = vec![Extent::new("weight", buffers.weight, elements * 4)];
                if let Some(addend) = &buffers.addend {
                    let vectors = TokenVectors {
                        address: addend.vector,
                        stride_bytes: addend_stride_bytes,
                    };
                    let logits = TokenVectors {
                        address: addend.logits,
                        stride_bytes: logits_stride_bytes,
                    };
                    read.push(vectors.extent("addend", tokens, u64::from(length))?);
                    read.push(strided_lines("addend logits", logits, n_streams, tokens)?);
                }
                check_written_disjoint(&written, &read)?;
                let with_addend = |stride| if buffers.addend.is_some() { stride } else { 0 };
                Ok(BatchArgs::StreamNorm(StreamNormArgs {
                    tokens,
                    addend_stride_bytes: with_addend(addend_stride_bytes),
                    logits_stride_bytes: with_addend(logits_stride_bytes),
                    ..args
                }))
            }
            BatchOperator::ScaledSilu {
                input,
                output,
                length,
                scale,
            } => {
                let args =
                    scaled_silu_args(n_shires, input.address, output.address, length, scale)?;
                let elements = u64::from(length);
                output
                    .extent("output", tokens, elements)?
                    .check_same_or_disjoint(input.extent("input", tokens, elements)?)?;
                Ok(BatchArgs::ScaledSilu(ScaledSiluArgs {
                    tokens,
                    input_stride_bytes: input.stride_bytes,
                    output_stride_bytes: output.stride_bytes,
                    ..args
                }))
            }
            BatchOperator::StreamSum {
                streams,
                gates,
                output,
                length,
                n_streams,
                scale,
            } => {
                let args =
                    stream_sum_args(n_shires, streams, gates, output, length, n_streams, scale)?;
                let bytes = packed_bytes(u64::from(length) * u64::from(n_streams), tokens);
                let read = [
                    Extent::new("streams", streams, bytes).check()?,
                    Extent::new("gates", gates, bytes).check()?,
                ];
                let output_bytes = packed_bytes(u64::from(length), tokens);
                let written = Extent::new("output", output, output_bytes).check()?;
                check_written_disjoint(&[written], &read)?;
                Ok(BatchArgs::StreamSum(StreamSumArgs { tokens, ..args }))
            }
            BatchOperator::ShortConvolution {
                shape,
                projections,
                weights,
                output,
                position,
            } => {
                let args = short_convolution_args(
                    n_shires,
                    &shape,
                    projections,
                    weights,
                    output,
                    position,
                )?;
                check_positions(position, tokens)?;
                if shape.ring_rows - shape.kernel_length < tokens - 1 {
                    return Err(limit(format!(
                        "a ring of {} rows is too short for {tokens} tokens and a kernel of {}",
                        shape.ring_rows, shape.kernel_length
                    )));
                }
                let output_bytes = packed_bytes(u64::from(shape.channels), tokens);
                let written = Extent::new("output", output, output_bytes).check()?;
                let read = [
                    Extent::new("projections", projections, shape.ring_elements() * 4),
                    Extent::new("weights", weights, shape.weight_elements() * 4),
                ];
                check_written_disjoint(&[written], &read)?;
                Ok(BatchArgs::ShortConvolution(ShortConvolutionArgs {
                    tokens,
                    ..args
                }))
            }
            BatchOperator::DeltaRule {
                shape,
                epsilon,
                buffers,
                gate_stride_bytes,
                position,
                deferral,
            } => {
                let args = delta_rule_args(n_shires, &shape, epsilon, &buffers, position)?;
                let evaluated = tokens.max(1);
                check_positions(position, evaluated)?;
                let gate_inputs = |name, address| {
                    TokenVectors {
                        address,
                        stride_bytes: gate_stride_bytes,
                    }
                    .extent(name, evaluated, u64::from(shape.value_heads))
                };
                let head_bytes = u64::from(shape.value_heads) * 4;
                let qkv_bytes = packed_bytes(shape.qkv_elements(), evaluated);
                let output_bytes = packed_bytes(shape.output_elements(), evaluated);
                let read = [
                    Extent::new("qkv", buffers.qkv, qkv_bytes).check()?,
                    gate_inputs("alpha", buffers.alpha)?,
                    gate_inputs("beta", buffers.beta)?,
                    Extent::new("decay_rate", buffers.decay_rate, head_bytes),
                    Extent::new("decay_offset", buffers.decay_offset, head_bytes),
                ];
                let output = Extent::new("output", buffers.output, output_bytes).check()?;
                let state = Extent::new("state", buffers.state, shape.state_bytes());
                let args = DeltaRuleArgs {
                    tokens,
                    gate_stride_bytes,
                    ..args
                };
                let Some(deferral) = deferral else {
                    check_written_disjoint(&[output, state], &read)?;
                    return Ok(BatchArgs::DeltaRule(args));
                };
                check_deferral(&deferral, position, tokens)?;
                let record_bytes = shape
                    .record_bytes()
                    .saturating_mul(u64::from(deferral.record_rows));
                let workspace_bytes = shape.workspace_bytes(n_shires);
                let written = [
                    output,
                    state,
                    Extent::new("records", deferral.records, record_bytes).check()?,
                    Extent::new("workspace", deferral.workspace, workspace_bytes).check()?,
                ];
                check_written_disjoint(&written, &read)?;
                Ok(BatchArgs::DeltaRule(DeltaRuleArgs {
                    record_rows: deferral.record_rows,
                    records: deferral.records,
                    workspace: deferral.workspace,
                    pending: deferral.pending,
                    settled: deferral.settled,
                    ..args
                }))
            }
            BatchOperator::Gate {
                activation,
                norm,
                value,
                gate,
                output,
                length,
                vectors,
            } => {
                let buffers = GateBuffers {
                    value: value.address,
                    gate: gate.address,
                    output: output.address,
                };
                let args = gate_args(n_shires, activation, norm, &buffers, length, vectors)?;
                let elements = u64::from(length) * u64::from(vectors);
                let output_extent = output.extent("output", tokens, elements)?;
                output_extent.check_same_or_disjoint(value.extent("value", tokens, elements)?)?;
                output_extent.check_same_or_disjoint(gate.extent("gate", tokens, elements)?)?;
                if let Some(GateNorm { weight, .. }) = norm {
                    let weight = Extent::new("weight", weight, u64::from(length) * 4);
                    output_extent.check_disjoint(weight)?;
                }
                Ok(BatchArgs::Gate(GateArgs {
                    tokens,
                    value_stride_bytes: value.stride_bytes,
                    gate_stride_bytes: gate.stride_bytes,
                    output_stride_bytes: output.stride_bytes,
                    ..args
                }))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::ROUTING_SCALES_OFFSET;

    const N_SHIRES: u32 = 32;
    const BASE: u64 = 0x0080_0000_0000;

    /// The address of buffer `index`, 16 MB from the next.
    const fn buffer(index: u64) -> u64 {
        BASE + index * 0x100_0000
    }

    const fn vectors(index: u64, stride_bytes: u32) -> TokenVectors {
        TokenVectors {
            address: buffer(index),
            stride_bytes,
        }
    }

    fn args(operator: BatchOperator, tokens: u32) -> Result<BatchArgs> {
        let workspace = DeviceRegion {
            addr: buffer(100),
            size: rms_norm_workspace_bytes(N_SHIRES),
        };
        operator.args(N_SHIRES, workspace, tokens)
    }

    #[track_caller]
    fn assert_accepted(operator: BatchOperator, tokens: u32) {
        if let Err(error) = args(operator, tokens) {
            panic!("{tokens} tokens of {operator:?}: {error:?}");
        }
    }

    #[track_caller]
    fn assert_rejected(operator: BatchOperator, tokens: u32) {
        let outcome = args(operator, tokens);
        assert!(
            matches!(outcome, Err(Error::Limit(_))),
            "{tokens} tokens of {operator:?} must be rejected"
        );
    }

    fn rms_norm(input: TokenVectors, output: TokenVectors) -> BatchOperator {
        BatchOperator::RmsNorm {
            input,
            weight: buffer(1),
            output,
            length: 64,
            vectors: 2,
            epsilon: 1e-6,
        }
    }

    fn head_shape() -> HeadShape {
        HeadShape {
            query_heads: 4,
            kv_heads: 2,
            head_dim: 64,
            context: 64,
            cache_format: KvCacheFormat::F16,
        }
    }

    fn rope_append(qkv: u64, qkv_stride_bytes: u32, position: u32) -> BatchOperator {
        BatchOperator::RopeAppend {
            shape: head_shape(),
            style: RopeStyle::Interleaved,
            rotated_dimensions: 64,
            buffers: RopeAppendBuffers {
                qkv,
                rope_table: DeviceRegion {
                    addr: buffer(1),
                    size: 64 * 64 * 4,
                },
                key_cache: buffer(2),
                value_cache: buffer(3),
            },
            qkv_stride_bytes,
            position,
        }
    }

    fn stream_norm(addend: Option<StreamAddend>, strides: (u32, u32)) -> BatchOperator {
        BatchOperator::StreamNorm {
            buffers: StreamNormBuffers {
                residual: buffer(0),
                weight: buffer(1),
                output: buffer(2),
                addend,
            },
            addend_stride_bytes: strides.0,
            logits_stride_bytes: strides.1,
            length: 64,
            n_streams: 4,
            epsilon: 1e-6,
        }
    }

    fn short_convolution(ring_rows: u32, output: u64, position: u32) -> BatchOperator {
        BatchOperator::ShortConvolution {
            shape: ConvolutionShape {
                channels: 32,
                stride: 48,
                kernel_length: 4,
                ring_rows,
            },
            projections: buffer(0),
            weights: buffer(1),
            output,
            position,
        }
    }

    fn delta_rule(gate_stride_bytes: u32, output: u64, position: u32) -> BatchOperator {
        delta_rule_with(gate_stride_bytes, output, position, None)
    }

    fn delta_rule_with(
        gate_stride_bytes: u32,
        output: u64,
        position: u32,
        deferral: Option<DeltaRuleDeferral>,
    ) -> BatchOperator {
        BatchOperator::DeltaRule {
            shape: DeltaRuleShape {
                key_heads: 16,
                value_heads: 32,
                head_length: 128,
            },
            epsilon: 1e-6,
            buffers: DeltaRuleBuffers {
                qkv: buffer(0),
                alpha: buffer(1),
                beta: buffer(2),
                decay_rate: buffer(3),
                decay_offset: buffer(4),
                state: buffer(5),
                output,
            },
            gate_stride_bytes,
            position,
            deferral,
        }
    }

    #[test]
    fn token_counts_are_bounded() {
        let operator = rms_norm(vectors(0, 512), vectors(2, 512));
        assert_rejected(operator, 0);
        assert_accepted(operator, 1);
        assert_accepted(operator, MATMUL_MAX_TOKENS);
        assert_rejected(operator, MATMUL_MAX_TOKENS + 1);
    }

    #[test]
    fn strides_separate_the_vectors_of_the_tokens() {
        // Two vectors of 64 f32 for each token: 512 bytes.
        for (stride, is_accepted) in [(512, true), (576, true), (448, false), (520, false)] {
            for operator in [
                rms_norm(vectors(0, stride), vectors(2, 512)),
                rms_norm(vectors(0, 512), vectors(2, stride)),
            ] {
                if is_accepted {
                    assert_accepted(operator, 3);
                } else {
                    assert_rejected(operator, 3);
                }
            }
        }
        let operator = rms_norm(vectors(0, 576), vectors(2, 640));
        let Ok(BatchArgs::RmsNorm(args)) = args(operator, 3) else {
            panic!("the arguments of a normalisation");
        };
        assert_eq!(
            (
                args.tokens,
                args.input_stride_bytes,
                args.output_stride_bytes,
                args.workspace
            ),
            (3, 576, 640, 0)
        );
    }

    #[test]
    fn outputs_overlap_no_input_of_any_token() {
        // In place at one stride; at another the vectors of different tokens
        // would coincide.
        assert_accepted(rms_norm(vectors(0, 512), vectors(0, 512)), 4);
        assert_rejected(rms_norm(vectors(0, 512), vectors(0, 576)), 4);
        // The output begins after the first two input vectors.
        let output = vectors(0, 512).offset(1024);
        assert_accepted(rms_norm(vectors(0, 512), output), 2);
        assert_rejected(rms_norm(vectors(0, 512), output), 3);
        // The weight follows two output vectors.
        let before_weight = TokenVectors {
            address: buffer(1) - 1024,
            stride_bytes: 512,
        };
        assert_accepted(rms_norm(vectors(0, 512), before_weight), 2);
        assert_rejected(rms_norm(vectors(0, 512), before_weight), 3);

        let silu = |output| BatchOperator::ScaledSilu {
            input: vectors(0, 256),
            output,
            length: 64,
            scale: 1.0,
        };
        assert_accepted(silu(vectors(0, 256)), 4);
        assert_accepted(silu(vectors(0, 256).offset(512)), 2);
        assert_rejected(silu(vectors(0, 256).offset(512)), 3);

        let gate = |output| BatchOperator::Gate {
            activation: GateActivation::Silu,
            norm: Some(GateNorm {
                weight: buffer(1),
                epsilon: 1e-6,
            }),
            value: vectors(0, 256),
            gate: vectors(2, 256),
            output,
            length: 64,
            vectors: 1,
        };
        assert_accepted(gate(vectors(2, 256)), 4);
        assert_accepted(gate(vectors(2, 256).offset(512)), 2);
        assert_rejected(gate(vectors(2, 256).offset(512)), 3);
        assert_rejected(
            gate(TokenVectors {
                address: buffer(1) - 512,
                stride_bytes: 256,
            }),
            3,
        );

        let stream_sum = |output| BatchOperator::StreamSum {
            streams: buffer(0),
            gates: buffer(1),
            output,
            length: 64,
            n_streams: 4,
            scale: 1.0,
        };
        assert_accepted(stream_sum(buffer(1) - 512), 2);
        assert_rejected(stream_sum(buffer(1) - 512), 3);
    }

    #[test]
    fn rotated_positions_are_within_the_context() {
        // Four query heads and two of keys and of values, of 64 f32.
        let stride = 8 * 64 * 4;
        assert_accepted(rope_append(buffer(0), stride, 60), 4);
        assert_rejected(rope_append(buffer(0), stride, 61), 4);
        assert_rejected(rope_append(buffer(0), stride - 64, 0), 2);
        let before_table = buffer(1) - 2 * u64::from(stride);
        assert_accepted(rope_append(before_table, stride, 0), 2);
        assert_rejected(rope_append(before_table, stride, 0), 3);
    }

    #[test]
    fn routing_records_are_apart_from_the_logits() {
        let route = |stride_bytes, routing| BatchOperator::Route {
            shape: RouterShape {
                experts: 256,
                used: 8,
                shared_gate: true,
            },
            logits: vectors(1, stride_bytes),
            routing,
        };
        // 257 logits occupy 17 lines.
        assert_accepted(route(17 * 64, buffer(0)), 8);
        assert_rejected(route(16 * 64, buffer(0)), 8);
        let before_logits = buffer(1) - 2 * ROUTING_BYTES;
        assert_accepted(route(17 * 64, before_logits), 2);
        assert_rejected(route(17 * 64, before_logits), 3);
    }

    #[test]
    fn scales_are_at_a_stride_of_whole_lines() {
        let scaled_swiglu = |scales| BatchOperator::ScaledSwiglu {
            gate_up: vectors(0, 9 * 2 * 64 * 4),
            output: vectors(1, 9 * 64 * 4),
            scales,
            length: 64,
            vectors: 9,
        };
        // The scales within the routing records.
        let scales = vectors(2, ROUTING_BYTES as u32).offset(ROUTING_SCALES_OFFSET);
        assert_accepted(scaled_swiglu(scales), 8);
        assert_accepted(scaled_swiglu(scales.offset(4)), 8);
        assert_rejected(scaled_swiglu(vectors(2, 36)), 8);
        // The scales of the third token begin within the output.
        let before_output = TokenVectors {
            address: buffer(1) - 2 * ROUTING_BYTES,
            stride_bytes: ROUTING_BYTES as u32,
        };
        assert_accepted(scaled_swiglu(before_output), 2);
        assert_rejected(scaled_swiglu(before_output), 3);
    }

    #[test]
    fn streams_are_consecutive_over_the_tokens() {
        let addend = StreamAddend {
            vector: buffer(3),
            logits: buffer(4),
            scale: 1.0,
        };
        assert_accepted(stream_norm(Some(addend), (256, 64)), 8);
        assert_rejected(stream_norm(Some(addend), (192, 64)), 8);
        assert_rejected(stream_norm(Some(addend), (256, 16)), 8);
        // Without an addend its strides are ignored.
        let Ok(BatchArgs::StreamNorm(args)) = args(stream_norm(None, (1, 1)), 8) else {
            panic!("the arguments of a normalisation of streams");
        };
        assert_eq!((args.addend_stride_bytes, args.logits_stride_bytes), (0, 0));
        // The residual updated at the third token holds the addend.
        let within_residual = StreamAddend {
            vector: buffer(0) + 2 * 4 * 256,
            ..addend
        };
        assert_accepted(stream_norm(Some(within_residual), (256, 64)), 2);
        assert_rejected(stream_norm(Some(within_residual), (256, 64)), 3);
    }

    #[test]
    fn ring_holds_the_history_of_every_token() {
        assert_accepted(short_convolution(4, buffer(2), 0), 1);
        assert_rejected(short_convolution(4, buffer(2), 0), 2);
        assert_accepted(short_convolution(35, buffer(2), 7), 32);
        assert_rejected(short_convolution(34, buffer(2), 7), 32);
        assert_accepted(short_convolution(8, buffer(2), u32::MAX - 3), 4);
        assert_rejected(short_convolution(8, buffer(2), u32::MAX - 2), 4);
        let before_weights = buffer(1) - 2 * 32 * 4;
        assert_accepted(short_convolution(8, before_weights, 0), 2);
        assert_rejected(short_convolution(8, before_weights, 0), 3);
    }

    #[test]
    fn delta_rule_covers_every_token() {
        assert_accepted(delta_rule(128, buffer(6), 0), 32);
        assert_rejected(delta_rule(64, buffer(6), 0), 32);
        assert_accepted(delta_rule(128, buffer(6), u32::MAX - 31), 32);
        assert_rejected(delta_rule(128, buffer(6), u32::MAX - 30), 32);
        let before_state = buffer(5) - 2 * 32 * 128 * 4;
        assert_accepted(delta_rule(128, before_state, 0), 2);
        assert_rejected(delta_rule(128, before_state, 0), 3);
    }

    #[test]
    fn deferred_updates_are_checked() {
        let deferral = DeltaRuleDeferral {
            records: buffer(7),
            record_rows: 8,
            workspace: buffer(8),
            pending: 3,
            settled: 2,
        };
        let operator =
            |position, deferral| delta_rule_with(128, buffer(6), position, Some(deferral));
        assert_accepted(operator(3, deferral), 5);
        assert_rejected(operator(3, deferral), 6);
        assert_rejected(operator(2, deferral), 1);
        let settled = |settled| DeltaRuleDeferral {
            settled,
            ..deferral
        };
        assert_accepted(operator(3, settled(3)), 1);
        assert_rejected(operator(3, settled(4)), 1);
        assert_accepted(operator(3, settled(3)), 0);
        assert_rejected(operator(3, settled(0)), 0);
        assert_rejected(delta_rule(128, buffer(6), 3), 0);
        for overlapping in [
            DeltaRuleDeferral {
                records: buffer(5),
                ..deferral
            },
            DeltaRuleDeferral {
                workspace: buffer(7),
                ..deferral
            },
            DeltaRuleDeferral {
                workspace: buffer(0),
                ..deferral
            },
            DeltaRuleDeferral {
                records: 0,
                ..deferral
            },
        ] {
            assert_rejected(operator(3, overlapping), 1);
        }
    }
}
