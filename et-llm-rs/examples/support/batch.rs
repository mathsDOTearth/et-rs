//! Operators over a batch of tokens of the `decode` example.
//!
//! Each case runs an operator as a program of one phase for each token and then
//! as one launch for all the tokens, from the same initial memory, and requires
//! every word of that memory to be identical afterwards: the outputs, the
//! caches and states, the inputs, and the gaps between the vectors, which hold
//! NaN. The results for one token
//! are compared with references of the host by the other cases.

use et_llm::abi::{DECODE_BLOCK, ROUTING_BYTES};
use et_llm::decode::{
    BatchOperator, ConvolutionShape, DeltaRuleBuffers, DeltaRuleShape, GateActivation, GateNorm,
    HeadShape, KvCacheFormat, RopeAppendBuffers, RopeStyle, RouterShape, StreamAddend,
    StreamNormBuffers, TokenVectors,
};
use et_soc1::{DeviceRegion, LaunchResult, Result};

use super::{Bench, Check, DELTA_NET_EPSILON, XorShift, conventional_rope_table};

/// Token counts of the cases over small shapes; the largest is
/// [`MATMUL_MAX_TOKENS`](et_llm::abi::MATMUL_MAX_TOKENS).
pub const TOKEN_COUNTS: [u32; 5] = [1, 2, 5, 33, 128];

/// Tokens of the cases over the shapes of models, the default prompt batch of
/// et-llama.
pub(super) const MODEL_TOKENS: u32 = 32;

/// Runs of each form of a case over the shape of a model; the median of the
/// cycles is reported.
pub(super) const TIMING_REPEATS: usize = 3;

/// Added to the mean squares of the normalisations.
const EPSILON: f32 = 1e-6;

/// The memory of a case: the operands one after another, each on a 64-byte
/// boundary and followed by at least one line of NaN, by which a write beyond
/// an operand is detected.
pub(super) struct Operands {
    contents: Vec<f32>,
    /// Ranges of elements that must hold no NaN after a run.
    results: Vec<(usize, usize)>,
    pub(super) generator: XorShift,
}

/// An operand: its first element within the memory of the case.
#[derive(Clone, Copy)]
pub(super) struct Operand(usize);

impl Operand {
    /// The device address, the memory of the case being at `base`.
    pub(super) fn at(self, base: u64) -> u64 {
        base + 4 * self.0 as u64
    }
}

/// Vectors of the tokens at a stride of whole lines.
#[derive(Clone, Copy)]
pub(super) struct Strided {
    first: Operand,
    stride_bytes: u32,
}

impl Strided {
    /// The vectors from that of `token` onwards.
    pub(super) fn from(self, base: u64, token: u32) -> TokenVectors {
        TokenVectors {
            address: self.first.at(base),
            stride_bytes: self.stride_bytes,
        }
        .from_token(token)
    }
}

impl Operands {
    pub(super) fn new(seed: u64) -> Self {
        Self {
            contents: Vec::new(),
            results: Vec::new(),
            generator: XorShift(0x51ED_270B_9F0D_4A35 ^ seed),
        }
    }

    /// The initial memory.
    pub(super) fn contents(&self) -> &[f32] {
        &self.contents
    }

    /// Appends `values`.
    pub(super) fn push(&mut self, values: &[f32]) -> Operand {
        let line = DECODE_BLOCK as usize;
        let first = self.contents.len();
        self.contents.extend_from_slice(values);
        let padded = self.contents.len().next_multiple_of(line) + line;
        self.contents.resize(padded, f32::NAN);
        Operand(first)
    }

    /// Appends `elements` random values in [-range, range).
    fn random(&mut self, elements: u64, range: f32) -> Operand {
        let values = self.generator.vector(elements as usize, range);
        self.push(&values)
    }

    /// Appends `elements` values of NaN, all to be written.
    fn result(&mut self, elements: u64) -> Operand {
        let first = self.push(&vec![f32::NAN; elements as usize]);
        self.results.push((first.0, elements as usize));
        first
    }

    /// Appends a vector of `elements` for each of `tokens` tokens, with
    /// `gap_lines` lines of NaN after each: random values within `range`, or
    /// without a range results to be written.
    pub(super) fn strided(
        &mut self,
        tokens: u32,
        elements: u32,
        gap_lines: u32,
        range: Option<f32>,
    ) -> Strided {
        let stride = elements.next_multiple_of(DECODE_BLOCK) + gap_lines * DECODE_BLOCK;
        let mut values = vec![f32::NAN; (tokens * stride) as usize];
        let first = self.contents.len();
        for (token, vector) in values.chunks_exact_mut(stride as usize).enumerate() {
            match range {
                Some(range) => vector[..elements as usize]
                    .copy_from_slice(&self.generator.vector(elements as usize, range)),
                None => self
                    .results
                    .push((first + token * stride as usize, elements as usize)),
            }
        }
        Strided {
            first: self.push(&values),
            stride_bytes: 4 * stride,
        }
    }

    /// Runs the operator that `operator` gives for the address of the memory
    /// and the first token, for each token and for all of them, `repeats`
    /// times each, and compares the memory after the runs.
    fn compare(
        &self,
        bench: &Bench,
        name: &str,
        tokens: u32,
        repeats: usize,
        operator: impl Fn(u64, u32) -> BatchOperator,
    ) -> Result<bool> {
        self.compare_launches(
            bench,
            &format!("batch {name}, {tokens} tokens"),
            tokens,
            repeats,
            |base| {
                let mut program = bench.launcher.program();
                for token in 0..tokens {
                    program.batch(&operator(base, token), 1)?;
                }
                program.run()
            },
            |base| bench.launcher.batch(&operator(base, 0), tokens),
        )
    }

    /// Runs `singly`, a phase for each token, and `together`, one phase for
    /// all `tokens`, each given the address of the memory, `repeats` times
    /// each, and compares the memory after the runs.
    pub(super) fn compare_launches(
        &self,
        bench: &Bench,
        name: &str,
        tokens: u32,
        repeats: usize,
        singly: impl Fn(u64) -> Result<LaunchResult>,
        together: impl Fn(u64) -> Result<LaunchResult>,
    ) -> Result<bool> {
        let memory = bench.dev.upload(&self.contents)?;
        let bytes = 4 * self.contents.len() as u64;
        let run = |is_batch: bool| -> Result<(Vec<f32>, u64)> {
            // The eviction precedes the upload, so that no line of an earlier
            // run remains in a cache.
            bench.launcher.evict(memory.addr(), bytes)?;
            bench.dev.write_buffer(&memory, &self.contents)?;
            let result = if is_batch {
                together(memory.addr())?
            } else {
                singly(memory.addr())?
            };
            Ok((bench.dev.download(&memory)?, result.timing.execute_dur))
        };

        let mut check = Check::new(name);
        let mut single_cycles = Vec::with_capacity(repeats);
        let mut batch_cycles = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            let (expected, cycles) = run(false)?;
            single_cycles.push(cycles);
            let (device, cycles) = run(true)?;
            batch_cycles.push(cycles);
            for (index, (&expected, &device)) in expected.iter().zip(&device).enumerate() {
                check.exact_word(
                    || format!("element {index}"),
                    expected.to_bits(),
                    device.to_bits(),
                );
            }
            if let Some(index) = self
                .results
                .iter()
                .flat_map(|&(first, elements)| first..first + elements)
                .find(|&index| device[index].is_nan())
            {
                check.fail(|| format!("element {index} is NaN"));
            }
            let is_changed = |(before, after): (&f32, &f32)| before.to_bits() != after.to_bits();
            if !self.contents.iter().zip(&device).any(is_changed) {
                check.fail(|| "no element was written".to_owned());
            }
        }
        let per_token = |cycles: &mut Vec<u64>| super::median(cycles) / u64::from(tokens);
        Ok(check.report(&format!(
            "{} cycles per token, singly {}",
            per_token(&mut batch_cycles),
            per_token(&mut single_cycles)
        )))
    }
}

/// Runs the cases over small shapes at each of `token_counts`, and with
/// `models` those over the shapes of models.
pub fn batch_cases(
    bench: &Bench,
    outcomes: &mut Vec<bool>,
    token_counts: &[u32],
    models: bool,
) -> Result<()> {
    // The batch takes the form of the normalisation that is not cooperative.
    let cooperative = bench.launcher.cooperative_rms_norm();
    bench.launcher.set_cooperative_rms_norm(false);
    let outcome = all_cases(bench, outcomes, token_counts, models);
    bench.launcher.set_cooperative_rms_norm(cooperative);
    outcome
}

fn all_cases(
    bench: &Bench,
    outcomes: &mut Vec<bool>,
    token_counts: &[u32],
    models: bool,
) -> Result<()> {
    for &tokens in token_counts {
        small_cases(bench, outcomes, tokens)?;
    }
    if models {
        model_cases(bench, outcomes)?;
    }
    Ok(())
}

fn small_cases(bench: &Bench, outcomes: &mut Vec<bool>, tokens: u32) -> Result<()> {
    for (vectors, in_place) in [(1, false), (3, true)] {
        outcomes.push(rms_norm(bench, 48, vectors, in_place, tokens, 1)?);
    }
    for (style, cache_format, position) in [
        (RopeStyle::Interleaved, KvCacheFormat::F32, 0),
        (RopeStyle::Halves, KvCacheFormat::F16, 5),
        (RopeStyle::Interleaved, KvCacheFormat::F16, 16),
    ] {
        let shape = HeadShape {
            query_heads: 4,
            kv_heads: 2,
            head_dim: 48,
            context: 160,
            cache_format,
        };
        outcomes.push(rope_append(bench, shape, style, 32, position, tokens, 1)?);
    }
    for (experts, used, shared_gate) in [(37, 5, true), (16, 16, false)] {
        let shape = RouterShape {
            experts,
            used,
            shared_gate,
        };
        outcomes.push(route(bench, shape, tokens, 1)?);
    }
    outcomes.push(scaled_swiglu(bench, 48, 5, tokens, 1)?);
    for with_addend in [false, true] {
        outcomes.push(stream_norm(bench, 48, 3, with_addend, tokens, 1)?);
    }
    for in_place in [false, true] {
        outcomes.push(scaled_silu(bench, 48, in_place, tokens, 1)?);
    }
    outcomes.push(stream_sum(bench, 48, 3, tokens, 1)?);
    for position in [0, 3] {
        let shape = ConvolutionShape {
            channels: 32,
            stride: 48,
            kernel_length: 4,
            // The least that the batch admits, so that its rows wrap.
            ring_rows: 4 + tokens - 1,
        };
        outcomes.push(short_convolution(bench, shape, position, tokens, 1)?);
    }
    for position in [0, 7] {
        let shape = DeltaRuleShape {
            key_heads: 2,
            value_heads: 4,
            head_length: 32,
        };
        outcomes.push(delta_rule(bench, shape, position, tokens, 1)?);
    }
    for (activation, with_norm, in_place) in [
        (GateActivation::Silu, true, false),
        (GateActivation::Sigmoid, false, true),
    ] {
        outcomes.push(gate(
            bench,
            activation,
            with_norm,
            in_place,
            (48, 3),
            tokens,
            1,
        )?);
    }
    Ok(())
}

/// The operators of a layer of the 35B-parameter model with four streams, and
/// the recurrent layer and rotation of the 0.8B-parameter model.
fn model_cases(bench: &Bench, outcomes: &mut Vec<bool>) -> Result<()> {
    let (tokens, repeats) = (MODEL_TOKENS, TIMING_REPEATS);
    outcomes.push(rms_norm(bench, 2048, 1, false, tokens, repeats)?);
    let heads = HeadShape {
        query_heads: 8,
        kv_heads: 2,
        head_dim: 256,
        context: 2048,
        cache_format: KvCacheFormat::F16,
    };
    let style = RopeStyle::Halves;
    outcomes.push(rope_append(bench, heads, style, 256, 5, tokens, repeats)?);
    let router = RouterShape {
        experts: 256,
        used: 8,
        shared_gate: true,
    };
    outcomes.push(route(bench, router, tokens, repeats)?);
    outcomes.push(scaled_swiglu(bench, 512, 9, tokens, repeats)?);
    outcomes.push(stream_norm(bench, 2048, 4, true, tokens, repeats)?);
    outcomes.push(scaled_silu(bench, 256, true, tokens, repeats)?);
    outcomes.push(stream_sum(bench, 2048, 4, tokens, repeats)?);
    let convolution = ConvolutionShape {
        channels: 6144,
        stride: 8224,
        kernel_length: 4,
        ring_rows: 4 + tokens,
    };
    outcomes.push(short_convolution(bench, convolution, 5, tokens, repeats)?);
    for value_heads in [16, 32] {
        let shape = DeltaRuleShape {
            key_heads: 16,
            value_heads,
            head_length: 128,
        };
        outcomes.push(delta_rule(bench, shape, 5, tokens, repeats)?);
        outcomes.push(gate(
            bench,
            GateActivation::Silu,
            true,
            false,
            (128, value_heads),
            tokens,
            repeats,
        )?);
    }
    Ok(())
}

fn rms_norm(
    bench: &Bench,
    length: u32,
    vectors: u32,
    in_place: bool,
    tokens: u32,
    repeats: usize,
) -> Result<bool> {
    let mut operands = Operands::new(1);
    let weight = operands.random(u64::from(length), 2.0);
    let input = operands.strided(tokens, length * vectors, 1, Some(4.0));
    let output = if in_place {
        input
    } else {
        operands.strided(tokens, length * vectors, 2, None)
    };
    let place = if in_place { ", in place" } else { "" };
    let name = format!("rms_norm {vectors} x {length}{place}");
    operands.compare(bench, &name, tokens, repeats, |base, token| {
        BatchOperator::RmsNorm {
            input: input.from(base, token),
            weight: weight.at(base),
            output: output.from(base, token),
            length,
            vectors,
            epsilon: EPSILON,
        }
    })
}

fn rope_append(
    bench: &Bench,
    shape: HeadShape,
    style: RopeStyle,
    rotated_dimensions: u32,
    position: u32,
    tokens: u32,
    repeats: usize,
) -> Result<bool> {
    let mut operands = Operands::new(2);
    let qkv = operands.strided(tokens, shape.qkv_elements() as u32, 1, Some(1.0));
    let table = conventional_rope_table(rotated_dimensions, shape.context);
    let rope_table = operands.push(&table);
    // The caches hold earlier rows, which the kernel must preserve.
    let key_cache = operands.random(shape.cache_bytes() / 4, 1.0);
    let value_cache = operands.random(shape.cache_bytes() / 4, 1.0);
    let name = format!(
        "rope {style:?} {}:{} d {}, {:?}, from {position}",
        shape.query_heads, shape.kv_heads, shape.head_dim, shape.cache_format
    );
    operands.compare(bench, &name, tokens, repeats, |base, token| {
        BatchOperator::RopeAppend {
            shape,
            style,
            rotated_dimensions,
            buffers: RopeAppendBuffers {
                qkv: qkv.from(base, token).address,
                rope_table: DeviceRegion {
                    addr: rope_table.at(base),
                    size: 4 * table.len() as u64,
                },
                key_cache: key_cache.at(base),
                value_cache: value_cache.at(base),
            },
            qkv_stride_bytes: qkv.stride_bytes,
            position: position + token,
        }
    })
}

fn route(bench: &Bench, shape: RouterShape, tokens: u32, repeats: usize) -> Result<bool> {
    let mut operands = Operands::new(3);
    let logits = operands.strided(tokens, shape.logits(), 1, Some(8.0));
    // Slots beyond those used need not be written, and an index may be the
    // pattern of a NaN, so the records are compared alone.
    let record_elements = ROUTING_BYTES / 4;
    let routing = operands.push(&vec![0.0; (u64::from(tokens) * record_elements) as usize]);
    let name = format!("route {} of {}", shape.used, shape.experts);
    operands.compare(bench, &name, tokens, repeats, |base, token| {
        BatchOperator::Route {
            shape,
            logits: logits.from(base, token),
            routing: routing.at(base) + u64::from(token) * ROUTING_BYTES,
        }
    })
}

fn scaled_swiglu(
    bench: &Bench,
    length: u32,
    vectors: u32,
    tokens: u32,
    repeats: usize,
) -> Result<bool> {
    let mut operands = Operands::new(4);
    let gate_up = operands.strided(tokens, 2 * length * vectors, 1, Some(4.0));
    let scales = operands.strided(tokens, vectors, 1, Some(1.0));
    let output = operands.strided(tokens, length * vectors, 2, None);
    let name = format!("scaled_swiglu {vectors} x {length}");
    operands.compare(bench, &name, tokens, repeats, |base, token| {
        BatchOperator::ScaledSwiglu {
            gate_up: gate_up.from(base, token),
            output: output.from(base, token),
            scales: scales.from(base, token),
            length,
            vectors,
        }
    })
}

fn stream_norm(
    bench: &Bench,
    length: u32,
    n_streams: u32,
    with_addend: bool,
    tokens: u32,
    repeats: usize,
) -> Result<bool> {
    let mut operands = Operands::new(5);
    let elements = u64::from(length * n_streams);
    let weight = operands.random(elements, 2.0);
    let residual = operands.random(elements * u64::from(tokens), 4.0);
    let vector = operands.strided(tokens, length, 1, Some(1.0));
    let logits = operands.strided(tokens, n_streams, 1, Some(4.0));
    let output = operands.result(elements * u64::from(tokens));
    let addition = if with_addend { ", addend" } else { "" };
    let name = format!("stream_norm {n_streams} x {length}{addition}");
    operands.compare(bench, &name, tokens, repeats, |base, token| {
        let offset = u64::from(token) * elements * 4;
        BatchOperator::StreamNorm {
            buffers: StreamNormBuffers {
                residual: residual.at(base) + offset,
                weight: weight.at(base),
                output: output.at(base) + offset,
                addend: with_addend.then(|| StreamAddend {
                    vector: vector.from(base, token).address,
                    logits: logits.from(base, token).address,
                    scale: 0.5,
                }),
            },
            addend_stride_bytes: vector.stride_bytes,
            logits_stride_bytes: logits.stride_bytes,
            length,
            n_streams,
            epsilon: EPSILON,
        }
    })
}

fn scaled_silu(
    bench: &Bench,
    length: u32,
    in_place: bool,
    tokens: u32,
    repeats: usize,
) -> Result<bool> {
    let mut operands = Operands::new(6);
    let input = operands.strided(tokens, length, 1, Some(8.0));
    let output = if in_place {
        input
    } else {
        operands.strided(tokens, length, 2, None)
    };
    let place = if in_place { ", in place" } else { "" };
    let name = format!("scaled_silu {length}{place}");
    operands.compare(bench, &name, tokens, repeats, |base, token| {
        BatchOperator::ScaledSilu {
            input: input.from(base, token),
            output: output.from(base, token),
            length,
            scale: 1.5,
        }
    })
}

fn stream_sum(
    bench: &Bench,
    length: u32,
    n_streams: u32,
    tokens: u32,
    repeats: usize,
) -> Result<bool> {
    let mut operands = Operands::new(7);
    let elements = u64::from(length * n_streams);
    let streams = operands.random(elements * u64::from(tokens), 4.0);
    let gates = operands.random(elements * u64::from(tokens), 4.0);
    let output = operands.result(u64::from(length) * u64::from(tokens));
    let name = format!("stream_sum {n_streams} x {length}");
    operands.compare(bench, &name, tokens, repeats, |base, token| {
        let offset = u64::from(token) * elements * 4;
        BatchOperator::StreamSum {
            streams: streams.at(base) + offset,
            gates: gates.at(base) + offset,
            output: output.at(base) + u64::from(token) * u64::from(length) * 4,
            length,
            n_streams,
            scale: 0.5,
        }
    })
}

fn short_convolution(
    bench: &Bench,
    shape: ConvolutionShape,
    position: u32,
    tokens: u32,
    repeats: usize,
) -> Result<bool> {
    let mut operands = Operands::new(8);
    let projections = operands.random(shape.ring_elements(), 2.0);
    let weights = operands.random(shape.weight_elements(), 1.0);
    let output = operands.result(u64::from(shape.channels) * u64::from(tokens));
    let name = format!("convolution {}, from {position}", shape.channels);
    operands.compare(bench, &name, tokens, repeats, |base, token| {
        BatchOperator::ShortConvolution {
            shape,
            projections: projections.at(base),
            weights: weights.at(base),
            output: output.at(base) + u64::from(token) * u64::from(shape.channels) * 4,
            position: position + token,
        }
    })
}

fn delta_rule(
    bench: &Bench,
    shape: DeltaRuleShape,
    position: u32,
    tokens: u32,
    repeats: usize,
) -> Result<bool> {
    let mut operands = Operands::new(9);
    let heads = shape.value_heads;
    let qkv = operands.random(shape.qkv_elements() * u64::from(tokens), 1.0);
    let alpha = operands.strided(tokens, heads, 1, Some(4.0));
    let beta = operands.strided(tokens, heads, 1, Some(4.0));
    // The ranges of `DeltaRuleReference`: a positive rate would let the state
    // grow without bound.
    let decay_rates: Vec<f32> = (0..heads)
        .map(|_| (operands.generator.uniform() - 1.0) * 8.0)
        .collect();
    let decay_rate = operands.push(&decay_rates);
    let decay_offsets: Vec<f32> = (0..heads)
        .map(|_| operands.generator.uniform() * 2.5 - 4.5)
        .collect();
    let decay_offset = operands.push(&decay_offsets);
    let state = operands.random(shape.state_bytes() / 4, 1.0);
    let output = operands.result(shape.output_elements() * u64::from(tokens));
    let name = format!(
        "delta_rule {}:{heads} x {}, from {position}",
        shape.key_heads, shape.head_length
    );
    operands.compare(bench, &name, tokens, repeats, |base, token| {
        let offset = |elements: u64| u64::from(token) * elements * 4;
        BatchOperator::DeltaRule {
            shape,
            epsilon: DELTA_NET_EPSILON,
            buffers: DeltaRuleBuffers {
                qkv: qkv.at(base) + offset(shape.qkv_elements()),
                alpha: alpha.from(base, token).address,
                beta: beta.from(base, token).address,
                decay_rate: decay_rate.at(base),
                decay_offset: decay_offset.at(base),
                state: state.at(base),
                output: output.at(base) + offset(shape.output_elements()),
            },
            gate_stride_bytes: alpha.stride_bytes,
            deferral: None,
            position: position + token,
        }
    })
}

/// The gate over `vectors` vectors of `length` for each token, `dimensions`
/// being the two.
fn gate(
    bench: &Bench,
    activation: GateActivation,
    with_norm: bool,
    in_place: bool,
    dimensions: (u32, u32),
    tokens: u32,
    repeats: usize,
) -> Result<bool> {
    let (length, vectors) = dimensions;
    let mut operands = Operands::new(10);
    let weight = operands.random(u64::from(length), 2.0);
    let value = operands.strided(tokens, length * vectors, 1, Some(4.0));
    let gate = operands.strided(tokens, length * vectors, 3, Some(4.0));
    let output = if in_place {
        value
    } else {
        operands.strided(tokens, length * vectors, 2, None)
    };
    let form = if with_norm { ", norm" } else { "" };
    let place = if in_place { ", in place" } else { "" };
    let name = format!("gate {activation:?} {vectors} x {length}{form}{place}");
    operands.compare(bench, &name, tokens, repeats, |base, token| {
        BatchOperator::Gate {
            activation,
            norm: with_norm.then(|| GateNorm {
                weight: weight.at(base),
                epsilon: EPSILON,
            }),
            value: value.from(base, token),
            gate: gate.from(base, token),
            output: output.from(base, token),
            length,
            vectors,
        }
    })
}
