//! Provisional tokens of the `decode` example: the deferred updates of the
//! gated delta rule, and the block indexer when tokens are withdrawn.
//!
//! A sequence is evaluated directly, one token at a time, and again by trials
//! of several tokens of which only the leading ones belong to the sequence, as
//! those of a draft that is accepted in part. Every output of a token of the
//! sequence, and the state after the last, must be identical bit for bit.

use et_llm::abi::DECODE_BLOCK;
use et_llm::decode::{
    BatchOperator, DeltaRuleBuffers, DeltaRuleDeferral, DeltaRuleShape, IndexerShape, RopeStyle,
};
use et_soc1::{DeviceBuffer, DeviceRegion, Result};

use super::{Bench, Check, DELTA_NET_EPSILON, XorShift, index_append_case, median};

/// An evaluation of tokens at consecutive positions.
struct Trial {
    /// Tokens of the sequence, the leading ones.
    accepted: u32,
    /// Tokens after them that are withdrawn.
    withdrawn: u32,
    /// Pending updates left to a later trial, at most.
    unsettled: u32,
}

const fn trial(accepted: u32, withdrawn: u32, unsettled: u32) -> Trial {
    Trial {
        accepted,
        withdrawn,
        unsettled,
    }
}

/// The trials of a sequence of 26 tokens: whole and partial acceptance, up to
/// eight tokens each, with updates that remain pending over several trials.
const TRIALS: [Trial; 11] = [
    trial(1, 0, 0),
    trial(1, 3, 0),
    trial(4, 0, 0),
    trial(2, 6, 0),
    trial(1, 1, 2),
    trial(3, 1, 1),
    trial(1, 7, 4),
    trial(5, 0, 5),
    trial(1, 0, 0),
    trial(1, 0, 0),
    trial(6, 2, 0),
];

/// Tokens of the longest trial.
const MOST_TOKENS: u32 = 8;

/// Rows of the ring of records: more than the pending updates and the tokens of
/// any trial, and no multiple of the tokens of one.
const RECORD_ROWS: u32 = 17;

/// Tokens of each form of the comparison of the cycles of single tokens.
const TIMED_TOKENS: u32 = 9;

pub(super) fn deferred_cases(bench: &Bench, outcomes: &mut Vec<bool>) -> Result<()> {
    for (key_heads, value_heads, head_length) in [(2, 4, 32), (3, 3, 16), (16, 32, 128)] {
        // The shape of a model takes minutes in the emulator.
        if cfg!(feature = "emu") && head_length == 128 {
            continue;
        }
        let shape = DeltaRuleShape {
            key_heads,
            value_heads,
            head_length,
        };
        for first_position in [0, 5] {
            outcomes.push(delta_rule_case(bench, shape, first_position)?);
        }
    }
    for (block_length, open_blocks, withdrawn) in [(4, 2, 3), (4, 3, 7), (2, 3, 4), (16, 2, 9)] {
        let shape = IndexerShape {
            query_heads: 4,
            key_length: 48,
            block_length,
            block_count: 2,
            context: 64,
            open_blocks,
        };
        outcomes.push(index_append_case(
            bench,
            &shape,
            RopeStyle::Interleaved,
            32,
            37,
            withdrawn,
        )?);
    }
    Ok(())
}

/// The inputs of a token.
#[derive(Clone)]
struct Inputs {
    qkv: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
}

impl Inputs {
    fn new(shape: &DeltaRuleShape, generator: &mut XorShift) -> Self {
        let heads = shape.value_heads as usize;
        Self {
            qkv: generator.vector(shape.qkv_elements() as usize, 1.0),
            alpha: generator.vector(heads, 4.0),
            beta: generator.vector(heads, 4.0),
        }
    }
}

/// The device buffers of the delta rule for up to [`MOST_TOKENS`] tokens, with
/// a state for each of the two forms.
struct Buffers {
    shape: DeltaRuleShape,
    /// Elements from the decay inputs of one token to those of the next.
    gate_stride: usize,
    qkv: DeviceBuffer<f32>,
    alpha: DeviceBuffer<f32>,
    beta: DeviceBuffer<f32>,
    decay_rate: DeviceBuffer<f32>,
    decay_offset: DeviceBuffer<f32>,
    output: DeviceBuffer<f32>,
    records: DeviceRegion,
    workspace: DeviceRegion,
}

impl Buffers {
    fn new(bench: &Bench, shape: DeltaRuleShape, generator: &mut XorShift) -> Result<Self> {
        let heads = shape.value_heads as usize;
        let tokens = MOST_TOKENS as usize;
        let gate_stride = heads.next_multiple_of(DECODE_BLOCK as usize);
        // Negative rates, by which the state remains bounded.
        let decay_rate: Vec<f32> = (0..heads)
            .map(|_| (generator.uniform() - 1.0) * 8.0)
            .collect();
        let decay_offset: Vec<f32> = (0..heads)
            .map(|_| generator.uniform() * 2.5 - 4.5)
            .collect();
        let evicted = |bytes| -> Result<DeviceRegion> {
            let region = bench.dev.alloc(bytes)?;
            bench.launcher.evict(region.addr, region.size)?;
            Ok(region)
        };
        Ok(Self {
            shape,
            gate_stride,
            qkv: bench.nan_buffer(shape.qkv_elements() as usize * tokens)?,
            alpha: bench.nan_buffer(gate_stride * tokens)?,
            beta: bench.nan_buffer(gate_stride * tokens)?,
            decay_rate: bench.dev.upload(&decay_rate)?,
            decay_offset: bench.dev.upload(&decay_offset)?,
            output: bench.nan_buffer(shape.output_elements() as usize * tokens)?,
            records: evicted(shape.record_bytes() * u64::from(RECORD_ROWS))?,
            workspace: evicted(shape.workspace_bytes(bench.n_shires))?,
        })
    }

    /// Evaluates `tokens` from `position`; returns their outputs and the
    /// cycles.
    fn evaluate(
        &self,
        bench: &Bench,
        state: &DeviceBuffer<f32>,
        tokens: &[Inputs],
        position: u32,
        deferral: Option<(u32, u32)>,
    ) -> Result<(Vec<f32>, u64)> {
        let packed = |inputs: fn(&Inputs) -> &[f32], stride: usize, elements: usize| {
            let mut values = vec![f32::NAN; elements];
            for (row, token) in values.chunks_exact_mut(stride).zip(tokens) {
                row[..inputs(token).len()].copy_from_slice(inputs(token));
            }
            values
        };
        let qkv_length = self.shape.qkv_elements() as usize;
        bench.dev.write_buffer(
            &self.qkv,
            &packed(|token| &token.qkv, qkv_length, self.qkv.len()),
        )?;
        bench.dev.write_buffer(
            &self.alpha,
            &packed(|token| &token.alpha, self.gate_stride, self.alpha.len()),
        )?;
        bench.dev.write_buffer(
            &self.beta,
            &packed(|token| &token.beta, self.gate_stride, self.beta.len()),
        )?;
        bench
            .dev
            .write_buffer(&self.output, &vec![f32::NAN; self.output.len()])?;
        let operator = BatchOperator::DeltaRule {
            shape: self.shape,
            epsilon: DELTA_NET_EPSILON,
            buffers: DeltaRuleBuffers {
                qkv: self.qkv.addr(),
                alpha: self.alpha.addr(),
                beta: self.beta.addr(),
                decay_rate: self.decay_rate.addr(),
                decay_offset: self.decay_offset.addr(),
                state: state.addr(),
                output: self.output.addr(),
            },
            gate_stride_bytes: self.gate_stride as u32 * 4,
            position,
            deferral: deferral.map(|(pending, settled)| DeltaRuleDeferral {
                records: self.records.addr,
                record_rows: RECORD_ROWS,
                workspace: self.workspace.addr,
                pending,
                settled,
            }),
        };
        let result = bench.launcher.batch(&operator, tokens.len() as u32)?;
        Ok((bench.dev.download(&self.output)?, result.timing.execute_dur))
    }
}

/// The [`TRIALS`] of a sequence from `first_position`, then single tokens in
/// each form, whose cycles are compared.
fn delta_rule_case(bench: &Bench, shape: DeltaRuleShape, first_position: u32) -> Result<bool> {
    let mut generator = XorShift(0xA3EC_647A_F2E3_D7B1 ^ u64::from(shape.head_length));
    let buffers = Buffers::new(bench, shape, &mut generator)?;
    let state_elements = (shape.state_bytes() / 4) as usize;
    // Before position zero the state is not read.
    let initial = if first_position == 0 {
        vec![f32::NAN; state_elements]
    } else {
        generator.vector(state_elements, 1.0)
    };
    let states = [bench.dev.upload(&initial)?, bench.dev.upload(&initial)?];
    for state in &states {
        bench.launcher.evict(state.addr(), shape.state_bytes())?;
    }
    let [direct_state, deferred_state] = &states;
    let output_length = shape.output_elements() as usize;
    let mut check = Check::new(format!(
        "deferred delta rule {}:{} x {}, from {first_position}",
        shape.key_heads, shape.value_heads, shape.head_length
    ));

    let (mut position, mut pending) = (first_position, 0);
    let mut cycles = [Vec::new(), Vec::new()];
    let single_tokens = (0..TIMED_TOKENS).map(|_| trial(1, 0, 0));
    let timed_from = TRIALS.len();
    for (index, trial) in TRIALS.into_iter().chain(single_tokens).enumerate() {
        let tokens: Vec<Inputs> = (0..trial.accepted + trial.withdrawn)
            .map(|_| Inputs::new(&shape, &mut generator))
            .collect();
        if index >= timed_from {
            // As the other layers of a model would displace them.
            for state in &states {
                bench.launcher.evict(state.addr(), shape.state_bytes())?;
            }
        }
        let mut expected = Vec::new();
        for (offset, token) in (0..trial.accepted).zip(&tokens) {
            let token = std::slice::from_ref(token);
            let (output, duration) =
                buffers.evaluate(bench, direct_state, token, position + offset, None)?;
            expected.extend_from_slice(&output[..output_length]);
            if index >= timed_from {
                cycles[0].push(duration);
            }
        }
        let settled = pending - trial.unsettled.min(pending);
        let deferral = Some((pending, settled));
        let (output, duration) =
            buffers.evaluate(bench, deferred_state, &tokens, position, deferral)?;
        // The first timed token settles the updates of the last trial.
        if index > timed_from {
            cycles[1].push(duration);
        }
        for (element, (&expected, &value)) in expected.iter().zip(&output).enumerate() {
            check.exact(
                || format!("trial {index} from {position}, element {element}"),
                expected,
                value,
            );
        }
        position += trial.accepted;
        pending = pending - settled + trial.accepted;
    }

    // The updates that remain, without a token.
    buffers.evaluate(
        bench,
        deferred_state,
        &[],
        position,
        Some((pending, pending)),
    )?;
    let expected = bench.dev.download(direct_state)?;
    let state = bench.dev.download(deferred_state)?;
    for (element, (&expected, &value)) in expected.iter().zip(&state).enumerate() {
        check.exact(|| format!("state element {element}"), expected, value);
    }
    let [direct, deferred] = cycles.each_mut().map(|runs| median(runs));
    Ok(check.report(&format!(
        "{} tokens, single tokens: median {direct} cycles direct, {deferred} deferred",
        position - first_position
    )))
}
