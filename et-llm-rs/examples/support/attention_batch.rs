//! Attentions of a batch of tokens of the `decode` example.
//!
//! Each case runs the attentions as a program of one phase for each token and
//! as one launch for all of them, with the same division of the positions, and
//! requires identical memory afterwards, as the cases of
//! [`batch`](super::batch). The attention of one token is compared with a
//! reference of the host by other cases. The caches hold the rows of the whole
//! batch, so that a token that read those of a later one would differ, and NaN
//! beyond the last.

use et_llm::abi::{
    ATTENTION_BATCH_RECORDS, DECODE_BLOCK, attention_batch_workspace_bytes, key_cache_index,
    value_cache_index,
};
use et_llm::decode::{
    AttentionBatchBuffers, AttentionPrefetchScope, AttentionSplitPolicy, AttentionValuePrefetch,
    DecodeAttentionBuffers, HeadShape, KvCacheFormat, PositionSelection,
    attention_batch_chunk_blocks,
};
use et_soc1::{DeviceRegion, LaunchResult, Result};

use super::batch::{MODEL_TOKENS, Operand, Operands, Strided, TIMING_REPEATS};
use super::{Bench, Cache, cache_elements, device_cache_words, selection_masks};

/// An attention of a batch.
#[derive(Clone, Copy)]
struct Case {
    shape: HeadShape,
    /// Positions attended to by the first token.
    first_positions: u32,
    tokens: u32,
    /// Blocks of positions of a chunk, zero for no division.
    chunk_blocks: u32,
    /// Length of the blocks of the selections; `None` attends to every
    /// position.
    selection_block_length: Option<u32>,
}

impl Case {
    fn last_positions(&self) -> u32 {
        self.first_positions + self.tokens - 1
    }

    /// The chunk length that the batch uses, longer than that requested where
    /// the workspace would not hold the records.
    fn effective_chunk_blocks(&self) -> u32 {
        if self.chunk_blocks == 0 {
            return 0;
        }
        let chunks = (ATTENTION_BATCH_RECORDS / (self.shape.query_heads * self.tokens)).max(1);
        let blocks = self.last_positions().div_ceil(DECODE_BLOCK);
        self.chunk_blocks.max(blocks.div_ceil(chunks))
    }
}

/// The operands of a case within its memory, and its workspaces.
struct Attention {
    case: Case,
    operands: Operands,
    query: Strided,
    key_cache: Operand,
    value_cache: Operand,
    output: Strided,
    selections: Option<(Operand, u32)>,
    single_workspace: DeviceRegion,
    batch_workspace: DeviceRegion,
}

impl Attention {
    fn new(bench: &Bench, case: Case) -> Result<Self> {
        let Case { shape, tokens, .. } = case;
        let mut operands = Operands::new(u64::from(case.first_positions));
        let elements = shape.query_elements() as u32;
        let query = operands.strided(tokens, elements, 1, Some(2.0));

        let mut keys = vec![f32::NAN; cache_elements(&shape)];
        let mut values = keys.clone();
        for kv_head in 0..shape.kv_heads {
            for position in 0..case.last_positions() {
                for dimension in 0..shape.head_dim {
                    let (head_dim, context) = (shape.head_dim, shape.context);
                    let key = key_cache_index(kv_head, position, dimension, head_dim, context);
                    let value = value_cache_index(kv_head, position, dimension, head_dim, context);
                    let round = |value| shape.cache_format.round(value);
                    keys[key as usize] = round(operands.generator.uniform() * 2.0);
                    values[value as usize] = round(operands.generator.uniform());
                }
            }
        }
        let mut push_words = |words: Vec<u32>| {
            operands.push(&words.into_iter().map(f32::from_bits).collect::<Vec<_>>())
        };
        let key_cache = push_words(device_cache_words(&shape, &keys, Cache::Key));
        let value_cache = push_words(device_cache_words(&shape, &values, Cache::Value));
        let selections = case.selection_block_length.map(|block_length| {
            let masks = (0..tokens)
                .flat_map(|token| token_selection(&case, block_length, token))
                .collect();
            (push_words(masks), block_length)
        });
        let output = operands.strided(tokens, elements, 2, None);

        let batch_workspace = bench.dev.alloc(attention_batch_workspace_bytes(
            shape.query_heads,
            shape.head_dim,
            case.last_positions(),
            tokens,
        ))?;
        bench
            .launcher
            .evict(batch_workspace.addr, batch_workspace.size)?;
        Ok(Self {
            case,
            operands,
            query,
            key_cache,
            value_cache,
            output,
            selections,
            single_workspace: bench.attention_workspace(&shape)?,
            batch_workspace,
        })
    }

    fn scale(&self) -> f32 {
        1.0 / (self.case.shape.head_dim as f32).sqrt()
    }

    /// The buffers of the tokens from the first, the memory being at `base`.
    fn buffers(&self, base: u64) -> AttentionBatchBuffers {
        AttentionBatchBuffers {
            query: self.query.from(base, 0),
            key_cache: self.key_cache.at(base),
            value_cache: self.value_cache.at(base),
            output: self.output.from(base, 0),
            workspace: self.batch_workspace,
            selection: self
                .selections
                .map(|(masks, block_length)| PositionSelection {
                    masks: masks.at(base),
                    block_length,
                }),
        }
    }

    /// The attentions as a phase for each token.
    fn singly(&self, bench: &Bench, base: u64) -> Result<LaunchResult> {
        let Case { shape, tokens, .. } = &self.case;
        let mut program = bench.launcher.program();
        for token in 0..*tokens {
            let buffers = self.buffers(base).from_token(shape, token);
            program.attention(
                shape,
                self.case.first_positions + token,
                self.scale(),
                &DecodeAttentionBuffers {
                    query: buffers.query.address,
                    key_cache: buffers.key_cache,
                    value_cache: buffers.value_cache,
                    output: buffers.output.address,
                    workspace: self.single_workspace,
                    selection: buffers.selection,
                },
            )?;
        }
        program.run()
    }

    /// The attentions as one phase.
    fn together(&self, bench: &Bench, base: u64) -> Result<LaunchResult> {
        bench.launcher.attention_batch(
            &self.case.shape,
            self.case.first_positions,
            self.scale(),
            &self.buffers(base),
            self.case.tokens,
        )
    }

    /// Compares both forms, divided alike.
    fn compare(&self, bench: &Bench, detail: &str, repeats: usize) -> Result<bool> {
        let Case {
            shape,
            first_positions,
            tokens,
            chunk_blocks,
            selection_block_length,
        } = self.case;
        let selection = selection_block_length.map_or(String::new(), |block_length| {
            format!(", blocks of {block_length} selected")
        });
        let name = format!(
            "attention {}:{} d {} {:?}, {tokens} tokens from {first_positions}, chunks of \
             {chunk_blocks}{selection}{detail}",
            shape.query_heads, shape.kv_heads, shape.head_dim, shape.cache_format
        );
        let policy = |chunk_blocks| match chunk_blocks {
            0 => AttentionSplitPolicy::Unsplit,
            blocks => AttentionSplitPolicy::ChunkBlocks(blocks),
        };
        let single_policy = policy(self.case.effective_chunk_blocks());
        let outcome = self.operands.compare_launches(
            bench,
            &name,
            tokens,
            repeats,
            |base| {
                bench.launcher.set_attention_split_policy(single_policy);
                self.singly(bench, base)
            },
            |base| {
                bench
                    .launcher
                    .set_attention_split_policy(policy(chunk_blocks));
                self.together(bench, base)
            },
        );
        bench
            .launcher
            .set_attention_split_policy(AttentionSplitPolicy::Auto);
        outcome
    }
}

/// The masks of the positions of `token`: some of its complete blocks, which
/// differ between tokens, the last of them always, and the incomplete last
/// block. Those beyond the positions of the token are set, and must not be
/// read.
fn token_selection(case: &Case, block_length: u32, token: u32) -> Vec<u32> {
    let positions = case.first_positions + token;
    let last_block = (positions - 1) / block_length;
    selection_masks(case.shape.context, block_length, |position| {
        let block = position / block_length;
        position >= positions || block == last_block || (block * block + token) % 7 < 2
    })
}

/// Runs the cases over small shapes at each of `token_counts`, and with
/// `models` those over the shapes of models.
pub fn attention_batch_cases(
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
    use KvCacheFormat::{F16, F32};
    // The first token at the start of the cache, within a block and at the
    // end of one; heads of one line up to more lines than there are chunks.
    for (
        (query_heads, kv_heads, head_dim),
        cache_format,
        first_positions,
        chunk_blocks,
        selected,
    ) in [
        ((4, 2, 64), F16, 1, 0, None),
        ((4, 2, 64), F16, 1, 1, None),
        ((6, 2, 80), F32, 15, 2, None),
        ((3, 1, 16), F32, 40, 1, None),
        ((14, 2, 64), F16, 97, 3, None),
        ((2, 2, 128), F16, 64, 0, None),
        ((4, 2, 64), F16, 30, 0, Some(4)),
        ((6, 2, 80), F32, 61, 2, Some(2)),
        ((4, 1, 32), F16, 128, 1, Some(16)),
    ] {
        let case = Case {
            shape: HeadShape {
                query_heads,
                kv_heads,
                head_dim,
                context: 272,
                cache_format,
            },
            first_positions,
            tokens,
            chunk_blocks,
            selection_block_length: selected,
        };
        outcomes.push(Attention::new(bench, case)?.compare(bench, "", 1)?);
    }

    // Every form of the prefetch, whose leads exceed a chunk or do not.
    let case = Case {
        shape: HeadShape {
            query_heads: 4,
            kv_heads: 2,
            head_dim: 64,
            context: 272,
            cache_format: F16,
        },
        first_positions: 77,
        tokens,
        chunk_blocks: 4,
        selection_block_length: None,
    };
    let attention = Attention::new(bench, case)?;
    with_prefetch_restored(bench, || {
        for (scope, value_prefetch, lead) in [
            (
                AttentionPrefetchScope::EveryHead,
                AttentionValuePrefetch::WithScores,
                0,
            ),
            (
                AttentionPrefetchScope::EveryHead,
                AttentionValuePrefetch::WithScores,
                1024,
            ),
            (
                AttentionPrefetchScope::FirstHead,
                AttentionValuePrefetch::WithScores,
                16384,
            ),
        ] {
            bench.launcher.set_attention_prefetch_scope(scope);
            bench.launcher.set_attention_value_prefetch(value_prefetch);
            bench.launcher.set_attention_prefetch_lead_bytes(lead);
            let detail = format!(", {scope:?} {value_prefetch:?} lead {lead}");
            outcomes.push(attention.compare(bench, &detail, 1)?);
        }
        Ok(())
    })
}

/// Runs `cases`, after which the prefetch of the launcher is as before.
fn with_prefetch_restored(bench: &Bench, cases: impl FnOnce() -> Result<()>) -> Result<()> {
    let launcher = &bench.launcher;
    let scope = launcher.attention_prefetch_scope();
    let value_prefetch = launcher.attention_value_prefetch();
    let lead = launcher.attention_prefetch_lead_bytes();
    let outcome = cases();
    launcher.set_attention_prefetch_scope(scope);
    launcher.set_attention_value_prefetch(value_prefetch);
    launcher.set_attention_prefetch_lead_bytes(lead);
    outcome
}

/// The attentions of 0.5B-, 0.8B- and 35B-parameter models, for the choice of
/// [`attention_batch_chunk_blocks`] and of the prefetch lead. The cycles of a
/// phase for each token divided as [`AttentionSplitPolicy::Auto`] directs are
/// reported beside them.
fn model_cases(bench: &Bench, outcomes: &mut Vec<bool>) -> Result<()> {
    for (query_heads, kv_heads, head_dim) in [(14, 2, 64), (8, 2, 256), (16, 2, 256)] {
        let shape = HeadShape {
            query_heads,
            kv_heads,
            head_dim,
            context: 2048,
            cache_format: KvCacheFormat::F16,
        };
        for (first_positions, tokens) in [
            (1, MODEL_TOKENS),
            (513, MODEL_TOKENS),
            (513, 128),
            (1921, MODEL_TOKENS),
            (1921, 128),
        ] {
            let last_positions = first_positions + tokens - 1;
            let auto =
                attention_batch_chunk_blocks(query_heads, last_positions, tokens, bench.n_shires);
            let mut attention = Attention::new(
                bench,
                Case {
                    shape,
                    first_positions,
                    tokens,
                    chunk_blocks: 0,
                    selection_block_length: None,
                },
            )?;
            report_single_phases(bench, &attention)?;

            let mut divisions = vec![0, 4, 8, 16, 32, 64, auto];
            divisions.retain(|&blocks| blocks < last_positions.div_ceil(DECODE_BLOCK));
            divisions.sort_unstable();
            divisions.dedup();
            for chunk_blocks in divisions {
                attention.case.chunk_blocks = chunk_blocks;
                let detail = if chunk_blocks == auto { " (Auto)" } else { "" };
                outcomes.push(attention.compare(bench, detail, TIMING_REPEATS)?);
            }

            attention.case.chunk_blocks = auto;
            with_prefetch_restored(bench, || {
                for lead in [0, 2048] {
                    bench.launcher.set_attention_prefetch_lead_bytes(lead);
                    let detail = format!(" (Auto), lead {lead}");
                    outcomes.push(attention.compare(bench, &detail, TIMING_REPEATS)?);
                }
                Ok(())
            })?;
        }
    }
    Ok(())
}

/// Prints the cycles per token of a phase for each token, divided as
/// [`AttentionSplitPolicy::Auto`] directs.
fn report_single_phases(bench: &Bench, attention: &Attention) -> Result<()> {
    let memory = bench.dev.upload(attention.operands.contents())?;
    let mut cycles = Vec::with_capacity(TIMING_REPEATS);
    for _ in 0..TIMING_REPEATS {
        let result = attention.singly(bench, memory.addr())?;
        cycles.push(result.timing.execute_dur);
    }
    let Case {
        shape,
        tokens,
        first_positions,
        ..
    } = attention.case;
    println!(
        "  attention {}:{} d {}, {tokens} phases from {first_positions}, Auto: {} cycles per token",
        shape.query_heads,
        shape.kv_heads,
        shape.head_dim,
        super::median(&mut cycles) / u64::from(tokens)
    );
    Ok(())
}
