# et-llm-rs

Transformer (LLM) operators for the Esperanto **ET-SoC-1**: the host side.
The library, `et_llm`, holds the launch-argument structs shared with the
device kernels and the validating host launchers that run them. The kernels
themselves are in the companion crate [`et-llm-k-rs`](../et-llm-k-rs).

The crate is a layer above the ET-SoC-1 SDK of this repository. It depends on
[`et-abi`](../et-abi) and, for the launchers, on the host driver
[`et-rs`](../et-rs); the SDK crates do not depend on it, and build, test and
run without it.

| Module | Feature | Contents |
|--------|---------|----------|
| `et_llm::abi` | always (`no_std`) | `AttentionArgs`, `ATTENTION_*` constants, workspace sizing, and `AttentionSchedule`, the work schedule shared by host and kernel; the decode argument structs, `DECODE_*` constants, the f16, Q8_0, Q4_K and Q6_K weight layouts, the f32 and f16 KV cache layouts and the layout of the recurrent state. |
| `et_llm::attention` | `host` (default) | `AttentionShape`, `AttentionBuffers`, `VLayout`, `Schedule`, `alloc_workspace`, `attention_args`, `next_launch_epoch`, `attention`. |
| `et_llm::decode` | `host` (default) | `DecodeLauncher` and argument builders for the operators of `decode-rs`, for one token and for a batch of up to 128 (`matmul`, `routed_matmul`, `attention_batch`, `BatchOperator`), `HeadShape`, `KvCacheFormat` (f32 or f16 key/value caches), `RopeStyle`, `rope_table`, `pack_f16_matrix`, `pack_q8_0_matrix`, `pack_q4_k_matrix`, `pack_q6_k_matrix` and f16 conversions; the operators of Gated DeltaNet layers (`ConvolutionShape`, `DeltaRuleShape`), the output gates (`GateActivation`, `GateNorm`); the operators of mixtures of experts (`RouterShape`, `MatrixArray`, `RoutedCombination`); the operators of residuals of several streams (`StreamNormBuffers`, `StreamAddend`) and of the injection of an n-gram embedding into them (`NgramGateBuffers`, `NgramInjectBuffers`, `NgramConvolution`); the block indexer of a sparse attention (`IndexerShape`, `IndexAppendBuffers`, `BlockSelectBuffers`) and attention over the positions that it selects (`PositionSelection`); the column split (with overrides per matrix shape), attention split and L2 prefetch policies of the launcher; `DecodeProgram`, which runs many operators in one launch with a device-wide barrier between them, except between independent matrix-vector products; `LaunchProfile`, the launches and cycles of each operator, and the phases and cycles of each within programs; the per-phase cycle record of programs, with the matrix shape of each phase (`MatrixShape`). |
| `et_llm::decoder` | `host` (default) | `Decoder`, `DecoderShape`, `DecoderLayer`, `DecoderWeights`, `DecoderActivations`: the per-layer operator sequence of a decoding step of the Llama family, of the hybrid Qwen3.5 and Qwen3.6 families or of Qwen 4, over one token (`step`), a batch of a prompt (`step_batch`) or tokens of which the last can be withdrawn (`step_trial`); the prediction layer that proposes such tokens (`predict`); decoders over a range of the layers, for a model divided between cards; the token mixer of each layer an attention or a Gated DeltaNet (`TokenMixer`) and its feed-forward network dense or a mixture of experts (`FeedForward`), over weights placed by the caller, issued as one launch per operator or as one program (`DecodeSchedule`); the cycles of each phase of the program with its operator and matrix shape (`StepPhaseTotal`). |

A kernel crate uses only the ABI, without `et-rs`:

```toml
et-llm-rs = { version = "0.13", default-features = false }
```

## Fused attention

`attention` launches `attention-rs`, which computes, for every head,

```text
O = softmax(Q K^T * scale) V
```

in a single pass over the keys with an online softmax (FlashAttention-style),
so the `seq_q x seq_kv` score matrix is never formed in memory. Both matrix
products run on the tensor unit (TensorFMA32); the scaling, masking, row
maximum, exponential, row sum, rescaling and normalisation run on the PS
vector unit. The kernel's module documentation describes the algorithm and
its mapping onto the Minion.

| Parameter | Constraint |
|---|---|
| `batch_heads` | at least 1 (batch and heads flattened) |
| `seq_q`, `seq_kv`, `head_dim` | nonzero multiples of 16 |
| `scale` | finite and nonzero; `AttentionShape::new` sets `1 / sqrt(head_dim)` |
| `causal` | requires `seq_q == seq_kv`; query `i` attends to keys `0..=i` |
| `v_layout` | `RowMajor` (`[batch_heads][seq_kv][head_dim]`) or `Transposed` (`[batch_heads][head_dim][seq_kv]`) |
| `n_shires` | 1 to 63, every launched shire present |
| `schedule` | `None` (chosen by `resolved_schedule`: a pair schedule only when causal with at least 16 query blocks), `Items`, or with `causal` `Pairs` or `SplitPairs`; `SplitPairs` requires `batch_heads * seq_q / 16 <= 32 n_shires` |

Q and O are `[batch_heads][seq_q][head_dim]` and K is
`[batch_heads][seq_kv][head_dim]`, all row-major `f32` at 64-byte-aligned
device addresses. The kernel also needs a workspace of
`attention_workspace_bytes(head_dim, n_shires)` bytes (`alloc_workspace`
allocates it), which may be reused between launches of the same `head_dim`
and shire count that do not run concurrently. `attention_args` checks every
constraint, including buffer extents and alignment, before anything is
launched.

The kernel is bound by its K and V loads, and is fast only while the Minions
of a shire read the same key block of a head at about the same time, so that
the shire's L2 cache serves them all from one fetch. Every schedule preserves
that: at step `t` of a task the key block read is `t` or `n - t`
(`n = seq_q / 16`). Without causal masking each task is one query block
(`Items`). With it, `Pairs` joins query blocks `p` and `n - 1 - p` in one task,
the second visited in descending key order, and `SplitPairs` divides each such
pair between two Minions at key block `n / 2 + 1`, combining the two partial
results through L3; on 32 shires this shortens the critical path of a
512-token head from 32 key blocks to 17 (see the
[guide chapter](../docs/src/developer-guide/fused-attention.md#distribution)).
`AttentionShape::attention_schedule(n_shires).critical_key_blocks()` reports
the critical path of a launch.

```rust,no_run
use et_llm::attention::{AttentionBuffers, AttentionShape, alloc_workspace, attention};
use et_soc1::{Device, Result};

fn main() -> Result<()> {
    let dev = Device::open(0)?;
    let kernel = dev.load_kernel(&std::fs::read("attention-rs").unwrap())?;

    let mut shape = AttentionShape::new(8, 256, 256, 64);
    shape.causal = true;
    let n_shires = dev.topology()?.num_shires();

    let q = dev.alloc_array::<f32>(shape.q_elements())?;
    let k = dev.alloc_array::<f32>(shape.kv_elements())?;
    let v = dev.alloc_array::<f32>(shape.kv_elements())?;
    let o = dev.alloc_array::<f32>(shape.q_elements())?;
    // ... upload Q, K and V ...
    let buffers = AttentionBuffers {
        q: q.addr(),
        k: k.addr(),
        v: v.addr(),
        o: o.addr(),
        workspace: alloc_workspace(&dev, shape.head_dim, n_shires)?,
    };
    attention(&dev, &kernel, &shape, &buffers, n_shires)?;
    let output = dev.download(&o)?;
    Ok(())
}
```

## Examples

`examples/attention.rs` runs single-tile, multi-block, causal, sharp-softmax
and `head_dim` 128 cases in both V layouts, and causal cases under each
schedule, checks every output element against an f64 reference (absolute
tolerance 1e-4), and reports the schedule, its critical path, cycles and
GFLOP/s, including for 32-head, 512 x 512 throughput cases (non-causal, and
causal under each schedule). On aifoundry3 the
non-causal case runs at about 1,040 GFLOP/s on 32 shires (see the
[guide chapter](../docs/src/developer-guide/fused-attention.md) for all
figures). From the repository root, on hardware:

```bash
( cd et-llm-k-rs && cargo build --release )
L=et-llm-k-rs/target/riscv64imac-unknown-none-elf/release
cargo run --release -p et-llm-rs --example attention -- $L/attention-rs [n_shires]
```

`examples/decode.rs` checks every operator of `decode-rs` against a host
reference (exact where the operator is exact, otherwise with a stated
tolerance) and reports cycles and bandwidth:

```bash
cargo run --release -p et-llm-rs --example decode -- $L/decode-rs [n_shires] [group]
```

A group restricts the run: `matmul`, `routed`, `batch` and `attention` are the
operators over a batch of tokens, `deferred` the deferred updates of the delta
rule and the indexer, `joined` the products without a barrier between them,
`programs` programs of a mixture of experts and of a residual of several
streams, and `divisions` and `distributions` measure the division of attention
and of the products. With the feature `emu` the example runs in the software
emulator of the SDK, whose cycle counts are not those of the device.

`examples/stream_probe.rs` measures the rate at which harts read f16 weights
from DRAM under each loading scheme of the `STREAM_PROBE` operator, from one
stream to one per hart, checking every product. `cols` (default 2048) sets
the bytes per stream (`32 cols`); `modes` restricts the sweep to a
comma-separated subset of `load`, `matvec`, `pipelined`, `touch`,
`companion`, `l2scp`, `tensor`, `tensor-pipelined`, `prefetch-l1`,
`prefetch-l2` and `prefetch-l3`:

```bash
cargo run --release -p et-llm-rs --example stream_probe -- $L/decode-rs [n_shires] [cols] [modes]
```

`examples/barrier_probe.rs` checks the device-wide barrier of programs on
1, 2, 4, .. shires: every worker must pass every barrier and, at each, read
the value that a worker of another shire wrote before it. It reports the
cycles per barrier and compares a program of EVICT phases with as many
EVICT launches:

```bash
cargo run --release -p et-llm-rs --example barrier_probe -- $L/decode-rs [n_shires]
```

`examples/divided_matvec.rs` divides matrix-vector products between two cards,
whose partial sums the host exchanges while a program runs on each, or between
one card and the host. It verifies the sums and reports the cost of an exchange
and the time against that of the undivided product:

```bash
cargo run --release -p et-llm-rs --example divided_matvec -- $L/decode-rs [first index] [second index]
```

`examples/attention_timing.rs` repeats an attention over 4000 positions, with
several prefetch configurations and idle times between launches, and reports,
for launches that take far longer than the others, how long each stage of the
workers took. `decode` reports the same of its own attentions when given the
same image. It needs an image built with the feature
`attention-timing`, from the root of the repository:

```bash
(cd et-llm-k-rs && cargo build --release --features attention-timing --target-dir target/attention-timing)
cargo run --release -p et-llm-rs --example attention_timing -- et-llm-k-rs/target/attention-timing/riscv64imac-unknown-none-elf/release/decode-rs [launches] [n_shires]
```

With the feature `attention-late-chunk` in place of `attention-timing`, one
chunk is started late in half of the launches, which shows whether the polling
of its flags by the other shires slows its computation. Launches with paused
polling, as in the ordinary image, must not stall; those with continuous
polling, kept for comparison, may: those of the image of commit 868641e do,
those of the present image have not.

The host-only unit tests run with `cargo test -p et-llm-rs`.

## Licence

Apache-2.0.
