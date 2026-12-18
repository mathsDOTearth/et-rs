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
| `et_llm::abi` | always (`no_std`) | `AttentionArgs`, `ATTENTION_*` constants, workspace sizing, and `AttentionPartition`, the work partition shared by host and kernel. |
| `et_llm::attention` | `host` (default) | `AttentionShape`, `AttentionBuffers`, `VLayout`, `alloc_workspace`, `attention_args`, `next_launch_epoch`, `attention`. |

A kernel crate uses only the ABI, without `et-rs`:

```toml
et-llm-rs = { version = "0.2", default-features = false }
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
| `min_block_pairs_per_worker` | at least 1 (default 4); bounds the number of workers for small problems |

Q and O are `[batch_heads][seq_q][head_dim]` and K is
`[batch_heads][seq_kv][head_dim]`, all row-major `f32` at 64-byte-aligned
device addresses. The kernel also needs a workspace of
`attention_workspace_bytes(head_dim, n_shires)` bytes (`alloc_workspace`
allocates it), which may be reused between launches of the same `head_dim`
and shire count that do not run concurrently. `attention_args` checks every
constraint, including buffer extents and alignment, before anything is
launched.

The work is divided by (query block, key block) pair rather than by query
block, so a causal launch is balanced across the Minions: an item whose key
range straddles two workers is computed in parts and combined on the device
(see the [guide chapter](../docs/src/developer-guide/fused-attention.md#distribution)).
`AttentionShape::workers` reports the number of workers a launch will use.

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

## Example

`examples/attention.rs` runs single-tile, multi-block, causal, sharp-softmax
and `head_dim` 128 cases in both V layouts, and cases whose items are split
between workers, checks every output element against an f64 reference
(absolute tolerance 1e-4), and reports the worker count, cycles and GFLOP/s,
including for two 32-head, 512 x 512 throughput cases. On aifoundry3 the
non-causal case runs at about 1,040 GFLOP/s on 32 shires (see the
[guide chapter](../docs/src/developer-guide/fused-attention.md) for all
figures). From the repository root, on hardware:

```bash
( cd et-llm-k-rs && cargo build --release )
L=et-llm-k-rs/target/riscv64imac-unknown-none-elf/release
cargo run --release -p et-llm-rs --example attention -- $L/attention-rs [n_shires]
```

The host-only unit tests run with `cargo test -p et-llm-rs`.

## Licence

Apache-2.0.
