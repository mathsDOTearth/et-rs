# et-llm-k-rs

Transformer (LLM) operator kernels for the Esperanto **ET-SoC-1**, in pure
`no_std` Rust: the device side of [`et-llm-rs`](../et-llm-rs). The kernels are
written with [`et_kernel`](../et-k-rs) and share their launch-argument structs
with the host through `et_llm::abi` (`et-llm-rs` with
`default-features = false`).

## Kernels

- **`attention-rs`** (`src/bin/attention.rs`): fused scaled-dot-product
  attention with an online softmax. A work item is one head and one block of
  16 queries; for each block of 16 keys the kernel computes the transposed
  scores `K Q^T` with TensorFMA32, applies the causal mask on the diagonal
  block, updates the running row maximum and row sum and rescales the output
  accumulator with PS vector instructions (`FMAX.PS`, `FSUB.PS`, `FEXP.PS`,
  `FADD.PS`, `FMADD.PS`), and accumulates `V^T P^T` with a second TensorFMA32.
  Row-major V is transposed on load by TensorLoadTranspose32. The work is
  divided into tasks by `et_llm::abi::AttentionSchedule`, which keeps the
  Minions of a shire reading the same key blocks together (at step `t`, key
  block `t` or `n - t`), so that the shire's L2 cache shares K and V between
  them. Causal launches pair query blocks `p` and `n - 1 - p` in one task,
  the second visited in descending key order, and, when every Minion can
  take one, divide each pair between two Minions whose partial results are
  combined through L3. The host launcher is `et_llm::attention::attention`.

| Operation | Implementation |
|---|---|
| `Q K^T`, `P V` | TensorFMA32 |
| scaling by `scale * log2(e)` | `FMUL.PS`, once per query block |
| causal mask | `FADD.PS` of a 0 / -inf tile |
| row maximum, row sum | `FMAX.PS`, `FADD.PS` across registers |
| exponential | `FEXP.PS` (2^x) |
| rescaling of the running sum and output | `FMADD.PS` |
| normalisation | `FRCP.PS`, `FMUL.PS` |

- **`decode-rs`** (`src/bin/decode/`): the operators of a decoding step
  in one image, for one token or a batch of up to 128, selected by the operator code at the head of the
  arguments: matrix-vector products of f16, Q8_0, Q4_K and Q6_K matrices
  with an optional addend (bias or residual), split over columns and with
  an optional rolling L2 prefetch of the weights, matrix-matrix products over
  a batch in the same formats (TensorFMA32), RMS normalisation
  (cooperative within each shire for a single vector), RoPE fused with the
  KV cache append, SwiGLU, decode attention over an f32 or f16 KV cache (split
  over blocks of positions and combined by online softmax, the items of a
  GQA group in one shire, with an optional L2 prefetch of the keys and
  values), the short convolution and the delta rule of Gated DeltaNet layers
  with their recurrent state, output gates (SiLU or sigmoid, with an optional
  RMS normalisation by heads), the router of a mixture of experts, products by
  matrices that the router selects from an array, SwiGLU of several
  vectors with a scale for each, the normalisation, activation and gated sum
  of a residual of several streams (hyper-connections), the gate of an n-gram
  embedding and its injection into the streams through a dilated causal
  convolution, the block indexer of a sparse attention (block keys, scores
  and selection) and attention over the positions that it selects, cache
  eviction of uploaded weights, an `FCVT.PS.F16` probe, and a stream probe
  that measures weight-streaming rates under several loading schemes. The `PROGRAM` operator runs a table
  of these operators in one launch, separated, except between independent
  matrix-vector products, by a device-wide barrier
  built from the fast local barriers and credit counters of the shires
  (`src/bin/decode/barrier.rs`), which
  `BARRIER_PROBE` checks and times; worker 0 can record the cycles of
  each phase of the program, from its start to its exit from the barrier
  that follows it. The host launcher is
  `et_llm::decode::DecodeLauncher`.

## Build

The crate cross-compiles to `riscv64imac-unknown-none-elf` with the F
extension (`.cargo/config.toml`, identical to that of `et-k-rs`). The linker
script comes from `et-k-rs` through the build-script metadata
`DEP_ET_KERNEL_LINK_LD`; `build.rs` forwards it to the binaries and refuses to
build without the F extension (see "Kernels in your own crate" in the
`et-k-rs` README).

```bash
rustup target add riscv64imac-unknown-none-elf   # once
cargo build --release
# -> target/riscv64imac-unknown-none-elf/release/attention-rs, decode-rs
```

Build from inside this directory, so that Cargo finds `.cargo/config.toml`.

## Run

From the repository root, on hardware:

```bash
L=et-llm-k-rs/target/riscv64imac-unknown-none-elf/release
cargo run --release -p et-llm-rs --example attention -- $L/attention-rs
cargo run --release -p et-llm-rs --example decode -- $L/decode-rs
cargo run --release -p et-llm-rs --example stream_probe -- $L/decode-rs
cargo run --release -p et-llm-rs --example barrier_probe -- $L/decode-rs
```

## Publishing

As with `et-k-rs`, verification must use the device target, after `et-abi`,
`et-k-rs` and `et-llm-rs` are published:

```bash
cargo publish --target riscv64imac-unknown-none-elf   # from et-llm-k-rs/
```

## Licence

Apache-2.0.
