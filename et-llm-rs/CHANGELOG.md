# Changelog

All notable changes to `et-llm-rs` and `et-llm-k-rs` are documented here. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
the crates use [Semantic Versioning](https://semver.org/spec/v2.0.0/). The two
crates are released together and share a version, which is independent of the
version of the ET-SoC-1 SDK crates (`et-abi`, `et-rs`, `et-k-rs`).

## [Unreleased]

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

[Unreleased]: https://github.com/mathsDOTearth/et-rs/compare/et-llm-v0.1.0...HEAD
[0.1.0]: https://github.com/mathsDOTearth/et-rs/releases/tag/et-llm-v0.1.0
