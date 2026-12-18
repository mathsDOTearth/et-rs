# Changelog

All notable changes to `et-llm-rs` and `et-llm-k-rs` are documented here. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
the crates use [Semantic Versioning](https://semver.org/spec/v2.0.0/). The two
crates are released together and share a version, which is independent of the
version of the ET-SoC-1 SDK crates (`et-abi`, `et-rs`, `et-k-rs`).

## [Unreleased]

Version 0.2.0, requiring the SDK crates at 0.7.0. The launch arguments and the
workspace layout change, so `et-llm-rs` and `et-llm-k-rs` 0.2.0 must be used
together.

### Changed

- **`et-llm-k-rs`**: `attention-rs` divides the work by (query block, key
  block) pair rather than by item. Each worker takes a contiguous range of
  nearly equal size; an item whose key range straddles two or more workers is
  computed in pieces, whose unnormalised partial results (`OT`, `m`, `l`) are
  published through L3 behind an epoch flag and merged by the worker holding
  the item's last key block (`m' = max(m, m_c)`, rescaling both sides by
  `2^(m - m')` and `2^(m_c - m')`). Workers compute their published piece
  first, so no wait is circular. In 0.1.0 a causal launch with one item per
  Minion lasted as long as the last query block of a head, which visits every
  key block; the 32-head 512 x 512 causal case now gives each Minion 16.5
  pairs on average instead of up to 32. Non-causal launches whose items fit
  the Minions are partitioned exactly as before. A flag that does not arrive
  within 2^31 cycles makes the item's output NaN, and the kernel returns
  status 2.
- **`et-llm-rs`**: `AttentionArgs` gains `workers` and `epoch` (80 bytes);
  the per-Minion workspace grows by `head_dim + 3` lines for the published
  partial result and its flag (`ATTENTION_WORKSPACE_FIXED_LINES` is 55).
- **`et-llm-rs`**: `attention_args` takes the launch epoch, and rejects a zero
  epoch or `min_block_pairs_per_worker`.

### Added

- **`et-llm-rs`**: `abi::AttentionPartition`, `AttentionPiece` and
  `AttentionWorkerPlan`, the `no_std` partition arithmetic shared by the
  kernel and the host, with unit tests that run the whole schedule in an f64
  model against the exact softmax.
- **`et-llm-rs`**: `AttentionShape::min_block_pairs_per_worker` (default 4),
  `AttentionShape::workers`, `AttentionShape::block_pairs` and
  `attention::next_launch_epoch`.
- **Examples**: `attention` adds a causal case with one pair per worker and
  a non-causal case with more items than Minions, and reports the number of
  workers of each case.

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
