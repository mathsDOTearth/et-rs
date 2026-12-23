# Roadmap

This document records the plan for the two groups of crates in this
repository as of 2026-12-23: the SDK (`et-abi`, `et-rs`, `et-k-rs`, at 0.7.0)
and the transformer operators above it (`et-llm-rs`, `et-llm-k-rs`, at
0.9.0). Completed work is recorded in [CHANGELOG.md](CHANGELOG.md) and
[et-llm-rs/CHANGELOG.md](et-llm-rs/CHANGELOG.md).

The next major goal is Qwen 4 (Qwen4-35B-A3B) on the ET-SoC-1. The models,
their file formats and the order of work are in the
[roadmap of et-llama-rs](https://github.com/mathsDOTearth/et-llama-rs/blob/main/ROADMAP.md);
its milestones are cited below. Most of the kernel work falls to the et-llm
crates. The SDK needs no new feature for it, but the corrections of 0.7.1
should precede the uploads of about 20 GB that milestone 6 requires.

## Dependencies between the crates

- The SDK does not depend on the et-llm crates, and builds, tests and runs
  without them.
- Operators shared by several model families belong in the et-llm crates;
  model files, tokenisers, sampling and applications belong in et-llama-rs.
- A separate inference crate between the two is not planned until a second
  programme needs one; the reasons are given in the roadmap of et-llama-rs.

## SDK 0.7.1: corrections

Found by a review of the source on 2026-12-23. None has been observed on
hardware, and all concern errors, timeouts or early termination.

`et-rs`:

- [ ] Completions left in the queue by an earlier process can be accepted as
      those of the present one, since command tags start from 0 in both.
- [ ] `Device::reset_device` fails after a DMA timeout: the buffer retained
      for safety keeps the device node open, and the driver then refuses the
      reset.
- [ ] Host memory can be released while a DMA may still access it: when a
      `Device` is dropped soon after `launch_async`, and when a timeout of
      `Duration::MAX` panics after the command has been submitted.
- [ ] A `PinnedBuffer` can be dropped after its `Device`, since the type has
      no `Drop` implementation for the compiler to check. On the emulator
      this is a use after free.
- [ ] `Device::reset_to` allows a later launch to overwrite the arguments of
      a pending one; kernels with mixed link addresses can overwrite a live
      allocation; an argument payload that exceeds the size limit leaves its
      slot unusable.

`et-k-rs`, documentation and contracts; the published kernels are unaffected:

- [ ] TensorIMA8A32 accumulates in TenC rather than in the FP registers.
- [ ] The description of `b_in_mem`, and the wait that `tensor_store`
      requires before floating-point code.
- [ ] `tensor_error` is never cleared, so that an earlier error can be
      attributed to a later operation.

The unreleased `launch_cost` example and the corrected `LaunchTiming`
documentation are included in this release.

## SDK 0.8.0: features

None of these is required for Qwen 4.

- [ ] Cooperative tensor loads, by which the Minions of a shire share one
      read. The PMU has events for them, but the programming model is not
      established (questions below).
- [ ] The convolution CSRs (PRM Chapter 9), with a hardware test in the
      manner of `tensor_ext_test`. The short convolution of Qwen 4 is
      depthwise with kernel 4 and is served by the PS unit.
- [ ] Channels in the manner of CSP, within the existing three crates: a
      channel descriptor in `et-abi`, send and receive in `et-k-rs`, and the
      assignment of shires to pipeline stages in `et-rs`. The channel
      benchmark recommends L2 within a shire and L3 between shires.

Questions for the development team of the platform:

1. Cooperative loads: the CSRs, the initiating hart, the completion signal
   and the scope (shire or device).
2. Whether the convolution operations are enabled in production firmware.
3. Whether kernels can run concurrently on disjoint sets of shires.

## et-llm

Each release serves one milestone of et-llama-rs. A release is made once its
operators agree with a host reference in the `decode` example and with
llama.cpp through et-llama.

### 0.10.0: hybrid layers (milestone 5, Qwen3.5)

Complete but for publication: the `decode` example passes on hardware, and
et-llama agrees with its host reference on Qwen3.5 0.8B (2026-12-23), which
it generates at 59.5 tokens/s.

One observation is open. Attention over 4000 positions (32:8, d 128) gives
correct results in every launch, but some launches take far longer than the
0.3M to 1.1M cycles of the others: up to 126M (0.2 s at 600 MHz) with an f16
cache in one run of the example, and up to 39M with an f32 cache in the next,
with and without prefetch. No other shape is affected. The cause is not
known. The `attention_timing` example, with an image built with the feature
`attention-timing`, records the durations of the computation, publication and
waits of every worker. In 800 consecutive launches under the default prefetch
no launch stalled, whether the workers polled the flags continuously or with
a pause, so continuous polling alone does not cause the stalls. With
the prefetch configurations of `decode` and idle times of up to 500 ms before
a launch, one launch in 384 stalled, for 192M cycles (f16, continuous
polling): the longest computation and the longest write-back were both in
shire 5, and every combination waited for chunk 5, whilst single polls
remained short. One explanation, not yet tested, is that the workers waiting
for a late chunk, all polling lines of equal low address bits, delay the
memory accesses of the shire that computes it. The feature
`attention-late-chunk` tests it by starting one chunk late.

- [x] A layer description whose parts differ in kind: the token mixer
      (attention or Gated DeltaNet, `TokenMixer`) now, and the feed-forward
      network (`FeedForward`, dense at present, routed in 0.11.0). Both enums
      are open to further variants. The residual stream of 0.12.0 belongs to
      the whole model rather than to a layer, and will need a further change
      of `DecoderShape`.
- [x] Gated DeltaNet: the causal depthwise convolution with its state, the
      L2 normalisation of queries and keys, the update and read of a
      128 x 128 f32 state per value head, with one or two value heads per key
      head, and the gated output norm (SiLU or sigmoid).
- [x] A sigmoid gate on the output of attention.

### 0.11.0: mixture of experts (milestone 6, Qwen3.6-35B-A3B)

- [ ] Router: softmax over the experts, selection of the largest 8 and
      renormalisation, on the device.
- [ ] Matrix-vector products whose matrices are chosen at run time from a
      packed array of constant stride, several in one phase, and the weighted
      sum of their outputs.
- [ ] A shared expert scaled by a scalar gate.

### 0.12.0: Qwen 4 (milestone 7)

- [ ] The residual stream of 4 branches: normalisation of each branch, a
      gating bottleneck of rank 256, their mean, and the weighted addition of
      the block output to each branch.
- [ ] Injection of the n-gram embedding, whose rows the host supplies with
      each token.
- [ ] The block indexer of the sparse attention, and attention over the
      selected positions.

### Afterwards: prompt processing (milestone 8)

- [ ] Matrix-matrix products over a batch of tokens (FMA16A32, IMA8A32), so
      that each weight is read once for the batch, and prefill attention with
      `seq_q < seq_kv` under causal masking. The operators above should
      accept a token count from the outset, with one the only value supported
      at first.

### Properties to preserve

- Generation is limited by DRAM bandwidth: about 100 bytes per cycle are
  measured, against a nominal 128 GB/s (213 bytes per cycle at 600 MHz).
- A matrix-vector phase takes at least about 20 k cycles on 1024 workers. The
  hybrid models hold more and smaller products per layer than Llama, so
  products should be merged into one phase where their inputs allow.
- A program holds at most 2048 phases; Qwen 4 is estimated at about 800.
- The Minion has no D extension: kernel images must contain no `fld` or
  `fsd`.
