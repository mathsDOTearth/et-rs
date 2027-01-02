# Roadmap

This document records the plan for the two groups of crates in this
repository as of 2027-01-01: the SDK (`et-abi`, `et-rs`, `et-k-rs`, at 0.7.1)
and the transformer operators above it (`et-llm-rs`, `et-llm-k-rs`, at
0.13.0). Completed work is recorded in [CHANGELOG.md](CHANGELOG.md) and
[et-llm-rs/CHANGELOG.md](et-llm-rs/CHANGELOG.md).

The next major goal is Qwen 4 (Qwen4-35B-A3B) on the ET-SoC-1. The models,
their file formats and the order of work are in the
[roadmap of et-llama-rs](https://github.com/mathsDOTearth/et-llama-rs/blob/main/ROADMAP.md);
its milestones are cited below. Most of the kernel work falls to the et-llm
crates. The SDK needs no new feature for it: the uploads of 20.2 GB that
milestone 6 requires complete with 0.7.0. The corrections of 0.7.1 are
verified on hardware.

## Dependencies between the crates

- The SDK does not depend on the et-llm crates, and builds, tests and runs
  without them.
- Operators shared by several model families belong in the et-llm crates;
  model files, tokenisers, sampling and applications belong in et-llama-rs.
- A separate inference crate between the two is not planned until a second
  programme needs one; the reasons are given in the roadmap of et-llama-rs.

## SDK 0.7.1: corrections

Found by a review of the source on 2026-12-23. None had been observed on
hardware, and all concern errors, timeouts or early termination. Corrected on
2026-12-29, with a test of each against the in-memory transport; the examples
and the kernels of et-llm pass on the emulator, and the examples named below on
aifoundry3.

`et-rs`:

- [x] Completions left in the queue by an earlier process are discarded at
      opening, and command tags start from an arbitrary value. A command of an
      earlier process that is still running can complete later, and is then
      told apart by its tag, which is improbable rather than impossible to
      coincide. The vendor runtime sends an abort on every queue when it
      connects, which excludes it; that would also end the work of another
      process, and has not been adopted.
- [x] `Device::reset_device` after a DMA timeout: all commands are aborted and
      every buffer is unmapped before the node is closed.
- [x] Host memory is not released while a DMA may still access it, and a
      timeout of `Duration::MAX` is no limit.
- [x] A `PinnedBuffer` cannot outlive its `Device`.
- [x] `Device::reset_to` spares the arguments of a pending launch; a kernel
      cannot overwrite an allocation made between two kernels; an oversized
      argument payload reserves nothing.
- [x] Verification on aifoundry3 (2026-12-29): `hello`, `reset_test` (reset of
      the Compute Minions and of the ET-SoC-1), and `tensor_ext_test` before
      and after it. The reset after a DMA timeout itself cannot be provoked
      at will, and is covered by the in-memory test alone.

`et-k-rs`:

- [x] TensorIMA8A32 accumulates in TenC rather than in the FP registers.
- [x] The description of `b_in_mem`, and the wait that `tensor_store`
      requires before floating-point code.
- [x] `clear_tensor_error`, since `tensor_error` is never cleared by the
      hardware; verified on the emulator by `tensor_ext_test`.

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

## Several cards

The purpose is a model divided between the two cards of aifoundry1; the plan
of the application is in the roadmap of et-llama-rs. A kernel runs within one
card, so `et-k-rs` and the kernels of et-llm need no change for a division by
layers, and `Device::open` already takes the index of a card.

- [x] `Device::indices`, which lists the cards present (2026-12-29).
- [x] The `multi_card` example (verified on aifoundry1, 2026-12-29, ddb8977):
      two cards open in one process, their memories separate at equal device
      addresses. A launch on both takes 1701 us against 3328 us in turn, a
      ratio of 1.96. A handover through the host takes 63 to 65 us for 64
      bytes, 72 to 75 us for 32 KiB and 257 to 283 us for 512 KiB; pinned
      buffers are faster only at 4 MiB (1.57 against 1.88 ms). Each card
      transfers 7.8 to 7.9 GB/s alone and 7.1 to 7.8 GB/s with the other.
      The cards differ in memory: card 0 reports 34.27 GB of user DRAM and
      card 1 17.09 GB, so that a division must take the size of each card
      from `Device::dram_info`.
- [x] `et-llm-rs`: a decoder over a range of layers (2026-12-29), which takes a
      residual in place of a token and leaves one in place of the logits. The
      kernels are unchanged. et-llama divides a model with it (milestone 10 of
      its roadmap).
- [x] The `card_exchange` example: the latency of messages between kernels that
      run on two cards, carried by the host (aifoundry1, 2027-01-02, 2fe117a).
      A flag alone takes 61 us, and 1 KiB 91 us if flag and payload are read
      together. Each transfer takes about 30 us up to 32 KiB, and 44 to 48 us
      for 128 KiB. Messages of 8 KiB and more take longer (210 us for 8 KiB)
      because a single Minion writes and verifies the payload, at about 15 us
      per KiB; the transfers themselves take about 91 us for 8 KiB. A kernel
      that divides the payload among its Minions is expected to need 95 to
      125 us.
- [x] `et-llm`: a matrix-vector product divided between two cards by columns
      (operator EXCHANGE_SUM, `ExchangeLink`, example `divided_matvec`),
      verified on aifoundry1 (2027-01-02, fcadac4). The message buffers hold
      a value that no sum has until they are written, so that no flag is
      needed and an exchange takes one read and one write. The sums agree
      with those of the undivided product to within 2.7e-7. Time per product
      on 32 shires, in us (median of 21 launches of 32 products):

      | Format | Rows | Columns | One card | Half | Divided | Exchange | One card / divided |
      |---|---:|---:|---:|---:|---:|---:|---:|
      | Q8_0 | 1024 | 1024 | 42.6 | 33.9 | 70.9 | 37.0 | 0.60 |
      | Q8_0 | 2048 | 2048 | 90.9 | 57.6 | 125.1 | 67.6 | 0.73 |
      | Q8_0 | 2048 | 8192 | 268.2 | 150.2 | 207.5 | 57.3 | 1.29 |
      | Q4_K | 2048 | 2048 | 59.1 | 39.3 | 128.2 | 88.9 | 0.46 |
      | Q4_K | 2048 | 4096 | 94.3 | 58.9 | 119.8 | 60.9 | 0.79 |
      | Q4_K | 2048 | 8192 | 166.5 | 99.1 | 153.5 | 54.4 | 1.08 |
      | Q4_K | 2048 | 16384 | 308.2 | 166.6 | 235.0 | 68.4 | 1.31 |

      An exchange of 2048 values takes 54 to 68 us, with one value of 89 us
      whose cause is not known; with the host in place of the second card it
      takes 54 to 63 us. The division saves time where one card needs more
      than about 150 us, so that one exchange must serve several products.
- [x] `et-llm`: a decoder divided between two cards (`Decoder::with_exchange`,
      written 2027-01-02). Each card holds half of the heads and of the
      feed-forward elements of every layer, and the output projections of the
      layer are products whose partial sums are exchanged within the program.
      et-llama verifies it in two processes of the emulator, one per card,
      with a 2-layer hybrid model: the logits agree with those of one device
      to within 7e-7. On aifoundry1 (2027-01-02, 0fb2054) Qwen3.5 0.8B
      generates 67.8 tokens/s on two cards and 56.9 on one, with 48 exchanges
      per token of 60 to 70 us each, the wait for the other card included.
- [ ] Optional: messages written by the host directly into the DRAM of the
      other card through BAR0 (`resource0_wc` in sysfs), in place of a DMA
      command of about 30 us. Requires access rights to that file and a test
      of the coherence of such writes with the caches of the card.
- [ ] Transfers from card to card without the host (P2P DMA), if the handover
      through the host proves to matter. The driver and the firmware define
      the commands, but the driver admits them only between cards for which
      the kernel of Linux accepts the PCIe path. On aifoundry1 each card has
      its own root port of the processor, and the driver admits neither card
      (2027-01-02), so that the host has to carry the data there.

The emulator provides one device per process. The correctness of work on two
cards is verified with two such processes that pass the messages through a
socket, as the test `halves_agree_with_the_whole` of et-llama does; its speed is
measured only on hardware.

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

Published 2026-12-24 (tag et-llm-v0.10.0). The `decode` example passes on
hardware, and et-llama agrees with its host reference on Qwen3.5 0.8B
(2026-12-23) and 4B (2026-12-24), which it generates at 59.5 and 13.8
tokens/s.

Attention over 4000 positions (32:8, d 128) gave correct results in every
launch, but some launches took far longer than the 0.3M to 1.1M cycles of the
others: up to 192M (0.3 s at 600 MHz), with either cache format, with and
without prefetch. The stages recorded by the `attention_timing` example showed
one chunk computed late and every combination waiting for it. With one chunk
started late on purpose (feature `attention-late-chunk`, 2026-12-23), 20 of 48
launches with f32 caches stalled, for 320M to 795M cycles, when the waiting
workers polled its flags continuously, and none of 48 when they paused for
1024 cycles between polls; no launch stalled when the chunk was on time. The
polling therefore delays the shire that computes the late chunk. The same test
with f16 caches stalled in neither mode, although f16 launches had stalled
before, and what first makes a chunk late in an ordinary launch is not known.
Workers now pause between polls, for a time that grows with the wait up to
1024 cycles. On hardware (2026-12-24) this form left the cycles of the split
matrix-vector products and of attention unchanged, and gave no stall in 672
late launches over seven runs. Continuous polling, the control, did not stall
in those runs either (336 of its 672 late launches had f32 caches).

The image of commit 868641e was therefore run alternately with the present one
in one session (2026-12-24, two runs of each). With f32 caches it stalled in 42
of 192 launches under continuous polling, half of which were late, and in none
of 192 with the pause of 1024 cycles; the present image stalled in neither
mode. The card still shows the condition, so the difference lies in the image.
Which difference is not known: the continuous control was rewritten with the
pause, and the layout of the code changed. The stalls became more frequent with
the idle time before a launch (1, 1, 6 and 13 of 24 at 0, 20, 100 and 500 ms,
the same in both runs). At 500 ms they exceed the 12 late launches, so at least
one launch on time stalled in each run. The fixed pause is thus shown to
prevent the stalls; for the growing pause that is inferred, since no image that
stalls has been run with it. The remaining test is the image of 868641e with
its fixed pause replaced by the growing one.

- [x] A layer description whose parts differ in kind: the token mixer
      (attention or Gated DeltaNet, `TokenMixer`) now, and the feed-forward
      network (`FeedForward`, dense in this release, routed in 0.11.0). Both enums
      are open to further variants. The residual stream of 0.12.0 belongs to
      the whole model rather than to a layer, and will need a further change
      of `DecoderShape`.
- [x] Gated DeltaNet: the causal depthwise convolution with its state, the
      L2 normalisation of queries and keys, the update and read of a
      128 x 128 f32 state per value head, with one or two value heads per key
      head, and the gated output norm (SiLU or sigmoid).
- [x] A sigmoid gate on the output of attention.

### 0.11.0: mixture of experts (milestone 6, Qwen3.6-35B-A3B)

Published 2026-12-26 (tag et-llm-v0.11.0). The `decode` example passes on
hardware, and et-llama agrees with its host reference on Qwen3.6-35B-A3B Q4_K_M
(2026-12-26), with logits within 2.4e-5 over 45 positions, and generates 17.4
tokens/s.

The three operators passed the `decode` example on aifoundry3 on 2026-12-26
(9f87a2f), separately and as one program with the dimensions of Qwen3.6 (8 of
16 experts and the shared one): 371 k cycles for one mixture, of which about
40 k are the launch. The run showed that the split policy left the gate and up product of the experts, of exactly 512 row
groups, unsplit (177 k to 183 k cycles, against 141 k in two splits). The
policy now splits it (ce5c558, run the same day): 141 k to 151 k cycles
against 175 k unsplit, and 342 k for the mixture. Selection among 256 experts,
by one worker, costs about 27 k cycles more than among 15.

In Qwen3.6 the routed products take 23% of the phase cycles, at 51 to 65 bytes
per cycle, and the router, selection and combination a further 8%. The largest
item is the input projection of the Gated DeltaNet layers (24%, 80 bytes per
cycle).

- [x] Router: softmax over the experts, selection of the largest 8 and
      renormalisation, on the device.
- [x] Matrix-vector products whose matrices are chosen at run time from a
      packed array of constant stride, several in one phase, and the weighted
      sum of their outputs.
- [x] A shared expert scaled by a scalar gate.

### 0.12.0: Qwen 4 (milestone 7)

Complete; published 2026-12-28.

- [x] The residual stream of 4 branches: normalisation of each branch, a
      gating bottleneck of rank 256, their mean, and the weighted addition of
      the block output to each branch. Implemented with three operators and in
      the decoder; five phases read the residual in place of one. Verified on
      hardware (2026-12-26): two mixers of 4 branches of width 2048 with F16
      products take 301 k cycles in one program (57.5 bytes per cycle), about
      150 k per mixer. The Q8_0 products take 54 k cycles less per mixer when
      launched alone.
- [x] Injection of the n-gram embedding, whose rows the host supplies with
      each token. Implemented with two operators (the gate, and the addition
      with a dilated convolution over a ring of the latest 10 tokens) and in
      the decoder. The operators are verified on hardware (2026-12-26): the
      injection into 4 branches of width 2048, with a 10240 x 2048 Q8_0
      product, takes 222 k cycles as one program (100.4 bytes per cycle, the
      DRAM ceiling), once per token.
- [x] Agreement of et-llama with its host reference on Qwen4-35B-A3B Q4_K_M
      (2026-12-26), within 2048 tokens of context, where sparse attention
      reads every earlier token: logits within 2.2e-5 at the 24 positions
      compared, and 13.2 tokens/s. The 81 stream mixers take 22% of the phase cycles.
- [x] The block indexer of the sparse attention, and attention over the
      selected positions: three operators (the block keys and the query, the
      scores, the selection), a selection in the arguments of the attention,
      and the decoder. Verified on hardware (2026-12-28). Launched alone, the
      scores of 8192 blocks take 166 k cycles and the selection of 512 of them
      231 k, about 40 k of each being the launch. Within the programs of a
      prompt of 2328 tokens the three operators take 0.34 M cycles per token
      (0.6%). With 4 blocks selected the logits of et-llama lie within 1.5e-5
      of its host reference; with the 512 of the model, over that prompt, the
      greedy choices agree and the logits differ by at most 1.25, which the
      roadmap of et-llama-rs discusses.

### Afterwards: prompt processing (milestone 8)

- [x] Matrix-matrix products over a batch of up to 128 tokens
      (`DECODE_OPERATOR_MATMUL`), so that each weight is read once for the
      batch. The weights are converted to f32 once, in strips of 64 columns
      held in the L2 scratchpad, and multiplied by TensorFMA32. FMA16A32 and
      IMA8A32 are not used: they would round the activations to f16 or int8,
      and their higher rate is of no use while the products are limited by
      DRAM, which at 16 tokens the estimated demand of the f32 kernel still
      exceeds severalfold. Measured on aifoundry3 (2026-12-28, 3e848d3,
      prefetch lead 2048 bytes), as the cycles of the matrix-vector product
      and the factor by which those per token fall:

      | Product           | Matvec | 16 tokens | 32 tokens | 64 tokens |
      |-------------------|--------|-----------|-----------|-----------|
      | 1024 x 1024 Q8_0  | 60 k   | 11.3      | 17.8      | 23.6      |
      | 7168 x 1024 Q8_0  | 115 k  | 10.2      | 14.6      | 18.3      |
      | 1024 x 3584 Q8_0  | 83 k   | 10.6      | 16.1      | 21.3      |
      | 1024 x 1024 F16   | 69 k   | 12.1      | 19.5      | 26.6      |
      | 4096 x 4096 Q4_K  | 142 k  | 7.8       | 10.6      | 13.0      |
      | 1024 x 4096 Q6_K  | 85 k   | 10.1      | 15.0      | 20.0      |

      A further 16 tokens of the 7168 x 1024 product cost about 73 k cycles,
      against about 14 k of TensorFMA32 alone: beyond 16 tokens the kernel,
      and not DRAM, limits the rate, which leaves room for improvement.
- [x] The decoder over a batch (`Decoder::step_batch`): the products and SwiGLU
      for all tokens, the other operators once per token. Verified in the
      emulator and on aifoundry3 through et-llama (2026-12-28, 02ff89e): batches
      of 32 tokens raise the prompt rate of Qwen2.5 0.5B from 100.5 to 379.0
      tokens/s, of Qwen3.5 0.8B from 76.2 to 287.0, and of Qwen 4 from 14.4 to
      42.8. The roadmap of et-llama has the shares of the operators that
      remain once per token.
- [x] The delta rule and the smaller operators over a batch in one phase each
      (`BatchOperator`, 2026-12-28): one device-wide barrier for all the tokens,
      and the work of all of them divided between the workers. Bit-identical in
      the emulator to the operators for one token at a time, on one shire and on
      two, and on aifoundry3 (9e2cb52, 32 shires); the decoder uses them. For
      32 tokens the operators on model shapes take 2.5 to 16 times fewer cycles
      than one phase per token, and the delta rule 2.2 times fewer. With them,
      batches of 32 tokens evaluate prompts at 504.8 tokens/s with Qwen2.5
      0.5B, 438.9 with Qwen3.5 0.8B and 69.2 with Qwen 4; batches of 64 at
      578.6, 487.1 and 74.1.
- [x] The products of routed experts over a batch, grouped by expert
      (`DECODE_OPERATOR_ROUTED_MATMUL`, 2026-12-28): 49 % of the phase cycles
      of Qwen 4 at batches of 32 tokens before it. Each row group of each
      distinct matrix is one item, computed for every token that names the
      matrix; a sum over the slots is formed from partial sums in the
      workspace of the matrix-matrix products, after a device-wide barrier.
      The roadmap of et-llama has the measured number of tokens that share an
      expert. Verified in the emulator on one shire and on two, and on
      aifoundry3 (b6f8c07, 32 shires). With 8 matrices of 256 for each token,
      the cycles for one token and the factor by which those per token fall:

      | Q4_K products of the slots | One token | 16 tokens | 32 tokens | 64 tokens |
      |----------------------------|-----------|-----------|-----------|-----------|
      | 1024 x 2048, concatenated  | 147 k     | 2.1       | 3.2       | 5.1       |
      | 2048 x 512, summed         | 108 k     | 2.3       | 3.7       | 5.7       |

      Qwen 4 evaluates a prompt at 92.4 tokens/s in batches of 32 tokens, 106.1
      of 64 and 116.4 of 128, against 14.5 of one.
- [x] Attention over a batch in one phase (`DECODE_OPERATOR_ATTENTION_BATCH`,
      2026-12-28), each token over the cached positions up to its own, which
      covers queries appended to an existing cache (`seq_q < seq_kv`). It was
      49 % of the phase cycles of Qwen2.5 at batches of 64 tokens before it,
      22 % of those of Qwen3.5 and 7 % of those of Qwen 4. Consecutive items share
      their keys and values, which each worker invalidates once, so that they
      are read from L2 for all but the first tokens. Verified in the emulator
      on one shire and on two, and on aifoundry3 (85f4e88, 32 shires). Cycles
      per token in thousands, with one phase per token and with one phase for
      the batch in chunks of at least 4 blocks of 16 positions, as long as the
      records of the workspace require:

      | Query:key/value heads, width | Tokens, from position | One each | Batch |
      |------------------------------|-----------------------|----------|-------|
      | 14:2, 64                     | 32 from 513           | 44.9     | 7.7   |
      | 14:2, 64                     | 128 from 513          | 48.3     | 5.6   |
      | 14:2, 64                     | 32 from 1921          | 80.6     | 19.1  |
      | 8:2, 256                     | 32 from 513           | 73.3     | 19.0  |
      | 8:2, 256                     | 128 from 513          | 72.0     | 10.2  |
      | 8:2, 256                     | 32 from 1921          | 179.1    | 39.6  |
      | 16:2, 256                    | 32 from 513           | 78.7     | 26.9  |
      | 16:2, 256                    | 128 from 513          | 73.7     | 24.7  |
      | 16:2, 256                    | 32 from 1921          | 156.4    | 69.7  |

      The first rule gave no worker a second item and took up to 1.6 times the
      cycles of these divisions at long contexts (112.4 k in the last row).
      The present rule admits up to 4 items per worker
      (`attention_batch_chunk_blocks`); it selects the divisions of the table,
      but has not itself been run on hardware. Before that change, prompts
      were evaluated at these rates, the clock differing between runs:

      | Model             | Batch | Tokens/s | Cycles per token | Before    |
      |-------------------|-------|----------|------------------|-----------|
      | Qwen2.5 0.5B Q8_0 | 64    | 984.7    | 0.79 M           | 1.53 M    |
      | Qwen2.5 0.5B Q8_0 | 128   | 1333.3   | 0.85 M           | -         |
      | Qwen3.5 0.8B Q8_0 | 64    | 726.2    | 1.43 M           | 1.73 M    |
      | Qwen3.5 0.8B Q8_0 | 128   | 680.7    | 1.17 M           | -         |
      | Qwen 4 Q4_K_M     | 64    | 93.8     | 8.32 M           | 8.71 M    |
      | Qwen 4 Q4_K_M     | 128   | 126.4    | 7.61 M           | 8.03 M    |

      The cycles include 15 steps of generation. Those of a product limited by
      DRAM grow with the clock: the output projection of Qwen2.5 reads 108.8
      bytes per cycle at about 577 MHz and 85.8 at about 778, 63 and 67 GB/s.
- [ ] Speculative decoding (2026-12-28): `Decoder::step_trial` evaluates tokens
      of which the last can be withdrawn, and `Decoder::predict` evaluates the
      multi-token prediction layer of Qwen 4, which proposes them. Everything
      that a token writes at its own position is written again after its
      withdrawal. The state matrices of the delta rule are the exception: the
      kernel therefore keeps the factors of the latest updates, applies them to
      the outputs, and adds them to the matrices once the tokens are certain.
      This also gives one pass over the matrices per token in place of two.
      Verified in the emulator on one shire and on two (`deferred`), and on
      aifoundry3 (2026-12-28), where the text of Qwen 4 does not depend on the
      number of proposals; the roadmap of et-llama has the rates. A step of
      two tokens takes 1.4 to 1.5 times the cycles of one token. Two
      reductions were measured on aifoundry3 (2026-12-29). The proposals may
      be limited to the first tokens of the vocabulary, for which the layer
      reads a part of the output matrix (`Decoder::with_prediction`): 2.70 M
      cycles are saved per proposal with 53 % of the matrix. The products of a
      matrix that few tokens of a batch name may be those of the
      matrix-vector product, without the conversion of the weights for the
      tensor operations (`DecodeLauncher::set_routed_direct_tokens`). Median
      cycles of the products of 8 of 256 matrices of Q4_K, by the greatest
      number of tokens computed so and the prefetch lead in bytes:

      | Product       | Tokens | 0, 2048 | 1, 2048 | 1, 1024 | 1, 512 | 2, 512 |
      |---------------|--------|---------|---------|---------|--------|--------|
      | Concatenation | 2      | 350 k   | 361 k   | 349 k   | 352 k  | 312 k  |
      | Concatenation | 3      | 574 k   | 422 k   | 416 k   | 435 k  | 443 k  |
      | Concatenation | 4      | 663 k   | 585 k   | 598 k   | 617 k  | 608 k  |
      | Sum           | 2      | 227 k   | 171 k   | 164 k   | 163 k  | 163 k  |
      | Sum           | 3      | 292 k   | 246 k   | 241 k   | 234 k  | 209 k  |
      | Sum           | 4      | 368 k   | 294 k   | 273 k   | 267 k  | 253 k  |

      With one token and a lead of 2048 the two products together take 0.92,
      0.77 and 0.85 of the cycles at 2, 3 and 4 tokens, and one is therefore
      the default. The lead has little effect on the two together. At a lead of
      512, two tokens in place of one save a further 8, 3 and 3 %, and at a
      lead of 2048, in a second run, 10, 1 and 3 %. For batches of 16, 32 and 64
      tokens with 70 matrices the difference is within 1 %, and the default is
      therefore two.
- [x] Products of few items (2026-12-29): the stream mixers of Qwen 4 (272 x
      8192, 40 in f16 and 40 in Q8_0 for each token) are divided into 19 or 20
      splits, and thus occupy 323 or 340 of the 1024 workers, those of the
      first 11 shires. They read 55 and 44 bytes per cycle, so that the
      mixers as a whole take about 3.7 M of 54.8 M cycles more than at 90
      bytes per cycle. The partial sums of more than 8 splits are now combined
      in two levels, which makes narrower splits cheaper, and the items may be
      dealt over all shires (`DecodeLauncher::set_spread_matvec_items`,
      initially off). The `distributions` cases of the `decode` example
      measure both at several widths; the cost of the split policy
      (`MATVEC_COMBINE_COST_COLUMNS`) and the default distribution are to be
      set from them.
      Measured in isolation on aifoundry3 (2026-12-29, 8d89834, medians of 5
      runs, launch included): the distribution over all shires is within the
      spread of the runs or slower in every case, by 21 % for 2048 x 4096 in
      Q8_0, 9 % for 12288 x 2048 in Q8_0 and 33 % for 8192 x 256 in f16 with
      two splits. A limit of the rate per shire is therefore not what slows
      these products, and the distribution remains off. The 272 x 8192 product
      in f16 takes 99.6 k cycles with the present 432 columns per split,
      90.7 k with 320, 91.5 k with 192, 92.0 k with 160 and 89.4 k with 144,
      but 108.9 k with 256, for a reason not known; in Q8_0 78.3 k with the
      present 416 columns, and 74.3 to 75.6 k with 320 to 160. At about 9 k
      and 4 k cycles per product the 40 layers would save about 0.5 M cycles
      per token (1 %), not the 3.7 M above. Within whole tokens of Qwen 4
      (aifoundry3, 8d89834, 759 to 783 MHz) the token takes 54.0 and 54.5 M
      cycles with the former splits, 53.4 M with splits of 320 columns, 52.7 M
      with 192 and 52.9 M with 160, with the same text throughout. Of this the
      272 x 8192 products account for 0.4 to 0.6 M; the remainder is within the
      variation between runs. The split policy now estimates the two-level
      combination as such (`MATVEC_TWO_LEVEL_COMBINE_COST_COLUMNS`) and gives
      these products 208 columns in f16 and 256 in Q8_0. Matrix-matrix
      products, whose partial sums one worker adds, retain the former rule.
      Measured in whole tokens of Qwen 4 (aifoundry3, 9e5af0f, 2027-01-01),
      the new default takes 53.8 and 54.6 M cycles in two runs, and the former
      splits 53.8 M: the token as a whole does not gain measurably. The 272 x
      8192 products take 5 to 6 % fewer cycles in f16 and 8 to 9 % fewer in
      Q8_0, about 0.3 M per token together, but the 272 x 2048 products in
      f16, now in 8 splits of 256 columns, take 60.3 and 61.3 k against 51.6
      to 53.1 k with 208 columns and 53.0 k with 128, which costs about as
      much. The estimate for two levels is thus too high for this shape; a
      correction would be worth about 0.3 M cycles (0.6 %), less than the
      variation between equal runs (1.5 %). In single runs Qwen3.5 0.8B takes
      12.78 M against 12.96 M with the former splits, and Qwen2.5 0.5B 8.95 M
      against 8.98 M. The distribution over all shires was removed before the
      release of 0.13.0 (2027-01-01).
- [x] Claimed chunks (2026-12-29): compared with 95 bytes per cycle, the products
      of Qwen 4 lose 25 to 78 k cycles each, about 10 M of the 54 M of a token.
      Whether the cause is the slowest of the streams or a fixed cost of the
      phase is not established. `DecodeLauncher::set_matvec_pool` left the
      last columns of every split to be claimed, from counters in L3, by the
      workers that complete their own first, which can only recover the
      former. Verified in the emulator (group `pools` of the `decode` example);
      initially off. The counters used `amoaddg.d` and
      `amocmpswapg.d`, which no operation of the kernel had exercised
      on the device before; an earlier barrier of global atomic additions timed out
      intermittently there (2026-12-19), for a cause not found. A chunk lost
      in this way would end in NaN and `STATUS_COMBINE_TIMEOUT`, not in a wrong
      result. The function field of `amocmpswapg.d` is
      0x79, as in the assembler and the emulator; the page of the instruction in
      the PRM gives 0x71, which is `amomaxug.d`. A product whose splits are of unequal
      width, such as the stream mixers, had no pool.
      Measured on aifoundry3 (9e5af0f, 2027-01-01): every case of the group
      passes, and no chunk was lost. In isolation the unsplit 12288 x 2048 and
      9216 x 2048 products in Q8_0 gain up to 6 and 7 %, whereas 2048 x 4096 in
      Q4_K loses up to 23 % and 8192 x 256 in f16 up to 20 %. A token of
      Qwen 4 takes 58.2 M cycles with 25 % in one chunk, 59.2 M with 25 % in
      three and 58.8 M with 40 % in three, against 53.8 and 54.6 M without,
      with the same text: 7 to 10 % more. With one chunk the 12288 x 2048
      product falls from 360 to 297 k cycles, but the 64 x 2048 product joined
      to it rises from 11 to 87 k, so that the pair gains nothing. Claiming
      is therefore not a remedy for the loss, and was removed before the release
      of 0.13.0 (2027-01-01); commit 9e5af0f contains it.
- [x] Advance prefetch (2026-12-29): about 8 M of the 54.8 M cycles of a token
      of Qwen 4 pass in small phases during which DRAM is idle. A worker that
      has completed its part of such a phase may request the first weights of
      its part of the next matrix-vector product, up to 8 phases ahead, before
      it waits at the barrier (`DecodeLauncher::set_advance_prefetch_bytes`,
      initially 0). The 8 M are an upper bound of the saving; 3 to 5 % of the
      cycles is a guess. The results do not depend on it. On aifoundry3
      (2026-12-29, d7f05f7, Qwen 4, 127 steps of one token) no setting reduced
      the cycles: 53.1 M per token without requests, and 55.4, 55.4, 54.5 and
      56.7 M with 1024, 2048, 4096 and 8192 bytes. The mean clock varied from
      722 to 783 MHz between the runs, and the cycles of a phase limited by
      DRAM grow with the clock, so that differences of a few per cent are not
      established. Within a layer, however, the products that gained did so at
      the cost of those before them: with 8192 bytes the 2048 x 4096 Q8_0
      product took 65 k cycles in place of 116 k, but the 8192 x 256 product
      100 k in place of 35 k and that of 64 x 2048 in f16 87 k in place of
      17 k. Requests were then made after every phase, products included, and
      competed with the workers still computing. They are now made only after
      phases that read little from DRAM. This form is no better (8d89834):
      55.9 and 57.0 M cycles per token with 1024 and 4096 bytes, against 54.0
      and 54.5 M without. The products gain (8192 x 256 in f16: 21.7 k cycles
      in place of 72.8 k at 4096 bytes), but the small phases before them
      lengthen by more (stream sum 5.3 k to 43.3 k, scaled SiLU 2.9 k to
      46.9 k, SwiGLU 15.3 k to 67.5 k). The idle time of DRAM is not
      recovered in this way, and the option was removed before the release of
      0.13.0 (2027-01-01).
- [x] Joined matrix-vector products (2026-12-28): a generated token of Qwen 4
      reads about 2.7 GB, about 31 M cycles at 88 bytes per cycle, but its
      phases take 53 to 58 M. Part of the difference is due to products of
      fewer row groups than workers: the QKV product of 12288 rows has 768, and
      leaves 256 of the 1024 workers idle. Independent consecutive products
      now run without a barrier between them, each beginning at the worker
      after the last item of the preceding one. A saving of about 2 M cycles
      per token (4 %) was estimated. On aifoundry3 (`joined`, 32 shires) the
      projections of a Gated DeltaNet layer take 169 k cycles in place of
      210 k, those of an attention layer with its indexer 174 k in place of
      205 k, and the router with the shared expert 73 k in place of 94 k. In
      the device tests of et-llama a position of Qwen 4 takes 44.6 M cycles,
      after 46.3 to 48.1 M in earlier runs, and one with sparse attention
      45.1 M, after 48.1 to 49.4 M. In the profile of a generated token
      (prompt of 529 tokens) the QKV product and the write gate take 10.7 M
      cycles in place of 10.9 to 11.3 M in earlier runs, and the router with the
      shared expert 2.1 M in place of 2.6 M: a saving of about 1 M (2 %), half
      of the estimate. The three isolated figures above were taken with the
      weights evicted once per case, and thus partly cached. With an eviction
      before each run, as for the weights of a token, they are 333 k in place
      of 363 k, 278 k in place of 297 k and 91 k in place of 111 k
      (2026-12-29).
- [x] Joined products of routed experts (2026-12-28): the down projections of
      the routed experts add the output of that of the shared expert, and are
      joined to it by a flag for each output line. All of these products occupy
      every worker, so that only the barrier and the wait for the slowest
      worker are saved. Verified in the emulator on one shire and on two, and
      on aifoundry3 (2026-12-29, b0bb8f4, weights evicted before each run):
      the down projections take 120 k cycles joined and 131 k separate, and
      with a residual and an output of their own 124 k and 132 k; routed and shared gate and up
      projections 179 k in place of 187 k. In the profile of a generated token
      of Qwen 4 (prompt of 7 tokens, 127 steps) the down projections take
      4.24 M cycles in place of 4.74 M. The whole token does not gain: all
      phases take 54.76 M, after 54.58 M in the earlier run, and the rate
      remains 13.2 tokens/s. The routed gate and up projections, which follow
      the routing and are not joined, took 6.47 M in this run and 6.07 M in
      the earlier one. The isolated product is unchanged (147 k cycles), so
      that a variation between runs is probable but not established. The
      logits agree with the host reference (16 of 16 choices, largest
      difference 0.0008).
- [ ] Division of the attention of one token: on aifoundry3 (`divisions`)
      the automatic choice is within 5 % of the best of those measured, except
      for 16 heads of 256 over 500 positions (130 k cycles with chunks of two
      blocks, 114 k with one) and 32 heads of 128 over 2000 (202 k with four,
      181 k with six). A second run gives the same two exceptions (127 k
      against 114 k, and 231 k against 208 k). With selected blocks the
      automatic choice, which counts all positions rather than those
      selected, is up to 19 % dearer than chunks of three blocks (32 heads of
      128, 365 of 509 positions: 148 k against 125 k). The rule does not yet
      depend on the head dimension.
- [ ] Overlapping misses in the elementwise operators (2026-12-28): the
      normalisation of the streams (81 phases of 25.2 k cycles per token of
      Qwen 4) and the router (40 of 41 k) waited for memory once per line. They
      now use one strided cache operation per vector and prefetch their lines
      to L2, as do the sum of streams, SwiGLU and the gates. Launched alone on
      aifoundry3, where the launch accounts for most of the time, the effect
      is small: the normalisation of four streams with an addend takes 53.9 k
      cycles (58.5 k before), without one 50.8 k (50.5 k), that of 65 streams
      86.8 k (78.2 k), and the router 71.5 k (73 to 76 k). The cycles per phase
      within Qwen 4 remain to be measured, and decide the matter.

### Properties to preserve

- Generation is limited by DRAM bandwidth: about 100 bytes per cycle are
  measured, against a nominal 128 GB/s (213 bytes per cycle at 600 MHz).
- A matrix-vector phase takes at least about 20 k cycles on 1024 workers. The
  hybrid models hold more and smaller products per layer than Llama, so
  products should be merged into one phase where their inputs allow.
- A program holds at most 2048 phases; Qwen 4 is estimated at about 800.
- The Minion has no D extension: kernel images must contain no `fld` or
  `fsd`.
