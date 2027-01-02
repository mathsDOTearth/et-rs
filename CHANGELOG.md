# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0/). The three crates
(`et-abi`, `et-rs`, `et-k-rs`) are released together and share a version.
The optional `et-llm-rs` and `et-llm-k-rs` crates have their own version and
are recorded in [`et-llm-rs/CHANGELOG.md`](et-llm-rs/CHANGELOG.md).

## [Unreleased]

### Added

- **`et-rs`**: the `card_exchange` example measures the latency of messages
  exchanged between two cards whilst a kernel runs on each, with the host
  carrying flag and payload by DMA, and reports the cards between which the
  driver admits P2P DMA. With one card the host answers the messages.

## [0.7.1] - 2026-12-29

Corrections of errors, timeouts and early termination, verified on aifoundry3
with `hello`, `reset_test` and `tensor_ext_test`.

### Added

- **`et-rs`**: `Device::indices` (and `IoctlTransport::indices`) lists the
  cards present, from the nodes `/dev/et{index}_ops`.
- **`et-rs`**: the `multi_card` example opens several cards in one process,
  verifies that their memories are separate and that launches on them run
  simultaneously, and measures the transfer from card to card through the
  host and the transfer rate of each card alone and with the others.
- **`et-rs`**: the `launch_cost` example separates the cost of a launch of
  the empty `null-rs` kernel into the device's execution time, by shire
  count, and the host round trip, and measures chains of dependent queued
  launches (`launch_async` with `BARRIER`) at depths 1 to 32: the wall time
  per launch and the device gap between consecutive launches.
- **`et-k-rs`**: `tensor::clear_tensor_error`. The register accrues errors and
  the hardware never clears it, so an error could be attributed to a later
  operation. The `tensor-ext-test` kernel verifies the recording and the
  clearing of an error, and the `tensor_ext_test` example also runs on the
  emulator (`--features emu`).

### Changed

- **`et-rs`**: a `PinnedBuffer` must be dropped before its `Device`, which the
  compiler now verifies. The reverse order was a use after free on the
  emulator.
- **`et-rs`**: dropping a `Device` with a DMA in flight waits for its
  completion for up to 1 s.
- **`et-rs`**: the `device_info` example reports every card present rather than
  card 0.

### Fixed

- **`et-rs`**: completions left in the queue by an earlier process are
  discarded when a device is opened, and the command tags of each `Device`
  begin at an arbitrary value. Formerly such a completion could be accepted as
  that of a command of the present process.
- **`et-rs`**: `Device::reset_device` after a DMA timeout. The buffers of the
  failed transfer kept the device node open, and the driver refused the reset.
  The firmware is now asked to abort all commands, and every buffer is
  unmapped before the reset.
- **`et-rs`**: a host buffer that a failed transfer may have left in use is
  retained by the `Device` until the completion arrives, in place of a
  permanent leak, and dropping a `Device` no longer releases arguments that a
  DMA is still reading.
- **`et-rs`**: a timeout of `Duration::MAX`, or any beyond the range of the
  clock, imposes no limit. Formerly it caused a panic after the command had
  been submitted.
- **`et-rs`**: `Device::reset_to` spares the arguments of a launch in flight,
  and ignores a mark ahead of the allocator.
- **`et-rs`**: `Device::load_kernel` rejects an image that overlaps an
  allocation made between two earlier kernels.
- **`et-rs`**: launch arguments beyond the size limit are rejected before
  device memory is reserved for them.
- **`et-k-rs`**: the documentation of the tensor operations. TensorIMA8A32
  accumulates in TenC; `b_in_mem` selects the TenB register file; no
  floating-point code may run between `tensor_store` and the wait for it; and
  the bits of `tensor_error` are listed.
- **`et-rs`**: the documentation of `LaunchTiming`. `start_ts` is the time at
  which the firmware fetched the batch of commands containing the launch, not
  its dispatch; the kernel is dispatched at `start_ts + wait_dur`.
- **`et-rs`** (feature `emu`): the emulator transport reports the 32 compute
  shires that it emulates, in place of shire 0 alone, so that
  `Device::topology` admits kernels on several shires.

## [0.7.0] - 2026-12-18

This release is 0.7.0 rather than 0.6.4 because it changes public items in a
way that Cargo treats as incompatible:

- **`et-k-rs`**: `tensor::tensor_load_l2` takes `start: u32` instead of `u8`.
- **`et-abi`**: `CacheTestArgs` gains `op`, and `TensorExtTestArgs` gains
  `l2_source` and `b_fp16_rows`; struct literals must set the new fields.
- **`et-abi`**: `TENSOR_EXT_TEST_OUT_STRIDE` grows from 192 to 448.
- **`et-k-rs`**: `cache::CacheDest` is now defined in `cache_encoding` and
  re-exported from `cache`; paths through `cache` are unchanged.

The fused attention kernel planned for 0.7.0 ships alongside it as the first
release (0.1.0) of the new `et-llm-rs` and `et-llm-k-rs` crates, which depend
on this SDK but are not depended on by it. Cooperative tensor loads and the
convolution CSRs move to 0.8.0.

### Added

- **`et-k-rs`**: `null-rs`, an empty kernel for measuring fixed launch overhead.
- **`et-k-rs`**: `simd::fexp_ps`, `simd::flog_ps` and `simd::frcp_ps` wrap the
  native PS transcendentals `FEXP.PS` (2^x), `FLOG.PS` (log2 x) and `FRCP.PS`
  (1/x), applied in place to one register. `simd::load_ps` and
  `simd::store_ps` wrap the full-width, unmasked `FLQ2`/`FSQ2`, which also
  allow a scratch register to be spilled over a full 16-row C tile.
- **`et-k-rs`**: `ps-math-test-rs`, and in `et-abi` its `PsMathTestArgs` and
  `PS_MATH_OP_*` operation codes: applies one of the transcendentals, or a
  plain FLQ2/FSQ2 copy, to an input array in grid-stride units of one cache
  line.
- **Examples**: `ps_math_test` verifies the copy bit-exactly, then measures
  each transcendental against an f64 reference over its special values, a
  strided sample of the whole f32 bit space and a domain sample: it reports
  the maximum error and an error histogram in ULP, checks the PRM special
  cases bit-exactly, and fails if any lane exceeds a per-function regression
  limit. On aifoundry3 the PRM's 1 ULP bound held only for `FRCP.PS`
  (0.998 ULP); `FEXP.PS` reached 1.31 ULP and `FLOG.PS` 2.38 ULP. The limits
  are 1.5, 2.5 and 1.0 ULP, and lanes above 1 ULP are reported separately.
- **`et-k-rs`**: `simd::fadd_ps`, `fsub_ps`, `fmul_ps`, `fmax_ps`, `fmin_ps`
  and `fmadd_ps`, which take their register numbers as const generic
  parameters and compile to a single PS instruction each, and
  `simd::load_c_tile`/`store_c_tile`, which move the 16-row TensorFMA32 result
  (`C_TILE_BYTES`, 1 KiB) between f0..f31 and memory. `FDIV.PS` is not
  wrapped, since it traps to M-mode emulation.
- **`et-k-rs`**: `tensor::tensor_load_transpose32` and its encoding
  `tensor_encoding::tensor_load_transpose32_xs` (TensorLoad transform
  `0b111`): reads `rows + 1` fp32 values from each of sixteen memory rows and
  writes element `j` of every row to line `start + j`.
- **`et-k-rs`**: `ps-math-test-rs` also applies the PS arithmetic
  instructions, selected by the new `et-abi` codes `PS_MATH_OP_ADD`,
  `_SUBTRACT`, `_MULTIPLY`, `_MAXIMUM`, `_MINIMUM` and `_MULTIPLY_ADD` (4 to
  9). Each unit holds eight operand pairs; both operand orders are computed,
  and `FMADD.PS` computes `a * a + b` and `b * b + a`.
- **Examples**: `ps_math_test` checks the six arithmetic operations bit-exactly
  against a host model of the PRM semantics (round to nearest even, subnormal
  operands read as signed zero, results below 2^-126 before rounding flushed to
  signed zero, `FMAX`/`FMIN` as maximumNumber/minimumNumber with -0 < +0),
  over every ordered pair of special values and 2^20 sampled pairs weighted
  towards cancellation, nearby exponents and the underflow threshold. Any NaN
  is accepted where a NaN is expected, and it reports the NaN patterns
  observed. Host unit tests of the model run with
  `cargo test -p et-rs --example ps_math_test`. On aifoundry3 all 2,098,504
  lanes of each instruction matched; `FMAX.PS` and `FMIN.PS` read subnormal
  operands as zero in every lane where that changed the result.
- **`et-k-rs`**: `links = "et_kernel"`, with build-script metadata giving the
  kernel linker script and whether FP registers are enabled. A kernel crate
  outside this repository that depends on `et-k-rs` reads them as
  `DEP_ET_KERNEL_LINK_LD` and `DEP_ET_KERNEL_FP_REGISTERS` in its own
  `build.rs`; the README and the guide describe the set-up.
- **`et-k-rs`**: `channel-bench-rs`, and in `et-abi` its `ChannelBenchArgs`
  with the buffer and results layout constants and `CHANNEL_STATUS_*` codes:
  a ping-pong between the primary harts of two Minions through device memory.
  Each message and its flag are written back (`flush_va`) to one chosen level,
  L2, L3 or DDR; the receiver invalidates (`evict_va`) the flag before every
  poll and the payload before reading it, to a separately chosen level. Flags
  carry a per-launch epoch, and every wait has a timeout; the results header
  records the message awaited and the flag value last read.
- **Examples**: `channel_bench` sweeps Minion placement (same neighbourhood,
  same shire, adjacent and far shires), cache levels and payload size (flag
  only to 64 KiB), verifies every payload word in both directions, and
  reports the minimum, median, 90th percentile and maximum round-trip time,
  the sender's cost and the one-way bandwidth. Within a shire it runs the
  level pairs L2, L3/L2, L2/L3, L3 and DDR; between shires, L3 and DDR. A
  failed run reports both Minions' state and the final flag values in DDR.
  On aifoundry3 L2 is the fastest level within a shire (median flag round
  trip 0.80 us, about 100 MB/s one way for 64 KiB).
- **`et-k-rs`**: the `channel-bench-rs` timeout uses a saturating difference
  of `hpmcounter3` reads. When reads are less than 128 cycles apart, as in
  polls that evict to L2, the counter can read below an earlier read, even
  with the RTLMIN-6496 workaround. The wrapping difference then ended the
  wait at once, which earlier made invalidation to L2 appear to stall.
- **`et-rs`**: `Device::set_staging_capacity`, `Device::staging_capacity` and
  `DEFAULT_STAGING_CAPACITY` (16 MiB) control the combined size of the
  persistent DMA staging buffers.
- **`et-rs`**: `PinnedBuffer`, a caller-held host buffer that the device
  accesses directly by DMA, allocated with `Device::alloc_pinned` and
  transferred with `Device::memcpy_h2d_pinned`/`memcpy_d2h_pinned` (and their
  `_opts` variants). Data is produced and consumed in place, removing the host
  staging copy; on aifoundry3 a 64 MiB pinned transfer takes about 8.5 ms
  against about 11.9 ms staged. A buffer is tied to the device that created
  it; if a transfer fails with DMA possibly in flight, its mapping is leaked
  and it becomes empty.
- **Examples**: `bench` reports host-side baselines: the device's DMA limits,
  DMA staging-buffer allocation and host copy cost, launch latency (one shire,
  all shires, with and without staged arguments) and
  `memcpy_h2d`/`memcpy_d2h` latency and throughput from 64 B to 64 MiB, each
  size verified by a round trip, followed by the same sizes through pinned
  buffers. An optional third argument sets the staging capacity in MiB.
- **`et-k-rs`**: `tensor_encoding`, compiled for every target, holds the
  xs-operand builders of the tensor instructions: `tensor_load_xs`,
  `tensor_load_interleave16_xs`, `tensor_load_b_xs`, `tensor_load_l2_xs`,
  `tensor_store_xs`, `tensor_store_from_scp_xs`, `tensor_send_xs`,
  `tensor_recv_xs` and `load_stride_operand`, together with `fma32_xs`,
  `fma16a32_xs`, `ima8a32_xs`, `TensorEvent` and `ReduceFunct`. The `tensor`
  wrappers call them, so that each encoding is checked on the host against
  the PRM field tables, including two cross-checks against the emulator's
  decode of `TensorLoadL2Scp` and `TensorLoadInterleave16`. All items remain
  reachable through `tensor`.
- **CI**: the kernels job runs the `et-k-rs` library tests on the host target
  (`cargo test --lib --target x86_64-unknown-linux-gnu`).
- **`et-k-rs`**: `tensor-ext-test` gains two subtests. Subtest 4 loads
  three lines into the top of the shire's L2 scratchpad with
  `tensor_load_l2` and reads them back with ordinary loads at
  `scp_shire_base(shire) + 64 * line`. Subtest 5 loads a plain row-major fp16
  B matrix from a 32-byte-aligned, not 64-byte-aligned, address with
  `tensor_load_interleave16` and multiplies it with `tensor_fma16a32` with
  `tenb` clear. In `et-abi`, `TENSOR_EXT_TEST_L2_ROWS`.
- **Examples**: `tensor_ext_test` verifies the two new subtests. The L2
  source data is derived from the clock on every launch, so that stale
  scratchpad contents cannot pass; the interleave16 input is surrounded by
  guard values, so that a misaligned read produces a wrong product.

### Fixed

- **`et-rs`**: the argument DMA of a launch no longer carries `BARRIER`.
  Previously it waited for every earlier command on its submission queue, so
  a launch made with `without_barrier()` and arguments in fact waited for all
  prior work to finish, and could exceed its timeout without ever being
  queued. The launch's own `BARRIER`, when set, still orders it after its
  argument DMA. Arguments are now written by a single DMA command, and
  arguments too large for one command return `Error::Limit`.
- **`et-k-rs`**: `trace_str` wrote through the trace control block
  whenever its buffer address was non-zero, even when the launch had not
  configured tracing. On such a launch the firmware sets the control block's
  `enable` to `TRACE_DISABLE` but leaves the buffer address unchanged
  (`pre_kernel_setup` and `Trace_Init_UMode` in the et-platform
  WorkerMinion runtime), so the address was whatever an earlier launch had
  left there. On aifoundry3, `reset_test` launched `reduce-rs` without
  tracing and the launch ended in an exception on shire 0, whose hart 0
  writes the trace line, once after a CM reset and once after a full reset.
  `trace_str` now writes nothing unless `enable` is `TRACE_ENABLE` and string
  events are selected in `event_mask`, as the SDK's `Trace_String` also
  requires (its log-level filter has no counterpart, since `trace_str` takes
  no level).
  `reset_test` now passes all four steps, and the traced `reduce` and `hello`
  examples still produce their trace lines.

- **`et-k-rs`**: `timestamp` could return a value exactly 128 cycles low. A
  read of `hpmcounter3` within about 10 cycles after the counter passes a
  multiple of 128 can combine the new bits 6:0 with the previous bits 63:7;
  the RTLMIN-6496 workaround of four reads does not prevent this. `timestamp`
  now issues a single read and repeats it whilst bits 6:0 are below 16 (at
  most 16 cycles). On aifoundry3 this gave no decreases in 14 x 10^6 reads,
  against about 6 x 10^5 for a single read (`repro/hpmcounter-backwards`).
  The repetition stops after `TIMESTAMP_MAX_READS` (32) reads and returns
  the last value, so `timestamp`, and with it `trace_str`, cannot hang when
  `hpmcounter3` does not count cycles. `pmu_read` remains a raw read.
- **`et-rs`**: a DMA command failing within a transfer that needs several
  commands could leave the device using a buffer the host had reused. The
  commands awaited by one batch were all removed from the pending list before
  the first was awaited, so on failure the later ones were neither awaited nor
  abandoned. Their tags then stayed reserved indefinitely, and a failing
  status (`Error::Device`) returned the staging or pinned buffer for reuse
  whilst their DMA could still be in flight. Commands not yet awaited now
  remain pending, so they are abandoned and the buffer is leaked. The same
  applied to the argument DMA of a launch.
- **`et-k-rs`**: `tensor::tensor_load_l2` encoded the starting line at xs
  bits 58:53, the TensorLoad position. TensorLoadL2Scp takes line-index bits
  16:2 at bits 62:48 and bits 1:0 at bits 5:4 (PRM Section 9.3.2), so any
  non-zero `start` addressed the wrong line. `start` is now a `u32` (17-bit
  index). The documentation described a prefetch into the L2 cache; the
  instruction writes the L2 scratchpad, bypassing L1 and the L2 cache.
- **`et-k-rs`**: `tensor::tensor_load_interleave16` masked the address to
  bits 47:6, but its ADDR field holds bits 47:5, so a 32-byte-aligned address
  was rounded down by 32 bytes. Its documentation now gives the 32-byte
  alignment, the `2 * rows + 2` memory rows read, and the B-matrix layout of
  `tensor_fma16a32` that the instruction produces.
- **`et-rs`**: `load_kernel` accepted an ELF image with no `PT_LOAD` segment,
  skipping the entry-point check and returning an entry address at which
  nothing had been loaded. Such an image is now rejected with `Error::Elf`.
- **`et-rs`**: `load_kernel` now rejects an image whose `e_flags` select the
  double- or quad-float ABI, for example a `riscv64gc` build. Such a kernel
  saves registers with `fsd`/`fld`, which the Minion does not implement, and
  previously failed only at launch with `EXCEPTION`.
- **`et-rs`**: a launch with arguments, `without_barrier` and no per-launch
  timeout awaited its argument DMA without limit, whereas the launch itself
  falls back to the device default timeout. Both now use the same limit.
- **`et-k-rs`**: `channel-bench-rs` recorded its round-trip and sender
  samples as wrapping differences of `timestamp` reads. A counter read below
  an earlier one would then give a sample of about 2^64 cycles; the
  differences now saturate.
- **Examples**: `reset_test` launched the reduction on every present shire
  with `n_harts` equal to their total hart count. `reduce-rs` numbers harts by
  global id, so with a gap in the present mask the slices assigned to the
  missing ids were never summed and the test reported a false mismatch. It
  now launches on the run of present shires that begins at shire 0, and fails
  with a clear message if shire 0 is absent.
- **Tests**: `elf_real` read the kernel from a path that no longer exists, so
  it always skipped and passed. It now loads the `hello-rs` kernel built by
  `et-k-rs`; with `ET_RS_REQUIRE_KERNEL_ELF` set, an absent kernel is a
  failure, and the CI kernels job sets it after building.
- **Tests**: `blas::validates_zero_shires` constructed an error and checked
  its own message, without calling `sgemm`. It is replaced by a device-mock
  test that calls `sgemm` with a zero dimension, `n_shires` of 0 and 64,
  unsupported scaling, an unaligned pointer and an unaligned leading
  dimension, and checks that each is rejected before any command is issued.
  The device-mock launch tests construct their kernel handle directly instead
  of loading a segment-free ELF.

### Changed

- **`et-k-rs`**: the pure `evict_va`/`flush_va` encodings (`CacheDest`,
  `cache_op_value`, `line_count`) move into a new `cache_encoding` module that
  compiles on every target, so their unit tests run under a host
  `cargo test`. They previously lived in the RISC-V-only `cache` module, whose
  tests therefore never ran, and rebuilt the encoding inside the test rather
  than calling the code under test. `cache_op_value` masks each field to its
  width; the values issued for valid arguments are unchanged.
- **`et-k-rs`**: `tensor_encoding::load_stride_operand` discards stride bits
  5:0, so that an unaligned stride can no longer set the wait-event ID bit.
- **`et-rs`**: a timeout waiting for a CM reset response is reported as
  "CM reset response" rather than "DMA completion".
- **`et-rs`**: DMA transfers reuse host staging buffers held by the `Device`
  instead of mapping and unmapping a fresh driver buffer on every call, which
  measured about 0.1 ms per MiB on hardware. A transfer of up to half the
  staging capacity uses one buffer, grown in powers of two. A larger transfer
  is split into half-capacity chunks and pipelined through two buffers: the
  host copy of each chunk overlaps the DMA of its neighbour. `Device::fill`
  writes its pattern directly into the staging buffers instead of building a
  host copy of the region.
- **`et-rs`**: every DMA command of a multi-command transfer now carries
  `BARRIER`, not only the last. Previously the earlier commands of a transfer
  could start before a preceding kernel on the same queue had completed.
- **`et-rs`**: launch arguments are no longer staged by a separate, awaited
  DMA. Each argument slot keeps its own host DMA buffer, and the argument DMA
  is pushed on the launch's submission queue immediately ahead of the launch,
  whose `BARRIER` orders the two. `wait_launch` collects both completions. A
  launch without `BARRIER` still awaits its argument DMA before the launch is
  pushed. Previously the argument DMA went to queue 0 regardless of
  `LaunchOptions::sq_index`.
- **`et-k-rs`**: `cache_flush` issues a single `evict_va` pass instead of
  `flush_va` followed by `evict_va`, halving its cache operations. Eviction
  writes back dirty lines before invalidating them (PRM Section 8.4), so the
  effect is unchanged.
- **`et-abi`**: `CacheTestArgs` gains an `op: u64` field (now 32 bytes), with
  `CACHE_TEST_OP_WRITEBACK`, `CACHE_TEST_OP_INVALIDATE` and
  `CACHE_TEST_OP_FLUSH`. Hosts constructing it must set the field.
- **Examples**: `cache_test` runs `cache_writeback`, `cache_invalidate` and
  `cache_flush` as successive launches by default (optional fourth argument
  `writeback`, `invalidate`, `flush` or `all`). The latter two issue only
  `evict_va`, so they verify on hardware that eviction writes dirty lines back.
- **`et-abi`**: `TensorExtTestArgs` gains `l2_source: u64` and
  `b_fp16_rows: u64` (now 64 bytes), and `TENSOR_EXT_TEST_OUT_STRIDE` grows
  from 192 to 448 bytes per Minion. Hosts constructing the arguments must set
  both fields and size the output buffer accordingly.

### Documentation

- **All crates**: documentation brought up to date for 0.7.0. The installation
  instructions give 0.7. The `et-rs` README gains an Examples table listing
  every example and its kernel, a `channel_bench` section and the pinned
  buffer commands; the `et-k-rs` README lists every kernel, the full tensor
  instruction set and the `cache` module; the `et-abi` README tables every
  argument struct. The user guide describes staging and pinned buffers,
  argument slots and the `channel_bench` demonstration.
- **`et-rs`**: `launch_async` and `wait_launch` now state that a failed
  argument DMA leaves the launch queued, so that the kernel may run with the
  previous contents of its argument slot, and that `wait_launch` applies its
  limit separately to the argument DMA and to the kernel. The device default
  timeout is documented as also bounding the argument DMA of an unbarriered
  launch, a CM reset and waits for submission-queue space; it was described
  as applying to kernel completion only.
- **`et-k-rs`**: the README and the writing-kernels chapter no longer state
  that `timestamp` uses the four-read RTLMIN-6496 sequence, and the README
  gives the `simd` gate as `cfg(et_fp_registers)`. `wait_cacheops` no longer
  lists prefetches and TensorLoadL2Scp among the operations event 6 awaits.
  `tensor_load_l2` and `tensor_load_interleave16` record their verification
  by `tensor-ext-test`.
- **`et-k-rs`**: the `cache` module now records the PRM rule that `evict_va`
  or `flush_va` on an L2 scratchpad address with destination L3 or memory
  raises a bus-error interrupt, so the high-level functions, which always
  target memory, must not be applied to scratchpad addresses. The rule is
  also stated in their safety sections.
- **`et-rs`**: the installation instructions in the crate documentation, the
  README and the user guide gave versions 0.5, 0.4 and 0.2; they now give
  0.6. The `blas` module and its scaling error no longer refer to "v0.1", and
  the `sgemm` example no longer states that N must be a multiple of 16.
- **`et-abi`**: `GemmArgs::n_shires` gave its range as 1..=34; `sgemm`
  accepts 1..=63, provided shires `0..n_shires` are all present.
- **`et-k-rs`**: the `cache` module now describes eviction correctly. It was
  documented as discarding dirty L1 lines; it writes them back, and invalidates
  L1 through the level below the destination, not L1 alone. `cache_invalidate`
  and `cache_flush` are therefore equivalent. A consumer holding dirty lines in
  a produced region would overwrite the producer's data on invalidation. With
  `CacheDest::L1` as the destination, both cache operations are no-ops.

## [0.6.3] - 2026-09-26

A correctness release arising from a full code review. Kernels that use
`et_kernel::simd` and the `simd_test` / `tensor_ext_test` examples should be
re-run on hardware.

### Fixed

- **`et-k-rs`**: the build target reverts from `riscv64gc-unknown-none-elf` to
  `riscv64imac-unknown-none-elf` with `-C target-feature=+f`. The 0.6.2 entry
  stating that the harts implement RV64GC was incorrect: the ET-Minion
  implements RV64IMAC plus F, with no D extension (PRM Section 3.2). Under the
  `gc` target's LP64D ABI, `fs0`-`fs11` are callee-saved; once the `fp_asm!`
  clobbers took effect, the compiler saved them with `fsd`/`fld`
  (`c.fsdsp`/`c.fldsp`), which trap as illegal instructions, and `simd_test`
  and `tensor_ext_test` failed with `EXCEPTION` on every shire. Under LP64 no
  FP register is callee-saved and no such saves are emitted. rustc again warns
  that `f` is an unstable target feature; the warning is cosmetic. Build
  artefacts move back to `target/riscv64imac-unknown-none-elf/`, and docs.rs
  builds with `+f` so that `et_kernel::simd` is documented.
- **`et-k-rs`**: the PS SIMD module was never compiled. Stable rustc does not
  expose the unstable RISC-V `f`/`d` target features to `cfg`, even when
  they are enabled, so `#[cfg(target_feature = "f")]` was always false: the
  `et_kernel::simd` module was empty and `fp_asm!` always expanded to the form
  without FP-register clobbers. `build.rs` now emits `cfg(et_fp_registers)` when
  the target ISA string includes F (`g`, `f` or `d`) or `RUSTFLAGS` enables
  `+f`/`+d`, and both are gated on it. The module now compiles under edition
  2024 (explicit `unsafe` blocks), and the disassembly has been checked against
  the `FBCX.PS`/`FMUL.PS` encodings.
- **`et-k-rs`**: `simd-test-rs` previously issued the PS instructions as its
  own inline `.insn` sequences and checked only lane 0 (via `fmv.x.w`), so it
  did not exercise the library. It now calls the `et_kernel::simd` wrappers,
  stores all 16 lanes of the row with `tensor_store`, and waits for
  `TensorEvent::Store` before the fence.
- **`et-k-rs`**: `simd` spill guidance corrected. `fsw`/`fsd` save only the low
  32 or 64 bits of a 256-bit PS register and cannot preserve a C-tile row; the
  documentation now recommends tiles of at most 14 rows, or storing rows 14 and
  15 before using f28 as scratch.
- **`et-k-rs`**: tensor address fields are masked to their architectural width
  (bits 47:6 or 47:4) in `tensor_load`, `tensor_load_b`, `tensor_load_l2`,
  `tensor_store` and `tensor_store_from_scp`, so a stray high bit can no longer
  corrupt adjacent control fields.
- **`et-k-rs`**: `cache_writeback`, `cache_invalidate`, `cache_flush` and the
  `_to` variants now issue `fence` before the cache operation (PRM Section
  8.1.3), so prior stores are always committed to L1 first. A caller-side fence
  remains harmless.
- **`et-k-rs`**: `trace_str` drops an entry that would overrun the per-hart
  trace buffer (previously it wrote past `size_per_hart`), and always
  NUL-terminates the string.
- **`et-k-rs`**: `_start` parks the hart in a loop if the exit `ecall` ever
  returns; `hart_id` is marked `pure, nomem`.
- **`et-k-rs`**: `Grid::range` returns an empty range for an inactive hart;
  `Grid::output_cell` rejects cell types larger than a cache line at compile
  time and panics if called from an inactive hart.
- **`et-k-rs`**: `reduce-rs` writes back its partial-sum cell (it relied on
  eviction to reach DRAM); `spsc-rs` bounds each wait separately, fences
  between the queue index and slot accesses, and reports success only if all
  items were sent.
- **`et-rs`**: command tags are reserved until their response is consumed, and
  a tag whose waiter timed out stays reserved until its late response arrives
  and is discarded. Previously, once the 16-bit tag space wrapped, a late
  response could be taken as the result of a newer command.
- **`et-rs`**: launch-argument staging regions are reused only after the
  launch that last used them has completed; previously a second `launch_async`
  could overwrite the arguments of a kernel still running.
- **`et-rs`**: `load_kernel` validates every segment before any DMA and
  rejects one that lies outside DRAM or overlaps live allocations;
  `reset_to` never rewinds below the end of the loaded kernel images.
- **`et-rs`**: ELF parsing rejects an out-of-bounds program-header table
  (checked arithmetic), overlapping `PT_LOAD` segments, and an entry point
  outside every loaded segment.
- **`et-rs`**: DMA transfers larger than one command can describe are split
  into sequential commands. On a timeout or transport failure mid-transfer the
  host staging buffer is leaked rather than freed, so a late DMA cannot land in
  reallocated memory.
- **`et-rs`**: the submission and completion polling loops back off when the
  driver reports readiness but no progress is made, instead of spinning.
- **`et-rs`**: `sgemm` rejects a leading dimension shorter than one row,
  strides not representable as `u32`, address overflow, and launches on
  devices where shires `0..n_shires` are not all present.
- **`et-rs`**: ioctls are retried on `EINTR`; `FW_UPDATE` and
  `EXTRACT_TRACE_BUFFER` are issued on the management node, which is the only
  node that serves them.
- **`et-rs`**: command builders panic rather than truncate when a command
  exceeds the `u16` size field.
- **`et-rs`**: the trace decoder abandons a corrupt partition instead of
  fabricating an entry, and the FFI transport clamps a backend byte count that
  exceeds the buffer.
- **`et-rs`** examples: output buffers are prefilled with a sentinel, so a
  kernel that writes nothing can no longer pass on stale DRAM contents. Output
  cells are indexed by physical shire in `cache_test`, `double_buffer`,
  `simd_test` and `tensor_ext_test`, which previously failed (or skipped cells)
  on devices with a non-contiguous shire mask; the kernel argument `n_shires`
  is now the shire extent (highest shire + 1). `sgemm` checks every element
  against pseudo-random inputs instead of two spot-checks on periodic data.
  `reduce` rejects multi-shire masks it cannot verify. `spsc` reports an error
  when no result line is found, as its documentation states.

### Added

- **`et-abi`**: `TENSOR_EXT_TEST_OUT_STRIDE`, shared by the tensor-extension
  test kernel and host.
- **`et-k-rs`**: `simd::broadcast_ps_bits(bits, dest)`, broadcasting a raw
  32-bit pattern; `broadcast_ps` delegates to it.
- **`et-rs`**: `Device::fill(region, value)`, for sentinel prefill of output
  buffers.
- **`et-rs`**: `IoctlTransport::mgmt_path`.

### Changed

- **`et-k-rs`**: `tensor_store` documentation now states that
  `tensor_wait(TensorEvent::Store)` must precede the `fence`; the fence alone
  does not wait for the store DMA.
- **docs**: the PS SIMD and cache-operation sections of the developer guide
  are updated for the above.
- **`et-k-rs`**, **`et-rs`**: all rustdoc broken-link warnings resolved. Links
  in the `tensor`, `cache`, `pmu` and `simd` module docs were resolved in the
  crate root (rustdoc merges the outer `pub mod` docs with the inner module
  docs) and rendered as broken links on docs.rs.

## [0.6.2] - 2026-09-18

### Added

- **`et-abi`**: `SimdTestArgs` -- launch-argument struct for the PS SIMD
  verification kernel. Fields: `output: u64` (device address of the
  `f32` output buffer, one cache-line-padded cell per Minion) and
  `n_shires: u64`. Size: 16 bytes.
- **`et-k-rs`**: `simd-test-rs` binary -- hardware verification kernel for the
  PS SIMD extension. Each primary Minion hart computes
  `(minion_idx + 1) as f32 * 3.0` using `FBCX.PS` (opcode `0x0b`, funct3=3;
  broadcasts a GPR scalar to all 8 lanes of a PS register) and `FMUL.PS`
  (opcode `0x7b`, funct7=8; element-wise 8-lane f32 multiply), then writes
  the f32 result to a cache-line-padded output cell via `cache_writeback`.
  All 1024 values are exactly representable as f32; the host verifies
  bit-exact results. Requires the F extension (provided natively by the
  `riscv64gc` target; see the entry below).
- **`et-k-rs`**: build target changed from `riscv64imac-unknown-none-elf` to
  `riscv64gc-unknown-none-elf` in `.cargo/config.toml`. The ET-SoC-1 harts
  implement RV64GC; the `gc` triple correctly reflects the hardware ISA and
  natively includes the F extension, removing the need for an explicit
  `target-feature=+f` override and the associated compiler warning. The
  `lp64d` ABI implied by `gc` has no practical effect on bare-metal kernels
  (no C-ABI FP argument passing). Build artefacts move to
  `target/riscv64gc-unknown-none-elf/`.
- **`et-rs`**: `examples/simd_test` -- host driver for the PS SIMD test;
  launches `simd-test-rs`, downloads results, and verifies every cell
  bit-exactly. Prints a prompt to remove `#[doc(hidden)]` from
  `et_kernel::simd` on a clean pass.

### Changed

- **`et-k-rs`**: `et_kernel::simd` is now public. Hardware-verified on
  aifoundry3 (2026-09-18): all 1024 Minions produced correct results for
  `FBCX.PS` and `FMUL.PS`. The `#[doc(hidden)]` attribute has been removed
  and the module doc updated to reflect verified status.

## [0.6.1] - 2026-09-18

### Added

- **`et-abi`**: `CacheTestArgs` gains a `dest: u64` field (writeback destination:
  `1` = L2, `2` = L3, `3` = Mem, the only host-visible level). The struct size
  increases from 16 to 24 bytes; the compile-time size assertion is updated.
- **`et-rs`** (`cache_test` example): optional `dest` positional argument (index
  3; default `3` = Mem); routes the writeback to the selected cache level,
  allowing isolation of DDR-specific faults by narrowing to L2 or L3.
- **`et-rs`** (`cache_test` example): `ET_EXC_BUFFER=1` allocates a 512-byte
  U-mode exception buffer and, on a launch exception, decodes the
  `execution_context_t` the firmware writes there: `mcause`, `mepc`, `mtval`,
  `hart_id`, and `mstatus`. Off by default: on the current card firmware a
  non-zero exception buffer is itself rejected with EXCEPTION (status 2), so
  this is reserved for a future firmware build that honours the field.
- **`et-rs`** (`cache_test` example): `ET_NO_BARRIER=1` clears the launch
  `CMD_FLAGS_BARRIER_ENABLE` flag. Tested and refuted: failure rate unchanged
  with barrier on or off; retained as a reproducible diagnostic control.
- **`et-rs`** (`cache_test` example): documents the investigated intermittent
  `EXCEPTION` (status 2) at 16 or more shires with `flush_va`, including the
  ruled-out hypotheses (instruction-gap variant and Rust kernel binary both pass
  20/20 at 32 shires via a C++ host) and the confirmed narrowing to the Rust
  host path (resolved by the allocation-order fix below).

### Fixed

- **`et-k-rs`** (`cache-test-rs` kernel): `cache_writeback_to(dest, addr, len)`
  now dispatches correctly for all `CacheDest` variants. Previously `L2` and
  `L3` were unhandled and silently fell through to the wrong path.
- **`et-k-rs`** (`cache-test-rs` kernel): added a pre-writeback `fence()` before
  `cache_writeback_to`, as required by PRM Section 8.1.3. The cache-op
  co-processor reads L1 state at the moment of the CSR write; the preceding
  `fence` guarantees all prior CPU stores are committed to L1 before the op
  observes them. The v0.5.0 entry that attributed the intermittent `EXCEPTION`
  to this fence placement was a misattribution; the fault was caused solely by
  the allocation-order bug fixed in this release.
- **`et-rs`** (`cache_test` example): `Device::load_kernel` is now called before
  `Device::alloc_padded`. Previously the output buffer was allocated first,
  placing it at DRAM base (`0x8005801000`); `load_kernel` then DMA-wrote kernel
  code to the same address. The kernel received `output.addr() = 0x8005801000`
  and each Minion wrote its index into live kernel code pages; `flush_va`
  subsequently flushed those dirty lines, corrupting the DRAM kernel image.
  `load_kernel` must precede all other allocations so the output buffer is placed
  after the kernel's loaded extent (as documented in `Device::load_kernel`). This
  was the sole cause of the previously observed intermittent `EXCEPTION` at 16 or
  more shires; the fix produces clean passes at 32 shires (confirmed on aifoundry3,
  2026-09-18).

## [0.6.0] - 2026-09-15

### Changed

- **`et-rs`**: `DeviceProperties::minion_boot_freq` changed from `u32` to
  `Option<u32>`. `Some(f)` carries the clock frequency in MHz; `None` means
  the transport cannot provide a clock value (e.g. the default or emulator
  transport). Call sites that compared against zero should use
  `if let Some(f) = props.minion_boot_freq` instead. This is the only
  source-breaking change in 0.6.0; upgrade by replacing `props.minion_boot_freq`
  with `props.minion_boot_freq.unwrap_or(0)` for a behaviour-preserving migration.
  (This entry was incorrectly attributed to v0.5.1 in pre-release CHANGELOG
  copies; the change ships in v0.6.0 and is absent from v0.5.4 and earlier.)
- **`et-k-rs`**: `simd::broadcast_ps` signature changed from
  `broadcast_ps(scalar: f32) -> f32` to `broadcast_ps(scalar: f32, dest: u8)`:
  the destination PS register is now explicit, enabling broadcast into any of
  f0..f31. The unused return value is dropped.
- **`et-k-rs`**: `simd::scale_c_row` signature changed from
  `scale_c_row(row: u32, alpha: f32)` to
  `scale_c_row(row: u32, alpha: f32, scratch: u8)`: the broadcast scratch
  register is now an explicit parameter. Pass [`PS_SCRATCH_DEFAULT`] (28) for
  the previous behaviour. Rows 0..=15 are all supported; the caller is
  responsible for choosing a `scratch` register that does not conflict with
  `2*row` or `2*row+1`.

### Fixed

- **`et-k-rs`**: `out("t6") _` in inline-asm constraints changed to `out("x31") _`
  throughout `src/tensor.rs` (6 sites) and `src/cache.rs` (2 sites). Rust's
  RISC-V inline-asm constraint parser accepts only physical register names
  (`x0`-`x31`); ABI aliases such as `t6` produce "invalid register: unknown
  register" on stable rustc when the crate is compiled from the registry source.
  Reported against v0.5.4; present in all prior releases.
- **`et-k-rs`**: added `#[cfg(target_arch = "riscv64")]` to every item in
  `src/lib.rs` that contains RISC-V inline assembly or CSR instructions
  (`kernel_entry!`, `hart_id`, `shire_id`, `timestamp`, `fence`, `trace_str`,
  and the private helpers/constants they depend on), and to the `tensor`, `pmu`,
  and `cache` module declarations. Without this guard, Cargo would attempt to
  compile RISC-V asm for the host target when the crate is discovered through
  the registry and the caller's `.cargo/config.toml` is not on the search path.
  `MsgBuf`, `Grid`, `device_slice`, and `scp_shire_base` remain available on any
  target. The `simd` module was already internally gated.

### Added

- **`et-k-rs`**: `pmu::PmuEvent` extended from 1 variant to 29 (all Minion-level
  event codes from PRM section 1.3.2, Table 1-3): `NoEvent`, `Cycles`,
  `RetiredInst0/1`, `Branches0/1`, `DcacheAccess0/1`, `DcacheMisses0/1`,
  `L2MissReq`, `L2MissReqRej`, `L2EvictReq`, `L2EvictReqRej`, `TlInst`,
  `TlOps`, `TsInst`, `TsOps`, `TfmaWaitTenb` (pre-existing), `TimaOps`,
  `TxFma3216Ops`, `TxFma32Ops`, `TxFmaIntOps`, `TransOps`, `ShortOps`,
  `MaskOps`, `TfmaInst`, `TreduceInst`, `TquantInst`.
- **`et-k-rs`**: new `pmu::NeighborhoodEvent` enum (22 variants) for the
  neighbourhood-level events written to `mhpmevent7`-`mhpmevent8` (PRM
  section 1.3.2, Table 1-4): cooperative load/store, ET Link, I-cache, PTW,
  FLN, and FIFO tracking events.
- **`et-k-rs`**: `pmu` module doc corrected: `mcycle` (CSR `0xC00`) and
  `minstret` (CSR `0xC02`) are permanently zero on this implementation; use
  `PmuEvent::Cycles` / `RetiredInst0/1` in `hpmcounter3`-`hpmcounter6`
  instead. Available counters are 3-8 (not 3-31); counters 9-31 return 0.
- **`et-k-rs`**: `tensor_load_interleave16(addr, start, rows, id, stride)` --
  TensorLoadInterleave16 variant of the tensor load instruction (xs bits
  61:59 = `010`). Loads `rows + 1` consecutive fp16 rows from row-major DRAM
  into L1 scratchpad lines starting at `start`, with hardware interleaving
  into the 2-row-interleaved layout that [`tensor_fma16a32`] expects. Avoids a
  host-side pre-packing pass for A tiles. The TenB path has no interleave
  variant; B must still be pre-packed before upload.
- **`et-abi`**: `DevicePod` trait moved here from `et-rs`. External crates can
  now implement it for their own `#[repr(C)]` POD structs without hitting the
  orphan rule. All primitive scalar impls (`u8`..`i128`, `f32`, `f64`, `usize`,
  `isize`) are provided. `et_soc1::DevicePod` continues to re-export the trait
  from `et_abi`; existing imports and impls are unaffected.
- **`et-rs`**: `Device::upload_slice<E: DevicePod>(&self, data: &[E], dst: u64)`
  uploads a typed slice to a raw device address without allocating a new
  `DeviceBuffer`. Use when the destination address is managed externally or when
  writing a sub-region of a larger allocation.
- **`et-rs`**: `Device::upload_slice_opts` -- as above, with explicit `DmaOptions`
  for SQ routing and optional timeout override.
- **`et-rs`**: `Device::download_slice<E: DevicePod>(&self, src: u64, n: usize)`
  downloads `n` values of `E` from a raw device address into a host `Vec`,
  without a `DeviceBuffer` handle.
- **`et-rs`**: `Device::download_slice_opts` -- as above, with explicit `DmaOptions`.
- **`et-rs`**: `Device::reset_shires(shire_mask: u64) -> Result<()>` sends a
  `CM_RESET_CMD` to reset the compute minions on the selected shires and blocks
  until the firmware acknowledges it. The device node stays open; DMA and host
  state are unaffected. Use this to recover from a hung kernel without a reboot.
- **`et-rs`**: `Device::reset_device(self) -> Result<Device<IoctlTransport>>`
  triggers a full ETSOC device reset via `CMD_DESC_FLAG_ETSOC_RESET`, consuming
  the device so the node is closed before the firmware completes the reset, then
  polls until the device is accessible again (up to 30 s) and returns a freshly
  opened device. Only available on `Device<IoctlTransport>`.
- **`et-rs`**: `IoctlTransport` now stores the device-node path (set by
  `IoctlTransport::open` and `open_path`; `None` for `from_owned_fd`). The path
  is accessible via `IoctlTransport::device_path() -> Option<&Path>`.
- **`et-k-rs`**: `simd` module fully implemented. `broadcast_ps(scalar, dest)`
  uses `fmv.x.w` + `FBCX.PS` to replicate a scalar to all 8 PS lanes of any
  FP register `dest` (0..=31). `fmul_ps_row(row, scratch)` issues two
  `FMUL.PS` instructions to scale register pair `(f[2*row], f[2*row+1])` by
  the pre-broadcast register `f[scratch]`. `scale_c_row(row, alpha, scratch)`
  is a convenience wrapper combining both. The `PS_SCRATCH_DEFAULT` constant
  (28) names the recommended scratch register for tiles of at most 14 rows;
  full 16-row tiles use any scratch register outside the row's own pair (see
  module doc for the spill/restore pattern). All functions require
  `cfg(target_feature = "f")`; the module remains `#[doc(hidden)]` pending
  hardware verification. Encodings sourced from `esperanto-opc.h` in the
  ET-SoC-1 binutils fork.

## [0.5.4] - 2026-09-09

### Fixed

- **`et-rs`**: `DmaOptions::with_timeout` was wired correctly, but the DMA
  default (when no explicit timeout is set) was changed in 0.5.3 from unlimited
  to the 10 s device-level default (`Transport::default_launch_timeout`). On
  real hardware the firmware CQ response latency can exceed 10 s for DMA
  commands during device-side scheduling, causing `Error::Timeout { operation:
  "DMA completion", limit: 10s }` on the first `sgemm` run even though the
  transfer itself is fast. DMA waits are now unlimited by default; the bound
  applies only when `DmaOptions::with_timeout` is called explicitly.
  `Device::set_default_launch_timeout` continues to govern kernel completion
  timeouts only and does not affect DMA.

## [0.5.3] - 2026-09-09

### Fixed

- **`et-rs`**: `launch_spmd` and `launch_spmd_traced` build `LaunchOptions`
  internally and never called `with_timeout`, so the 10 s hard-coded limit from
  0.5.2 was unreachable through the typed convenience API. New
  `Device::launch_spmd_opts` and `Device::launch_spmd_traced_opts` accept a
  caller-supplied `LaunchOptions` (carrying any `with_timeout` override) and
  inject the args/trace into it.
- **`et-rs`**: The 10 s kernel timeout was wrong for the FFI/emulator transport,
  where emulated execution takes orders of magnitude longer (512^3 sGEMM times
  out; 256^3 passes). `Transport::default_launch_timeout` is a new trait method
  (default 10 s) that `FfiTransport` overrides to 1 h. `Device` caches the
  transport value at construction and applies it whenever no per-launch override
  is set. `Device::set_default_launch_timeout` allows runtime override.
- **`et-rs`**: Timeout errors from both the kernel-completion wait and the
  submission-queue-space wait were reported as `Error::Protocol(String)` with no
  elapsed time, no limit, and no mention that a limit exists or is configurable.
  A new `Error::Timeout { operation, limit }` variant carries the operation name
  and the exact limit that elapsed. `Error` is now `#[non_exhaustive]`.
- **`et-rs`**: `DmaOptions` gains `with_timeout(Duration)` so DMA commands have
  the same override path as kernel launches. The DMA timeout also respects the
  device-level default (10 s on hardware, 1 h on emulator), fixing the same
  transport-awareness gap for large emulator transfers.
- **`et-rs`**: `LaunchOptions` and `DmaOptions` are now `#[non_exhaustive]`.
  In 0.5.2, adding the private `timeout` field already broke struct-literal
  construction outside the crate; `#[non_exhaustive]` makes this explicit and
  prevents the same issue silently recurring on future field additions.

## [0.5.2] - 2026-09-08

### Fixed

- **`et-rs`**: `Device::launch` and `Device::wait_launch` used a hard-coded
  10 s timeout for the kernel completion response. Any kernel whose execution
  time exceeds 10 s (large sGEMM tiles, radiosity solve iterations, etc.)
  returned `Err(Protocol("timed out waiting for command response"))` regardless
  of whether the kernel had actually hung. A new `LaunchOptions::with_timeout`
  builder method sets a per-launch timeout; the default remains 10 s for
  backwards compatibility.

## [0.5.1] - 2026-09-07

### Fixed

- **`et-k-rs`**: `TensorEvent` was missing six event codes from PRM Table 9-2:
  `LoadL2_0` (2), `LoadL2_1` (3), `Prefetch0` (4), `Prefetch1` (5),
  `TensorReduce` (9), `TensorQuant` (10). Consequence: there was no correct
  event to synchronise after `tensor_load_l2` or `tensor_recv` through the
  typed API. The `CacheOp` doc incorrectly claimed to cover TensorLoadL2Scp and
  PrefetchVA; PRM Table 9-2 places those under events 2/3 and 4/5 respectively.
  `TensorEvent` is now `#[non_exhaustive]`.
- **`et-k-rs`**: `ReduceFunct::Max` and `ReduceFunct::Min` were documented as
  unsigned integer comparisons; PRM Table 9-8 defines them as signed 32-bit.
- **`et-k-rs`**: `fma16a32_xs` doc stated parameters were "identical to
  `fma32_xs`" -- they are not. For FMA16A32 the ACOLS field contracts
  K = 2*(ACOLS+1) fp16 pairs, not K = ACOLS+1 as in FMA32. Following the old
  doc silently computed half the intended K depth. RTZ rounding note added
  (the fused 3-way add rounds toward zero, not to nearest; measured RMS
  relative error approx. 2.6e-4 against fp32 reference). `ima8a32_xs` docs
  updated similarly: ACOLS = n contracts K = 4*(n+1) int8 elements.
- **`et-k-rs`**: `simd::scale_c_row` and `simd::broadcast_ps` were silent
  no-ops (stub bodies returned their input unchanged), causing silently wrong
  results when called. Bodies now call `unimplemented!()`.
- **`et-k-rs`**: `tensor_load_l2` doc now names the correct wait events
  (`LoadL2_0`/`LoadL2_1`) instead of implying `CacheOp`.
- **`et-k-rs`**: `tensor_load_b` doc notes that the TenB register-file path
  (xs bit 52 = 1) has no hardware interleave variant; B must be pre-packed into
  the 2-row-interleaved layout before upload.
- **`et-k-rs`**: Added `debug_assert!(addr % 64 == 0)` to `tensor_load`,
  `tensor_load_l2`, `tensor_load_b`, `tensor_store`, and
  `tensor_store_from_scp`. Misaligned addresses previously silently dropped the
  low 6 bits; the assertion fires in debug builds.

### Packaging

- All three crates now include `CHANGELOG.md` in the published `.crate` file.

## [0.5.0] - 2026-08-27

### Added

- **`et-k-rs`**: TensorFMA / integer-GEMM / scratchpad-store / reduction
  instruction variants (PRM Chapter 9, Table 9-7):
  - `fma16a32_xs` + `tensor_fma16a32`: TensorFMA16A32 (CSR 0x801, bits 3:1 =
    `001`). A and B are fp16; C accumulates as fp32. Uses the same xs layout
    as `fma32_xs` / `tensor_fma32`; the TensorType field selects the variant.
  - `ima8a32_xs` + `tensor_ima8a32`: TensorIMA8A32 (CSR 0x801, bits 3:1 =
    `011`). A and B are int8 (signed or unsigned, controlled by the UA and UB
    fields); C accumulates as int32. Additional xs fields: DST (result to FP
    register file or TenC), UA, UB, b_in_mem (B via memory DMA vs. L1
    scratchpad).
  - `tensor_store_from_scp`: TensorStoreFromScp (CSR 0x87F, bit 48 = 1). Reads
    rows directly from L1 scratchpad lines and writes 64-byte-aligned rows to
    memory, bypassing L1 and L2 caches. Parameters: `addr` (64B-aligned), `rows`
    (count-1), `start` (first scratchpad line), `step` (line stride 1-4),
    `stride` (memory row stride in bytes, in x31).
  - `CSR_TENSOR_REDUCE: u16 = 0x800`: new CSR constant for the tensor_reduce
    instruction family (TensorSend, TensorRecv, TensorBroadcast, TensorReduce).
  - `ReduceFunct` enum: operation codes for TensorRecv (Fadd, Fmax, Fmin, Add,
    Max, Min, Move; PRM Table 9-8 FUNCT field).
  - `tensor_send(freg, count, target)`: TensorSend (bits 1:0 = `00`). Pushes
    `count` FP registers from `freg` to hart 0 of Minion `target`.
  - `tensor_recv(freg, funct, count, source)`: TensorRecv (bits 1:0 = `01`).
    Receives `count` FP registers from Minion `source` and combines them with
    the local FP registers starting at `freg` using `funct`.
  - Unit tests added for all new xs builder functions.
- **`et-k-rs`**: `tensor-ext-test` device kernel (`src/bin/tensor_ext_test.rs`):
  hardware test for the three new tensor instructions. Each Minion runs:
  - FMA16A32: 1-row × 2-fp16 A by 1-K-group × 4-col fp16 B (AROWS=0, ACOLS=0,
    BCOLS=0, TENB=1). Expected C = `[5.0, 0.0, 0.0, 0.0]` f32.
  - IMA8A32: 1-row × 4-int8 A by 4-K × 4-col int8 B in IMA8A32 interleaved
    scratchpad format (TENB=0, DST=1). Expected C = `[4, 0, 0, 0]` int32.
  - StoreFromScp: scratchpad line 0 (loaded by the FMA16A32 subtest) written
    directly to memory; host verifies the 64 bytes match the fp16 A input.
- **`et-abi`**: `TensorExtTestArgs` -- launch argument struct for the above test.
- **`et-rs`**: `examples/tensor_ext_test` -- host driver; allocates and uploads
  input matrices in the exact hardware-interleaved formats documented in PRM
  Chapter 9, launches the kernel, and verifies all three subtests on all Minions.
  All 1024 Minions correct on aifoundry3 (2026-09-02).
- **`et-k-rs`**: `et_kernel::cache` -- L1 data cache management for
  software-coherent cross-hart sharing.
  - `CacheDest` enum: `L1`, `L2`, `L3`, `Mem`; selects how far up the cache
    hierarchy a writeback or eviction propagates.
  - `cache_writeback(addr, len)`: writes dirty L1 lines in the range
    `[addr, addr+len)` to DDR (CSR `0x8BF`, `flush_va`), then waits for
    completion via `TensorWait(CacheOp)` (PRM Section 8.1.3). Use on the
    producer side; call `fence()` before this function.
  - `cache_invalidate(addr, len)`: discards L1 lines in the range (CSR
    `0x89F`, `evict_va`), then waits via `TensorWait(CacheOp)`. Use on the
    consumer side after receiving the producer's synchronisation signal.
  - `cache_flush(addr, len)`: writeback then invalidate with a single
    `TensorWait(CacheOp)` at the end; safe when lines may be both dirty and
    stale.
  - `cache_writeback_to(dst, addr, len)` and `cache_invalidate_to(dst, addr,
    len)`: lower-level variants accepting an explicit `CacheDest`, e.g.
    `CacheDest::L2` for intra-shire coherence without a full DDR writeback.
  - `CSR_EVICT_VA = 0x89F`, `CSR_FLUSH_VA = 0x8BF`: raw CSR address
    constants.
  - Operations are processed in batches of up to 16 cache lines per hardware
    iteration (the 4-bit `NumLines-1` repeat field maximum); the range need not
    be 64-byte aligned.
- **`et-k-rs`**: `TensorEvent::CacheOp` (event code 6, PRM Table 9-2):
  "all previous cache management operations complete". Users who batch multiple
  cache ops and wish to issue a single `tensor_wait` at the end can use this
  variant with the lower-level `cache_writeback_to` / `cache_invalidate_to`
  primitives.
- **`et-k-rs`**: `cache-test-rs` -- hardware validation kernel that exercises
  `cache_writeback` across all 32 shires and 1024 Minions.
- **`et-rs`**: `examples/cache_test` -- host driver for the cache coherence
  test; verifies that every Minion's written value is visible to host DMA after
  `cache_writeback`.
- **`et-rs`**: `Device::launch_async` + `Device::wait_launch` -- fire-and-forget
  kernel submission with deferred completion collection. Enables double-buffering
  patterns: after `launch_async`, the host may issue DMA transfers for the next
  iteration concurrently with kernel execution on the current data, then call
  `wait_launch` to collect the result. `Device::launch` is unchanged (it calls
  the new pair internally).
- **`et-rs`**: `PendingLaunch` -- handle returned by `launch_async`, passed to
  `wait_launch`. Re-exported from the crate root.
- **`et-rs`**: `DmaOptions` -- builder for per-call DMA configuration, currently
  carrying an `sq_index` field. `Device::memcpy_h2d_opts` and
  `Device::memcpy_d2h_opts` accept it; the bare `memcpy_h2d` / `memcpy_d2h`
  methods delegate to them with `DmaOptions::default()` (SQ 0) and remain
  unchanged. `DmaOptions` is re-exported from the crate root.
- **`et-rs`**: `DmaOptions::on_sq(idx)` builder method; routes DMA commands to
  submission queue `idx`. When paired with `launch_async` (kernel on SQ 0, DMA
  on SQ 1) the firmware processes both queues concurrently, overlapping data
  transfer with kernel execution for double-buffered inference loops.
- **`et-k-rs`**: `kernel_entry!` now emits a compile-time type assertion
  (`const _: extern "C" fn(usize) -> i64 = entry_point`) that catches a missing
  or incorrectly-typed `entry_point` at compile time rather than producing a
  silent ABI mismatch at link time or an obscure hardware exception.
- **`et-k-rs`**: `build.rs` now copies `link.ld` to `OUT_DIR` and passes that
  copy's path to the linker. The linker script is treated as a build artifact
  (reproduced by `cargo clean`), and the path embedded in the link arguments
  is stable regardless of the source checkout location.

### Fixed

- **`et-rs`**: `Device` now stashes CQ responses for tags other than the one
  currently being waited for, rather than discarding them. When multiple
  commands are in flight (e.g. a `launch_async` result arriving while a DMA
  batch is being collected), each response is deposited in an internal
  `HashMap<u16, PoppedResponse>` and returned by the first `collect_response`
  call for its tag. Prior to this change, the second command's caller would
  time out waiting for a response that had already been thrown away.
- **`et-rs`**: `memcpy_h2d` and `memcpy_d2h` no longer set the `BARRIER` flag
  on intermediate DMA batches. When a transfer spans more nodes than the
  device's `dma_max_elem_count` limit and must be split, intermediate batches
  are now issued without `BARRIER` so the firmware's DMA engine can schedule
  them without waiting for each prior batch to fully drain. Only the final batch
  retains `BARRIER` to guarantee completion before the function returns.
- **`et-k-rs`**: `cache_writeback` / `cache_invalidate` / `cache_flush` and
  their `_to` variants now each issue `TensorWait(CacheOp)` (CSR `0x830`,
  event 6) after the `flush_va`/`evict_va` CSR writes. Per PRM Section 8.1.3,
  a `TensorWait` is required before any subsequent memory access to the
  affected lines; without it the cache op co-processor may still have
  outstanding traffic to DDR when the next instruction executes.
- **`et-k-rs`**: `cache-test-rs` kernel: restored `fence()` to after
  `cache_writeback` (matching the confirmed-passing sequence). Placing the
  fence before the call was believed to cause non-deterministic `EXCEPTION
  (status 2)` with random faulting-shire masks. *(Correction 2026-09-18: this
  attribution was incorrect. The EXCEPTION was caused by an allocation-order
  bug in the host example -- the output buffer was placed at DRAM base before
  the kernel was loaded, causing the kernel DMA to overwrite it. A pre-
  writeback fence is in fact required by PRM Section 8.1.3 and was added in
  v0.6.1; `cache-test-rs` with both a pre- and post-writeback fence passes
  cleanly at 32 shires once the host bug is fixed. See [0.6.1].)*
- **`et-k-rs`**: `hello-rs` and `spsc-rs` kernels: `entry_point` now accepts
  `_args_ptr: usize` matching the required `extern "C" fn(usize) -> i64`
  signature. Previously it was declared with no parameters; the firmware still
  passes the args pointer in `a0`, and the new `kernel_entry!` type assertion
  exposed the mismatch.

### Changed

- **All crates**: `rust-version` raised from `1.88` to `1.98`. rustc 1.97.0
  contains a code-generation regression that produces incorrect instruction
  sequences for certain inline-assembly patterns (including the `flush_va` /
  `evict_va` CSR writes in this crate). Kernels compiled with 1.97.0 fault on
  hardware with `EXCEPTION (status 2)`. The bug is absent in 1.98.0.

## [0.4.2] - 2026-08-26

### Fixed

- **`et-k-rs`**: Added `tensor_wait(TensorEvent::Store)` before `fence()` in
  `compute_tile`. The tensor store DMA is asynchronous and runs independently
  of the RISC-V CPU; `fence rw,rw` alone does not drain it. Without the wait,
  the last tile's stores could be in-flight when the kernel returns via
  `ecall`, causing a race with the host's subsequent DMA read of C. Intermediate
  tiles were coincidentally safe (the next tile's `tensor_load` serialises at
  the co-processor), but the last tile had no implicit drain.

- **`et-rs`**: `sgemm` now validates `n_shires` is in `1..=63`. Previously
  `n_shires = 0` produced `shire_mask = 0` and launched on no shires, silently
  leaving C uninitialised; `n_shires >= 64` overflowed the `1_u64 << n_shires`
  shift used to build the shire mask.

### Changed

- **`et-abi`**: Corrected stale documentation on `GEMM_TILE_N`, `GemmArgs`
  layout invariants, and `GemmArgs::n` that still said "N must be a multiple
  of 16" -- this restriction was lifted in v0.4.0 and the docs were not updated.

- **`et-k-rs`**: Corrected stale comment in `compute_tile` that said "With N
  enforced as a multiple of GEMM_TILE_N" -- same v0.4.0 omission.

## [0.4.1] - 2026-08-26

### Fixed

- **`et-k-rs`** (RTLMIN-6496): `pmu_read`, `pmu_read_cycle`, `pmu_read_instret`,
  and `timestamp` now each emit four back-to-back `csrrs` reads of the same
  CSR in a `.align 4` (16-byte-aligned) block, discarding the first three
  results. This satisfies the RTLMIN-6496 erratum requirement and ensures
  the returned value is architecturally correct. Previously a single read was
  used, which returned an unreliable value on affected silicon.

### Added

- **`et-abi`**: `CachePadded<T>` -- a `#[repr(align(64))]` wrapper that places
  `T` on its own cache line. Use for per-hart output cells on the software-
  coherent ET-SoC-1 to prevent false-sharing corruption without explicit cache
  operations. Derives `Clone`, `Copy`, `Debug`, `Default`, `PartialEq`, `Eq`;
  the inner value is accessed via the public field `.0`.

- **`et-rs`**: `DeviceProperties` struct -- exposes all thirteen fields of the
  driver's `dev_config` descriptor, including `minion_boot_freq` (MHz) for
  cycle-to-microsecond conversion, cache sizes, DDR bandwidth, form factor,
  TDP, L2 bank count, sync-minion shire ID, architecture revision, and device
  number. Obtain via `Device::properties()`.

- **`et-rs`**: `Device::properties() -> Result<DeviceProperties>` method.

- **`et-rs`**: `Transport::device_properties()` trait method with a default
  implementation that fills conservative values; `IoctlTransport` overrides it
  to issue a single `GET_DEVICE_CONFIGURATION` ioctl and return all fields.

### Changed

- **`et-rs`**: `Device::alloc` now aligns to `max(dma_alignment, CACHE_LINE)`
  (64 bytes minimum) rather than `dma_alignment` alone. This prevents two
  caller-allocated regions from sharing a cache line, eliminating a potential
  source of false-sharing corruption on this software-coherent architecture
  regardless of the device's reported alignment.

## [0.4.0] - 2026-08-24

### Added

- **`et-k-rs`**: `et_kernel::pmu` -- Performance Monitoring Unit counter API.
  - `PmuEvent` enum: typed event codes for `mhpmeventN` assignment, including
    `TfmaWaitTenb = 18` (PRM Chapter 8; measures cycles spent waiting for
    TenB load before TensorFMA32).
  - `pmu_read(counter: u8) -> u64`: reads `hpmcounterN` (CSR `0xC03 + (N-3)`)
    in U-mode; safe to call from any kernel. Covers counters 3..=31.
  - `pmu_read_cycle() -> u64`: reads the `cycle` CSR (`0xC00`).
  - `pmu_read_instret() -> u64`: reads the `instret` CSR (`0xC02`).

- **`et-k-rs`**: `tensor_load_l2` -- L2 prefetch intrinsic (CSR `0x85F`,
  TensorLoadL2Scp). Loads rows from memory into the shire L2 cache without
  consuming any L1 scratchpad lines. Issue this for the next A row-tile while
  the current k-loop FMA executes; the subsequent `tensor_load` (L1 fill)
  completes from L2 rather than DRAM, removing A-DMA latency from the critical
  path. `CSR_TENSOR_LOAD_L2 = 0x85F` is exported alongside the other CSR
  constants.

- **`et-k-rs`**: `TensorError` -- typed tensor co-processor error status.
  `check_tensor_error() -> Result<(), TensorError>` calls `tensor_error()` and
  returns `Ok(())` when no fault is latched or `Err(TensorError)` otherwise.
  `TensorError::raw()` exposes the raw CSR value; named bit accessors for the
  PRM Table 9-3 error flags will be added once bit positions are confirmed on
  hardware. `tensor_error()` is now `#[must_use]`.

### Changed

- **`et-k-rs`**: `sgemm-rs` kernel switches from global-cyclic to
  **shire-blocked** tile distribution. Each shire now handles a contiguous
  `ceil(n_tiles / n_shires)` slice of the tile grid; within the block, the 32
  Minions distribute cyclically with step 32. Concentrating all Minions in a
  shire on the same row-band of C improves A-row reuse in the shire-shared L2
  cache. Hardware-measured improvement: +26% throughput at N=4096.
  No API change; output is bit-for-bit identical.

- **`et-rs`**: `sgemm` now accepts **arbitrary N** (any positive integer). The
  kernel computes `ceil(N / GEMM_TILE_N)` column tiles; the last partial tile
  uses the row-stride padding already allocated by `alloc_tensor_matrix`, so
  no additional padding is required from the caller. Only C[row][0..N] is
  meaningful on output; padding bytes are overwritten with partial-tile FMA
  results. `GemmError::NNotMultipleOfTileN` is retained for source
  compatibility but marked `#[deprecated(since = "0.4.0")]` and is never
  returned by `sgemm`.

## [0.3.1] - 2026-08-23

### Fixed

- **`et-k-rs`**: `tensor_load_b` was missing the `id: bool` parameter
  (PRM Chapter 9: bit 0 of x31 selects the load event ID for both
  TensorLoad and TensorLoadB). Without it, every B load generated a
  `Load0` event, making `tensor_wait(Load0)` serialise on both A and B
  DMAs instead of A alone. The parameter is added as the final argument
  (`id: bool`); pass `true` to use `Load1`, keeping B's event independent
  of A's. The `sgemm-rs` call site is updated accordingly.
- **`et-k-rs`**: `TensorEvent::Store = 8` was absent from the enum
  (PRM Table 9-2). Without it, callers could not issue a targeted
  `tensor_wait(Store)` to drain only the tensor store DMA; the only
  alternative was the broader `fence rw, rw`. The variant is now present;
  no change to `tensor_wait` is needed.

## [0.3.0] - 2026-08-22

### Added

- **`et-abi`**: tensor-extension ABI additions.
  - `GemmArgs`: 64-byte `#[repr(C)]` launch-argument struct for sGEMM (4 x u64
    for pointers and shire count, 8 x u32/f32 for dimensions, strides, and
    scaling). A compile-time size assertion (`assert!(size_of::<GemmArgs>() == 64)`)
    guards the host/device wire layout.
  - `TENSOR_ALIGN` (64 bytes): required alignment for tensor load/store addresses
    and leading dimensions.
  - `GEMM_TILE_M`, `GEMM_TILE_K`, `GEMM_TILE_N` (16 each): tile dimensions of
    the sGEMM kernel.
  - `MINIONS_PER_SHIRE` (32): number of Minion cores per compute shire.

- **`et-k-rs`**: tensor-extension intrinsics and sGEMM kernel.
  - `et_kernel::tensor`: low-level tensor co-processor intrinsics using standard
    RISC-V `csrrw` instructions (no custom opcodes; `riscv64imac` suffices).
    Provides `tensor_load`, `tensor_load_b`, `tensor_fma32`, `tensor_store`,
    `tensor_wait`, `tensor_error`, `set_tensor_mask`, and `fma32_xs` for
    constructing the xs bit field. CSR addresses verified against PRM Table 9-7
    and confirmed on hardware (`CSR_TENSOR_STORE = 0x87F`, not the erroneous
    `0x83E` originally derived from memory).
  - `et_kernel::simd`: stub module for the ET-SoC-1 packed-single (PS) SIMD
    extension, gated on `cfg(target_feature = "f")`. Full implementations await
    confirmed PS opcode encodings from PRM Chapter 5. The module is marked
    `#[doc(hidden)]` and excluded from published documentation until the asm
    bodies are verified.
  - `sgemm-rs` binary (`src/bin/sgemm.rs`): single-precision GEMM kernel using
    the tensor extension. Supports alpha=1.0, beta=0.0, N a multiple of 16.
    Tile assignment is cyclic across Minion cores; only primary harts
    (`mhartid & 1 == 0`) issue tensor instructions.

- **`et-rs`**: host-side BLAS launcher.
  - `et_soc1::blas::sgemm`: launches `sgemm-rs` to compute C = alpha*A*B + beta*C.
    Validates alignment, dimension, and v0.1 scaling constraints before launch.
  - `et_soc1::blas::alloc_tensor_matrix`: allocates a device buffer with row
    stride padded to `TENSOR_ALIGN` bytes.
  - `et_soc1::blas::GemmError`: typed error enum covering alignment, dimension,
    and unsupported-scaling violations. Re-exported at the crate root as
    `et_soc1::GemmError` so callers do not need to import the `blas` sub-module.
  - `examples/sgemm.rs`: end-to-end demonstration (64x64x64) that uploads
    A and B, launches, downloads C, and verifies spot-checked elements against
    a scalar reference. Verified on hardware: C[3][7] = 168.0000 with zero error.

## [0.2.0] - 2026-07-30

A major reorganisation and feature expansion of the `et-rs` host crate (first
published at 0.1.0), split into a Cargo workspace, and the first release of the
companion crates `et-abi` and `et-k-rs`. All three now share this version.

### Added

- **`et-abi`** (`et_abi`): shared, `no_std`, dependency-free host/device ABI. The
  `DeviceArgs` trait and the `ReduceArgs` launch-argument struct are defined once,
  so the host launcher and the device kernel cannot drift on layout. Also holds
  the shared architectural constants (`CACHE_LINE`, `HARTS_PER_SHIRE`,
  `HARTS_PER_NEIGHBOURHOOD`), so the two sides agree on cache-line stride and
  geometry.
- **`et-rs`** (`et_soc1`): pure-Rust host driver for the ET-SoC-1.
  - Kernel loading (DMA-write of `PT_LOAD` segments), SPMD launch, DMA transfer,
    and a pure-Rust et-trace decoder.
  - Two backends behind a `Transport` trait: `IoctlTransport` (real hardware) and
    `FfiTransport` (SDK software emulator, `emu` feature).
  - Typed device memory: `DeviceBuffer<T>`, `PaddedArray<T>`, and the `DevicePod`
    marker, with `upload` / `download` / `alloc_array` / `alloc_padded` /
    `download_padded`.
  - `Device::topology()` and `Topology`: device-queried compute-shire mask plus
    architectural per-shire geometry, so callers need not hard-code hart counts.
  - Typed SPMD launch: `Device::launch_spmd` / `launch_spmd_traced`.
  - DRAM arena reclamation: `Device::alloc_mark` / `reset_to`; `launch` reuses an
    internal argument scratch region rather than leaking one per call.
  - Decoded launch failures: `Error::KernelLaunch` carrying the symbolic status
    name, the faulting shire mask, and the exception/trace buffer pointers.
- **`et-k-rs`** (`et_kernel`): device-side library for writing compute kernels in
  pure `no_std` Rust, plus demo kernels (`hello-rs`, `reduce-rs`, `spsc-rs`). The
  `Grid` abstraction gives each hart only its disjoint slice and its own
  cache-line-padded output cell, making cross-hart data races unrepresentable.
  The `kernel_entry!` macro generates the naked `_start` entry point.
- Host conveniences: `Error::io(op, source)` for wrapping `std::io` errors, and
  `TraceBuffer::string_entries()` for iterating decoded string log lines as
  `(hart_id, text)`.
- **Documentation**: an mdBook user and developer guide under `docs/`.

### Notes

- Minimum supported Rust version: **1.88** (naked functions, let-chains).
- The ET-SoC-1 is software-coherent: cross-hart sharing via fences alone does not
  propagate. The `spsc` demo probes this; a safe cache-operation and barrier layer
  for cross-hart sharing is planned for a future release.

## [0.1.0]

Initial release of the `et-rs` host crate (single crate; `et-abi` and `et-k-rs`
did not yet exist).
<!-- TODO: add the crates.io release date and the 0.1.0 feature set. -->

[Unreleased]: https://github.com/mathsDOTearth/et-rs/compare/v0.7.1...HEAD
[0.7.1]: https://github.com/mathsDOTearth/et-rs/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/mathsDOTearth/et-rs/compare/v0.6.3...v0.7.0
[0.6.3]: https://github.com/mathsDOTearth/et-rs/compare/v0.6.2...v0.6.3
[0.6.2]: https://github.com/mathsDOTearth/et-rs/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/mathsDOTearth/et-rs/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/mathsDOTearth/et-rs/compare/v0.5.4...v0.6.0
[0.5.0]: https://github.com/mathsDOTearth/et-rs/compare/v0.4.2...v0.5.0
[0.4.0]: https://github.com/mathsDOTearth/et-rs/releases/tag/v0.4.0
[0.3.1]: https://github.com/mathsDOTearth/et-rs/compare/v0.3.1...v0.4.0
[0.3.0]: https://github.com/mathsDOTearth/et-rs/compare/v0.3.0...v0.3.1
[0.2.0]: https://github.com/mathsDOTearth/et-rs/compare/v0.2.0...v0.3.0
[0.1.0]: https://crates.io/crates/et-rs/0.1.0
