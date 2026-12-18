# Fused attention

Scaled-dot-product attention is provided by two crates that sit above the SDK:
`et-llm-rs` (library `et_llm`), the host launcher and the launch-argument ABI,
and `et-llm-k-rs`, the device kernel `attention-rs`. This chapter describes the
algorithm, its mapping onto the Minion, the distribution of work and the memory
discipline that the tensor unit imposes. It also serves as a worked example of
a kernel built in a crate outside `et-k-rs`.

## Layering

```text
et-llm-k-rs (attention-rs)  -->  et-k-rs, et-llm-rs (abi only), et-abi
et-llm-rs (et_llm)          -->  et-abi, et-rs (feature "host", default)
```

Dependencies run in one direction only. `et-abi`, `et-rs` and `et-k-rs` do not
depend on the `et-llm` crates and build, test and run without them; the `et-llm`
crates carry their own version (0.2.0) and changelog. The kernel crate uses
`et-llm-rs` with `default-features = false`, which reduces it to the `no_std`
`abi` module, so that host and kernel share a single definition of
`AttentionArgs`.

`et-llm-k-rs` obtains the kernel linker script and the FP-register setting of
`et-k-rs` through Cargo's `links` metadata, as described in
[Writing kernels](writing-kernels.md#kernels-in-another-crate). Its `build.rs`
refuses to build without FP registers, since every step of the softmax uses the
PS unit.

## The computation

For each of `batch_heads` heads,

```text
O = softmax(Q K^T * scale) V
```

where Q and O are `seq_q x head_dim`, K is `seq_kv x head_dim` and V is
`seq_kv x head_dim` (row-major) or `head_dim x seq_kv` (transposed). With
`causal` set, query `i` attends to keys `0..=i` only. The kernel never forms
the `seq_q x seq_kv` score matrix: keys are visited in blocks of 16, and a
running row maximum `m`, row sum `l` and unnormalised output are rescaled as
each block arrives (the online softmax of FlashAttention). Memory traffic is
therefore linear in `seq_kv` for each block of queries, and the workspace is
independent of the sequence lengths.

The exponential is evaluated in base 2. The scale applied to Q is
`scale * log2(e)`, so that `2^(x log2 e) = e^x` and `FEXP.PS`, which computes
2^x, can be used directly. The maximum subtracted before exponentiation makes
every exponent non-positive, so no intermediate overflows.

## Mapping onto the Minion

| Operation | Implementation |
|---|---|
| `Q K^T` | TensorFMA32, accumulated over `head_dim / 16` tiles |
| scaling by `scale * log2(e)` | `FMUL.PS`, applied once to the query block |
| causal mask | `FADD.PS` of a 0 / -inf tile, diagonal block only |
| block row maximum | `FMAX.PS` reduction across the 16 key registers |
| exponential | `FEXP.PS` (2^x) |
| block row sum | `FADD.PS` reduction across the 16 key registers |
| rescaling of `l` and `O` | `FMADD.PS` |
| `P V` | TensorFMA32, V transposed by TensorLoadTranspose32 |
| final normalisation | `FRCP.PS` and `FMUL.PS` |

`FDIV.PS` is not used: it traps to M-mode emulation. The normalisation
multiplies by the reciprocal instead, at a cost of the `FRCP.PS` error (within
1 ULP on aifoundry3; see `ps_math_test`).

## Transposed orientation

TensorFMA32 leaves row `j` of its 16 x 16 result in the register pair
`f[2j]` (columns 0..7) and `f[2j + 1]` (columns 8..15). A softmax reduces
along a row of the score matrix, and the PS unit has no single instruction that
reduces across the lanes of one register. The kernel therefore computes the
transposed scores

```text
S^T = K_block (Q_block * scale * log2 e)^T
```

so that each register pair holds one key for all 16 queries. The maximum and
sum for a query become lane-wise `FMAX.PS` and `FADD.PS` across 16 registers,
each lane carrying an independent query. The output accumulates in the same
orientation, `O^T = V^T P^T`, and is transposed once on the way out.

The B operand of the `P V` product must present V with `head_dim` along the
columns. For `VLayout::RowMajor` the kernel reads each 16 x 16 block of V with
TensorLoadTranspose32; for `VLayout::Transposed`, where V is already
`[head_dim][seq_kv]`, a plain TensorLoad suffices. The two layouts give the
same result and exist so that a caller holding V in either form avoids a copy.

## Per-item algorithm

A work item is one head and one block of 16 queries.

```text
QT = (Q_block * scale * log2 e)^T             head_dim lines of 16 queries
m = -inf; l = 0
for each key block kb (up to the diagonal when causal):
    ST = K_kb QT^T            (16 keys x 16 queries; TensorFMA32)
    ST += MASK                (diagonal block, causal only)
    m_new = max(m, max_j ST[j])
    alpha = 2^(m - m_new)     (0 on the first block, since m = -inf)
    PT[j] = 2^(ST[j] - m_new)
    l = l * alpha + sum_j PT[j]
    OT = OT * alpha + V_kb^T PT    (TensorFMA32; the first block stores)
    m = m_new
O_block = (OT / l)^T
```

Each segment, a run of key blocks of one item visited in ascending or
descending order (see [Distribution](#distribution)), sets `m` to -inf and
`l` to 0 before its first block, so `alpha` is
`2^(-inf) = 0` on that block. `OT` is not initialised: the first `P V`
product is stored rather than accumulated, since a NaN left in the workspace
by an earlier item or launch would survive multiplication by zero. In the
causal case every query row has at least
its diagonal key unmasked, so `l` is never zero.

The algorithm was checked against an f64 reference in a NumPy model before
implementation (single tile, several key blocks, causal, both V layouts,
`scale = 1` and `head_dim = 128`); the largest absolute difference was
1.9e-6.

## Distribution

As in `sgemm-rs`, only the even hart of each Minion issues tensor and PS
instructions; the odd hart returns immediately.

### Causal imbalance

Version 0.1.0 assigned whole items (a head and 16 queries) to Minions. Under a
causal mask the items of a head differ in cost: query block `q` visits `q + 1`
key blocks, so the last query block of a 512-token head visits 32 against a
mean of 16.5, and with one item per Minion the launch lasted as long as the
longest item (see [Measured performance](#measured-performance)).

### K and V sharing

A first 0.2.0 design divided the (query block, key block) pairs of the launch
into contiguous ranges of equal size, one per Minion, splitting items where
the ranges required and combining the parts through L3. On aifoundry3 it was
correct in every case but no faster: the causal 32-head 512 x 512 case took
1,349,272 and 1,352,766 cycles, against 1,227,663 and 1,287,691 under 0.1.0.

A diagnostic case located the cause. With 1,024 heads of one query block
each (16 x 512, `head_dim` 64), every Minion performs the same work as in the
non-causal 32-head 512 x 512 case, but streams K and V that no other Minion
reads. It took 7,009,486 cycles, against 1,293,375: 5.4 times longer, at an
aggregate K and V rate of about 23 GB/s. The kernel is bound by its K and V
loads, and in the throughput cases the shire L2 cache serves the 32 Minions
of a shire with one fetch per line, because they read the same key block of
the same head at about the same time. The equal ranges started Minions at
different key blocks of different items, and that sharing was lost.

### Lockstep schedules

The schedules of 0.2.0 therefore keep the Minions of a shire in step: at step
`t` of a task the key block read is `t` or `n - t` (`n = seq_q / 16`). The
online softmax is indifferent to the order in which a query block visits its
key blocks, which the pair schedules exploit by walking the second query
block of a task in descending order. With `c = n / 2 + 1`:

| Schedule | `AttentionArgs::schedule` | A task of a head |
|---|---|---|
| items | 0 | query block `p` over key blocks `0 .. p + 1` (causal) or `0 .. n` |
| pairs (causal) | 1 | query block `p` over `0 ..= p`, then query block `n - 1 - p` over `n - 1 - p` down to 0; a singleton middle task when `n` is odd |
| split pairs (causal) | 2 | task `j >= c`: query block `j` over `0 .. c`, then combine; task `j < c`: query block `j` whole, then query block `n - 1 - j` over `n - 1 - j` down to `c`, published |

Tasks are numbered head-major. Shire `s` takes tasks `[s k, (s + 1) k)` with
`k = ceil(tasks / n_shires)`, so that the tasks of a head stay together in
one shire and a small launch still uses every shire, and Minion `m` of the
shire takes its tasks `m, m + 32, ..`. Items are dealt exactly as in 0.1.0.
`et_llm::abi::AttentionSchedule` implements the schedules once, in `no_std`
code that the kernel and the host share, and reports the critical path (the
most key blocks visited by one Minion):

| Causal 32 heads, 512 x 512 | items | pairs | split pairs |
|---|---|---|---|
| 32 shires | 32 | 33 | 17 |
| 16 shires | 64 | 33 | not applicable |

Pairs equalise the tasks but halve their number, so on 32 shires they leave
half the Minions idle and gain nothing; they help when there are more items
than Minions. Split pairs give every query block a Minion and shorten the
critical path to about `n / 2 + 1` key blocks, at the cost of one combination
per divided query block. On aifoundry3 (32 shires, 2026-12-18) the causal
32-head 512 x 512 case took, in one run of the example:

| Schedule | Critical path | Cycles | Relative to items |
|---|---|---|---|
| items | 32 | 1,342,908 | 1.00 |
| pairs | 33 | 1,219,601 | 1.10 |
| split pairs | 17 | 1,039,464 | 1.29 |

Items took 1,227,663 to 1,287,691 cycles in earlier runs, so run-to-run
variation is several per cent; against the fastest of those, split pairs is
1.18 times faster. The gain falls short of the critical path. With about
80,000 cycles fixed and 30,000 for the combination, a key-block step costs
about 55,000 cycles under split pairs, against 35,000 to 40,000 under items,
pairs and the non-causal case. Split pairs is the only schedule in which all
32 Minions of a shire are active while two distinct key blocks are read in
each step; pairs reads two blocks with 16 Minions, and the non-causal case
one block with 32, and neither slows. The resource that saturates is not yet
identified.

For short sequences split pairs loses. A second run compared the two
schedules at three lengths (causal, `head_dim` 64):

| Heads x sequence | Query blocks | Split pairs | Items | Ratio |
|---|---|---|---|---|
| 8 x 128 | 8 | 417,704 | 385,032 | 1.08 |
| 16 x 256 | 16 | 560,370 | 609,553 | 0.92 |
| 32 x 512 | 32 | 1,049,350 | 1,301,575 | 0.81 |

At 8 query blocks the extra query preparation and the combination outweigh
the three key blocks saved, hence the threshold of 16. Pairs took 518,393
cycles at 8 x 128, its 32 tasks giving each shire a single Minion and so no
sharing at all.

Unless `AttentionShape::schedule` fixes one,
`AttentionShape::resolved_schedule` chooses: items without causal masking,
or with fewer than 16 query blocks per head
(`PAIR_SCHEDULE_MIN_QUERY_BLOCKS`); otherwise split pairs when
`batch_heads * seq_q / 16 <= 32 n_shires`, and pairs when not.

### Combination under split pairs

Task `j < c` performs its second segment with `m`, `l` and the unnormalised
`OT` held in the published region of its workspace. It writes the region back
to L3, then writes a flag line holding the launch epoch and writes that back
to L3. Task `j >= c`, after its own `c` key blocks, polls the flag of task
`n - 1 - j`, invalidating the line to L3 before each read. When the flag holds
the epoch, it invalidates the published lines and merges them:

```text
m' = max(m, m_c);   a = 2^(m - m'),   b = 2^(m_c - m')
l  = l a + l_c b;   OT = OT a + OT_c b;   m = m'
```

It then normalises the result and writes the output rows.

Both parts hold a finite `m` for every query: the combining part contains no
masked entry, and the published part contains the diagonal block, in which
every query sees at least its own key. A publishing task waits for nothing,
and split pairs is valid only when every task has a Minion of its own, so no
chain of waits can close on itself. The publisher reaches its flag after
`n + 1 - c` key blocks, no later than the combining task reaches its wait.

The protocol is that of the `channel-bench-rs` kernel
([Coherence model](coherence-model.md)): write-backs to L3 complete before the
flag store issues, and the reader invalidates the flag before every poll.

The epoch distinguishes this launch's flags from those that earlier launches
left in a reused workspace. `attention` takes one from
`et_llm::attention::next_launch_epoch`: nonzero, and distinct from every
other epoch issued in the process.

A flag that does not arrive within 2^31 cycles (about 3.6 s) sets `l` to NaN,
so every output row of the query block reads as NaN. The kernel then returns
status -2, which the firmware reports as a failed launch (`Error::KernelLaunch`,
status 1); the NaN rows identify the query blocks affected.

The host unit tests check, for every schedule over even and odd block counts
and several shire counts, that each (query block, key block) pair is visited
exactly once, that step `t` of every task reads key block `t` or `n - t`, that
every publishing task's partner combines it and no publisher waits, and that
the Minions take every task exactly once. They also run each schedule in an
f64 model of the online softmax and its combination, and compare every output
with the exact softmax to 1e-12.

## Workspace and coherence

Minion `m` of shire `s` owns a workspace region of
`attention_workspace_bytes_per_minion(head_dim)` bytes at
`workspace + (32 s + m) * size`, laid out in 64-byte lines:

| Lines | Contents |
|---|---|
| `0 .. d` | `QT`: line `t` holds element `t` of the 16 scaled queries |
| `d .. 2d` | `OT`: line `t` holds output element `t` of the 16 queries |
| `2d .. 2d+16` | `PT`: the score, then probability, tile |
| `2d+16 .. 2d+32` | `PV`: the `V^T PT` product of the current block |
| `2d+32 .. 2d+48` | `MASK`: line `j`, lane `i` is -inf if `i < j`, else 0 |
| `2d+48 .. 2d+52` | `m`, `l`, `alpha` and one spare line |
| `2d+52 .. 3d+52` | published `OT` |
| `3d+52`, `3d+53` | published `m` and `l` |
| `3d+54` | flag: the epoch, once the published lines are in L3 |

`alloc_workspace` allocates `attention_workspace_bytes(head_dim, n_shires)`
bytes, one region per Minion of the launched shires. The workspace may be reused by later
launches with the same `head_dim` and shire count, provided they do not run
concurrently; its contents need not be initialised. The published lines and
the flag of a region are written only by the Minion that owns the region, so
the invalidations of other Minions discard no dirty data.

TensorLoad, TensorLoadTranspose32 and TensorLoadB read memory past the L1 data
cache (see [Tensor extension](tensor-extension.md) and
[Coherence model](coherence-model.md)). `QT` and `PT`, which the hart writes
with ordinary or PS stores and the tensor unit then reads, are therefore
written back to L2 before each tensor load. Q is invalidated in L1 before the
hart reads it, and O is written back to memory before the kernel returns, so
that the host's DMA observes it.

It is not known whether the firmware cleans the L2 cache between launches. The
example therefore allocates fresh device memory for each case rather than
rewinding its allocator, so that no case can read lines another launch left
dirty.

## Floating point and the compiler

Each `et_kernel::simd` call clobbers every FP register, and values held in
f0..f31 between calls are invisible to the compiler. The kernel's compiled code
must therefore not use floating point itself: the scale arrives in
`AttentionArgs` as a bit pattern, and the transposing copies of Q and O move
`u32` values. A kernel that mixed compiler-generated FP arithmetic with the
`simd` wrappers would have its values overwritten without warning.

## Host API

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

`AttentionShape::new` sets `scale` to `1 / sqrt(head_dim)`. `attention_args`,
which `attention` calls, rejects before launch any shape that the kernel cannot
run: a dimension that is zero or not a multiple of 16, a scale that is zero or
not finite (also after multiplication by log2(e)), `causal` with
`seq_q != seq_kv`, a shire count outside 1 to 63, a zero epoch, a schedule
that does not apply (pairs or split pairs without causal masking, or split
pairs with more than `32 n_shires` tasks), and any buffer that is misaligned
or too small for the shape. `attention` also rejects a launch whose shires
`0..n_shires` are not all present. The kernel repeats the checks that protect
itself and returns a non-zero status if they fail.

## Measured performance

The figures below are those of 0.1.0, on aifoundry3 (600 MHz, 32 shires,
2026-12-18); every case of the example passed. Under 0.2.0 the non-causal
cases run as before (the 0.2.0 run gave 1,242,570 cycles for the non-causal
throughput case), as do the causal cases of fewer than 16 query blocks; the
causal throughput case moves to the split-pairs schedule (see
[Lockstep schedules](#lockstep-schedules)).
FLOP counts are those executed: `4 * seq_q * seq_kv * head_dim` per head, and
for the causal cases only the key blocks visited. Device rates are derived from
the kernel's cycle count; wall rates include the launch.

| Case | Heads | seq_q x seq_kv | head_dim | Cycles | GFLOP/s (device) | Max error |
|---|---|---|---|---|---|---|
| single tile | 1 | 16 x 16 | 16 | 79,652 | 0.12 | 1.1e-7 |
| multi-block | 4 | 64 x 128 | 64 | 370,740 | 13.6 | 3.3e-7 |
| multi-block, V transposed | 4 | 64 x 128 | 64 | 341,634 | 14.7 | 3.3e-7 |
| causal | 8 | 128 x 128 | 64 | 383,684 | 29.5 | 4.2e-7 |
| sharp softmax | 4 | 64 x 256 | 64 | 565,965 | 17.8 | 5.9e-6 |
| head_dim 128 | 4 | 128 x 256 | 128 | 1,028,277 | 39.2 | 3.7e-7 |
| throughput, causal | 32 | 512 x 512 | 64 | 1,227,663 | 541 | 5.5e-7 |
| throughput, non-causal | 32 | 512 x 512 | 64 | 1,240,715 | 1,039 | 5.1e-7 |

The small cases are dominated by the fixed cost of a launch (the single tile
takes about 130 us). The transposed V layout takes 3 to 8 per cent fewer cycles than the
row-major layout in the cases measured in both, since a plain TensorLoad
replaces TensorLoadTranspose32.

The two throughput cases take almost the same time although the causal case
executes about half the operations. Both have 32 x 32 = 1,024 items, so each
shire receives one head and each Minion one block of 16 queries; under the
causal mask the Minion holding query block 31 still visits all 32 key blocks,
and the launch lasts as long as that Minion. Version 0.2.0 schedules causal
launches by pairs of query blocks (see [Distribution](#distribution)).

## Running the example

```bash
( cd et-llm-k-rs && cargo build --release )
L=et-llm-k-rs/target/riscv64imac-unknown-none-elf/release
cargo run --release -p et-llm-rs --example attention -- $L/attention-rs [n_shires]
```

The example runs single-tile, multi-block, causal, sharp-softmax and
`head_dim = 128` cases in both V layouts. It runs causal cases under each
schedule, with an even and an odd number of query blocks, a non-causal case
with 32 more items than Minions, and the diagnostic case without K and V
sharing. It compares every output element with an f64 reference (absolute
tolerance 1e-4), and reports the schedule, its critical path in key blocks,
cycles and GFLOP/s, including for throughput cases of 32 heads at 512 x 512:
non-causal, and causal under each of the three schedules.
