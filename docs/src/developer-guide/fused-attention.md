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
crates carry their own version (0.1.0) and changelog. The kernel crate uses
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

Each item sets `m` to -inf and `l` to 0 before its first block, so `alpha`
is `2^(-inf) = 0` on that block. `OT` is not initialised: the first `P V`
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
instructions; the odd hart returns immediately. The `batch_heads * seq_q / 16`
items are shire-blocked: shire `s` takes the contiguous range beginning at
`s * ceil(items / n_shires)`, and its 32 Minions take those items cyclically.
Items are numbered head-major, so the Minions of one shire work on one or two
heads at a time and share their K and V through the shire's L2 cache.

A launch on 32 shires has 1,024 working Minions, and so needs at least 1,024
items (for example 32 heads of 512 queries) to occupy them all.

## Workspace and coherence

Each Minion owns a private workspace of
`attention_workspace_bytes_per_minion(head_dim)` bytes at
`workspace + global_minion * size`, laid out in 64-byte lines:

| Lines | Contents |
|---|---|
| `0 .. d` | `QT`: line `t` holds element `t` of the 16 scaled queries |
| `d .. 2d` | `OT`: line `t` holds output element `t` of the 16 queries |
| `2d .. 2d+16` | `PT`: the score, then probability, tile |
| `2d+16 .. 2d+32` | `PV`: the `V^T PT` product of the current block |
| `2d+32 .. 2d+48` | `MASK`: line `j`, lane `i` is -inf if `i < j`, else 0 |
| `2d+48 .. 2d+52` | `m`, `l`, `alpha` and one spare line |

`alloc_workspace` allocates `attention_workspace_bytes(head_dim, n_shires)`
bytes, one region per Minion of the launched shires. The workspace may be
reused by later launches with the same `head_dim` and shire count; its
contents need not be initialised.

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
`seq_q != seq_kv`, a shire count outside 1 to 63, and any buffer that is
misaligned or too small for the shape. `attention` also rejects a launch whose
shires `0..n_shires` are not all present. The kernel repeats the checks that protect itself and returns a
non-zero status if they fail.

## Measured performance

On aifoundry3 (600 MHz, 32 shires, 2026-12-18) every case of the example passed.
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
and the launch lasts as long as that Minion. Balancing the causal case requires
items to be divided by key range as well as by query block, with the partial
results combined afterwards, or more items than Minions with the long and short
query blocks of a head paired on one Minion.

## Running the example

```bash
( cd et-llm-k-rs && cargo build --release )
L=et-llm-k-rs/target/riscv64imac-unknown-none-elf/release
cargo run --release -p et-llm-rs --example attention -- $L/attention-rs [n_shires]
```

The example runs single-tile, multi-block, causal, sharp-softmax and
`head_dim = 128` cases in both V layouts, compares every output element with
an f64 reference (absolute tolerance 1e-4), and reports cycles and GFLOP/s for
two throughput cases of 32 heads at 512 x 512.
