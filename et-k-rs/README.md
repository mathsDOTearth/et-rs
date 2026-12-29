# et-k-rs

**Device-side library for writing ET-SoC-1 compute kernels in pure `no_std`
Rust**: the device counterpart to the `et_soc1` host crate, with no C
dependency. The library (`et_kernel`, `src/lib.rs`) provides hart identity, the
U-mode trace write, a hardware `fence`, scratchpad addressing, the safe `Grid`
partitioning abstraction, and wrappers for the tensor extension, the PS SIMD
extension, cache management and the performance counters. Launch-argument
structs are shared with the host launcher through the [`et-abi`](../et-abi)
crate, so the two sides cannot drift on layout. The kernels in `src/bin/` build
on the library and double as worked examples and hardware tests.

## Kernels

- **`hello-rs`** (`src/bin/hello.rs`): every hart writes `"Hello World from
  hart N"` to its trace buffer. A drop-in Rust replacement for the SDK's C
  `hello.c`; reimplements `get_hart_id` (the `hartid` CSR `0xCD0`) and the
  `Trace_String` write directly.
- **`spsc-rs`** (`src/bin/spsc.rs`): a single-producer/single-consumer,
  lock-free, **non-atomic** queue across two harts (plain volatile loads/stores +
  `fence rw,rw`, no atomics, no locks). A coherence *probe*: it showed the
  ET-SoC-1 is **software-coherent**: fence-only cross-hart sharing does not
  propagate (even within one minion), so this needs explicit cache management or
  genuinely shared memory. See the crate root README.
- **`reduce-rs`** (`src/bin/reduce.rs`): a **data-parallel reduction** (sum)
  over a DRAM array across a shire's 64 harts. Each hart reduces its **disjoint**
  slice (`Grid::my_slice`) and writes its **own cache-line-padded** partial cell
  (no false sharing); the host combines. No cross-hart sharing during the kernel,
  so it is coherence-clean and validated on hardware.
- **`sgemm-rs`** (`src/bin/sgemm.rs`): single-precision GEMM (C = A*B) using
  the ET-SoC-1 tensor extension. Tile assignment is **shire-blocked**: each shire
  handles a contiguous slice of the tile grid, improving A-row reuse in the
  shire-shared L2 (+26% at N=4096 over global-cyclic). Only alpha = 1.0 and
  beta = 0.0 are supported; N may be any positive integer (partial last-column
  tile handled via stride-aligned padding). Verified on hardware: 64x64x64 and
  32x20x32 (partial-N) both produce correct results with zero floating-point
  error. See the host-side `sgemm` and `sgemm_partial` examples in `et-rs/`.

The remaining kernels are hardware tests and benchmarks, each driven by the
host example of the same name (see the `et-rs` README):

- **`cache-test-rs`**: every primary hart writes its own cell and applies
  `cache_writeback`, `cache_invalidate` or `cache_flush`; also the payload of
  the `double_buffer` example.
- **`simd-test-rs`**: PS SIMD broadcast and multiply on every Minion.
- **`ps-math-test-rs`**: applies `FEXP.PS`, `FLOG.PS`, `FRCP.PS`, `FADD.PS`,
  `FSUB.PS`, `FMUL.PS`, `FMAX.PS`, `FMIN.PS`, `FMADD.PS` or a plain
  `FLQ2`/`FSQ2` copy to an input array, for error measurement and bit-exact
  checking on the host.
- **`tensor-ext-test`**: FMA16A32, IMA8A32, TensorStoreFromScp,
  TensorLoadL2Scp and TensorLoadInterleave16 on every Minion.
- **`channel-bench-rs`**: a ping-pong between two Minions through device
  memory, with explicit cache operations at a chosen level.
- **`null-rs`**: returns at once; measures fixed launch overhead.

## Tensor extension (`et_kernel::tensor`)

All tensor operations on the ET-SoC-1 are encoded as standard RISC-V
`csrrw xd, <csr>, xs` writes (PRM Chapter 9). No custom opcode or target
feature is required. The `tensor` module exposes
typed, inline-asm wrappers for each instruction:

| Function | CSR | Role |
|---|---|---|
| `tensor_load` | `0x83F` | Async load from DRAM into L1 scratchpad (ID=0 or ID=1). |
| `tensor_load_b` | `0x83F` | Async load from DRAM into the TenB register file (bit 52 set). |
| `tensor_load_interleave16` | `0x83F` | Async load of fp16 B data into the L1 scratchpad in the layout `tensor_fma16a32` expects (32-byte-aligned address). |
| `tensor_load_transpose32` | `0x83F` | Async load of sixteen memory rows of `rows + 1` fp32 values, transposed into L1 scratchpad lines: line `start + j` receives element `j` of every row (column `j`). |
| `tensor_load_l2` | `0x85F` | Async copy from DRAM into the shire's L2 scratchpad lines (bypasses L1 and the L2 cache). |
| `tensor_fma32` | `0x801` | Async FMA32: C += A * B (or C = A * B when `mul_only`). |
| `tensor_fma16a32` | `0x801` | Async fp16 multiply with fp32 accumulation. |
| `tensor_ima8a32` | `0x801` | Async int8 multiply with int32 accumulation in TenC. |
| `tensor_store` | `0x87F` | Async store from FP register file to DRAM. |
| `tensor_store_from_scp` | `0x87F` | Async store from L1 scratchpad lines to DRAM (bit 48 set). |
| `tensor_send` / `tensor_recv` | `0x800` | Hart-to-hart FP register exchange, with an optional combining function (`ReduceFunct`) on receipt. |
| `tensor_wait` | `0x830` | Stall hart until the given `TensorEvent` fires. |
| `tensor_error` | `0x808` | Read latched co-processor error flags (`#[must_use]`). |
| `check_tensor_error` | `0x808` | Returns `Ok(())` or `Err(TensorError)` (typed wrapper). |
| `clear_tensor_error` | `0x808` | Clear the error flags, which otherwise accrue. |
| `set_tensor_mask` | `0x805` | Write per-row FMA enable bits. |

`fma32_xs` constructs the `xs` bit field for `tensor_fma32`, encoding BCOLS,
AROWS, ACOLS, AOFFSET, TENB, BSTART, ASTART, MUL, and MSK from PRM Table 9-4.
The builders for the other instructions (`tensor_load_xs`,
`tensor_load_l2_xs`, `tensor_store_xs` and the rest) live in
`tensor_encoding`, which contains no inline assembly and is compiled for every
target, so that the encodings are unit-tested on the host:

```sh
cargo test --lib --target x86_64-unknown-linux-gnu
```

x31 (`t6`) carries the row stride for `tensor_load`, `tensor_load_b`, and
`tensor_store`; each function sets it atomically with the `CSRRW` inside the
same asm block.

### Usage pattern

```rust,ignore
use et_kernel::tensor::{
    TensorEvent, check_tensor_error, clear_tensor_error, fma32_xs,
    tensor_fma32, tensor_load, tensor_load_b, tensor_store, tensor_wait,
};
use et_kernel::fence;

// Errors accrue until cleared, so discard those of earlier operations.
clear_tensor_error();

// Load A tile into L1 scratchpad (lines 0..arows); ID=false -> Load0.
unsafe { tensor_load(a_addr, 0, arows, /*id=*/false, lda); }
unsafe { tensor_wait(TensorEvent::Load0); }

// Load B tile into TenB register file; ID=true -> Load1, keeping B's
// event independent of the A Load0 above.
unsafe { tensor_load_b(b_addr, acols, /*coop=*/false, ldb, /*id=*/true); }

// Issue FMA: C = A * B (first k-tile) or C += A * B (subsequent).
let xs = fma32_xs(bcols, arows, acols, 0, true, 0, 0, k_tile == 0, false);
unsafe { tensor_fma32(xs); tensor_wait(TensorEvent::Fma); }

// Optional: check for co-processor faults before storing.
check_tensor_error().expect("tensor co-processor fault");

// Store C from FP registers to DRAM, then drain the store and fence.
unsafe { tensor_store(c_addr, arows, ldc); }
unsafe { tensor_wait(TensorEvent::Store); }
fence();
```

## PMU counters (`et_kernel::pmu`)

U-mode-accessible hardware performance counters for characterising kernel
behaviour. Reads `hpmcounterN` (CSR `0xC03 + (N-3)`) without any privilege
escalation.

**RTLMIN-6496 workaround.** All read functions emit four consecutive `csrrs`
instructions for the same CSR in a 16-byte-aligned block (`.align 4`) and
return the fourth value. Even so, a read taken just after the counter passes a
multiple of 128 can be exactly 128 cycles low, so differences between reads
should saturate (`saturating_sub`). `timestamp()` in the library root instead
repeats a single read whilst bits 6:0 are below 16, which avoids such reads in
practice (none in 14 x 10^6 on aifoundry3).

```rust,ignore
use et_kernel::pmu::{PmuEvent, pmu_read};

// Read counter 4 before and after the k-loop; the delta is the number of
// TFMA_WAIT_TENB stall cycles (assuming firmware assigned PmuEvent::TfmaWaitTenb
// to counter 4 via mhpmevent4).
let before = pmu_read(4);
// ... tensor k-loop ...
let after  = pmu_read(4);
let stalls = after.wrapping_sub(before);
```

**Counter availability.** Only `hpmcounter3`-`hpmcounter8` accumulate events;
counters 9-31 are tied to zero by the hardware. `mcycle` (CSR `0xC00`) and
`minstret` (CSR `0xC02`) are also permanently zero; use `PmuEvent::Cycles`
in `hpmcounter3`-`hpmcounter6` and `PmuEvent::RetiredInst0/1` instead
(PRM section 1.3.2).

| Item | Description |
|---|---|
| `pmu_read(counter: u8) -> u64` | Read `hpmcounterN` for N in `3..=8`; counters 9-31 return 0 (RTLMIN-6496 workaround applied). |
| `pmu_read_cycle() -> u64` | Always returns 0 (`mcycle` is tied to zero on ET-SoC-1). |
| `pmu_read_instret() -> u64` | Always returns 0 (`minstret` is tied to zero on ET-SoC-1). |
| `PmuEvent` | 29 Minion-level event codes for `mhpmevent3`-`mhpmevent6` (PRM section 1.3.2, Table 1-3). |
| `NeighborhoodEvent` | 22 neighbourhood-level event codes for `mhpmevent7`-`mhpmevent8` (PRM section 1.3.2, Table 1-4). |

## PS SIMD (`et_kernel::simd`)

The `simd` module provides wrappers for the ET-SoC-1 packed-single (PS) SIMD
extension, gated on `cfg(et_fp_registers)`, which `build.rs` sets when the F
extension is enabled (stable rustc never exposes `target_feature = "f"` to
`cfg`). Encodings are sourced from
`esperanto-opc.h` in the ET-SoC-1 binutils fork (present on `aifoundry3` at
`/home/rich/riscv-gnu-toolchain/gdb/include/opcode/esperanto-opc.h`).

| Item | PS instruction | Notes |
|---|---|---|
| `broadcast_ps_bits(bits, dest)` | `FBCX.PS f{dest}, tmp` | Broadcasts a raw 32-bit pattern to all 8 PS lanes of register `dest`. |
| `broadcast_ps(scalar, dest)` | `FBCX.PS f{dest}, tmp` | Broadcasts `scalar` to all 8 PS lanes of register `dest` (0..=31). `fmv.x.w` moves the bit pattern to a GPR first. |
| `fmul_ps_row(row, scratch)` | `FMUL.PS` x 2 | Element-wise multiplies `f[2*row]` and `f[2*row+1]` by pre-broadcast register `f[scratch]`. Call `broadcast_ps` first. |
| `scale_c_row(row, alpha, scratch)` | `FBCX.PS` + `FMUL.PS` x 2 | Convenience wrapper: broadcast then scale. Equivalent to `broadcast_ps(alpha, scratch)` + `fmul_ps_row(row, scratch)`. |
| `PS_SCRATCH_DEFAULT` | n/a | `28` (f28/ft8). Safe for C tiles with at most 14 rows. |
| `load_ps(register, addr)` / `store_ps(register, addr)` | `FLQ2` / `FSQ2` | Full-width (256-bit, unmasked) load and store of one PS register at a 32-byte-aligned address. |
| `fexp_ps(register)` / `flog_ps(register)` / `frcp_ps(register)` | `FEXP.PS` / `FLOG.PS` / `FRCP.PS` | In-place `2^x`, `log2 x` and `1/x` per lane; native. Measured maximum error 1.31, 2.38 and 0.998 ULP respectively (the PRM states 1 ULP). |
| `fadd_ps::<D, L, R>()` / `fsub_ps` / `fmul_ps` | `FADD.PS` / `FSUB.PS` / `FMUL.PS` | `f{D} = f{L} op f{R}` per lane, rounded to nearest even. Register numbers are const generics, so each call is one instruction. |
| `fmax_ps::<D, L, R>()` / `fmin_ps` | `FMAX.PS` / `FMIN.PS` | maximumNumber / minimumNumber per lane (a NaN operand yields the other; -0 orders below +0). |
| `fmadd_ps::<D, F1, F2, A>()` | `FMADD.PS` | `f{D} = f{F1} * f{F2} + f{A}` per lane with a single rounding. |
| `load_c_tile(addr)` / `store_c_tile(addr)` | `FLQ2` / `FSQ2` x 32 | Transfers a whole 16 x 16 fp32 C tile (`C_TILE_BYTES` = 1024) between f0..f31 and memory, row `r` in `f[2r]` and `f[2r+1]`. |

**Scratch register.** `broadcast_ps` clobbers `f[dest]`; choose `dest` so it
does not hold live C-tile data for the row being scaled (i.e. `dest != 2*row`
and `dest != 2*row+1`). For tiles of at most 14 rows, pass `PS_SCRATCH_DEFAULT`
(28). For a full 16-row tile, rows 14 (f28/f29) and 15 (f30/f31) conflict with
f28; the caller must spill f28 with `store_ps`, broadcast alpha into it, scale
the conflicting row, then restore it with `load_ps`.

Hardware-verified on aifoundry3 (2026-09-18): all 1024 Minions produced
correct results for `FBCX.PS` and `FMUL.PS`. The arithmetic wrappers are
checked bit-exactly on silicon by `ps-math-test-rs`; on aifoundry3
(2026-12-18) every lane of all six matched the host model. The PS arithmetic follows
IEEE 754 except that subnormal inputs are read as zero and tiny results are
flushed to zero; `FDIV.PS` is not wrapped, since it traps to machine-mode
emulation (multiply by `frcp_ps` instead). Requires `target-feature=+f` (set in
`.cargo/config.toml`).

## Cache management (`et_kernel::cache`)

The ET-SoC-1 is software-coherent: data written by one Minion reaches another
Minion, or the host, only once it has been written back from L1, and a reader
must invalidate its own stale copy first. The `cache` module wraps the
`evict_va` (CSR `0x89F`) and `flush_va` (CSR `0x8BF`) operations over an
address range:

| Function | Operation |
|---|---|
| `cache_writeback(addr, len)` | Writes dirty lines back to memory (`flush_va`); the lines stay valid. |
| `cache_invalidate(addr, len)` | Writes dirty lines back, then invalidates them (`evict_va`). |
| `cache_flush(addr, len)` | Equivalent to `cache_invalidate`; kept for clarity at call sites. |
| `cache_writeback_to(dst, ...)` / `cache_invalidate_to(dst, ...)` | As above, to a chosen `CacheDest`: `L2`, `L3` or `Mem`. |

Use `Mem` for host visibility, L2 between Minions of one shire and L3 between
shires. Eviction never discards dirty data, so a consumer must not hold dirty
lines in a region another Minion produces. None of these may be applied to an
L2 scratchpad address with destination L3 or memory: the PRM specifies a
bus-error interrupt. See the module documentation and the coherence model in
the book.

## The safety story (`reduce-rs`)

The kernel body is safe Rust over `Grid`: a hart can obtain only its own input
slice and its own output cell, so an out-of-partition access or a cross-hart data
race is *unrepresentable*. The only `unsafe` is a thin, commented boundary that
turns launch arguments and device addresses into typed slices.

## Build

Cross-compiles to the compute harts (RV64IMAC plus F; the Minion has no D
extension, so `riscv64gc` must not be used); target, code model
(`medium` = medany, for the fixed high link address) and linker script are in
`.cargo/config.toml`:

```bash
rustup target add riscv64imac-unknown-none-elf   # once
cargo build --release
# -> target/riscv64imac-unknown-none-elf/release/{hello-rs,reduce-rs,sgemm-rs,...}
```

The library (`--lib`) also compiles on the host target for IDE type-checking and
`rust-analyzer` support. All items that contain RISC-V inline assembly
(`hart_id`, `fence`, `timestamp`, `trace_str`, `kernel_entry!`, `Grid`, and the
`tensor`/`pmu`/`cache` modules) are gated on `#[cfg(target_arch = "riscv64")]`
and are absent on non-RISC-V targets. `MsgBuf`, `device_slice`, `scp_shire_base`,
`CACHE_LINE` and the pure encoding modules `tensor_encoding` and
`cache_encoding` remain available everywhere; the unit tests of the latter two
run under `cargo test --lib --target x86_64-unknown-linux-gnu`. The binary kernels (`hello-rs` etc.)
contain device asm and still require the RISC-V target.

When consuming et-k-rs as a **registry dependency** from a workspace whose
`.cargo/config.toml` sets `[build] target = "riscv64imac-unknown-none-elf"`,
build from **inside** the kernel crate directory so Cargo finds the config:

```bash
# From workspace root via --manifest-path: Cargo may resolve to host target.
# Safer: cd into the crate first.
cd my-kernel && cargo build --release
```

## Kernels in your own crate

A kernel crate outside this repository (or alongside it, as `et-llm-k-rs`
is) depends on `et-k-rs` and needs three things from it: the bare-metal
target, the F extension and the linker script. Cargo does not pass a
dependency's `cargo:rustc-link-arg` on to the binaries of a dependent, so
`et-k-rs` publishes the script's path instead, through the build-script
metadata of its `links = "et_kernel"` key:

| Variable (in the dependent's `build.rs`) | Value |
|---|---|
| `DEP_ET_KERNEL_LINK_LD` | Absolute path of the `link.ld` copied into et-k-rs's `OUT_DIR`. |
| `DEP_ET_KERNEL_FP_REGISTERS` | `1` if the F extension is enabled (and `et_kernel::simd` therefore present), else `0`. |

Both are set only when building for `riscv64`. A minimal `build.rs`:

```rust,ignore
use std::env;

fn main() {
    println!("cargo:rerun-if-env-changed=DEP_ET_KERNEL_LINK_LD");
    if env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("riscv64") {
        return;
    }
    let link_ld = env::var("DEP_ET_KERNEL_LINK_LD").expect("et-k-rs 0.7.0 or later is required");
    println!("cargo:rustc-link-arg-bins=-T{link_ld}");
}
```

Copy this crate's `.cargo/config.toml` (target, `code-model=medium`,
`relocation-model=static` and `+f`), set `panic = "abort"` in both profiles,
and build from inside the crate directory. The entry point of the result
(`readelf -h`) is the same as that of the kernels here, 0x8005801000.
`et-llm-k-rs/build.rs` is a complete example, which also refuses to build
without the F extension.

## Run

Load and launch with the host crate's examples (from the repository root),
emulator or hardware:

```bash
cd et-k-rs && cargo build --release && cd ..
K=et-k-rs/target/riscv64imac-unknown-none-elf/release
cargo run --manifest-path et-rs/Cargo.toml --release --example hello_sysemu --features emu -- $K/hello-rs   # emulator
cargo run --manifest-path et-rs/Cargo.toml --release --example reduce         -- $K/reduce-rs  # hardware
cargo run --manifest-path et-rs/Cargo.toml --release --example spsc           -- $K/spsc-rs    # hardware
cargo run --manifest-path et-rs/Cargo.toml --release --example sgemm          -- $K/sgemm-rs   # hardware; 64x64x64
cargo run --manifest-path et-rs/Cargo.toml --release --example sgemm_partial  -- $K/sgemm-rs   # hardware; 32x20x32 partial-N
```

The `et-rs` README lists every example and the kernel it takes.

## Kernel facts (reference)

- **Entry/exit:** `_start` sets `gp`, calls `entry_point`, then `ecall` with
  `SYSCALL_RETURN_FROM_KERNEL` (8) / `KERNEL_RETURN_SUCCESS` (0). Firmware sets
  the stack pointer.
- **Launch args:** the launch command's `pointer_to_args` is delivered in `a0`
  (not `ra`, despite the SDK docs; verified on device); `a0` flows through
  `_start` into `entry_point`'s first parameter.
- No `.bss` (the linker script asserts it), no heap, no unwinding
  (`panic = "abort"`).

## Publishing

This crate is a separate cargo package from the host crate (and excluded from the
host workspace) because it targets RISC-V bare metal. Its library and demo bins
use RISC-V inline assembly and a linker script, so they cannot be built for the
host target; a crates.io release must therefore verify against the device target:

```bash
cargo publish -p et-abi                                        # dependency first
cargo publish --target riscv64imac-unknown-none-elf              # from et-k-rs/
```

## Thanks

Thanks to AiNEKKO https://nekko.ai/ and AI Foundry https://aifoundry.org/ for allowing me 
time on their community ET-SoC-1 servers to develop this code.

The ET-SoC-1 ET Platform SDK and software emulator can be found on their GitHub: https://github.com/aifoundry-org/et-platform

## Licence

Apache-2.0, matching the ET Platform SDK headers this crate binds to.  
ET-SoC-1 ET Platform API is under the Apache 2 License.