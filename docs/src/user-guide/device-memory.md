# Device memory

Device DRAM is managed by a bump allocator on the [`Device`] handle. There are
two layers:

- the low-level, byte-oriented primitives ([`Device::alloc`],
  [`Device::memcpy_h2d`], [`Device::memcpy_d2h`]), and
- the typed buffers ([`DeviceBuffer<T>`], [`PaddedArray<T>`]) layered on top,
  which carry element type and count so call sites need no byte arithmetic or
  `unsafe` slice casts.

Prefer the typed layer for data; reach for the raw primitives for opaque byte
regions such as trace buffers.

## Typed buffers

Upload a host slice and get back a typed handle; download into a typed `Vec`:

```rust,ignore
let host_in: Vec<u32> = (0..n).collect();

let input = device.upload(&host_in)?;          // DeviceBuffer<u32>
let output = device.alloc_array::<u32>(n)?;     // uninitialised DeviceBuffer<u32>

// ... launch a kernel that reads `input.addr()` and writes `output.addr()` ...

let result: Vec<u32> = device.download(&output)?;
```

[`DeviceBuffer::addr`] gives the device address to hand to a kernel as an
argument (see [Launching kernels](launching-kernels.md)). The element type is
bounded by [`DevicePod`], an unsafe marker implemented for the integer and float
scalars; implement it for your own `#[repr(C)]` plain-old-data structs to store
them.

## Cache-line-padded arrays

When distinct harts each write their own result, put each result on its own cache
line. The ET-SoC-1 is software-coherent, so two harts writing different values
into the *same* cache line corrupt each other silently (false sharing). See the
[Coherence model](../developer-guide/coherence-model.md).

[`PaddedArray<T>`] encodes this on the host side: it lays out one element per
cache line, and pairs with the device-side `Grid::output_cell`, which writes
hart *h*'s result at `base + h * CACHE_LINE`.

[`CachePadded<T>`] (from `et_abi`, re-exported by `et_soc1`) is the
device-side counterpart: a `#[repr(align(64))]` wrapper that forces `T` onto
its own cache line regardless of surrounding allocation layout. Use it for any
per-hart value you place in a manually managed array or struct.

```rust,ignore
let partials = device.alloc_padded::<u64>(n_harts)?;   // one u64 per cache line

// ... launch; each hart writes its own cell ...

let parts: Vec<u64> = device.download_padded(&partials)?;  // one u64 per line
let total: u64 = parts.iter().sum();
```

## Raw regions

For buffers the device fills in an opaque format (for example a trace buffer),
use the untyped primitives directly:

```rust,ignore
let trace_buf = device.alloc(8 * 1024 * 1024)?;   // DeviceRegion { addr, size }
// ... launch with tracing into trace_buf ...
let mut host = vec![0u8; trace_buf.size as usize];
device.memcpy_d2h(trace_buf.addr, &mut host)?;
```

## Staging and pinned host buffers

`memcpy_h2d` and `memcpy_d2h` copy through host staging buffers that the
device keeps between calls, so a transfer pays no mapping cost. A transfer of
up to half the staging capacity (16 MiB by default, set with
[`Device::set_staging_capacity`]) uses one buffer; a larger transfer is split
into half-capacity chunks pipelined through two buffers, so the host copy of
one chunk overlaps the DMA of the other.

For large or repeated transfers, [`Device::alloc_pinned`] returns a
[`PinnedBuffer`] that the device reads and writes directly;
[`Device::memcpy_h2d_pinned`] and [`Device::memcpy_d2h_pinned`] then issue the
DMA with no host copy. On aifoundry3 a 64 MiB transfer in either direction
takes about 8.5 ms (7.9 GB/s) from a pinned buffer, against about 11.9 ms
(5.6 GB/s) staged, roughly 70% of the staged time.

```rust,ignore
let mut pinned = device.alloc_pinned(64 << 20)?;
pinned.as_mut_slice().fill(0);                // produce the data in place
device.memcpy_h2d_pinned(&mut pinned, input.addr())?;
```

If a transfer fails whilst the device may still be accessing a staging or
pinned buffer (a timeout or a transport error), the mapping is deliberately
leaked and the pinned buffer becomes empty, so the device can never write to
memory the host has since reused.

## Notes on the allocator

- Allocation is a forward-only bump within the device's user DRAM region.
  Individual regions are not freed, but a whole span can be reclaimed at once with
  the arena pattern: [`Device::alloc_mark`] records a position and
  [`Device::reset_to`] rewinds to it. Regions allocated after the mark must not be
  used once reset.
- Kernel arguments are written into internal argument slots, one for each
  launch in flight; a slot is reused once its launch has been collected, so
  repeated launches do not each consume a region.
- Regions are aligned to `max(dma_alignment, 64)` bytes (at least one full
  cache line), so two adjacent allocations can never share a line. This
  prevents false-sharing corruption even when the allocated sizes are small.
- Load kernels before allocating other regions, so the kernel lands at the DRAM
  base that matches its link address (see [Writing kernels](../developer-guide/writing-kernels.md)).

[`Device`]: https://docs.rs/et-rs/latest/et_soc1/struct.Device.html
[`Device::alloc`]: https://docs.rs/et-rs/latest/et_soc1/struct.Device.html#method.alloc
[`Device::alloc_mark`]: https://docs.rs/et-rs/latest/et_soc1/struct.Device.html#method.alloc_mark
[`Device::set_staging_capacity`]: https://docs.rs/et-rs/latest/et_soc1/struct.Device.html#method.set_staging_capacity
[`Device::alloc_pinned`]: https://docs.rs/et-rs/latest/et_soc1/struct.Device.html#method.alloc_pinned
[`Device::memcpy_h2d_pinned`]: https://docs.rs/et-rs/latest/et_soc1/struct.Device.html#method.memcpy_h2d_pinned
[`Device::memcpy_d2h_pinned`]: https://docs.rs/et-rs/latest/et_soc1/struct.Device.html#method.memcpy_d2h_pinned
[`PinnedBuffer`]: https://docs.rs/et-rs/latest/et_soc1/struct.PinnedBuffer.html
[`Device::reset_to`]: https://docs.rs/et-rs/latest/et_soc1/struct.Device.html#method.reset_to
[`Device::memcpy_h2d`]: https://docs.rs/et-rs/latest/et_soc1/struct.Device.html#method.memcpy_h2d
[`Device::memcpy_d2h`]: https://docs.rs/et-rs/latest/et_soc1/struct.Device.html#method.memcpy_d2h
[`DeviceBuffer<T>`]: https://docs.rs/et-rs/latest/et_soc1/buffer/struct.DeviceBuffer.html
[`DeviceBuffer::addr`]: https://docs.rs/et-rs/latest/et_soc1/buffer/struct.DeviceBuffer.html#method.addr
[`PaddedArray<T>`]: https://docs.rs/et-rs/latest/et_soc1/buffer/struct.PaddedArray.html
[`CachePadded<T>`]: https://docs.rs/et-abi/latest/et_abi/struct.CachePadded.html
[`DevicePod`]: https://docs.rs/et-rs/latest/et_soc1/buffer/trait.DevicePod.html
[`DramInfo`]: https://docs.rs/et-rs/latest/et_soc1/transport/struct.DramInfo.html
