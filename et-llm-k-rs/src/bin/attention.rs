//! Device kernel: fused scaled-dot-product attention with an online softmax.
//!
//! For each head, computes `O = softmax(Q K^T * scale) V` (arguments:
//! `et_llm::abi::AttentionArgs`) without forming the `seq_q x seq_kv` score
//! matrix, in the manner of FlashAttention: keys are visited in blocks of 16,
//! and a running row maximum `m`, row sum `l` and unnormalised output `O` are
//! rescaled as each block arrives.
//!
//! # Mapping onto the Minion
//!
//! | Operation | Implementation |
//! |---|---|
//! | `Q K^T` | TensorFMA32, accumulated over `head_dim / 16` tiles |
//! | scaling by `scale * log2(e)` | `FMUL.PS`, applied once to the query block |
//! | causal mask | `FADD.PS` of a 0 / -inf tile, diagonal block only |
//! | block row maximum | `FMAX.PS` reduction across the 16 key registers |
//! | exponential | `FEXP.PS` (2^x; the log2(e) factor is in the scale) |
//! | block row sum | `FADD.PS` reduction across the 16 key registers |
//! | rescaling of `l` and `O` | `FMADD.PS` |
//! | `P V` | TensorFMA32, V transposed by TensorLoadTranspose32 |
//! | final normalisation | `FRCP.PS` and `FMUL.PS` |
//!
//! # Transposed orientation
//!
//! The kernel computes the transposed scores `S^T = K_block (Q_block scale)^T`:
//! TensorFMA32 leaves row `j` of its 16 x 16 result in `f[2j]` (queries 0..7)
//! and `f[2j + 1]` (queries 8..15), so with keys as rows every PS register
//! holds one key for eight queries. The softmax statistics of a query are then
//! reductions across registers (`FMAX.PS` and `FADD.PS` lane by lane) rather
//! than across the lanes of one register, which the PS unit cannot do in one
//! instruction. The output accumulates likewise transposed, `O^T = V^T P^T`.
//!
//! # Per-item algorithm
//!
//! A work item is one head and one block of 16 queries.
//!
//! ```text
//! QT = (Q_block * scale * log2 e)^T             head_dim lines of 16 queries
//! m = -inf; l = 0
//! for each key block kb (up to the diagonal when causal):
//!     ST = K_kb QT^T            (16 keys x 16 queries; TensorFMA32)
//!     ST += MASK                (diagonal block, causal only)
//!     m_new = max(m, max_j ST[j])
//!     alpha = 2^(m - m_new)     (0 on the first block, since m = -inf)
//!     PT[j] = 2^(ST[j] - m_new)
//!     l = l * alpha + sum_j PT[j]
//!     OT = OT * alpha + V_kb^T PT    (TensorFMA32; the first block stores)
//!     m = m_new
//! O_block = (OT / l)^T
//! ```
//!
//! # Distribution
//!
//! As `sgemm-rs`: only the even hart of each Minion works. Items are
//! shire-blocked: shire `s` takes the contiguous items
//! `[s * ceil(items / n_shires), ...)`, and its 32 Minions take those
//! cyclically. Items are ordered head-major, so the Minions of a shire share
//! the K and V of one or two heads in the shire's L2 cache.
//!
//! # Memory and coherence
//!
//! Each Minion has a private workspace (`attention_workspace_bytes_per_minion`)
//! at `workspace + global_minion * size`, laid out in 64-byte lines:
//!
//! | Lines | Contents |
//! |---|---|
//! | `0 .. d` | `QT`: line `t` holds element `t` of the 16 scaled queries |
//! | `d .. 2d` | `OT`: line `t` holds output element `t` of the 16 queries |
//! | `2d .. 2d+16` | `PT`: the score, then probability, tile |
//! | `2d+16 .. 2d+32` | `PV`: the `V^T PT` product of the current block |
//! | `2d+32 .. 2d+48` | `MASK`: line `j`, lane `i` is -inf if `i < j`, else 0 |
//! | `2d+48`, `+49`, `+50` | `m`, `l` and `alpha` for the 16 queries |
//!
//! TensorLoad, TensorLoadTranspose32 and TensorLoadB read memory past the L1
//! data cache. `QT` and `PT`, which the hart writes and the tensor unit then
//! reads, are therefore written back to L2 first. Q is invalidated before the
//! hart reads it, and O is written back to memory after.
//!
//! # Floating point and the compiler
//!
//! Every FP register is clobbered by each `et_kernel::simd` call, and values
//! held in f0..f31 between calls are invisible to the compiler. The compiled
//! code must therefore not use floating point itself: the scale arrives as a
//! bit pattern, and the transposing copies of Q and O move `u32` values.

#![no_std]
#![no_main]

use core::ptr::{read_volatile, write_volatile};

use et_abi::{CACHE_LINE, DeviceArgs, MINIONS_PER_SHIRE};
use et_kernel::cache::{CacheDest, cache_invalidate, cache_writeback, cache_writeback_to};
use et_kernel::simd::{
    C_TILE_BYTES, broadcast_ps_bits, fadd_ps, fexp_ps, fmadd_ps, fmax_ps, fmul_ps, frcp_ps,
    fsub_ps, load_ps, store_c_tile, store_ps,
};
use et_kernel::tensor::{
    TensorEvent, fma32_xs, tensor_fma32, tensor_load, tensor_load_b, tensor_load_transpose32,
    tensor_wait,
};
use et_kernel::{hart_id, kernel_entry, shire_id};
use et_llm::abi::{
    ATTENTION_BLOCK, ATTENTION_V_ROW_MAJOR, ATTENTION_V_TRANSPOSED, AttentionArgs,
    attention_workspace_bytes_per_minion,
};

kernel_entry!();

/// Rows (and columns) of one tile.
const BLOCK: usize = ATTENTION_BLOCK as usize;
/// Bytes of one cache line, which holds one 16-lane row of f32.
const LINE: usize = CACHE_LINE;
/// Byte offset of lanes 8..15 within a line: the second register of a pair.
const HIGH_HALF: usize = 32;
/// Bit pattern of f32 negative infinity.
const NEGATIVE_INFINITY_BITS: u32 = 0xFF80_0000;
/// TensorLoad ROWS field for 16 rows, and TensorFMA32 AROWS and ACOLS.
const LAST_ROW: u8 = (BLOCK - 1) as u8;
/// TensorFMA32 BCOLS for 16 output columns (four groups of four).
const FULL_WIDTH_BCOLS: u8 = 3;

/// Return code for arguments that the host launcher would have rejected.
const STATUS_BAD_ARGUMENTS: i64 = 1;

/// Addresses of one Minion's workspace regions.
#[derive(Clone, Copy)]
struct Workspace {
    query_transposed: usize,
    output_transposed: usize,
    probabilities: usize,
    product: usize,
    mask: usize,
    row_maximum: usize,
    row_sum: usize,
    rescale: usize,
}

impl Workspace {
    fn new(base: usize, head_dim: usize) -> Self {
        let probabilities = base + 2 * head_dim * LINE;
        let product = probabilities + C_TILE_BYTES;
        let mask = product + C_TILE_BYTES;
        let row_maximum = mask + C_TILE_BYTES;
        Self {
            query_transposed: base,
            output_transposed: base + head_dim * LINE,
            probabilities,
            product,
            mask,
            row_maximum,
            row_sum: row_maximum + LINE,
            rescale: row_maximum + 2 * LINE,
        }
    }
}

/// Problem dimensions, converted once to `usize`.
#[derive(Clone, Copy)]
struct Dimensions {
    seq_q: usize,
    seq_kv: usize,
    head_dim: usize,
    causal: bool,
    v_transposed: bool,
}

#[unsafe(no_mangle)]
pub extern "C" fn entry_point(args_ptr: usize) -> i64 {
    // SAFETY: the firmware staged a valid AttentionArgs at args_ptr.
    let args: &AttentionArgs = unsafe { AttentionArgs::from_ptr(args_ptr as *const u8) };

    // Only the even hart of each Minion issues tensor and PS instructions.
    let hart = hart_id();
    if hart & 1 != 0 {
        return 0;
    }
    let shire = shire_id();
    let minion_in_shire = (hart & 63) >> 1;
    let global_minion = shire * MINIONS_PER_SHIRE + minion_in_shire;
    if args.n_shires == 0 || global_minion >= args.n_shires * MINIONS_PER_SHIRE {
        return 0;
    }

    // Repeats the launcher's checks that protect the kernel itself: a zero
    // or misaligned dimension would divide by zero or run the tensor unit off
    // the end of a buffer.
    let block = ATTENTION_BLOCK;
    let dimensions_valid = args.batch_heads != 0
        && [args.seq_q, args.seq_kv, args.head_dim]
            .iter()
            .all(|&value| value != 0 && value % block == 0)
        && (args.causal == 0 || args.seq_q == args.seq_kv)
        && (args.v_layout == ATTENTION_V_ROW_MAJOR || args.v_layout == ATTENTION_V_TRANSPOSED);
    if !dimensions_valid {
        return STATUS_BAD_ARGUMENTS;
    }

    let dimensions = Dimensions {
        seq_q: args.seq_q as usize,
        seq_kv: args.seq_kv as usize,
        head_dim: args.head_dim as usize,
        causal: args.causal != 0,
        v_transposed: args.v_layout == ATTENTION_V_TRANSPOSED,
    };
    let workspace_base = args.workspace as usize
        + global_minion as usize * attention_workspace_bytes_per_minion(args.head_dim) as usize;
    let workspace = Workspace::new(workspace_base, dimensions.head_dim);

    // Shire-blocked, then cyclic within the shire (see the module docs).
    let query_blocks = dimensions.seq_q / BLOCK;
    let items = args.batch_heads as usize * query_blocks;
    let shire_size = items.div_ceil(args.n_shires as usize);
    let shire_base = shire as usize * shire_size;
    let shire_items = items.saturating_sub(shire_base).min(shire_size);

    if dimensions.causal && (minion_in_shire as usize) < shire_items {
        // SAFETY: the mask tile lies within this Minion's workspace.
        unsafe { build_causal_mask(workspace.mask) };
    }

    let mut local_item = minion_in_shire as usize;
    while local_item < shire_items {
        let item = shire_base + local_item;
        let head = item / query_blocks;
        let query_block = item % query_blocks;
        // SAFETY: the launcher validated the buffers for these dimensions,
        // and the workspace region is private to this Minion.
        unsafe { attend(args, &dimensions, &workspace, head, query_block) };
        local_item += MINIONS_PER_SHIRE as usize;
    }
    0
}

/// Writes the causal mask tile: line `j` (key), lane `i` (query) is -inf
/// where key `j` follows query `i` (`i < j`), otherwise +0. Added to the
/// diagonal score block, it removes exactly the keys a query may not see.
///
/// # Safety
/// `[mask, mask + 1024)` must be writable and private to this hart.
unsafe fn build_causal_mask(mask: usize) {
    for key in 0..BLOCK {
        for query in 0..BLOCK {
            let bits = if query < key {
                NEGATIVE_INFINITY_BITS
            } else {
                0
            };
            // SAFETY: within the mask tile, per the caller.
            unsafe { write_volatile((mask + key * LINE + query * 4) as *mut u32, bits) };
        }
    }
}

/// Computes the output rows of queries `16 * query_block ..` of `head`.
///
/// # Safety
/// The arguments must describe valid device buffers, and `workspace` must be
/// private to this hart.
unsafe fn attend(
    args: &AttentionArgs,
    dimensions: &Dimensions,
    workspace: &Workspace,
    head: usize,
    query_block: usize,
) {
    let head_dim = dimensions.head_dim;
    let row_bytes = head_dim * 4;
    let block_rows_bytes = BLOCK * row_bytes;
    let first_query = head * dimensions.seq_q + query_block * BLOCK;

    // SAFETY (whole body): addresses derive from validated arguments; the
    // workspace is private; FP registers are used only by the PS and tensor
    // instructions below, the compiled code being integer-only.
    unsafe {
        // QT = (Q_block * scale * log2 e)^T. The transposing copy moves u32
        // so that no compiled floating-point code is needed.
        let query_rows = args.q as usize + first_query * row_bytes;
        cache_invalidate(query_rows, block_rows_bytes);
        for query in 0..BLOCK {
            for element in 0..head_dim {
                let bits =
                    read_volatile((query_rows + query * row_bytes + element * 4) as *const u32);
                write_volatile(
                    (workspace.query_transposed + element * LINE + query * 4) as *mut u32,
                    bits,
                );
            }
        }
        broadcast_ps_bits(args.scale_log2_bits, 2);
        for element in 0..head_dim {
            let line = workspace.query_transposed + element * LINE;
            load_ps(0, line);
            load_ps(1, line + HIGH_HALF);
            fmul_ps::<0, 0, 2>();
            fmul_ps::<1, 1, 2>();
            store_ps(0, line);
            store_ps(1, line + HIGH_HALF);
        }
        // TensorLoadB reads QT past L1.
        cache_writeback_to(CacheDest::L2, workspace.query_transposed, head_dim * LINE);

        // m = -inf, l = 0.
        broadcast_ps_bits(NEGATIVE_INFINITY_BITS, 0);
        store_ps(0, workspace.row_maximum);
        store_ps(0, workspace.row_maximum + HIGH_HALF);
        broadcast_ps_bits(0, 0);
        store_ps(0, workspace.row_sum);
        store_ps(0, workspace.row_sum + HIGH_HALF);

        let key_blocks = if dimensions.causal {
            query_block + 1
        } else {
            dimensions.seq_kv / BLOCK
        };
        for key_block in 0..key_blocks {
            compute_scores(args, dimensions, workspace, head, key_block);
            if dimensions.causal && key_block == query_block {
                apply_mask(workspace);
            }
            update_softmax(workspace);
            accumulate_output(args, dimensions, workspace, head, key_block);
        }

        // O_block = (OT / l)^T.
        load_ps(0, workspace.row_sum);
        load_ps(1, workspace.row_sum + HIGH_HALF);
        frcp_ps(0);
        frcp_ps(1);
        for element in 0..head_dim {
            let line = workspace.output_transposed + element * LINE;
            load_ps(2, line);
            load_ps(3, line + HIGH_HALF);
            fmul_ps::<2, 2, 0>();
            fmul_ps::<3, 3, 1>();
            store_ps(2, line);
            store_ps(3, line + HIGH_HALF);
        }
        let output_rows = args.o as usize + first_query * row_bytes;
        for query in 0..BLOCK {
            for element in 0..head_dim {
                let bits = read_volatile(
                    (workspace.output_transposed + element * LINE + query * 4) as *const u32,
                );
                write_volatile(
                    (output_rows + query * row_bytes + element * 4) as *mut u32,
                    bits,
                );
            }
        }
        cache_writeback(output_rows, block_rows_bytes);
    }
}

/// `PT = K_kb QT^T`: the 16 x 16 transposed score tile of key block
/// `key_block`, already in log2 units, stored to the probability tile.
///
/// # Safety
/// As [`attend`].
unsafe fn compute_scores(
    args: &AttentionArgs,
    dimensions: &Dimensions,
    workspace: &Workspace,
    head: usize,
    key_block: usize,
) {
    let head_dim = dimensions.head_dim;
    let row_bytes = (head_dim * 4) as u64;
    let key_rows = args.k as usize + (head * dimensions.seq_kv + key_block * BLOCK) * head_dim * 4;
    // SAFETY: as `attend`.
    unsafe {
        for tile in 0..head_dim / BLOCK {
            // A: keys 16 kb .. 16 kb + 15, elements 16 t .. 16 t + 15.
            tensor_load(key_rows + tile * BLOCK * 4, 0, LAST_ROW, false, row_bytes);
            tensor_wait(TensorEvent::Load0);
            // B: QT lines 16 t .. 16 t + 15 (element-major, query lanes).
            tensor_load_b(
                workspace.query_transposed + tile * BLOCK * LINE,
                LAST_ROW,
                false,
                LINE as u64,
                true,
            );
            tensor_fma32(fma32_xs(
                FULL_WIDTH_BCOLS,
                LAST_ROW,
                LAST_ROW,
                0,
                true,
                0,
                0,
                tile == 0,
                false,
            ));
            tensor_wait(TensorEvent::Fma);
        }
        store_c_tile(workspace.probabilities);
    }
}

/// Adds the causal mask to the score tile of the diagonal block.
///
/// # Safety
/// As [`attend`]; the mask tile must have been built.
unsafe fn apply_mask(workspace: &Workspace) {
    // SAFETY: as `attend`.
    unsafe {
        for key in 0..BLOCK {
            let scores = workspace.probabilities + key * LINE;
            let mask = workspace.mask + key * LINE;
            load_ps(0, scores);
            load_ps(1, scores + HIGH_HALF);
            load_ps(2, mask);
            load_ps(3, mask + HIGH_HALF);
            fadd_ps::<0, 0, 2>();
            fadd_ps::<1, 1, 3>();
            store_ps(0, scores);
            store_ps(1, scores + HIGH_HALF);
        }
    }
}

/// Online softmax step: updates `m`, computes `alpha = 2^(m - m_new)`,
/// replaces the scores by `2^(s - m_new)`, and updates `l`. Registers: f0/f1
/// `m_new`, f2/f3 the current key row, f4/f5 `m` then `l`, f6/f7 `alpha`,
/// f8/f9 the block row sum.
///
/// # Safety
/// As [`attend`].
unsafe fn update_softmax(workspace: &Workspace) {
    let tile = workspace.probabilities;
    // SAFETY: as `attend`.
    unsafe {
        // Block row maximum, reduced across the 16 key rows.
        load_ps(0, tile);
        load_ps(1, tile + HIGH_HALF);
        for key in 1..BLOCK {
            load_ps(2, tile + key * LINE);
            load_ps(3, tile + key * LINE + HIGH_HALF);
            fmax_ps::<0, 0, 2>();
            fmax_ps::<1, 1, 3>();
        }
        // m_new = max(m, block maximum); alpha = 2^(m - m_new).
        load_ps(4, workspace.row_maximum);
        load_ps(5, workspace.row_maximum + HIGH_HALF);
        fmax_ps::<0, 0, 4>();
        fmax_ps::<1, 1, 5>();
        fsub_ps::<6, 4, 0>();
        fsub_ps::<7, 5, 1>();
        fexp_ps(6);
        fexp_ps(7);
        store_ps(0, workspace.row_maximum);
        store_ps(1, workspace.row_maximum + HIGH_HALF);
        store_ps(6, workspace.rescale);
        store_ps(7, workspace.rescale + HIGH_HALF);

        // P = 2^(s - m_new), and its row sum across the key rows.
        broadcast_ps_bits(0, 8);
        broadcast_ps_bits(0, 9);
        for key in 0..BLOCK {
            let line = tile + key * LINE;
            load_ps(2, line);
            load_ps(3, line + HIGH_HALF);
            fsub_ps::<2, 2, 0>();
            fsub_ps::<3, 3, 1>();
            fexp_ps(2);
            fexp_ps(3);
            store_ps(2, line);
            store_ps(3, line + HIGH_HALF);
            fadd_ps::<8, 8, 2>();
            fadd_ps::<9, 9, 3>();
        }

        // l = l * alpha + block row sum.
        load_ps(4, workspace.row_sum);
        load_ps(5, workspace.row_sum + HIGH_HALF);
        fmadd_ps::<4, 4, 6, 8>();
        fmadd_ps::<5, 5, 7, 9>();
        store_ps(4, workspace.row_sum);
        store_ps(5, workspace.row_sum + HIGH_HALF);

        // TensorLoadB reads PT past L1.
        cache_writeback_to(CacheDest::L2, tile, C_TILE_BYTES);
    }
}

/// `OT = OT * alpha + V_kb^T PT`, one 16-element tile of the head dimension
/// at a time. On the first key block `OT` is stored without rescaling, since
/// its previous contents are undefined (and `0 * NaN` would be NaN).
///
/// # Safety
/// As [`attend`].
unsafe fn accumulate_output(
    args: &AttentionArgs,
    dimensions: &Dimensions,
    workspace: &Workspace,
    head: usize,
    key_block: usize,
) {
    let head_dim = dimensions.head_dim;
    let seq_kv = dimensions.seq_kv;
    // SAFETY: as `attend`.
    unsafe {
        for tile in 0..head_dim / BLOCK {
            // A = V^T for keys 16 kb .. and elements 16 t .., as 16 lines of
            // 16 keys.
            if dimensions.v_transposed {
                let address = args.v as usize
                    + ((head * head_dim + tile * BLOCK) * seq_kv + key_block * BLOCK) * 4;
                tensor_load(address, 0, LAST_ROW, false, (seq_kv * 4) as u64);
            } else {
                let address = args.v as usize
                    + ((head * seq_kv + key_block * BLOCK) * head_dim + tile * BLOCK) * 4;
                tensor_load_transpose32(address, 0, LAST_ROW, false, (head_dim * 4) as u64);
            }
            tensor_wait(TensorEvent::Load0);
            // B = PT: line j holds key j for the 16 queries.
            tensor_load_b(workspace.probabilities, LAST_ROW, false, LINE as u64, true);
            tensor_fma32(fma32_xs(
                FULL_WIDTH_BCOLS,
                LAST_ROW,
                LAST_ROW,
                0,
                true,
                0,
                0,
                true,
                false,
            ));
            tensor_wait(TensorEvent::Fma);

            let output_tile = workspace.output_transposed + tile * C_TILE_BYTES;
            if key_block == 0 {
                store_c_tile(output_tile);
                continue;
            }
            store_c_tile(workspace.product);
            load_ps(4, workspace.rescale);
            load_ps(5, workspace.rescale + HIGH_HALF);
            for element in 0..BLOCK {
                let output = output_tile + element * LINE;
                let product = workspace.product + element * LINE;
                load_ps(0, output);
                load_ps(1, output + HIGH_HALF);
                load_ps(2, product);
                load_ps(3, product + HIGH_HALF);
                fmadd_ps::<0, 0, 4, 2>();
                fmadd_ps::<1, 1, 5, 3>();
                store_ps(0, output);
                store_ps(1, output + HIGH_HALF);
            }
        }
    }
}

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    // No unwinding support; spin indefinitely on panic.
    loop {
        unsafe { core::arch::asm!("wfi") };
    }
}
