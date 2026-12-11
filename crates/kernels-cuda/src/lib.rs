// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Native CUDA C++ kernels and the metadata that says what each one
//! is - a registry of brain's NATIVE kernels, entirely separate from the
//! portable WGSL catalogue in `kernels`.
//!
//! Swedish Embedded AB implements native GPU kernel libraries and the
//! metadata discipline that keeps them honest. If your team needs expertise
//! in native CUDA kernels that stay checkable rather than becoming
//! folklore, you can procure our services by sending an email to
//! info@swedishembedded.com.
//!
//! # Why this is a separate crate, not a `cuda/` subdirectory of `kernels`
//!
//! The WGSL catalogue is not merely a list of strings - four separate pieces
//! of machinery treat every one of its entries as WGSL text:
//!
//! - the generator that rebuilds `kernels`' const block derives each const
//!   name from the file stem, so a `matmul.cu` next to `matmul.wgsl` is a
//!   name collision, not a new kernel;
//! - the catalogue-validation test compiles EVERY registry entry on the test
//!   device, and CUDA C++ is not a shader the device's WGSL front end can
//!   accept;
//! - the cost-formula ratchet requires a FLOP formula for every registry
//!   entry, keyed by the WGSL kernel's own name and parameter layout;
//! - all five metadata cross-checks (barrier count, declared workgroup size,
//!   packed-int8 dot usage, register-blocking claim, storage dtype) parse
//!   WGSL text and have zero purchase on C++.
//!
//! Putting `.cu` files into that registry would mean excluding them from
//! every one of those - which is a second registry with extra steps. So this
//! crate is that second registry, openly: its own table, its own invariants,
//! its own catalogue gate. Duplication is avoided by ONE discovery path (the
//! two catalogues link to each other), not by one directory.
//!
//! # What a device can do is never written down here
//!
//! [`CudaKernel::min_cc`] is a floor a kernel DECLARES about itself, checked
//! against the instructions its own text uses. It is never a statement about
//! any installed card: which kernel a given device gets is decided by
//! [`best_for`] against a compute capability the caller queried at run time.

use backend_api::select::{Dtype, Op};
use backend_api::ImplSource;

/// A compute capability as `(major, minor)`, exactly as
/// `cuDeviceGetAttribute` reports the two halves. Ordered lexicographically
/// by tuple comparison, which is the ordering NVIDIA's own numbering has.
pub type Cc = (u32, u32);

/// The compute capability that introduced the four-way packed integer dot
/// product (`__dp4a`). This is a property of the CUDA instruction set - the
/// version the instruction first appeared in - not of any device: it exists
/// so a kernel whose body uses the instruction cannot declare a floor below
/// the point at which the instruction exists at all. Devices are asked what
/// they are; source text is held to what it uses.
pub const DP4A_MIN_CC: Cc = (6, 1);

/// The compute capability that introduced the warp-level `mma.sync` int8
/// tensor-core instructions (`m16n8k32`) and `cp.async`: the selection policy's
/// [`backend_api::select::I8_MMA_MIN_CC`], so the floor a kernel declares and
/// the capability the policy hands it rows from are one value. Like
/// [`DP4A_MIN_CC`] this is a property of the instruction set, not of a device:
/// it exists so a kernel whose body issues them cannot declare a lower floor.
pub use backend_api::select::I8_MMA_MIN_CC as MMA_S8_MIN_CC;

/// Output tile edge of the grouped expert GEMMs on tensor cores (`matmul_grouped_bf16_*`): a block covers 128 compacted rows
/// of one expert (the forward's per-expert row tile) by 128 output columns, or a 128 x 128 tile of an expert's weight
/// gradient. A test holds it to the source.
pub const GROUPED_MMA_TILE: u32 = 128;

/// Dynamic shared memory per block of a `matmul_grouped_dq_*` build (`cu/matmul_grouped_dq_mma.cu`): `fmt` 0 MXFP4 or 1 FP8,
/// `dir` 0 the forward (a ring of `stages` 64-deep k-tiles of `bx` bf16 rows of x, 128 raw weight rows and their scales) or 1
/// the input gradient (a ring of 32-deep k-tiles of `bx` bf16 rows of dy, 32 raw weight rows and their scales, then two
/// decoded 32 x 128 bf16 tiles).
pub const fn grouped_dq_shared_bytes(fmt: u32, dir: u32, bx: u32, stages: u32) -> u32 {
    if dir == 0 {
        let (wrow, scales) = if fmt == 0 { (32, 128 * 4) } else { (64, 128) };
        stages * (bx * 128 + GROUPED_MMA_TILE * wrow + scales)
    } else {
        let (raw, scales) = if fmt == 0 { (32 * 64, 32 * 4) } else { (32 * 128, 16) };
        stages * (bx * 32 * 2 + raw + scales) + 2 * 32 * 256
    }
}

/// The compute capability that introduced bulk asynchronous copies (`cp.async.bulk`) and the transaction-counted barriers
/// they complete (`mbarrier` `expect_tx` / `complete_tx`): Hopper. Like [`MMA_S8_MIN_CC`] a property of the instruction set,
/// so a kernel whose body moves memory that way cannot declare a lower floor.
pub const BULK_COPY_MIN_CC: Cc = (9, 0);

/// The compute capability that introduced the FP8 conversions (`cvt.rn.f16x2.e4m3x2`): Ada.
pub const FP8_CVT_MIN_CC: Cc = (8, 9);

/// The compute capability that introduced thread-block clusters and their distributed shared memory: Hopper.
pub const CLUSTER_MIN_CC: Cc = (9, 0);

/// The compute capability that introduced warpgroup matrix multiply (`wgmma.mma_async`, asynchronous tensor-core
/// work reading its operands from shared memory by descriptor): Hopper. The instruction is arch-specific (`sm_90a`),
/// so a kernel using it is also registered with `ArchFeatures::Required`.
pub const WGMMA_MIN_CC: Cc = (9, 0);

/// Dynamic shared memory per block of `matmul_i8_wgmma`: a ring of 4 stages (a 128 x 128 activation tile, a
/// 128 x 128 weight tile and their 4 group scales per row, 36864 bytes each) and 1 KiB to align the ring to the
/// 128-byte swizzle pattern. A test holds it to the source.
pub const I8_WGMMA_DYNAMIC_SHARED_BYTES: u32 = 4 * (2 * 128 * 128 + 2 * 4 * 128 * 4) + 1024;

/// Dynamic shared memory per block of `flash_prefill_f16_hd256_wg_*`: two 32 KiB Q tiles (one per consumer warpgroup), two 32 KiB K
/// stages, one 32 KiB V stage, two 16 KiB raw staging tiles each of K and V, the staged raw row scales (2 x 256 bytes a plane),
/// the K scales of two stages (512 bytes), the V scales (256) and the barriers (64), and 1 KiB to align the tiles to the
/// 128-byte swizzle pattern. A test holds it to the source.
pub const FLASH_PREFILL_WG_DYNAMIC_SHARED_BYTES: u32 = 2 * 32768 + 2 * 32768 + 32768 + 4 * 16384 + 2 * 2 * 256 + 512 + 256 + 64 + 1024;
/// Keys of one tile (and one staged record) of `flash_prefill_f16_hd{128,256}_wgs`.
pub const FLASH_PREFILL_WGS_KEYS: u32 = 128;
/// Bytes of one 128-key fp16 K (or V) tile of `flash_prefill_f16_hd{head_dim}_wgs`.
const fn flash_prefill_wgs_tile_bytes(head_dim: u32) -> u32 {
    FLASH_PREFILL_WGS_KEYS * head_dim * 2
}
/// Dynamic shared memory per block of `flash_prefill_f16_hd{head_dim}_wgs`: two Q tiles of 64 rows (one per consumer
/// warpgroup), a K and a V stage (128 keys of `head_dim` fp16 values each), their row scales (2 x 512 bytes), the four
/// barriers (64 with padding), and 1 KiB to align the tiles to the 128-byte swizzle pattern. A test holds it to the source.
pub const fn flash_prefill_wgs_dynamic_shared_bytes(head_dim: u32) -> u32 {
    2 * 64 * head_dim * 2 + 2 * flash_prefill_wgs_tile_bytes(head_dim) + 2 * 512 + 64 + 1024
}
/// Bytes of one staged record of `flash_prefill_f16_hd{head_dim}_wgs_widen_*` (a K tile, a V tile and their 128 row scales each).
pub const fn flash_prefill_wgs_record_bytes(head_dim: u32) -> u64 {
    2 * flash_prefill_wgs_tile_bytes(head_dim) as u64 + 2 * 512
}
/// Dynamic shared memory per block of `matmul_i8_stream_*` with `bn` weight rows a block, room for `rows` rows of x and
/// `stages` stages (the source's `BRAIN_I8S_STAGE_BYTES` x `BRAIN_I8S_STAGES`): per stage `bn` rows x 128 bytes of
/// weights, `rows` rows of x x 128 bytes and their four scale groups each. A test holds it to the source.
pub const fn i8_stream_dynamic_shared_bytes(bn: u32, rows: u32, stages: u32) -> u32 {
    stages * (bn * 128 + rows * 128 + bn * 16 + rows * 16)
}
/// Dynamic shared memory per block of `matmul_i8_dq_stream_*` with `bn` weight rows a block, room for `rows` rows of x
/// and `stages` stages (the source's `BRAIN_DQS_STAGE_BYTES` x `BRAIN_DQS_STAGES`): per stage `bn` rows x 128 bytes of
/// int8 weights, `rows` rows of x x 256 bytes of bf16 and four f32 scales per weight row. A test holds it to the source.
pub const fn i8_dq_stream_dynamic_shared_bytes(bn: u32, rows: u32, stages: u32) -> u32 {
    stages * (bn * 128 + rows * 256 + bn * 16)
}
/// Dynamic shared memory per block of `matmul_fp8_dq_stream_*` with `bn` weight rows a block, room for `rows` rows of x and
/// `stages` stages: [`i8_dq_stream_dynamic_shared_bytes`] with the one f32 scale of a 128 x 128 block (16 bytes, aligned)
/// where the int8 tier keeps four per weight row. A test holds it to the source.
pub const fn fp8_dq_stream_dynamic_shared_bytes(bn: u32, rows: u32, stages: u32) -> u32 {
    stages * (bn * 128 + rows * 256 + 16)
}
/// Dynamic shared memory per block of `matmul_fp8_dq_wgmma`: the int8 kernel's ([`I8_DQ_WGMMA_DYNAMIC_SHARED_BYTES`]). The FP8
/// build keeps the stage's scale area at the int8 size (it needs 4 bytes of it) so a stage stays a whole number of KiB and
/// every activation tile keeps the 1024-byte alignment of the 128-byte swizzle.
pub const FP8_DQ_WGMMA_DYNAMIC_SHARED_BYTES: u32 = I8_DQ_WGMMA_DYNAMIC_SHARED_BYTES;
/// Dynamic shared memory per block of `matmul_fp8_wgmma`: a ring of 4 stages (a 128-row activation tile and a 128-row weight
/// tile of 128-byte rows, then 1 KiB of scales: 33792 bytes each) and 1 KiB to align the ring to the 128-byte swizzle pattern.
/// A test holds it to the source.
/// Dynamic shared memory per block of the 8-bit decode kernels (`paged_flash_decode_gqa_hd{128,256}_kv8`/`_kvfp8`) at head
/// width `hd`: `BRAIN_DECODE_STAGES` stages of 4 warps' chunks (the source's `STAGE_BYTES`: `hd / 16` pieces of 512 bytes and
/// 32 scales a warp). The merge of the four warps reuses the bytes.
pub const fn flash_decode_kv8_dynamic_shared_bytes(hd: u32) -> u32 {
    FLASH_DECODE_KV8_STAGES * 4 * (hd / 16 * 512 + 128)
}
/// Chunks a warp of the 8-bit decode kernels keeps in flight plus the one it computes (`BRAIN_DECODE_STAGES`).
const FLASH_DECODE_KV8_STAGES: u32 = 2;
/// Dynamic shared memory per block of the bf16 decode kernels (`paged_flash_decode_gqa_hd{128,256}_kvbf16`) at head width `hd`:
/// a ring of `BRAIN_DECODE_STAGES` units (a chunk's keys or its values, `hd / 16` rows of 512 bytes) for each of 4 warps. The
/// merge of the four warps reuses the bytes.
pub const fn flash_decode_bf16_dynamic_shared_bytes(hd: u32) -> u32 {
    FLASH_DECODE_BF16_STAGES * 4 * (hd / 16) * 512
}
/// Units a warp of the bf16 decode kernel keeps in its ring (`BRAIN_DECODE_STAGES`).
const FLASH_DECODE_BF16_STAGES: u32 = 3;
pub const FP8_WGMMA_DYNAMIC_SHARED_BYTES: u32 = 4 * (2 * 128 * 128 + 1024) + 1024;
/// Dynamic shared memory per block of `matmul_i8_dq_mma`: a ring of 3 stages (a 128-row bf16 activation tile of 128-byte rows,
/// the 128 x 64-byte int8 weight tile and its 256 scales) and two 128 x 64 bf16 dequantised weight tiles.
pub const I8_DQ_MMA_DYNAMIC_SHARED_BYTES: u32 = 3 * (128 * 128 + 128 * 64 + 128 * 2 * 4) + 2 * 128 * 128;

/// Dynamic shared memory per block of `matmul_i8_dq_wgmma`: a ring of 5 stages (a 128-row bf16 activation tile of 128-byte rows,
/// a 128-row raw int8 weight tile of 64-byte rows and 256 f32 scales: 25600 bytes each), three 128 x 128-byte dequantised weight
/// tiles and 1 KiB to align the ring to the 128-byte swizzle pattern. A test holds it to the source.
/// Dynamic shared memory per block of `matmul_i8_dq_mma_o2`: 2 stages and one bf16 tile, so two blocks fit an SM80.
pub const I8_DQ_MMA_O2_DYNAMIC_SHARED_BYTES: u32 = 2 * (128 * 128 + 128 * 64 + 128 * 2 * 4) + 128 * 128;

/// Bytes of one ring stage of `matmul_fp8_dq_mma*`: a 128-row bf16 activation tile of 128-byte rows, the 128 x 64-byte E4M3
/// weight tile and 16 scales padded to 128 bytes (the source's `BRAIN_FQM_STAGE_BYTES`). A test holds it to the source.
const FP8_DQ_MMA_STAGE_BYTES: u32 = 128 * 128 + 128 * 64 + 128;
/// Dynamic shared memory per block of `matmul_fp8_dq_mma_o2`: 3 ring stages, so two blocks fit an SM80 (164 KB).
pub const FP8_DQ_MMA_O2_DYNAMIC_SHARED_BYTES: u32 = 3 * FP8_DQ_MMA_STAGE_BYTES;

pub const I8_DQ_WGMMA_DYNAMIC_SHARED_BYTES: u32 = 5 * (128 * 128 + 128 * 64 + 128 * 2 * 4) + 3 * 128 * 128 + 1024;
/// The longest reduction `matmul_nvfp4_gemv_m1_xs` stages (the source's `BRAIN_FP4_XS_MAX_K`), and its dynamic shared memory per
/// block: the activation row as f32.
/// Three blocks of it fit a multiprocessor.
pub const NVFP4_GEMV_XS_MAX_K: u32 = 18432;
pub const NVFP4_GEMV_XS_DYNAMIC_SHARED_BYTES: u32 = NVFP4_GEMV_XS_MAX_K * 4;
/// Dynamic shared memory per block of `matmul_i8_wgstream_*` for `xn` rows of x (the source's
/// `BRAIN_WGS_STAGES` x `BRAIN_WGS_STAGE_BYTES` + `BRAIN_WGS_XP_BYTES` + 1 KiB to align the ring to the 128-byte swizzle
/// pattern): per stage a 128-row weight tile and the x tile at 128 bytes of K a row, and their raw group scales.
pub const fn i8_wgstream_dynamic_shared_bytes(xn: u32) -> u32 {
    4 * (128 * 128 + xn * 128 + 128 * 16 + xn * 16) + 2 * 4 * (xn / 2) * 16 + 1024
}
/// Rows of x of the widest `matmul_i8_wgstream_*` candidate.
pub const I8_WGSTREAM_MAX_ROWS: u32 = 128;
/// Rows of x the many-row streaming candidates (`matmul_i8_stream_r*`) serve per launch.
pub const I8_STREAM_MANY_ROWS: u32 = 64;
/// Dynamic shared memory of `gdn_recur_pool` and its streaming build: one value head's 128 x 128 f32 state (the bf16 build stages half of it).
pub const GDN_RECUR_TILE_F32_BYTES: u32 = 128 * 128 * 4;
/// Dynamic shared memory per block of `matmul_fp8_gemv_f16x_*` with `wt` tiles of eight weight rows, `warps` warps and `stages` ring slots a
/// warp (one line step of 128 k of the tile rows a slot); the warps' partial sums alias the ring after the loop.
pub const fn fp8_gemv_f16x_dynamic_shared_bytes(wt: u32, warps: u32, stages: u32) -> u32 {
    warps * stages * wt * 1024
}
/// Dynamic shared memory per block of `matmul_fp8_wgmma_swap_*` with `bn` weight rows, `nx` rows of x and `stages` ring stages: per stage a
/// swizzled weight tile and x tile of 128-byte rows and 512 bytes of scales, and 1 KiB to align the ring to the 128-byte swizzle pattern.
/// A test holds it to the source.
pub const fn fp8_wgmma_swap_dynamic_shared_bytes(bn: u32, nx: u32, stages: u32) -> u32 {
    stages * (bn * 128 + nx * 128 + 512) + 1024
}
/// Blocks at most of the persistent `matmul_fp8_wgmma_tma` grid: the source's `BRAIN_FWT_MAX_CTAS`, the number of tensor-map slots it keeps.
pub const FP8_TMA_MAX_CTAS: u32 = 132;
/// Dynamic shared memory per block of `matmul_fp8_wgmma_tma` with `stages` ring stages (a 128-row activation tile and a 128-row weight tile
/// of 128-byte rows, then 1 KiB of scales: 33792 bytes each), two mbarriers a stage and 1 KiB to align the ring to the 128-byte swizzle
/// pattern. A test holds it to the source.
pub const fn fp8_wgmma_tma_dynamic_shared_bytes(stages: u32) -> u32 {
    stages * (2 * 128 * 128 + 1024 + 16) + 1024
}
/// Dynamic shared memory per block of `matmul_fp8_wgmma_tma_n256` with `stages` ring stages (a 128-row activation tile and a 256-row weight tile
/// of 128-byte rows: 49152 bytes each), 1 KiB for the two mbarriers a stage, 16 KiB of output boxes (two 1 KiB boxes for each
/// of the eight consumer warps) and 1 KiB to align the ring to the 128-byte swizzle pattern. A test holds it to the source.
pub const fn fp8_wgmma_tma_n256_dynamic_shared_bytes(stages: u32) -> u32 {
    stages * (128 * 128 + 256 * 128) + 1024 + 16 * 1024 + 1024
}
/// Dynamic shared memory per block of `matmul_nvfp4_wgmma` with `stages` ring stages (per stage a 256-row activation tile and the decoded
/// weight tile of 128-byte rows, the 64-byte-row code tile and the 16-byte-row scale tile: 43008 bytes), 24 bytes of mbarriers a stage
/// (256 in all) and 1 KiB to align the ring to the 128-byte swizzle pattern. A test holds it to the source.
pub const fn nvfp4_wgmma_dynamic_shared_bytes(stages: u32) -> u32 {
    stages * (256 * 128 + 128 * 128 + 128 * 64 + 128 * 16) + 256 + 1024
}
/// Dynamic shared memory per block of `matmul_fp8_wgmma_swap_tma_*` with `bn` weight rows a tile and `stages` ring stages (a 64-row x tile and a
/// `bn`-row weight tile of 128-byte rows, 512 bytes of scales and two 8-byte mbarriers each) and 1 KiB to align the ring to the 128-byte swizzle
/// pattern. A test holds it to the source.
pub const fn fp8_wgmma_swap_tma_dynamic_shared_bytes(bn: u32, stages: u32) -> u32 {
    stages * (64 * 128 + bn * 128 + 512 + 16) + 1024 + 32
}
/// Rows of x the widest `matmul_fp8_wgmma_swap_*` candidate serves per launch.
pub const FP8_WGMMA_SWAP_ROWS: u32 = 64;
/// Rows of x the `matmul_fp8_gemv_f16_*` candidates serve per launch.
pub const FP8_GEMV_F16_ROWS: u32 = 16;
/// Dynamic shared memory per block of `matmul_fp8_gemv_f16_*` with `at` 16-row weight tiles, `warps` warps and `stages` ring slots
/// a warp (one line step of 128 k of the tile's rows a slot); the warps' partial sums alias the ring after the loop.
pub const fn fp8_gemv_f16_dynamic_shared_bytes(at: u32, warps: u32, stages: u32) -> u32 {
    warps * stages * at * 2048
}
/// Rows of x the widest dequantize-in-register streaming candidates (`matmul_i8_dq_stream_q*`) serve per launch.
pub const I8_DQ_STREAM_WIDE_ROWS: u32 = 128;
/// The widest `kg` (K / 4 words of a weight row) each `moe_i8_grouped_mma_runs*` registration stages: the 35B-A3B's
/// down projection (K 512) and its gate and up (K 2048).
pub const MOE_GROUPED_RUNS_KG: [u32; 2] = [128, 512];
/// Dynamic shared memory per block of `moe_i8_grouped_mma_runs*` sized for `kg_max`: 32 staged weight rows at the
/// kernel's widest stride (`kg_max + 8` words, `kg_max` a multiple of 32) and their group scales at `kg_max / 8 + 1`,
/// rounded to 16 bytes, then each of the 4 warps' two activation buffers (8 rows of 136 words and 8 x 16 scales).
pub const fn moe_grouped_runs_shared_bytes(kg_max: u32) -> u32 {
    let staged = (32 * ((kg_max + 8) + (kg_max / 8 + 1)) + 3) & !3;
    4 * (staged + 4 * 2 * (8 * 136 + 8 * 16))
}
/// The splits of K over a cluster the streaming candidate is registered at.
pub const I8_STREAM_SPLITS: [u32; 4] = [1, 2, 4, 8];

/// Rows of x from which `matmul_i8_gemv` runs its int8 tensor-core block (see
/// [`backend_api::select::I8_GEMV_MMA_MIN_ROWS`]); the source's `BRAIN_I8G_MMA_MIN_ROWS` is the
/// same number and a test holds the two together.
pub use backend_api::select::I8_GEMV_MMA_MIN_ROWS;

/// Rows of x one block of `matmul_f32_gemv_rows` covers; a larger batch takes more blocks of the grid. The source's
/// `BRAIN_F32G_ROWS` is the same number and a test holds the two together.
pub const F32_GEMV_TILE_ROWS: u32 = 4;

/// The lowest compute capability a CUDA 12.x toolchain will emit code for at
/// all (`--gpu-architecture=sm_50`). A kernel whose text uses nothing beyond
/// the always-available core - shared memory, `__syncthreads`, fp32
/// arithmetic, 64-bit address arithmetic - declares this floor, which says
/// "there is no capability this toolchain can target where this source is
/// invalid", not "this kernel was written for Maxwell".
///
/// Like [`DP4A_MIN_CC`] this is a property of the TOOLCHAIN and the
/// instruction set, never of a card: the floor a kernel declares is checked
/// against the capability a device was *asked* for, and a device below every
/// floor simply gets no native kernel.
pub const BASELINE_MIN_CC: Cc = (5, 0);

/// Shared memory per block every CUDA compute capability guarantees. A
/// kernel's declared `__shared__` must fit inside this, so that "does this
/// device have room" is a question only about cards that grant MORE - which
/// is asked of the driver, per device, never written down. A card granting
/// more is an opportunity a future kernel may query for; it is never a floor
/// this file may assume.
pub const PORTABLE_SHARED_BYTES: u32 = 48 * 1024;

/// One native CUDA kernel: its source text plus the metadata that
/// decides when it is eligible and what claim it makes.
#[derive(Clone, Copy, Debug)]
pub struct CudaKernel {
    /// Registry key, unique across this table. Never required to match a
    /// WGSL kernel name - the two registries are independent namespaces.
    pub name: &'static str,
    /// The whole operator this kernel implements, in the same vocabulary the
    /// kernel selector and the tier policy use.
    pub op: Op,
    /// The weight storage tier the kernel reads: `Dtype::F32` for a plain
    /// fp32 matmul, `Dtype::I8` for the packed-int8 GEMV. Part of the
    /// identity of an implementation, because two kernels for the same
    /// operator bind different operand bundles and must never be resolved
    /// for one another.
    pub weight: Dtype,
    /// Whether this kernel is asked for BY NAME (`gpu_core::Fused`) rather than
    /// resolved by operator and weight tier. A fused kernel replaces a chain of
    /// dispatches the MODEL builds, so there is no operator a selector could
    /// pick it for; [`best_for`] and [`best_for_any_tier`] never offer one, which
    /// is what keeps the entry for an operator the kernel that implements it
    /// whole - a fused kernel sharing an (operator, tier) pair with it must not
    /// win on table order.
    pub by_name: bool,
    /// The tier this kernel claims. Only [`ImplSource::Tuned`] is meaningful
    /// here: a kernel with a `.cu` file in this tree is native by
    /// definition, and a generated kernel has no file to list (it is emitted
    /// from the WGSL reference at run time). [`check_table`] rejects
    /// anything else rather than letting a generated kernel be filed as if
    /// somebody wrote it.
    pub source: ImplSource,
    /// The lowest compute capability this kernel's TEXT is valid on - the
    /// instructions it uses, not the cards it was tried on. [`best_for`]
    /// picks the highest floor at or below the device's queried capability.
    pub min_cc: Cc,
    /// The `extern "C" __global__` entry point to launch, which must appear
    /// in [`Self::src`].
    pub entry: &'static str,
    /// One line, author-stated, for the generated catalogue.
    pub what: &'static str,
    /// This kernel's name as a DISPATCH RECORD reports it: [`Self::name`]
    /// under a `native:` qualifier.
    ///
    /// Written out rather than formatted at use because a dispatch record
    /// holds `&'static str` and formatting one per lowered request would
    /// have to leak it. [`check_table`] pins the two spellings together, so
    /// the duplication cannot drift.
    ///
    /// The qualifier is not decoration: a bare lowercase name in a dispatch
    /// record is indistinguishable from a WGSL catalogue kernel, and this
    /// registry is a different namespace whose names are under no obligation
    /// to be absent from that one.
    pub reported: &'static str,
    /// Threads per block the kernel's own index arithmetic is written
    /// against - CUDA C++ has no `@workgroup_size` attribute for a backend to
    /// read, so a launcher would otherwise have to guess.
    pub block_dim: u32,
    /// Output elements one block covers, as `(rows, cols)` of the `(m, n)`
    /// output. The launcher turns a shape into a block count with it
    /// (`ceil(m/rows) * ceil(n/cols)`); the kernel reconstructs its own tile
    /// from the flat block index the same way.
    pub tile: (u32, u32),
    /// Static `__shared__` bytes the kernel declares. Checked against the
    /// device's QUERIED shared-memory-per-block limit before dispatch, so a
    /// kernel a card cannot host is declined rather than failing at launch.
    pub shared_bytes: u32,
    /// Whether the kernel is written for programmatic dependent launch: it waits for its predecessor
    /// (`griddepcontrol.wait`) before its first read and lets its own dependents launch at once
    /// (`griddepcontrol.launch_dependents`), so the device overlaps its launch with the kernel before it.
    pub programmatic: bool,
    /// The CUDA C++ source, `include_str!`ed from this crate's `cu/`
    /// directory.
    pub src: &'static str,
}

impl CudaKernel {
    /// How many blocks cover an `(m, n)` output with this kernel's tile.
    pub fn blocks_for(&self, m: u32, n: u32) -> u32 {
        m.div_ceil(self.tile.0.max(1)) * n.div_ceil(self.tile.1.max(1))
    }
}

/// Every native CUDA kernel brain ships.
///
/// Each entry says only what is true of it. A floor is what the kernel's own
/// text needs (the toolchain baseline for plain fp32, the packed dot product
/// for the int8 GEMV), never any card's capability; the capability a device
/// reports is asked of the driver and met against this table by [`best_for`],
/// which is where the architecture-specific decision lives. Entries for the
/// same operator are told apart by the weight tier they read.
pub const ALL: &[CudaKernel] = &[
    CudaKernel {
        name: "matmul_f32_tiled",
        op: Op::MatMul,
        weight: Dtype::F32,
        by_name: false,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_f32_tiled",
        what: "fp32 out = x @ W^T; 64x64 shared tile, 4x4 register block, reference reduction order",
        reported: "native:matmul_f32_tiled",
        block_dim: 256,
        tile: (64, 64),
        // 2 tiles x 16 staged k x (64 + 1 pad) floats. Stated here because the
        // provider checks it against the device's own queried limit before it
        // ever asks the driver to launch.
        shared_bytes: 2 * 16 * (64 + 1) * 4,
        programmatic: false,
        src: include_str!("../cu/matmul_f32_tiled.cu"),
    },
    CudaKernel {
        name: "matmul_i8_mma",
        // Asked for by name by `CudaProvider` (above the decode regime), never
        // resolved by `find`: the (MatMul, I8) answer is the decode GEMV, and a
        // higher floor here must not win it on `max_by_key`.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_i8_mma",
        what: "int8 tensor-core GEMM (mma.sync m16n8k32), group-32 activation and weight scales folded per MMA",
        reported: "native:matmul_i8_mma",
        block_dim: 128,
        // 64 activation rows x 64 weight rows per block (four warps of 32x32);
        // the kernel numbers its blocks row-tile-fastest.
        tile: (64, 64),
        // 4 stages x (64x64 + 64x64 int8 tiles + 64x2 f32 group scales).
        shared_bytes: 4 * (64 * 64 + 64 * 64 + 64 * 2 * 4),
        programmatic: false,
        src: include_str!("../cu/matmul_i8_mma.cu"),
    },
    CudaKernel {
        name: "matmul_i8_mma_m16",
        // The decode-batch siblings of `matmul_i8_mma`: the same source and
        // arithmetic (every output element folds the same groups in the same
        // order, so the result is bit-identical), compiled at a smaller tile.
        // A 64x64 tile gives the up to 16-row GEMMs of a batched decode step
        // 80-272 blocks on a 132-SM part that has to stream every weight, and
        // measured 0.75-1.4 TB/s of the weights; smaller tiles put more blocks
        // and more bytes in flight (swept by `cuda_provider_matmul_i8
        // sweep_skinny`). Asked for by name by `CudaProvider` for the row
        // counts they were tuned for.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_i8_mma_m16",
        what: "int8 tensor-core GEMM at a 16x16 tile for the up to 16-row GEMMs of a batched decode step; bit-identical to matmul_i8_mma",
        reported: "native:matmul_i8_mma_m16",
        block_dim: 32,
        tile: (16, 16),
        shared_bytes: 8 * (16 * 64 + 16 * 64 + 16 * 2 * 4),
        programmatic: false,
        src: concat!(
            "#define BRAIN_I8_BM 16\n#define BRAIN_I8_BN 16\n#define BRAIN_I8_WARPS_M 1\n#define BRAIN_I8_WARPS_N 1\n#define BRAIN_I8_STAGES 8\n",
            "#define brain_matmul_i8_mma brain_matmul_i8_mma_m16\n",
            include_str!("../cu/matmul_i8_mma.cu")
        ),
    },
    CudaKernel {
        name: "matmul_i8_mma_m32",
        // The decode-batch siblings of `matmul_i8_mma`: the same source and
        // arithmetic (every output element folds the same groups in the same
        // order, so the result is bit-identical), compiled at a smaller tile.
        // A 64x64 tile gives the 17 to 32-row GEMMs of a batched decode step
        // 80-272 blocks on a 132-SM part that has to stream every weight, and
        // measured 0.75-1.4 TB/s of the weights; smaller tiles put more blocks
        // and more bytes in flight (swept by `cuda_provider_matmul_i8
        // sweep_skinny`). Asked for by name by `CudaProvider` for the row
        // counts they were tuned for.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_i8_mma_m32",
        what: "int8 tensor-core GEMM at a 32x32 tile for the 17 to 32-row GEMMs of a batched decode step; bit-identical to matmul_i8_mma",
        reported: "native:matmul_i8_mma_m32",
        block_dim: 64,
        tile: (32, 32),
        shared_bytes: 6 * (32 * 64 + 32 * 64 + 32 * 2 * 4),
        programmatic: false,
        src: concat!(
            "#define BRAIN_I8_BM 32\n#define BRAIN_I8_BN 32\n#define BRAIN_I8_WARPS_M 2\n#define BRAIN_I8_WARPS_N 1\n#define BRAIN_I8_STAGES 6\n",
            "#define brain_matmul_i8_mma brain_matmul_i8_mma_m32\n",
            include_str!("../cu/matmul_i8_mma.cu")
        ),
    },
    CudaKernel {
        name: "matmul_i8_mma_m128",
        // The decode-batch siblings of `matmul_i8_mma`: the same source and
        // arithmetic (every output element folds the same groups in the same
        // order, so the result is bit-identical), compiled at a smaller tile.
        // A 64x64 tile gives the 33 to 128-row GEMMs of a batched decode step
        // 80-272 blocks on a 132-SM part that has to stream every weight, and
        // measured 0.75-1.4 TB/s of the weights; smaller tiles put more blocks
        // and more bytes in flight (swept by `cuda_provider_matmul_i8
        // sweep_skinny`). Asked for by name by `CudaProvider` for the row
        // counts they were tuned for.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_i8_mma_m128",
        what: "int8 tensor-core GEMM at a 64x32 tile for the 33 to 128-row GEMMs of a batched decode step; bit-identical to matmul_i8_mma",
        reported: "native:matmul_i8_mma_m128",
        block_dim: 64,
        tile: (64, 32),
        shared_bytes: 4 * (64 * 64 + 32 * 64 + 32 * 2 * 4),
        programmatic: false,
        src: concat!(
            "#define BRAIN_I8_BM 64\n#define BRAIN_I8_BN 32\n#define BRAIN_I8_WARPS_M 2\n#define BRAIN_I8_WARPS_N 1\n#define BRAIN_I8_STAGES 4\n",
            "#define brain_matmul_i8_mma brain_matmul_i8_mma_m128\n",
            include_str!("../cu/matmul_i8_mma.cu")
        ),
    },
    CudaKernel {
        name: "matmul_i8_wgmma",
        // A prefill-GEMM candidate, asked for by name through `gpu_core::native_upgrade`'s prefill slot and chosen
        // per shape class by measurement; never resolved by `find`.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_i8_wgmma",
        what: "int8 warpgroup GEMM (wgmma m64n128k32 from a cp.async ring) with group-32 activation and weight scales folded per k32 in registers; agrees with matmul_i8_mma to f32 rounding",
        reported: "native:matmul_i8_wgmma",
        block_dim: 256,
        // 128 activation rows x 128 weight rows per block (two warpgroups of 64 rows); row tile fastest.
        tile: (128, 128),
        // The stage ring is dynamic shared memory (`I8_WGMMA_DYNAMIC_SHARED_BYTES`).
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/matmul_i8_wgmma.cu"),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd256",
        // Looked up by `gpu_core::provider::cuda::paged_flash_prefill_step`
        // through `find`: the only (PagedAttentionFused, F32) entry.
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: false,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_flash_prefill_f16_hd256",
        what: "fused causal paged-attention prefill at head_dim 256 on fp16 tensor cores (fp32 pool and accumulators), 64 query rows per block",
        reported: "native:flash_prefill_f16_hd256",
        block_dim: 256,
        // 64 query rows per block; there is no column tile (the whole head is one block).
        tile: (64, 1),
        // K and V tiles of 32 keys x (256 + 8 pad) fp16.
        shared_bytes: 2 * 32 * (256 + 8) * 2,
        programmatic: false,
        src: include_str!("../cu/flash_prefill_f16_hd256.cu"),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd256_bf16",
        // Asked for by name: `find` answers (PagedAttentionFused, F32) with the fp32-pool kernel.
        op: Op::PagedAttentionFused,
        weight: Dtype::BF16,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_flash_prefill_f16_hd256_bf16",
        what: "flash_prefill_f16_hd256 over a bf16 KV cache: the planes are widened while they are staged",
        reported: "native:flash_prefill_f16_hd256_bf16",
        block_dim: 256,
        tile: (64, 1),
        shared_bytes: 2 * 32 * (256 + 8) * 2,
        programmatic: false,
        src: concat!(
            "#define BRAIN_KV_TIER 1\n#define brain_flash_prefill_f16_hd256 brain_flash_prefill_f16_hd256_bf16\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd256_kv8",
        op: Op::PagedAttentionFused,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_flash_prefill_f16_hd256_kv8",
        what: "flash_prefill_f16_hd256 over an int8 KV cache with one scale per (token, kv head) row: the planes are dequantised while they are staged",
        reported: "native:flash_prefill_f16_hd256_kv8",
        block_dim: 256,
        tile: (64, 1),
        shared_bytes: 2 * 32 * (256 + 8) * 2,
        programmatic: false,
        src: concat!(
            "#define BRAIN_KV_TIER 2\n#define brain_flash_prefill_f16_hd256 brain_flash_prefill_f16_hd256_kv8\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd256_kvfp8",
        op: Op::PagedAttentionFused,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_flash_prefill_f16_hd256_kvfp8",
        what: "flash_prefill_f16_hd256 over an FP8 E4M3 KV cache with one scale per (token, kv head) row: the planes are decoded to fp16 while they are staged",
        reported: "native:flash_prefill_f16_hd256_kvfp8",
        block_dim: 256,
        tile: (64, 1),
        shared_bytes: 2 * 32 * (256 + 8) * 2,
        programmatic: false,
        src: concat!(
            "#define BRAIN_KV_TIER 3\n#define brain_flash_prefill_f16_hd256 brain_flash_prefill_f16_hd256_kvfp8\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd256_v2_bf16",
        // Asked for by name by `paged_flash_prefill_bf16_step` for head_dim 256 while the version-2 switch is on.
        op: Op::PagedAttentionFused,
        weight: Dtype::BF16,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_flash_prefill_f16_hd256_v2_bf16",
        what: "flash_prefill_f16_hd256 version 2 over a bf16 KV cache: one warp per 16 query rows over the whole head (no duplicated scores), Q in shared memory, two blocks per SM",
        reported: "native:flash_prefill_f16_hd256_v2_bf16",
        block_dim: 128,
        tile: (64, 1),
        // Everything is dynamic (opted in): Q, K and V tiles, see `FLASH_PREFILL_V2_DYNAMIC_SHARED_BYTES` in gpu-core.
        shared_bytes: 0,
        programmatic: false,
        src: concat!(
            "#define BRAIN_FLASH_HELPERS_ONLY 1\n#define BRAIN_KV_TIER 1\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu"),
            "\n#define brain_flash_prefill_f16_hd256_v2 brain_flash_prefill_f16_hd256_v2_bf16\n",
            include_str!("../cu/flash_prefill_f16_hd256_v2.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd256_v2_kv8",
        // Asked for by name by `paged_flash_prefill_kv8_step` for head_dim 256 while the version-2 switch is on.
        op: Op::PagedAttentionFused,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_flash_prefill_f16_hd256_v2_kv8",
        what: "flash_prefill_f16_hd256 version 2 over an int8 KV cache with one scale per (token, kv head) row: one warp per 16 query rows over the whole head, raw bytes widened at the shared-memory write, two blocks per SM",
        reported: "native:flash_prefill_f16_hd256_v2_kv8",
        block_dim: 128,
        tile: (64, 1),
        // Everything is dynamic (opted in): Q, K and V tiles, see `FLASH_PREFILL_V2_DYNAMIC_SHARED_BYTES` in gpu-core.
        shared_bytes: 0,
        programmatic: false,
        src: concat!(
            "#define BRAIN_FLASH_HELPERS_ONLY 1\n#define BRAIN_KV_TIER 2\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu"),
            "\n#define brain_flash_prefill_f16_hd256_v2 brain_flash_prefill_f16_hd256_v2_kv8\n",
            include_str!("../cu/flash_prefill_f16_hd256_v2.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd256_v2_kvfp8",
        // Asked for by name by `paged_flash_prefill_kvfp8_step` for head_dim 256 while the version-2 switch is on.
        op: Op::PagedAttentionFused,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_flash_prefill_f16_hd256_v2_kvfp8",
        what: "flash_prefill_f16_hd256 version 2 over an FP8 E4M3 KV cache with one scale per (token, kv head) row: one warp per 16 query rows over the whole head, raw bytes decoded at the shared-memory write, two blocks per SM",
        reported: "native:flash_prefill_f16_hd256_v2_kvfp8",
        block_dim: 128,
        tile: (64, 1),
        // Everything is dynamic (opted in): Q, K and V tiles, see `FLASH_PREFILL_V2_DYNAMIC_SHARED_BYTES` in gpu-core.
        shared_bytes: 0,
        programmatic: false,
        src: concat!(
            "#define BRAIN_FLASH_HELPERS_ONLY 1\n#define BRAIN_KV_TIER 3\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu"),
            "\n#define brain_flash_prefill_f16_hd256_v2 brain_flash_prefill_f16_hd256_v2_kvfp8\n",
            include_str!("../cu/flash_prefill_f16_hd256_v2.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd256_wg_kv8",
        // Asked for by name by `paged_flash_prefill_wg_steps` for head_dim 256 on a part with warpgroup tensor cores.
        op: Op::PagedAttentionFused,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // `wgmma` and `setmaxnreg` are arch-specific (`sm_90a`), so the launch also requires it (`ArchFeatures::Required`).
        min_cc: WGMMA_MIN_CC,
        entry: "brain_flash_prefill_f16_hd256_wg_kv8",
        what: "flash_prefill_f16_hd256 version 3 over an int8 KV cache with one scale per (token, kv head) row on Hopper warpgroup tensor cores (wgmma): a producer warpgroup widens the raw bytes to fp16 shared-memory tiles, two consumer warpgroups of 64 query rows run QK^T and PV with P in registers; the key range of a block is split over up to `splits_max` blocks and merged by flash_prefill_f16_hd256_wg_combine",
        reported: "native:flash_prefill_f16_hd256_wg_kv8",
        block_dim: 384,
        tile: (128, 1),
        // Everything is dynamic (opted in): see `FLASH_PREFILL_WG_DYNAMIC_SHARED_BYTES`.
        shared_bytes: 0,
        programmatic: false,
        src: concat!(
            "#define BRAIN_FLASH_HELPERS_ONLY 1\n#define BRAIN_KV_TIER 2\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu"),
            "\n#define brain_flash_prefill_f16_hd256_wg brain_flash_prefill_f16_hd256_wg_kv8\n",
            include_str!("../cu/flash_prefill_f16_hd256_wg.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd256_wg_kvfp8",
        // Asked for by name by `paged_flash_prefill_wg_steps` for head_dim 256 on a part with warpgroup tensor cores.
        op: Op::PagedAttentionFused,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        // `wgmma` and `setmaxnreg` are arch-specific (`sm_90a`), so the launch also requires it (`ArchFeatures::Required`).
        min_cc: WGMMA_MIN_CC,
        entry: "brain_flash_prefill_f16_hd256_wg_kvfp8",
        what: "flash_prefill_f16_hd256 version 3 over an FP8 E4M3 KV cache with one scale per (token, kv head) row on Hopper warpgroup tensor cores (wgmma): a producer warpgroup widens the raw bytes to fp16 shared-memory tiles, two consumer warpgroups of 64 query rows run QK^T and PV with P in registers; the key range of a block is split over up to `splits_max` blocks and merged by flash_prefill_f16_hd256_wg_combine",
        reported: "native:flash_prefill_f16_hd256_wg_kvfp8",
        block_dim: 384,
        tile: (128, 1),
        // Everything is dynamic (opted in): see `FLASH_PREFILL_WG_DYNAMIC_SHARED_BYTES`.
        shared_bytes: 0,
        programmatic: false,
        src: concat!(
            "#define BRAIN_FLASH_HELPERS_ONLY 1\n#define BRAIN_KV_TIER 3\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu"),
            "\n#define brain_flash_prefill_f16_hd256_wg brain_flash_prefill_f16_hd256_wg_kvfp8\n",
            include_str!("../cu/flash_prefill_f16_hd256_wg.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd256_wgs_widen_f32",
        // Asked for by name by `paged_flash_prefill_wg_steps` on a part with warpgroup tensor cores.
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        // Its consumer, flash_prefill_f16_hd256_wgs, is arch-specific (`sm_90a`); the pass is launched under the same requirement.
        min_cc: WGMMA_MIN_CC,
        entry: "brain_flash_prefill_hd256_wgs_widen_f32",
        what: "widens the keys of a prefill round at head_dim 256 over an fp32 KV cache (each value rounded to fp16 as version 1 rounds it, unit row scales) once into fp16 records (128-byte swizzled 128-key K and V tiles with the row scales beside them) for flash_prefill_f16_hd256_wgs: a block of 256 threads a (128-key tile, kv head)",
        reported: "native:flash_prefill_f16_hd256_wgs_widen_f32",
        block_dim: 256,
        tile: (1, 1),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(
            "#define BRAIN_HD 256\n#define BRAIN_FLASH_HELPERS_ONLY 1\n#define BRAIN_KV_TIER 0\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu"),
            "\n#define BRAIN_WG_HELPERS_ONLY 1\n",
            include_str!("../cu/flash_prefill_f16_hd256_wg.cu"),
            "\n#define BRAIN_WGS_WIDEN_ONLY 1\n#define brain_flash_prefill_wgs_widen brain_flash_prefill_hd256_wgs_widen_f32\n",
            include_str!("../cu/flash_prefill_f16_hd256_wgs.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd256_wgs_widen_bf16",
        // Asked for by name by `paged_flash_prefill_wg_steps` on a part with warpgroup tensor cores.
        op: Op::PagedAttentionFused,
        weight: Dtype::BF16,
        by_name: true,
        source: ImplSource::Tuned,
        // Its consumer, flash_prefill_f16_hd256_wgs, is arch-specific (`sm_90a`); the pass is launched under the same requirement.
        min_cc: WGMMA_MIN_CC,
        entry: "brain_flash_prefill_hd256_wgs_widen_bf16",
        what: "widens the keys of a prefill round at head_dim 256 over a bf16 KV cache (each value rounded to fp16 as version 2 rounds it, unit row scales) once into fp16 records (128-byte swizzled 128-key K and V tiles with the row scales beside them) for flash_prefill_f16_hd256_wgs: a block of 256 threads a (128-key tile, kv head)",
        reported: "native:flash_prefill_f16_hd256_wgs_widen_bf16",
        block_dim: 256,
        tile: (1, 1),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(
            "#define BRAIN_HD 256\n#define BRAIN_FLASH_HELPERS_ONLY 1\n#define BRAIN_KV_TIER 1\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu"),
            "\n#define BRAIN_WG_HELPERS_ONLY 1\n",
            include_str!("../cu/flash_prefill_f16_hd256_wg.cu"),
            "\n#define BRAIN_WGS_WIDEN_ONLY 1\n#define brain_flash_prefill_wgs_widen brain_flash_prefill_hd256_wgs_widen_bf16\n",
            include_str!("../cu/flash_prefill_f16_hd256_wgs.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd256_wgs_widen_kv8",
        // Asked for by name by `paged_flash_prefill_wg_steps` on a part with warpgroup tensor cores.
        op: Op::PagedAttentionFused,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // Its consumer, flash_prefill_f16_hd256_wgs, is arch-specific (`sm_90a`); the pass is launched under the same requirement.
        min_cc: WGMMA_MIN_CC,
        entry: "brain_flash_prefill_hd256_wgs_widen_kv8",
        what: "widens the keys of a prefill round at head_dim 256 over an int8 KV cache with its row scales, exact, once into fp16 records (128-byte swizzled 128-key K and V tiles with the row scales beside them) for flash_prefill_f16_hd256_wgs: a block of 256 threads a (128-key tile, kv head)",
        reported: "native:flash_prefill_f16_hd256_wgs_widen_kv8",
        block_dim: 256,
        tile: (1, 1),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(
            "#define BRAIN_HD 256\n#define BRAIN_FLASH_HELPERS_ONLY 1\n#define BRAIN_KV_TIER 2\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu"),
            "\n#define BRAIN_WG_HELPERS_ONLY 1\n",
            include_str!("../cu/flash_prefill_f16_hd256_wg.cu"),
            "\n#define BRAIN_WGS_WIDEN_ONLY 1\n#define brain_flash_prefill_wgs_widen brain_flash_prefill_hd256_wgs_widen_kv8\n",
            include_str!("../cu/flash_prefill_f16_hd256_wgs.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd256_wgs_widen_kvfp8",
        // Asked for by name by `paged_flash_prefill_wg_steps` on a part with warpgroup tensor cores.
        op: Op::PagedAttentionFused,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        // Its consumer, flash_prefill_f16_hd256_wgs, is arch-specific (`sm_90a`); the pass is launched under the same requirement.
        min_cc: WGMMA_MIN_CC,
        entry: "brain_flash_prefill_hd256_wgs_widen_kvfp8",
        what: "widens the keys of a prefill round at head_dim 256 over an FP8 E4M3 KV cache with its row scales, exact, once into fp16 records (128-byte swizzled 128-key K and V tiles with the row scales beside them) for flash_prefill_f16_hd256_wgs: a block of 256 threads a (128-key tile, kv head)",
        reported: "native:flash_prefill_f16_hd256_wgs_widen_kvfp8",
        block_dim: 256,
        tile: (1, 1),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(
            "#define BRAIN_HD 256\n#define BRAIN_FLASH_HELPERS_ONLY 1\n#define BRAIN_KV_TIER 3\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu"),
            "\n#define BRAIN_WG_HELPERS_ONLY 1\n",
            include_str!("../cu/flash_prefill_f16_hd256_wg.cu"),
            "\n#define BRAIN_WGS_WIDEN_ONLY 1\n#define brain_flash_prefill_wgs_widen brain_flash_prefill_hd256_wgs_widen_kvfp8\n",
            include_str!("../cu/flash_prefill_f16_hd256_wgs.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd256_wgs",
        // Asked for by name by `paged_flash_prefill_wg_steps` on a part with warpgroup tensor cores.
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        // `wgmma` and `setmaxnreg` are arch-specific (`sm_90a`), so the launch also requires it (`ArchFeatures::Required`).
        min_cc: WGMMA_MIN_CC,
        entry: "brain_flash_prefill_f16_hd256_wgs",
        what: "flash_prefill_f16_hd256 version 4: over the fp16 records flash_prefill_f16_hd256_wgs_widen_* stages, one thread of a producer warpgroup bulk-copies whole key tiles (cp.async.bulk, mbarriers), two consumer warpgroups of 64 query rows run QK^T and PV on Hopper tensor cores (wgmma) with P in registers; the key range of a block is split as in version 3 and merged by flash_prefill_f16_hd256_wg_combine",
        reported: "native:flash_prefill_f16_hd256_wgs",
        block_dim: 384,
        tile: (128, 1),
        // Everything is dynamic (opted in): see `flash_prefill_wgs_dynamic_shared_bytes`.
        shared_bytes: 0,
        programmatic: false,
        src: concat!(
            "#define BRAIN_HD 256\n#define BRAIN_FLASH_HELPERS_ONLY 1\n#define BRAIN_KV_TIER 2\n#define brain_flash_prefill_f16_hd256_wgs brain_flash_prefill_f16_hd256_wgs\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu"),
            "\n#define BRAIN_WG_HELPERS_ONLY 1\n",
            include_str!("../cu/flash_prefill_f16_hd256_wg.cu"),
            "\n#define brain_flash_prefill_wgs_widen brain_flash_prefill_wgs_widen_unused\n",
            include_str!("../cu/flash_prefill_f16_hd256_wgs.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd256_wgs_bf16",
        // Asked for by name by `paged_flash_prefill_wg_steps` on a part with warpgroup tensor cores.
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        // `wgmma` and `setmaxnreg` are arch-specific (`sm_90a`), so the launch also requires it (`ArchFeatures::Required`).
        min_cc: WGMMA_MIN_CC,
        entry: "brain_flash_prefill_f16_hd256_wgs_bf16",
        what: "flash_prefill_f16_hd256 version 4 for the records of an fp32 or bf16 cache, whose row scales are all 1/sqrt(d) log2 e and 1, so the K scale is folded into the exponent's fused multiply-add and the V scale is left out (fewer non-tensor-core instructions a score, the lever on a power-limited card): over the fp16 records flash_prefill_f16_hd256_wgs_widen_* stages, one thread of a producer warpgroup bulk-copies whole key tiles (cp.async.bulk, mbarriers), two consumer warpgroups of 64 query rows run QK^T and PV on Hopper tensor cores (wgmma) with P in registers; the key range of a block is split as in version 3 and merged by flash_prefill_f16_hd256_wg_combine",
        reported: "native:flash_prefill_f16_hd256_wgs_bf16",
        block_dim: 384,
        tile: (128, 1),
        // Everything is dynamic (opted in): see `flash_prefill_wgs_dynamic_shared_bytes`.
        shared_bytes: 0,
        programmatic: false,
        src: concat!(
            "#define BRAIN_HD 256\n#define BRAIN_FLASH_HELPERS_ONLY 1\n#define BRAIN_KV_TIER 2\n#define BRAIN_WGS_UNIT_SCALE 1\n#define brain_flash_prefill_f16_hd256_wgs brain_flash_prefill_f16_hd256_wgs_bf16\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu"),
            "\n#define BRAIN_WG_HELPERS_ONLY 1\n",
            include_str!("../cu/flash_prefill_f16_hd256_wg.cu"),
            "\n#define brain_flash_prefill_wgs_widen brain_flash_prefill_wgs_widen_unused\n",
            include_str!("../cu/flash_prefill_f16_hd256_wgs.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd256_wg_combine",
        // Asked for by name by `paged_flash_prefill_wg_steps` beside the warpgroup kernels: merges the key splits they wrote.
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_flash_prefill_hd256_combine",
        what: "merges the key splits of flash_prefill_f16_hd256_wg*: one block of 256 threads a (row, head) rescales the splits' unnormalised outputs by their running maxima and normalises",
        reported: "native:flash_prefill_f16_hd256_wg_combine",
        block_dim: 256,
        tile: (1, 1),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(
            "#define BRAIN_HD 256\n#define BRAIN_FLASH_HELPERS_ONLY 1\n#define BRAIN_KV_TIER 2\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu"),
            "\n#define BRAIN_WG_HELPERS_ONLY 1\n#define brain_flash_prefill_combine brain_flash_prefill_hd256_combine\n",
            include_str!("../cu/flash_prefill_f16_hd256_wg.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd128_wgs_widen_f32",
        // Asked for by name by `paged_flash_prefill_wg_steps` on a part with warpgroup tensor cores.
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        // Its consumer, flash_prefill_f16_hd128_wgs, is arch-specific (`sm_90a`); the pass is launched under the same requirement.
        min_cc: WGMMA_MIN_CC,
        entry: "brain_flash_prefill_hd128_wgs_widen_f32",
        what: "widens the keys of a prefill round at head_dim 128 over an fp32 KV cache (each value rounded to fp16 as version 1 rounds it, unit row scales) once into fp16 records (128-byte swizzled 128-key K and V tiles with the row scales beside them) for flash_prefill_f16_hd128_wgs: a block of 256 threads a (128-key tile, kv head)",
        reported: "native:flash_prefill_f16_hd128_wgs_widen_f32",
        block_dim: 256,
        tile: (1, 1),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(
            "#define BRAIN_HD 128\n#define BRAIN_FLASH_HELPERS_ONLY 1\n#define BRAIN_KV_TIER 0\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu"),
            "\n#define BRAIN_WG_HELPERS_ONLY 1\n",
            include_str!("../cu/flash_prefill_f16_hd256_wg.cu"),
            "\n#define BRAIN_WGS_WIDEN_ONLY 1\n#define brain_flash_prefill_wgs_widen brain_flash_prefill_hd128_wgs_widen_f32\n",
            include_str!("../cu/flash_prefill_f16_hd256_wgs.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd128_wgs_widen_bf16",
        // Asked for by name by `paged_flash_prefill_wg_steps` on a part with warpgroup tensor cores.
        op: Op::PagedAttentionFused,
        weight: Dtype::BF16,
        by_name: true,
        source: ImplSource::Tuned,
        // Its consumer, flash_prefill_f16_hd128_wgs, is arch-specific (`sm_90a`); the pass is launched under the same requirement.
        min_cc: WGMMA_MIN_CC,
        entry: "brain_flash_prefill_hd128_wgs_widen_bf16",
        what: "widens the keys of a prefill round at head_dim 128 over a bf16 KV cache (each value rounded to fp16 as version 2 rounds it, unit row scales) once into fp16 records (128-byte swizzled 128-key K and V tiles with the row scales beside them) for flash_prefill_f16_hd128_wgs: a block of 256 threads a (128-key tile, kv head)",
        reported: "native:flash_prefill_f16_hd128_wgs_widen_bf16",
        block_dim: 256,
        tile: (1, 1),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(
            "#define BRAIN_HD 128\n#define BRAIN_FLASH_HELPERS_ONLY 1\n#define BRAIN_KV_TIER 1\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu"),
            "\n#define BRAIN_WG_HELPERS_ONLY 1\n",
            include_str!("../cu/flash_prefill_f16_hd256_wg.cu"),
            "\n#define BRAIN_WGS_WIDEN_ONLY 1\n#define brain_flash_prefill_wgs_widen brain_flash_prefill_hd128_wgs_widen_bf16\n",
            include_str!("../cu/flash_prefill_f16_hd256_wgs.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd128_wgs_widen_kv8",
        // Asked for by name by `paged_flash_prefill_wg_steps` on a part with warpgroup tensor cores.
        op: Op::PagedAttentionFused,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // Its consumer, flash_prefill_f16_hd128_wgs, is arch-specific (`sm_90a`); the pass is launched under the same requirement.
        min_cc: WGMMA_MIN_CC,
        entry: "brain_flash_prefill_hd128_wgs_widen_kv8",
        what: "widens the keys of a prefill round at head_dim 128 over an int8 KV cache with its row scales, exact, once into fp16 records (128-byte swizzled 128-key K and V tiles with the row scales beside them) for flash_prefill_f16_hd128_wgs: a block of 256 threads a (128-key tile, kv head)",
        reported: "native:flash_prefill_f16_hd128_wgs_widen_kv8",
        block_dim: 256,
        tile: (1, 1),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(
            "#define BRAIN_HD 128\n#define BRAIN_FLASH_HELPERS_ONLY 1\n#define BRAIN_KV_TIER 2\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu"),
            "\n#define BRAIN_WG_HELPERS_ONLY 1\n",
            include_str!("../cu/flash_prefill_f16_hd256_wg.cu"),
            "\n#define BRAIN_WGS_WIDEN_ONLY 1\n#define brain_flash_prefill_wgs_widen brain_flash_prefill_hd128_wgs_widen_kv8\n",
            include_str!("../cu/flash_prefill_f16_hd256_wgs.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd128_wgs_widen_kvfp8",
        // Asked for by name by `paged_flash_prefill_wg_steps` on a part with warpgroup tensor cores.
        op: Op::PagedAttentionFused,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        // Its consumer, flash_prefill_f16_hd128_wgs, is arch-specific (`sm_90a`); the pass is launched under the same requirement.
        min_cc: WGMMA_MIN_CC,
        entry: "brain_flash_prefill_hd128_wgs_widen_kvfp8",
        what: "widens the keys of a prefill round at head_dim 128 over an FP8 E4M3 KV cache with its row scales, exact, once into fp16 records (128-byte swizzled 128-key K and V tiles with the row scales beside them) for flash_prefill_f16_hd128_wgs: a block of 256 threads a (128-key tile, kv head)",
        reported: "native:flash_prefill_f16_hd128_wgs_widen_kvfp8",
        block_dim: 256,
        tile: (1, 1),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(
            "#define BRAIN_HD 128\n#define BRAIN_FLASH_HELPERS_ONLY 1\n#define BRAIN_KV_TIER 3\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu"),
            "\n#define BRAIN_WG_HELPERS_ONLY 1\n",
            include_str!("../cu/flash_prefill_f16_hd256_wg.cu"),
            "\n#define BRAIN_WGS_WIDEN_ONLY 1\n#define brain_flash_prefill_wgs_widen brain_flash_prefill_hd128_wgs_widen_kvfp8\n",
            include_str!("../cu/flash_prefill_f16_hd256_wgs.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd128_wgs",
        // Asked for by name by `paged_flash_prefill_wg_steps` on a part with warpgroup tensor cores.
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        // `wgmma` and `setmaxnreg` are arch-specific (`sm_90a`), so the launch also requires it (`ArchFeatures::Required`).
        min_cc: WGMMA_MIN_CC,
        entry: "brain_flash_prefill_f16_hd128_wgs",
        what: "flash_prefill_f16_hd128 version 4: over the fp16 records flash_prefill_f16_hd128_wgs_widen_* stages, one thread of a producer warpgroup bulk-copies whole key tiles (cp.async.bulk, mbarriers), two consumer warpgroups of 64 query rows run QK^T and PV on Hopper tensor cores (wgmma) with P in registers; the key range of a block is split as in version 3 and merged by flash_prefill_f16_hd128_wg_combine",
        reported: "native:flash_prefill_f16_hd128_wgs",
        block_dim: 384,
        tile: (128, 1),
        // Everything is dynamic (opted in): see `flash_prefill_wgs_dynamic_shared_bytes`.
        shared_bytes: 0,
        programmatic: false,
        src: concat!(
            "#define BRAIN_HD 128\n#define BRAIN_FLASH_HELPERS_ONLY 1\n#define BRAIN_KV_TIER 2\n#define brain_flash_prefill_f16_hd256_wgs brain_flash_prefill_f16_hd128_wgs\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu"),
            "\n#define BRAIN_WG_HELPERS_ONLY 1\n",
            include_str!("../cu/flash_prefill_f16_hd256_wg.cu"),
            "\n#define brain_flash_prefill_wgs_widen brain_flash_prefill_wgs_widen_unused\n",
            include_str!("../cu/flash_prefill_f16_hd256_wgs.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd128_wgs_bf16",
        // Asked for by name by `paged_flash_prefill_wg_steps` on a part with warpgroup tensor cores.
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        // `wgmma` and `setmaxnreg` are arch-specific (`sm_90a`), so the launch also requires it (`ArchFeatures::Required`).
        min_cc: WGMMA_MIN_CC,
        entry: "brain_flash_prefill_f16_hd128_wgs_bf16",
        what: "flash_prefill_f16_hd128 version 4 for the records of an fp32 or bf16 cache, whose row scales are all 1/sqrt(d) log2 e and 1, so the K scale is folded into the exponent's fused multiply-add and the V scale is left out (fewer non-tensor-core instructions a score, the lever on a power-limited card): over the fp16 records flash_prefill_f16_hd128_wgs_widen_* stages, one thread of a producer warpgroup bulk-copies whole key tiles (cp.async.bulk, mbarriers), two consumer warpgroups of 64 query rows run QK^T and PV on Hopper tensor cores (wgmma) with P in registers; the key range of a block is split as in version 3 and merged by flash_prefill_f16_hd128_wg_combine",
        reported: "native:flash_prefill_f16_hd128_wgs_bf16",
        block_dim: 384,
        tile: (128, 1),
        // Everything is dynamic (opted in): see `flash_prefill_wgs_dynamic_shared_bytes`.
        shared_bytes: 0,
        programmatic: false,
        src: concat!(
            "#define BRAIN_HD 128\n#define BRAIN_FLASH_HELPERS_ONLY 1\n#define BRAIN_KV_TIER 2\n#define BRAIN_WGS_UNIT_SCALE 1\n#define brain_flash_prefill_f16_hd256_wgs brain_flash_prefill_f16_hd128_wgs_bf16\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu"),
            "\n#define BRAIN_WG_HELPERS_ONLY 1\n",
            include_str!("../cu/flash_prefill_f16_hd256_wg.cu"),
            "\n#define brain_flash_prefill_wgs_widen brain_flash_prefill_wgs_widen_unused\n",
            include_str!("../cu/flash_prefill_f16_hd256_wgs.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd128_wg_combine",
        // Asked for by name by `paged_flash_prefill_wg_steps` beside the warpgroup kernels: merges the key splits they wrote.
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_flash_prefill_hd128_combine",
        what: "merges the key splits of flash_prefill_f16_hd128_wg*: one block of 128 threads a (row, head) rescales the splits' unnormalised outputs by their running maxima and normalises",
        reported: "native:flash_prefill_f16_hd128_wg_combine",
        block_dim: 128,
        tile: (1, 1),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(
            "#define BRAIN_HD 128\n#define BRAIN_FLASH_HELPERS_ONLY 1\n#define BRAIN_KV_TIER 2\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu"),
            "\n#define BRAIN_WG_HELPERS_ONLY 1\n#define brain_flash_prefill_combine brain_flash_prefill_hd128_combine\n",
            include_str!("../cu/flash_prefill_f16_hd256_wg.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd128",
        // Asked for by name: `find` answers (PagedAttentionFused, F32) with the head_dim 256 kernel.
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_flash_prefill_f16_hd128",
        what: "flash_prefill_f16_hd256 at head_dim 128 (Qwen3): fp32 pool, fp16 tensor cores, fp32 accumulators",
        reported: "native:flash_prefill_f16_hd128",
        block_dim: 256,
        tile: (64, 1),
        // K and V tiles of 32 keys x (128 + 8 pad) fp16.
        shared_bytes: 2 * 32 * (128 + 8) * 2,
        programmatic: false,
        src: concat!(
            "#define BRAIN_HD 128\n#define brain_flash_prefill_f16_hd256 brain_flash_prefill_f16_hd128\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd128_bf16",
        // Asked for by name: `find` answers (PagedAttentionFused, F32) with the head_dim 256 kernel.
        op: Op::PagedAttentionFused,
        weight: Dtype::BF16,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_flash_prefill_f16_hd128_bf16",
        what: "flash_prefill_f16_hd128 over a bf16 KV cache",
        reported: "native:flash_prefill_f16_hd128_bf16",
        block_dim: 256,
        tile: (64, 1),
        // K and V tiles of 32 keys x (128 + 8 pad) fp16.
        shared_bytes: 2 * 32 * (128 + 8) * 2,
        programmatic: false,
        src: concat!(
            "#define BRAIN_HD 128\n#define BRAIN_KV_TIER 1\n#define brain_flash_prefill_f16_hd256 brain_flash_prefill_f16_hd128_bf16\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd128_kv8",
        // Asked for by name: `find` answers (PagedAttentionFused, F32) with the head_dim 256 kernel.
        op: Op::PagedAttentionFused,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_flash_prefill_f16_hd128_kv8",
        what: "flash_prefill_f16_hd128 over an int8 KV cache with one scale per (token, kv head) row",
        reported: "native:flash_prefill_f16_hd128_kv8",
        block_dim: 256,
        tile: (64, 1),
        // K and V tiles of 32 keys x (128 + 8 pad) fp16.
        shared_bytes: 2 * 32 * (128 + 8) * 2,
        programmatic: false,
        src: concat!(
            "#define BRAIN_HD 128\n#define BRAIN_KV_TIER 2\n#define brain_flash_prefill_f16_hd256 brain_flash_prefill_f16_hd128_kv8\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu")
        ),
    },
    CudaKernel {
        name: "flash_prefill_f16_hd128_kvfp8",
        // Asked for by name: `find` answers (PagedAttentionFused, F32) with the head_dim 256 kernel.
        op: Op::PagedAttentionFused,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_flash_prefill_f16_hd128_kvfp8",
        what: "flash_prefill_f16_hd128 over an FP8 E4M3 KV cache with one scale per (token, kv head) row",
        reported: "native:flash_prefill_f16_hd128_kvfp8",
        block_dim: 256,
        tile: (64, 1),
        // K and V tiles of 32 keys x (128 + 8 pad) fp16.
        shared_bytes: 2 * 32 * (128 + 8) * 2,
        programmatic: false,
        src: concat!(
            "#define BRAIN_HD 128\n#define BRAIN_KV_TIER 3\n#define brain_flash_prefill_f16_hd256 brain_flash_prefill_f16_hd128_kvfp8\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu")
        ),
    },
    CudaKernel {
        name: "flash_attn_fwd_f16_hd64",
        // Asked for by name by `gpu_core::provider::cuda::flash_causal_gqa_fwd_step`.
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_flash_attn_fwd_f16_hd64",
        what: "causal GQA flash attention forward over dense [B*T] buffers at head_dim 64 on fp16 tensor cores (fp32 accumulators), writing the row log-sum-exp the backward rebuilds its weights from",
        reported: "native:flash_attn_fwd_f16_hd64",
        block_dim: 256,
        // 64 query rows per block of one (sample, head).
        tile: (64, 1),
        shared_bytes: 2 * 32 * (64 + 8) * 2,
        programmatic: false,
        src: concat!(
            "#define BRAIN_DENSE 1\n#define BRAIN_HD 64\n#define brain_flash_prefill_f16_hd256 brain_flash_attn_fwd_f16_hd64\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu")
        ),
    },
    CudaKernel {
        name: "flash_attn_fwd_f16_hd128",
        // Asked for by name by `gpu_core::provider::cuda::flash_causal_gqa_fwd_step`.
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_flash_attn_fwd_f16_hd128",
        what: "causal GQA flash attention forward over dense [B*T] buffers at head_dim 128 on fp16 tensor cores (fp32 accumulators), writing the row log-sum-exp the backward rebuilds its weights from",
        reported: "native:flash_attn_fwd_f16_hd128",
        block_dim: 256,
        // 64 query rows per block of one (sample, head).
        tile: (64, 1),
        shared_bytes: 2 * 32 * (128 + 8) * 2,
        programmatic: false,
        src: concat!(
            "#define BRAIN_DENSE 1\n#define BRAIN_HD 128\n#define brain_flash_prefill_f16_hd256 brain_flash_attn_fwd_f16_hd128\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu")
        ),
    },
    CudaKernel {
        name: "flash_attn_fwd_f16_hd256",
        // Asked for by name by `gpu_core::provider::cuda::flash_causal_gqa_fwd_step`.
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_flash_attn_fwd_f16_hd256",
        what: "causal GQA flash attention forward over dense [B*T] buffers at head_dim 256 on fp16 tensor cores (fp32 accumulators), writing the row log-sum-exp the backward rebuilds its weights from",
        reported: "native:flash_attn_fwd_f16_hd256",
        block_dim: 256,
        // 64 query rows per block of one (sample, head).
        tile: (64, 1),
        shared_bytes: 2 * 32 * (256 + 8) * 2,
        programmatic: false,
        src: concat!(
            "#define BRAIN_DENSE 1\n#define BRAIN_HD 256\n#define brain_flash_prefill_f16_hd256 brain_flash_attn_fwd_f16_hd256\n",
            include_str!("../cu/flash_prefill_f16_hd256.cu")
        ),
    },
    CudaKernel {
        name: "flash_bwd_absmax",
        // Asked for by name by `gpu_core::provider::cuda::flash_causal_gqa_bwd_steps`.
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_flash_bwd_absmax",
        what: "the largest |dO| of each of 256 blocks of one flash attention backward call (first pass of its power-of-two scale)",
        reported: "native:flash_bwd_absmax",
        block_dim: 512,
        tile: (64, 1),
        shared_bytes: 16 * 4,
        programmatic: false,
        src: include_str!("../cu/flash_attn_bwd_f16.cu"),
    },
    CudaKernel {
        name: "flash_bwd_scale",
        // Asked for by name by `gpu_core::provider::cuda::flash_causal_gqa_bwd_steps`.
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_flash_bwd_scale",
        what: "the power-of-two scale of one flash attention backward call: the 256 partial maxima of |dO| reduced and mapped to [32, 64)",
        reported: "native:flash_bwd_scale",
        block_dim: 256,
        tile: (64, 1),
        shared_bytes: 8 * 4,
        programmatic: false,
        src: include_str!("../cu/flash_attn_bwd_f16.cu"),
    },
    CudaKernel {
        name: "flash_bwd_dq",
        // Asked for by name by `gpu_core::provider::cuda::flash_causal_gqa_bwd_steps`.
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_flash_bwd_dq",
        what: "causal GQA flash attention backward, dQ and D, over dense [B*T] buffers at head_dim 128 on fp16 tensor cores (fp32 accumulators)",
        reported: "native:flash_bwd_dq",
        block_dim: 256,
        tile: (64, 1),
        shared_bytes: 2 * 32 * (128 + 8) * 2,
        programmatic: false,
        src: include_str!("../cu/flash_attn_bwd_f16.cu"),
    },
    CudaKernel {
        name: "flash_bwd_dkv",
        // Asked for by name by `gpu_core::provider::cuda::flash_causal_gqa_bwd_steps`.
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_flash_bwd_dkv",
        what: "causal GQA flash attention backward, dK and dV (summed over the query heads of the group), over dense [B*T] buffers at head_dim 128 on fp16 tensor cores",
        reported: "native:flash_bwd_dkv",
        block_dim: 256,
        tile: (64, 1),
        shared_bytes: 2 * 32 * (128 + 8) * 2 + 2 * 32 * 4,
        programmatic: false,
        src: include_str!("../cu/flash_attn_bwd_f16.cu"),
    },
    CudaKernel {
        name: "flash_bwd_dq_hd64",
        // Asked for by name by `gpu_core::provider::cuda::flash_causal_gqa_bwd_steps`.
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_flash_bwd_dq_hd64",
        what: "causal GQA flash attention backward, dQ and D, over dense [B*T] buffers at head_dim 64 on fp16 tensor cores (fp32 accumulators)",
        reported: "native:flash_bwd_dq_hd64",
        block_dim: 256,
        tile: (64, 1),
        shared_bytes: 2 * 32 * (64 + 8) * 2,
        programmatic: false,
        src: concat!("#define BRAIN_HD 64\n#define brain_flash_bwd_dq brain_flash_bwd_dq_hd64\n", include_str!("../cu/flash_attn_bwd_f16.cu")),
    },
    CudaKernel {
        name: "flash_bwd_dkv_hd64",
        // Asked for by name by `gpu_core::provider::cuda::flash_causal_gqa_bwd_steps`.
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_flash_bwd_dkv_hd64",
        what: "causal GQA flash attention backward, dK and dV (summed over the query heads of the group), over dense [B*T] buffers at head_dim 64 on fp16 tensor cores",
        reported: "native:flash_bwd_dkv_hd64",
        block_dim: 256,
        tile: (64, 1),
        shared_bytes: 2 * 32 * (64 + 8) * 2 + 2 * 32 * 4,
        programmatic: false,
        src: concat!("#define BRAIN_HD 64\n#define brain_flash_bwd_dkv brain_flash_bwd_dkv_hd64\n", include_str!("../cu/flash_attn_bwd_f16.cu")),
    },
    CudaKernel {
        name: "decode_attn_batched_f32",
        // Asked for by name by `gpu_core::provider::cuda::paged_decode_batched_step`.
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_decode_attn_batched_f32",
        what: "batched paged-KV decode attention at head_dim 128 over an fp32 pool: one launch per layer for 2 or more sequences, the query heads of a group sharing each K and V read",
        reported: "native:decode_attn_batched_f32",
        block_dim: 256,
        tile: (1, 1),
        // Shared: 8 warps x 8 heads x (max, sum) plus the merge tile of 8 x 8 x 32 float4.
        shared_bytes: 8 * 8 * 4 * 2 + 8 * 8 * 32 * 16,
        programmatic: false,
        src: concat!(
            "#define brain_decode_attn_batched brain_decode_attn_batched_f32\n",
            include_str!("../cu/decode_attn_batched.cu")
        ),
    },
    CudaKernel {
        name: "decode_attn_batched_i8",
        // Asked for by name by `gpu_core::provider::cuda::paged_decode_batched_step`.
        op: Op::PagedAttentionFused,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_decode_attn_batched_i8",
        what: "batched paged-KV decode attention at head_dim 128 over an int8 pool with one scale per (token, kv head) row",
        reported: "native:decode_attn_batched_i8",
        block_dim: 256,
        tile: (1, 1),
        // Shared: 8 warps x 8 heads x (max, sum) plus the merge tile of 8 x 8 x 32 float4.
        shared_bytes: 8 * 8 * 4 * 2 + 8 * 8 * 32 * 16,
        programmatic: false,
        src: concat!(
            "#define BRAIN_KV_INT8 1\n#define brain_decode_attn_batched brain_decode_attn_batched_i8\n",
            include_str!("../cu/decode_attn_batched.cu")
        ),
    },
    CudaKernel {
        name: "decode_attn_batched_f32_hd64",
        // Asked for by name by `gpu_core::provider::cuda::paged_decode_batched_step`.
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_decode_attn_batched_f32_hd64",
        what: "batched paged-KV decode attention at head_dim 64 over an fp32 pool: one launch per layer for 2 or more sequences, the query heads of a group sharing each K and V read",
        reported: "native:decode_attn_batched_f32_hd64",
        block_dim: 256,
        tile: (1, 1),
        // Shared: 8 warps x 8 heads x (max, sum) plus the merge tile of 8 x 8 x 64 floats.
        shared_bytes: 8 * 8 * 4 * 2 + 8 * 8 * 64 * 4,
        programmatic: false,
        src: concat!(
            "#define BRAIN_HD 64\n#define brain_decode_attn_batched brain_decode_attn_batched_f32_hd64\n",
            include_str!("../cu/decode_attn_batched.cu")
        ),
    },
    CudaKernel {
        name: "paged_flash_decode_gqa_hd256_kv8",
        // Redirected to by name from every group's WGSL `paged_flash_decode_gqa#GRP=g#kv=int8` (`gpu_core::native_upgrade`).
        op: Op::PagedAttentionFused,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // mma.sync.m16n8k16 with f16 inputs: the floor every fp16 tensor-core kernel here shares.
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_paged_flash_decode_gqa_hd256_kv8",
        what: "split-key GQA decode attention at head_dim 256 and any group of at most 8 over an int8 paged pool on f16 tensor cores (int8 exact in f16, query and probabilities split into two f16 parts): each warp runs its own 16-key chunks, every head of the group from one read of each row; the partial records of the WGSL kernel",
        reported: "native:paged_flash_decode_gqa_hd256_kv8",
        block_dim: 128,
        // One block per (sequence, kv head, key split).
        tile: (1, 1),
        // The query fragments (16 k-steps x 32 lanes x 16 bytes) plus the merge's max and sum of 4 warps x 8 heads; the chunk
        // stages and the merge's outputs are dynamic (`flash_decode_kv8_dynamic_shared_bytes`).
        shared_bytes: 16 * 32 * 16 + 2 * 4 * 8 * 4,
        programmatic: true,
        src: concat!("#define BRAIN_HD 256\n#define BRAIN_DECODE_STAGES 2\n#define brain_paged_flash_decode_gqa_kv8 brain_paged_flash_decode_gqa_hd256_kv8\n", include_str!("../cu/paged_flash_decode_gqa_kv8.cu")),
    },
    CudaKernel {
        name: "paged_flash_decode_gqa_hd256_kvfp8",
        // Redirected to by name from every group's WGSL `paged_flash_decode_gqa#GRP=g#kv=fp8` (`gpu_core::native_upgrade`).
        op: Op::PagedAttentionFused,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        // mma.sync.m16n8k16 with f16 inputs, and the E4M3 pair conversion (`cvt.rn.f16x2.e4m3x2`, sm_89).
        min_cc: FP8_CVT_MIN_CC,
        entry: "brain_paged_flash_decode_gqa_hd256_kvfp8",
        what: "paged_flash_decode_gqa_hd256_kv8 over an FP8 E4M3 pool with one scale per (token, kv head) row: the elements widen to f16 exactly",
        reported: "native:paged_flash_decode_gqa_hd256_kvfp8",
        block_dim: 128,
        // One block per (sequence, kv head, key split).
        tile: (1, 1),
        // The query fragments (16 k-steps x 32 lanes x 16 bytes) plus the merge's max and sum of 4 warps x 8 heads; the chunk
        // stages and the merge's outputs are dynamic (`flash_decode_kv8_dynamic_shared_bytes`).
        shared_bytes: 16 * 32 * 16 + 2 * 4 * 8 * 4,
        programmatic: true,
        src: concat!("#define BRAIN_HD 256\n#define BRAIN_DECODE_STAGES 2\n#define BRAIN_KV_FP8 1\n#define brain_paged_flash_decode_gqa_kv8 brain_paged_flash_decode_gqa_hd256_kvfp8\n", include_str!("../cu/paged_flash_decode_gqa_kv8.cu")),
    },
    CudaKernel {
        name: "paged_flash_decode_gqa_hd128_kv8",
        // Redirected to by name from every group's WGSL `paged_flash_decode_gqa#GRP=g,HD=128,HD4=32,HDS=7#kv=int8` (`gpu_core::native_upgrade`).
        op: Op::PagedAttentionFused,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // mma.sync.m16n8k16 with f16 inputs: the floor every fp16 tensor-core kernel here shares.
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_paged_flash_decode_gqa_hd128_kv8",
        what: "split-key GQA decode attention at head_dim 128 and any group of at most 8 over an int8 paged pool on f16 tensor cores (int8 exact in f16, query and probabilities split into two f16 parts): each warp runs its own 16-key chunks, every head of the group from one read of each row; the partial records of the WGSL kernel",
        reported: "native:paged_flash_decode_gqa_hd128_kv8",
        block_dim: 128,
        // One block per (sequence, kv head, key split).
        tile: (1, 1),
        // The query fragments (8 k-steps x 32 lanes x 16 bytes) plus the merge's max and sum of 4 warps x 8 heads; the chunk
        // stages and the merge's outputs are dynamic (`flash_decode_kv8_dynamic_shared_bytes`).
        shared_bytes: 8 * 32 * 16 + 2 * 4 * 8 * 4,
        programmatic: true,
        src: concat!("#define BRAIN_HD 128\n#define BRAIN_DECODE_STAGES 2\n#define brain_paged_flash_decode_gqa_kv8 brain_paged_flash_decode_gqa_hd128_kv8\n", include_str!("../cu/paged_flash_decode_gqa_kv8.cu")),
    },
    CudaKernel {
        name: "paged_flash_decode_gqa_hd128_kvfp8",
        // Redirected to by name from every group's WGSL `paged_flash_decode_gqa#GRP=g,HD=128,HD4=32,HDS=7#kv=fp8` (`gpu_core::native_upgrade`).
        op: Op::PagedAttentionFused,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        // mma.sync.m16n8k16 with f16 inputs, and the E4M3 pair conversion (`cvt.rn.f16x2.e4m3x2`, sm_89).
        min_cc: FP8_CVT_MIN_CC,
        entry: "brain_paged_flash_decode_gqa_hd128_kvfp8",
        what: "paged_flash_decode_gqa_hd128_kv8 over an FP8 E4M3 pool with one scale per (token, kv head) row: the elements widen to f16 exactly",
        reported: "native:paged_flash_decode_gqa_hd128_kvfp8",
        block_dim: 128,
        // One block per (sequence, kv head, key split).
        tile: (1, 1),
        // The query fragments (8 k-steps x 32 lanes x 16 bytes) plus the merge's max and sum of 4 warps x 8 heads; the chunk
        // stages and the merge's outputs are dynamic (`flash_decode_kv8_dynamic_shared_bytes`).
        shared_bytes: 8 * 32 * 16 + 2 * 4 * 8 * 4,
        programmatic: true,
        src: concat!("#define BRAIN_HD 128\n#define BRAIN_DECODE_STAGES 2\n#define BRAIN_KV_FP8 1\n#define brain_paged_flash_decode_gqa_kv8 brain_paged_flash_decode_gqa_hd128_kvfp8\n", include_str!("../cu/paged_flash_decode_gqa_kv8.cu")),
    },
    CudaKernel {
        name: "paged_flash_decode_gqa_hd256_f32",
        // Redirected to by name from every group's WGSL `paged_flash_decode_gqa#GRP=g` (`gpu_core::native_upgrade`).
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        // mma.sync.m16n8k8 with TF32 operands.
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_paged_flash_decode_gqa_hd256_f32",
        what: "split-key GQA decode attention at head_dim 256 and any group of at most 8 over an f32 paged pool on TF32 tensor cores (operands split hi/lo, three products): each warp runs its own 16-key chunks, every head of the group from one read; the partial records of the WGSL kernel",
        reported: "native:paged_flash_decode_gqa_hd256_f32",
        block_dim: 128,
        tile: (1, 1),
        // The query fragments and, reusing their bytes, the merge of 4 warps x 8 heads x 256 outputs; the maxima and sums.
        shared_bytes: 4 * 8 * 256 * 4 + 2 * 4 * 8 * 4,
        programmatic: true,
        src: concat!(
            "#define BRAIN_HD 256\n#define brain_paged_flash_decode_gqa_tf32 brain_paged_flash_decode_gqa_hd256_f32\n",
            include_str!("../cu/paged_flash_decode_gqa_tf32.cu")
        ),
    },
    CudaKernel {
        name: "paged_flash_decode_gqa_hd128_f32",
        // Redirected to by name from every group's WGSL `paged_flash_decode_gqa#GRP=g,HD=128,HD4=32,HDS=7` (`gpu_core::native_upgrade`).
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        // mma.sync.m16n8k8 with TF32 operands.
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_paged_flash_decode_gqa_hd128_f32",
        what: "split-key GQA decode attention at head_dim 128 and any group of at most 8 over an f32 paged pool on TF32 tensor cores (operands split hi/lo, three products): each warp runs its own 16-key chunks, every head of the group from one read; the partial records of the WGSL kernel",
        reported: "native:paged_flash_decode_gqa_hd128_f32",
        block_dim: 128,
        tile: (1, 1),
        // The query fragments and, reusing their bytes, the merge of 4 warps x 8 heads x 128 outputs; the maxima and sums.
        shared_bytes: 4 * 8 * 128 * 4 + 2 * 4 * 8 * 4,
        programmatic: true,
        src: concat!(
            "#define BRAIN_HD 128\n#define brain_paged_flash_decode_gqa_tf32 brain_paged_flash_decode_gqa_hd128_f32\n",
            include_str!("../cu/paged_flash_decode_gqa_tf32.cu")
        ),
    },
    CudaKernel {
        name: "paged_flash_decode_gqa_hd256_kvbf16",
        // Redirected to by name from every group's WGSL `paged_flash_decode_gqa#GRP=g#kv=bf16` (`gpu_core::native_upgrade`).
        op: Op::PagedAttentionFused,
        weight: Dtype::BF16,
        by_name: true,
        source: ImplSource::Tuned,
        // mma.sync.m16n8k16 with bf16 inputs and `movmatrix`: sm_80.
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_paged_flash_decode_gqa_hd256_kvbf16",
        what: "split-key GQA decode attention at head_dim 256 and any group of at most 8 over a bf16 paged pool on bf16 tensor cores (bf16 exact as an operand, query and probabilities split into three bf16 parts): keys are the rows of the score product, each warp runs its own 16-key chunks through a cp.async ring, every head of the group from one read; the partial records of the WGSL kernel",
        reported: "native:paged_flash_decode_gqa_hd256_kvbf16",
        block_dim: 128,
        // One block per (sequence, kv head, key split).
        tile: (1, 1),
        // The query fragments (16 k-steps x 3 parts x 32 lanes x 8 bytes) plus the merge's max and sum of 4 warps x 8 heads; the
        // cp.async ring and the merge's outputs are dynamic (`flash_decode_bf16_dynamic_shared_bytes`).
        shared_bytes: 16 * 3 * 32 * 8 + 2 * 4 * 8 * 4,
        programmatic: true,
        src: concat!("#define BRAIN_HD 256\n#define BRAIN_DECODE_STAGES 3\n#define BRAIN_BLOCKS_PER_SM 2\n#define brain_paged_flash_decode_gqa_kvbf16 brain_paged_flash_decode_gqa_hd256_kvbf16\n", include_str!("../cu/paged_flash_decode_gqa_kvbf16.cu")),
    },
    CudaKernel {
        name: "paged_flash_decode_gqa_hd128_kvbf16",
        // Redirected to by name from every group's WGSL `paged_flash_decode_gqa#GRP=g,HD=128,HD4=32,HDS=7#kv=bf16` (`gpu_core::native_upgrade`).
        op: Op::PagedAttentionFused,
        weight: Dtype::BF16,
        by_name: true,
        source: ImplSource::Tuned,
        // mma.sync.m16n8k16 with bf16 inputs and `movmatrix`: sm_80.
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_paged_flash_decode_gqa_hd128_kvbf16",
        what: "split-key GQA decode attention at head_dim 128 and any group of at most 8 over a bf16 paged pool on bf16 tensor cores (bf16 exact as an operand, query and probabilities split into three bf16 parts): keys are the rows of the score product, each warp runs its own 16-key chunks through a cp.async ring, every head of the group from one read; the partial records of the WGSL kernel",
        reported: "native:paged_flash_decode_gqa_hd128_kvbf16",
        block_dim: 128,
        // One block per (sequence, kv head, key split).
        tile: (1, 1),
        // The query fragments (8 k-steps x 3 parts x 32 lanes x 8 bytes) plus the merge's max and sum of 4 warps x 8 heads; the
        // cp.async ring and the merge's outputs are dynamic (`flash_decode_bf16_dynamic_shared_bytes`).
        shared_bytes: 8 * 3 * 32 * 8 + 2 * 4 * 8 * 4,
        programmatic: true,
        src: concat!("#define BRAIN_HD 128\n#define BRAIN_DECODE_STAGES 3\n#define BRAIN_BLOCKS_PER_SM 4\n#define brain_paged_flash_decode_gqa_kvbf16 brain_paged_flash_decode_gqa_hd128_kvbf16\n", include_str!("../cu/paged_flash_decode_gqa_kvbf16.cu")),
    },
    CudaKernel {
        name: "paged_flash_decode_gqa_combine",
        // Redirected to by name from the WGSL `paged_flash_decode_gqa_combine` (`gpu_core::native_upgrade`).
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_paged_flash_decode_gqa_combine",
        what: "merge of the split-key decode attention's partial records: the global max first, every split's weight once in shared memory, then independent per-channel sums (no serial exp chain)",
        reported: "native:paged_flash_decode_gqa_combine",
        block_dim: 64,
        // One block per 64 channels of a (sequence, head).
        tile: (1, 1),
        // Split weights (at most 4096) + 2 warp partials + the max and the sum.
        shared_bytes: 4 * (4096 + 2 + 2),
        programmatic: true,
        src: include_str!("../cu/paged_flash_decode_gqa_combine.cu"),
    },
    CudaKernel {
        name: "paged_flash_decode_gqa_combine_bf16",
        op: Op::PagedAttentionFused,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_paged_flash_decode_gqa_combine_bf16",
        what: "paged_flash_decode_gqa_combine with the context written only as the packed bf16 operand of the output projection's tensor-core product: replaces the merge plus a cast_f32_bf16 launch",
        reported: "native:paged_flash_decode_gqa_combine_bf16",
        block_dim: 64,
        // One block per 64 channels of a (sequence, head).
        tile: (1, 1),
        // Split weights (at most 4096) + 2 warp partials + the max and the sum.
        shared_bytes: 4 * (4096 + 2 + 2),
        programmatic: true,
        src: include_str!("../cu/paged_flash_decode_gqa_combine.cu"),
    },
    CudaKernel {
        name: "kv_append_i8_clipped",
        // Redirected to by name from the WGSL `paged_kv_append_i8_clipped_batched` (`gpu_core::native_upgrade`).
        op: Op::Elementwise,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_kv_append_i8_clipped",
        what: "int8 paged-KV append with a clipped per-(token, kv head) scale, one warp per head instead of one thread; bit-identical to paged_kv_append_i8_clipped_batched",
        reported: "native:kv_append_i8_clipped",
        block_dim: 128,
        // Four (token, kv head) pairs per block.
        tile: (4, 1),
        shared_bytes: 0,
        programmatic: true,
        src: include_str!("../cu/kv_append_i8.cu"),
    },
    CudaKernel {
        name: "kv_append_i8_clipped_kv",
        op: Op::Elementwise,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_kv_append_i8_clipped_kv",
        what: "kv_append_i8_clipped for the K and the V rows of the same tokens in one launch, one warp per (token, kv head) of each; bit-identical to two paged_kv_append_i8_clipped_batched dispatches",
        reported: "native:kv_append_i8_clipped_kv",
        block_dim: 128,
        // Four (token, kv head) pairs per block.
        tile: (4, 1),
        shared_bytes: 0,
        programmatic: true,
        src: include_str!("../cu/kv_append_i8.cu"),
    },
    CudaKernel {
        name: "kv_append_bf16",
        // Redirected to by name from the generated `paged_kv_append_batched_word#pool=bf16` (`gpu_core::native_upgrade`).
        op: Op::Elementwise,
        weight: Dtype::BF16,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_kv_append_bf16",
        what: "bf16 paged-KV append, four values a thread through one 16-byte load and one 8-byte store instead of a read-modify-write of a pool word per value; bit-identical to paged_kv_append_batched_word#pool=bf16",
        reported: "native:kv_append_bf16",
        block_dim: 256,
        // Four values (one thread) per row quad: 256 quads a block.
        tile: (256, 1),
        shared_bytes: 0,
        programmatic: true,
        src: include_str!("../cu/kv_append_bf16.cu"),
    },
    CudaKernel {
        name: "gdn_chunk_loop_f32",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        by_name: false,
        source: ImplSource::Tuned,
        // Plain fp32 arithmetic and shared memory: nothing here needs a newer
        // architecture. Which devices take it is the model's decision.
        min_cc: BASELINE_MIN_CC,
        entry: "brain_gdn_chunk_loop_f32",
        what: "Gated DeltaNet's whole across-chunk recurrence in one launch (fp32, bit-identical to the nine-dispatch-per-chunk sequence), head split over four 32-column blocks",
        reported: "native:gdn_chunk_loop_f32",
        block_dim: 128,
        // One block covers the whole chunk (up to 64 rows) of one head and 32 of its 128 value columns.
        tile: (64, 32),
        // State slice 128x32 + v_new 64x32 + the staged A tile 32x(128+1), all f32.
        shared_bytes: (128 * 32 + 64 * 32 + 32 * 129) * 4,
        programmatic: false,
        src: include_str!("../cu/gdn_chunk_loop_f32.cu"),
    },
    CudaKernel {
        name: "matmul_i8_gemv",
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: false,
        source: ImplSource::Tuned,
        // Runs from the baseline: the `__dp4a` is gated behind `__CUDA_ARCH__ >= 610` in the
        // source, with a bit-identical integer body for the parts below it.
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_i8_gemv",
        what: "packed-int8 skinny-M GEMV (up to 8 rows of x per weight pass); 16 B weight loads and dp4a, bit-identical to matmul_i8_gemv_reg below 5 rows (and everywhere without int8 tensor cores), int8 tensor cores (mma.sync m16n8k32) from 5 rows on compute capability 8.0+",
        reported: "native:matmul_i8_gemv",
        block_dim: 128,
        // 8 rows of x by 16 weight rows per block.
        tile: (8, 16),
        shared_bytes: 0,
        programmatic: true,
        src: include_str!("../cu/matmul_i8_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_i8_gemv_wide",
        // The same source built with `BRAIN_I8G_WIDE_TILE`, for devices with int8 tensor cores: a block serves up to
        // 32 rows of x against one read of its 16 weight rows, so a batched decode step streams every weight
        // matrix from memory once instead of once per eight rows. One candidate of the int8 decode linear's set
        // beside `matmul_i8_gemv` (`gpu_core::native_tune` chooses among them), asked for by name.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_i8_gemv_wide",
        what: "packed-int8 skinny-M GEMV for up to 32 rows of x per weight pass on int8 tensor cores (mma.sync m16n8k32, one MMA per scale group and tile of eight rows); bit-identical to matmul_i8_gemv below 5 rows",
        reported: "native:matmul_i8_gemv_wide",
        block_dim: 128,
        // 32 rows of x by 16 weight rows per block.
        tile: (32, 16),
        shared_bytes: 0,
        programmatic: true,
        src: concat!(
            "#define BRAIN_I8G_WIDE_TILE 1\n#define brain_matmul_i8_gemv brain_matmul_i8_gemv_wide\n",
            include_str!("../cu/matmul_i8_gemv.cu")
        ),
    },
    CudaKernel {
        name: "matmul_i8_stream_s1",
        // Weight-streaming candidate of the int8 decode linear: cp.async ring through shared memory, ldmatrix and
        // int8 MMAs, 64 weight rows a block and K split over a cluster of 1 block(s) (the cluster size is the
        // launch's, see `gpu_core::native_upgrade`). One source, one entry per shape so the autotuner can choose it
        // per shape class.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // `cp.async` and the int8 MMA from 8.0; the cluster and its distributed shared memory from 9.0.
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_i8_stream_s1",
        what: "packed-int8 skinny-M matmul for 5 to 32 rows of x that streams weights through a cp.async ring into shared memory (64 weight rows a block, ldmatrix, mma.sync m16n8k32), K split over 1 block(s) of a cluster; agrees with matmul_i8_gemv_reg to f32 rounding",
        reported: "native:matmul_i8_stream_s1",
        block_dim: 128,
        tile: (32, 64),
        // The stage ring is dynamic shared memory (`i8_stream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define brain_matmul_i8_stream brain_matmul_i8_stream_s1\n", include_str!("../cu/matmul_i8_stream.cu")),
    },
    CudaKernel {
        name: "matmul_i8_stream_s2",
        // Weight-streaming candidate of the int8 decode linear: cp.async ring through shared memory, ldmatrix and
        // int8 MMAs, 64 weight rows a block and K split over a cluster of 2 block(s) (the cluster size is the
        // launch's, see `gpu_core::native_upgrade`). One source, one entry per shape so the autotuner can choose it
        // per shape class.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // `cp.async` and the int8 MMA from 8.0; the cluster and its distributed shared memory from 9.0.
        min_cc: CLUSTER_MIN_CC,
        entry: "brain_matmul_i8_stream_s2",
        what: "packed-int8 skinny-M matmul for 5 to 32 rows of x that streams weights through a cp.async ring into shared memory (64 weight rows a block, ldmatrix, mma.sync m16n8k32), K split over 2 block(s) of a cluster; agrees with matmul_i8_gemv_reg to f32 rounding",
        reported: "native:matmul_i8_stream_s2",
        block_dim: 128,
        tile: (32, 64),
        // The stage ring is dynamic shared memory (`i8_stream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define brain_matmul_i8_stream brain_matmul_i8_stream_s2\n", include_str!("../cu/matmul_i8_stream.cu")),
    },
    CudaKernel {
        name: "matmul_i8_stream_s4",
        // Weight-streaming candidate of the int8 decode linear: cp.async ring through shared memory, ldmatrix and
        // int8 MMAs, 64 weight rows a block and K split over a cluster of 4 block(s) (the cluster size is the
        // launch's, see `gpu_core::native_upgrade`). One source, one entry per shape so the autotuner can choose it
        // per shape class.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // `cp.async` and the int8 MMA from 8.0; the cluster and its distributed shared memory from 9.0.
        min_cc: CLUSTER_MIN_CC,
        entry: "brain_matmul_i8_stream_s4",
        what: "packed-int8 skinny-M matmul for 5 to 32 rows of x that streams weights through a cp.async ring into shared memory (64 weight rows a block, ldmatrix, mma.sync m16n8k32), K split over 4 block(s) of a cluster; agrees with matmul_i8_gemv_reg to f32 rounding",
        reported: "native:matmul_i8_stream_s4",
        block_dim: 128,
        tile: (32, 64),
        // The stage ring is dynamic shared memory (`i8_stream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define brain_matmul_i8_stream brain_matmul_i8_stream_s4\n", include_str!("../cu/matmul_i8_stream.cu")),
    },
    CudaKernel {
        name: "matmul_i8_stream_s8",
        // Weight-streaming candidate of the int8 decode linear: cp.async ring through shared memory, ldmatrix and
        // int8 MMAs, 64 weight rows a block and K split over a cluster of 8 block(s) (the cluster size is the
        // launch's, see `gpu_core::native_upgrade`). One source, one entry per shape so the autotuner can choose it
        // per shape class.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // `cp.async` and the int8 MMA from 8.0; the cluster and its distributed shared memory from 9.0.
        min_cc: CLUSTER_MIN_CC,
        entry: "brain_matmul_i8_stream_s8",
        what: "packed-int8 skinny-M matmul for 5 to 32 rows of x that streams weights through a cp.async ring into shared memory (64 weight rows a block, ldmatrix, mma.sync m16n8k32), K split over 8 block(s) of a cluster; agrees with matmul_i8_gemv_reg to f32 rounding",
        reported: "native:matmul_i8_stream_s8",
        block_dim: 128,
        tile: (32, 64),
        // The stage ring is dynamic shared memory (`i8_stream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define brain_matmul_i8_stream brain_matmul_i8_stream_s8\n", include_str!("../cu/matmul_i8_stream.cu")),
    },
    CudaKernel {
        name: "matmul_i8_stream_w1",
        // Weight-streaming candidate of the int8 decode linear: cp.async ring through shared memory, ldmatrix and
        // int8 MMAs, 128 weight rows a block and K split over a cluster of 1 block(s) (the cluster size is the
        // launch's, see `gpu_core::native_upgrade`). One source, one entry per shape so the autotuner can choose it
        // per shape class.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // `cp.async` and the int8 MMA from 8.0; the cluster and its distributed shared memory from 9.0.
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_i8_stream_w1",
        what: "packed-int8 skinny-M matmul for 5 to 32 rows of x that streams weights through a cp.async ring into shared memory (128 weight rows a block, ldmatrix, mma.sync m16n8k32), K split over 1 block(s) of a cluster; agrees with matmul_i8_gemv_reg to f32 rounding",
        reported: "native:matmul_i8_stream_w1",
        block_dim: 128,
        tile: (32, 128),
        // The stage ring is dynamic shared memory (`i8_stream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_I8S_ATILES 2\n#define BRAIN_I8S_STAGES 4\n#define brain_matmul_i8_stream brain_matmul_i8_stream_w1\n", include_str!("../cu/matmul_i8_stream.cu")),
    },
    CudaKernel {
        name: "matmul_i8_stream_w2",
        // Weight-streaming candidate of the int8 decode linear: cp.async ring through shared memory, ldmatrix and
        // int8 MMAs, 128 weight rows a block and K split over a cluster of 2 block(s) (the cluster size is the
        // launch's, see `gpu_core::native_upgrade`). One source, one entry per shape so the autotuner can choose it
        // per shape class.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // `cp.async` and the int8 MMA from 8.0; the cluster and its distributed shared memory from 9.0.
        min_cc: CLUSTER_MIN_CC,
        entry: "brain_matmul_i8_stream_w2",
        what: "packed-int8 skinny-M matmul for 5 to 32 rows of x that streams weights through a cp.async ring into shared memory (128 weight rows a block, ldmatrix, mma.sync m16n8k32), K split over 2 block(s) of a cluster; agrees with matmul_i8_gemv_reg to f32 rounding",
        reported: "native:matmul_i8_stream_w2",
        block_dim: 128,
        tile: (32, 128),
        // The stage ring is dynamic shared memory (`i8_stream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_I8S_ATILES 2\n#define BRAIN_I8S_STAGES 4\n#define brain_matmul_i8_stream brain_matmul_i8_stream_w2\n", include_str!("../cu/matmul_i8_stream.cu")),
    },
    CudaKernel {
        name: "matmul_i8_stream_w4",
        // Weight-streaming candidate of the int8 decode linear: cp.async ring through shared memory, ldmatrix and
        // int8 MMAs, 128 weight rows a block and K split over a cluster of 4 block(s) (the cluster size is the
        // launch's, see `gpu_core::native_upgrade`). One source, one entry per shape so the autotuner can choose it
        // per shape class.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // `cp.async` and the int8 MMA from 8.0; the cluster and its distributed shared memory from 9.0.
        min_cc: CLUSTER_MIN_CC,
        entry: "brain_matmul_i8_stream_w4",
        what: "packed-int8 skinny-M matmul for 5 to 32 rows of x that streams weights through a cp.async ring into shared memory (128 weight rows a block, ldmatrix, mma.sync m16n8k32), K split over 4 block(s) of a cluster; agrees with matmul_i8_gemv_reg to f32 rounding",
        reported: "native:matmul_i8_stream_w4",
        block_dim: 128,
        tile: (32, 128),
        // The stage ring is dynamic shared memory (`i8_stream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_I8S_ATILES 2\n#define BRAIN_I8S_STAGES 4\n#define brain_matmul_i8_stream brain_matmul_i8_stream_w4\n", include_str!("../cu/matmul_i8_stream.cu")),
    },
    CudaKernel {
        name: "matmul_i8_stream_w8",
        // Weight-streaming candidate of the int8 decode linear: cp.async ring through shared memory, ldmatrix and
        // int8 MMAs, 128 weight rows a block and K split over a cluster of 8 block(s) (the cluster size is the
        // launch's, see `gpu_core::native_upgrade`). One source, one entry per shape so the autotuner can choose it
        // per shape class.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // `cp.async` and the int8 MMA from 8.0; the cluster and its distributed shared memory from 9.0.
        min_cc: CLUSTER_MIN_CC,
        entry: "brain_matmul_i8_stream_w8",
        what: "packed-int8 skinny-M matmul for 5 to 32 rows of x that streams weights through a cp.async ring into shared memory (128 weight rows a block, ldmatrix, mma.sync m16n8k32), K split over 8 block(s) of a cluster; agrees with matmul_i8_gemv_reg to f32 rounding",
        reported: "native:matmul_i8_stream_w8",
        block_dim: 128,
        tile: (32, 128),
        // The stage ring is dynamic shared memory (`i8_stream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_I8S_ATILES 2\n#define BRAIN_I8S_STAGES 4\n#define brain_matmul_i8_stream brain_matmul_i8_stream_w8\n", include_str!("../cu/matmul_i8_stream.cu")),
    },
    CudaKernel {
        name: "matmul_i8_stream_r1",
        // Weight-streaming candidate for 33 to 64 rows of x (a decode step of a large batch, past the decode regime):
        // the `matmul_i8_stream_*` structure with room for 64 rows of x in the stage ring, 64 weight rows a block of
        // 4 warps and K split over a cluster of 1 block(s) (the cluster size is the launch's, see
        // `gpu_core::native_upgrade`). One candidate of the int8 prefill-sized GEMM's set.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // `cp.async` and the int8 MMA from 8.0; the cluster and its distributed shared memory from 9.0.
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_i8_stream_r1",
        what: "packed-int8 matmul for 33 to 64 rows of x that streams weights through a cp.async ring into shared memory (64 weight rows a block, ldmatrix, mma.sync m16n8k32), K split over 1 block(s) of a cluster; agrees with matmul_i8_gemv_reg to f32 rounding",
        reported: "native:matmul_i8_stream_r1",
        block_dim: 128,
        tile: (64, 64),
        // The stage ring is dynamic shared memory (`i8_stream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_I8S_MAX_ROWS 64\n#define BRAIN_I8S_STAGES 3\n#define BRAIN_I8S_MIN_BLOCKS 4\n#define brain_matmul_i8_stream brain_matmul_i8_stream_r1\n", include_str!("../cu/matmul_i8_stream.cu")),
    },
    CudaKernel {
        name: "matmul_i8_stream_r2",
        // Weight-streaming candidate for 33 to 64 rows of x (a decode step of a large batch, past the decode regime):
        // the `matmul_i8_stream_*` structure with room for 64 rows of x in the stage ring, 64 weight rows a block of
        // 4 warps and K split over a cluster of 2 block(s) (the cluster size is the launch's, see
        // `gpu_core::native_upgrade`). One candidate of the int8 prefill-sized GEMM's set.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // `cp.async` and the int8 MMA from 8.0; the cluster and its distributed shared memory from 9.0.
        min_cc: CLUSTER_MIN_CC,
        entry: "brain_matmul_i8_stream_r2",
        what: "packed-int8 matmul for 33 to 64 rows of x that streams weights through a cp.async ring into shared memory (64 weight rows a block, ldmatrix, mma.sync m16n8k32), K split over 2 block(s) of a cluster; agrees with matmul_i8_gemv_reg to f32 rounding",
        reported: "native:matmul_i8_stream_r2",
        block_dim: 128,
        tile: (64, 64),
        // The stage ring is dynamic shared memory (`i8_stream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_I8S_MAX_ROWS 64\n#define BRAIN_I8S_STAGES 3\n#define BRAIN_I8S_MIN_BLOCKS 4\n#define brain_matmul_i8_stream brain_matmul_i8_stream_r2\n", include_str!("../cu/matmul_i8_stream.cu")),
    },
    CudaKernel {
        name: "matmul_i8_stream_r4",
        // Weight-streaming candidate for 33 to 64 rows of x (a decode step of a large batch, past the decode regime):
        // the `matmul_i8_stream_*` structure with room for 64 rows of x in the stage ring, 64 weight rows a block of
        // 4 warps and K split over a cluster of 4 block(s) (the cluster size is the launch's, see
        // `gpu_core::native_upgrade`). One candidate of the int8 prefill-sized GEMM's set.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // `cp.async` and the int8 MMA from 8.0; the cluster and its distributed shared memory from 9.0.
        min_cc: CLUSTER_MIN_CC,
        entry: "brain_matmul_i8_stream_r4",
        what: "packed-int8 matmul for 33 to 64 rows of x that streams weights through a cp.async ring into shared memory (64 weight rows a block, ldmatrix, mma.sync m16n8k32), K split over 4 block(s) of a cluster; agrees with matmul_i8_gemv_reg to f32 rounding",
        reported: "native:matmul_i8_stream_r4",
        block_dim: 128,
        tile: (64, 64),
        // The stage ring is dynamic shared memory (`i8_stream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_I8S_MAX_ROWS 64\n#define BRAIN_I8S_STAGES 3\n#define BRAIN_I8S_MIN_BLOCKS 4\n#define brain_matmul_i8_stream brain_matmul_i8_stream_r4\n", include_str!("../cu/matmul_i8_stream.cu")),
    },
    CudaKernel {
        name: "matmul_i8_dq_wgmma",
        // Hopper prefill candidate of the int8 linear: warpgroup `wgmma` m64n128k16 on bf16 operands, the activations A
        // (bf16 rows) and the weights B, dequantised from their int8 codes times the group scale into shared memory while the
        // tensor cores run the previous k-tile. No per-group fold; one f32 accumulation across K.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_i8_dq_wgmma",
        what: "int8-weight GEMM against bf16 activations on Hopper warpgroup tensor cores (wgmma m64n128k16, 128x128 tile, cp.async ring) with the weight codes times their group scale dequantised to bf16 while the previous k-tile runs; agrees with the f64 reference of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_i8_dq_wgmma",
        block_dim: 256,
        // 128 rows of x x 128 weight rows per block.
        tile: (128, 128),
        // The ring and the dequantised tiles are dynamic shared memory (`I8_DQ_WGMMA_DYNAMIC_SHARED_BYTES`).
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/matmul_i8_dq_wgmma.cu"),
    },
    CudaKernel {
        name: "matmul_i8_dq_mma",
        // Prefill candidate of the int8 linear for any device with warp-level bf16 tensor cores: `mma.sync` m16n8k16 on
        // bf16 operands, the activations A (bf16 rows) and the weights B, dequantised from their int8 codes times the group
        // scale into shared memory once per k-tile. No per-group fold; one f32 accumulation across K. Where warpgroup MMA
        // exists too (`matmul_i8_dq_wgmma`) the autotuner measures both.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_i8_dq_mma",
        what: "int8-weight GEMM against bf16 activations on warp-level tensor cores (mma.sync m16n8k16, 128x128 tile, 64-deep k-tiles through a 3-stage cp.async ring) with the weight codes times their group scale dequantised to bf16 in shared memory; agrees with the f64 reference of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_i8_dq_mma",
        block_dim: 256,
        // 128 rows of x x 128 weight rows per block.
        tile: (128, 128),
        // The ring and the dequantised tiles are dynamic shared memory (`I8_DQ_MMA_DYNAMIC_SHARED_BYTES`).
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/matmul_i8_dq_mma.cu"),
    },
    CudaKernel {
        name: "matmul_i8_dq_mma_o2",
        // `matmul_i8_dq_mma` built for two blocks an SM (two ring stages, one bf16 tile, 66 KB): sixteen warps in two
        // independent barrier phases, so one block's tensor-core work can fill the other's shared-memory phase.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_i8_dq_mma_o2",
        what: "int8-weight GEMM against bf16 activations on warp-level tensor cores, the dequantise-to-bf16 GEMM built for two blocks an SM (2 cp.async stages, one bf16 tile, 66 KB of shared memory)",
        reported: "native:matmul_i8_dq_mma_o2",
        block_dim: 256,
        tile: (128, 128),
        shared_bytes: 0,
        programmatic: false,
        src: concat!("#define BRAIN_DQM_STAGES 2\n#define BRAIN_DQM_DTILES 1\n#define BRAIN_DQM_MIN_BLOCKS 2\n#define BRAIN_DQM_ENTRY brain_matmul_i8_dq_mma_o2\n", include_str!("../cu/matmul_i8_dq_mma.cu")),
    },
    CudaKernel {
        name: "matmul_i8_dq_stream_r1",
        // Dequantize-in-register weight-streaming candidate of the int8 linear for 33 to 64 rows of x: int8 weight codes
        // times their group scale become bf16 in registers (no per-group fold), the activations are bf16 and the
        // accumulation is f32 across all of K. cp.async ring through shared memory, ldmatrix, mma.sync m16n8k16, 64
        // weight rows a block, K split over a cluster of 1 block(s) (the cluster size is the launch's, see
        // `gpu_core::native_upgrade`). The activation form is the bf16 rows, not the packed int8 ones.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // `cp.async` and the bf16 MMA from 8.0; the cluster and its distributed shared memory from 9.0.
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_i8_dq_stream_r1",
        what: "int8-weight matmul for 33 to 64 rows of bf16 x that dequantises the weight codes times their group scale to bf16 in registers and accumulates in f32 across K (cp.async ring, ldmatrix, mma.sync m16n8k16, 64 weight rows a block), K split over 1 block(s) of a cluster; agrees with the f64 reference of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_i8_dq_stream_r1",
        block_dim: 128,
        tile: (64, 64),
        // The stage ring is dynamic shared memory (`i8_dq_stream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_DQS_STAGES 3\n#define BRAIN_DQS_MAX_ROWS 64\n#define BRAIN_DQS_MIN_BLOCKS 4\n#define brain_matmul_i8_dq_stream brain_matmul_i8_dq_stream_r1\n", include_str!("../cu/matmul_i8_dq_stream.cu")),
    },
    CudaKernel {
        name: "matmul_i8_dq_stream_r2",
        // Dequantize-in-register weight-streaming candidate of the int8 linear for 33 to 64 rows of x: int8 weight codes
        // times their group scale become bf16 in registers (no per-group fold), the activations are bf16 and the
        // accumulation is f32 across all of K. cp.async ring through shared memory, ldmatrix, mma.sync m16n8k16, 64
        // weight rows a block, K split over a cluster of 2 block(s) (the cluster size is the launch's, see
        // `gpu_core::native_upgrade`). The activation form is the bf16 rows, not the packed int8 ones.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // `cp.async` and the bf16 MMA from 8.0; the cluster and its distributed shared memory from 9.0.
        min_cc: CLUSTER_MIN_CC,
        entry: "brain_matmul_i8_dq_stream_r2",
        what: "int8-weight matmul for 33 to 64 rows of bf16 x that dequantises the weight codes times their group scale to bf16 in registers and accumulates in f32 across K (cp.async ring, ldmatrix, mma.sync m16n8k16, 64 weight rows a block), K split over 2 block(s) of a cluster; agrees with the f64 reference of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_i8_dq_stream_r2",
        block_dim: 128,
        tile: (64, 64),
        // The stage ring is dynamic shared memory (`i8_dq_stream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_DQS_STAGES 3\n#define BRAIN_DQS_MAX_ROWS 64\n#define BRAIN_DQS_MIN_BLOCKS 4\n#define brain_matmul_i8_dq_stream brain_matmul_i8_dq_stream_r2\n", include_str!("../cu/matmul_i8_dq_stream.cu")),
    },
    CudaKernel {
        name: "matmul_i8_dq_stream_r4",
        // Dequantize-in-register weight-streaming candidate of the int8 linear for 33 to 64 rows of x: int8 weight codes
        // times their group scale become bf16 in registers (no per-group fold), the activations are bf16 and the
        // accumulation is f32 across all of K. cp.async ring through shared memory, ldmatrix, mma.sync m16n8k16, 64
        // weight rows a block, K split over a cluster of 4 block(s) (the cluster size is the launch's, see
        // `gpu_core::native_upgrade`). The activation form is the bf16 rows, not the packed int8 ones.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // `cp.async` and the bf16 MMA from 8.0; the cluster and its distributed shared memory from 9.0.
        min_cc: CLUSTER_MIN_CC,
        entry: "brain_matmul_i8_dq_stream_r4",
        what: "int8-weight matmul for 33 to 64 rows of bf16 x that dequantises the weight codes times their group scale to bf16 in registers and accumulates in f32 across K (cp.async ring, ldmatrix, mma.sync m16n8k16, 64 weight rows a block), K split over 4 block(s) of a cluster; agrees with the f64 reference of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_i8_dq_stream_r4",
        block_dim: 128,
        tile: (64, 64),
        // The stage ring is dynamic shared memory (`i8_dq_stream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_DQS_STAGES 3\n#define BRAIN_DQS_MAX_ROWS 64\n#define BRAIN_DQS_MIN_BLOCKS 4\n#define brain_matmul_i8_dq_stream brain_matmul_i8_dq_stream_r4\n", include_str!("../cu/matmul_i8_dq_stream.cu")),
    },
    CudaKernel {
        name: "matmul_i8_dq_stream_q2",
        // Dequantize-in-register weight-streaming candidate of the int8 linear for 65 to 128 rows of x (a decode step of
        // a large batch): the `matmul_i8_dq_stream_*` structure with 8 warps and 128 weight rows a block, room for 128 rows of
        // x in the stage ring and K split over a cluster of 2 block(s). One candidate of the prefill slot's set.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // `cp.async` and the bf16 MMA from 8.0; the cluster and its distributed shared memory from 9.0.
        min_cc: CLUSTER_MIN_CC,
        entry: "brain_matmul_i8_dq_stream_q2",
        what: "int8-weight matmul for 33 to 128 rows of bf16 x that dequantises the weight codes times their group scale to bf16 in registers and accumulates in f32 across K (cp.async ring, ldmatrix, mma.sync m16n8k16, 128 weight rows a block of 8 warps), K split over 2 block(s) of a cluster; agrees with the f64 reference of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_i8_dq_stream_q2",
        block_dim: 256,
        tile: (128, 128),
        // The stage ring is dynamic shared memory (`i8_dq_stream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_DQS_WARPS 8\n#define BRAIN_DQS_STAGES 3\n#define BRAIN_DQS_MAX_ROWS 128\n#define BRAIN_DQS_MIN_BLOCKS 1\n#define brain_matmul_i8_dq_stream brain_matmul_i8_dq_stream_q2\n", include_str!("../cu/matmul_i8_dq_stream.cu")),
    },
    CudaKernel {
        name: "matmul_i8_dq_stream_q4",
        // Dequantize-in-register weight-streaming candidate of the int8 linear for 65 to 128 rows of x (a decode step of
        // a large batch): the `matmul_i8_dq_stream_*` structure with 8 warps and 128 weight rows a block, room for 128 rows of
        // x in the stage ring and K split over a cluster of 4 block(s). One candidate of the prefill slot's set.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // `cp.async` and the bf16 MMA from 8.0; the cluster and its distributed shared memory from 9.0.
        min_cc: CLUSTER_MIN_CC,
        entry: "brain_matmul_i8_dq_stream_q4",
        what: "int8-weight matmul for 33 to 128 rows of bf16 x that dequantises the weight codes times their group scale to bf16 in registers and accumulates in f32 across K (cp.async ring, ldmatrix, mma.sync m16n8k16, 128 weight rows a block of 8 warps), K split over 4 block(s) of a cluster; agrees with the f64 reference of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_i8_dq_stream_q4",
        block_dim: 256,
        tile: (128, 128),
        // The stage ring is dynamic shared memory (`i8_dq_stream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_DQS_WARPS 8\n#define BRAIN_DQS_STAGES 3\n#define BRAIN_DQS_MAX_ROWS 128\n#define BRAIN_DQS_MIN_BLOCKS 1\n#define brain_matmul_i8_dq_stream brain_matmul_i8_dq_stream_q4\n", include_str!("../cu/matmul_i8_dq_stream.cu")),
    },
    CudaKernel {
        name: "matmul_i8_wgstream_n64_s2",
        // Weight-streaming candidate for 33 to 64 rows of x on Hopper warpgroup tensor cores: the weights are the
        // `wgmma` m64n64k32 A operand and the batch of x its B operand, a cp.async ring feeds both, and the
        // group-scale fold is two fused multiply-adds per output. 128 weight rows a block, K split over a cluster of
        // 2 block(s) (the cluster size is the launch's, see `gpu_core::native_upgrade`).
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // `wgmma` is arch-specific (`sm_90a`), so the launch also requires it (`ArchFeatures::Required`).
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_i8_wgstream_n64_s2",
        what: "packed-int8 matmul for 33 to 64 rows of x that streams weights through a cp.async ring into shared memory and runs them on Hopper warpgroup tensor cores (wgmma m64n64k32, 128 weight rows a block), K split over 2 block(s) of a cluster; agrees with matmul_i8_gemv_reg to f32 rounding",
        reported: "native:matmul_i8_wgstream_n64_s2",
        block_dim: 256,
        tile: (64, 128),
        // The stage ring is dynamic shared memory (`i8_wgstream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_WGS_N 64\n#define brain_matmul_i8_wgstream brain_matmul_i8_wgstream_n64_s2\n#define BRAIN_WGS_MIN_BLOCKS 2\n", include_str!("../cu/matmul_i8_wgstream.cu")),
    },
    CudaKernel {
        name: "matmul_i8_wgstream_n64_s4",
        // Weight-streaming candidate for 33 to 64 rows of x on Hopper warpgroup tensor cores: the weights are the
        // `wgmma` m64n64k32 A operand and the batch of x its B operand, a cp.async ring feeds both, and the
        // group-scale fold is two fused multiply-adds per output. 128 weight rows a block, K split over a cluster of
        // 4 block(s) (the cluster size is the launch's, see `gpu_core::native_upgrade`).
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // `wgmma` is arch-specific (`sm_90a`), so the launch also requires it (`ArchFeatures::Required`).
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_i8_wgstream_n64_s4",
        what: "packed-int8 matmul for 33 to 64 rows of x that streams weights through a cp.async ring into shared memory and runs them on Hopper warpgroup tensor cores (wgmma m64n64k32, 128 weight rows a block), K split over 4 block(s) of a cluster; agrees with matmul_i8_gemv_reg to f32 rounding",
        reported: "native:matmul_i8_wgstream_n64_s4",
        block_dim: 256,
        tile: (64, 128),
        // The stage ring is dynamic shared memory (`i8_wgstream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_WGS_N 64\n#define brain_matmul_i8_wgstream brain_matmul_i8_wgstream_n64_s4\n#define BRAIN_WGS_MIN_BLOCKS 2\n", include_str!("../cu/matmul_i8_wgstream.cu")),
    },
    CudaKernel {
        name: "matmul_i8_wgstream_n128_s2",
        // Weight-streaming candidate for 33 to 128 rows of x on Hopper warpgroup tensor cores: the weights are the
        // `wgmma` m64n128k32 A operand and the batch of x its B operand, a cp.async ring feeds both, and the
        // group-scale fold is two fused multiply-adds per output. 128 weight rows a block, K split over a cluster of
        // 2 block(s) (the cluster size is the launch's, see `gpu_core::native_upgrade`).
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // `wgmma` is arch-specific (`sm_90a`), so the launch also requires it (`ArchFeatures::Required`).
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_i8_wgstream_n128_s2",
        what: "packed-int8 matmul for 33 to 128 rows of x that streams weights through a cp.async ring into shared memory and runs them on Hopper warpgroup tensor cores (wgmma m64n128k32, 128 weight rows a block), K split over 2 block(s) of a cluster; agrees with matmul_i8_gemv_reg to f32 rounding",
        reported: "native:matmul_i8_wgstream_n128_s2",
        block_dim: 256,
        tile: (128, 128),
        // The stage ring is dynamic shared memory (`i8_wgstream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_WGS_N 128\n#define brain_matmul_i8_wgstream brain_matmul_i8_wgstream_n128_s2\n#define BRAIN_WGS_MIN_BLOCKS 1\n", include_str!("../cu/matmul_i8_wgstream.cu")),
    },
    CudaKernel {
        name: "matmul_i8_wgstream_n128_s4",
        // Weight-streaming candidate for 33 to 128 rows of x on Hopper warpgroup tensor cores: the weights are the
        // `wgmma` m64n128k32 A operand and the batch of x its B operand, a cp.async ring feeds both, and the
        // group-scale fold is two fused multiply-adds per output. 128 weight rows a block, K split over a cluster of
        // 4 block(s) (the cluster size is the launch's, see `gpu_core::native_upgrade`).
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        // `wgmma` is arch-specific (`sm_90a`), so the launch also requires it (`ArchFeatures::Required`).
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_i8_wgstream_n128_s4",
        what: "packed-int8 matmul for 33 to 128 rows of x that streams weights through a cp.async ring into shared memory and runs them on Hopper warpgroup tensor cores (wgmma m64n128k32, 128 weight rows a block), K split over 4 block(s) of a cluster; agrees with matmul_i8_gemv_reg to f32 rounding",
        reported: "native:matmul_i8_wgstream_n128_s4",
        block_dim: 256,
        tile: (128, 128),
        // The stage ring is dynamic shared memory (`i8_wgstream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_WGS_N 128\n#define brain_matmul_i8_wgstream brain_matmul_i8_wgstream_n128_s4\n#define BRAIN_WGS_MIN_BLOCKS 1\n", include_str!("../cu/matmul_i8_wgstream.cu")),
    },
    CudaKernel {
        name: "matmul_i8_gemv_multi",
        // Up to four matrices that read one activation, in one launch: a second
        // entry point of the single-matrix kernel's own file, which shares its
        // block function. The operator and tier are the single kernel's, and
        // it is a fused kernel asked for by name (`gpu_core::Fused`), never
        // resolved by `find`, whose answer for (MatMul, I8) stays the
        // single-matrix kernel.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_i8_gemv_multi",
        what: "up to four int8 projections of one activation in one launch (blocks of every matrix fill the card together); runs the single GEMV's own block function, bit-identical to separate launches",
        reported: "native:matmul_i8_gemv_multi",
        block_dim: 128,
        tile: (8, 16),
        shared_bytes: 0,
        programmatic: true,
        src: include_str!("../cu/matmul_i8_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_q4_gemv",
        op: Op::MatMul,
        weight: Dtype::Q4,
        by_name: false,
        source: ImplSource::Tuned,
        // Runs from the baseline: the `__dp4a` is gated behind `__CUDA_ARCH__ >= 610` in the
        // source, with a bit-identical integer body for the parts below it.
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_q4_gemv",
        what: "packed-int4 (W4A8) skinny-M GEMV (up to 8 rows of x per weight pass); 16 B weight loads, nibbles unpacked to dp4a operands, bit-identical to matmul_q4_gemv_reg",
        reported: "native:matmul_q4_gemv",
        block_dim: 256,
        // 8 rows of x by 16 weight rows per block.
        tile: (8, 16),
        // The double-buffered tile of x the batched rows read (`BrainQ4XTile`).
        shared_bytes: 2 * 8 * 64 * 16,
        programmatic: true,
        src: include_str!("../cu/matmul_q4_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_q4_gemv_multi",
        // Up to four q4 matrices that read one activation, in one launch: the
        // q4 twin of `matmul_i8_gemv_multi`, a second entry point of the
        // single-matrix kernel's file sharing its block function, asked for by
        // name (`gpu_core::Fused`).
        op: Op::MatMul,
        weight: Dtype::Q4,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_q4_gemv_multi",
        what: "up to four q4 projections of one activation in one launch; runs the single q4 GEMV's own block function, bit-identical to separate launches",
        reported: "native:matmul_q4_gemv_multi",
        block_dim: 256,
        tile: (8, 16),
        shared_bytes: 2 * 8 * 64 * 16,
        programmatic: true,
        src: include_str!("../cu/matmul_q4_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_kq4_gemv",
        op: Op::MatMul,
        weight: Dtype::Q4K,
        by_name: false,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_kq4_gemv",
        what: "affine K-quant (Q4_K) skinny-M GEMV (up to 8 rows of x per weight pass); one 32-element group per 8 B vector load, exact int32 group dot and activation sum, two roundings a group",
        reported: "native:matmul_kq4_gemv",
        block_dim: 256,
        // 8 rows of x by 16 weight rows per block.
        tile: (8, 16),
        // The double-buffered tile of x the batched rows read (`BrainKqXShared<8, 2>`).
        shared_bytes: 2 * 8 * 64 * 16,
        programmatic: true,
        src: include_str!("../cu/matmul_kq_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_kq8_gemv",
        op: Op::MatMul,
        weight: Dtype::Q8K,
        by_name: false,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_kq8_gemv",
        what: "affine K-quant (Q5_K) skinny-M GEMV (up to 8 rows of x per weight pass); one 32-element group per 16 B vector load, exact int32 group dot and activation sum, two roundings a group",
        reported: "native:matmul_kq8_gemv",
        block_dim: 256,
        // 8 rows of x by 16 weight rows per block.
        tile: (8, 16),
        // The double-buffered tile of x the batched rows read (`BrainKqXShared<8, 2>`).
        shared_bytes: 2 * 8 * 64 * 16,
        programmatic: true,
        src: include_str!("../cu/matmul_kq_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_kq4_gemv_wide",
        // The Q4_K GEMV's block with four weight rows a thread, for batched
        // decode; asked for by name by `gpu_core::native_upgrade`.
        op: Op::MatMul,
        weight: Dtype::Q4K,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_kq4_gemv_wide",
        what: "affine K-quant (Q4_K) GEMV for batched decode (9 to 32 rows of x): four weight rows a thread, so each staged activation vector and its sum serve four weight rows",
        reported: "native:matmul_kq4_gemv_wide",
        block_dim: 256,
        // 8 rows of x by 64 weight rows per block.
        tile: (8, 64),
        // The double-buffered 8-row tile of x (`BrainKqXShared<8, 1>`).
        shared_bytes: 2 * 8 * 32 * 16,
        programmatic: true,
        src: include_str!("../cu/matmul_kq_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_kq8_gemv_wide",
        // The Q5_K GEMV's block with four weight rows a thread, for batched
        // decode; asked for by name by `gpu_core::native_upgrade`.
        op: Op::MatMul,
        weight: Dtype::Q8K,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_kq8_gemv_wide",
        what: "affine K-quant (Q5_K) GEMV for batched decode (9 to 32 rows of x): four weight rows a thread, so each staged activation vector and its sum serve four weight rows",
        reported: "native:matmul_kq8_gemv_wide",
        block_dim: 256,
        // 8 rows of x by 64 weight rows per block.
        tile: (8, 64),
        // The double-buffered 8-row tile of x (`BrainKqXShared<8, 1>`).
        shared_bytes: 2 * 8 * 32 * 16,
        programmatic: true,
        src: include_str!("../cu/matmul_kq_gemv.cu"),
    },
    CudaKernel {
        name: "moe_kq4_grouped",
        // The K-quant GEMV's block over the slots of one expert, asked for by name by `gpu_core::native_upgrade` in
        // place of `moe_kq_grouped.wgsl` (Q4_K codes).
        op: Op::MoeExpertLinear,
        weight: Dtype::Q4K,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_moe_kq4_grouped",
        what: "sparse-MoE affine K-quant (Q4_K) GEMM over a fused expert bank, slots grouped by expert: the K-quant GEMV's block on one tile of up to 8 slots of an expert, its activation rows staged by the routing permutation",
        reported: "native:moe_kq4_grouped",
        block_dim: 256,
        // One tile of the router's tables (8 slots of one expert) by 64 weight rows per block, tile-major.
        tile: (1, 64),
        // The double-buffered 8-row tile of x (`BrainKqXShared<8, 1>`) and the tile's row maps.
        shared_bytes: 2 * 8 * 32 * 16 + 2 * 8 * 4,
        programmatic: false,
        src: include_str!("../cu/matmul_kq_gemv.cu"),
    },
    CudaKernel {
        name: "moe_kq4_gather",
        // The grouped form's tile code on one routed slot, asked for by name by `gpu_core::native_upgrade` in place of
        // `moe_kq_gemv_gather.wgsl` (Q4_K codes): a slot's output is the grouped product's bit for bit, so a sublayer
        // call computes the same function below and from the grouped crossover.
        op: Op::MoeExpertLinear,
        weight: Dtype::Q4K,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_moe_kq4_gather",
        what: "sparse-MoE affine K-quant (Q4_K) GEMV over a fused expert bank, one routed slot a block: the grouped product's tile code on a one-slot tile, so each slot's output equals the grouped product's bit for bit",
        reported: "native:moe_kq4_gather",
        block_dim: 256,
        // One slot by 16 weight rows per block, slot-major.
        tile: (1, 16),
        // The double-buffered one-row tile of x (`BrainKqXShared<1, 2>`).
        shared_bytes: 2 * 64 * 16,
        programmatic: false,
        src: include_str!("../cu/matmul_kq_gemv.cu"),
    },
    CudaKernel {
        name: "moe_kq8_gather",
        // `moe_kq4_gather` over Q5_K banks (8-bit code slots).
        op: Op::MoeExpertLinear,
        weight: Dtype::Q8K,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_moe_kq8_gather",
        what: "sparse-MoE affine K-quant (Q5_K) GEMV over a fused expert bank, one routed slot a block: the grouped product's tile code on a one-slot tile, so each slot's output equals the grouped product's bit for bit",
        reported: "native:moe_kq8_gather",
        block_dim: 256,
        tile: (1, 16),
        shared_bytes: 2 * 64 * 16,
        programmatic: false,
        src: include_str!("../cu/matmul_kq_gemv.cu"),
    },
    CudaKernel {
        name: "moe_kq8_grouped",
        // `moe_kq4_grouped` over Q5_K banks (8-bit code slots).
        op: Op::MoeExpertLinear,
        weight: Dtype::Q8K,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_moe_kq8_grouped",
        what: "sparse-MoE affine K-quant (Q5_K) GEMM over a fused expert bank, slots grouped by expert: the K-quant GEMV's block on one tile of up to 8 slots of an expert, its activation rows staged by the routing permutation",
        reported: "native:moe_kq8_grouped",
        block_dim: 256,
        tile: (1, 64),
        shared_bytes: 2 * 8 * 32 * 16 + 2 * 8 * 4,
        programmatic: false,
        src: include_str!("../cu/matmul_kq_gemv.cu"),
    },
    CudaKernel {
        name: "paged_sparse_attn",
        // The native form of `paged_sparse_attn.wgsl` for heads up to 256 wide, asked for by name by
        // `gpu_core::native_upgrade` in place of the reference (one thread per query row and head).
        op: Op::SparseAttention,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_paged_sparse_attn",
        what: "paged attention over a per-query list of selected key positions, heads up to 256 wide: a 128-thread block per (query row, head), 32-key tiles resolved through the block table once, warp-split dot products, online softmax over two channels a thread",
        reported: "native:paged_sparse_attn",
        block_dim: 128,
        // One (query row, head) per block.
        tile: (1, 1),
        // The query row, a tile's scores and its resolved slots.
        shared_bytes: 256 * 4 + 32 * 4 + 32 * 8,
        programmatic: false,
        src: include_str!("../cu/paged_sparse_attn.cu"),
    },
    CudaKernel {
        name: "matmul_f32_gemv",
        // The native twin of `matmul_gemv_reg.wgsl` for one row of x, redirected to BY NAME by
        // `gpu_core::native_upgrade`; the (MatMul, F32) answer stays `matmul_f32_tiled`.
        op: Op::MatMul,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_f32_gemv",
        what: "fp32 GEMV for one row of x; 16 B weight loads, every load of a stage issued before any is consumed, bit-identical to matmul_gemv_reg",
        reported: "native:matmul_f32_gemv",
        block_dim: 256,
        // One row of x by 16 weight rows per block.
        tile: (1, 16),
        shared_bytes: 0,
        programmatic: true,
        src: include_str!("../cu/matmul_f32_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_f32_gemv_rows",
        // The same source's batched entry: two rows of x and more, the rows of x shared per block.
        op: Op::MatMul,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_f32_gemv_rows",
        what: "fp32 skinny-M GEMV for 2..32 rows of x; the rows of x staged once per block in shared memory for its 16 weight rows, bit-identical to matmul_gemv_reg",
        reported: "native:matmul_f32_gemv_rows",
        block_dim: 256,
        // F32_GEMV_TILE_ROWS rows of x by 16 weight rows per block.
        tile: (F32_GEMV_TILE_ROWS, 16),
        // The double-buffered tile of x (`BrainF32gXTile`).
        shared_bytes: 2 * F32_GEMV_TILE_ROWS * 64 * 16,
        programmatic: true,
        src: include_str!("../cu/matmul_f32_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_f32_skinny",
        // Chosen by `CudaProvider` BY NAME for a few rows against a short weight, where the (MatMul, F32) answer
        // `matmul_f32_tiled` would launch a handful of blocks.
        op: Op::MatMul,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_f32_skinny",
        what: "fp32 out = x @ W^T for a few rows; 32 x 8 output tile per block, the contraction split over 8 warps, fixed-order fold",
        reported: "native:matmul_f32_skinny",
        block_dim: 256,
        tile: (32, 8),
        // 8 warps x 32 k x (32 + 1 pad) floats of x, and 8 warps x 32 k x 8 floats of W.
        shared_bytes: 8 * 32 * (32 + 1) * 4 + 8 * 32 * 8 * 4,
        programmatic: false,
        src: include_str!("../cu/matmul_f32_skinny.cu"),
    },
    CudaKernel {
        name: "matmul_f32_reg",
        // The native twin of `matmul_reg3.wgsl`, redirected to BY NAME by
        // `gpu_core::native_upgrade`; the (MatMul, F32) operator answer stays
        // the provider's `matmul_f32_tiled`.
        op: Op::MatMul,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_f32_reg",
        what: "fp32 out = x @ W^T; 128x128 tile, 8x8 per thread, product and sum each rounded in ascending k, bit-identical to matmul_reg3",
        reported: "native:matmul_f32_reg",
        block_dim: 256,
        // 128 rows of x by 128 weight rows per block, row-tile-major.
        tile: (128, 128),
        // Double-buffered k-major tiles of 16 k x (128 + 4 pad) floats per operand.
        shared_bytes: 2 * 2 * 16 * (128 + 4) * 4,
        programmatic: false,
        src: include_str!("../cu/matmul_f32_reg.cu"),
    },
    CudaKernel {
        name: "matmul_f32_dx_reg",
        // The native twin of `matmul_dx_reg.wgsl` (the input gradient of
        // `matmul_reg3`), a second entry of the same file; redirected to by
        // name by `gpu_core::native_upgrade`.
        op: Op::MatMul,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_f32_dx_reg",
        what: "fp32 dX = dY @ W (optionally accumulated); 128x128 tile, 8x8 per thread, product and sum each rounded in ascending n, bit-identical to matmul_dx_reg",
        reported: "native:matmul_f32_dx_reg",
        block_dim: 256,
        // 128 rows of dY by 128 columns of W per block, row-tile-major.
        tile: (128, 128),
        shared_bytes: 2 * 2 * 16 * (128 + 4) * 4,
        programmatic: false,
        src: include_str!("../cu/matmul_f32_reg.cu"),
    },
    CudaKernel {
        name: "matmul_f32_dw_reg",
        // The native twin of `matmul_dw_reg.wgsl` (an accumulating weight
        // gradient), a third entry of the same file.
        op: Op::MatMul,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_f32_dw_reg",
        what: "fp32 dW += A^T @ B; 128x128 tile, 8x8 per thread, product and sum each rounded in ascending m, bit-identical to matmul_dw_reg",
        reported: "native:matmul_f32_dw_reg",
        block_dim: 256,
        // 128 columns of A by 128 columns of B per block, row-tile-major.
        tile: (128, 128),
        shared_bytes: 2 * 2 * 16 * (128 + 4) * 4,
        programmatic: false,
        src: include_str!("../cu/matmul_f32_reg.cu"),
    },
    CudaKernel {
        name: "matmul_f32_fma",
        // Asked for by name (`gpu_core::Fused`) by a trainer, whose contract is
        // agreement with its host reference rather than bits of a WGSL twin.
        op: Op::MatMul,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_f32_fma",
        what: "fp32 out = x @ W^T with one fused multiply-add per term (training; matmul_f32_reg's tile and contract)",
        reported: "native:matmul_f32_fma",
        block_dim: 256,
        tile: (128, 128),
        shared_bytes: 2 * 2 * 16 * (128 + 4) * 4,
        programmatic: false,
        src: include_str!("../cu/matmul_f32_reg.cu"),
    },
    CudaKernel {
        name: "matmul_f32_dx_fma",
        // Asked for by name (`gpu_core::Fused`) by a trainer, whose contract is
        // agreement with its host reference rather than bits of a WGSL twin.
        op: Op::MatMul,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_f32_dx_fma",
        what: "fp32 dX = dY @ W (optionally accumulated) with fused multiply-adds (training; matmul_f32_dx_reg's tile and contract)",
        reported: "native:matmul_f32_dx_fma",
        block_dim: 256,
        tile: (128, 128),
        shared_bytes: 2 * 2 * 16 * (128 + 4) * 4,
        programmatic: false,
        src: include_str!("../cu/matmul_f32_reg.cu"),
    },
    CudaKernel {
        name: "matmul_f32_dw_fma",
        // Asked for by name (`gpu_core::Fused`) by a trainer, whose contract is
        // agreement with its host reference rather than bits of a WGSL twin.
        op: Op::MatMul,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_f32_dw_fma",
        what: "fp32 dW += A^T @ B with fused multiply-adds (training; matmul_f32_dw_reg's tile and contract)",
        reported: "native:matmul_f32_dw_fma",
        block_dim: 256,
        tile: (128, 128),
        shared_bytes: 2 * 2 * 16 * (128 + 4) * 4,
        programmatic: false,
        src: include_str!("../cu/matmul_f32_reg.cu"),
    },
    CudaKernel {
        name: "matmul_f32_split",
        // Redirected to by name from the WGSL training GEMMs under `gpu_core::Fp32Gemm::Fma`
        // (`gpu_core::native_upgrade`) when the 128 x 128 tile cannot fill the card.
        op: Op::MatMul,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_f32_split",
        what: "fp32 out = x @ W^T with fused multiply-adds (training); 32 x 16 output tile (4 x 4 per lane), the contraction split over 8 warps, fixed-order fold",
        reported: "native:matmul_f32_split",
        block_dim: 256,
        tile: (32, 16),
        shared_bytes: 8 * 16 * ((32 + 4) + (16 + 4)) * 4,
        programmatic: false,
        src: include_str!("../cu/matmul_f32_split.cu"),
    },
    CudaKernel {
        name: "matmul_f32_dx_split",
        // Redirected to by name from the WGSL training GEMMs under `gpu_core::Fp32Gemm::Fma`
        // (`gpu_core::native_upgrade`) when the 128 x 128 tile cannot fill the card.
        op: Op::MatMul,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_f32_dx_split",
        what: "fp32 dX (+)= dY @ W with fused multiply-adds (training); 32 x 16 output tile (4 x 4 per lane), the contraction split over 8 warps, fixed-order fold",
        reported: "native:matmul_f32_dx_split",
        block_dim: 256,
        tile: (32, 16),
        shared_bytes: 8 * 16 * ((32 + 4) + (16 + 4)) * 4,
        programmatic: false,
        src: include_str!("../cu/matmul_f32_split.cu"),
    },
    CudaKernel {
        name: "matmul_f32_dw_split",
        // Redirected to by name from the WGSL training GEMMs under `gpu_core::Fp32Gemm::Fma`
        // (`gpu_core::native_upgrade`) when the 128 x 128 tile cannot fill the card.
        op: Op::MatMul,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_f32_dw_split",
        what: "fp32 dW += dY^T @ X with fused multiply-adds (training); 32 x 16 output tile (4 x 4 per lane), the contraction split over 8 warps, fixed-order fold",
        reported: "native:matmul_f32_dw_split",
        block_dim: 256,
        tile: (32, 16),
        shared_bytes: 8 * 16 * ((32 + 4) + (16 + 4)) * 4,
        programmatic: false,
        src: include_str!("../cu/matmul_f32_split.cu"),
    },
    CudaKernel {
        name: "matmul_f32_split_s",
        // Redirected to by name from the WGSL training GEMMs under `gpu_core::Fp32Gemm::Fma`
        // (`gpu_core::native_upgrade`) when the 128 x 128 tile cannot fill the card.
        op: Op::MatMul,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_f32_split_s",
        what: "fp32 out = x @ W^T with fused multiply-adds (training); 8 x 4 output tile (one output per lane), the contraction split over 8 warps, fixed-order fold",
        reported: "native:matmul_f32_split_s",
        block_dim: 256,
        tile: (8, 4),
        shared_bytes: 8 * 16 * ((8 + 1) + (4 + 1)) * 4,
        programmatic: false,
        src: include_str!("../cu/matmul_f32_split.cu"),
    },
    CudaKernel {
        name: "matmul_f32_dx_split_s",
        // Redirected to by name from the WGSL training GEMMs under `gpu_core::Fp32Gemm::Fma`
        // (`gpu_core::native_upgrade`) when the 128 x 128 tile cannot fill the card.
        op: Op::MatMul,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_f32_dx_split_s",
        what: "fp32 dX (+)= dY @ W with fused multiply-adds (training); 8 x 4 output tile (one output per lane), the contraction split over 8 warps, fixed-order fold",
        reported: "native:matmul_f32_dx_split_s",
        block_dim: 256,
        tile: (8, 4),
        shared_bytes: 8 * 16 * ((8 + 1) + (4 + 1)) * 4,
        programmatic: false,
        src: include_str!("../cu/matmul_f32_split.cu"),
    },
    CudaKernel {
        name: "matmul_f32_dw_split_s",
        // Redirected to by name from the WGSL training GEMMs under `gpu_core::Fp32Gemm::Fma`
        // (`gpu_core::native_upgrade`) when the 128 x 128 tile cannot fill the card.
        op: Op::MatMul,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_f32_dw_split_s",
        what: "fp32 dW += dY^T @ X with fused multiply-adds (training); 8 x 4 output tile (one output per lane), the contraction split over 8 warps, fixed-order fold",
        reported: "native:matmul_f32_dw_split_s",
        block_dim: 256,
        tile: (8, 4),
        shared_bytes: 8 * 16 * ((8 + 1) + (4 + 1)) * 4,
        programmatic: false,
        src: include_str!("../cu/matmul_f32_split.cu"),
    },
    CudaKernel {
        name: "flash_bidir_f32",
        // Redirected to by name from the WGSL `flash_attn_bidir_reg2`
        // (`gpu_core::native_upgrade`) at head_dim 128.
        op: Op::FlashAttention,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_flash_bidir_f32",
        what: "bidirectional flash attention at head_dim 128, fp32: 64 query rows per 128-thread block with q resident in shared memory, 32-key k/v tiles, 4x4 score and 4x16 output register blocks, probabilities moved by shuffle",
        reported: "native:flash_bidir_f32",
        block_dim: 128,
        // 64 query rows of one (sample, head) per block, all 128 channels.
        tile: (64, 128),
        // q: 64 x 128 floats; one k/v tile: 32 x 128 floats.
        shared_bytes: (64 * 128 + 32 * 128) * 4,
        programmatic: false,
        src: include_str!("../cu/flash_attn_f32.cu"),
    },
    CudaKernel {
        name: "flash_vsa_f32",
        // Redirected to by name from the WGSL `flash_attn_vsa` (`gpu_core::native_upgrade`) at head_dim 128.
        op: Op::FlashAttention,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_flash_vsa_f32",
        what: "video sparse attention at head_dim 128, fp32: flash_bidir_f32's block over one 64-slot query tile, rows gathered through the slot map, the key tiles its mask row keeps streamed 32 keys at a time",
        reported: "native:flash_vsa_f32",
        block_dim: 128,
        // One 64-slot query tile of one head per block, all 128 channels.
        tile: (64, 128),
        shared_bytes: (64 * 128 + 32 * 128) * 4,
        programmatic: false,
        src: include_str!("../cu/flash_attn_f32.cu"),
    },
    CudaKernel {
        name: "flash_bidir_f16_hd64",
        // Redirected to by name from the WGSL `flash_attn_bidir_reg2` (`gpu_core::native_upgrade`) at head_dim 64.
        op: Op::FlashAttention,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_flash_bidir_f16_hd64",
        what: "bidirectional flash attention at head_dim 64 on fp16 tensor cores (fp32 inputs, outputs and accumulators): 64 query rows per 128-thread block, one warp per 16 rows over the whole head, 64-key tiles",
        reported: "native:flash_bidir_f16_hd64",
        block_dim: 128,
        tile: (64, 64),
        // K and V tiles of 64 keys x (64 + 8 pad) fp16.
        shared_bytes: 2 * 64 * (64 + 8) * 2,
        programmatic: false,
        src: include_str!("../cu/flash_attn_f16_hd64.cu"),
    },
    CudaKernel {
        name: "flash_cross_relpos_f16_hd64",
        // Redirected to by name from the WGSL `flash_attn_cross_relpos` (`gpu_core::native_upgrade`) at head_dim 64.
        op: Op::FlashAttention,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_flash_cross_relpos_f16_hd64",
        what: "flash attention with SAM's decomposed relative-position bias at head_dim 64 on fp16 tensor cores: flash_bidir_f16_hd64's tiling with rel_h[i][j / kw] + rel_w[i][j % kw] added to each score, spans as the batch axis",
        reported: "native:flash_cross_relpos_f16_hd64",
        block_dim: 128,
        tile: (64, 64),
        shared_bytes: 2 * 64 * (64 + 8) * 2,
        programmatic: false,
        src: include_str!("../cu/flash_attn_f16_hd64.cu"),
    },
    CudaKernel {
        name: "flash_gqa_kmask_f32",
        // Asked for by name (`gpu_core::Fused::FlashGqaKmask`) by a padded
        // encoder in place of its scores -> softmax -> apply chain.
        op: Op::FlashAttention,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_flash_gqa_kmask_f32",
        what: "causal grouped-query flash attention with an additive per-key mask at head_dim 128, fp32: flash_bidir_f32's tiling, key tiles past the causal bound and the last live key never visited",
        reported: "native:flash_gqa_kmask_f32",
        block_dim: 128,
        tile: (64, 128),
        shared_bytes: (64 * 128 + 32 * 128) * 4,
        programmatic: false,
        src: include_str!("../cu/flash_attn_f32.cu"),
    },
    CudaKernel {
        name: "softmax_rows_f32_k8",
        // Redirected to by name from the WGSL `softmax_rows` for rows of at
        // most 512 columns (`gpu_core::native_upgrade`, smallest bucket first).
        op: Op::Softmax,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_softmax_rows_k8",
        what: "row softmax, 64 lanes a row holding up to 8 values each in registers: the row read once and written once, bit-identical to softmax_rows",
        reported: "native:softmax_rows_f32_k8",
        block_dim: 256,
        // Four rows per block.
        tile: (4, 512),
        shared_bytes: 4 * 64 * 4,
        programmatic: false,
        src: include_str!("../cu/softmax_rows_f32.cu"),
    },
    CudaKernel {
        name: "softmax_rows_f32_k16",
        // Redirected to by name from the WGSL `softmax_rows` for rows of at
        // most 1024 columns (`gpu_core::native_upgrade`, smallest bucket first).
        op: Op::Softmax,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_softmax_rows_k16",
        what: "row softmax, 64 lanes a row holding up to 16 values each in registers: the row read once and written once, bit-identical to softmax_rows",
        reported: "native:softmax_rows_f32_k16",
        block_dim: 256,
        // Four rows per block.
        tile: (4, 1024),
        shared_bytes: 4 * 64 * 4,
        programmatic: false,
        src: include_str!("../cu/softmax_rows_f32.cu"),
    },
    CudaKernel {
        name: "softmax_rows_f32_k32",
        // Redirected to by name from the WGSL `softmax_rows` for rows of at
        // most 2048 columns (`gpu_core::native_upgrade`, smallest bucket first).
        op: Op::Softmax,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_softmax_rows_k32",
        what: "row softmax, 64 lanes a row holding up to 32 values each in registers: the row read once and written once, bit-identical to softmax_rows",
        reported: "native:softmax_rows_f32_k32",
        block_dim: 256,
        // Four rows per block.
        tile: (4, 2048),
        shared_bytes: 4 * 64 * 4,
        programmatic: false,
        src: include_str!("../cu/softmax_rows_f32.cu"),
    },
    CudaKernel {
        name: "softmax_rows_f32_k64",
        // Redirected to by name from the WGSL `softmax_rows` for rows of at
        // most 4096 columns (`gpu_core::native_upgrade`, smallest bucket first).
        op: Op::Softmax,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_softmax_rows_k64",
        what: "row softmax, 64 lanes a row holding up to 64 values each in registers: the row read once and written once, bit-identical to softmax_rows",
        reported: "native:softmax_rows_f32_k64",
        block_dim: 256,
        // Four rows per block.
        tile: (4, 4096),
        shared_bytes: 4 * 64 * 4,
        programmatic: false,
        src: include_str!("../cu/softmax_rows_f32.cu"),
    },
    CudaKernel {
        name: "softmax_rows_dx",
        // Asked for by name (`gpu_core::Fused::SoftmaxRowsDx`) by a trainer:
        // `softmax_k_dx`'s result over contiguous rows with a reordered
        // reduction, so never a redirect of that kernel.
        op: Op::Softmax,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_softmax_rows_dx",
        what: "softmax Jacobian dx = y * (dy - sum(dy * y)) over contiguous rows, one warp per row, coalesced 16-byte loads and a shuffle reduction",
        reported: "native:softmax_rows_dx",
        block_dim: 256,
        // Eight rows (one per warp) per block.
        tile: (8, 1),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/softmax_rows_dx.cu"),
    },
    CudaKernel {
        name: "roof_dp4a",
        // The int8 roof probe `gpu_core::roof` runs where the backend compiles
        // native kernels; not a model operator, so asked for by name.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: DP4A_MIN_CC,
        entry: "brain_roof_dp4a",
        what: "peak packed-int8 dot rate: eight loop-carried __dp4a chains per thread, the int8 roof probe",
        reported: "native:roof_dp4a",
        block_dim: 256,
        tile: (1, 256),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/roof_dp4a.cu"),
    },
    CudaKernel {
        name: "matmul_i8w_dx",
        // A training kernel with no WGSL twin, asked for by name
        // (`gpu_core::Fused::I8wDx`): the input gradient of a linear whose
        // frozen base is resident as packed int8. A fourth entry of the fp32
        // GEMM file, sharing its block function.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_i8w_dx",
        what: "fp32 dX = dY @ deq(W) for a packed int8 group-32 weight dequantised while staged, fused multiply-adds; 128x128 tile, 8x8 per thread",
        reported: "native:matmul_i8w_dx",
        block_dim: 256,
        tile: (128, 128),
        shared_bytes: 2 * 2 * 16 * (128 + 4) * 4,
        programmatic: false,
        src: include_str!("../cu/matmul_f32_reg.cu"),
    },
    CudaKernel {
        name: "matmul_i8_dp4a",
        // The native twin of `matmul_i8_dyn.wgsl`, redirected to BY NAME by
        // `gpu_core::native_upgrade` for every dispatch of that kernel. The
        // (MatMul, I8) operator answer stays the decode GEMV, which `find`
        // must keep returning for the GEMV's own row.
        op: Op::MatMul,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_i8_dp4a",
        what: "packed-int8 GEMM (dp4a), group-32 activation and weight scales folded per group in ascending order; 128x128 tile, 8x8 per thread, bit-identical to matmul_i8_dyn",
        reported: "native:matmul_i8_dp4a",
        block_dim: 256,
        // 128 rows of x by 128 weight rows per block, row-tile-major.
        tile: (128, 128),
        // Double-buffered k-major tiles of 16 words x (128 + 4 pad) for each
        // operand, and the chunk's two groups of 128 weight scales.
        shared_bytes: 2 * 2 * 16 * (128 + 4) * 4 + 2 * 2 * 128 * 4,
        programmatic: false,
        src: include_str!("../cu/matmul_i8_dp4a.cu"),
    },
    CudaKernel {
        name: "matmul_kq4_dp4a",
        // The int8 GEMM's block over affine K-quant (Q4_K) codes, asked for by
        // name by `gpu_core::native_upgrade` in place of `matmul_kq_dyn`.
        op: Op::MatMul,
        weight: Dtype::Q4K,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_kq4_dp4a",
        what: "affine K-quant (Q4_K) GEMM: the int8 GEMM's 128x128 dp4a block with codes unpacked while staging, exact group sums of the staged activations, ds*A - dm*S folded per group with two fmas",
        reported: "native:matmul_kq4_dp4a",
        block_dim: 256,
        tile: (128, 128),
        // The int8 tiles plus each column's group mins and each row's group sums.
        shared_bytes: 2 * 2 * 16 * (128 + 4) * 4 + 3 * 2 * 2 * 128 * 4,
        programmatic: false,
        src: include_str!("../cu/matmul_i8_dp4a.cu"),
    },
    CudaKernel {
        name: "matmul_kq8_dp4a",
        // The int8 GEMM's block over affine K-quant (Q5_K) codes, asked for by
        // name by `gpu_core::native_upgrade` in place of `matmul_kq_dyn`.
        op: Op::MatMul,
        weight: Dtype::Q8K,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_kq8_dp4a",
        what: "affine K-quant (Q5_K) GEMM: the int8 GEMM's 128x128 dp4a block with codes unpacked while staging, exact group sums of the staged activations, ds*A - dm*S folded per group with two fmas",
        reported: "native:matmul_kq8_dp4a",
        block_dim: 256,
        tile: (128, 128),
        // The int8 tiles plus each column's group mins and each row's group sums.
        shared_bytes: 2 * 2 * 16 * (128 + 4) * 4 + 3 * 2 * 2 * 128 * 4,
        programmatic: false,
        src: include_str!("../cu/matmul_i8_dp4a.cu"),
    },
    CudaKernel {
        name: "matmul_grouped_bf16_nt",
        // Candidate of `matmul_reg3_grouped.wgsl`'s tensor-core slot (`gpu_core::native_upgrade`, `#tc` slots), chosen
        // by the tuner against the WGSL reference. The bf16 `mma.sync` and `cvt.rn.bf16x2.f32` need 8.0.
        op: Op::MoeExpertLinear,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_grouped_bf16_nt",
        what: "grouped expert GEMM out = x @ W[e]^T over every expert's compacted 128-row tiles on warp-level tensor cores (mma.sync m16n8k16, bf16 operands rounded from fp32 as staged, fp32 accumulation, 128x128 tile, 32-deep k-tiles); agrees with the f64 product to the bf16 resolution of its inputs",
        reported: "native:matmul_grouped_bf16_nt",
        block_dim: 256,
        tile: (GROUPED_MMA_TILE, GROUPED_MMA_TILE),
        // Two buffers of a 128 x 32 bf16 tile per operand.
        shared_bytes: 2 * 2 * GROUPED_MMA_TILE * 32 * 2,
        programmatic: false,
        src: concat!("#define BRAIN_GG_VARIANT 0\n#define BRAIN_GG_ENTRY brain_matmul_grouped_bf16_nt\n", include_str!("../cu/matmul_grouped_bf16_mma.cu")),
    },
    CudaKernel {
        name: "matmul_grouped_bf16_nn",
        // Candidate of `matmul_grouped_nn.wgsl`'s tensor-core slot: the input gradient through the untransposed bank.
        op: Op::MoeExpertLinear,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_grouped_bf16_nn",
        what: "grouped expert input-gradient GEMM out (+)= dy @ W[e] over every expert's compacted 128-row tiles on warp-level tensor cores (mma.sync m16n8k16, the bank read through ldmatrix.trans, bf16 operands rounded from fp32 as staged, fp32 accumulation); agrees with the f64 product to the bf16 resolution of its inputs",
        reported: "native:matmul_grouped_bf16_nn",
        block_dim: 256,
        tile: (GROUPED_MMA_TILE, GROUPED_MMA_TILE),
        shared_bytes: 2 * 2 * GROUPED_MMA_TILE * 32 * 2,
        programmatic: false,
        src: concat!("#define BRAIN_GG_VARIANT 1\n#define BRAIN_GG_ENTRY brain_matmul_grouped_bf16_nn\n", include_str!("../cu/matmul_grouped_bf16_mma.cu")),
    },
    CudaKernel {
        name: "matmul_grouped_bf16_dw",
        // Candidate of `matmul_grouped_dw.wgsl`'s tensor-core slot: each expert's weight gradient over its own rows.
        op: Op::MoeExpertLinear,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_grouped_bf16_dw",
        what: "grouped expert weight-gradient GEMM dW[e] += dy[rows of e]^T x[rows of e] on warp-level tensor cores (mma.sync m16n8k16, both operands through ldmatrix.trans, bf16 operands rounded from fp32 as staged, fp32 accumulation, 128x128 output tile per expert); agrees with the f64 product to the bf16 resolution of its inputs",
        reported: "native:matmul_grouped_bf16_dw",
        block_dim: 256,
        tile: (GROUPED_MMA_TILE, GROUPED_MMA_TILE),
        shared_bytes: 2 * 2 * GROUPED_MMA_TILE * 32 * 2,
        programmatic: false,
        src: concat!("#define BRAIN_GG_VARIANT 2\n#define BRAIN_GG_ENTRY brain_matmul_grouped_bf16_dw\n", include_str!("../cu/matmul_grouped_bf16_mma.cu")),
    },
    CudaKernel {
        name: "matmul_grouped_bf16_nt_o2",
        // `matmul_grouped_bf16_nt` built for two blocks an SM (registers capped at 128 a thread): sixteen warps in two
        // independent barrier phases, so one block's loads can overlap the other's tensor-core work. The tuner measures both.
        op: Op::MoeExpertLinear,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_grouped_bf16_nt_o2",
        what: "grouped expert forward GEMM on warp-level tensor cores (bf16 operands, fp32 accumulation), matmul_grouped_bf16_nt built for two blocks an SM",
        reported: "native:matmul_grouped_bf16_nt_o2",
        block_dim: 256,
        tile: (GROUPED_MMA_TILE, GROUPED_MMA_TILE),
        shared_bytes: 2 * 2 * GROUPED_MMA_TILE * 32 * 2,
        programmatic: false,
        src: concat!("#define BRAIN_GG_VARIANT 0\n#define BRAIN_GG_MIN_BLOCKS 2\n#define BRAIN_GG_ENTRY brain_matmul_grouped_bf16_nt_o2\n", include_str!("../cu/matmul_grouped_bf16_mma.cu")),
    },
    CudaKernel {
        name: "matmul_grouped_bf16_nn_o2",
        // `matmul_grouped_bf16_nn` built for two blocks an SM (registers capped at 128 a thread): sixteen warps in two
        // independent barrier phases, so one block's loads can overlap the other's tensor-core work. The tuner measures both.
        op: Op::MoeExpertLinear,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_grouped_bf16_nn_o2",
        what: "grouped expert input-gradient GEMM on warp-level tensor cores (bf16 operands, fp32 accumulation), matmul_grouped_bf16_nn built for two blocks an SM",
        reported: "native:matmul_grouped_bf16_nn_o2",
        block_dim: 256,
        tile: (GROUPED_MMA_TILE, GROUPED_MMA_TILE),
        shared_bytes: 2 * 2 * GROUPED_MMA_TILE * 32 * 2,
        programmatic: false,
        src: concat!("#define BRAIN_GG_VARIANT 1\n#define BRAIN_GG_MIN_BLOCKS 2\n#define BRAIN_GG_ENTRY brain_matmul_grouped_bf16_nn_o2\n", include_str!("../cu/matmul_grouped_bf16_mma.cu")),
    },
    CudaKernel {
        name: "matmul_grouped_bf16_dw_o2",
        // `matmul_grouped_bf16_dw` built for two blocks an SM (registers capped at 128 a thread): sixteen warps in two
        // independent barrier phases, so one block's loads can overlap the other's tensor-core work. The tuner measures both.
        op: Op::MoeExpertLinear,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_grouped_bf16_dw_o2",
        what: "grouped expert weight-gradient GEMM on warp-level tensor cores (bf16 operands, fp32 accumulation), matmul_grouped_bf16_dw built for two blocks an SM",
        reported: "native:matmul_grouped_bf16_dw_o2",
        block_dim: 256,
        tile: (GROUPED_MMA_TILE, GROUPED_MMA_TILE),
        shared_bytes: 2 * 2 * GROUPED_MMA_TILE * 32 * 2,
        programmatic: false,
        src: concat!("#define BRAIN_GG_VARIANT 2\n#define BRAIN_GG_MIN_BLOCKS 2\n#define BRAIN_GG_ENTRY brain_matmul_grouped_bf16_dw_o2\n", include_str!("../cu/matmul_grouped_bf16_mma.cu")),
    },
    CudaKernel {
        name: "matmul_grouped_dq_fp4_nt_x128",
        // Candidate of the grouped stored-bank forward (`gpu_core::GROUPED_DQ_SLOTS[0]`): 128 rows of x a block. The ring is dynamic
        // shared memory (grouped_dq_shared_bytes(0, 0, 128, 3)), stated by the slot's row.
        op: Op::MoeExpertLinear,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_grouped_dq_fp4_nt_x128",
        what: "grouped expert GEMM out = x @ W[e]^T over a bank held as MXFP4 (E2M1 codes, an E8M0 scale per 32) on warp-level tensor cores (mma.sync m16n8k16, bf16 rows of x, the weight codes decoded times their scale in registers after ldmatrix, fp32 accumulation): 128 weight rows by 128 rows of x a block, 3 cp.async stages, built for 2 blocks an SM; agrees with the f64 product of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_grouped_dq_fp4_nt_x128",
        block_dim: 128,
        tile: (128, GROUPED_MMA_TILE),
        shared_bytes: 0,
        programmatic: false,
        src: concat!("#define BRAIN_GQ_FMT 0\n#define BRAIN_GQ_DIR 0\n#define BRAIN_GQ_WW 2\n#define BRAIN_GQ_WX 2\n#define BRAIN_GQ_NT 8\n#define BRAIN_GQ_STAGES 3\n#define BRAIN_GQ_MIN_BLOCKS 2\n#define BRAIN_GQ_ENTRY brain_matmul_grouped_dq_fp4_nt_x128\n", include_str!("../cu/matmul_grouped_dq_mma.cu")),
    },
    CudaKernel {
        name: "matmul_grouped_dq_fp4_nt_x64",
        // Candidate of the grouped stored-bank forward (`gpu_core::GROUPED_DQ_SLOTS[0]`): 64 rows of x a block. The ring is dynamic
        // shared memory (grouped_dq_shared_bytes(0, 0, 64, 4)), stated by the slot's row.
        op: Op::MoeExpertLinear,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_grouped_dq_fp4_nt_x64",
        what: "grouped expert GEMM out = x @ W[e]^T over a bank held as MXFP4 (E2M1 codes, an E8M0 scale per 32) on warp-level tensor cores (mma.sync m16n8k16, bf16 rows of x, the weight codes decoded times their scale in registers after ldmatrix, fp32 accumulation): 128 weight rows by 64 rows of x a block, 4 cp.async stages, built for 2 blocks an SM; agrees with the f64 product of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_grouped_dq_fp4_nt_x64",
        block_dim: 128,
        tile: (64, GROUPED_MMA_TILE),
        shared_bytes: 0,
        programmatic: false,
        src: concat!("#define BRAIN_GQ_FMT 0\n#define BRAIN_GQ_DIR 0\n#define BRAIN_GQ_WW 2\n#define BRAIN_GQ_WX 2\n#define BRAIN_GQ_NT 4\n#define BRAIN_GQ_STAGES 4\n#define BRAIN_GQ_MIN_BLOCKS 2\n#define BRAIN_GQ_ENTRY brain_matmul_grouped_dq_fp4_nt_x64\n", include_str!("../cu/matmul_grouped_dq_mma.cu")),
    },
    CudaKernel {
        name: "matmul_grouped_dq_fp4_nt_x32",
        // Candidate of the grouped stored-bank forward (`gpu_core::GROUPED_DQ_SLOTS[0]`): 32 rows of x a block. The ring is dynamic
        // shared memory (grouped_dq_shared_bytes(0, 0, 32, 4)), stated by the slot's row.
        op: Op::MoeExpertLinear,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_grouped_dq_fp4_nt_x32",
        what: "grouped expert GEMM out = x @ W[e]^T over a bank held as MXFP4 (E2M1 codes, an E8M0 scale per 32) on warp-level tensor cores (mma.sync m16n8k16, bf16 rows of x, the weight codes decoded times their scale in registers after ldmatrix, fp32 accumulation): 128 weight rows by 32 rows of x a block, 4 cp.async stages, built for 3 blocks an SM; agrees with the f64 product of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_grouped_dq_fp4_nt_x32",
        block_dim: 128,
        tile: (32, GROUPED_MMA_TILE),
        shared_bytes: 0,
        programmatic: false,
        src: concat!("#define BRAIN_GQ_FMT 0\n#define BRAIN_GQ_DIR 0\n#define BRAIN_GQ_WW 4\n#define BRAIN_GQ_WX 1\n#define BRAIN_GQ_NT 4\n#define BRAIN_GQ_STAGES 4\n#define BRAIN_GQ_MIN_BLOCKS 3\n#define BRAIN_GQ_ENTRY brain_matmul_grouped_dq_fp4_nt_x32\n", include_str!("../cu/matmul_grouped_dq_mma.cu")),
    },
    CudaKernel {
        name: "matmul_grouped_dq_fp4_nt_x16",
        // Candidate of the grouped stored-bank forward (`gpu_core::GROUPED_DQ_SLOTS[0]`): 16 rows of x a block. The ring is dynamic
        // shared memory (grouped_dq_shared_bytes(0, 0, 16, 6)), stated by the slot's row.
        op: Op::MoeExpertLinear,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_grouped_dq_fp4_nt_x16",
        what: "grouped expert GEMM out = x @ W[e]^T over a bank held as MXFP4 (E2M1 codes, an E8M0 scale per 32) on warp-level tensor cores (mma.sync m16n8k16, bf16 rows of x, the weight codes decoded times their scale in registers after ldmatrix, fp32 accumulation): 128 weight rows by 16 rows of x a block, 6 cp.async stages, built for 4 blocks an SM; agrees with the f64 product of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_grouped_dq_fp4_nt_x16",
        block_dim: 128,
        tile: (16, GROUPED_MMA_TILE),
        shared_bytes: 0,
        programmatic: false,
        src: concat!("#define BRAIN_GQ_FMT 0\n#define BRAIN_GQ_DIR 0\n#define BRAIN_GQ_WW 4\n#define BRAIN_GQ_WX 1\n#define BRAIN_GQ_NT 2\n#define BRAIN_GQ_STAGES 6\n#define BRAIN_GQ_MIN_BLOCKS 4\n#define BRAIN_GQ_ENTRY brain_matmul_grouped_dq_fp4_nt_x16\n", include_str!("../cu/matmul_grouped_dq_mma.cu")),
    },
    CudaKernel {
        name: "matmul_grouped_dq_fp4_nt_x8",
        // Candidate of the grouped stored-bank forward (`gpu_core::GROUPED_DQ_SLOTS[0]`): 8 rows of x a block. The ring is dynamic
        // shared memory (grouped_dq_shared_bytes(0, 0, 8, 8)), stated by the slot's row.
        op: Op::MoeExpertLinear,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_grouped_dq_fp4_nt_x8",
        what: "grouped expert GEMM out = x @ W[e]^T over a bank held as MXFP4 (E2M1 codes, an E8M0 scale per 32) on warp-level tensor cores (mma.sync m16n8k16, bf16 rows of x, the weight codes decoded times their scale in registers after ldmatrix, fp32 accumulation): 128 weight rows by 8 rows of x a block, 8 cp.async stages, built for 4 blocks an SM; agrees with the f64 product of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_grouped_dq_fp4_nt_x8",
        block_dim: 128,
        tile: (8, GROUPED_MMA_TILE),
        shared_bytes: 0,
        programmatic: false,
        src: concat!("#define BRAIN_GQ_FMT 0\n#define BRAIN_GQ_DIR 0\n#define BRAIN_GQ_WW 4\n#define BRAIN_GQ_WX 1\n#define BRAIN_GQ_NT 1\n#define BRAIN_GQ_STAGES 8\n#define BRAIN_GQ_MIN_BLOCKS 4\n#define BRAIN_GQ_ENTRY brain_matmul_grouped_dq_fp4_nt_x8\n", include_str!("../cu/matmul_grouped_dq_mma.cu")),
    },
    CudaKernel {
        name: "matmul_grouped_dq_fp8_nt_x128",
        // Candidate of the grouped stored-bank forward (`gpu_core::GROUPED_DQ_SLOTS[0]`): 128 rows of x a block. The ring is dynamic
        // shared memory (grouped_dq_shared_bytes(1, 0, 128, 3)), stated by the slot's row.
        op: Op::MoeExpertLinear,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_grouped_dq_fp8_nt_x128",
        what: "grouped expert GEMM out = x @ W[e]^T over a bank held as FP8 E4M3 (an f32 scale per 32 x 32 tile) on warp-level tensor cores (mma.sync m16n8k16, bf16 rows of x, the weight codes decoded times their scale in registers after ldmatrix, fp32 accumulation): 128 weight rows by 128 rows of x a block, 3 cp.async stages, built for 2 blocks an SM; agrees with the f64 product of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_grouped_dq_fp8_nt_x128",
        block_dim: 128,
        tile: (128, GROUPED_MMA_TILE),
        shared_bytes: 0,
        programmatic: false,
        src: concat!("#define BRAIN_GQ_FMT 1\n#define BRAIN_GQ_DIR 0\n#define BRAIN_GQ_WW 2\n#define BRAIN_GQ_WX 2\n#define BRAIN_GQ_NT 8\n#define BRAIN_GQ_STAGES 3\n#define BRAIN_GQ_MIN_BLOCKS 2\n#define BRAIN_GQ_ENTRY brain_matmul_grouped_dq_fp8_nt_x128\n", include_str!("../cu/matmul_grouped_dq_mma.cu")),
    },
    CudaKernel {
        name: "matmul_grouped_dq_fp8_nt_x32",
        // Candidate of the grouped stored-bank forward (`gpu_core::GROUPED_DQ_SLOTS[0]`): 32 rows of x a block. The ring is dynamic
        // shared memory (grouped_dq_shared_bytes(1, 0, 32, 4)), stated by the slot's row.
        op: Op::MoeExpertLinear,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_grouped_dq_fp8_nt_x32",
        what: "grouped expert GEMM out = x @ W[e]^T over a bank held as FP8 E4M3 (an f32 scale per 32 x 32 tile) on warp-level tensor cores (mma.sync m16n8k16, bf16 rows of x, the weight codes decoded times their scale in registers after ldmatrix, fp32 accumulation): 128 weight rows by 32 rows of x a block, 4 cp.async stages, built for 3 blocks an SM; agrees with the f64 product of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_grouped_dq_fp8_nt_x32",
        block_dim: 128,
        tile: (32, GROUPED_MMA_TILE),
        shared_bytes: 0,
        programmatic: false,
        src: concat!("#define BRAIN_GQ_FMT 1\n#define BRAIN_GQ_DIR 0\n#define BRAIN_GQ_WW 4\n#define BRAIN_GQ_WX 1\n#define BRAIN_GQ_NT 4\n#define BRAIN_GQ_STAGES 4\n#define BRAIN_GQ_MIN_BLOCKS 3\n#define BRAIN_GQ_ENTRY brain_matmul_grouped_dq_fp8_nt_x32\n", include_str!("../cu/matmul_grouped_dq_mma.cu")),
    },
    CudaKernel {
        name: "matmul_grouped_dq_fp8_nt_x8",
        // Candidate of the grouped stored-bank forward (`gpu_core::GROUPED_DQ_SLOTS[0]`): 8 rows of x a block. The ring is dynamic
        // shared memory (grouped_dq_shared_bytes(1, 0, 8, 6)), stated by the slot's row.
        op: Op::MoeExpertLinear,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_grouped_dq_fp8_nt_x8",
        what: "grouped expert GEMM out = x @ W[e]^T over a bank held as FP8 E4M3 (an f32 scale per 32 x 32 tile) on warp-level tensor cores (mma.sync m16n8k16, bf16 rows of x, the weight codes decoded times their scale in registers after ldmatrix, fp32 accumulation): 128 weight rows by 8 rows of x a block, 6 cp.async stages, built for 4 blocks an SM; agrees with the f64 product of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_grouped_dq_fp8_nt_x8",
        block_dim: 128,
        tile: (8, GROUPED_MMA_TILE),
        shared_bytes: 0,
        programmatic: false,
        src: concat!("#define BRAIN_GQ_FMT 1\n#define BRAIN_GQ_DIR 0\n#define BRAIN_GQ_WW 4\n#define BRAIN_GQ_WX 1\n#define BRAIN_GQ_NT 1\n#define BRAIN_GQ_STAGES 6\n#define BRAIN_GQ_MIN_BLOCKS 4\n#define BRAIN_GQ_ENTRY brain_matmul_grouped_dq_fp8_nt_x8\n", include_str!("../cu/matmul_grouped_dq_mma.cu")),
    },
    CudaKernel {
        name: "matmul_grouped_dq_fp4_nn",
        // Candidate of the grouped stored-bank input gradient (`gpu_core::GROUPED_DQ_SLOTS[1]`), the frozen-expert backward. The ring is dynamic
        // shared memory (grouped_dq_shared_bytes(0, 1, GROUPED_MMA_TILE, 4)), stated by the slot's row.
        op: Op::MoeExpertLinear,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_grouped_dq_fp4_nn",
        what: "grouped expert input-gradient GEMM out (+)= dy @ W[e] through a frozen bank held as MXFP4 (E2M1 codes, an E8M0 scale per 32) on warp-level tensor cores (mma.sync m16n8k16, bf16 rows of dy, 32 weight rows a k-tile decoded to a bf16 tile in shared memory and read with ldmatrix.trans, fp32 accumulation, 128x128 tile, 4 cp.async stages); agrees with the f64 product of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_grouped_dq_fp4_nn",
        block_dim: 256,
        tile: (GROUPED_MMA_TILE, GROUPED_MMA_TILE),
        shared_bytes: 0,
        programmatic: false,
        src: concat!("#define BRAIN_GQ_FMT 0\n#define BRAIN_GQ_DIR 1\n#define BRAIN_GQ_STAGES 4\n#define BRAIN_GQ_MIN_BLOCKS 2\n#define BRAIN_GQ_ENTRY brain_matmul_grouped_dq_fp4_nn\n", include_str!("../cu/matmul_grouped_dq_mma.cu")),
    },
    CudaKernel {
        name: "matmul_grouped_dq_fp4_nn_x32",
        // `matmul_grouped_dq_fp4_nn` on 32 rows of dy a block: a few rows an expert (batched decode, a small training
        // round) without the 128-row tile's idle tensor work. The ring is dynamic shared memory
        // (grouped_dq_shared_bytes(0, 1, 32, 4)), stated by the slot's row.
        op: Op::MoeExpertLinear,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_grouped_dq_fp4_nn_x32",
        what: "grouped expert input-gradient GEMM out (+)= dy @ W[e] through a frozen bank held as MXFP4 (E2M1 codes, an E8M0 scale per 32) on warp-level tensor cores (mma.sync m16n8k16, bf16 rows of dy, 32 weight rows a k-tile decoded to a bf16 tile in shared memory and read with ldmatrix.trans, fp32 accumulation), 32 rows of dy by 128 weight columns a block, 4 cp.async stages; agrees with the f64 product of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_grouped_dq_fp4_nn_x32",
        block_dim: 256,
        tile: (32, GROUPED_MMA_TILE),
        shared_bytes: 0,
        programmatic: false,
        src: concat!("#define BRAIN_GQ_FMT 0\n#define BRAIN_GQ_DIR 1\n#define BRAIN_GQ_NBM 32\n#define BRAIN_GQ_WM 2\n#define BRAIN_GQ_STAGES 4\n#define BRAIN_GQ_MIN_BLOCKS 3\n#define BRAIN_GQ_ENTRY brain_matmul_grouped_dq_fp4_nn_x32\n", include_str!("../cu/matmul_grouped_dq_mma.cu")),
    },
    CudaKernel {
        name: "matmul_grouped_dq_fp4_nn_x16",
        // `matmul_grouped_dq_fp4_nn` on 16 rows of dy a block: a few rows an expert (batched decode, a small training
        // round) without the 128-row tile's idle tensor work. The ring is dynamic shared memory
        // (grouped_dq_shared_bytes(0, 1, 16, 6)), stated by the slot's row.
        op: Op::MoeExpertLinear,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_grouped_dq_fp4_nn_x16",
        what: "grouped expert input-gradient GEMM out (+)= dy @ W[e] through a frozen bank held as MXFP4 (E2M1 codes, an E8M0 scale per 32) on warp-level tensor cores (mma.sync m16n8k16, bf16 rows of dy, 32 weight rows a k-tile decoded to a bf16 tile in shared memory and read with ldmatrix.trans, fp32 accumulation), 16 rows of dy by 128 weight columns a block, 6 cp.async stages; agrees with the f64 product of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_grouped_dq_fp4_nn_x16",
        block_dim: 256,
        tile: (16, GROUPED_MMA_TILE),
        shared_bytes: 0,
        programmatic: false,
        src: concat!("#define BRAIN_GQ_FMT 0\n#define BRAIN_GQ_DIR 1\n#define BRAIN_GQ_NBM 16\n#define BRAIN_GQ_WM 1\n#define BRAIN_GQ_STAGES 6\n#define BRAIN_GQ_MIN_BLOCKS 3\n#define BRAIN_GQ_ENTRY brain_matmul_grouped_dq_fp4_nn_x16\n", include_str!("../cu/matmul_grouped_dq_mma.cu")),
    },
    CudaKernel {
        name: "matmul_grouped_dq_fp8_nn",
        // Candidate of the grouped stored-bank input gradient (`gpu_core::GROUPED_DQ_SLOTS[1]`), the frozen-expert backward. The ring is dynamic
        // shared memory (grouped_dq_shared_bytes(1, 1, GROUPED_MMA_TILE, 4)), stated by the slot's row.
        op: Op::MoeExpertLinear,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_grouped_dq_fp8_nn",
        what: "grouped expert input-gradient GEMM out (+)= dy @ W[e] through a frozen bank held as FP8 E4M3 (an f32 scale per 32 x 32 tile) on warp-level tensor cores (mma.sync m16n8k16, bf16 rows of dy, 32 weight rows a k-tile decoded to a bf16 tile in shared memory and read with ldmatrix.trans, fp32 accumulation, 128x128 tile, 4 cp.async stages); agrees with the f64 product of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_grouped_dq_fp8_nn",
        block_dim: 256,
        tile: (GROUPED_MMA_TILE, GROUPED_MMA_TILE),
        shared_bytes: 0,
        programmatic: false,
        src: concat!("#define BRAIN_GQ_FMT 1\n#define BRAIN_GQ_DIR 1\n#define BRAIN_GQ_STAGES 4\n#define BRAIN_GQ_MIN_BLOCKS 2\n#define BRAIN_GQ_ENTRY brain_matmul_grouped_dq_fp8_nn\n", include_str!("../cu/matmul_grouped_dq_mma.cu")),
    },
    CudaKernel {
        name: "matmul_grouped_dq_fp8_nn_x32",
        // `matmul_grouped_dq_fp8_nn` on 32 rows of dy a block: a few rows an expert (batched decode, a small training
        // round) without the 128-row tile's idle tensor work. The ring is dynamic shared memory
        // (grouped_dq_shared_bytes(1, 1, 32, 4)), stated by the slot's row.
        op: Op::MoeExpertLinear,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_grouped_dq_fp8_nn_x32",
        what: "grouped expert input-gradient GEMM out (+)= dy @ W[e] through a frozen bank held as FP8 E4M3 (an f32 scale per 32 x 32 tile) on warp-level tensor cores (mma.sync m16n8k16, bf16 rows of dy, 32 weight rows a k-tile decoded to a bf16 tile in shared memory and read with ldmatrix.trans, fp32 accumulation), 32 rows of dy by 128 weight columns a block, 4 cp.async stages; agrees with the f64 product of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_grouped_dq_fp8_nn_x32",
        block_dim: 256,
        tile: (32, GROUPED_MMA_TILE),
        shared_bytes: 0,
        programmatic: false,
        src: concat!("#define BRAIN_GQ_FMT 1\n#define BRAIN_GQ_DIR 1\n#define BRAIN_GQ_NBM 32\n#define BRAIN_GQ_WM 2\n#define BRAIN_GQ_STAGES 4\n#define BRAIN_GQ_MIN_BLOCKS 3\n#define BRAIN_GQ_ENTRY brain_matmul_grouped_dq_fp8_nn_x32\n", include_str!("../cu/matmul_grouped_dq_mma.cu")),
    },
    CudaKernel {
        name: "matmul_grouped_dq_fp8_nn_x16",
        // `matmul_grouped_dq_fp8_nn` on 16 rows of dy a block: a few rows an expert (batched decode, a small training
        // round) without the 128-row tile's idle tensor work. The ring is dynamic shared memory
        // (grouped_dq_shared_bytes(1, 1, 16, 6)), stated by the slot's row.
        op: Op::MoeExpertLinear,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_grouped_dq_fp8_nn_x16",
        what: "grouped expert input-gradient GEMM out (+)= dy @ W[e] through a frozen bank held as FP8 E4M3 (an f32 scale per 32 x 32 tile) on warp-level tensor cores (mma.sync m16n8k16, bf16 rows of dy, 32 weight rows a k-tile decoded to a bf16 tile in shared memory and read with ldmatrix.trans, fp32 accumulation), 16 rows of dy by 128 weight columns a block, 6 cp.async stages; agrees with the f64 product of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_grouped_dq_fp8_nn_x16",
        block_dim: 256,
        tile: (16, GROUPED_MMA_TILE),
        shared_bytes: 0,
        programmatic: false,
        src: concat!("#define BRAIN_GQ_FMT 1\n#define BRAIN_GQ_DIR 1\n#define BRAIN_GQ_NBM 16\n#define BRAIN_GQ_WM 1\n#define BRAIN_GQ_STAGES 6\n#define BRAIN_GQ_MIN_BLOCKS 3\n#define BRAIN_GQ_ENTRY brain_matmul_grouped_dq_fp8_nn_x16\n", include_str!("../cu/matmul_grouped_dq_mma.cu")),
    },
    CudaKernel {
        name: "matmul_mxfp4_gemv_m1",
        // The native twin of `matmul_mxfp4_gemv.wgsl` (DeepSeek V4.1's routed experts at a decode step): the NVFP4 GEMV's
        // streaming loads, decode and register blocking with one E8M0 scale per 32 weights.
        op: Op::MatMul,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: (8, 0), // the shared source also holds mma.sync and cp.async kernels (sm_80)
        entry: "brain_matmul_mxfp4_gemv_m1",
        what: "float-read GEMV of an MXFP4 weight (E2M1 codes, an E8M0 scale per 32) against f32 activation rows, one activation row: four weight rows a warp, the activation chunk loaded once for the four: 16-byte streaming weight loads, codes decoded by integer bit moves, fused multiply-adds, warp-shuffle row sum; f32 rounding of the running sum against the WGSL tier",
        reported: "native:matmul_mxfp4_gemv_m1",
        block_dim: 256,
        tile: (1, 32),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/fp8_nvfp4_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_mxfp4_gemv_m2",
        // The native twin of `matmul_mxfp4_gemv.wgsl` (DeepSeek V4.1's routed experts at a decode step): the NVFP4 GEMV's
        // streaming loads, decode and register blocking with one E8M0 scale per 32 weights.
        op: Op::MatMul,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: (8, 0), // the shared source also holds mma.sync and cp.async kernels (sm_80)
        entry: "brain_matmul_mxfp4_gemv_m2",
        what: "float-read GEMV of an MXFP4 weight (E2M1 codes, an E8M0 scale per 32) against f32 activation rows, two activation rows: four weight rows a warp, both rows' chunks loaded once for the four: 16-byte streaming weight loads, codes decoded by integer bit moves, fused multiply-adds, warp-shuffle row sum; f32 rounding of the running sum against the WGSL tier",
        reported: "native:matmul_mxfp4_gemv_m2",
        block_dim: 256,
        tile: (1, 32),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/fp8_nvfp4_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_mxfp4_gemv_m4",
        // The native twin of `matmul_mxfp4_gemv.wgsl` (DeepSeek V4.1's routed experts at a decode step): the NVFP4 GEMV's
        // streaming loads, decode and register blocking with one E8M0 scale per 32 weights.
        op: Op::MatMul,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: (8, 0), // the shared source also holds mma.sync and cp.async kernels (sm_80)
        entry: "brain_matmul_mxfp4_gemv_m4",
        what: "float-read GEMV of an MXFP4 weight (E2M1 codes, an E8M0 scale per 32) against f32 activation rows, three or four activation rows: four weight rows a warp against activations staged in shared memory: 16-byte streaming weight loads, codes decoded by integer bit moves, fused multiply-adds, warp-shuffle row sum; f32 rounding of the running sum against the WGSL tier",
        reported: "native:matmul_mxfp4_gemv_m4",
        block_dim: 256,
        tile: (1, 32),
        shared_bytes: 4 * 1024 * 4,
        programmatic: false,
        src: include_str!("../cu/fp8_nvfp4_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_mxfp4_gemv",
        // The native twin of `matmul_mxfp4_gemv.wgsl` (DeepSeek V4.1's routed experts at a decode step): the NVFP4 GEMV's
        // streaming loads, decode and register blocking with one E8M0 scale per 32 weights.
        op: Op::MatMul,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: (8, 0), // the shared source also holds mma.sync and cp.async kernels (sm_80)
        entry: "brain_matmul_mxfp4_gemv",
        what: "float-read GEMV of an MXFP4 weight (E2M1 codes, an E8M0 scale per 32) against f32 activation rows, up to eight activation rows: four weight rows a warp against activations staged in shared memory: 16-byte streaming weight loads, codes decoded by integer bit moves, fused multiply-adds, warp-shuffle row sum; f32 rounding of the running sum against the WGSL tier",
        reported: "native:matmul_mxfp4_gemv",
        block_dim: 256,
        tile: (1, 32),
        shared_bytes: 8 * 1024 * 4,
        programmatic: false,
        src: include_str!("../cu/fp8_nvfp4_gemv.cu"),
    },
    CudaKernel {
        name: "moe_i8_grouped_mma",
        // The native twin of `moe_i8_grouped.wgsl`, redirected to by
        // `gpu_core::native_upgrade`: the (MoeExpertLinear, I8) answer. The decode
        // regime's expert GEMV (`moe_i8_gemv_gather`) has no twin.
        op: Op::MoeExpertLinear,
        weight: Dtype::I8,
        by_name: false,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_moe_i8_grouped_mma",
        what: "sparse-MoE int8 GEMM over a fused expert bank with each expert's slots grouped, on int8 tensor cores (mma.sync m16n8k32), group-32 weight scale folded per MMA; bit-identical to moe_i8_grouped",
        reported: "native:moe_i8_grouped_mma",
        block_dim: 128,
        // One tile of the router's tables (8 slots of one expert) by 64 weight
        // rows per block (four warps of 16), tile-major.
        tile: (1, 64),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/moe_i8_grouped_mma.cu"),
    },
    CudaKernel {
        name: "moe_i8_grouped_mma_runs_k512",
        // `moe_i8_grouped_mma` for a round whose experts hold several tiles each: a block stages 32 weight rows of
        // an expert once and runs a run of up to 8 of its tiles on them, redirected to by name by
        // `gpu_core::native_upgrade` for K <= 512 (shared memory sized by `moe_grouped_runs_shared_bytes`).
        op: Op::MoeExpertLinear,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_moe_i8_grouped_mma_runs_k512",
        what: "sparse-MoE int8 GEMM over a fused expert bank, runs of 8 tiles of one expert on 32 weight rows staged in shared memory once (K <= 512), int8 tensor cores (mma.sync m16n8k32); bit-identical to moe_i8_grouped",
        reported: "native:moe_i8_grouped_mma_runs_k512",
        block_dim: 128,
        // A run of 8 tiles by 32 weight rows per block, run-major.
        tile: (8, 32),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/moe_i8_grouped_mma.cu"),
    },
    CudaKernel {
        name: "moe_i8_grouped_mma_runs",
        // `moe_i8_grouped_mma_runs_k512` with room for K <= 2048.
        op: Op::MoeExpertLinear,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_moe_i8_grouped_mma_runs",
        what: "sparse-MoE int8 GEMM over a fused expert bank, runs of 8 tiles of one expert on 32 weight rows staged in shared memory once (K <= 2048), int8 tensor cores (mma.sync m16n8k32); bit-identical to moe_i8_grouped",
        reported: "native:moe_i8_grouped_mma_runs",
        block_dim: 128,
        tile: (8, 32),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/moe_i8_grouped_mma.cu"),
    },
    CudaKernel {
        name: "moe_i8_grouped_mma_wide",
        // `moe_i8_grouped_mma` for a round whose experts hold several tiles each, with a warp computing four tiles of
        // one expert at once and four accumulators an output instead of the WGSL tier's sixteen: NOT bit-identical (the
        // per-group sum is reassociated), admitted and chosen by the tuner's `moe_i8_grouped` slot.
        op: Op::MoeExpertLinear,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_moe_i8_grouped_mma_wide",
        what: "sparse-MoE int8 GEMM over a fused expert bank, a warp on 16 weight rows by four 8-slot tiles of one expert (each weight fragment feeds four MMAs), four f32 accumulators an output, int8 tensor cores (mma.sync m16n8k32); the per-group sum reassociated against moe_i8_grouped",
        reported: "native:moe_i8_grouped_mma_wide",
        block_dim: 128,
        // A run of 4 tiles by 64 weight rows per block (four warps of 16), run-major.
        tile: (4, 64),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/moe_i8_grouped_mma.cu"),
    },
    CudaKernel {
        name: "matmul_bf16_gemv_m1",
        // The native twin of `matmul_bf16_gemv.wgsl` at one activation row, redirected to by name by
        // `gpu_core::native_upgrade`: the decode token's product of a dense bf16 weight.
        op: Op::MatMul,
        weight: Dtype::BF16,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_bf16_gemv_m1",
        what: "float-read GEMV of a dense bf16 weight against one f32 activation row: 16-byte streaming weight loads, a warp per row with eight in flight per lane, bf16 widened by a shift or a mask, fused multiply-adds, warp-shuffle row sum; f32 rounding of the running sum against the WGSL tier",
        reported: "native:matmul_bf16_gemv_m1",
        block_dim: 256,
        tile: (1, 8),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/bf16_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_bf16_gemv_m2",
        // The native twin of `matmul_bf16_gemv.wgsl` at up to 2 activation rows, redirected to by name by
        // `gpu_core::native_upgrade`.
        op: Op::MatMul,
        weight: Dtype::BF16,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_bf16_gemv_m2",
        what: "float-read GEMV of a dense bf16 weight against up to 2 f32 activation rows: activations staged in shared memory, a warp walks four weight rows over each 16-byte chunk, fused multiply-adds, warp-shuffle sums; f32 rounding of the running sum against the WGSL tier",
        reported: "native:matmul_bf16_gemv_m2",
        block_dim: 256,
        // 32 weight rows (a warp each four) per block, row-tile order.
        tile: (1, 32),
        shared_bytes: 2 * 1024 * 4,
        programmatic: false,
        src: include_str!("../cu/bf16_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_bf16_gemv_m4",
        // The native twin of `matmul_bf16_gemv.wgsl` at up to 4 activation rows, redirected to by name by
        // `gpu_core::native_upgrade`.
        op: Op::MatMul,
        weight: Dtype::BF16,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_bf16_gemv_m4",
        what: "float-read GEMV of a dense bf16 weight against up to 4 f32 activation rows: activations staged in shared memory, a warp walks four weight rows over each 16-byte chunk, fused multiply-adds, warp-shuffle sums; f32 rounding of the running sum against the WGSL tier",
        reported: "native:matmul_bf16_gemv_m4",
        block_dim: 256,
        // 32 weight rows (a warp each four) per block, row-tile order.
        tile: (1, 32),
        shared_bytes: 4 * 1024 * 4,
        programmatic: false,
        src: include_str!("../cu/bf16_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_bf16_gemv_m8",
        // The native twin of `matmul_bf16_gemv.wgsl` at up to 8 activation rows, redirected to by name by
        // `gpu_core::native_upgrade`.
        op: Op::MatMul,
        weight: Dtype::BF16,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_bf16_gemv_m8",
        what: "float-read GEMV of a dense bf16 weight against f32 activation rows in groups of 8 (the blocks of each group in one launch): activations staged in shared memory, a warp walks four weight rows over each 16-byte chunk, fused multiply-adds, warp-shuffle sums; f32 rounding of the running sum against the WGSL tier",
        reported: "native:matmul_bf16_gemv_m8",
        block_dim: 256,
        // 32 weight rows (a warp each four) per block, row-tile order.
        tile: (1, 32),
        shared_bytes: 8 * 1024 * 4,
        programmatic: false,
        src: include_str!("../cu/bf16_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_bf16_gemv_multi",
        // Up to four dense bf16 matrices that read one activation, in one launch: another entry point of the single-matrix
        // file, running its block bodies. A fused kernel asked for by name (`gpu_core::Fused`).
        op: Op::MatMul,
        weight: Dtype::BF16,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_matmul_bf16_gemv_multi",
        what: "up to four bf16 projections of one activation (up to 8 rows) in one launch, so the blocks of every matrix fill the card together; runs the single GEMV's own block bodies, bit-identical to separate launches",
        reported: "native:matmul_bf16_gemv_multi",
        block_dim: 256,
        tile: (1, 8),
        shared_bytes: 8 * 1024 * 4,
        programmatic: false,
        src: include_str!("../cu/bf16_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_bf16_gemv_splitk",
        // Up to four thin dense bf16 matrices that read one f32 activation of 2 to 16 rows, in one launch, K split over a cluster of
        // 8 blocks (the cluster size is the launch's, see `gpu_core::native_upgrade`). A fused kernel asked for by name.
        op: Op::MatMul,
        weight: Dtype::BF16,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: CLUSTER_MIN_CC,
        entry: "brain_matmul_bf16_gemv_splitk",
        what: "up to four bf16 projections of one f32 activation (2 to 16 rows, rounded to bf16 as cast_f32_bf16 does) in one launch with no cast and no reduction launch: 16 weight rows a cluster of 8 blocks, K split between the blocks, mma.sync m16n8k16 with f32 accumulation, reduced through shared memory in ascending order; agrees with the f64 product of the bf16 operands to f32 accumulation",
        reported: "native:matmul_bf16_gemv_splitk",
        block_dim: 256,
        tile: (16, 16),
        // Each warp's partial 16 x 16 tile and the block's.
        shared_bytes: 4 * (8 * 16 * 16 + 16 * 16),
        programmatic: true,
        src: include_str!("../cu/bf16_gemv_splitk.cu"),
    },
    CudaKernel {
        name: "matmul_fp8_dq_stream_r1",
        // FP8 twin of `matmul_i8_dq_stream_*`: E4M3 weight codes with the checkpoint's 128 x 128 block scale become bf16 in
        // registers (one scale per stage of K, no per-group fold), the activations are bf16 and the accumulation is f32
        // across all of K. cp.async ring through shared memory, ldmatrix, mma.sync m16n8k16, 64 weight rows a block, K
        // split over a cluster of 1 block(s) (the cluster size is the launch's).
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_fp8_dq_stream_r1",
        what: "FP8 E4M3 block-scaled weight matmul for 1 to 64 rows of bf16 x that decodes the weight bytes times their 128 x 128 block scale to bf16 in registers and accumulates in f32 across K (cp.async ring, ldmatrix, mma.sync m16n8k16, 64 weight rows a block), K split over 1 block(s) of a cluster; agrees with the f64 reference of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_fp8_dq_stream_r1",
        block_dim: 128,
        tile: (64, 64),
        // The stage ring is dynamic shared memory (`fp8_dq_stream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_DQS_FP8 1\n#define BRAIN_DQS_STAGES 3\n#define BRAIN_DQS_MAX_ROWS 64\n#define BRAIN_DQS_MIN_BLOCKS 4\n#define brain_matmul_i8_dq_stream brain_matmul_fp8_dq_stream_r1\n", include_str!("../cu/matmul_i8_dq_stream.cu")),
    },
    CudaKernel {
        name: "matmul_fp8_dq_stream_r2",
        // FP8 twin of `matmul_i8_dq_stream_*`: E4M3 weight codes with the checkpoint's 128 x 128 block scale become bf16 in
        // registers (one scale per stage of K, no per-group fold), the activations are bf16 and the accumulation is f32
        // across all of K. cp.async ring through shared memory, ldmatrix, mma.sync m16n8k16, 64 weight rows a block, K
        // split over a cluster of 2 block(s) (the cluster size is the launch's).
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: CLUSTER_MIN_CC,
        entry: "brain_matmul_fp8_dq_stream_r2",
        what: "FP8 E4M3 block-scaled weight matmul for 1 to 64 rows of bf16 x that decodes the weight bytes times their 128 x 128 block scale to bf16 in registers and accumulates in f32 across K (cp.async ring, ldmatrix, mma.sync m16n8k16, 64 weight rows a block), K split over 2 block(s) of a cluster; agrees with the f64 reference of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_fp8_dq_stream_r2",
        block_dim: 128,
        tile: (64, 64),
        // The stage ring is dynamic shared memory (`fp8_dq_stream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_DQS_FP8 1\n#define BRAIN_DQS_STAGES 3\n#define BRAIN_DQS_MAX_ROWS 64\n#define BRAIN_DQS_MIN_BLOCKS 4\n#define brain_matmul_i8_dq_stream brain_matmul_fp8_dq_stream_r2\n", include_str!("../cu/matmul_i8_dq_stream.cu")),
    },
    CudaKernel {
        name: "matmul_fp8_dq_stream_r4",
        // FP8 twin of `matmul_i8_dq_stream_*`: E4M3 weight codes with the checkpoint's 128 x 128 block scale become bf16 in
        // registers (one scale per stage of K, no per-group fold), the activations are bf16 and the accumulation is f32
        // across all of K. cp.async ring through shared memory, ldmatrix, mma.sync m16n8k16, 64 weight rows a block, K
        // split over a cluster of 4 block(s) (the cluster size is the launch's).
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: CLUSTER_MIN_CC,
        entry: "brain_matmul_fp8_dq_stream_r4",
        what: "FP8 E4M3 block-scaled weight matmul for 1 to 64 rows of bf16 x that decodes the weight bytes times their 128 x 128 block scale to bf16 in registers and accumulates in f32 across K (cp.async ring, ldmatrix, mma.sync m16n8k16, 64 weight rows a block), K split over 4 block(s) of a cluster; agrees with the f64 reference of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_fp8_dq_stream_r4",
        block_dim: 128,
        tile: (64, 64),
        // The stage ring is dynamic shared memory (`fp8_dq_stream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_DQS_FP8 1\n#define BRAIN_DQS_STAGES 3\n#define BRAIN_DQS_MAX_ROWS 64\n#define BRAIN_DQS_MIN_BLOCKS 4\n#define brain_matmul_i8_dq_stream brain_matmul_fp8_dq_stream_r4\n", include_str!("../cu/matmul_i8_dq_stream.cu")),
    },
    CudaKernel {
        name: "matmul_fp8_dq_stream_q2",
        // FP8 twin of `matmul_i8_dq_stream_*`: E4M3 weight codes with the checkpoint's 128 x 128 block scale become bf16 in
        // registers (one scale per stage of K, no per-group fold), the activations are bf16 and the accumulation is f32
        // across all of K. cp.async ring through shared memory, ldmatrix, mma.sync m16n8k16, 128 weight rows a block, K
        // split over a cluster of 2 block(s) (the cluster size is the launch's).
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: CLUSTER_MIN_CC,
        entry: "brain_matmul_fp8_dq_stream_q2",
        what: "FP8 E4M3 block-scaled weight matmul for 1 to 128 rows of bf16 x that decodes the weight bytes times their 128 x 128 block scale to bf16 in registers and accumulates in f32 across K (cp.async ring, ldmatrix, mma.sync m16n8k16, 128 weight rows a block), K split over 2 block(s) of a cluster; agrees with the f64 reference of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_fp8_dq_stream_q2",
        block_dim: 256,
        tile: (128, 128),
        // The stage ring is dynamic shared memory (`fp8_dq_stream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_DQS_FP8 1\n#define BRAIN_DQS_WARPS 8\n#define BRAIN_DQS_STAGES 3\n#define BRAIN_DQS_MAX_ROWS 128\n#define BRAIN_DQS_MIN_BLOCKS 1\n#define brain_matmul_i8_dq_stream brain_matmul_fp8_dq_stream_q2\n", include_str!("../cu/matmul_i8_dq_stream.cu")),
    },
    CudaKernel {
        name: "matmul_fp8_dq_stream_q4",
        // FP8 twin of `matmul_i8_dq_stream_*`: E4M3 weight codes with the checkpoint's 128 x 128 block scale become bf16 in
        // registers (one scale per stage of K, no per-group fold), the activations are bf16 and the accumulation is f32
        // across all of K. cp.async ring through shared memory, ldmatrix, mma.sync m16n8k16, 128 weight rows a block, K
        // split over a cluster of 4 block(s) (the cluster size is the launch's).
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: CLUSTER_MIN_CC,
        entry: "brain_matmul_fp8_dq_stream_q4",
        what: "FP8 E4M3 block-scaled weight matmul for 1 to 128 rows of bf16 x that decodes the weight bytes times their 128 x 128 block scale to bf16 in registers and accumulates in f32 across K (cp.async ring, ldmatrix, mma.sync m16n8k16, 128 weight rows a block), K split over 4 block(s) of a cluster; agrees with the f64 reference of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_fp8_dq_stream_q4",
        block_dim: 256,
        tile: (128, 128),
        // The stage ring is dynamic shared memory (`fp8_dq_stream_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_DQS_FP8 1\n#define BRAIN_DQS_WARPS 8\n#define BRAIN_DQS_STAGES 3\n#define BRAIN_DQS_MAX_ROWS 128\n#define BRAIN_DQS_MIN_BLOCKS 1\n#define brain_matmul_i8_dq_stream brain_matmul_fp8_dq_stream_q4\n", include_str!("../cu/matmul_i8_dq_stream.cu")),
    },
    CudaKernel {
        name: "matmul_fp8_gemv_f16_a1w4d3b3",
        // FP8 weight stream without a staging ring (knowledge 386): each lane loads its A fragment from global memory, the hardware
        // decodes the E4M3 bytes to f16 (exact), the block scale folds once per 128 k, 4 warps take the line steps of K in turn,
        // 16 weight rows a block.
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_fp8_gemv_f16_a1w4d3b3",
        what: "FP8 E4M3 block-scaled weight matmul for 1 to 16 rows of bf16 x that streams the weights straight from global memory into hardware E4M3 -> f16 decode and f16 tensor-core MMAs, folds the block scale once per 128 k in f32 and accumulates across K (4 warps a block take the line steps of K in turn, 16 weight rows a block); agrees with the f64 reference of the stored weights to the f16 resolution of its inputs",
        reported: "native:matmul_fp8_gemv_f16_a1w4d3b3",
        block_dim: 128,
        tile: (1, 16),
        // The partial sums of the warps are added through dynamic shared memory (`fp8_gemv_f16_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_FG_AT 1\n#define BRAIN_FG_WARPS 4\n#define BRAIN_FG_DEPTH 3\n#define BRAIN_FG_MIN_BLOCKS 3\n#define brain_matmul_fp8_gemv_f16 brain_matmul_fp8_gemv_f16_a1w4d3b3\n", include_str!("../cu/matmul_fp8_gemv_f16.cu")),
    },
    CudaKernel {
        name: "matmul_fp8_gemv_f16_a1w4d4b5",
        // FP8 weight stream without a staging ring (knowledge 386): each lane loads its A fragment from global memory, the hardware
        // decodes the E4M3 bytes to f16 (exact), the block scale folds once per 128 k, 4 warps take the line steps of K in turn,
        // 16 weight rows a block.
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_fp8_gemv_f16_a1w4d4b5",
        what: "FP8 E4M3 block-scaled weight matmul for 1 to 16 rows of bf16 x that streams the weights straight from global memory into hardware E4M3 -> f16 decode and f16 tensor-core MMAs, folds the block scale once per 128 k in f32 and accumulates across K (4 warps a block take the line steps of K in turn, 16 weight rows a block); agrees with the f64 reference of the stored weights to the f16 resolution of its inputs",
        reported: "native:matmul_fp8_gemv_f16_a1w4d4b5",
        block_dim: 128,
        tile: (1, 16),
        // The partial sums of the warps are added through dynamic shared memory (`fp8_gemv_f16_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_FG_AT 1\n#define BRAIN_FG_WARPS 4\n#define BRAIN_FG_DEPTH 4\n#define BRAIN_FG_MIN_BLOCKS 5\n#define brain_matmul_fp8_gemv_f16 brain_matmul_fp8_gemv_f16_a1w4d4b5\n", include_str!("../cu/matmul_fp8_gemv_f16.cu")),
    },
    CudaKernel {
        name: "matmul_fp8_gemv_f16_a1w2d6b6",
        // FP8 weight stream without a staging ring (knowledge 386): each lane loads its A fragment from global memory, the hardware
        // decodes the E4M3 bytes to f16 (exact), the block scale folds once per 128 k, 2 warps take the line steps of K in turn,
        // 16 weight rows a block.
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_fp8_gemv_f16_a1w2d6b6",
        what: "FP8 E4M3 block-scaled weight matmul for 1 to 16 rows of bf16 x that streams the weights straight from global memory into hardware E4M3 -> f16 decode and f16 tensor-core MMAs, folds the block scale once per 128 k in f32 and accumulates across K (2 warps a block take the line steps of K in turn, 16 weight rows a block); agrees with the f64 reference of the stored weights to the f16 resolution of its inputs",
        reported: "native:matmul_fp8_gemv_f16_a1w2d6b6",
        block_dim: 64,
        tile: (1, 16),
        // The partial sums of the warps are added through dynamic shared memory (`fp8_gemv_f16_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_FG_AT 1\n#define BRAIN_FG_WARPS 2\n#define BRAIN_FG_DEPTH 6\n#define BRAIN_FG_MIN_BLOCKS 6\n#define brain_matmul_fp8_gemv_f16 brain_matmul_fp8_gemv_f16_a1w2d6b6\n", include_str!("../cu/matmul_fp8_gemv_f16.cu")),
    },
    CudaKernel {
        name: "matmul_fp8_gemv_f16_a2w4d4b3",
        // FP8 weight stream without a staging ring (knowledge 386): each lane loads its A fragment from global memory, the hardware
        // decodes the E4M3 bytes to f16 (exact), the block scale folds once per 128 k, 4 warps take the line steps of K in turn,
        // 32 weight rows a block.
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_fp8_gemv_f16_a2w4d4b3",
        what: "FP8 E4M3 block-scaled weight matmul for 1 to 16 rows of bf16 x that streams the weights straight from global memory into hardware E4M3 -> f16 decode and f16 tensor-core MMAs, folds the block scale once per 128 k in f32 and accumulates across K (4 warps a block take the line steps of K in turn, 32 weight rows a block); agrees with the f64 reference of the stored weights to the f16 resolution of its inputs",
        reported: "native:matmul_fp8_gemv_f16_a2w4d4b3",
        block_dim: 128,
        tile: (1, 32),
        // The partial sums of the warps are added through dynamic shared memory (`fp8_gemv_f16_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_FG_AT 2\n#define BRAIN_FG_WARPS 4\n#define BRAIN_FG_DEPTH 4\n#define BRAIN_FG_MIN_BLOCKS 3\n#define brain_matmul_fp8_gemv_f16 brain_matmul_fp8_gemv_f16_a2w4d4b3\n", include_str!("../cu/matmul_fp8_gemv_f16.cu")),
    },
    CudaKernel {
        name: "matmul_fp8_gemv_f16x_t8w8d2b1",
        // FP8 weight stream with the rows of x as the MMA's A operand (knowledge 386): the activation work does not grow from 9 to 16 rows;
        // 8 tiles of 8 weight rows a warp, 8 warps taking the line steps of K in turn, 64 weight rows a block.
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_fp8_gemv_f16x_t8w8d2b1",
        what: "FP8 E4M3 block-scaled weight matmul for 1 to 16 rows of bf16 x with the rows of x as the A operand of an f16 tensor-core MMA and the weights decoded in hardware as the B operand, the block scale folded once per 128 k in f32 (8 tiles of 8 weight rows a warp, 8 warps a block take the line steps of K in turn, 64 weight rows a block); agrees with the f64 reference of the stored weights to the f16 resolution of its inputs",
        reported: "native:matmul_fp8_gemv_f16x_t8w8d2b1",
        block_dim: 256,
        tile: (1, 64),
        // The partial sums of the warps alias the ring (dynamic shared memory, `fp8_gemv_f16x_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_FX_WT 8\n#define BRAIN_FX_WARPS 8\n#define BRAIN_FX_DEPTH 2\n#define BRAIN_FX_MIN_BLOCKS 1\n#define brain_matmul_fp8_gemv_f16x brain_matmul_fp8_gemv_f16x_t8w8d2b1\n", include_str!("../cu/matmul_fp8_gemv_f16x.cu")),
    },
    CudaKernel {
        name: "matmul_fp8_gemv_f16x_t4w4d3b3",
        // FP8 weight stream with the rows of x as the MMA's A operand (knowledge 386): the activation work does not grow from 9 to 16 rows;
        // 4 tiles of 8 weight rows a warp, 4 warps taking the line steps of K in turn, 32 weight rows a block.
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_fp8_gemv_f16x_t4w4d3b3",
        what: "FP8 E4M3 block-scaled weight matmul for 1 to 16 rows of bf16 x with the rows of x as the A operand of an f16 tensor-core MMA and the weights decoded in hardware as the B operand, the block scale folded once per 128 k in f32 (4 tiles of 8 weight rows a warp, 4 warps a block take the line steps of K in turn, 32 weight rows a block); agrees with the f64 reference of the stored weights to the f16 resolution of its inputs",
        reported: "native:matmul_fp8_gemv_f16x_t4w4d3b3",
        block_dim: 128,
        tile: (1, 32),
        // The partial sums of the warps alias the ring (dynamic shared memory, `fp8_gemv_f16x_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_FX_WT 4\n#define BRAIN_FX_WARPS 4\n#define BRAIN_FX_DEPTH 3\n#define BRAIN_FX_MIN_BLOCKS 3\n#define brain_matmul_fp8_gemv_f16x brain_matmul_fp8_gemv_f16x_t4w4d3b3\n", include_str!("../cu/matmul_fp8_gemv_f16x.cu")),
    },
    CudaKernel {
        name: "matmul_fp8_dq_wgmma",
        // Hopper prefill candidate of the FP8 linear: warpgroup `wgmma` m64n128k16 on bf16 operands, the activations A (bf16
        // rows) and the weights B, decoded from their E4M3 bytes times the block scale into shared memory while the tensor
        // cores run the previous k-tile. One scale per 128 of K, no fold; one f32 accumulation across K.
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_fp8_dq_wgmma",
        what: "FP8 E4M3 block-scaled weight GEMM against bf16 activations on Hopper warpgroup tensor cores (wgmma m64n128k16, 128x128 tile, cp.async ring) with the weight bytes times their 128 x 128 block scale decoded to bf16 while the previous k-tile runs; agrees with the f64 reference of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_fp8_dq_wgmma",
        block_dim: 256,
        // 128 rows of x x 128 weight rows per block.
        tile: (128, 128),
        // The ring and the decoded tiles are dynamic shared memory (`FP8_DQ_WGMMA_DYNAMIC_SHARED_BYTES`).
        shared_bytes: 0,
        programmatic: false,
        src: concat!("#define BRAIN_DQW_FP8 1\n#define BRAIN_DQW_ENTRY brain_matmul_fp8_dq_wgmma\n", include_str!("../cu/matmul_i8_dq_wgmma.cu")),
    },
    CudaKernel {
        name: "matmul_fp8_dq_mma_o2",
        // Prefill candidate of the FP8 linear for any device with warp-level bf16 tensor cores (an A100 has no FP8 arithmetic):
        // `mma.sync` m16n8k16 on bf16 operands, the activations A (bf16 rows) and the weights B, their E4M3 bytes decoded times
        // the block scale in registers after `ldmatrix` (no bf16 tile, one barrier a k-tile). The scale block is the dispatch's
        // (128 x 128, DeepSeek V4.1's 32 x 32, any `fp8_block_generic` one). Built for two blocks an SM.
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_fp8_dq_mma_o2",
        what: "FP8 E4M3 block-scaled weight GEMM against bf16 activations on warp-level tensor cores (mma.sync m16n8k16, 128x128 tile, 64-deep k-tiles, any scale block of whole 32-row bands and 16-wide steps) with the weight bytes times their block scale decoded to bf16 in registers after ldmatrix, built for two blocks an SM (3 cp.async stages, 74 KB of shared memory); agrees with the f64 reference of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_fp8_dq_mma_o2",
        block_dim: 128,
        // 128 rows of x x 128 weight rows per block; the ring is dynamic shared memory.
        tile: (128, 128),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/matmul_fp8_dq_mma.cu"),
    },
    CudaKernel {
        name: "matmul_fp8_dq_mma_o2_bf16o",
        // The bf16-output twin of `matmul_fp8_dq_mma_o2`: the same sum, the epilogue rounding it once to bf16.
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_matmul_fp8_dq_mma_o2_bf16o",
        what: "FP8 E4M3 block-scaled weight GEMM against bf16 activations on warp-level tensor cores (mma.sync m16n8k16, 128x128 tile, 64-deep k-tiles, any scale block of whole 32-row bands and 16-wide steps) with the weight bytes times their block scale decoded to bf16 in registers after ldmatrix, built for two blocks an SM, storing its rows as bf16; agrees with the f64 reference of the stored weights to the bf16 resolution of its inputs",
        reported: "native:matmul_fp8_dq_mma_o2_bf16o",
        block_dim: 128,
        // 128 rows of x x 128 weight rows per block; the ring is dynamic shared memory.
        tile: (128, 128),
        shared_bytes: 0,
        programmatic: false,
        src: concat!("#define BRAIN_FQM_BF16_OUT 1\n#define BRAIN_FQM_ENTRY brain_matmul_fp8_dq_mma_o2_bf16o\n", include_str!("../cu/matmul_fp8_dq_mma.cu")),
    },
    CudaKernel {
        name: "matmul_fp8_wgmma",
        // Hopper prefill candidate of the FP8 linear on the FP8 tensor cores themselves: warpgroup `wgmma` m64n128k32 on
        // E4M3 operands, the weights as the release stores them and the activations quantised per row per 128 of K
        // (`quant_e4m3_128`). The scales fold once per 128 of K, 64 fused multiply-adds a thread against 4 wgmma.
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_fp8_wgmma",
        what: "FP8 E4M3 block-scaled weight GEMM against E4M3 activations (one scale per row per 128 of K) on Hopper warpgroup tensor cores (wgmma m64n128k32, 128x128 tile, cp.async ring), the activation and weight scales folded once per 128 of K; agrees with the f64 reference of the stored weights to the E4M3 resolution of its activations",
        reported: "native:matmul_fp8_wgmma",
        block_dim: 256,
        // 128 rows of x x 128 weight rows per block.
        tile: (128, 128),
        // The ring is dynamic shared memory (`FP8_WGMMA_DYNAMIC_SHARED_BYTES`).
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/matmul_fp8_wgmma.cu"),
    },
    CudaKernel {
        name: "matmul_fp8_wgmma_tma",
        // `matmul_fp8_wgmma` with the tile copies done by the tensor memory accelerator, a persistent grid and a producer / two consumer
        // warpgroup split (knowledge 387). The same arithmetic, bit for bit.
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_fp8_wgmma_tma",
        what: "FP8 E4M3 block-scaled weight GEMM against E4M3 activations (one scale per row per 128 of K) on Hopper warpgroup tensor cores (wgmma m64n128k32, 128x128 tile) with the tiles copied by the tensor memory accelerator through tensor maps the kernel builds on the device, a persistent grid, a producer warp and two consumer warpgroups on mbarriers, the scales folded once per 128 of K; bit for bit `matmul_fp8_wgmma`",
        reported: "native:matmul_fp8_wgmma_tma",
        block_dim: 384,
        // 128 rows of x x 128 weight rows per tile; the grid is persistent (`FP8_TMA_MAX_CTAS` blocks at most).
        tile: (128, 128),
        // The ring and the barriers are dynamic shared memory (`fp8_wgmma_tma_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/matmul_fp8_wgmma_tma.cu"),
    },
    CudaKernel {
        name: "matmul_fp8_wgmma_tma_n256",
        // `matmul_fp8_wgmma_tma` with a 128 x 256 tile: `wgmma m64n256k32` reads each weight tile from shared memory once for 256 columns, and the
        // accumulator carries the running sum divided by the last block's scale (knowledge 393).
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_fp8_wgmma_tma_n256",
        what: "FP8 E4M3 block-scaled weight GEMM against E4M3 activations (one scale per row per 128 of K) on Hopper warpgroup tensor cores (wgmma m64n256k32, 128x256 tile) with the tiles copied by the tensor memory accelerator, a persistent grid, a producer warp and two consumer warpgroups on mbarriers, the block scales applied as a ratio on the running sum, the last part-filled round of the grid split into column halves; agrees with matmul_fp8_wgmma_tma to f32 rounding",
        reported: "native:matmul_fp8_wgmma_tma_n256",
        block_dim: 384,
        // 128 rows of x x 256 weight rows per tile; the grid is persistent (`FP8_TMA_MAX_CTAS` blocks at most).
        tile: (128, 256),
        // The ring and the barriers are dynamic shared memory (`fp8_wgmma_tma_n256_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: false,
        src: concat!(include_str!("../cu/fp8_tma_common.cuh"), include_str!("../cu/matmul_fp8_wgmma_tma_n256.cu")),
    },
    CudaKernel {
        name: "matmul_fp8_wgmma_tma_n256_bf16o",
        // `matmul_fp8_wgmma_tma_n256` with the output rows rounded to bf16 in the epilogue and stored through the tensor memory accelerator (knowledge 394).
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_fp8_wgmma_tma_n256_bf16o",
        what: "matmul_fp8_wgmma_tma_n256 whose output is [M, N] bf16 (N a multiple of 8): the f32 sum of the product rounded to nearest even on the way out, half the output bytes",
        reported: "native:matmul_fp8_wgmma_tma_n256_bf16o",
        block_dim: 384,
        tile: (128, 256),
        shared_bytes: 0,
        programmatic: false,
        src: concat!("#define BRAIN_FWT_ENTRY brain_matmul_fp8_wgmma_tma_n256_bf16o\n#define BRAIN_FWT_OUT_BF16 1\n", include_str!("../cu/fp8_tma_common.cuh"), include_str!("../cu/matmul_fp8_wgmma_tma_n256.cu")),
    },
    CudaKernel {
        name: "matmul_nvfp4_mmae8",
        // A fused kernel asked for by name (`gpu_core::Fused::MatmulNvfp4MmaE8`): no WGSL twin.
        op: Op::MatMul,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: (8, 9),
        entry: "brain_matmul_nvfp4_mmae8",
        what: "NVFP4 weight against up to 8 E4M3 activation rows (one scale per row) on the FP8 mma.sync tensor cores: the codes and block scales are decoded in registers to E4M3 (code times scale over 8, rounded once) through a table of 256 entries a scale byte and four byte permutes per eight codes, into mma.m16n8k32 operand fragments (weight rows as the 16-row dimension), eight K-slices a block meet in shared memory; no copy of the weight, f32 accumulation",
        reported: "native:matmul_nvfp4_mmae8",
        block_dim: 512,
        // Weight rows per block.
        tile: (1, 64),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(include_str!("../cu/nvfp4_e4m3_decode.cuh"), include_str!("../cu/matmul_nvfp4_mmae.cu")),
    },
    CudaKernel {
        name: "matmul_nvfp4_mmae16",
        // A fused kernel asked for by name (`gpu_core::Fused::MatmulNvfp4MmaE16`): no WGSL twin.
        op: Op::MatMul,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: (8, 9),
        entry: "brain_matmul_nvfp4_mmae16",
        what: "NVFP4 weight against up to 16 E4M3 activation rows (one scale per row) on the FP8 mma.sync tensor cores: the codes and block scales are decoded in registers to E4M3 (code times scale over 8, rounded once) through a table of 256 entries a scale byte and four byte permutes per eight codes, into mma.m16n8k32 operand fragments (weight rows as the 16-row dimension), eight K-slices a block meet in shared memory; no copy of the weight, f32 accumulation",
        reported: "native:matmul_nvfp4_mmae16",
        block_dim: 512,
        // Weight rows per block.
        tile: (1, 64),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(include_str!("../cu/nvfp4_e4m3_decode.cuh"), include_str!("../cu/matmul_nvfp4_mmae.cu")),
    },
    CudaKernel {
        name: "matmul_nvfp4_mmae32",
        // A fused kernel asked for by name (`gpu_core::Fused::MatmulNvfp4MmaE32`): no WGSL twin.
        op: Op::MatMul,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: (8, 9),
        entry: "brain_matmul_nvfp4_mmae32",
        what: "NVFP4 weight against up to 32 E4M3 activation rows (one scale per row) on the FP8 mma.sync tensor cores: the codes and block scales are decoded in registers to E4M3 (code times scale over 8, rounded once) through a table of 256 entries a scale byte and four byte permutes per eight codes, into mma.m16n8k32 operand fragments (weight rows as the 16-row dimension), eight K-slices a block meet in shared memory; no copy of the weight, f32 accumulation",
        reported: "native:matmul_nvfp4_mmae32",
        block_dim: 512,
        // Weight rows per block.
        tile: (1, 64),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(include_str!("../cu/nvfp4_e4m3_decode.cuh"), include_str!("../cu/matmul_nvfp4_mmae.cu")),
    },
    CudaKernel {
        name: "matmul_nvfp4_wgmma",
        // NVFP4 weights against E4M3 activations on the Hopper warpgroup tensor cores: a decoder warpgroup pair turns each stage's 4-bit codes and
        // block scales into the swizzled E4M3 weight operand in shared memory, the FP8 prefill GEMM's consumers multiply it.
        op: Op::MatMul,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_nvfp4_wgmma",
        what: "NVFP4 weight (E2M1 codes, E4M3 scale per 16, f32 tensor scale) against E4M3 activations (one scale per row) on Hopper warpgroup tensor cores (wgmma m64n128k32, 256x128 tile): the tensor-memory accelerator copies the activation, code and scale tiles into a ring, two decoder warpgroups turn each code tile into E4M3 weights (code times block scale over 8, rounded once to E4M3) in shared memory, the activation row scale applied in the epilogue; agrees with the f64 reference of the E4M3-rounded weights and E4M3 activations to f32 rounding",
        reported: "native:matmul_nvfp4_wgmma",
        block_dim: 512,
        // 256 rows of x x 128 weight rows per tile; the grid is persistent (`FP8_TMA_MAX_CTAS` blocks at most).
        tile: (256, 128),
        // The ring and the barriers are dynamic shared memory (`nvfp4_wgmma_dynamic_shared_bytes`); the scale-byte table (2 KiB) and the maps are static.
        shared_bytes: 0,
        programmatic: false,
        src: concat!(include_str!("../cu/fp8_tma_common.cuh"), include_str!("../cu/nvfp4_e4m3_decode.cuh"), include_str!("../cu/matmul_nvfp4_wgmma.cu")),
    },
    CudaKernel {
        name: "matmul_fp8_wgmma_swap_n64b64",
        // FP8 GEMM for 17 to 64 rows of x on the FP8 tensor cores with the WEIGHTS as the MMA's A operand (knowledge 387): a warpgroup owns
        // 64 weight rows, the 64 rows of x are the MMA's N side, 64 weight rows a block.
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_fp8_wgmma_swap_n64b64",
        what: "FP8 E4M3 block-scaled weight GEMM against E4M3 activations (one scale per row per 128 of K) for up to 64 rows of x on Hopper warpgroup tensor cores with the weights as the A operand (wgmma m64n64k32, 64 weight rows a block, cp.async ring), the scales folded once per 128 of K; agrees with the f64 reference of the stored weights to the E4M3 resolution of its activations",
        reported: "native:matmul_fp8_wgmma_swap_n64b64",
        block_dim: 128,
        // One block per 64 weight rows (times the split), all rows of x.
        tile: (1, 64),
        // The ring is dynamic shared memory (`fp8_wgmma_swap_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_FS_NX 64\n#define BRAIN_FS_BN 64\n#define BRAIN_FS_MIN_BLOCKS 3\n#define BRAIN_FS_SPLIT 1
#define BRAIN_FS_STAGES 4\n#define BRAIN_FS_ENTRY brain_matmul_fp8_wgmma_swap_n64b64\n", include_str!("../cu/matmul_fp8_wgmma_swap.cu")),
    },
    CudaKernel {
        name: "matmul_fp8_wgmma_swap_n64b64s2",
        // FP8 GEMM for 17 to 64 rows of x on the FP8 tensor cores with the WEIGHTS as the MMA's A operand (knowledge 387): a warpgroup owns
        // 64 weight rows, the 64 rows of x are the MMA's N side, 64 weight rows a block, K split over a cluster of 2 blocks.
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_fp8_wgmma_swap_n64b64s2",
        what: "FP8 E4M3 block-scaled weight GEMM against E4M3 activations (one scale per row per 128 of K) for up to 64 rows of x on Hopper warpgroup tensor cores with the weights as the A operand (wgmma m64n64k32, 64 weight rows a block, K split over a cluster of 2 blocks reduced through distributed shared memory, cp.async ring), the scales folded once per 128 of K; agrees with the f64 reference of the stored weights to the E4M3 resolution of its activations",
        reported: "native:matmul_fp8_wgmma_swap_n64b64s2",
        block_dim: 128,
        // One block per 64 weight rows (times the split), all rows of x.
        tile: (1, 64),
        // The ring is dynamic shared memory (`fp8_wgmma_swap_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_FS_NX 64\n#define BRAIN_FS_BN 64\n#define BRAIN_FS_MIN_BLOCKS 3\n#define BRAIN_FS_SPLIT 2
#define BRAIN_FS_STAGES 4\n#define BRAIN_FS_ENTRY brain_matmul_fp8_wgmma_swap_n64b64s2\n", include_str!("../cu/matmul_fp8_wgmma_swap.cu")),
    },
    CudaKernel {
        name: "matmul_fp8_wgmma_swap_n64b64s4",
        // FP8 GEMM for 17 to 64 rows of x on the FP8 tensor cores with the WEIGHTS as the MMA's A operand (knowledge 387): a warpgroup owns
        // 64 weight rows, the 64 rows of x are the MMA's N side, 64 weight rows a block, K split over a cluster of 4 blocks.
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_fp8_wgmma_swap_n64b64s4",
        what: "FP8 E4M3 block-scaled weight GEMM against E4M3 activations (one scale per row per 128 of K) for up to 64 rows of x on Hopper warpgroup tensor cores with the weights as the A operand (wgmma m64n64k32, 64 weight rows a block, K split over a cluster of 4 blocks reduced through distributed shared memory, cp.async ring), the scales folded once per 128 of K; agrees with the f64 reference of the stored weights to the E4M3 resolution of its activations",
        reported: "native:matmul_fp8_wgmma_swap_n64b64s4",
        block_dim: 128,
        // One block per 64 weight rows (times the split), all rows of x.
        tile: (1, 64),
        // The ring is dynamic shared memory (`fp8_wgmma_swap_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_FS_NX 64\n#define BRAIN_FS_BN 64\n#define BRAIN_FS_MIN_BLOCKS 3\n#define BRAIN_FS_SPLIT 4
#define BRAIN_FS_STAGES 4\n#define BRAIN_FS_ENTRY brain_matmul_fp8_wgmma_swap_n64b64s4\n", include_str!("../cu/matmul_fp8_wgmma_swap.cu")),
    },
    CudaKernel {
        name: "matmul_fp8_wgmma_swap_n32b64",
        // FP8 GEMM for 17 to 32 rows of x on the FP8 tensor cores with the WEIGHTS as the MMA's A operand (knowledge 387): a warpgroup owns
        // 64 weight rows, the 32 rows of x are the MMA's N side, 64 weight rows a block.
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_fp8_wgmma_swap_n32b64",
        what: "FP8 E4M3 block-scaled weight GEMM against E4M3 activations (one scale per row per 128 of K) for up to 32 rows of x on Hopper warpgroup tensor cores with the weights as the A operand (wgmma m64n32k32, 64 weight rows a block, cp.async ring), the scales folded once per 128 of K; agrees with the f64 reference of the stored weights to the E4M3 resolution of its activations",
        reported: "native:matmul_fp8_wgmma_swap_n32b64",
        block_dim: 128,
        // One block per 64 weight rows (times the split), all rows of x.
        tile: (1, 64),
        // The ring is dynamic shared memory (`fp8_wgmma_swap_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_FS_NX 32\n#define BRAIN_FS_BN 64\n#define BRAIN_FS_MIN_BLOCKS 3\n#define BRAIN_FS_SPLIT 1
#define BRAIN_FS_STAGES 4\n#define BRAIN_FS_ENTRY brain_matmul_fp8_wgmma_swap_n32b64\n", include_str!("../cu/matmul_fp8_wgmma_swap.cu")),
    },
    CudaKernel {
        name: "matmul_fp8_wgmma_swap_n32b64s2",
        // FP8 GEMM for 17 to 32 rows of x on the FP8 tensor cores with the WEIGHTS as the MMA's A operand (knowledge 387): a warpgroup owns
        // 64 weight rows, the 32 rows of x are the MMA's N side, 64 weight rows a block, K split over a cluster of 2 blocks.
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_fp8_wgmma_swap_n32b64s2",
        what: "FP8 E4M3 block-scaled weight GEMM against E4M3 activations (one scale per row per 128 of K) for up to 32 rows of x on Hopper warpgroup tensor cores with the weights as the A operand (wgmma m64n32k32, 64 weight rows a block, K split over a cluster of 2 blocks reduced through distributed shared memory, cp.async ring), the scales folded once per 128 of K; agrees with the f64 reference of the stored weights to the E4M3 resolution of its activations",
        reported: "native:matmul_fp8_wgmma_swap_n32b64s2",
        block_dim: 128,
        // One block per 64 weight rows (times the split), all rows of x.
        tile: (1, 64),
        // The ring is dynamic shared memory (`fp8_wgmma_swap_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_FS_NX 32\n#define BRAIN_FS_BN 64\n#define BRAIN_FS_MIN_BLOCKS 3\n#define BRAIN_FS_SPLIT 2
#define BRAIN_FS_STAGES 4\n#define BRAIN_FS_ENTRY brain_matmul_fp8_wgmma_swap_n32b64s2\n", include_str!("../cu/matmul_fp8_wgmma_swap.cu")),
    },
    CudaKernel {
        name: "matmul_fp8_wgmma_swap_n32b64s4",
        // FP8 GEMM for 17 to 32 rows of x on the FP8 tensor cores with the WEIGHTS as the MMA's A operand (knowledge 387): a warpgroup owns
        // 64 weight rows, the 32 rows of x are the MMA's N side, 64 weight rows a block, K split over a cluster of 4 blocks.
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_fp8_wgmma_swap_n32b64s4",
        what: "FP8 E4M3 block-scaled weight GEMM against E4M3 activations (one scale per row per 128 of K) for up to 32 rows of x on Hopper warpgroup tensor cores with the weights as the A operand (wgmma m64n32k32, 64 weight rows a block, K split over a cluster of 4 blocks reduced through distributed shared memory, cp.async ring), the scales folded once per 128 of K; agrees with the f64 reference of the stored weights to the E4M3 resolution of its activations",
        reported: "native:matmul_fp8_wgmma_swap_n32b64s4",
        block_dim: 128,
        // One block per 64 weight rows (times the split), all rows of x.
        tile: (1, 64),
        // The ring is dynamic shared memory (`fp8_wgmma_swap_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_FS_NX 32\n#define BRAIN_FS_BN 64\n#define BRAIN_FS_MIN_BLOCKS 3\n#define BRAIN_FS_SPLIT 4
#define BRAIN_FS_STAGES 4\n#define BRAIN_FS_ENTRY brain_matmul_fp8_wgmma_swap_n32b64s4\n", include_str!("../cu/matmul_fp8_wgmma_swap.cu")),
    },
    CudaKernel {
        name: "matmul_fp8_wgmma_swap_n64b128s2",
        // FP8 GEMM for 17 to 64 rows of x on the FP8 tensor cores with the WEIGHTS as the MMA's A operand (knowledge 387): a warpgroup owns
        // 64 weight rows, the 64 rows of x are the MMA's N side, 128 weight rows a block, K split over a cluster of 2 blocks.
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_fp8_wgmma_swap_n64b128s2",
        what: "FP8 E4M3 block-scaled weight GEMM against E4M3 activations (one scale per row per 128 of K) for up to 64 rows of x on Hopper warpgroup tensor cores with the weights as the A operand (wgmma m64n64k32, 128 weight rows a block, K split over a cluster of 2 blocks reduced through distributed shared memory, cp.async ring), the scales folded once per 128 of K; agrees with the f64 reference of the stored weights to the E4M3 resolution of its activations",
        reported: "native:matmul_fp8_wgmma_swap_n64b128s2",
        block_dim: 256,
        // One block per 128 weight rows (times the split), all rows of x.
        tile: (1, 128),
        // The ring is dynamic shared memory (`fp8_wgmma_swap_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_FS_NX 64\n#define BRAIN_FS_BN 128\n#define BRAIN_FS_MIN_BLOCKS 1\n#define BRAIN_FS_SPLIT 2
#define BRAIN_FS_STAGES 4\n#define BRAIN_FS_ENTRY brain_matmul_fp8_wgmma_swap_n64b128s2\n", include_str!("../cu/matmul_fp8_wgmma_swap.cu")),
    },

































    CudaKernel {
        name: "matmul_fp8_wgmma_swap_tma_bn136c1",
        // FP8 GEMM for 17 to 64 rows of x fed by the tensor memory accelerator (knowledge 399): x is the MMA's A operand, a tile is 136 weight rows,
        // the grid is persistent, one consumer warpgroup.
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_fp8_wgmma_swap_tma_bn136c1",
        what: "FP8 E4M3 block-scaled weight GEMM against E4M3 activations (one scale per row per 128 of K) for 17 to 64 rows of x on Hopper warpgroup tensor cores with x as the A operand, a 136-row weight tile, both copied by the tensor memory accelerator into a 8-stage ring, a persistent grid, one consumer warpgroup, the scales folded once per 128 of K; agrees with the f64 reference of the stored weights to the E4M3 resolution of its activations",
        reported: "native:matmul_fp8_wgmma_swap_tma_bn136c1",
        block_dim: 256,
        // 64 rows of x x 136 weight rows per tile; the grid is persistent (`FP8_TMA_MAX_CTAS` blocks at most).
        tile: (64, 136),
        // The ring, the barriers and the partial sums are dynamic shared memory (`fp8_wgmma_swap_tma_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_FD_BN 136\n#define BRAIN_FD_STAGES 8\n#define BRAIN_FD_ENTRY brain_matmul_fp8_wgmma_swap_tma_bn136c1\n", include_str!("../cu/fp8_tma_common.cuh"), include_str!("../cu/matmul_fp8_wgmma_swap_tma.cu")),
    },
    CudaKernel {
        name: "matmul_fp8_wgmma_swap_tma_bn144c1",
        // FP8 GEMM for 17 to 64 rows of x fed by the tensor memory accelerator (knowledge 399): x is the MMA's A operand, a tile is 144 weight rows,
        // the grid is persistent, one consumer warpgroup.
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_matmul_fp8_wgmma_swap_tma_bn144c1",
        what: "FP8 E4M3 block-scaled weight GEMM against E4M3 activations (one scale per row per 128 of K) for 17 to 64 rows of x on Hopper warpgroup tensor cores with x as the A operand, a 144-row weight tile, both copied by the tensor memory accelerator into a 8-stage ring, a persistent grid, one consumer warpgroup, the scales folded once per 128 of K; agrees with the f64 reference of the stored weights to the E4M3 resolution of its activations",
        reported: "native:matmul_fp8_wgmma_swap_tma_bn144c1",
        block_dim: 256,
        // 64 rows of x x 144 weight rows per tile; the grid is persistent (`FP8_TMA_MAX_CTAS` blocks at most).
        tile: (64, 144),
        // The ring, the barriers and the partial sums are dynamic shared memory (`fp8_wgmma_swap_tma_dynamic_shared_bytes`).
        shared_bytes: 0,
        programmatic: true,
        src: concat!("#define BRAIN_FD_BN 144\n#define BRAIN_FD_STAGES 8\n#define BRAIN_FD_ENTRY brain_matmul_fp8_wgmma_swap_tma_bn144c1\n", include_str!("../cu/fp8_tma_common.cuh"), include_str!("../cu/matmul_fp8_wgmma_swap_tma.cu")),
    },
    CudaKernel {
        name: "draw_rows_f32",
        op: Op::ArgMaxRow,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_draw_rows",
        what: "the keyed Gumbel-max draw of every logits row in one launch, a block of 1024 threads a row folding its strided slices (a second sweep for a min-p floor): the token and its log-probability, the same answer as draw_part + draw_final (two launches a pass)",
        reported: "native:draw_rows_f32",
        block_dim: 1024,
        // A block per row.
        tile: (1, 1),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/draw_rows_f32.cu"),
    },
    CudaKernel {
        name: "topk_rows_f32",
        op: Op::ArgMaxRow,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_topk_rows",
        what: "the best `cap` (column, value) candidates of every logits row in one launch, a block of 1024 threads a row keeping each thread's best untaken column (a row of at most 4096 columns, a codec codebook, sorted whole in shared memory instead): replaces `cap` rounds of argmax_part, argmax_final and topk_extract_step (three launches a candidate)",
        reported: "native:topk_rows_f32",
        block_dim: 1024,
        // A block per row.
        tile: (1, 1),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/topk_rows_f32.cu"),
    },
    CudaKernel {
        name: "silu_mul_quant_e4m3_128",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: FP8_CVT_MIN_CC,
        entry: "brain_silu_mul_quant_e4m3_128",
        what: "the SwiGLU product silu(gate) * up of fp32 rows and its E4M3 quantisation (one f32 scale, amax / 448, per 128 elements) in one pass: `quant_epilogue` and `quant_e4m3_128` without the product read back; gate and up are read at a row stride, so the halves of one fused gate|up product need no copy",
        reported: "native:silu_mul_quant_e4m3_128",
        block_dim: 256,
        // 8 warps a block, a warp per three 128-element blocks: 3072 elements per block.
        tile: (1, 3072),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(include_str!("../cu/e4m3_quant_common.cuh"), include_str!("../cu/silu_mul_quant_e4m3_128.cu")),
    },
    CudaKernel {
        name: "gate_mul_quant_e4m3_128",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: FP8_CVT_MIN_CC,
        entry: "brain_gate_mul_quant_e4m3_128",
        what: "the sigmoid output gate ctx * sigmoid(gate) of a gated attention layer and its E4M3 quantisation (one f32 scale, amax / 448, per 128 elements) in one pass, the gate read in place from the query projection's interleaved [query | gate] heads: `quant_epilogue` mode 2 and `quant_e4m3_128` without the product read back and without a copy of the gate",
        reported: "native:gate_mul_quant_e4m3_128",
        block_dim: 256,
        // 8 warps a block, a warp per 128-element block: 1024 elements per block.
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(include_str!("../cu/e4m3_quant_common.cuh"), include_str!("../cu/gate_mul_quant_e4m3_128.cu")),
    },
    CudaKernel {
        name: "qkv_split",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_qkv_split",
        what: "the rows of the one product a fused q|k|v weight makes taken apart in a single launch: the query projection (as the unfused product writes it, or de-interleaved into query values and gates), the keys and the values as dense buffers; pure copies",
        reported: "native:qkv_split",
        block_dim: 256,
        // A thread per four elements of a row.
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/qkv_split.cu"),
    },
    CudaKernel {
        name: "gqa_qk_prep",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_gqa_qk_prep",
        what: "the front half of a gated GQA attention layer over a block of rows in one pass: the query half of the projection's interleaved [query | gate] heads and the key heads, each RMS-normed with its gain (64 threads a head, the reduction order of `rmsnorm_rows`) and partially rotated; bit-identical to `concat_split` + `rmsnorm_rows` + `rope2d_partial`",
        reported: "native:gqa_qk_prep",
        block_dim: 256,
        // Four heads (64 threads each) a block.
        tile: (1, 4),
        // The 64 partial sums and the normalised channels of the four heads.
        shared_bytes: 4 * 64 * 4 + 4 * 256 * 4,
        programmatic: false,
        src: include_str!("../cu/gqa_qk_prep.cu"),
    },
    CudaKernel {
        name: "quant_e4m3_128",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: FP8_CVT_MIN_CC,
        entry: "brain_quant_e4m3_128",
        what: "fp32 activation rows to E4M3 with one f32 scale (amax / 448) per 128 elements, round-to-nearest-even and saturating: the activation operand of the FP8 tensor-core GEMM",
        reported: "native:quant_e4m3_128",
        block_dim: 256,
        // 8 warps a block, a warp per 128-element block: 1024 elements per block.
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(include_str!("../cu/e4m3_quant_common.cuh"), include_str!("../cu/quant_e4m3_128.cu")),
    },
    CudaKernel {
        name: "quant_e4m3_row",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: FP8_CVT_MIN_CC,
        entry: "brain_quant_e4m3_row",
        what: "fp32 activation rows to E4M3 with one f32 scale (amax / 448) per row, round-to-nearest-even and saturating: the activation operand of the NVFP4 tensor-core GEMM, whose accumulators are not rescaled along K",
        reported: "native:quant_e4m3_row",
        block_dim: 256,
        // A block a row.
        tile: (1, 1),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(include_str!("../cu/e4m3_quant_common.cuh"), include_str!("../cu/quant_e4m3_row.cu")),
    },
    CudaKernel {
        name: "matmul_fp8_gemv",
        // The native twin of `matmul_fp8_gemv.wgsl` (every row-capacity variant), redirected to by name by
        // `gpu_core::native_upgrade`: the decode-regime product of a stored FP8 weight.
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: (8, 0), // the shared source also holds mma.sync and cp.async kernels (sm_80)
        entry: "brain_matmul_fp8_gemv",
        what: "float-read GEMV of an FP8 E4M3 weight with block or tensor scales against up to 8 f32 activation rows: 16-byte streaming weight loads, codes decoded by integer bit moves, fused multiply-adds, warp-shuffle row sum; f32 rounding of the running sum against the WGSL tier",
        reported: "native:matmul_fp8_gemv",
        block_dim: 256,
        // 16 weight rows per block, row-tile order.
        tile: (1, 16),
        shared_bytes: 8 * 1024 * 4,
        programmatic: false,
        src: include_str!("../cu/fp8_nvfp4_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_fp8_gemv_m1",
        // The single-activation-row build of `matmul_fp8_gemv`: the decode token, with registers for a deeper load stage.
        op: Op::MatMul,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: (8, 0), // the shared source also holds mma.sync and cp.async kernels (sm_80)
        entry: "brain_matmul_fp8_gemv_m1",
        what: "the one-activation-row form of matmul_fp8_gemv: the same FP8 GEMV with a deeper stage of in-flight weight loads, f32 rounding of the running sum against the WGSL tier",
        reported: "native:matmul_fp8_gemv_m1",
        block_dim: 256,
        tile: (1, 16),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/fp8_nvfp4_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_nvfp4_gemv",
        // The native twin of `matmul_nvfp4_gemv.wgsl`: the dense NVFP4 product (the LM head, any NVFP4 projection).
        op: Op::MatMul,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: (8, 0), // the shared source also holds mma.sync and cp.async kernels (sm_80)
        entry: "brain_matmul_nvfp4_gemv",
        what: "float-read GEMV of an NVFP4 weight (E2M1 codes, E4M3 scale per 16, f32 tensor scale) against up to 8 f32 activation rows: 16-byte streaming weight loads, codes decoded by integer bit moves, four weight rows per warp against activations staged in shared memory, fused multiply-adds, warp-shuffle row sum; f32 rounding of the running sum against the WGSL tier",
        reported: "native:matmul_nvfp4_gemv",
        block_dim: 256,
        tile: (1, 32),
        shared_bytes: 8 * 1024 * 4,
        programmatic: false,
        src: include_str!("../cu/fp8_nvfp4_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_nvfp4_gemv_m1",
        // The single-activation-row build of `matmul_nvfp4_gemv`: the decode token. Each warp owns four weight rows, so one load
        // of the activations serves four rows' chunks (unblocked, the f32 activation reads were 8 bytes per weight byte).
        op: Op::MatMul,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: (8, 0), // the shared source also holds mma.sync and cp.async kernels (sm_80)
        entry: "brain_matmul_nvfp4_gemv_m1",
        what: "the one-activation-row form of matmul_nvfp4_gemv: the same NVFP4 GEMV register-blocked over four weight rows per warp so the activation chunk is read once per four rows, f32 rounding of the running sum against the WGSL tier",
        reported: "native:matmul_nvfp4_gemv_m1",
        block_dim: 256,
        tile: (1, 32),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/fp8_nvfp4_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_nvfp4_gemv_m1_xs",
        // `matmul_nvfp4_gemv_m1` with the activation row staged in shared memory once per block and transposed, so the 32
        // lanes of a warp read consecutive float4 instead of 32 lines a load; two weight rows a warp, three blocks a multiprocessor.
        op: Op::MatMul,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: (8, 0), // the shared source also holds mma.sync and cp.async kernels (sm_80)
        entry: "brain_matmul_nvfp4_gemv_m1_xs",
        what: "the one-activation-row NVFP4 GEMV with its activation row staged in shared memory, transposed for conflict-free lane reads; the same products and order as matmul_nvfp4_gemv_m1",
        reported: "native:matmul_nvfp4_gemv_m1_xs",
        block_dim: 256,
        tile: (1, 16),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/fp8_nvfp4_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_nvfp4_gemv_m2",
        // The two-activation-row build: the same register blocking, both rows' activations loaded once per chunk.
        op: Op::MatMul,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: (8, 0), // the shared source also holds mma.sync and cp.async kernels (sm_80)
        entry: "brain_matmul_nvfp4_gemv_m2",
        what: "the two-activation-row form of matmul_nvfp4_gemv: register-blocked over four weight rows per warp, f32 rounding of the running sum against the WGSL tier",
        reported: "native:matmul_nvfp4_gemv_m2",
        block_dim: 256,
        tile: (1, 32),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/fp8_nvfp4_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_nvfp4_gemv_m4",
        // Three or four activation rows: the staged build with four accumulators per weight row.
        op: Op::MatMul,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: (8, 0), // the shared source also holds mma.sync and cp.async kernels (sm_80)
        entry: "brain_matmul_nvfp4_gemv_m4",
        what: "the three-to-four-activation-row form of matmul_nvfp4_gemv: four weight rows per warp against activations staged in shared memory, f32 rounding of the running sum against the WGSL tier",
        reported: "native:matmul_nvfp4_gemv_m4",
        block_dim: 256,
        tile: (1, 32),
        shared_bytes: 4 * 1024 * 4,
        programmatic: false,
        src: include_str!("../cu/fp8_nvfp4_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_nvfp4_mma8",
        // A fused kernel asked for by name (`gpu_core::Fused::MatmulNvfp4Mma8`): no WGSL twin; the model keeps the tile decode and the
        // vendor-library product for devices that are not offered it.
        op: Op::MatMul,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: (8, 0),
        entry: "brain_matmul_nvfp4_mma8",
        what: "NVFP4 weight against up to 8 bf16 activation rows on the tensor cores: the 4-bit codes and their block scales are decoded in registers into mma.m16n8k16 operand fragments (weight rows as the 16-row dimension), eight K-slices a block meet in shared memory; no bf16 copy of the weight, f32 accumulation",
        reported: "native:matmul_nvfp4_mma8",
        block_dim: 512,
        // Weight rows per block.
        tile: (1, 64),
        shared_bytes: 2048,
        programmatic: false,
        src: include_str!("../cu/fp8_nvfp4_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_nvfp4_mma16",
        // A fused kernel asked for by name (`gpu_core::Fused::MatmulNvfp4Mma16`): no WGSL twin; the model keeps the tile decode and the
        // vendor-library product for devices that are not offered it.
        op: Op::MatMul,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: (8, 0),
        entry: "brain_matmul_nvfp4_mma16",
        what: "NVFP4 weight against up to 16 bf16 activation rows on the tensor cores: the 4-bit codes and their block scales are decoded in registers into mma.m16n8k16 operand fragments (weight rows as the 16-row dimension), eight K-slices a block meet in shared memory; no bf16 copy of the weight, f32 accumulation",
        reported: "native:matmul_nvfp4_mma16",
        block_dim: 512,
        // Weight rows per block.
        tile: (1, 64),
        shared_bytes: 4096,
        programmatic: false,
        src: include_str!("../cu/fp8_nvfp4_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_nvfp4_mma32",
        // A fused kernel asked for by name (`gpu_core::Fused::MatmulNvfp4Mma32`): no WGSL twin; the model keeps the tile decode and the
        // vendor-library product for devices that are not offered it.
        op: Op::MatMul,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: (8, 0),
        entry: "brain_matmul_nvfp4_mma32",
        what: "NVFP4 weight against up to 32 bf16 activation rows on the tensor cores: the 4-bit codes and their block scales are decoded in registers into mma.m16n8k16 operand fragments (weight rows as the 16-row dimension), eight K-slices a block meet in shared memory; no bf16 copy of the weight, f32 accumulation",
        reported: "native:matmul_nvfp4_mma32",
        block_dim: 512,
        // Weight rows per block.
        tile: (1, 64),
        shared_bytes: 8192,
        programmatic: false,
        src: include_str!("../cu/fp8_nvfp4_gemv.cu"),
    },
    CudaKernel {
        name: "matmul_nvfp4_mma64",
        // A fused kernel asked for by name (`gpu_core::Fused::MatmulNvfp4Mma64`): no WGSL twin; the model keeps the tile decode and the
        // vendor-library product for devices that are not offered it.
        op: Op::MatMul,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: (8, 0),
        entry: "brain_matmul_nvfp4_mma64",
        what: "NVFP4 weight against up to 64 bf16 activation rows on the tensor cores: the 4-bit codes and their block scales are decoded in registers into mma.m16n8k16 operand fragments (weight rows as the 16-row dimension), four K-slices a block meet in shared memory; no bf16 copy of the weight, f32 accumulation",
        reported: "native:matmul_nvfp4_mma64",
        block_dim: 256,
        // Weight rows per block.
        tile: (1, 64),
        shared_bytes: 8192,
        programmatic: false,
        src: include_str!("../cu/fp8_nvfp4_gemv.cu"),
    },
    CudaKernel {
        name: "moe_nvfp4_gemv_gather",
        // The native twin of `moe_nvfp4_gemv_gather.wgsl`: the decode regime's expert GEMV over an NVFP4 bank.
        op: Op::MoeExpertLinear,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: (8, 0), // the shared source also holds mma.sync and cp.async kernels (sm_80)
        entry: "brain_moe_nvfp4_gemv_gather",
        what: "sparse-MoE NVFP4 GEMV over a fused expert bank: each slot reads its expert's 4-bit rows with 16-byte streaming loads, f32 activations, per-expert tensor scale; f32 rounding of the running sum against the WGSL tier",
        reported: "native:moe_nvfp4_gemv_gather",
        block_dim: 256,
        // 16 weight rows of one slot per block, slot-major.
        tile: (1, 16),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/fp8_nvfp4_gemv.cu"),
    },
    CudaKernel {
        name: "moe_nvfp4_gateup_silu",
        // A fused kernel asked for by name (`gpu_core::Fused::MoeNvfp4GateUp`): no WGSL twin, the model keeps its chain of
        // two gathers and a SwiGLU for devices that are not offered it.
        op: Op::MoeExpertLinear,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: (8, 0), // the shared source also holds mma.sync and cp.async kernels (sm_80)
        entry: "brain_moe_nvfp4_gateup_silu",
        what: "the gate and up NVFP4 expert projections of each slot and silu(gate) * up in one launch: both banks stream through the same block, the activation row is read once, and the gate/up intermediates never reach memory",
        reported: "native:moe_nvfp4_gateup_silu",
        block_dim: 256,
        // 16 weight rows of one slot per block, slot-major.
        tile: (1, 16),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/fp8_nvfp4_gemv.cu"),
    },
    CudaKernel {
        name: "moe_nvfp4_dx_gather",
        // The native twin of `moe_nvfp4_dx_gather.wgsl`, redirected to by name by `gpu_core::native_upgrade`: the input
        // gradient through a frozen NVFP4 expert bank, as a training backward runs it per expert on its routed rows.
        op: Op::MoeExpertLinear,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_moe_nvfp4_dx_gather",
        what: "transposed NVFP4 expert-bank product dx[s] = W[ids[s]]^T dy[s]: a block per slot and 64 inputs, the bank rows split 32 ways over its threads with exact integer decodes and a shared-memory fold, instead of one serial fold over every row per output",
        reported: "native:moe_nvfp4_dx_gather",
        block_dim: 256,
        // 64 inputs of one slot per block, slot-major.
        tile: (1, 64),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/moe_micro_dx_gather.cu"),
    },
    CudaKernel {
        name: "moe_mxfp8_dx_gather",
        // The native twin of `moe_mxfp8_dx_gather.wgsl` (see `moe_nvfp4_dx_gather`).
        op: Op::MoeExpertLinear,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_moe_mxfp8_dx_gather",
        what: "transposed MXFP8 expert-bank product dx[s] = W[ids[s]]^T dy[s]: a block per slot and 64 inputs, the bank rows split 32 ways over its threads with exact E4M3 x E8M0 decodes and a shared-memory fold",
        reported: "native:moe_mxfp8_dx_gather",
        block_dim: 256,
        // 64 inputs of one slot per block, slot-major.
        tile: (1, 64),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/moe_micro_dx_gather.cu"),
    },
    CudaKernel {
        name: "moe_router_topk",
        // The native twin of `moe_router_topk.wgsl`, redirected to by name by `gpu_core::native_upgrade`.
        op: Op::ArgMaxRow,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_moe_router_topk",
        what: "MoE router head: softmax over the experts, the top_k largest (ties to the lower expert) renormalised or kept raw and scaled, the shared expert's sigmoid weight last; warp-shuffle reductions, the reference's selection order",
        reported: "native:moe_router_topk",
        block_dim: 256,
        // One block per row.
        tile: (1, 1),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/moe_router_topk.cu"),
    },
    CudaKernel {
        name: "moe_nvfp4_grouped",
        // The native twin of `moe_nvfp4_grouped.wgsl`, redirected to by name by `gpu_core::native_upgrade`: the prefill regime's
        // expert GEMM over an NVFP4 bank.
        op: Op::MoeExpertLinear,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: (8, 0), // the shared source also holds mma.sync and cp.async kernels (sm_80)
        entry: "brain_moe_nvfp4_grouped",
        what: "sparse-MoE NVFP4 GEMM over a fused expert bank with each expert's slots grouped: every weight chunk is loaded and decoded once and applied to up to 8 slots whose activations are staged in shared memory; fused multiply-adds, f32 rounding of the running sum against the WGSL tier",
        reported: "native:moe_nvfp4_grouped",
        block_dim: 128,
        // One tile of the router's tables (8 slots of one expert) by 64 weight rows per block, tile-major.
        tile: (1, 64),
        shared_bytes: 8 * 512 * 4 + 8 * 4,
        programmatic: false,
        src: include_str!("../cu/fp8_nvfp4_gemv.cu"),
    },
    CudaKernel {
        name: "moe_nvfp4_grouped_mma",
        // A fused kernel asked for by name (`gpu_core::Fused::MoeNvfp4GroupedMma`): the grouped NVFP4 expert GEMM on the bf16
        // tensor cores for a tier that lets products round their operands; `moe_nvfp4_grouped` stays the binary32 form.
        op: Op::MoeExpertLinear,
        weight: Dtype::F4E2M1,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: (8, 0),
        entry: "brain_moe_nvfp4_grouped_mma",
        what: "sparse-MoE NVFP4 GEMM over a fused expert bank with each expert's slots grouped, on the bf16 tensor cores: the codes and block scales decoded in registers into mma.m16n8k16 weight fragments (exact), a tile's 8 slots as the 8 columns, activations rounded to bf16, f32 accumulation, four K-slices summed in a fixed order",
        reported: "native:moe_nvfp4_grouped_mma",
        block_dim: 256,
        // One tile of the router's tables (8 slots of one expert) by 64 weight rows per block, tile-major.
        tile: (1, 64),
        shared_bytes: 4 * 64 * 8 * 4,
        programmatic: false,
        src: include_str!("../cu/fp8_nvfp4_gemv.cu"),
    },
    CudaKernel {
        name: "moe_mxfp8_grouped_mma",
        // `moe_nvfp4_grouped_mma` for an MXFP8 bank (`gpu_core::Fused::MoeMxfp8GroupedMma`).
        op: Op::MoeExpertLinear,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: (8, 0),
        entry: "brain_moe_mxfp8_grouped_mma",
        what: "sparse-MoE MXFP8 GEMM over a fused expert bank with each expert's slots grouped, on the bf16 tensor cores: the E4M3 elements and E8M0 block scales decoded in registers into mma.m16n8k16 weight fragments (exact), a tile's 8 slots as the 8 columns, activations rounded to bf16, f32 accumulation, four K-slices summed in a fixed order",
        reported: "native:moe_mxfp8_grouped_mma",
        block_dim: 256,
        tile: (1, 64),
        shared_bytes: 4 * 64 * 8 * 4,
        programmatic: false,
        src: include_str!("../cu/fp8_nvfp4_gemv.cu"),
    },
    CudaKernel {
        name: "add_rms_quant",
        // Not an operator a selector chooses an implementation of: a FUSED
        // kernel a model asks for by name (`gpu_core::Fused`), with no WGSL twin
        // to redirect. The operator and tier say what it produces - the packed
        // int8 activation of an int8 linear, after a RMSNorm - and are unique in
        // this table, so `find` can never confuse it with a matmul.
        op: Op::RmsNorm,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_add_rms_quant",
        what: "residual add + RMSNorm + per-group int8 scales + pack in one launch; 256 threads per row (the reference's 64 lanes, four threads each), bit-identical to add2 + rmsnorm_rows + max_abs_rows + quant_pack",
        reported: "native:add_rms_quant",
        block_dim: 256,
        // One block per row of x.
        tile: (1, 1),
        // 64 carried and 64 final lane sums + the 64 x 80 quantised bytes exchanged between lanes.
        shared_bytes: 4 * (64 + 64) + 64 * 80,
        programmatic: true,
        src: include_str!("../cu/add_rms_quant.cu"),
    },
    CudaKernel {
        name: "add_rms_quant_e4m3",
        // `add_rms_quant` with the E4M3 rows of the normalised activation and their scales as its outputs (knowledge 394), asked
        // for by name like it (`gpu_core::Fused::AddRmsQuantE4m3`).
        op: Op::RmsNorm,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: FP8_CVT_MIN_CC,
        entry: "brain_add_rms_quant_e4m3",
        what: "residual add + RMSNorm + E4M3 rows with one f32 scale per 128 elements in one launch (what quant_e4m3_128 makes of the stored normalised rows, bit for bit), the fp32 normalised rows stored only when asked; 256 threads per row, coalesced, a scale block a warp",
        reported: "native:add_rms_quant_e4m3",
        block_dim: 256,
        // One block per row of x.
        tile: (1, 1),
        // The eight warps' partial sums of squares.
        shared_bytes: 4 * 8,
        programmatic: true,
        src: concat!(include_str!("../cu/e4m3_quant_common.cuh"), include_str!("../cu/add_rms_quant_e4m3.cu")),
    },
    CudaKernel {
        name: "add_rms_quant_e4m3_cluster",
        // `add_rms_quant_e4m3` with each row split over a cluster of five blocks, one 1024-element span each (the cluster size is the
        // launch's, see `gpu_core::native_upgrade`).
        op: Op::RmsNorm,
        weight: Dtype::F8E4M3,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: CLUSTER_MIN_CC,
        entry: "brain_add_rms_quant_e4m3_cluster",
        what: "add_rms_quant_e4m3 with each row split over a cluster of five blocks on five SMs, one 1024-element span each, the sum of squares exchanged through the cluster's shared memory in the one-block form's order; bit-identical to the one-block form",
        reported: "native:add_rms_quant_e4m3_cluster",
        block_dim: 256,
        tile: (1, 1),
        // The squares of the block's span and the eight warps' partial sums of squares.
        shared_bytes: 16 * 256 + 4 * 8,
        programmatic: true,
        src: concat!(
            "#define BRAIN_ARE_CLUSTER 5\n#define brain_add_rms_quant_e4m3 brain_add_rms_quant_e4m3_cluster\n",
            include_str!("../cu/e4m3_quant_common.cuh"),
            include_str!("../cu/add_rms_quant_e4m3.cu")
        ),
    },
    CudaKernel {
        name: "quant_epilogue",
        // A fused kernel asked for by name, like `add_rms_quant`: the operator
        // and tier say what it produces (group scales and a packed int8
        // activation), and a fused kernel is always looked up through `get`,
        // never through `find`, which is the matmul providers' selector.
        op: Op::MaxAbsRow,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_quant_epilogue",
        what: "silu_mul / sigmoid-gate / plain producer + per-group int8 scales + pack in one launch; 1024 threads per row, inputs read at a row stride (the halves of one gate|up product in place), bit-identical to the chain it replaces",
        reported: "native:quant_epilogue",
        block_dim: 1024,
        tile: (1, 1),
        // 1024 x 18 quantised bytes exchanged between threads.
        shared_bytes: 1024 * 18,
        programmatic: true,
        src: include_str!("../cu/quant_epilogue.cu"),
    },
    CudaKernel {
        name: "quant_epilogue_cluster",
        // A fused kernel asked for by name, like `add_rms_quant`: the operator
        // and tier say what it produces (group scales and a packed int8
        // activation), and a fused kernel is always looked up through `get`,
        // never through `find`, which is the matmul providers' selector.
        op: Op::MaxAbsRow,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: CLUSTER_MIN_CC,
        entry: "brain_quant_epilogue_cluster",
        what: "quant_epilogue with each row split over a cluster of four blocks on four SMs, each quantising its own slices' groups; bit-identical to the one-block form",
        reported: "native:quant_epilogue_cluster",
        block_dim: 1024,
        tile: (1, 1),
        // 1024 x 18 quantised bytes exchanged between threads.
        shared_bytes: 1024 * 18,
        programmatic: true,
        src: concat!("#define BRAIN_QE_CLUSTER 4
#define brain_quant_epilogue brain_quant_epilogue_cluster
", include_str!("../cu/quant_epilogue.cu")),
    },
    CudaKernel {
        name: "gdn_decode",
        // A fused kernel asked for by name (see `add_rms_quant`): the whole
        // Gated DeltaNet decode step, which ends in a gated RMSNorm. Its
        // operator and tier are unique in this table.
        op: Op::RmsNorm,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_gdn_decode",
        what: "one Gated DeltaNet decode step in one launch: conv+SiLU, L2 norm, gates, delta-rule state update, gated RMSNorm; a block per key head, bit-identical to the 19-kernel WGSL chain",
        reported: "native:gdn_decode",
        block_dim: 384,
        // One block per key head.
        tile: (1, 1),
        // Per row (at most 8): q and k (128 each), three value heads' 128, and the
        // beta, decay and inverse-RMS of each of the three.
        shared_bytes: 8 * (2 * 128 * 4 + 3 * 128 * 4 + 3 * 3 * 4),
        programmatic: true,
        src: include_str!("../cu/gdn_decode.cu"),
    },
    CudaKernel {
        name: "gdn_decode_pool",
        // `gdn_decode` over a batch whose state lives as rows of two pools: a second
        // entry point of that kernel's own file, which shares its block body. A
        // fused kernel asked for by name (see `add_rms_quant`).
        op: Op::RmsNorm,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_gdn_decode_pool",
        what: "one Gated DeltaNet decode step for every sequence of a batch in one launch, updating each sequence's pool row of state and conv window in place; the single-sequence body per (key head, row), bit-identical to the 19-kernel WGSL chain",
        reported: "native:gdn_decode_pool",
        block_dim: 384,
        // One block per (key head, batch row).
        tile: (1, 1),
        // The shared body's staging, sized for `gdn_decode`'s at most 8 rows
        // (see that entry) though a pooled block walks a single one.
        shared_bytes: 8 * (2 * 128 * 4 + 3 * 128 * 4 + 3 * 3 * 4),
        programmatic: true,
        src: include_str!("../cu/gdn_decode.cu"),
    },
    CudaKernel {
        name: "gdn_decode_pool_bf16",
        // `gdn_decode_pool` for bf16 pools: a third entry point of that file, sharing its block body (templated on
        // the state's element type). A fused kernel asked for by name.
        op: Op::RmsNorm,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_gdn_decode_pool_bf16",
        what: "gdn_decode_pool over a pool that stores the state and the conv window as bf16: widened to f32 on load, every step f32, rounded to nearest even on store",
        reported: "native:gdn_decode_pool_bf16",
        block_dim: 384,
        // One block per (key head, batch row).
        tile: (1, 1),
        // The shared body's staging, sized for `gdn_decode`'s at most 8 rows
        // (see that entry) though a pooled block walks a single one.
        shared_bytes: 8 * (2 * 128 * 4 + 3 * 128 * 4 + 3 * 3 * 4),
        programmatic: true,
        src: include_str!("../cu/gdn_decode.cu"),
    },
    CudaKernel {
        name: "gdn_conv_pool",
        // The split pooled Gated DeltaNet decode (knowledge 386): `gdn_decode.cu`'s entry points, asked for by name (`gpu_core::Fused`).
        op: Op::RmsNorm,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_gdn_conv_pool",
        what: "the causal conv + SiLU of every channel of every sequence of a decode batch, one thread a channel, the windows slid in place in the pool rows; the first half of the split pooled decode, bit-identical to the fused body's conv",
        reported: "native:gdn_conv_pool",
        block_dim: 256,
        tile: (1, 256),
        shared_bytes: 0,
        programmatic: true,
        src: include_str!("../cu/gdn_decode.cu"),
    },
    CudaKernel {
        name: "gdn_conv_pool_bf16",
        // The split pooled Gated DeltaNet decode (knowledge 386): `gdn_decode.cu`'s entry points, asked for by name (`gpu_core::Fused`).
        op: Op::RmsNorm,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_gdn_conv_pool_bf16",
        what: "gdn_conv_pool over a pool that stores the conv window as bf16 (widened on load, rounded to nearest even on store)",
        reported: "native:gdn_conv_pool_bf16",
        block_dim: 256,
        tile: (1, 256),
        shared_bytes: 0,
        programmatic: true,
        src: include_str!("../cu/gdn_decode.cu"),
    },
    CudaKernel {
        name: "gdn_recur_pool",
        // The split pooled Gated DeltaNet decode (knowledge 386): `gdn_decode.cu`'s entry points, asked for by name (`gpu_core::Fused`).
        op: Op::RmsNorm,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_gdn_recur_pool",
        what: "the L2 norms, gates, delta-rule recurrence and gated norm of one value head of one sequence per 128-thread block, the state updated in place in its pool row; the second half of the split pooled decode, bit-identical to the fused body",
        reported: "native:gdn_recur_pool",
        block_dim: 128,
        tile: (1, 1),
        shared_bytes: (2 * 128 + 128) * 4 + 12,
        programmatic: true,
        src: include_str!("../cu/gdn_decode.cu"),
    },
    CudaKernel {
        name: "gdn_recur_pool_reg",
        // The split pooled Gated DeltaNet decode's recurrence for a part below compute 8.0, asked for by name (`gpu_core::Fused`); see
        // `cu/gdn_decode.cu`.
        op: Op::RmsNorm,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_gdn_recur_pool_reg",
        what: "gdn_recur_pool with each thread's state column held in registers instead of a shared tile (no cp.async, no 64 KB block), the gated norm's gate SiLU or sigmoid; bit-identical to the fused body",
        reported: "native:gdn_recur_pool_reg",
        block_dim: 128,
        tile: (1, 1),
        shared_bytes: (2 * 128 + 128) * 4 + 12,
        programmatic: true,
        src: include_str!("../cu/gdn_decode.cu"),
    },
    CudaKernel {
        name: "gdn_recur_pool_stream",
        // The streaming recurrence of the split pooled decode over an f32 pool, asked for by name (`gpu_core::Fused`); see `cu/gdn_decode.cu`.
        op: Op::RmsNorm,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BULK_COPY_MIN_CC,
        entry: "brain_gdn_recur_pool_stream",
        what: "the L2 norms, gates, delta-rule recurrence and gated norm of one value head of one sequence per 128-thread block over an f32 state pool built for the memory roof: the state tile arrives by one bulk copy, a thread owns two adjacent columns over half the rows, one bulk store returns it; agrees with the exact body to f32 reassociation",
        reported: "native:gdn_recur_pool_stream",
        block_dim: 128,
        tile: (1, 1),
        shared_bytes: 2 * 128 * 4 + 128 * 4 + 2 * 4 + 2 * 4 + 2 * 2 * 64 * 8 + 8 * 8,
        programmatic: true,
        src: include_str!("../cu/gdn_decode.cu"),
    },
    CudaKernel {
        name: "gdn_recur_pool_bf16",
        // The split pooled Gated DeltaNet decode (knowledge 386): `gdn_decode.cu`'s entry points, asked for by name (`gpu_core::Fused`).
        op: Op::RmsNorm,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_gdn_recur_pool_bf16",
        what: "gdn_recur_pool over a pool that stores the state as bf16 (widened on load, rounded to nearest even on store)",
        reported: "native:gdn_recur_pool_bf16",
        block_dim: 128,
        tile: (1, 1),
        shared_bytes: (2 * 128 + 128) * 4 + 12,
        programmatic: true,
        src: include_str!("../cu/gdn_decode.cu"),
    },
    CudaKernel {
        name: "gdn_decode_pool_wide",
        // The wide pooled decode over bf16 pools, asked for by name (`gpu_core::Fused`); see `cu/gdn_decode.cu`.
        op: Op::RmsNorm,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_gdn_decode_pool_wide",
        what: "the pooled decode step built for occupancy: a pair of lanes shares each state column (64 registers a thread), the contractions fold with one shuffle, the norm sums by warp tree, fused multiply-adds; agrees with the exact body to f32 reassociation",
        reported: "native:gdn_decode_pool_wide",
        block_dim: 512,
        // One block per (key head, batch row).
        tile: (1, 1),
        // The shared body's staging, sized for `gdn_decode`'s at most 8 rows
        // (see that entry) though a pooled block walks a single one.
        shared_bytes: 2 * 128 * 4 + 2 * 128 * 4 + 2 * 4 + 2 * 4 + 2 * 8 * 4,
        programmatic: true,
        src: include_str!("../cu/gdn_decode.cu"),
    },
    CudaKernel {
        name: "gdn_decode_pool_wide_bf16",
        // The wide pooled decode over bf16 pools, asked for by name (`gpu_core::Fused`); see `cu/gdn_decode.cu`.
        op: Op::RmsNorm,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_gdn_decode_pool_wide_bf16",
        what: "the pooled decode step built for occupancy: a pair of lanes shares each state column (64 registers a thread), the contractions fold with one shuffle, the norm sums by warp tree, fused multiply-adds; agrees with the exact body to f32 reassociation (bf16 pools)",
        reported: "native:gdn_decode_pool_wide_bf16",
        block_dim: 512,
        // One block per (key head, batch row).
        tile: (1, 1),
        // The shared body's staging, sized for `gdn_decode`'s at most 8 rows
        // (see that entry) though a pooled block walks a single one.
        shared_bytes: 2 * 128 * 4 + 2 * 128 * 4 + 2 * 4 + 2 * 4 + 2 * 8 * 4,
        programmatic: true,
        src: include_str!("../cu/gdn_decode.cu"),
    },
    CudaKernel {
        name: "gdn_decode_pool_stream_bf16",
        // The streaming pooled decode over bf16 pools, asked for by name (`gpu_core::Fused`); see `cu/gdn_decode.cu`.
        op: Op::RmsNorm,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BULK_COPY_MIN_CC,
        entry: "brain_gdn_decode_pool_stream_bf16",
        what: "the pooled decode step over bf16 pools built for the memory roof: a block a (key head, sequence), the block's state tiles arrive by bulk copy while the conv and gates run, a thread owns two adjacent state columns over half the rows; agrees with the exact body to f32 reassociation and bf16 storage rounding",
        reported: "native:gdn_decode_pool_stream_bf16",
        block_dim: 384,
        // One block per (key head, batch row).
        tile: (1, 1),
        shared_bytes: 2 * 128 * 4 + 3 * 128 * 4 + 3 * 2 * 4 + 3 * 2 * 4 + 8 + 2 * 3 * 2 * 64 * 8,
        programmatic: true,
        src: include_str!("../cu/gdn_decode.cu"),
    },
    CudaKernel {
        name: "gdn_verify_pool_stream_bf16",
        // The speculative verify form of `gdn_decode_pool_stream_bf16` (the same body over a row loop), asked for by name
        // (`gpu_core::Fused`); see `cu/gdn_decode.cu`.
        op: Op::RmsNorm,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BULK_COPY_MIN_CC,
        entry: "brain_gdn_verify_pool_stream_bf16",
        what: "up to 8 consecutive streaming Gated DeltaNet decode steps for every sequence of a batch over bf16 pools in one launch, the state tile and conv window rounded to bf16 after every row exactly as the plain streaming decode does, f32 snapshots after every row but the last; each row bit-identical to the plain step",
        reported: "native:gdn_verify_pool_stream_bf16",
        block_dim: 384,
        // One block per (key head, sequence).
        tile: (1, 1),
        shared_bytes: 2 * 128 * 4 + 3 * 128 * 4 + 3 * 2 * 4 + 3 * 2 * 4 + 8 + 2 * 3 * 2 * 64 * 8,
        programmatic: true,
        src: include_str!("../cu/gdn_decode.cu"),
    },
    CudaKernel {
        name: "gdn_verify_pool",
        // The speculative verify form of `gdn_decode_pool`: a third entry point
        // of that kernel's file. A fused kernel asked for by name (see
        // `add_rms_quant`).
        op: Op::RmsNorm,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_gdn_verify_pool",
        what: "up to 8 consecutive Gated DeltaNet decode steps for every sequence of a batch in one launch, each sequence from its pool row, snapshotting the state and conv window after every row but the last so a rejected tail can be undone; the same body as gdn_decode_pool, bit-identical to repeated single steps",
        reported: "native:gdn_verify_pool",
        block_dim: 384,
        // One block per (key head, sequence).
        tile: (1, 1),
        shared_bytes: 8 * (2 * 128 * 4 + 3 * 128 * 4 + 3 * 3 * 4),
        programmatic: true,
        src: include_str!("../cu/gdn_decode.cu"),
    },
    CudaKernel {
        name: "gdn_conv_verify_pool",
        // The split speculative verify (`gdn_decode.cu`): asked for by name (`gpu_core::Fused`).
        op: Op::RmsNorm,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_gdn_conv_verify_pool",
        what: "the causal conv + SiLU of every channel of every row of a speculative verify step, one thread a (sequence, channel) taking the sequence's rows in order, the window snapshotted after every row but the last; the first half of the split verify, bit-identical to the fused body",
        reported: "native:gdn_conv_verify_pool",
        block_dim: 256,
        tile: (1, 1),
        shared_bytes: 0,
        programmatic: true,
        src: include_str!("../cu/gdn_decode.cu"),
    },
    CudaKernel {
        name: "gdn_recur_verify_pool",
        // The split speculative verify (`gdn_decode.cu`): asked for by name (`gpu_core::Fused`).
        op: Op::RmsNorm,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_gdn_recur_verify_pool",
        what: "the L2 norms, gates, delta-rule recurrence and gated norm of every row of one value head of one sequence per 128-thread block, the state tile in shared memory, a snapshot of the tile after every row but the last; the second half of the split verify, bit-identical to the fused body",
        reported: "native:gdn_recur_verify_pool",
        block_dim: 128,
        tile: (1, 1),
        shared_bytes: (2 * 128 + 128) * 4 + 12,
        programmatic: true,
        src: include_str!("../cu/gdn_decode.cu"),
    },
    CudaKernel {
        name: "gdn_recur_verify_pool_stream",
        // The speculative verify form of `gdn_recur_pool_stream` (the same body over a row loop), asked for by name (`gpu_core::Fused`).
        op: Op::RmsNorm,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BULK_COPY_MIN_CC,
        entry: "brain_gdn_recur_verify_pool_stream",
        what: "up to 8 consecutive streaming recurrence steps of one value head of one sequence per 128-thread block over an f32 state pool, the tile resident in shared memory throughout, f32 snapshots of the tile after every row but the last; each row bit-identical to the plain streaming step",
        reported: "native:gdn_recur_verify_pool_stream",
        block_dim: 128,
        tile: (1, 1),
        shared_bytes: 2 * 128 * 4 + 128 * 4 + 2 * 4 + 2 * 4 + 2 * 2 * 64 * 8 + 8 * 8,
        programmatic: true,
        src: include_str!("../cu/gdn_decode.cu"),
    },
    CudaKernel {
        name: "gdn_commit_pool",
        // Restores the snapshot `gdn_verify_pool` took of the last accepted row.
        op: Op::RmsNorm,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_gdn_commit_pool",
        what: "copies, for each sequence that rejected speculated rows, the snapshot of its last accepted row's recurrent state and conv window back over its pool row; a block per 4096-element tile per sequence",
        reported: "native:gdn_commit_pool",
        block_dim: 256,
        tile: (1, 1),
        shared_bytes: 0,
        programmatic: true,
        src: include_str!("../cu/gdn_decode.cu"),
    },
    CudaKernel {
        name: "gdn_commit_pool_bf16",
        // `gdn_commit_pool` over bf16 pools: the f32 snapshot is narrowed on the way back.
        op: Op::RmsNorm,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_gdn_commit_pool_bf16",
        what: "copies, for each sequence that rejected speculated rows, the snapshot of its last accepted row's recurrent state and conv window back over its bf16 pool row (narrowed exactly); a block per 4096-element tile per sequence",
        reported: "native:gdn_commit_pool_bf16",
        block_dim: 256,
        tile: (1, 1),
        shared_bytes: 0,
        programmatic: true,
        src: include_str!("../cu/gdn_decode.cu"),
    },
    CudaKernel {
        name: "gqa_decode_prep",
        // A fused kernel asked for by name (see `add_rms_quant`); the operator
        // and tier are unique in this table.
        op: Op::PagedAttention,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_gqa_decode_prep",
        what: "gated-attention decode prep in one launch, for every row of a batch: value-and-gate split, per-head QK RMSNorm, partial rotary, KV append; a block per head per row, bit-identical to the 8-kernel WGSL chain",
        reported: "native:gqa_decode_prep",
        block_dim: 256,
        // One block per head per row (query heads, then key heads).
        tile: (1, 1),
        // The head's 512 staged values, the norm's 64 partial sums and the shared inverse norm.
        shared_bytes: 512 * 4 + 64 * 4 + 4,
        programmatic: true,
        src: include_str!("../cu/gqa_decode_prep.cu"),
    },
    CudaKernel {
        name: "gqa_decode_prep_i8",
        // `gqa_decode_prep` for the int8 KV tier: the same body ending in `paged_kv_append_i8_clipped_batched`'s own arithmetic
        // (knowledge 386). A fused kernel asked for by name.
        op: Op::PagedAttention,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_gqa_decode_prep_i8",
        what: "gated-attention decode prep in one launch for an int8 KV tier, for every row of a batch: value-and-gate split, per-head QK RMSNorm, partial rotary, clipped per-head int8 append of K and V; a block per head per row, bit-identical to the 8-kernel WGSL chain",
        reported: "native:gqa_decode_prep_i8",
        block_dim: 256,
        // One block per head per row (query heads, then key heads).
        tile: (1, 1),
        // The head's 512 staged values, the norm's 64 partial sums, its rotated K and V, the maxima and the shared inverse norm.
        shared_bytes: 512 * 4 + 64 * 4 + 4 + 2 * 512 * 4 + 16 * 4,
        programmatic: true,
        src: include_str!("../cu/gqa_decode_prep.cu"),
    },
    CudaKernel {
        name: "conv2d_fwd_f32",
        // Redirected to by name from the WGSL `conv2d` (`gpu_core::native_upgrade`);
        // `Op::Conv2d`'s selector arm belongs to a different call site
        // (`vae::blocks`), so `find` must never offer this for it.
        op: Op::Conv2d,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_conv2d_fwd",
        what: "dense fp32 conv2d forward (NCHW, any K/stride/pad) as an implicit GEMM; 16/32/64-channel x 128-position tile, double-buffered 16-deep k slices, register block, explicit FMA",
        reported: "native:conv2d_fwd_f32",
        block_dim: 256,
        // Up to 64 output channels (16 or 32 for narrower layers) x 128 positions.
        tile: (64, 128),
        // Two A slices of 16 x (64 + 4) and two B slices of 16 x 128 floats.
        shared_bytes: (2 * 16 * (64 + 4) + 2 * 16 * 128) * 4,
        programmatic: false,
        src: include_str!("../cu/conv2d_f32.cu"),
    },
    CudaKernel {
        name: "conv2d_bias_fwd_f32",
        // Redirected to by name from the WGSL `conv_bias` and `conv_bias_reg`.
        op: Op::Conv2d,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_conv2d_bias_fwd",
        what: "conv2d_fwd_f32 with a per-output-channel bias added to the finished sum (the conv_bias contract)",
        reported: "native:conv2d_bias_fwd_f32",
        block_dim: 256,
        tile: (64, 128),
        shared_bytes: (2 * 16 * (64 + 4) + 2 * 16 * 128) * 4,
        programmatic: false,
        src: include_str!("../cu/conv2d_f32.cu"),
    },
    CudaKernel {
        name: "conv2d_fwd3x3_f32",
        // Redirected to by name from the WGSL `conv2d` for a 3x3, stride-1,
        // pad-1 conv at least 64 channels wide; every other shape keeps
        // `conv2d_fwd_f32`.
        op: Op::Conv2d,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_conv2d_fwd3x3",
        what: "dense fp32 3x3 stride-1 pad-1 conv2d forward as a direct convolution: 64 channels x a 16x16 patch per block, the input slice staged once with its halo, 8x8 register block, bit-identical to conv2d_fwd_f32",
        reported: "native:conv2d_fwd3x3_f32",
        block_dim: 256,
        // 64 output channels x 256 output positions (a 16 x 16 patch).
        tile: (64, 256),
        // Two stages of a 4 x 18 x 20 input slice and 36 x 68 weights.
        shared_bytes: 2 * (4 * 18 * 20 + 4 * 9 * 68) * 4,
        programmatic: false,
        src: include_str!("../cu/conv2d_f32.cu"),
    },
    CudaKernel {
        name: "conv2d_bias_fwd3x3_f32",
        // Redirected to by name from the WGSL `conv_bias` and `conv_bias_reg`
        // at the shapes `conv2d_fwd3x3_f32` serves.
        op: Op::Conv2d,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_conv2d_bias_fwd3x3",
        what: "conv2d_fwd3x3_f32 with a per-output-channel bias added to the finished sum (the conv_bias contract)",
        reported: "native:conv2d_bias_fwd3x3_f32",
        block_dim: 256,
        tile: (64, 256),
        shared_bytes: 2 * (4 * 18 * 20 + 4 * 9 * 68) * 4,
        programmatic: false,
        src: include_str!("../cu/conv2d_f32.cu"),
    },
    CudaKernel {
        name: "conv2d_act_fwd_f32",
        // Redirected to by name from the WGSL `conv_act` and `conv_act_reg` (one
        // uniform and binding set: the conv's ten words and the activation
        // selector, `x`, `w`, the BatchNorm-eval `sb`, `y`).
        op: Op::Conv2d,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_conv2d_act_fwd",
        what: "conv2d_fwd_f32 through the per-channel affine of a folded BatchNorm and an activation (identity, ReLU, SiLU or sigmoid) on the finished sum (the conv_act contract)",
        reported: "native:conv2d_act_fwd_f32",
        block_dim: 256,
        tile: (64, 128),
        shared_bytes: (2 * 16 * (64 + 4) + 2 * 16 * 128) * 4,
        programmatic: false,
        src: include_str!("../cu/conv2d_f32.cu"),
    },
    CudaKernel {
        name: "conv2d_act_fwd3x3_f32",
        // Redirected to by name from the same WGSL slots at the shapes
        // `conv2d_fwd3x3_f32` serves.
        op: Op::Conv2d,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_conv2d_act_fwd3x3",
        what: "conv2d_fwd3x3_f32 through the per-channel affine of a folded BatchNorm and an activation on the finished sum (the conv_act contract)",
        reported: "native:conv2d_act_fwd3x3_f32",
        block_dim: 256,
        tile: (64, 256),
        shared_bytes: 2 * (4 * 18 * 20 + 4 * 9 * 68) * 4,
        programmatic: false,
        src: include_str!("../cu/conv2d_f32.cu"),
    },
    CudaKernel {
        name: "conv2d_dx_f32",
        op: Op::Conv2dBackward,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_conv2d_dx",
        what: "dense fp32 conv2d input gradient as an implicit GEMM per stride class (only the live taps of each (h mod s, w mod s) class are gathered); the forward's tile and register block",
        reported: "native:conv2d_dx_f32",
        block_dim: 256,
        // Up to 64 input channels x 128 positions of one stride class.
        tile: (64, 128),
        shared_bytes: (2 * 16 * (64 + 4) + 2 * 16 * 128) * 4,
        programmatic: false,
        src: include_str!("../cu/conv2d_f32.cu"),
    },
    CudaKernel {
        name: "conv2d_dw_partial_f32",
        op: Op::Conv2dBackward,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_conv2d_dw_partial",
        what: "dense fp32 conv2d weight gradient as an implicit GEMM over a slice of the output positions; 16/32/64 x 64 tile, 32 positions staged per iteration, partial sums to scratch (or straight into dw for one slice)",
        reported: "native:conv2d_dw_partial_f32",
        block_dim: 256,
        // Up to 64 output channels x 64 weight columns (ci, kh, kw).
        tile: (64, 64),
        // Two A slices of 32 x (64 + 4) and two B slices of 32 x (64 + 4) floats.
        shared_bytes: (2 * 32 * (64 + 4) + 2 * 32 * (64 + 4)) * 4,
        programmatic: false,
        src: include_str!("../cu/conv2d_f32.cu"),
    },
    CudaKernel {
        name: "conv2d_gd_fwd_f32",
        // Redirected to by name from the WGSL `conv2d_gd` and `conv2d_gd_reg` at the depthwise shapes it serves.
        op: Op::Conv2d,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_conv2d_gd_fwd",
        what: "fp32 depthwise conv2d forward (groups == channels, K up to 7, any stride, padding and dilation): a block owns 256 output positions of one (image, channel) plane, a thread one position, taps summed in ascending (kh, kw)",
        reported: "native:conv2d_gd_fwd_f32",
        block_dim: 256,
        // One (image, channel) plane of 256 positions.
        tile: (1, 256),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/conv2d_f32.cu"),
    },
    CudaKernel {
        name: "conv2d_fwd_splitk_f32",
        op: Op::Conv2d,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_conv2d_fwd_splitk",
        what: "conv2d_fwd_f32 over one run of whole 16-deep slices of the reduction per block group, each run's partial sums to its own plane of scratch (conv2d_act_reduce_f32 adds them): a small map's few output tiles become several waves of blocks",
        reported: "native:conv2d_fwd_splitk_f32",
        block_dim: 256,
        tile: (64, 128),
        shared_bytes: (2 * 16 * (64 + 4) + 2 * 16 * 128) * 4,
        programmatic: false,
        src: include_str!("../cu/conv2d_f32.cu"),
    },
    CudaKernel {
        name: "conv2d_act_reduce_f32",
        op: Op::Conv2d,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_conv2d_act_reduce",
        what: "adds the split forward's per-run partial sums in ascending run order (deterministic, no atomics) through the BatchNorm-eval affine and the activation of the conv_act contract",
        reported: "native:conv2d_act_reduce_f32",
        block_dim: 256,
        tile: (1, 256),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/conv2d_f32.cu"),
    },
    CudaKernel {
        name: "conv2d_i8_quant",
        op: Op::Conv2d,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: DP4A_MIN_CC,
        entry: "brain_conv_i8_quant",
        what: "packs an fp32 NCHW activation into channels-last int8 words (four channels a word) with one symmetric per-tensor scale: the input of conv2d_i8_fwd",
        reported: "native:conv2d_i8_quant",
        block_dim: 256,
        tile: (1, 256),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/conv2d_i8.cu"),
    },
    CudaKernel {
        name: "conv2d_i8_fwd",
        op: Op::Conv2d,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: DP4A_MIN_CC,
        entry: "brain_conv_i8_fwd",
        what: "dense int8 conv2d forward (dp4a implicit GEMM over channels-last words, Cin a multiple of 16) with the dequantising BatchNorm-eval affine and the activation of conv_act in the epilogue; 32 or 64 channels x 128 or 64 positions a block, 4x4 dp4a accumulators a thread",
        reported: "native:conv2d_i8_fwd",
        block_dim: 256,
        tile: (64, 64),
        shared_bytes: 2 * 16 * (36 + 132) * 4,
        programmatic: false,
        src: include_str!("../cu/conv2d_i8.cu"),
    },
    CudaKernel {
        name: "conv2d_i8_fwd_splitk",
        op: Op::Conv2d,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: DP4A_MIN_CC,
        entry: "brain_conv_i8_fwd_splitk",
        what: "conv2d_i8_fwd over one run of whole 16-word chunks of the reduction per block group, each run's exact int32 sums to its own plane of scratch (conv2d_i8_reduce adds them)",
        reported: "native:conv2d_i8_fwd_splitk",
        block_dim: 256,
        tile: (64, 64),
        shared_bytes: 2 * 16 * (36 + 132) * 4,
        programmatic: false,
        src: include_str!("../cu/conv2d_i8.cu"),
    },
    CudaKernel {
        name: "conv2d_i8_reduce",
        op: Op::Conv2d,
        weight: Dtype::I8,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: DP4A_MIN_CC,
        entry: "brain_conv_i8_reduce",
        what: "adds the split int8 forward's per-run int32 partial sums (exact, so order-free; no atomics) through the dequantising affine and the activation of the conv_act contract",
        reported: "native:conv2d_i8_reduce",
        block_dim: 256,
        tile: (1, 256),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/conv2d_i8.cu"),
    },
    CudaKernel {
        name: "conv2d_gd_dw_f32",
        // Redirected to by name from the WGSL `conv2d_gd_dw` (the weight gradient of a grouped or dilated conv).
        op: Op::Conv2dBackward,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_conv2d_gd_dw",
        what: "fp32 weight gradient of a grouped or dilated conv2d (K up to 7; a depthwise layer is one input channel a group): one block per filter, 256 threads striding the batch's output positions with the K x K sums in registers, a fixed-order warp and block reduction",
        reported: "native:conv2d_gd_dw_f32",
        block_dim: 256,
        // One block per (output channel, group-local input channel) filter.
        tile: (1, 1),
        shared_bytes: 8 * 49 * 4,
        programmatic: false,
        src: include_str!("../cu/conv2d_f32.cu"),
    },
    CudaKernel {
        name: "conv2d_dw_reduce_f32",
        op: Op::Conv2dBackward,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_conv2d_dw_reduce",
        what: "folds the weight gradient's per-slice partial sums into dw in ascending slice order (deterministic, no atomics)",
        reported: "native:conv2d_dw_reduce_f32",
        block_dim: 256,
        tile: (1, 256),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/conv2d_f32.cu"),
    },
    CudaKernel {
        name: "bn_stats_f32",
        // Redirected to by name from the WGSL `bn_stats` (`gpu_core::native_upgrade`).
        op: Op::BatchNormReduce,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_bn_stats",
        what: "BatchNorm batch mean and population variance of an NCHW channel: one 512-thread block per channel, coalesced 16-byte loads, two passes, fixed-order tree reduction",
        reported: "native:bn_stats_f32",
        block_dim: 512,
        // One block per channel.
        tile: (1, 1),
        // The warp partials and the block total, two floats each.
        shared_bytes: (512 / 32 + 1) * 8,
        programmatic: false,
        src: include_str!("../cu/bn_f32.cu"),
    },
    CudaKernel {
        name: "bn_dstats_f32",
        op: Op::BatchNormReduce,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_bn_dstats",
        what: "BatchNorm backward sums of an NCHW channel (sum dy, sum dy*xhat) into the packed bp layout: one 512-thread block per channel",
        reported: "native:bn_dstats_f32",
        block_dim: 512,
        tile: (1, 1),
        shared_bytes: (512 / 32 + 1) * 8,
        programmatic: false,
        src: include_str!("../cu/bn_f32.cu"),
    },
    CudaKernel {
        name: "bn_dgamma_f32",
        op: Op::BatchNormReduce,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_bn_dgamma",
        what: "BatchNorm gamma gradient (dgamma += sum dy*xhat) of an NCHW channel: one 512-thread block per channel",
        reported: "native:bn_dgamma_f32",
        block_dim: 512,
        tile: (1, 1),
        shared_bytes: (512 / 32 + 1) * 8,
        programmatic: false,
        src: include_str!("../cu/bn_f32.cu"),
    },
    CudaKernel {
        name: "bn_train_f32",
        op: Op::BatchNormReduce,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_bn_train",
        what: "BatchNorm train-mode normalisation of an NCHW map: a block per run of one (n, c) plane, channel constants once per thread, 16-byte accesses; bit-identical to bn_train",
        reported: "native:bn_train_f32",
        block_dim: 256,
        // 1024 elements of one plane per block.
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/bn_elem_f32.cu"),
    },
    CudaKernel {
        name: "gn_apply_f32",
        // Redirected to by name from the WGSL `gn_apply` (`gpu_core::native_upgrade`).
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_gn_apply",
        what: "GroupNorm apply over an NCHW map from per-(n, group) mean and rstd: a block per run of one (n, c) plane, its group decoded once, 16-byte accesses; bit-identical to gn_apply",
        reported: "native:gn_apply_f32",
        block_dim: 256,
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/bn_elem_f32.cu"),
    },
    CudaKernel {
        name: "bn_dx_f32",
        op: Op::BatchNormReduce,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_bn_dx",
        what: "BatchNorm input gradient of an NCHW map from bn_dstats' packed sums: a block per run of one (n, c) plane; bit-identical to bn_dx",
        reported: "native:bn_dx_f32",
        block_dim: 256,
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/bn_elem_f32.cu"),
    },
    CudaKernel {
        name: "concat_split_f32",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_concat_split",
        what: "a channel window of an NCHW map, copied plane by plane (a block per run of one plane, 16-byte accesses); bit-identical to concat_split",
        reported: "native:concat_split_f32",
        block_dim: 256,
        // 1024 elements of one plane per block.
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: true,
        src: include_str!("../cu/plumb_f32.cu"),
    },
    CudaKernel {
        name: "chan_place_f32",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_chan_place",
        what: "an NCHW map written into a channel window of a wider one, plane by plane; bit-identical to chan_place",
        reported: "native:chan_place_f32",
        block_dim: 256,
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/plumb_f32.cu"),
    },
    CudaKernel {
        name: "concat2_f32",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_concat2",
        what: "two NCHW maps concatenated along channels, plane by plane; bit-identical to concat2",
        reported: "native:concat2_f32",
        block_dim: 256,
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/plumb_f32.cu"),
    },
    CudaKernel {
        name: "bias_add_f32",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_bias_add",
        what: "bias add in place over rows of a width that is a whole number of vectors, four elements a thread with 16-byte accesses; bit-identical to bias_add",
        reported: "native:bias_add_f32",
        block_dim: 256,
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/elementwise_f32.cu"),
    },
    CudaKernel {
        name: "add2_f32",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_add2",
        what: "a + b over a flat array, four elements a thread with 16-byte accesses; bit-identical to add2",
        reported: "native:add2_f32",
        block_dim: 256,
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/elementwise_f32.cu"),
    },
    CudaKernel {
        name: "mul_f32",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_mul",
        what: "a * b over a flat array, four elements a thread with 16-byte accesses; bit-identical to mul",
        reported: "native:mul_f32",
        block_dim: 256,
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/elementwise_f32.cu"),
    },
    CudaKernel {
        name: "splice_add_f32",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_splice_add",
        what: "a compact block accumulated into dst from a flat offset, four elements a thread with 16-byte accesses; bit-identical to splice_add",
        reported: "native:splice_add_f32",
        block_dim: 256,
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/elementwise_f32.cu"),
    },
    CudaKernel {
        name: "splice_f32",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_splice",
        what: "a compact block copied over dst from a flat offset, four elements a thread with 16-byte accesses; bit-identical to splice",
        reported: "native:splice_f32",
        block_dim: 256,
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/elementwise_f32.cu"),
    },
    CudaKernel {
        name: "gelu_erf_f32",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_gelu_erf",
        what: "exact erf GELU over a flat array, four elements a thread with 16-byte accesses; bit-identical to gelu_erf",
        reported: "native:gelu_erf_f32",
        block_dim: 256,
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/elementwise_f32.cu"),
    },
    CudaKernel {
        name: "silu_f32",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_silu_fwd",
        what: "SiLU over a flat array, four elements a thread with 16-byte accesses; bit-identical to silu",
        reported: "native:silu_f32",
        block_dim: 256,
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/plumb_f32.cu"),
    },
    CudaKernel {
        name: "silu_bwd_f32",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_silu_bwd",
        what: "SiLU's input gradient over a flat array, four elements a thread with 16-byte accesses; bit-identical to silu_bwd",
        reported: "native:silu_bwd_f32",
        block_dim: 256,
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/plumb_f32.cu"),
    },
    CudaKernel {
        name: "bn_dbeta_f32",
        op: Op::BatchNormReduce,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_bn_dbeta",
        what: "BatchNorm beta gradient (dbeta += sum dy) of an NCHW channel: one 512-thread block per channel",
        reported: "native:bn_dbeta_f32",
        block_dim: 512,
        tile: (1, 1),
        shared_bytes: (512 / 32 + 1) * 8,
        programmatic: false,
        src: include_str!("../cu/bn_f32.cu"),
    },
    CudaKernel {
        name: "cast_f32_bf16",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_cast_f32_bf16",
        what: "fp32 to packed bf16, round-to-nearest-even, four elements a thread with 16-byte loads: the activation operand of a tensor-core GEMM",
        reported: "native:cast_f32_bf16",
        block_dim: 256,
        // 1024 elements per block.
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/cast_f32_bf16.cu"),
    },
    CudaKernel {
        name: "cast_bf16_f32",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_cast_bf16_f32",
        what: "packed bf16 to fp32 (exact), four elements a thread: the few rows of a bf16 activation that a kernel with only an fp32 form reads",
        reported: "native:cast_bf16_f32",
        block_dim: 256,
        // 1024 elements per block.
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/cast_bf16_f32.cu"),
    },
    CudaKernel {
        name: "weight_dequant_bf16",
        op: Op::Elementwise,
        weight: Dtype::BF16,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_weight_dequant_bf16",
        what: "a window of rows of any packed weight tier (bf16, f16, int8, int4, NF4, FP8 E4M3/E5M2, NVFP4, MXFP4, MXFP8, Q4_K/Q5_K/Q6_K) decoded to a bf16 scratch for a tensor-core GEMM, a thread per eight weights",
        reported: "native:weight_dequant_bf16",
        block_dim: 256,
        // 256 threads of eight weights (2048 weights) per block.
        tile: (1, 256),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/weight_dequant_bf16.cu"),
    },
    CudaKernel {
        name: "gdn_chunk_loop_train_f32",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        // Asked for by name: the training forward is the same operator and tier as
        // the inference loop, which `find` keeps resolving.
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_gdn_chunk_loop_train_f32",
        what: "gdn_chunk_loop_f32 plus the training histories (the state entering every chunk and each row's decay scale) the backward sweep reads, in the same single launch",
        reported: "native:gdn_chunk_loop_train_f32",
        block_dim: 128,
        tile: (64, 32),
        shared_bytes: (128 * 32 + 64 * 32 + 32 * 129) * 4,
        programmatic: false,
        src: include_str!("../cu/gdn_chunk_loop_f32.cu"),
    },
    CudaKernel {
        name: "gdn_bwd_sweep_f32",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        // Asked for by name: the backward of the recurrence is a different operator
        // from the loop `find` resolves.
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_gdn_bwd_sweep_f32",
        what: "the reverse sweep of Gated DeltaNet's across-chunk recurrence in one launch: one block per head keeps the running state gradient in shared memory across all chunks (dynamic shared memory, opted in)",
        reported: "native:gdn_bwd_sweep_f32",
        block_dim: 512,
        // One block per head; the whole 128 x 128 state gradient lives in it.
        tile: (64, 128),
        // Everything is dynamic: see `GDN_BWD_SWEEP_DYNAMIC_SHARED_BYTES`.
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/gdn_bwd_sweep_f32.cu"),
    },
    CudaKernel {
        name: "attn_softmax_fwd",
        op: Op::Softmax,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_attn_softmax_fwd",
        what: "causal softmax of one query block's fp32 scores into bf16 probabilities and the row log-sum-exp, a block per (head, row)",
        reported: "native:attn_softmax_fwd",
        block_dim: 256,
        // One block per row.
        tile: (1, 1),
        shared_bytes: 8 * 4,
        programmatic: false,
        src: include_str!("../cu/attn_softmax_f32.cu"),
    },
    CudaKernel {
        name: "attn_dscore",
        op: Op::Softmax,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_attn_dscore",
        what: "attention score gradient p * (dp - D) * scale and the rebuilt probabilities as bf16, from fp32 scores and the saved log-sum-exp",
        reported: "native:attn_dscore",
        block_dim: 256,
        // One block per row.
        tile: (1, 1),
        shared_bytes: 8 * 4,
        programmatic: false,
        src: include_str!("../cu/attn_softmax_f32.cu"),
    },
    CudaKernel {
        name: "attn_rowdot",
        op: Op::Softmax,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_attn_rowdot",
        what: "per-row dot product of two fp32 matrices (D = rowsum(dO * O) of attention's backward), a block per row",
        reported: "native:attn_rowdot",
        block_dim: 256,
        // One block per row.
        tile: (1, 1),
        shared_bytes: 8 * 4,
        programmatic: false,
        src: include_str!("../cu/attn_softmax_f32.cu"),
    },
    CudaKernel {
        name: "ce_stats_f32",
        op: Op::Softmax,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_ce_stats",
        what: "per-row max and sum of exp(logit - max) for the cross-entropy backward, a 256-thread block per row instead of a thread per row; the sum is reassociated",
        reported: "native:ce_stats_f32",
        block_dim: 256,
        // One block per row.
        tile: (1, 1),
        shared_bytes: 8 * 4,
        programmatic: false,
        src: include_str!("../cu/ce_stats_f32.cu"),
    },
    CudaKernel {
        name: "gdn_state_decay_bwd_dscale_f32",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_gdn_state_decay_bwd_dscale",
        what: "the decay-scale gradient of Gated DeltaNet's state update (a dot product over a head's [dk, dv] state), a 256-thread block per head instead of one thread; the sum is reassociated",
        reported: "native:gdn_state_decay_bwd_dscale_f32",
        block_dim: 256,
        // One block per head.
        tile: (1, 1),
        shared_bytes: 8 * 4,
        programmatic: false,
        src: include_str!("../cu/gdn_state_decay_bwd_dscale_f32.cu"),
    },
    // ---- t-gdn: the tensor-core Gated DeltaNet chunk forward ----
    CudaKernel {
        name: "gdn_chunk_prep_tc",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        // Asked for by name: it replaces the model's whole-tensor prefix of the chunked forward,
        // not the recurrence `find` resolves for this operator.
        by_name: true,
        source: ImplSource::Tuned,
        // `mma.sync.m16n8k8` on TF32 operands.
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_gdn_chunk_prep_tc",
        what: "Gated DeltaNet's state-independent chunk forward (cumulative decay, decay mask, Gram product, unit-triangular solve, w, u and the intra-chunk scores) in one launch per (head, chunk): three-pass TF32 tensor-core products with fp32 accumulation, the solve in fp32 shared memory",
        reported: "native:gdn_chunk_prep_tc",
        block_dim: 256,
        // One block per (head, chunk) of up to 64 rows.
        tile: (64, 128),
        // Everything is dynamic: see `GDN_CHUNK_PREP_DYNAMIC_SHARED_BYTES` in gpu-core.
        shared_bytes: 0,
        programmatic: false,
        src: concat!(include_str!("../cu/gdn_chunk_common.cuh"), include_str!("../cu/gdn_chunk_prep_tc.cu")),
    },
    CudaKernel {
        name: "gdn_chunk_prep_train_tc",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_gdn_chunk_prep_train_tc",
        what: "gdn_chunk_prep_tc plus the tensors the backward reads (k_beta, v_beta, k_beta_decay, the decay mask, raw_attn0, t_mat, raw_intra), in the same single launch",
        reported: "native:gdn_chunk_prep_train_tc",
        block_dim: 256,
        tile: (64, 128),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(include_str!("../cu/gdn_chunk_common.cuh"), include_str!("../cu/gdn_chunk_prep_tc.cu")),
    },
    CudaKernel {
        name: "gdn_chunk_loop_tc",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        // Asked for by name, so `find` keeps resolving the fp32 recurrence for this operator.
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_gdn_chunk_loop_tc",
        what: "Gated DeltaNet's whole across-chunk recurrence in one launch on three-pass TF32 tensor cores (fp32 state and accumulation), head split over four 32-column blocks",
        reported: "native:gdn_chunk_loop_tc",
        block_dim: 256,
        tile: (64, 32),
        // Everything is dynamic: see `GDN_CHUNK_LOOP_TC_DYNAMIC_SHARED_BYTES` in gpu-core.
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/gdn_chunk_loop_tc.cu"),
    },
    CudaKernel {
        name: "gdn_chunk_loop_train_tc",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_gdn_chunk_loop_train_tc",
        what: "gdn_chunk_loop_tc plus the training histories (the state entering every chunk and each row's decay scale) the backward sweep reads, in the same single launch",
        reported: "native:gdn_chunk_loop_train_tc",
        block_dim: 256,
        tile: (64, 32),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/gdn_chunk_loop_tc.cu"),
    },
    CudaKernel {
        name: "gdn_chunk_loop_bf16",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_gdn_chunk_loop_bf16",
        what: "Gated DeltaNet recurrence with bf16 MMA operands (read as bf16 from gdn_chunk_prep_tok_bf16) and an fp32 state held in registers: one m16n8k16 instead of three TF32 MMAs, a measured candidate of the prefill forward",
        reported: "native:gdn_chunk_loop_bf16",
        block_dim: 256,
        tile: (64, 32),
        // Everything is dynamic: see `GDN_CHUNK_LOOP_BF16_DYNAMIC_SHARED_BYTES` in gpu-core.
        shared_bytes: 0,
        programmatic: false,
        src: concat!(include_str!("../cu/gdn_chunk_common.cuh"), include_str!("../cu/gdn_chunk_loop_bf16.cu")),
    },
    CudaKernel {
        name: "gdn_chunk_loop_wg",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        // `wgmma` is arch-specific (`sm_90a`), so the launch also requires it (`ArchFeatures::Required`).
        min_cc: WGMMA_MIN_CC,
        entry: "brain_gdn_chunk_loop_wg",
        what: "Gated DeltaNet recurrence on Hopper warpgroup tensor cores: the state held transposed in registers as the accumulator of the update product and re-read as the register A operand of the next chunk's products, chunk operands staged through a two-stage shared-memory ring while the previous chunk computes; a block a (head, sequence)",
        reported: "native:gdn_chunk_loop_wg",
        block_dim: 256,
        tile: (64, 128),
        // Everything is dynamic: see `GDN_CHUNK_LOOP_WG_DYNAMIC_SHARED_BYTES` in gpu-core.
        shared_bytes: 0,
        programmatic: false,
        src: concat!(include_str!("../cu/gdn_chunk_common.cuh"), include_str!("../cu/gdn_wg_common.cuh"), include_str!("../cu/gdn_chunk_loop_wg.cu")),
    },
    CudaKernel {
        name: "gdn_chunk_loop_seg_wg",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_gdn_chunk_loop_seg_wg",
        what: "gdn_chunk_loop_wg for every prompt segment of a round in one launch, walking each segment's chunks on its row of the recurrent-state pool in place; a block a (segment, head)",
        reported: "native:gdn_chunk_loop_seg_wg",
        block_dim: 256,
        tile: (64, 128),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(include_str!("../cu/gdn_chunk_common.cuh"), include_str!("../cu/gdn_wg_common.cuh"), include_str!("../cu/gdn_chunk_loop_wg.cu")),
    },
    CudaKernel {
        name: "gdn_chunk_loop_seg_wg_full",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_gdn_chunk_loop_seg_wg_full",
        what: "gdn_chunk_loop_seg_wg in the folded form (the convolution's normalised rows as the key and query operands, u as fp16 vectors): a block a (segment, head) on both warpgroups, for rounds of two segments of similar length",
        reported: "native:gdn_chunk_loop_seg_wg_full",
        block_dim: 256,
        tile: (64, 128),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(include_str!("../cu/gdn_chunk_common.cuh"), include_str!("../cu/gdn_wg_common.cuh"), include_str!("../cu/gdn_chunk_loop_wg.cu")),
    },
    CudaKernel {
        name: "gdn_chunk_prep_tok_bf16",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_gdn_chunk_prep_tok_bf16",
        what: "the token-major chunk prep of the serving prefill on bf16 tensor cores (fp32 triangular solve), writing the tensors the bf16 recurrence multiplies (w, scaled query, decayed key, intra) as bf16",
        reported: "native:gdn_chunk_prep_tok_bf16",
        block_dim: 256,
        tile: (64, 128),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(include_str!("../cu/gdn_chunk_common.cuh"), include_str!("../cu/gdn_chunk_prep_bf16.cu")),
    },
    CudaKernel {
        name: "gdn_gated_norm",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_gdn_gated_norm",
        what: "Gated DeltaNet's output gate in one pass: per head row the RMSNorm times its gain, multiplied by SiLU of the gate projection (replaces a cooperative RMSNorm, a SiLU and a multiply launch over the round)",
        reported: "native:gdn_gated_norm",
        block_dim: 128,
        tile: (4, 128),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(include_str!("../cu/e4m3_quant_common.cuh"), include_str!("../cu/gdn_gated_norm.cu")),
    },
    CudaKernel {
        name: "gdn_chunk_loop_seg_bf16",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_gdn_chunk_loop_seg_bf16",
        what: "gdn_chunk_loop_bf16 for every prompt segment of a round in one launch, walking each segment's chunks on its row of the recurrent-state pool in place (no gather or scatter of the state around it)",
        reported: "native:gdn_chunk_loop_seg_bf16",
        block_dim: 256,
        tile: (64, 32),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(include_str!("../cu/gdn_chunk_common.cuh"), include_str!("../cu/gdn_chunk_loop_bf16.cu")),
    },
    CudaKernel {
        name: "gdn_chunk_prep_seg_bf16",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_gdn_chunk_prep_seg_bf16",
        what: "gdn_chunk_prep_tok_bf16 for every chunk of every prompt segment of a round in one launch (chunk table: token rows and length per chunk), reading the token-major tensors of the whole round in place",
        reported: "native:gdn_chunk_prep_seg_bf16",
        block_dim: 256,
        tile: (64, 128),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(include_str!("../cu/gdn_chunk_common.cuh"), include_str!("../cu/gdn_chunk_prep_bf16.cu")),
    },
    CudaKernel {
        name: "gdn_conv_silu_seg",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_gdn_conv_silu_seg",
        what: "gdn_conv_silu_tok for every prompt segment of a round in one launch, each segment's history read from (and its next history left in) its row of the history pool",
        reported: "native:gdn_conv_silu_seg",
        block_dim: 128,
        tile: (32, 128),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/gdn_conv_tok.cu"),
    },
    CudaKernel {
        name: "gdn_chunk_loop_seg_wg_half",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_gdn_chunk_loop_seg_wg_half",
        what: "gdn_chunk_loop_seg_wg with one consumer warpgroup a block: a block a (segment, value head, 64-column half), so a single prompt segment fills twice as many multiprocessors",
        reported: "native:gdn_chunk_loop_seg_wg_half",
        block_dim: 128,
        tile: (64, 64),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(include_str!("../cu/gdn_chunk_common.cuh"), include_str!("../cu/gdn_wg_common.cuh"), include_str!("../cu/gdn_chunk_loop_wg.cu")),
    },
    CudaKernel {
        name: "gdn_chunk_loop_seg_wg_lean",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: WGMMA_MIN_CC,
        entry: "brain_gdn_chunk_loop_seg_wg_lean",
        what: "gdn_chunk_loop_seg_wg_half with one stage of operand tiles so three blocks share a multiprocessor: the form for rounds of many short segments",
        reported: "native:gdn_chunk_loop_seg_wg_lean",
        block_dim: 128,
        tile: (64, 64),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(include_str!("../cu/gdn_chunk_common.cuh"), include_str!("../cu/gdn_wg_common.cuh"), include_str!("../cu/gdn_chunk_loop_wg.cu")),
    },
    CudaKernel {
        name: "gdn_conv_silu_seg_vec",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_gdn_conv_silu_seg_vec",
        what: "gdn_conv_silu_seg on bf16 rows with eight channels a thread (16-byte loads and stores), the query and key heads L2-normalised in the same pass: the form the serving prefill's prep reads",
        reported: "native:gdn_conv_silu_seg_vec",
        block_dim: 128,
        tile: (64, 128),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/gdn_conv_tok.cu"),
    },
    CudaKernel {
        name: "gdn_chunk_prep_tok_train_tc",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_gdn_chunk_prep_tok_train_tc",
        what: "gdn_chunk_prep_train_tc reading the mixer's token-major tensors: folds the query/key L2 normalisation, the head repeat and the token-major to chunk-major permutes into the block's loads and writes the chunk-major query, key, value and beta the loop and the backward read",
        reported: "native:gdn_chunk_prep_tok_train_tc",
        block_dim: 256,
        tile: (64, 128),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(include_str!("../cu/gdn_chunk_common.cuh"), include_str!("../cu/gdn_chunk_prep_tc.cu")),
    },
    CudaKernel {
        name: "gdn_chunk_prep_tok_tc",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_gdn_chunk_prep_tok_tc",
        what: "gdn_chunk_prep_tc reading the mixer's token-major tensors (query/key L2 normalisation, head repeat and chunk-major permutes folded into the loads); writes the chunk-major query and key the recurrence reads",
        reported: "native:gdn_chunk_prep_tok_tc",
        block_dim: 256,
        tile: (64, 128),
        shared_bytes: 0,
        programmatic: false,
        src: concat!(include_str!("../cu/gdn_chunk_common.cuh"), include_str!("../cu/gdn_chunk_prep_tc.cu")),
    },
    // ---- t-gdn2: the tensor-core Gated DeltaNet chunk backward ----
    CudaKernel {
        name: "gdn_bwd_sweep_tc",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_gdn_bwd_sweep_tc",
        what: "the reverse sweep of Gated DeltaNet's across-chunk recurrence in one launch on three-pass TF32 tensor cores, the head split over four 32-column blocks; writes d_v_new and the history of the state gradient the post kernel reads",
        reported: "native:gdn_bwd_sweep_tc",
        block_dim: 128,
        tile: (64, 32),
        // Everything is dynamic: see `GDN_BWD_SWEEP_TC_DYNAMIC_SHARED_BYTES` in gpu-core.
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/gdn_bwd_sweep_tc.cu"),
    },
    CudaKernel {
        name: "gdn_chunk_bwd_post_tc",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_gdn_chunk_bwd_post_tc",
        what: "everything of Gated DeltaNet's chunk backward that is independent across chunks (recomputed v_new, the output, w, u and inverse-adjoint products, the decay and cumulative-sum gradients, the row-scale gradients) in one launch per (head, chunk) on three-pass TF32 tensor cores",
        reported: "native:gdn_chunk_bwd_post_tc",
        block_dim: 256,
        tile: (64, 128),
        // Everything is dynamic: see `GDN_CHUNK_BWD_POST_TC_DYNAMIC_SHARED_BYTES` in gpu-core.
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/gdn_chunk_bwd_post_tc.cu"),
    },
    CudaKernel {
        name: "gdn_qk_bwd_tok",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_gdn_qk_bwd_tok",
        what: "the last leg of Gated DeltaNet's mixer backward for query and key in one launch: the chunk-major per-value-head gradients are summed over each key head's value heads, taken back through the L2 normalisation and stored token-major",
        reported: "native:gdn_qk_bwd_tok",
        block_dim: 256,
        tile: (8, 128),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/gdn_qk_bwd_tok.cu"),
    },
    CudaKernel {
        name: "gdn_conv_silu_tok",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_gdn_conv_silu_tok",
        what: "Gated DeltaNet's causal depthwise convolution (4 taps, optional history), its SiLU and the query/key/value split in one pass over the token-major rows: replaces two layout transposes, the generic convolution, the activation and three row splits",
        reported: "native:gdn_conv_silu_tok",
        block_dim: 128,
        tile: (32, 128),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/gdn_conv_tok.cu"),
    },
    CudaKernel {
        name: "gdn_conv_hist_tok",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_gdn_conv_hist_tok",
        what: "the convolution history a chunked forward hands to its next round: the last 3 rows of [history | x], channel-major, updated in place",
        reported: "native:gdn_conv_hist_tok",
        block_dim: 128,
        tile: (1, 128),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/gdn_conv_tok.cu"),
    },
    CudaKernel {
        name: "gdn_conv_silu_bwd_tok",
        op: Op::GatedDeltaChunkLoop,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: MMA_S8_MIN_CC,
        entry: "brain_gdn_conv_silu_bwd_tok",
        what: "the backward of gdn_conv_silu_tok for a frozen convolution weight in one pass: SiLU adjoint, the query/key/value gradient concatenation and the causal-adjoint convolution, token-major, with the history rows' gradient of a continued round",
        reported: "native:gdn_conv_silu_bwd_tok",
        block_dim: 128,
        tile: (32, 128),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/gdn_conv_tok.cu"),
    },
    // ---- t4: element-wise glue outside the mixer ----
    CudaKernel {
        name: "swiglu_bwd_fused",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_swiglu_bwd_fused",
        what: "the SwiGLU backward in one pass: reads the gate pre-activation, the up projection and the incoming gradient once and writes both the gate and the up gradient, four elements a thread; replaces silu_bwd_da plus silu_bwd_db",
        reported: "native:swiglu_bwd_fused",
        block_dim: 256,
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/swiglu_bwd_fused.cu"),
    },
    CudaKernel {
        name: "add_rmsnorm_fwd",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_add_rmsnorm_fwd",
        what: "a residual add folded into the RMSNorm that follows it, one block per row: writes both the sum and the normalised sum, replacing add2 plus rmsnorm_rows",
        reported: "native:add_rmsnorm_fwd",
        block_dim: 256,
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/rmsnorm_fused.cu"),
    },
    CudaKernel {
        name: "add_rmsnorm_fwd_bf16",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_add_rmsnorm_fwd_bf16",
        what: "add_rmsnorm_fwd whose normalised output is written as the packed bf16 operand of the tensor-core product that reads it: replaces add_rmsnorm_fwd plus a cast_f32_bf16 re-read of its output",
        reported: "native:add_rmsnorm_fwd_bf16",
        block_dim: 256,
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/rmsnorm_fused.cu"),
    },
    CudaKernel {
        name: "rmsnorm_dx_add",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_rmsnorm_dx_add",
        what: "the RMSNorm input gradient with the residual-path gradient added in the same pass, one block per row; replaces rmsnorm_dx_rows plus add2 when the norm weight is frozen",
        reported: "native:rmsnorm_dx_add",
        block_dim: 256,
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/rmsnorm_fused.cu"),
    },
    CudaKernel {
        name: "qknorm_rope_rows",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_qknorm_rope_rows",
        what: "a dense attention layer's per-head QK RMS norm and half-split rotary embedding, four heads of one token a block, 64 lanes each, the block's rotation angles computed once for its four heads; bit-identical to qknorm_rope_fused",
        reported: "native:qknorm_rope_rows",
        block_dim: 256,
        // Four heads of one token a block.
        tile: (1, 4),
        // The angle tables, the 64 partial sums of four heads and their norms.
        shared_bytes: 2 * 128 * 4 + 4 * 64 * 4 + 4 * 4,
        programmatic: false,
        src: include_str!("../cu/qknorm_rope_rows.cu"),
    },
    CudaKernel {
        name: "qknorm_rope_qk",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_qknorm_rope_qk",
        what: "qknorm_rope_rows for a layer's query and key heads of the same tokens in one launch; bit-identical to qknorm_rope_fused on each",
        reported: "native:qknorm_rope_qk",
        block_dim: 256,
        // Four heads of one token a block.
        tile: (1, 4),
        shared_bytes: 2 * 128 * 4 + 4 * 64 * 4 + 4 * 4,
        programmatic: false,
        src: include_str!("../cu/qknorm_rope_rows.cu"),
    },
    CudaKernel {
        name: "silu_mul_bf16",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_silu_mul_bf16",
        what: "silu(gate) * up written as fp32 and, in the same pass, as the packed bf16 operand of the down projection's tensor-core GEMM: replaces silu_mul plus a cast_f32_bf16 re-read of the product",
        reported: "native:silu_mul_bf16",
        block_dim: 256,
        // 1024 elements per block.
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/silu_mul_bf16.cu"),
    },
    CudaKernel {
        name: "silu_mul_to_bf16",
        op: Op::Elementwise,
        weight: Dtype::F32,
        by_name: true,
        source: ImplSource::Tuned,
        min_cc: BASELINE_MIN_CC,
        entry: "brain_silu_mul_to_bf16",
        what: "silu(gate) * up written only as the packed bf16 operand of the down projection's tensor-core GEMM, for a product no adapter reads in fp32: silu_mul_bf16 without its fp32 write",
        reported: "native:silu_mul_to_bf16",
        block_dim: 256,
        // 1024 elements per block.
        tile: (1, 1024),
        shared_bytes: 0,
        programmatic: false,
        src: include_str!("../cu/silu_mul_bf16.cu"),
    },
];

/// The kernel `table` offers for `op` over `weight` storage on a device of
/// compute capability `cc`: the eligible entry with the HIGHEST floor, so an
/// architecture-specialised kernel beats a generic one on a device that can
/// run both, and the generic one still serves a device that cannot.
///
/// `None` means this table offers nothing for that operator on that device -
/// the caller falls back to a generated or portable implementation and, per
/// the tier policy, must say so.
///
/// Takes the table as a parameter rather than reading [`ALL`] directly: the
/// selection RULE is the thing worth testing, and a test that can only feed
/// it the shipped table can only test it once.
pub fn best_for(table: &'static [CudaKernel], op: Op, weight: Dtype, cc: Cc) -> Option<&'static CudaKernel> {
    table.iter().filter(|k| !k.by_name && k.op == op && k.weight == weight && k.min_cc <= cc).max_by_key(|k| k.min_cc)
}

/// [`best_for`] for a caller with no weight tier to state: the highest-floor
/// entry for `op` over ANY tier. For ledger checks only (the tier policy has
/// no dtype axis yet); a dispatcher must always say which tier it binds.
pub fn best_for_any_tier(table: &'static [CudaKernel], op: Op, cc: Cc) -> Option<&'static CudaKernel> {
    table.iter().filter(|k| !k.by_name && k.op == op && k.min_cc <= cc).max_by_key(|k| k.min_cc)
}

/// [`best_for`] over the shipped [`ALL`] table.
pub fn find(op: Op, weight: Dtype, cc: Cc) -> Option<&'static CudaKernel> {
    best_for(ALL, op, weight, cc)
}

/// Look a kernel up by registry name.
pub fn get(name: &str) -> Option<&'static CudaKernel> {
    ALL.iter().find(|k| k.name == name)
}

/// The kernel registered as `name`, when a device of capability `cc` meets its floor: the by-name counterpart of
/// [`find`], and the one eligibility rule every dispatch that asks for a kernel by name applies.
pub fn get_at(name: &str, cc: Cc) -> Option<&'static CudaKernel> {
    get(name).filter(|k| k.min_cc <= cc)
}

/// `src` with `//` comments removed - what the instruction scans in
/// [`check_table`] must look at.
///
/// A kernel's header PROSE is the natural place to say which instructions it
/// uses and which it deliberately avoids, and a scan over raw text reads
/// those sentences as if they were code: a kernel whose header explains that
/// it carries no aliasing promise gets failed for the word appearing in the
/// explanation. That is the identical mistake `backend_api::
/// workgroup_size_of` documents having made against `@workgroup_size` in
/// WGSL headers, with the same fix - scan the code, not the comments.
///
/// Line comments only. Every kernel in this tree writes its header as `//`
/// lines, and stripping `/* */` correctly needs a real lexer (string
/// literals, nesting) for no gain against source nobody writes that way; a
/// block comment that mentions an instruction is therefore still read as
/// code, which fails LOUDLY and is fixed by rewording, never silently.
fn code_of(src: &str) -> String {
    src.lines().map(|l| l.split("//").next().unwrap_or("")).collect::<Vec<_>>().join("\n")
}

/// Whether `code` (already comment-stripped, see [`code_of`]) uses `__dp4a`
/// outside a `#if ... __CUDA_ARCH__ >= 610` branch. The gated branch ends at
/// its `#else` or `#endif`; a nested conditional ends it early, which can only
/// fail loudly (a false report), never hide an ungated use.
fn has_ungated_dp4a(code: &str) -> bool {
    let mut gated = false;
    for line in code.lines().map(str::trim) {
        if line.starts_with("#if") {
            gated = line.contains("__CUDA_ARCH__ >= 610");
        } else if line.starts_with("#else") || line.starts_with("#endif") {
            gated = false;
        } else if line.contains("__dp4a") && !gated {
            return true;
        }
    }
    false
}

/// Every invariant this registry's entries must satisfy, checked as data
/// rather than asserted per-entry: unique names, a tier that means what it
/// says, an entry point that exists in the source, and a declared capability
/// floor consistent with the instructions the source actually uses.
///
/// Returns every violation found, not just the first - one run tells you
/// everything to fix. Used by this crate's own test over [`ALL`] and by the
/// catalogue gate; a future NVRTC compile check is an ADDITION to this, not
/// a replacement (it needs a toolkit, this needs nothing).
pub fn check_table(table: &[CudaKernel]) -> Vec<String> {
    let mut errs = Vec::new();
    for (i, k) in table.iter().enumerate() {
        // Instruction scans read the CODE, never the header prose that
        // explains which instructions the kernel uses - see `code_of`.
        let code = code_of(k.src);
        if table.iter().take(i).any(|p| p.name == k.name) {
            errs.push(format!("{}: duplicate kernel name", k.name));
        }
        if k.source != ImplSource::Tuned {
            errs.push(format!(
                "{}: declares tier {:?}; a kernel with source text in this tree is native, \
                 and a generated kernel has no file to list",
                k.name, k.source
            ));
        }
        if k.name.is_empty() || !k.name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_') {
            errs.push(format!("{}: registry names are lowercase ascii/digits/underscore", k.name));
        }
        if k.reported != format!("native:{}", k.name) {
            errs.push(format!(
                "{}: reports itself as {:?}; a dispatch record must name it \"native:{}\" so it cannot \
                 be read as a WGSL catalogue kernel",
                k.name, k.reported, k.name
            ));
        }
        if k.what.trim().is_empty() {
            errs.push(format!("{}: no @what line - the catalogue row would be blank", k.name));
        }
        if !k.src.contains(k.entry) {
            errs.push(format!("{}: declared entry point {:?} does not appear in its source", k.name, k.entry));
        }
        // A kernel may run on older parts too if every `__dp4a` sits inside an
        // `__CUDA_ARCH__ >= 610` branch that has a body for the rest - the same rule the
        // tensor-core pair below is held to.
        if code.contains("__dp4a") && k.min_cc < DP4A_MIN_CC && has_ungated_dp4a(&code) {
            errs.push(format!(
                "{}: uses __dp4a but declares min_cc {}.{}, below the capability that introduced it ({}.{})",
                k.name, k.min_cc.0, k.min_cc.1, DP4A_MIN_CC.0, DP4A_MIN_CC.1
            ));
        }
        // A kernel may run on older parts too if it gates those instructions behind the capability itself
        // (`__CUDA_ARCH__ >= 800`) and carries a body for the rest.
        let gates_mma_itself = code.contains("__CUDA_ARCH__ >= 800");
        if (code.contains("mma.sync") || code.contains("cp.async")) && k.min_cc < MMA_S8_MIN_CC && !gates_mma_itself {
            errs.push(format!(
                "{}: issues mma.sync/cp.async but declares min_cc {}.{}, below the capability that introduced them ({}.{})",
                k.name, k.min_cc.0, k.min_cc.1, MMA_S8_MIN_CC.0, MMA_S8_MIN_CC.1
            ));
        }
        // Bulk copies the same way, behind `__CUDA_ARCH__ >= 900`.
        let gates_bulk_itself = code.contains("__CUDA_ARCH__ >= 900");
        if code.contains("cp.async.bulk") && k.min_cc < BULK_COPY_MIN_CC && !gates_bulk_itself {
            errs.push(format!(
                "{}: issues cp.async.bulk but declares min_cc {}.{}, below the capability that introduced it ({}.{})",
                k.name, k.min_cc.0, k.min_cc.1, BULK_COPY_MIN_CC.0, BULK_COPY_MIN_CC.1
            ));
        }
        // `wgmma.mma_async` is a Hopper instruction (and arch-specific): a lower floor would offer the kernel to
        // parts that cannot run it.
        if code.contains("wgmma.mma_async") && k.min_cc < WGMMA_MIN_CC {
            errs.push(format!(
                "{}: issues wgmma.mma_async but declares min_cc {}.{}, below the capability that introduced it ({}.{})",
                k.name, k.min_cc.0, k.min_cc.1, WGMMA_MIN_CC.0, WGMMA_MIN_CC.1
            ));
        }
        if k.block_dim == 0 || k.block_dim % 32 != 0 {
            errs.push(format!(
                "{}: block_dim {} is not a non-zero multiple of the warp granularity every CUDA \
                 capability schedules in - a partial warp wastes lanes at every launch",
                k.name, k.block_dim
            ));
        }
        if k.tile.0 == 0 || k.tile.1 == 0 {
            errs.push(format!("{}: a tile of {:?} covers no output, so no block count can be derived", k.name, k.tile));
        }
        if k.shared_bytes > PORTABLE_SHARED_BYTES {
            errs.push(format!(
                "{}: declares {} bytes of __shared__, above the {PORTABLE_SHARED_BYTES} every CUDA \
                 capability guarantees per block - a card that grants more must be QUERIED, never assumed",
                k.name, k.shared_bytes
            ));
        }
        if code.contains("__restrict__") {
            errs.push(format!(
                "{}: uses __restrict__. brain's device buffers alias BY DESIGN (a sliced step binds ranges \
                 of one buffer), so a no-alias promise here is a silent wrong-answer hazard unless the \
                 kernel's own call sites are proven disjoint - state that proof next to the kernel and \
                 exempt it deliberately, never by default",
                k.name
            ));
        }
    }
    errs
}

#[cfg(test)]
mod tests {
    /// No kernel combines partial sums with atomics: a float atomic adds in the order its contributions land, which varies
    /// from launch to launch, so a kernel that used one would make a served answer or a training step differ between two
    /// runs of one binary (knowledge 567). Partials meet in a fixed order instead (per-producer slots summed in order, one
    /// producer per turn, a shuffle tree, a block reduction indexed by warp).
    #[test]
    fn no_kernel_combines_partial_sums_with_atomics() {
        let atomic = ["atomicAdd", "atomicSub", "atomicMax", "atomicMin", "atomicExch", "atomicCAS", "\"red.", " red.", "atom.global", "atom.shared"];
        let offenders: Vec<(&str, &str)> = ALL.iter().flat_map(|k| atomic.iter().filter(|a| k.src.contains(**a)).map(|a| (k.name, *a))).collect();
        assert!(offenders.is_empty(), "kernels with atomics, whose results are not repeatable: {offenders:?}");
    }

    #[test]
    fn the_staged_nvfp4_gemv_source_and_the_rust_constant_agree_on_the_row_it_stages() {
        let k = get("matmul_nvfp4_gemv_m1_xs").expect("registered");
        let max_k: u32 = k.src.lines().find_map(|l| l.strip_prefix("#define BRAIN_FP4_XS_MAX_K ")).and_then(|v| v.trim().parse().ok()).expect("the source defines BRAIN_FP4_XS_MAX_K");
        assert_eq!(max_k, NVFP4_GEMV_XS_MAX_K);
        assert_eq!(NVFP4_GEMV_XS_DYNAMIC_SHARED_BYTES, max_k * 4, "the row is staged as f32");
        const { assert!(3 * NVFP4_GEMV_XS_DYNAMIC_SHARED_BYTES <= 227 * 1024, "three blocks fit a multiprocessor's shared memory") };
        assert_eq!(k.tile, (1, 16), "two rows a warp, eight warps a block");
    }

    #[test]
    fn the_grouped_mma_source_and_the_rust_constants_agree_on_the_tile() {
        for name in ["matmul_grouped_bf16_nt", "matmul_grouped_bf16_nn", "matmul_grouped_bf16_dw", "matmul_grouped_bf16_nt_o2", "matmul_grouped_bf16_nn_o2", "matmul_grouped_bf16_dw_o2"] {
            let k = get(name).expect("registered");
            let define = |d: &str| -> u32 {
                // The source's macros are `BRAIN_GG_<d>`.
                k.src.lines().find_map(|l| l.strip_prefix(&format!("#define BRAIN_GG_{d} "))).and_then(|v| v.trim().parse().ok()).unwrap_or_else(|| panic!("{name} defines {d}"))
            };
            assert_eq!((define("BM"), define("BN")), k.tile, "{name}: the registered tile is the source's");
            assert_eq!(define("THREADS"), k.block_dim, "{name}");
            assert_eq!(k.shared_bytes, 2 * 2 * define("BM") * define("BK") * 2, "{name}: two buffers of both operands' bf16 tiles");
            assert!(k.src.contains(&format!("#define BRAIN_GG_ENTRY {}", k.entry)), "{name}: the build names its own entry");
        }
    }

    #[test]
    fn the_grouped_dq_sources_and_the_rust_constants_agree_on_the_tile() {
        let names: Vec<&str> = ALL.iter().filter(|k| k.name.starts_with("matmul_grouped_dq_")).map(|k| k.name).collect();
        assert_eq!(names.len(), 14, "{names:?}");
        for name in names {
            let k = get(name).expect("registered");
            let define = |d: &str| -> Option<u32> { k.src.lines().find_map(|l| l.strip_prefix(&format!("#define BRAIN_GQ_{d} "))).and_then(|v| v.trim().parse().ok()) };
            let (fmt, dir) = (define("FMT").expect("FMT"), define("DIR").expect("DIR"));
            assert_eq!(fmt, u32::from(name.contains("_fp8_")), "{name}: the format is the name's");
            if dir == 0 {
                let (ww, wx, nt) = (define("WW").expect("WW"), define("WX").expect("WX"), define("NT").expect("NT"));
                assert_eq!(ww * (128 / (16 * ww)) * 16, GROUPED_MMA_TILE, "{name}: the warps cover the 128 weight rows");
                assert_eq!(k.tile, (wx * nt * 8, GROUPED_MMA_TILE), "{name}: the registered tile is the source's");
                assert_eq!(k.block_dim, 32 * ww * wx, "{name}");
                assert!(name.ends_with(&format!("_x{}", wx * nt * 8)), "{name}: the name states the rows of x a block");
            } else {
                let (nbm, wm) = (define("NBM").unwrap_or(GROUPED_MMA_TILE), define("WM").unwrap_or(2));
                assert_eq!(k.tile, (nbm, GROUPED_MMA_TILE), "{name}: the registered tile is the source's");
                assert_eq!(nbm % (16 * wm), 0, "{name}: the warps cover the rows in m16 tiles");
                assert_eq!((GROUPED_MMA_TILE / (8 * (8 / wm))) % 2, 0, "{name}: an even number of n8 tiles a warp");
                assert_eq!(k.block_dim, 256, "{name}");
            }
            assert!(k.src.contains(&format!("#define BRAIN_GQ_ENTRY {}", k.entry)), "{name}: the build names its own entry");
            let stages = define("STAGES").expect("STAGES");
            const { assert!(grouped_dq_shared_bytes(0, 0, 128, 3) * 2 <= 164 * 1024, "the widest MXFP4 forward fits two blocks an SM80") };
            assert!(grouped_dq_shared_bytes(fmt, dir, k.tile.0, stages) <= 163 * 1024, "{name}: the ring fits an SM80 block");
        }
    }

    #[test]
    fn the_wgmma_source_and_the_rust_constant_agree_on_the_ring() {
        let k = get("matmul_i8_wgmma").expect("registered");
        let define = |name: &str| -> u32 {
            let line = k.src.lines().find_map(|l| l.strip_prefix(&format!("#define {name} "))).unwrap_or_else(|| panic!("matmul_i8_wgmma.cu defines {name}"));
            line.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or_else(|| panic!("{name} is a number"))
        };
        let (bm, bn, bk, stages) = (define("BM"), define("BN"), define("BK"), define("STAGES"));
        assert_eq!((bm, bn), k.tile, "the registered tile is the source's");
        assert_eq!(define("THREADS"), k.block_dim);
        // Per stage: the activation and weight tiles and four group scales per row of each.
        let stage = (bm + bn) * bk + (bm + bn) * 4 * 4;
        assert_eq!(I8_WGMMA_DYNAMIC_SHARED_BYTES, stages * stage + 1024);
        let mut wgmma = *k;
        wgmma.min_cc = (8, 0);
        let joined = check_table(&[wgmma]).join("\n");
        assert!(joined.contains("issues wgmma.mma_async but declares min_cc"), "{joined}");
    }

    /// The FP8 kernels decode an E4M3 byte `b` as the bf16 bit pattern `(b & 0x80) << 8 | (b & 0x7F) << 4` and multiply it by
    /// `scale * 2^120`. The pattern is `decode(b) * 2^-120` as a bf16 number for every finite code, the subnormals included
    /// (checked here against an independent decode; the multiply is then a single rounding of `decode(b) * scale`).
    #[test]
    fn the_fp8_bit_pattern_is_the_decoded_value_scaled_by_two_to_the_minus_120() {
        let bf16_value = |bits: u16| -> f64 {
            let (sign, exp, mant) = (bits >> 15, i32::from((bits >> 7) & 0xFF), f64::from(bits & 0x7F));
            let magnitude = if exp == 0 { mant / 128.0 * 2f64.powi(-126) } else { (1.0 + mant / 128.0) * 2f64.powi(exp - 127) };
            if sign == 1 { -magnitude } else { magnitude }
        };
        let e4m3 = |b: u8| -> f64 {
            let (exp, mant) = (i32::from((b >> 3) & 0xF), f64::from(b & 7));
            let magnitude = if exp == 0 { mant / 8.0 * 2f64.powi(-6) } else { (1.0 + mant / 8.0) * 2f64.powi(exp - 7) };
            if b & 0x80 != 0 { -magnitude } else { magnitude }
        };
        for b in 0..=255u8 {
            if b & 0x7F == 0x7F {
                continue; // the NaN codes of E4M3FN: a checkpoint holds none
            }
            let x = u32::from(b) << 8; // the byte in the high byte of a 16-bit lane, as the kernels' `prmt` places it
            let pattern = (((x >> 4) & 0x07F0) | (x & 0x8000)) as u16;
            assert_eq!(bf16_value(pattern) * 2f64.powi(120), e4m3(b), "byte {b:#04x}");
        }
        // The one-word form on two lanes: byte 0 in lane 0, byte 1 in lane 1.
        let word = 0x0000_B438u32; // bytes 0x38 (1.0) and 0xB4 (-0.3125)... positions 0, 1
        let x = ((word & 0xFF) << 8) | ((word >> 8 & 0xFF) << 24);
        let pair = ((x >> 4) & 0x07F0_07F0) | (x & 0x8000_8000);
        assert_eq!(bf16_value((pair & 0xFFFF) as u16) * 2f64.powi(120), 1.0);
        assert_eq!(bf16_value((pair >> 16) as u16) * 2f64.powi(120), e4m3(0xB4));
        // `matmul_fp8_dq_mma`'s form: `prmt` selector 0x9180 puts bytes 0 and 1 of a word in the low bytes of the two lanes with
        // each sign replicated through its lane's high byte (0xB3A2: bytes 2 and 3), then (u << 4) & 0x87F087F0. Every pair of
        // finite codes, including a negative byte in lane 0 whose replicated sign spills into lane 1's low bits.
        let sign_lane = |b: u8| u32::from(b) | if b & 0x80 != 0 { 0xFF00 } else { 0 };
        for b0 in (0..=255u8).filter(|b| b & 0x7F != 0x7F) {
            for b1 in [0x00u8, 0x01, 0x38, 0x80, 0xB4, 0xFE] {
                let u = sign_lane(b0) | (sign_lane(b1) << 16);
                let pair = (u << 4) & 0x87F0_87F0;
                assert_eq!(bf16_value((pair & 0xFFFF) as u16) * 2f64.powi(120), e4m3(b0), "byte {b0:#04x} in lane 0");
                assert_eq!(bf16_value((pair >> 16) as u16) * 2f64.powi(120), e4m3(b1), "byte {b1:#04x} in lane 1 beside {b0:#04x}");
            }
        }
        assert!(get("matmul_fp8_dq_mma_o2").expect("registered").src.contains("prmt.b32 %0, %1, 0, 0x9180;"));
    }

    /// The shared-memory formulas the launches size their rings by are the sources' own stage layouts.
    #[test]
    fn the_streaming_sources_and_the_rust_shared_memory_formulas_agree_on_the_stage_layout() {
        let has = |kernel: &str, lines: &[&str]| {
            let src = get(kernel).expect("registered").src;
            for l in lines {
                assert!(src.lines().any(|x| x == *l || x.starts_with(&format!("{l} "))), "{kernel}: the source no longer states `{l}`, which i8_*stream_dynamic_shared_bytes encodes");
            }
        };
        has(
            "matmul_i8_stream_s1",
            &[
                "#define BRAIN_I8S_KB 128",
                "#define BRAIN_I8S_GPS 4",
                "#define BRAIN_I8S_W_BYTES (BRAIN_I8S_BN * BRAIN_I8S_KB)",
                "#define BRAIN_I8S_X_BYTES (BRAIN_I8S_MAX_ROWS * BRAIN_I8S_KB)",
                "#define BRAIN_I8S_SW_BYTES (BRAIN_I8S_BN * BRAIN_I8S_GPS * 4)",
                "#define BRAIN_I8S_SX_BYTES (BRAIN_I8S_MAX_ROWS * BRAIN_I8S_GPS * 4)",
            ],
        );
        assert_eq!(i8_stream_dynamic_shared_bytes(64, 32, 5), 5 * (64 * 128 + 32 * 128 + 64 * 16 + 32 * 16));
        // The FP8 builds of the dequantize-in-register kernels keep one scale (16 bytes) a stage, not four per weight row.
        has("matmul_fp8_dq_stream_r1", &["#define BRAIN_DQS_KB 128", "#define BRAIN_DQS_XB 256", "#define BRAIN_DQS_SW_BYTES 16"]);
        assert_eq!(fp8_dq_stream_dynamic_shared_bytes(64, 64, 3), 3 * (64 * 128 + 64 * 256 + 16));
        assert_eq!(fp8_dq_stream_dynamic_shared_bytes(64, 64, 3) + 3 * (64 * 16 - 16), i8_dq_stream_dynamic_shared_bytes(64, 64, 3));
        has("matmul_fp8_dq_wgmma", &["#define BRAIN_DQW_S_BYTES (BRAIN_DQW_BN * 2 * 4)", "#define BRAIN_DQW_X_BYTES (BRAIN_DQW_BM * 128)", "#define BRAIN_DQW_R_BYTES (BRAIN_DQW_BN * BRAIN_DQW_BK)", "#define BRAIN_DQW_STAGES 5"]);
        assert_eq!((128 * 128 + 128 * 64 + 128 * 2 * 4) % 1024, 0, "a ring stage is a whole number of KiB, so every swizzled tile stays 1024-byte aligned");
        for name in ["matmul_fp8_dq_mma_o2", "matmul_fp8_dq_mma_o2_bf16o"] {
            has(name, &["#define BRAIN_FQM_X_BYTES (BRAIN_FQM_BM * BRAIN_FQM_BK * 2)", "#define BRAIN_FQM_W_BYTES (BRAIN_FQM_BN * BRAIN_FQM_BK)", "#define BRAIN_FQM_S_BYTES 128", "#define BRAIN_FQM_BM 128", "#define BRAIN_FQM_BN 128", "#define BRAIN_FQM_BK 64"]);
        }
        has("matmul_fp8_dq_mma_o2", &["#define BRAIN_FQM_STAGES 3", "#define BRAIN_FQM_MIN_BLOCKS 2", "#define BRAIN_FQM_THREADS 128"]);
        assert_eq!(FP8_DQ_MMA_O2_DYNAMIC_SHARED_BYTES, 3 * (128 * 128 + 128 * 64 + 128));
        const { assert!(2 * (FP8_DQ_MMA_O2_DYNAMIC_SHARED_BYTES + 1024) <= 164 * 1024, "two blocks of the o2 build fit an SM80's shared memory") };
        has("matmul_fp8_wgmma", &["#define BRAIN_FW_STAGES 4", "#define BRAIN_FW_X_BYTES (BRAIN_FW_BM * 128)", "#define BRAIN_FW_W_BYTES (BRAIN_FW_BN * 128)", "#define BRAIN_FW_S_BYTES 1024"]);
        has(
            "flash_prefill_f16_hd256_wg_kv8",
            &[
                "#define WG_TILE_BYTES 32768",
                "#define WG_RAW_BYTES (WG_KEYS * 256)",
                "#define WG_OFF_K (WG_OFF_Q + 2 * WG_TILE_BYTES)",
                "#define WG_OFF_V (WG_OFF_K + 2 * WG_TILE_BYTES)",
                "#define WG_OFF_RAWK (WG_OFF_V + WG_TILE_BYTES)",
                "#define WG_OFF_RAWV (WG_OFF_RAWK + 2 * WG_RAW_BYTES)",
                "#define WG_OFF_RSK (WG_OFF_RAWV + 2 * WG_RAW_BYTES)",
                "#define WG_OFF_RSV (WG_OFF_RSK + 512)",
                "#define WG_OFF_KS (WG_OFF_RSV + 512)",
                "#define WG_OFF_VS (WG_OFF_KS + 512)",
                "#define WG_OFF_BAR (WG_OFF_VS + 256)",
                "#define WG_SMEM_END (WG_OFF_BAR + 64)",
            ],
        );
        for name in ["flash_prefill_f16_hd256_wgs", "flash_prefill_f16_hd128_wgs"] {
            has(
                name,
                &[
                    "#define WGS_KEYS 128",
                    "#define WGS_ATOM_BYTES 16384",
                    "#define WGS_TILE_BYTES (WGS_KEYS * HD * 2)",
                    "#define WGS_STRIDE (2 * WGS_TILE_BYTES + 1024)",
                    "#define WGS_OFF_STAGE_V WGS_TILE_BYTES",
                    "#define WGS_OFF_STAGE_KS (2 * WGS_TILE_BYTES)",
                    "#define WGS_OFF_STAGE_VS (2 * WGS_TILE_BYTES + 512)",
                    "#define WGS_Q_BYTES (64 * HD * 2)",
                    "#define WGS_OFF_K (WGS_OFF_Q + 2 * WGS_Q_BYTES)",
                    "#define WGS_OFF_V (WGS_OFF_K + WGS_TILE_BYTES)",
                    "#define WGS_OFF_KS (WGS_OFF_V + WGS_TILE_BYTES)",
                    "#define WGS_OFF_VS (WGS_OFF_KS + 512)",
                    "#define WGS_OFF_BAR (WGS_OFF_VS + 512)",
                    "#define WGS_SMEM_END (WGS_OFF_BAR + 64)",
                ],
            );
        }
        // The head_dim 256 form as it was measured (knowledge 405, 434): one 64 KiB stage a plane, 132096-byte records.
        assert_eq!(flash_prefill_wgs_dynamic_shared_bytes(256), 2 * 32768 + 2 * 65536 + 2 * 512 + 64 + 1024);
        assert_eq!(flash_prefill_wgs_record_bytes(256), 132096);
        assert_eq!(flash_prefill_wgs_dynamic_shared_bytes(128), 2 * 16384 + 2 * 32768 + 2 * 512 + 64 + 1024);
        assert_eq!(flash_prefill_wgs_record_bytes(128), 2 * 32768 + 1024);
        has("matmul_fp8_wgmma_swap_n64b64", &["#define BRAIN_FS_STAGES 4", "#define BRAIN_FS_X_BYTES (BRAIN_FS_NX * 128)", "#define BRAIN_FS_W_BYTES (BRAIN_FS_BN * 128)", "#define BRAIN_FS_S_BYTES 512"]);
        assert_eq!(fp8_wgmma_swap_dynamic_shared_bytes(128, 64, 4), 4 * (128 * 128 + 64 * 128 + 512) + 1024);
        assert_eq!(fp8_wgmma_tma_dynamic_shared_bytes(5), 5 * (128 * 128 * 2 + 1024 + 16) + 1024);
        has("matmul_fp8_wgmma_tma", &["#define BRAIN_FWT_STAGES 5", "#define BRAIN_FWT_MAX_CTAS 132  // grid size at most, and the SM slots of the maps", "#define BRAIN_FWT_X_BYTES (BRAIN_FWT_BM * 128)", "#define BRAIN_FWT_W_BYTES (BRAIN_FWT_BN * 128)", "#define BRAIN_FWT_S_BYTES 1024"]);
        assert_eq!(fp8_wgmma_tma_n256_dynamic_shared_bytes(4), 4 * (128 * 128 + 256 * 128) + 1024 + 16 * 1024 + 1024);
        has("matmul_fp8_wgmma_tma_n256", &["#define BRAIN_FWT_STAGES 4", "#define BRAIN_FWT_MAX_CTAS 132  // grid size at most, and the SM slots of the maps", "#define BRAIN_FWT_X_BYTES (BRAIN_FWT_BM * 128)", "#define BRAIN_FWT_W_BYTES (BRAIN_FWT_BN * 128)", "#define BRAIN_FWT_BN 256"]);
        assert_eq!(nvfp4_wgmma_dynamic_shared_bytes(3), 3 * (256 * 128 + 128 * 128 + 128 * 64 + 128 * 16) + 256 + 1024);
        has(
            "matmul_nvfp4_wgmma",
            &["#define BRAIN_NW_STAGES 3", "#define BRAIN_NW_MAX_CTAS 132", "#define BRAIN_NW_BM 256", "#define BRAIN_NW_BN 128", "#define BRAIN_NW_THREADS 512", "#define BRAIN_NW_A_BYTES (BRAIN_NW_BM * 128)", "#define BRAIN_NW_C_BYTES (BRAIN_NW_BN * 64)", "#define BRAIN_NW_S_BYTES (BRAIN_NW_BN * 16)"],
        );
        assert_eq!(FP8_WGMMA_DYNAMIC_SHARED_BYTES, 4 * (128 * 128 * 2 + 1024) + 1024);
        assert_eq!((128 * 128 * 2 + 1024) % 1024, 0);
        has(
            "matmul_i8_wgstream_n64_s2",
            &[
                "#define BRAIN_WGS_WGS 2",
                "#define BRAIN_WGS_STAGES 4",
                "#define BRAIN_WGS_KB 128",
                "#define BRAIN_WGS_BM (64 * BRAIN_WGS_WGS)",
                "#define BRAIN_WGS_W_BYTES (BRAIN_WGS_BM * BRAIN_WGS_KB)",
                "#define BRAIN_WGS_X_BYTES (BRAIN_WGS_N * BRAIN_WGS_KB)",
                "#define BRAIN_WGS_SW_BYTES (BRAIN_WGS_BM * 16)",
                "#define BRAIN_WGS_SX_BYTES (BRAIN_WGS_N * 16)",
                "#define BRAIN_WGS_XP_BYTES (2 * 4 * BRAIN_WGS_XP_PAIRS * 16)",
                "#define BRAIN_WGS_XP_PAIRS (BRAIN_WGS_N / 2)",
            ],
        );
        for n in [64u32, 128] {
            let stage = 128 * 128 + n * 128 + 128 * 16 + n * 16;
            assert_eq!(i8_wgstream_dynamic_shared_bytes(n), 4 * stage + 2 * 4 * (n / 2) * 16 + 1024);
        }
    }

    #[test]
    fn the_f32_gemv_source_and_the_rust_constant_agree_on_the_row_tile() {
        let src = get("matmul_f32_gemv").expect("registered").src;
        assert!(
            src.contains(&format!("#define BRAIN_F32G_ROWS {F32_GEMV_TILE_ROWS}\n")),
            "matmul_f32_gemv.cu must define BRAIN_F32G_ROWS as {F32_GEMV_TILE_ROWS}"
        );
    }

    /// Every registered kernel is offered by name from its own floor upward and never below it.
    #[test]
    fn a_named_kernel_is_offered_exactly_from_its_own_floor() {
        for k in ALL {
            let below = if k.min_cc.1 > 0 { (k.min_cc.0, k.min_cc.1 - 1) } else { (k.min_cc.0 - 1, 9) };
            assert!(get_at(k.name, below).is_none(), "{} offered below its floor", k.name);
            for cc in [k.min_cc, (k.min_cc.0, k.min_cc.1 + 1), (k.min_cc.0 + 1, 0)] {
                assert_eq!(get_at(k.name, cc).map(|g| g.name), Some(k.name), "{} not offered at {cc:?}", k.name);
            }
        }
    }

    #[test]
    fn the_gemv_source_and_the_rust_constant_agree_on_where_the_tensor_core_block_starts() {
        let src = get("matmul_i8_gemv").expect("registered").src;
        assert!(
            src.contains(&format!("#define BRAIN_I8G_MMA_MIN_ROWS {I8_GEMV_MMA_MIN_ROWS}\n")),
            "matmul_i8_gemv.cu must define BRAIN_I8G_MMA_MIN_ROWS as {I8_GEMV_MMA_MIN_ROWS}"
        );
    }

    use super::*;

    /// The shipped table obeys its own invariants.
    #[test]
    fn the_shipped_registry_is_well_formed() {
        let errs = check_table(ALL);
        assert!(errs.is_empty(), "kernels-cuda registry violations:\n  {}", errs.join("\n  "));
        assert!(!ALL.is_empty(), "the registry ships at least one native kernel");
    }

    /// A block count must COVER the output, at shapes that divide the tile
    /// and at shapes that do not - an under-count leaves real output
    /// elements never written, which is silent corruption rather than a
    /// crash (the same failure mode the WGSL thread-count formula's own
    /// regression test exists for).
    #[test]
    fn the_block_count_covers_every_output_element() {
        for k in ALL {
            for (m, n) in [(1u32, 1u32), (64, 64), (65, 64), (64, 65), (300, 260), (37, 53), (513, 257)] {
                let blocks = k.blocks_for(m, n);
                assert!(
                    (blocks as u64) * (k.tile.0 as u64) * (k.tile.1 as u64) >= (m as u64) * (n as u64),
                    "{}: {blocks} blocks of {:?} do not cover a {m}x{n} output",
                    k.name,
                    k.tile
                );
            }
        }
    }

    const GENERIC: &str = "extern \"C\" __global__ void bk_matmul_generic(const float* a) {}";
    const TUNED: &str = "extern \"C\" __global__ void bk_matmul_dp4a(const int* a) { __dp4a(0, 0, 0); }";

    static FIXTURE: &[CudaKernel] = &[
        CudaKernel {
            name: "matmul_generic",
            op: Op::MatMul,
            weight: Dtype::F32,
            by_name: false,
            source: ImplSource::Tuned,
            min_cc: (5, 0),
            entry: "bk_matmul_generic",
            what: "generic fp32 GEMM",
            reported: "native:matmul_generic",
            block_dim: 64,
            tile: (1, 64),
            shared_bytes: 0,
            programmatic: false,
            src: GENERIC,
        },
        CudaKernel {
            name: "matmul_dp4a",
            op: Op::MatMul,
            weight: Dtype::F32,
            by_name: false,
            source: ImplSource::Tuned,
            min_cc: DP4A_MIN_CC,
            entry: "bk_matmul_dp4a",
            what: "packed-int8 GEMM over the four-way dot product",
            reported: "native:matmul_dp4a",
            block_dim: 128,
            tile: (32, 32),
            shared_bytes: 1024,
            programmatic: false,
            src: TUNED,
        },
    ];

    /// The resolution rule: highest declared floor at or below the device's
    /// queried capability. Asserted at a capability BELOW both floors, at
    /// one that admits only the generic kernel, and at one far above both -
    /// the last standing in for any future architecture, which must keep
    /// getting the most specialised kernel rather than nothing.
    #[test]
    fn the_highest_eligible_floor_wins_at_any_capability() {
        assert!(best_for(FIXTURE, Op::MatMul, Dtype::F32, (3, 5)).is_none());
        assert_eq!(best_for(FIXTURE, Op::MatMul, Dtype::F32, (6, 0)).unwrap().name, "matmul_generic");
        assert_eq!(best_for(FIXTURE, Op::MatMul, Dtype::F32, DP4A_MIN_CC).unwrap().name, "matmul_dp4a");
        assert_eq!(best_for(FIXTURE, Op::MatMul, Dtype::F32, (12, 0)).unwrap().name, "matmul_dp4a");
        // An operator the table says nothing about resolves to nothing, on
        // every device - never to "the closest thing available".
        assert!(best_for(FIXTURE, Op::RmsNorm, Dtype::F32, (12, 0)).is_none());
    }

    /// The weight tier is part of an implementation's identity: the int8 GEMV
    /// has a HIGHER floor than the fp32 matmul for the same operator, so
    /// resolving by operator alone would hand the fp32 provider a kernel that
    /// reads packed int8 - a wrong answer, not a crash.
    #[test]
    fn the_weight_tier_selects_the_kernel_not_just_the_operator() {
        let f32_k = find(Op::MatMul, Dtype::F32, (9, 0)).expect("fp32 matmul ships");
        let i8_k = find(Op::MatMul, Dtype::I8, (9, 0)).expect("int8 gemv ships");
        assert_eq!(f32_k.name, "matmul_f32_tiled");
        assert_eq!(i8_k.name, "matmul_i8_gemv");
        // The packed-int8 GEMV now serves from the TOOLCHAIN baseline too: its
        // body gates `__dp4a` behind `__CUDA_ARCH__ >= 610` and carries an
        // exact emulation below that, so a Maxwell card is served by the same
        // streaming kernel rather than falling back to the WGSL tier. The
        // capability axis is still live where it belongs - the tensor-core
        // int8 siblings keep their own, higher floors.
        assert_eq!(find(Op::MatMul, Dtype::I8, (5, 0)).map(|k| k.name), Some("matmul_i8_gemv"));
        assert_eq!(get("matmul_i8_mma").map(|k| k.min_cc), Some(MMA_S8_MIN_CC));
        assert_eq!(get("matmul_i8_gemv_wide").map(|k| k.min_cc), Some(MMA_S8_MIN_CC));
        // The q4 GEMV is its own entry, never the int8 one.
        assert_eq!(find(Op::MatMul, Dtype::Q4, (9, 0)).map(|k| k.name), Some("matmul_q4_gemv"));
        // A tier nothing ships resolves to nothing.
        assert!(find(Op::MatMul, Dtype::NF4, (9, 0)).is_none());
        // The tier-blind lookup the policy ledger uses sees the highest floor
        // among the directly-resolvable (non-`by_name`) matmuls: the streaming
        // family's baseline, now that it emulates below 6.1.
        assert_eq!(best_for_any_tier(ALL, Op::MatMul, (9, 0)).map(|k| k.min_cc), Some(BASELINE_MIN_CC));
    }

    /// A kernel's header explaining which instructions it avoids is PROSE,
    /// not a use of them. Before this was fixed, the shipped kernel failed
    /// its own registry check for saying in its header that it carries no
    /// aliasing promise - the scan could not tell a sentence from a
    /// declaration, exactly as the WGSL work-group-size scan once could not.
    #[test]
    fn an_instruction_named_only_in_a_comment_is_not_a_use_of_it() {
        static PROSE: &[CudaKernel] = &[CudaKernel {
            name: "prose_only",
            op: Op::MatMul,
            weight: Dtype::F32,
            by_name: false,
            source: ImplSource::Tuned,
            // Below DP4A's floor on purpose: the header mentions the
            // instruction, the body does not use it, and only the body counts.
            min_cc: BASELINE_MIN_CC,
            entry: "bk_prose",
            what: "mentions __dp4a and __restrict__ in its header and uses neither",
            reported: "native:prose_only",
            block_dim: 64,
            tile: (1, 64),
            shared_bytes: 0,
            programmatic: false,
            src: "// no __restrict__ here, and no __dp4a either\n\
                  extern \"C\" __global__ void bk_prose(const float* a) {}\n",
        }];
        assert!(check_table(PROSE).is_empty(), "{:?}", check_table(PROSE));
    }

    /// A tensor-core instruction below its capability floor is a violation unless the kernel gates it on
    /// the capability itself and carries a body for the older parts (as `matmul_i8_gemv` does).
    #[test]
    fn a_kernel_may_declare_an_older_floor_only_if_it_gates_its_tensor_core_instructions() {
        const UNGATED: &str = "extern \"C\" __global__ void bk_mma(const int* a) { asm volatile(\"mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {}\"); }";
        const GATED: &str = "#if __CUDA_ARCH__ >= 800\nextern \"C\" __global__ void bk_mma(const int* a) { asm volatile(\"mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {}\"); }\n#else\nextern \"C\" __global__ void bk_mma(const int* a) {}\n#endif\n";
        let kernel = |src: &'static str| CudaKernel {
            name: "mma_probe",
            op: Op::MatMul,
            weight: Dtype::I8,
            by_name: false,
            source: ImplSource::Tuned,
            min_cc: DP4A_MIN_CC,
            entry: "bk_mma",
            what: "probe",
            reported: "native:mma_probe",
            block_dim: 64,
            tile: (1, 64),
            shared_bytes: 0,
            programmatic: false,
            src,
        };
        let joined = check_table(&[kernel(UNGATED)]).join("\n");
        assert!(joined.contains("issues mma.sync/cp.async but declares min_cc"), "{joined}");
        assert!(check_table(&[kernel(GATED)]).is_empty(), "{:?}", check_table(&[kernel(GATED)]));
    }

    /// The same self-gating rule for `__dp4a`: a kernel whose body issues the
    /// instruction only above compute capability 6.1 (and carries an emulated
    /// body for the rest) may declare the toolchain baseline - which is what
    /// lets the streaming int8 GEMV/GEMM family serve a Maxwell card instead
    /// of vanishing there.
    #[test]
    fn a_kernel_may_declare_an_older_floor_only_if_it_gates_its_dp4a_itself() {
        const UNGATED: &str = "extern \"C\" __global__ void bk_dot(const int* a) { __dp4a(a[0], a[1], 0); }";
        const GATED: &str = "__device__ int bk_dot4(unsigned a, unsigned b, int c) {\n#if __CUDA_ARCH__ >= 610\n    return __dp4a((int)a, (int)b, c);\n#else\n    return c;\n#endif\n}\nextern \"C\" __global__ void bk_dot(const unsigned* a) { bk_dot4(a[0], a[1], 0); }";
        let kernel = |src: &'static str| CudaKernel {
            name: "dp4a_probe",
            op: Op::MatMul,
            weight: Dtype::I8,
            by_name: false,
            source: ImplSource::Tuned,
            min_cc: BASELINE_MIN_CC,
            entry: "bk_dot",
            what: "probe",
            reported: "native:dp4a_probe",
            block_dim: 64,
            tile: (1, 64),
            shared_bytes: 0,
            programmatic: false,
            src,
        };
        // One gated helper does not excuse a second, raw use elsewhere in the file.
        const GATED_PLUS_RAW: &str = "__device__ int bk_dot4(unsigned a, unsigned b, int c) {\n#if __CUDA_ARCH__ >= 610\n    return __dp4a((int)a, (int)b, c);\n#else\n    return c;\n#endif\n}\nextern \"C\" __global__ void bk_dot(const int* a) { __dp4a(a[0], a[1], 0); }";
        let joined = check_table(&[kernel(UNGATED)]).join("\n");
        assert!(joined.contains("uses __dp4a but declares min_cc"), "{joined}");
        let joined = check_table(&[kernel(GATED_PLUS_RAW)]).join("\n");
        assert!(joined.contains("uses __dp4a but declares min_cc"), "{joined}");
        assert!(check_table(&[kernel(GATED)]).is_empty(), "{:?}", check_table(&[kernel(GATED)]));
    }

    #[test]
    fn the_invariants_catch_a_mis_declared_entry() {
        static BAD: &[CudaKernel] = &[
            CudaKernel {
                name: "matmul_dp4a",
                op: Op::MatMul,
                weight: Dtype::F32,
                by_name: false,
                source: ImplSource::Generated,
                min_cc: (5, 0),
                entry: "bk_missing",
                what: "",
                reported: "matmul_dp4a",
                block_dim: 33,
                tile: (0, 8),
                shared_bytes: PORTABLE_SHARED_BYTES + 1,
                programmatic: false,
                src: TUNED,
            },
            CudaKernel {
                name: "matmul_dp4a",
                op: Op::MatMul,
                weight: Dtype::F32,
                by_name: false,
                source: ImplSource::Tuned,
                min_cc: (5, 0),
                entry: "bk_matmul_dp4a",
                what: "duplicate name",
                reported: "native:matmul_dp4a",
                block_dim: 64,
                tile: (16, 16),
                shared_bytes: 0,
                programmatic: false,
                src: TUNED,
            },
        ];
        let errs = check_table(BAD);
        let joined = errs.join("\n");
        assert!(joined.contains("duplicate kernel name"), "{joined}");
        assert!(joined.contains("declares tier Generated"), "{joined}");
        assert!(joined.contains("does not appear in its source"), "{joined}");
        assert!(joined.contains("no @what line"), "{joined}");
        assert!(joined.contains("below the capability that introduced it"), "{joined}");
        assert!(joined.contains("is not a non-zero multiple of the warp granularity"), "{joined}");
        assert!(joined.contains("covers no output"), "{joined}");
        assert!(joined.contains("bytes of __shared__, above the"), "{joined}");
        assert!(joined.contains("reports itself as"), "{joined}");
    }
}
