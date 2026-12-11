// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Transparent NATIVE kernel upgrades - a native kernel a model inherits
//! without knowing it exists, on the devices whose backend can compile it.
//!
//! Swedish Embedded AB implements memory-bandwidth-bound inference kernels
//! for its clients. If your team needs expertise in getting quantised LLM
//! decode onto the roofline of the memory system, you can procure our
//! services by sending an email to info@swedishembedded.com.
//!
//! [`crate::upgrade`] redirects a registered WGSL kernel to a faster WGSL
//! sibling. This module is its second tier: a row here may redirect a
//! dispatch to a registry kernel from `kernels_cuda` instead, through
//! `Backend::register_native`/`step_native`. The contract is `upgrade`'s -
//! same uniform, same bindings, same output layout - so no call site sees the
//! substitution. The int8 rows also keep the WGSL tier's reduction order and
//! are gated on the raw bits; the dense conv rows accumulate the same
//! reduction with fused multiply-adds and are gated on the fp32 summation
//! bound against an f64 oracle and on exact agreement where the arithmetic is
//! exact (`tests/conv2d_native.rs`); the flash attention row reorders its sums
//! and is held to a stated tolerance against an f64 oracle and to no worse
//! accuracy than the WGSL tier (`tests/flash_bidir_native.rs`).
//!
//! Three conditions, each a queried fact and none a backend name:
//!
//! 1. the WGSL upgrade for the same kernel is ACTIVE on this device, so the
//!    capability policy in `backend_api::select` has already said this
//!    regime wants a workgroup-per-output GEMV at all;
//! 2. the device reports a compute capability, and the registry has a kernel
//!    for this operator and weight tier at or below it;
//! 3. the backend accepts the kernel's source (`register_native` is `Some`).
//!    Every backend that cannot compile CUDA C++ answers `None`, so the
//!    redirect declines there by the same mechanism the CUDA provider does.
//!
//! A dispatch whose shape is outside what the native kernel serves keeps the
//! WGSL tier: the redirect is per dispatch, not per handle.
//!
//! [`set_native_kernels`]`(false)` - which an application calls before it
//! builds any handle, the CLI from its `--no-native-kernels` flag - pins every
//! dispatch to the WGSL tier: the A/B switch the native kernels' own
//! measurements are taken with.

use backend_api::select::{Dtype, Op};
use backend_api::{BindKind, Backend, CudaLaunch, NativeId, NativeSpec};

/// The arithmetic the fp32 training GEMMs of a handle (`matmul`, `matmul_reg3`, `matmul_dx_reg`, `matmul_dw_reg`)
/// run on a CUDA device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Fp32Gemm {
    /// The reference arithmetic: one accumulator per output, product and sum each rounded, `k` ascending. Every kernel
    /// is bit-identical to its WGSL source, which is what gradient checks and cross-backend parity are stated against.
    #[default]
    Reference,
    /// One fused multiply-add per term, on the kernel shape that fills the card ([`FMA_LADDERS`]): deterministic
    /// (a fixed summation order, whatever the launch), within the fp32 summation bound of the exact result, not bit for
    /// bit the reference.
    Fma,
}

/// How a [`Row`] names the registry entry it redirects to.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Target {
    /// The registry's best entry for an operator over a weight tier at the
    /// device's capability ([`kernels_cuda::find`]).
    Operator { op: Op, weight: Dtype },
    /// One named entry - a kernel asked for by name rather than resolved by
    /// operator - offered when the device meets its own floor.
    Named(&'static str),
}

impl Target {
    fn resolve(self, cc: kernels_cuda::Cc) -> Option<&'static kernels_cuda::CudaKernel> {
        match self {
            Target::Operator { op, weight } => kernels_cuda::find(op, weight, cc),
            Target::Named(name) => kernels_cuda::get_at(name, cc),
        }
    }
}

/// One drop-in native replacement for a registered kernel.
pub(crate) struct Row {
    /// The kernel name models register and dispatch by index.
    pub slow: &'static str,
    /// The `kernels_cuda` registry entry the dispatch is redirected to.
    pub target: Target,
    /// The storage/uniform bindings of `slow`, in order - the native kernel
    /// takes the identical list.
    pub bindings: &'static [BindKind],
    /// Whether the native kernel serves a dispatch of these caller params.
    pub serves: fn(&[u32]) -> bool,
    /// The BLOCK count a served dispatch launches, from the caller's params
    /// and the registry entry's declared tile. The kernel reconstructs its
    /// own tile from the flat block index by the same rule.
    pub blocks: fn(&[u32], (u32, u32)) -> u32,
    /// Whether `slow` must also have an ACTIVE [`crate::upgrade`] row on this
    /// device (condition 1 of the module doc). A kernel with no WGSL sibling to
    /// upgrade to - there is no regime choice to defer to - says `false`.
    pub requires_wgsl_upgrade: bool,
    /// Words a binding window must start on for this kernel to run (`1` = any). A candidate that copies 16 bytes
    /// at a time cannot take a sliced binding that starts mid-vector; the dispatch then keeps a candidate that can.
    pub align_words: u64,
    /// The activation and weight forms the native kernel consumes: what the dispatch must hand it and what the
    /// tuner grades its error against ([`Input`]).
    pub input: Input,
    /// Launch shape beyond the source (cluster, dynamic shared memory); `programmatic` comes from the registry entry.
    pub launch: CudaLaunch,
}

/// The form a candidate of an int8-weight linear reads its activations in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActFormat {
    /// The activations quantised to int8 with one scale per 32 elements (`quant_pack`), the form every integer-MMA
    /// candidate consumes. Its storage resolution is half a quantisation step of the group.
    Int8Group32,
    /// The fp32 activations rounded to bf16 (round-to-nearest-even, one `cast_f32_bf16`), the form a bf16
    /// tensor-core candidate consumes. No quantisation step and no scale operand: its resolution is the bf16 ulp.
    Bf16,
    /// The fp32 activations quantised to E4M3 with one f32 scale per row per 128 elements (`quant_e4m3_128`): the form of the
    /// FP8 tensor-core GEMM. Its storage resolution is E4M3's (three mantissa bits) at the block's scale.
    Fp8Group128,
}

/// How a candidate reads the stored weights (int8 codes with one f32 scale per 32 elements).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightRead {
    /// Codes and scales are consumed separately and exactly (an integer product per group, scaled afterwards).
    Stored,
    /// `code * scale` is formed in registers per element and rounded to bf16 for the tensor core.
    Bf16,
}

/// The input formats of one candidate. They decide which buffers the dispatch binds (the packed activations and their
/// scales, or the bf16 rows) and the storage resolution `native_tune` measures a candidate's error against: a
/// candidate is admitted when its error stays within a factor of the error of rounding ITS inputs to these formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Input {
    pub act: ActFormat,
    pub weight: WeightRead,
}

impl Input {
    /// The integer-MMA candidates: int8 group-quantised activations, stored weights.
    pub const PACKED: Input = Input { act: ActFormat::Int8Group32, weight: WeightRead::Stored };
    /// The dequantize-in-register candidates: bf16 activations, weights `code * scale` rounded to bf16.
    pub const DEQUANT_BF16: Input = Input { act: ActFormat::Bf16, weight: WeightRead::Bf16 };
    /// The FP8 tensor-core candidates: E4M3 activations with a scale per 128, the weights as stored.
    pub const FP8_NATIVE: Input = Input { act: ActFormat::Fp8Group128, weight: WeightRead::Stored };
}

/// The bindings of a [`Input::DEQUANT_BF16`] candidate: params, the bf16 activation rows, the int8 weight codes, the
/// weight scales, the output. There is no activation scale: nothing is quantised.
pub(crate) const I8_DEQUANT_BINDINGS: &[BindKind] =
    &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite];

/// `Params { m, .., n }`: one block covers `tile.0` rows of x by `tile.1`
/// weight rows, the count `CudaKernel::blocks_for` states.
fn gemm_blocks(p: &[u32], tile: (u32, u32)) -> u32 {
    output_blocks::<0, 2>(p, tile)
}

/// The blocks that cover an output whose height and width are `params[ROWS]` and `params[COLS]`, one `tile` each.
fn output_blocks<const ROWS: usize, const COLS: usize>(p: &[u32], tile: (u32, u32)) -> u32 {
    p[ROWS].div_ceil(tile.0) * p[COLS].div_ceil(tile.1)
}

/// `matmul_i8_gemv.wgsl`'s bindings: params, `xq`, `wq`, `sx`, `sw`, `out`.
const I8_GEMV_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
];

/// `matmul_kq_gemv.wgsl`'s and `matmul_kq_dyn.wgsl`'s bindings: params, `xq`,
/// `wq`, `sx`, `wsm`, `wd`, `xgs`, `out`.
const KQ_GEMV_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
];

/// `Params { m, kg, n }`. The kernel needs `K` to be a whole number of 32
/// element weight-scale groups (`kg % 8 == 0`, the WGSL kernel's own
/// contract). It serves the whole decode regime the WGSL GEMV does: a block
/// covers one tile of rows, and more rows take more blocks of the grid, each
/// re-streaming the weights - four passes at 32 rows is still far less than the
/// register-tiled prefill kernel's mostly idle 128x128 tiles cost there.
fn serves_i8_gemv(p: &[u32]) -> bool {
    let (m, kg, n) = match p {
        [m, kg, n, ..] => (*m, *kg, *n),
        _ => return false,
    };
    (1..=backend_api::select::DECODE_REGIME_MAX_ROWS).contains(&m) && n >= 1 && kg >= 8 && kg % 8 == 0
}

/// The batched decode candidates of the int8 slot: the tensor-core block of the GEMV and the tiled tensor-core
/// GEMMs serve from the first row count whose result is not bit-identical to the single-row dp4a block
/// ([`kernels_cuda::I8_GEMV_MMA_MIN_ROWS`]), so a group of rows the exact-decode contract keeps on the dp4a
/// block never reaches a candidate that would change its bits.
fn serves_i8_batched(p: &[u32], max_rows: u32, kg_multiple: u32) -> bool {
    match p {
        [m, kg, n, ..] => {
            (kernels_cuda::I8_GEMV_MMA_MIN_ROWS..=max_rows).contains(m) && *n >= 1 && *kg >= 8 && kg % kg_multiple == 0
        }
        _ => false,
    }
}

/// The wide tensor-core GEMV: any whole number of scale groups.
fn serves_i8_gemv_wide(p: &[u32]) -> bool {
    serves_i8_batched(p, backend_api::select::DECODE_REGIME_MAX_ROWS, 8)
}

/// The weight-streaming candidate serves the batched rows the tensor-core block serves, whole scale groups of K.
fn serves_i8_stream(p: &[u32]) -> bool {
    serves_i8_batched(p, backend_api::select::DECODE_REGIME_MAX_ROWS, 8)
}

/// Blocks of the weight-streaming candidate split over `SPLIT` blocks of a cluster: one tile of weight rows a cluster.
fn i8_stream_blocks<const SPLIT: u32>(p: &[u32], tile: (u32, u32)) -> u32 {
    p[2].div_ceil(tile.1) * SPLIT
}

/// Cluster shape and dynamic shared memory of the weight-streaming candidate at a split of `split` blocks, `bn` weight
/// rows a block, room for `rows` rows of x and `stages` stages.
const fn i8_stream_launch(split: u32, bn: u32, rows: u32, stages: u32) -> CudaLaunch {
    CudaLaunch {
        dynamic_shared_bytes: kernels_cuda::i8_stream_dynamic_shared_bytes(bn, rows, stages),
        shared_opt_in: true,
        cluster: if split > 1 { Some([split, 1, 1]) } else { None },
        ..CudaLaunch::NONE
    }
}

/// Cluster shape and dynamic shared memory of the dequantize-in-register streaming candidate at a split of `split`
/// blocks, `bn` weight rows a block, room for `rows` rows of x and `stages` stages.
const fn i8_dq_stream_launch(split: u32, bn: u32, rows: u32, stages: u32) -> CudaLaunch {
    CudaLaunch {
        dynamic_shared_bytes: kernels_cuda::i8_dq_stream_dynamic_shared_bytes(bn, rows, stages),
        shared_opt_in: true,
        cluster: if split > 1 { Some([split, 1, 1]) } else { None },
        ..CudaLaunch::NONE
    }
}

/// The many-row weight-streaming candidates serve the rows past the decode regime up to
/// [`kernels_cuda::I8_STREAM_MANY_ROWS`]: a step of a large batch is still bound by reading the weights once.
fn serves_i8_stream_many(p: &[u32]) -> bool {
    match p {
        [m, kg, n, ..] => {
            (backend_api::select::DECODE_REGIME_MAX_ROWS + 1..=kernels_cuda::I8_STREAM_MANY_ROWS).contains(m) && *n >= 1 && *kg >= 8 && kg % 8 == 0
        }
        _ => false,
    }
}

/// The warpgroup weight-streaming candidates serve up to `ROWS` rows of x past the decode regime, whole 128-byte k-tiles.
fn serves_i8_wgstream<const ROWS: u32>(p: &[u32]) -> bool {
    match p {
        [m, kg, n, ..] => (backend_api::select::DECODE_REGIME_MAX_ROWS + 1..=ROWS).contains(m) && *n >= 1 && *kg >= 32 && kg % 32 == 0,
        _ => false,
    }
}

/// Launch of the warpgroup weight-streaming candidate for `xn` rows of x with K split over a cluster of `split` blocks.
const fn i8_wgstream_launch(split: u32, xn: u32) -> CudaLaunch {
    CudaLaunch {
        dynamic_shared_bytes: kernels_cuda::i8_wgstream_dynamic_shared_bytes(xn),
        shared_opt_in: true,
        cluster: Some([split, 1, 1]),
        arch: backend_api::ArchFeatures::Required,
        ..CudaLaunch::NONE
    }
}

/// The tiled tensor-core GEMM at a 16-row tile: `K` a multiple of 64 (two scale groups per staged k-tile).
fn serves_i8_mma_m16(p: &[u32]) -> bool {
    serves_i8_batched(p, 16, 16)
}

/// The tiled tensor-core GEMM at a 32-row tile.
fn serves_i8_mma_m32(p: &[u32]) -> bool {
    serves_i8_batched(p, backend_api::select::DECODE_REGIME_MAX_ROWS, 16)
}

/// The tuning slot of the prefill-sized int8 GEMM. The CUDA provider lowers the int8 prefill GEMM
/// (`provider::cuda`), not a redirect of a model-registered kernel, so its candidates are not rows of the
/// kernel `matmul_i8_dyn` (whose rows must stay bit-identical to the WGSL tier): they live under this virtual slot,
/// which a handle holds when its model registers `matmul_i8_dyn` (the provider's reference kernel), is tuned
/// by [`crate::native_tune`] like any slot, and is asked for by the provider through [`prefill_gemm`].
pub(crate) const PREFILL_SLOT: &str = "matmul_i8_prefill";

/// The pipeline-slot number of [`PREFILL_SLOT`]: past every model kernel index, so no dispatch redirect matches it.
pub(crate) const PREFILL_KIND: usize = usize::MAX;

/// The tuning slot of the FP8 linear (E4M3 weights with 128 x 128 block scales), every row count: like [`PREFILL_SLOT`] it is
/// not a redirect of a model-registered kernel but a virtual slot the handle holds when its model registers the FP8 GEMV
/// (`matmul_fp8_gemv*`), tuned by [`crate::native_tune`] and asked for through [`crate::Gpu::fp8_linear_step`].
pub(crate) const FP8_SLOT: &str = "matmul_fp8_native";

/// The pipeline-slot number of [`FP8_SLOT`]: past every model kernel index and [`PREFILL_KIND`].
pub(crate) const FP8_KIND: usize = usize::MAX - 1;

/// Rows of the prefill-sized GEMM candidates that need no more than the smallest tile: past the decode regime, up
/// to where a bigger tile fills the device.
const PREFILL_SMALL_MAX_ROWS: u32 = 128;

/// Whether `p` is a prefill-sized int8 GEMM `Params { m, kg, n }` every prefill candidate can run: rows past the
/// decode regime (the GEMV slot owns those), `K` a whole number of 64-element staged tiles, an output the 32-bit
/// row arithmetic covers.
fn serves_i8_prefill(p: &[u32]) -> bool {
    match p {
        [m, kg, n, ..] => {
            *m > backend_api::select::DECODE_REGIME_MAX_ROWS && *n >= 1 && *kg >= 16 && kg % 16 == 0 && u64::from(*m) * u64::from(*n) <= u64::from(u32::MAX)
        }
        _ => false,
    }
}

/// The scale block of an FP8 weight, `(bn, bk)`: one f32 scale per `bn` weight rows by `bk` elements of K, the scale plane
/// `[ceil(n / bn), ceil(k / bk)]` row-major.
pub type Fp8Block = (u32, u32);

/// The checkpoint convention's scale block (`weight_scale_inv` of 128 x 128): the one every FP8 candidate written for it serves.
pub const FP8_BLOCK_128: Fp8Block = (128, 128);

/// An FP8 linear's params, `[m, k/4, n, out, bn, bk]`: the shape, the output word (0, or [`FP8_OUT_BF16`] where the dispatch
/// asks for a bf16-output twin) and the weight's scale block. A candidate reads the words it needs; its row's `serves` decides
/// from all of them, so a candidate built for one block geometry never serves a weight scaled by another.
#[must_use]
pub fn fp8_params(m: u32, kg: u32, n: u32, block: Fp8Block) -> [u32; 6] {
    [m, kg, n, 0, block.0, block.1]
}

/// The scale block an FP8 linear's params name (`None` for params without one, which no FP8 candidate serves).
fn fp8_block(p: &[u32]) -> Option<Fp8Block> {
    match p {
        [_, _, _, _, bn, bk, ..] => Some((*bn, *bk)),
        _ => None,
    }
}

/// An FP8 linear's `Params { m, kg, n }` with any scale block: an output and a weight the 32-bit offsets of the kernels cover.
fn fp8_shape_any_block(p: &[u32]) -> Option<(u32, u32, u32)> {
    match p {
        [m, kg, n, ..] if *m >= 1 && *n >= 1 && *kg >= 1 && dq_offsets_fit(*kg, *n) && u64::from(*m) * u64::from(*n) <= u64::from(u32::MAX) => Some((*m, *kg, *n)),
        _ => None,
    }
}

/// An FP8 linear's `Params { m, kg, n }` of a 128 x 128-scaled weight ([`FP8_BLOCK_128`]), the geometry the Hopper and
/// streaming candidates are written for: K a whole number of 128-wide scale blocks (`kg % 32 == 0`).
fn fp8_shape(p: &[u32]) -> Option<(u32, u32, u32)> {
    fp8_shape_any_block(p).filter(|&(_, kg, _)| fp8_block(p) == Some(FP8_BLOCK_128) && kg >= 32 && kg.is_multiple_of(32))
}

/// The scale blocks the block-generic dequantising GEMM (`matmul_fp8_dq_mma*`) reads: a band of `bn` rows holds a warp's 32
/// weight rows whole (`bn` a multiple of 32) and a block of `bk` columns a 16-deep MMA step (`bk` a multiple of 16). The
/// 128 x 128 checkpoint convention and DeepSeek V4.1's 32 x 32 are both such blocks.
#[must_use]
pub fn fp8_block_generic(block: Fp8Block) -> bool {
    let (bn, bk) = block;
    bn >= 32 && bn.is_multiple_of(32) && bk >= 16 && bk.is_multiple_of(16)
}

/// The warp-level dequantising FP8 GEMM (compute capability 8.0): rows past the decode regime, any width, K a whole number of
/// 64-deep k-tiles, any [`fp8_block_generic`] scale block. Admission is the shapes the kernel computes correctly and nothing
/// else: where the portable path (the weight decoded to bf16, then the vendor bf16 GEMM) is faster - on an A100 from about
/// 2048 rows, and on narrow weights - the autotuner measures it so and names that path for the class
/// ([`crate::native_tune::PORTABLE`]).
fn serves_fp8_dq_mma(p: &[u32]) -> bool {
    fp8_shape_any_block(p).is_some_and(|(m, kg, _)| m > backend_api::select::DECODE_REGIME_MAX_ROWS && kg.is_multiple_of(16)) && fp8_block(p).is_some_and(fp8_block_generic)
}

/// The bf16-output twin of [`serves_fp8_dq_mma`]: a row of bf16 a whole number of words.
fn serves_fp8_dq_mma_bf16o(p: &[u32]) -> bool {
    asks_bf16_out(p) && serves_fp8_dq_mma(p) && p[2].is_multiple_of(2)
}

/// The dequantize-in-register streaming candidates of the FP8 linear: up to 64 rows with 64 weight rows a block.
fn serves_fp8_stream_narrow(p: &[u32]) -> bool {
    fp8_shape(p).is_some_and(|(m, ..)| m <= kernels_cuda::I8_STREAM_MANY_ROWS)
}

/// The wide FP8 streaming candidates: up to [`kernels_cuda::I8_DQ_STREAM_WIDE_ROWS`] rows with 128 weight rows a block.
fn serves_fp8_stream_wide(p: &[u32]) -> bool {
    fp8_shape(p).is_some_and(|(m, ..)| m <= kernels_cuda::I8_DQ_STREAM_WIDE_ROWS)
}

/// The f16-MMA FP8 streaming candidates: up to [`kernels_cuda::FP8_GEMV_F16_ROWS`] rows, a weight row a whole number of 128-wide scale blocks.
fn serves_fp8_gemv_f16(p: &[u32]) -> bool {
    fp8_shape(p).is_some_and(|(m, ..)| m <= kernels_cuda::FP8_GEMV_F16_ROWS)
}

/// One block per `tile.1` weight rows: the candidate keeps all of K inside the block.
fn fp8_gemv_f16_blocks(p: &[u32], tile: (u32, u32)) -> u32 {
    p[2].div_ceil(tile.1)
}

/// The Hopper FP8 GEMM: the rows a 128-row tile is worth filling, K a whole number of 128-wide scale blocks.
fn serves_fp8_wgmma(p: &[u32]) -> bool {
    fp8_shape(p).is_some_and(|(m, ..)| m > backend_api::select::DECODE_REGIME_MAX_ROWS)
}

/// The FP8 GEMM that stores its output through a tensor map: rows of 16-byte multiples.
fn serves_fp8_wgmma_tma_store(p: &[u32]) -> bool {
    serves_fp8_wgmma(p) && p[2].is_multiple_of(4)
}

/// The fourth word of an FP8 linear's params ([`fp8_params`]) that asks for the bf16-output twin of a candidate. The kernels
/// ignore it; only the twins' `serves` look at it, so a dispatch whose word is 0 - the tuner's classes, the f32 output - never
/// selects a twin.
pub(crate) const FP8_OUT_BF16: u32 = 1;

/// The bf16-output twin of an FP8 candidate that has one: the same arithmetic with the epilogue rounding to bf16.
pub(crate) fn fp8_bf16_out_twin(kernel: &str) -> Option<&'static str> {
    match kernel {
        "matmul_fp8_wgmma_tma_n256" => Some("matmul_fp8_wgmma_tma_n256_bf16o"),
        "matmul_fp8_dq_mma_o2" => Some("matmul_fp8_dq_mma_o2_bf16o"),
        _ => None,
    }
}

/// A twin serves the dispatch its base serves when the params ask for the bf16 output and a row is a whole number of 4-byte words.
fn asks_bf16_out(p: &[u32]) -> bool {
    p.get(3) == Some(&FP8_OUT_BF16) && p[2].is_multiple_of(2)
}

/// The twin that stores through the tensor map: a row of bf16 is a whole number of 16-byte units.
fn serves_fp8_wgmma_tma_store_bf16o(p: &[u32]) -> bool {
    asks_bf16_out(p) && serves_fp8_wgmma(p) && p[2].is_multiple_of(8)
}

/// A persistent grid: a block for every 128 x 128 tile up to the most the kernel keeps tensor maps for, each walking tiles `grid` apart.
fn fp8_persistent_blocks(p: &[u32], tile: (u32, u32)) -> u32 {
    gemm_blocks(p, tile).min(kernels_cuda::FP8_TMA_MAX_CTAS)
}

/// The swapped-operand Hopper FP8 GEMM: 17 to `NX` rows of x against the weights as the MMA's A operand.
fn serves_fp8_wgmma_swap<const NX: u32>(p: &[u32]) -> bool {
    fp8_shape(p).is_some_and(|(m, ..)| m > kernels_cuda::FP8_GEMV_F16_ROWS && m <= NX)
}

/// The tensor-memory-accelerator swap GEMM: 1 to 64 rows of x (the tensor map fills the tile's rows past them with zeros,
/// and a row past them is never stored), a row of the output a whole number of 8-byte words.
fn serves_fp8_wgmma_swap_tma(p: &[u32]) -> bool {
    fp8_shape(p).is_some_and(|(m, ..)| (1..=64).contains(&m)) && p[2].is_multiple_of(2)
}

/// Cluster shape and dynamic shared memory of the FP8 streaming candidate at a split of `split` blocks, `bn` weight rows
/// a block, room for `rows` rows of x and `stages` stages.
const fn fp8_dq_stream_launch(split: u32, bn: u32, rows: u32, stages: u32) -> CudaLaunch {
    CudaLaunch {
        dynamic_shared_bytes: kernels_cuda::fp8_dq_stream_dynamic_shared_bytes(bn, rows, stages),
        shared_opt_in: true,
        cluster: if split > 1 { Some([split, 1, 1]) } else { None },
        ..CudaLaunch::NONE
    }
}

/// The dequantize-in-register kernels address a weight element with a 32-bit offset (`n * K` bytes).
fn dq_offsets_fit(kg: u32, n: u32) -> bool {
    u64::from(kg) * 4 * u64::from(n) <= u64::from(u32::MAX)
}

/// The dequantize-in-register streaming candidates past the decode regime.
fn serves_i8_dq_stream_many(p: &[u32]) -> bool {
    serves_i8_stream_many(p) && dq_offsets_fit(p[1], p[2])
}

/// The wide dequantize-in-register streaming candidates: up to [`kernels_cuda::I8_DQ_STREAM_WIDE_ROWS`] rows of x past
/// the decode regime.
fn serves_i8_dq_stream_wide(p: &[u32]) -> bool {
    match p {
        [m, kg, n, ..] => {
            (backend_api::select::DECODE_REGIME_MAX_ROWS + 1..=kernels_cuda::I8_DQ_STREAM_WIDE_ROWS).contains(m) && *n >= 1 && *kg >= 8 && kg % 8 == 0 && dq_offsets_fit(*kg, *n)
        }
        _ => false,
    }
}

/// The dequantize-in-register prefill GEMM's shapes: rows past the decode regime, whole scale groups of K, an output the
/// 32-bit row arithmetic covers.
fn serves_i8_dq_prefill(p: &[u32]) -> bool {
    match p {
        [m, kg, n, ..] => *m > backend_api::select::DECODE_REGIME_MAX_ROWS && *n >= 1 && *kg >= 8 && kg % 8 == 0 && u64::from(*m) * u64::from(*n) <= u64::from(u32::MAX) && dq_offsets_fit(*kg, *n),
        _ => false,
    }
}

/// The dequantize-in-shared-memory prefill GEMMs (warp-level and Hopper warpgroup): those shapes with whole 64-deep
/// k-tiles.
fn serves_i8_dq_prefill_k64(p: &[u32]) -> bool {
    serves_i8_dq_prefill(p) && p[1].is_multiple_of(16)
}

/// The small-tile prefill candidate: the rows that do not fill a bigger tile.
fn serves_i8_prefill_small(p: &[u32]) -> bool {
    serves_i8_prefill(p) && p[0] <= PREFILL_SMALL_MAX_ROWS
}

/// The Hopper warpgroup candidate: whole 128-deep k-tiles.
fn serves_i8_prefill_wgmma(p: &[u32]) -> bool {
    serves_i8_prefill(p) && p[1].is_multiple_of(32)
}

/// `matmul_q4_gemv`'s (and `matmul_kq_gemv`'s) `Params { m, k, n }` with the
/// RAW `k`: the int8 GEMV's decode regime, `K` a whole number of 32-element
/// weight-scale groups.
fn serves_q4_gemv(p: &[u32]) -> bool {
    match p {
        [m, k, n, ..] => (1..=backend_api::select::DECODE_REGIME_MAX_ROWS).contains(m) && *n >= 1 && *k >= 32 && k % 32 == 0,
        _ => false,
    }
}

/// Rows of x from which the K-quant GEMV runs its wide block (four weight rows
/// a thread): below it the weights' bandwidth bounds the narrow block, above
/// it the math and shared reads per row do (`tests/quant_crossover_bench.rs`).
pub(crate) const KQ_GEMV_WIDE_MIN_ROWS: u32 = 9;

/// The K-quant GEMV's narrow block: [`serves_q4_gemv`] below
/// [`KQ_GEMV_WIDE_MIN_ROWS`].
fn serves_kq_gemv_narrow(p: &[u32]) -> bool {
    serves_q4_gemv(p) && p[0] < KQ_GEMV_WIDE_MIN_ROWS
}

/// The K-quant GEMV's wide block: [`serves_q4_gemv`] from [`KQ_GEMV_WIDE_MIN_ROWS`].
fn serves_kq_gemv_wide(p: &[u32]) -> bool {
    serves_q4_gemv(p) && p[0] >= KQ_GEMV_WIDE_MIN_ROWS
}

/// `matmul_kq_dyn`'s `Params { m, k, n }` with the RAW `k`: any non-empty
/// output whose `K` is a whole number of 32-element groups, inside the
/// kernel's 32-bit row arithmetic.
fn serves_kq_dyn(p: &[u32]) -> bool {
    match p {
        [m, k, n] => *m >= 1 && *n >= 1 && *k >= 32 && k % 32 == 0 && u64::from(*m) * u64::from(*n) <= u64::from(u32::MAX),
        _ => false,
    }
}

/// `matmul_i8_dyn`'s `Params { m, kg, n }` (same bindings as the GEMV): any
/// non-empty output whose `K` is a whole number of 32-element weight-scale
/// groups, the WGSL kernel's own contract, with every operand inside the
/// kernel's 32-bit row arithmetic.
fn serves_i8_dyn(p: &[u32]) -> bool {
    match p {
        [m, kg, n] => {
            let limit = u64::from(u32::MAX);
            *m >= 1 && *n >= 1 && *kg >= 8 && kg % 8 == 0 && u64::from(*m) * u64::from(*n) <= limit
        }
        _ => false,
    }
}

/// The fp32 GEMM family's bindings (`matmul_reg3.wgsl`): params, `x`, `w`, `out`.
const F32_GEMM_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite];

/// `Params { m, k, n }` of the decode GEMV with `rows` rows of x: within the WGSL kernel's own contract
/// (`select::DECODE_REGIME_MAX_ROWS` rows), any non-empty `k` and `n`.
fn serves_f32_gemv(p: &[u32], rows: std::ops::RangeInclusive<u32>) -> bool {
    matches!(p, [m, k, n] if rows.contains(m) && *m <= backend_api::select::DECODE_REGIME_MAX_ROWS && *k >= 1 && *n >= 1 && u64::from(*m) * u64::from(*n) <= u64::from(u32::MAX))
}

/// One row of x: the entry with no shared tile.
fn serves_f32_gemv_one(p: &[u32]) -> bool {
    serves_f32_gemv(p, 1..=1)
}

/// Two rows of x and more: the entry that shares the rows of x per block.
fn serves_f32_gemv_rows(p: &[u32]) -> bool {
    serves_f32_gemv(p, 2..=backend_api::select::DECODE_REGIME_MAX_ROWS)
}

/// `Params { m, k, n }`: any non-empty product whose output fits the kernel's
/// 32-bit element arithmetic.
fn serves_f32_gemm(p: &[u32]) -> bool {
    matches!(p, [m, k, n] if *m >= 1 && *k >= 1 && *n >= 1 && u64::from(*m) * u64::from(*n) <= u64::from(u32::MAX))
}

/// `matmul_dx_reg`'s `Params { m, k, n, accumulate }`: any non-empty product
/// whose `m x k` output fits the kernel's 32-bit element arithmetic.
fn serves_f32_dx(p: &[u32]) -> bool {
    matches!(p, [m, k, n, _] if *m >= 1 && *k >= 1 && *n >= 1 && u64::from(*m) * u64::from(*k) <= u64::from(u32::MAX))
}

/// The input gradient's output is `m x k`: `params[1]` is its width.
fn dx_blocks(p: &[u32], tile: (u32, u32)) -> u32 {
    output_blocks::<0, 1>(p, tile)
}

/// `matmul_dw_reg`'s `Params { m, k, n }`: any non-empty product whose
/// `n x k` output fits the kernel's 32-bit element arithmetic.
fn serves_f32_dw(p: &[u32]) -> bool {
    matches!(p, [m, k, n] if *m >= 1 && *k >= 1 && *n >= 1 && u64::from(*n) * u64::from(*k) <= u64::from(u32::MAX))
}

/// The weight gradient's output is `n x k`.
fn dw_blocks(p: &[u32], tile: (u32, u32)) -> u32 {
    output_blocks::<2, 1>(p, tile)
}

/// `moe_i8_grouped.wgsl`'s bindings: params, `xq`, `sx`, `tab`, `perm`, `wq`, `sw`,
/// `out`.
const MOE_I8_GROUPED_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
];

/// `Params { tiles, kg, n, xdiv, ne }`. The kernel needs `K` to be a whole number
/// of 32-element weight-scale groups (`kg % 8 == 0`, the WGSL kernel's own
/// contract) and the routing tables `ne` experts wide.
fn serves_moe_i8_grouped(p: &[u32]) -> bool {
    match p {
        [tiles, kg, n, xdiv, ne, ..] => *tiles >= 1 && *n >= 1 && *kg >= 8 && kg % 8 == 0 && *xdiv >= 1 && *ne >= 1,
        _ => false,
    }
}

/// `moe_kq_grouped.wgsl`'s bindings: params, `xq`, `sx`, `tab`, `perm`, `wq`, `wsm`, `wd`, `out`.
const MOE_KQ_GROUPED_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
];

/// `moe_kq_grouped`'s `Params { tiles, k, n, xdiv, ne }` with the RAW `k`: a whole number of 32-element groups (the
/// WGSL kernel's own contract) and routing tables `ne` experts wide.
fn serves_moe_kq_grouped(p: &[u32]) -> bool {
    match p {
        [tiles, k, n, xdiv, ne, ..] => *tiles >= 1 && *n >= 1 && *k >= 32 && k % 32 == 0 && *xdiv >= 1 && *ne >= 1,
        _ => false,
    }
}

/// `moe_kq_gemv_gather.wgsl`'s bindings: params, `xq`, `sx`, `ids`, `wq`, `wsm`, `wd`, `xgs`, `out`.
const MOE_KQ_GATHER_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
];

/// `moe_kq_gemv_gather`'s `Params { slots, k, n, xdiv }` with the RAW `k`: a whole number of 32-element groups.
fn serves_moe_kq_gather(p: &[u32]) -> bool {
    match p {
        [slots, k, n, xdiv, ..] => *slots >= 1 && *n >= 1 && *k >= 32 && k % 32 == 0 && *xdiv >= 1,
        _ => false,
    }
}

/// `paged_sparse_attn.wgsl`'s bindings: params, `q`, `pool_k`, `pool_v`, `block_tables`, `sel`, `ctx`.
const PAGED_SPARSE_ATTN_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
];

/// `paged_sparse_attn`'s `Params { rows, n_heads, n_kv_heads, head_dim, group, block_size, max_bt, sel_width }`: heads
/// up to the native kernel's 256 channels, query heads grouped over the KV heads, a selection row with its header.
fn serves_paged_sparse_attn(p: &[u32]) -> bool {
    match p {
        [rows, nh, nkv, hd, group, bs, max_bt, width] => {
            *rows >= 1 && *nkv >= 1 && *nh == nkv * group && (1..=256).contains(hd) && *bs >= 1 && *max_bt >= 1 && *width >= 3 && u64::from(*rows) * u64::from(*nh) <= u64::from(u32::MAX)
        }
        _ => false,
    }
}

/// One block per (query row, head).
fn sparse_attn_blocks(p: &[u32], _tile: (u32, u32)) -> u32 {
    p[0] * p[1]
}

/// Whether a `moe_i8_grouped` dispatch is a round dense enough for the staged runs and narrow enough for a
/// registration sized for `kg_max`: at least two full tiles an expert on average (the host sizes `tiles` as `ne` plus
/// the slots' full tiles), so a run of an expert's tiles shares its staged rows. A decode step (a slot or two an expert)
/// keeps `moe_i8_grouped_mma`, which reads each row once per tile and stages nothing.
fn serves_moe_i8_grouped_runs<const KG_MAX: u32>(p: &[u32]) -> bool {
    serves_moe_i8_grouped_dense(p) && p[1] <= KG_MAX
}

/// A `moe_i8_grouped` dispatch of a round dense in tiles per expert (see [`serves_moe_i8_grouped_runs`]): what the
/// candidates that share an expert's weights across several of its tiles serve. A decode step is never one.
fn serves_moe_i8_grouped_dense(p: &[u32]) -> bool {
    serves_moe_i8_grouped(p) && matches!(p, [tiles, _, _, _, ne, ..] if tiles.saturating_sub(*ne) >= 2 * *ne)
}

const fn moe_grouped_runs_launch(kg_max: u32) -> CudaLaunch {
    CudaLaunch { dynamic_shared_bytes: kernels_cuda::moe_grouped_runs_shared_bytes(kg_max), shared_opt_in: true, ..CudaLaunch::NONE }
}

/// The slots of the grouped expert GEMMs whose dispatches may run on tensor cores: the forward (`matmul_reg3_grouped`), the
/// input gradient (`matmul_grouped_nn`) and the weight gradient (`matmul_grouped_dw`), each registered by a model under this
/// name with the plain slot's WGSL source. A dispatch through one of them takes the candidate the device's tuned table names
/// for its shape class: a native kernel with bf16 operands and fp32 accumulation, admitted against the f64 product within its
/// input resolution, or the WGSL reference itself where that was measured faster or no candidate runs (a device below the
/// candidates' floor, a backend without native kernels). A model that needs the reference's bits dispatches the plain slots,
/// which have no candidate at all.
pub const GROUPED_TC_SLOTS: [&str; 3] = ["matmul_reg3_grouped#tc", "matmul_grouped_nn#tc", "matmul_grouped_dw#tc"];

/// The plain slot a [`GROUPED_TC_SLOTS`] slot carries the WGSL source of.
pub(crate) fn grouped_tc_base(slot: &str) -> Option<&'static str> {
    match slot {
        "matmul_reg3_grouped#tc" => Some("matmul_reg3_grouped"),
        "matmul_grouped_nn#tc" => Some("matmul_grouped_nn"),
        "matmul_grouped_dw#tc" => Some("matmul_grouped_dw"),
        _ => None,
    }
}

/// The weight format of an expert bank held as the checkpoint stores it, read by the grouped GEMMs of
/// [`GROUPED_DQ_SLOTS`] (`params[4]` of their dispatch).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StoredBank {
    /// MXFP4: E2M1 codes eight to a word (`[E n, k / 8]`), an E8M0 scale byte per 32 weights of a row four to a word
    /// (`[E n, k / 128]`) - DeepSeek V4.1's routed experts.
    Mxfp4 = 0,
    /// FP8 E4M3 bytes four to a word (`[E n, k / 4]`) with one f32 scale per 32 x 32 tile (`[E n / 32, k / 32]`) - DeepSeek
    /// V4.1's dense and shared-expert weights (UE8M0 tile scales, exact in f32).
    Fp8Tile32 = 1,
}

/// The grouped expert GEMMs over banks held as stored ([`StoredBank`]), on the compacted rows and per-expert 128-row tiles of
/// the grouped forward: the forward `out = x @ W[e]^T` ([0]) and the input gradient through a frozen bank `out (+)= dy @ W[e]`
/// ([1]). Virtual tuning slots like the FP8 linear's: a handle holds them when its model registers the tensor-core grouped
/// slots ([`GROUPED_TC_SLOTS`], the arithmetic their portable path runs on), [`crate::Gpu::prepare_grouped_dq`] measures them,
/// and [`crate::Gpu::grouped_dq_step`] asks for the candidate of a dispatch. The candidates read bf16 rows and decode the
/// stored codes times their scale to bf16 as they use them (fp32 accumulation); where none serves, or the tuned table
/// measured it faster, the caller runs the portable path: the bank decoded to f32 (`weight_decode`), then the grouped GEMM of
/// the tensor-core slot.
pub const GROUPED_DQ_SLOTS: [&str; 2] = ["matmul_grouped_dq_nt", "matmul_grouped_dq_nn"];

/// The pipeline-slot numbers of [`GROUPED_DQ_SLOTS`]: past every model kernel index, [`PREFILL_KIND`] and [`FP8_KIND`].
pub(crate) const GROUPED_DQ_KINDS: [usize; 2] = [usize::MAX - 2, usize::MAX - 3];

/// The dispatch params of a [`GROUPED_DQ_SLOTS`] GEMM: the bank's `[E, n, k]` geometry (`W[e]` is `n x k`), the compacted rows,
/// the format and whether the input gradient adds into its output.
pub fn grouped_dq_params(k: u32, n: u32, experts: u32, rows: u32, bank: StoredBank, accumulate: bool) -> [u32; 6] {
    [k, n, experts, rows, bank as u32, u32::from(accumulate)]
}

/// The bindings of a [`GROUPED_DQ_SLOTS`] candidate: params, the bf16 rows (x or dy), the bank's codes and scales, the f32
/// output, the per-expert row start, row count and first tile.
const GROUPED_DQ_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
];

/// `[k, n, experts, rows, fmt, accumulate]` of format `FMT`: `k` whole 128-weight scale words, `n` whole 32-row bands.
fn serves_grouped_dq<const FMT: u32>(p: &[u32]) -> bool {
    matches!(p, [k, n, e, rows, fmt, acc] if *k >= 128 && k % 128 == 0 && *n >= 32 && n % 32 == 0 && *e >= 1 && *rows >= 1 && *fmt == FMT && *acc <= 1)
}

/// The forward's grid: the worst-case 128-row tiles, each in `128 / tile.0` sub-tiles of `tile.0` rows, by the output's
/// column tiles.
pub(crate) fn grouped_dq_nt_blocks(p: &[u32], tile: (u32, u32)) -> u32 {
    p[2].saturating_add(p[3].div_ceil(128)).saturating_mul(128 / tile.0.max(1)).saturating_mul(p[1].div_ceil(tile.1))
}

/// The input gradient's grid: the worst-case 128-row tiles, each in `128 / tile.0` sub-tiles, by the `k`-wide output's column
/// tiles.
pub(crate) fn grouped_dq_nn_blocks(p: &[u32], tile: (u32, u32)) -> u32 {
    p[2].saturating_add(p[3].div_ceil(128)).saturating_mul(128 / tile.0.max(1)).saturating_mul(p[0].div_ceil(tile.1))
}

const fn grouped_dq_launch(fmt: u32, dir: u32, bx: u32, stages: u32) -> CudaLaunch {
    CudaLaunch { dynamic_shared_bytes: kernels_cuda::grouped_dq_shared_bytes(fmt, dir, bx, stages), shared_opt_in: true, ..CudaLaunch::NONE }
}

/// A row of [`GROUPED_DQ_NT_ROWS`] / [`GROUPED_DQ_NN_ROWS`]: candidate `name` of format `FMT` with its ring.
macro_rules! grouped_dq_row {
    ($slot:expr, $name:literal, $fmt:literal, $dir:literal, $bx:literal, $stages:literal) => {
        Row {
            slow: $slot,
            target: Target::Named($name),
            bindings: GROUPED_DQ_BINDINGS,
            serves: serves_grouped_dq::<$fmt>,
            blocks: if $dir == 0 { grouped_dq_nt_blocks } else { grouped_dq_nn_blocks },
            requires_wgsl_upgrade: false,
            align_words: 4,
            input: Input::DEQUANT_BF16,
            launch: grouped_dq_launch($fmt, $dir, $bx, $stages),
        }
    };
}

/// The candidates of the grouped stored-bank forward ([`GROUPED_DQ_SLOTS`]`[0]`), widest row tile first: the 128-row tile is
/// the untuned default of a prefill round, the narrower ones read the same weights for a few rows an expert (a decode step).
pub(crate) const GROUPED_DQ_NT_ROWS: &[Row] = &[
    grouped_dq_row!(GROUPED_DQ_SLOTS[0], "matmul_grouped_dq_fp4_nt_x128", 0, 0, 128, 3),
    grouped_dq_row!(GROUPED_DQ_SLOTS[0], "matmul_grouped_dq_fp4_nt_x64", 0, 0, 64, 4),
    grouped_dq_row!(GROUPED_DQ_SLOTS[0], "matmul_grouped_dq_fp4_nt_x32", 0, 0, 32, 4),
    grouped_dq_row!(GROUPED_DQ_SLOTS[0], "matmul_grouped_dq_fp4_nt_x16", 0, 0, 16, 6),
    grouped_dq_row!(GROUPED_DQ_SLOTS[0], "matmul_grouped_dq_fp4_nt_x8", 0, 0, 8, 8),
    grouped_dq_row!(GROUPED_DQ_SLOTS[0], "matmul_grouped_dq_fp8_nt_x128", 1, 0, 128, 3),
    grouped_dq_row!(GROUPED_DQ_SLOTS[0], "matmul_grouped_dq_fp8_nt_x32", 1, 0, 32, 4),
    grouped_dq_row!(GROUPED_DQ_SLOTS[0], "matmul_grouped_dq_fp8_nt_x8", 1, 0, 8, 6),
];

/// The candidates of the grouped stored-bank input gradient ([`GROUPED_DQ_SLOTS`]`[1]`).
pub(crate) const GROUPED_DQ_NN_ROWS: &[Row] = &[
    grouped_dq_row!(GROUPED_DQ_SLOTS[1], "matmul_grouped_dq_fp4_nn", 0, 1, 128, 4),
    grouped_dq_row!(GROUPED_DQ_SLOTS[1], "matmul_grouped_dq_fp4_nn_x32", 0, 1, 32, 4),
    grouped_dq_row!(GROUPED_DQ_SLOTS[1], "matmul_grouped_dq_fp4_nn_x16", 0, 1, 16, 6),
    grouped_dq_row!(GROUPED_DQ_SLOTS[1], "matmul_grouped_dq_fp8_nn", 1, 1, 128, 4),
    grouped_dq_row!(GROUPED_DQ_SLOTS[1], "matmul_grouped_dq_fp8_nn_x32", 1, 1, 32, 4),
    grouped_dq_row!(GROUPED_DQ_SLOTS[1], "matmul_grouped_dq_fp8_nn_x16", 1, 1, 16, 6),
];

/// The forward and input-gradient grouped GEMMs' bindings: params, the compacted rows, the bank, the output, and the
/// per-expert row start, row count and first tile.
const GROUPED_GEMM_BINDINGS: &[BindKind] =
    &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageRead];
/// The grouped weight gradient's bindings: params, the output gradient, the inputs, the gradient bank, row start and count.
const GROUPED_DW_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite, BindKind::StorageRead, BindKind::StorageRead];

/// `Params { k, n, n_experts, rows, .. }` of a grouped GEMM: any non-empty product. The candidates address in 64 bits.
fn serves_grouped(p: &[u32]) -> bool {
    matches!(p, [k, n, e, rows, ..] if *k >= 1 && *n >= 1 && *e >= 1 && *rows >= 1)
}

/// The forward and input-gradient grid: the worst-case row tiles of the forward's 128-row tile tables
/// (`n_experts + ceil(rows / tile.0)`), each by the output's column tiles.
pub(crate) fn grouped_gemm_blocks(p: &[u32], tile: (u32, u32)) -> u32 {
    p[2].saturating_add(p[3].div_ceil(tile.0)).saturating_mul(p[1].div_ceil(tile.1))
}

/// The weight-gradient grid: every expert's `n x k` gradient in tiles.
pub(crate) fn grouped_dw_blocks(p: &[u32], tile: (u32, u32)) -> u32 {
    p[2].saturating_mul(p[1].div_ceil(tile.0)).saturating_mul(p[0].div_ceil(tile.1))
}

/// The grid the WGSL reference of a [`GROUPED_TC_SLOTS`] slot (named by its plain slot) is dispatched with, as
/// `model::moe` dispatches it: the forward 128 x 128 workgroup tiles and the input gradient 128 x 64 ones over the worst-case
/// row tiles, the weight gradient one thread per 4 x 4 block of every expert's gradient.
pub(crate) fn grouped_reference_grid(base: &str, p: &[u32]) -> crate::Dispatch {
    let worst = p[2] + p[3].div_ceil(128);
    match base {
        "matmul_reg3_grouped" => crate::Dispatch::Workgroups(worst * p[1].div_ceil(128)),
        "matmul_grouped_nn" => crate::Dispatch::Workgroups(worst * p[1].div_ceil(64)),
        _ => crate::Dispatch::Threads(p[2] * p[1].div_ceil(4) * p[0].div_ceil(4)),
    }
}

/// The dense conv family's bindings (`conv2d.wgsl`, `conv2d_dx.wgsl`): params,
/// two read operands, the written output.
const CONV2D_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite];

/// `conv_bias.wgsl`'s and `conv_bias_reg.wgsl`'s bindings: params, `x`, `w`,
/// `bias`, the written `y`.
const CONV_BIAS_BINDINGS: &[BindKind] =
    &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite];

/// The dense conv uniform `[N, Cin, H, W, Cout, K, stride, pad, Ho, Wo]`, when
/// it describes a convolution the native kernels serve: every extent non-zero,
/// the output extent the one the input, kernel, stride and padding give, and
/// every tensor small enough for the kernels' 32-bit signed element offsets.
/// The grouped/dilated ABI is twelve words long and never matches.
fn conv_shape(p: &[u32]) -> Option<[u64; 10]> {
    let p: [u32; 10] = p.get(..10)?.try_into().ok()?;
    let [n, cin, h, w, cout, k, s, pad, ho, wo] = p.map(u64::from);
    if [n, cin, h, w, cout, k, s, ho, wo].contains(&0) || h + 2 * pad < k || w + 2 * pad < k {
        return None;
    }
    if (h + 2 * pad - k) / s + 1 != ho || (w + 2 * pad - k) / s + 1 != wo {
        return None;
    }
    let limit = i32::MAX as u64;
    (n * cin * h * w <= limit && n * cout * ho * wo <= limit && cout * cin * k * k <= limit).then_some([n, cin, h, w, cout, k, s, pad, ho, wo])
}

/// The ten-word dense conv uniform, and nothing longer: a dispatch that
/// carries more words is a different ABI.
fn serves_conv(p: &[u32]) -> bool {
    p.len() == 10 && conv_shape(p).is_some()
}

/// Output channels (forward, weight gradient) or input channels (input
/// gradient) one block of the conv kernels covers: the smallest of 16/32/64
/// that holds them. The SAME rule as `brain_cv_bm` in `cu/conv2d_f32.cu`; a
/// disagreement leaves a tail of the output unwritten, which the conv gate's
/// 16- and 32-channel shapes would show.
fn conv_rows_tile(rows: u32) -> u32 {
    if rows <= 16 {
        16
    } else if rows <= 32 {
        32
    } else {
        64
    }
}

/// `brain_conv2d_fwd`: channel tiles x position tiles of `tile.1`.
fn conv2d_fwd_blocks(p: &[u32], tile: (u32, u32)) -> u32 {
    let (n, cout, ho, wo) = (p[0], p[4], p[8], p[9]);
    cout.div_ceil(conv_rows_tile(cout)) * (n * ho * wo).div_ceil(tile.1)
}

/// `brain_conv2d_dx`: input-channel tiles x stride classes x position tiles
/// of the LARGEST class (`ceil(H/s) * ceil(W/s)` per image); blocks of the
/// smaller classes past their own extent exit at once.
fn conv2d_dx_blocks(p: &[u32], tile: (u32, u32)) -> u32 {
    let (n, cin, h, w, s) = (p[0], p[1], p[2], p[3], p[6]);
    cin.div_ceil(conv_rows_tile(cin)) * s * s * (n * h.div_ceil(s) * w.div_ceil(s)).div_ceil(tile.1)
}

/// Output channels and output positions (a square patch, side
/// `CONV3X3_SIDE`) one block of the direct 3x3 forward covers:
/// `BRAIN_C3_CO`, `BRAIN_C3_TH` and `BRAIN_C3_TW` in `cu/conv2d_f32.cu`.
const CONV3X3_CHANNELS: u32 = 64;
const CONV3X3_SIDE: u32 = 16;

/// A dense conv the direct 3x3 forward serves: 3x3, stride 1, pad 1 (so the
/// output extent is the input's) and at least one full channel tile wide -
/// `brain_c3_serves` in `cu/conv2d_f32.cu`.
fn serves_conv3x3(p: &[u32]) -> bool {
    serves_conv(p) && serves_conv3x3_shape(p)
}

/// [`serves_conv3x3`]'s shape rule over the ten conv words: the layer's maps
/// must also fill the kernel's 16 x 16 patches ([`CONV3X3_MIN_FILL_PERCENT`]).
fn serves_conv3x3_shape(p: &[u32]) -> bool {
    let (h, w) = (u64::from(p[2]), u64::from(p[3]));
    let patches = h.div_ceil(u64::from(CONV3X3_SIDE)) * w.div_ceil(u64::from(CONV3X3_SIDE));
    let fill_percent = 100 * h * w / (patches * u64::from(CONV3X3_SIDE * CONV3X3_SIDE));
    p[5] == 3 && p[6] == 1 && p[7] == 1 && p[4] >= CONV3X3_CHANNELS && fill_percent >= CONV3X3_MIN_FILL_PERCENT
}

/// The share of a 16 x 16 output patch a layer's map must cover for the direct
/// 3x3 forward to serve it. A patch that hangs over the map's edge still
/// stages, computes and discards the whole tile, and a small map has too few
/// blocks to hide that: `conv_fwd_candidates_bench` timed the implicit GEMM
/// faster than the direct kernel on the recognizer's 24 x 96,
/// 12 x 48 and 6 x 48 maps and the detector's 40 x 40 and 20 x 20 ones (patches
/// 75 to 39 percent full), and level with it on full-patch maps.
const CONV3X3_MIN_FILL_PERCENT: u64 = 90;

/// The eleven-word uniform of `conv_act` and `conv_act_reg`:
/// the dense conv's ten words and the activation selector (0 identity, 1 ReLU,
/// 2 SiLU, 3 sigmoid), which is all the native epilogue knows.
fn conv_act_shape(p: &[u32]) -> Option<&[u32]> {
    (p.len() == 11 && p[10] <= 3 && conv_shape(&p[..10]).is_some()).then(|| &p[..10])
}

fn serves_conv_act(p: &[u32]) -> bool {
    conv_act_shape(p).is_some()
}

fn serves_conv_act3x3(p: &[u32]) -> bool {
    conv_act_shape(p).is_some_and(serves_conv3x3_shape)
}

/// The twelve-word uniform of the grouped / dilated conv family
/// (`[N, Cin, H, W, Cout, K, stride, pad, dilation, groups, Ho, Wo]`), when it
/// describes a conv whose weight gradient the native kernel serves: groups
/// that divide both channel counts, a kernel of at most
/// [`CONV_GD_MAX_K`], the output extent the input, kernel, stride, padding and
/// dilation give, and 32-bit element offsets.
fn conv_gd_shape(p: &[u32]) -> Option<[u64; 12]> {
    let p: [u32; 12] = p.try_into().ok()?;
    let [n, cin, h, w, cout, k, s, pad, dil, groups, ho, wo] = p.map(u64::from);
    if [n, cin, h, w, cout, k, s, dil, groups, ho, wo].contains(&0) || k > CONV_GD_MAX_K || cin % groups != 0 || cout % groups != 0 {
        return None;
    }
    let reach = dil * (k - 1) + 1;
    if h + 2 * pad < reach || w + 2 * pad < reach || (h + 2 * pad - reach) / s + 1 != ho || (w + 2 * pad - reach) / s + 1 != wo {
        return None;
    }
    let limit = i32::MAX as u64;
    (n * cin * h * w <= limit && n * cout * ho * wo <= limit && cout * (cin / groups) * k * k <= limit).then_some([n, cin, h, w, cout, k, s, pad, dil, groups, ho, wo])
}

/// The largest kernel `brain_conv2d_gd_dw` is instantiated for.
const CONV_GD_MAX_K: u64 = 7;

fn serves_conv_gd(p: &[u32]) -> bool {
    conv_gd_shape(p).is_some()
}

/// A depthwise conv (`groups == Cin == Cout`) of the grouped uniform: what `brain_conv2d_gd_fwd` serves.
fn serves_conv_depthwise(p: &[u32]) -> bool {
    conv_gd_shape(p).is_some() && p[9] == p[1] && p[4] == p[1]
}

/// Output positions one block of `brain_conv2d_gd_fwd` covers: `BRAIN_GD_FWD_POSITIONS` in `cu/conv2d_f32.cu`.
const CONV_GD_FWD_POSITIONS: u32 = 256;

/// `brain_conv2d_gd_fwd`: images x channels x position tiles of one plane.
fn conv_gd_fwd_blocks(p: &[u32], _tile: (u32, u32)) -> u32 {
    p[0] * p[1] * (p[10] * p[11]).div_ceil(CONV_GD_FWD_POSITIONS)
}

/// `brain_conv2d_gd_dw`: one block per (output channel, group-local input channel) filter.
fn conv_gd_dw_blocks(p: &[u32], _tile: (u32, u32)) -> u32 {
    p[4] * (p[1] / p[9])
}

/// Channel tiles x images x patch rows x patch columns.
fn conv3x3_blocks(p: &[u32], _tile: (u32, u32)) -> u32 {
    let (n, h, w, cout) = (p[0], p[2], p[3], p[4]);
    cout.div_ceil(CONV3X3_CHANNELS) * n * h.div_ceil(CONV3X3_SIDE) * w.div_ceil(CONV3X3_SIDE)
}

/// `paged_kv_append_i8_clipped_batched.wgsl`'s bindings: params, `src`, `blocks`, `offsets`, `clip`, `pool`, `scales`.
const KV_APPEND_I8_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageReadWrite,
];

/// `Params { batch, kv_stride, block_size, head_dim }`: heads of a whole number of four-value words.
fn serves_kv_append_i8(p: &[u32]) -> bool {
    matches!(p, [batch, kv_stride, block_size, hd] if *batch >= 1 && *block_size >= 1 && *hd >= 4 && hd % 4 == 0 && kv_stride % hd == 0 && *kv_stride >= *hd)
}

/// One block covers four (token, kv head) pairs.
fn kv_append_i8_blocks(p: &[u32], tile: (u32, u32)) -> u32 {
    (p[0] * (p[1] / p[3])).div_ceil(tile.0)
}

/// `paged_kv_append_batched_word.wgsl`'s bindings: params, `src`, `blocks`, `offsets`, `pool`.
const KV_APPEND_BF16_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite];

/// `Params { batch, kv_stride, block_size }`: rows of whole four-value quads, so every thread's 8-byte store is aligned.
fn serves_kv_append_bf16(p: &[u32]) -> bool {
    matches!(p, [batch, kv_stride, block_size] if *batch >= 1 && *block_size >= 1 && *kv_stride >= 4 && kv_stride % 4 == 0)
}

/// One thread per quad of a row; `tile.0` quads a block.
fn kv_append_bf16_blocks(p: &[u32], tile: (u32, u32)) -> u32 {
    (p[0] * (p[1] / 4)).div_ceil(tile.0)
}

/// `paged_flash_decode_gqa.wgsl`'s bindings for a scaled 8-bit tier (int8, FP8): params, `q`, the two pools,
/// `block_tables`, `seq_lens`, the written partial records, then the key and value row scales.
const FLASH_DECODE_KV8_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageRead,
    BindKind::StorageRead,
];

/// `paged_flash_decode_gqa.wgsl`'s bindings for an unscaled tier (f32, bf16): params, `q`, the two pools,
/// `block_tables`, `seq_lens`, the written partial records.
const FLASH_DECODE_BINDINGS: &[BindKind] =
    &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite];

/// The chunk stages of the 8-bit decode kernels are dynamic shared memory, opted in; their size follows the head width.
const fn flash_decode_kv8_launch(hd: u32) -> CudaLaunch {
    CudaLaunch { dynamic_shared_bytes: kernels_cuda::flash_decode_kv8_dynamic_shared_bytes(hd), shared_opt_in: true, ..CudaLaunch::NONE }
}

/// The ring of the bf16 decode kernels is dynamic shared memory, opted in; its size follows the head width.
const fn flash_decode_bf16_launch(hd: u32) -> CudaLaunch {
    CudaLaunch { dynamic_shared_bytes: kernels_cuda::flash_decode_bf16_dynamic_shared_bytes(hd), shared_opt_in: true, ..CudaLaunch::NONE }
}

/// The most query heads per kv head the tensor-core decode kernels take: the value product's 8 columns.
const FLASH_DECODE_MAX_GROUP: u32 = 8;

/// `[batch, n_heads, n_kv_heads, head_dim, group, block_size, max_bt, n_splits, tiles_per_split]` at head width `hd`
/// and a group of at most [`FLASH_DECODE_MAX_GROUP`] (a runtime value of the 8-bit kernels), with a grid the 32-bit
/// block index covers.
fn serves_flash_decode_any_group(p: &[u32], hd: u32) -> bool {
    matches!(p, [batch, heads, nkv, head_dim, group, bs, bt, splits, per]
        if *head_dim == hd && (1..=FLASH_DECODE_MAX_GROUP).contains(group) && *batch >= 1 && *nkv >= 1 && *heads == nkv * group
            && *bs >= 1 && *bt >= 1 && *splits >= 1 && *per >= 1
            && u64::from(*batch) * u64::from(*nkv) * u64::from(*splits) <= u64::from(u32::MAX))
}

fn serves_flash_decode_hd256(p: &[u32]) -> bool {
    serves_flash_decode_any_group(p, 256)
}

fn serves_flash_decode_hd128(p: &[u32]) -> bool {
    serves_flash_decode_any_group(p, 128)
}

/// One block per (sequence, kv head, key split).
fn flash_decode_blocks(p: &[u32], _tile: (u32, u32)) -> u32 {
    p[0] * p[2] * p[7]
}

/// Splits the native combine holds weights for in shared memory (`MAX_SPLITS` in its source).
const FLASH_COMBINE_MAX_SPLITS: u32 = 4096;

/// `[batch, n_heads, head_dim, n_splits]` with a head of at most one block's 256 channels and splits that fit.
fn serves_flash_combine(p: &[u32]) -> bool {
    matches!(p, [batch, heads, hd, splits] if *batch >= 1 && *heads >= 1 && (1..=256).contains(hd) && (1..=FLASH_COMBINE_MAX_SPLITS).contains(splits)
        && u64::from(*batch) * u64::from(*heads) * 4 <= u64::from(u32::MAX))
}

/// One block per 64 channels (`THREADS` in the kernel) of a (sequence, head).
fn flash_combine_blocks(p: &[u32], _tile: (u32, u32)) -> u32 {
    p[0] * p[1] * p[2].div_ceil(64)
}

/// `matmul_fp8_gemv.wgsl`'s and `matmul_nvfp4_gemv.wgsl`'s bindings: params, `x`, `w`, `s`, `y`.
const QGEMV_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite];

/// `matmul_bf16_gemv.wgsl`'s bindings: params, `x`, `w`, `y`.
const BF16_GEMV_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite];

/// The bf16 GEMVs' `[m, k, count, first, xr0, rpw, pad, pad]`: up to `rows` activation rows, `k` whole 8-weight chunks.
fn serves_bf16_gemv(p: &[u32], rows: u32) -> bool {
    matches!(p, [m, k, count, ..] if (1..=rows).contains(m) && *count >= 1 && *k >= 8 && k % 8 == 0)
}
fn serves_bf16_gemv_m1(p: &[u32]) -> bool {
    serves_bf16_gemv(p, 1)
}
fn serves_bf16_gemv_m2(p: &[u32]) -> bool {
    serves_bf16_gemv(p, 2)
}
fn serves_bf16_gemv_m4(p: &[u32]) -> bool {
    serves_bf16_gemv(p, 4)
}
/// The eight-row build serves any row count, in groups of eight.
fn serves_bf16_gemv_m8(p: &[u32]) -> bool {
    serves_bf16_gemv(p, u32::MAX)
}

/// Weight rows one block of the native bf16 GEMV covers (`BRAIN_BG_COLS`): a warp per row.
const BF16_GEMV_COLS: u32 = 8;

/// Weight rows one block of the staged native bf16 GEMV covers: eight warps of four rows.
const BF16_GEMV_STAGED_COLS: u32 = 32;

/// One block per 32 weight rows and group of eight activation rows.
fn bf16_gemv_staged_blocks(p: &[u32], _tile: (u32, u32)) -> u32 {
    p[2].div_ceil(BF16_GEMV_STAGED_COLS) * p[0].div_ceil(8)
}

/// One block per 8 weight rows.
fn bf16_gemv_blocks(p: &[u32], _tile: (u32, u32)) -> u32 {
    p[2].div_ceil(BF16_GEMV_COLS)
}

/// `moe_nvfp4_gemv_gather.wgsl`'s bindings: params, `x`, `ids`, `wq`, `sc`, `gl`, `out`.
const MOE_NVFP4_GATHER_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
];

/// `matmul_nvfp4_wgmma`'s bindings: params, `xq`, `w`, `s`, `sx`, `y`.
const NVFP4_WGMMA_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite];

/// `moe_mxfp8_grouped_mma`'s bindings: params, `xb`, `tab`, `perm`, `w`, `s` read, `out` written.
const MOE_MXFP8_GROUPED_MMA_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite];

/// `matmul_nvfp4_mma`'s bindings: params, `xb`, `w`, `s`, `y`.
const NVFP4_MMA_BINDINGS: &[BindKind] = QGEMV_BINDINGS;

/// `moe_nvfp4_gateup_silu`'s bindings: params, `x`, `ids`, `wg`, `sg`, `gg`, `wu`, `su`, `gu`, `h`.
const MOE_NVFP4_GATEUP_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
];

/// `moe_nvfp4_dx_gather.wgsl`'s bindings: params, `dy`, `ids`, `wq`, `sc`, `gl`, `dx` (the gather's list).
const MOE_NVFP4_DX_GATHER_BINDINGS: &[BindKind] = MOE_NVFP4_GATHER_BINDINGS;

/// `moe_mxfp8_dx_gather.wgsl`'s bindings: params, `dy`, `ids`, `wq`, `sc`, `dx`.
const MOE_MXFP8_DX_GATHER_BINDINGS: &[BindKind] =
    &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite];

/// Inputs one block of the native expert-bank input gradients covers.
const MOE_DX_GATHER_INPUTS: u32 = 64;

/// The NVFP4 input gradient's `[slots, k, n, accumulate]`: `k` whole 64-input blocks (the WGSL tier's own rule).
fn serves_moe_nvfp4_dx_gather(p: &[u32]) -> bool {
    matches!(p, [slots, k, n, acc] if *slots >= 1 && *n >= 1 && *k >= 64 && k % 64 == 0 && *acc <= 1
        && u64::from(*slots) * u64::from(k / MOE_DX_GATHER_INPUTS) <= u64::from(u32::MAX))
}

/// The MXFP8 input gradient's `[slots, k, n, accumulate]`: `k` whole 128-input scale words (the WGSL tier's own rule).
fn serves_moe_mxfp8_dx_gather(p: &[u32]) -> bool {
    serves_moe_nvfp4_dx_gather(p) && p[1].is_multiple_of(128)
}

/// One block per 64 inputs of a slot, slot-major.
fn moe_dx_gather_blocks(p: &[u32], _tile: (u32, u32)) -> u32 {
    p[0] * (p[1] / MOE_DX_GATHER_INPUTS)
}

/// `moe_router_topk.wgsl`'s bindings: params, `logits`, `ids`, `weight`.
const MOE_ROUTER_TOPK_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageReadWrite, BindKind::StorageReadWrite];

/// The router head's `[rows, n_experts, top_k, has_shared, norm, scale]`: one 256-thread block holds at most 4 experts per thread and 16 picks.
fn serves_moe_router_topk(p: &[u32]) -> bool {
    matches!(p, [rows, n, k, shared, norm, _scale] if *rows >= 1 && (1..=1024).contains(n) && (1..=16).contains(k) && *shared <= 1 && *norm <= 1)
}

/// One block per row.
fn moe_router_topk_blocks(p: &[u32], _tile: (u32, u32)) -> u32 {
    p[0]
}

/// `moe_nvfp4_grouped.wgsl`'s bindings: params, `x`, `tab`, `perm`, `wq`, `sc`, `gl`, `out`.
const MOE_NVFP4_GROUPED_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
];

/// Weight rows one block of the native grouped NVFP4 kernel covers.
const MOE_NVFP4_GROUPED_COLS: u32 = 64;

/// The grouped kernel's `[tiles, k, n, xdiv, ne]`, with the grid the 32-bit block index covers.
fn serves_moe_nvfp4_grouped(p: &[u32]) -> bool {
    matches!(p, [tiles, k, n, xdiv, ne] if *tiles >= 1 && *n >= 1 && *k >= 64 && k % 64 == 0 && *xdiv >= 1 && *ne >= 1
        && u64::from(*tiles) * u64::from(n.div_ceil(MOE_NVFP4_GROUPED_COLS)) <= u64::from(u32::MAX))
}

/// Tiles x column tiles of 64 weight rows.
fn moe_nvfp4_grouped_blocks(p: &[u32], _tile: (u32, u32)) -> u32 {
    p[0] * p[2].div_ceil(MOE_NVFP4_GROUPED_COLS)
}

/// Weight rows one block of the stored-format GEMV kernels covers (`BRAIN_QG_COLS`).
const QGEMV_COLS: u32 = 16;

/// The FP8 GEMV's `[m, k, count, first, block, cb, xr0, rpw, y0, pad, pad, pad]`: up to 8 activation rows, `k` and the
/// scale block whole 16-weight chunks.
fn serves_fp8_gemv(p: &[u32]) -> bool {
    matches!(p, [m, k, count, _, block, _, _, _, _, _, _, _] if (1..=8).contains(m) && *count >= 1 && *k >= 16 && k % 16 == 0 && *block >= 16 && block % 16 == 0)
}

/// The NVFP4 GEMV's `[m, k, count, first, xr0, global_bits, rpw, y0]`: up to 8 activation rows, `k` whole 64-weight rows
/// (the scale bytes of a row are four to a word).
fn serves_nvfp4_gemv(p: &[u32]) -> bool {
    matches!(p, [m, k, count, ..] if (1..=8).contains(m) && *count >= 1 && *k >= 64 && k % 64 == 0)
}

/// The MXFP4 GEMV's `[m, k, count, first, xr0, pad, rpw, y0]`: up to `CAP` activation rows, `k` whole 128-weight rows of
/// scale words (the WGSL kernel's own contract).
/// A slot of capacity `CAP` is dispatched for the rows its next-smaller capacity cannot hold.
fn serves_mxfp4_gemv<const CAP: u32>(p: &[u32]) -> bool {
    matches!(p, [m, k, count, ..] if *m > CAP / 2 && *m <= CAP && *count >= 1 && *k >= 128 && k % 128 == 0)
}

/// The MXFP4 GEMV slots ([`kernels::template::gemv_variants`], one per row capacity) whose native candidates are timed against
/// the WGSL kernel itself (`native_tune::REFERENCE`).
pub const MXFP4_GEMV_SLOTS: [&str; 4] = ["matmul_mxfp4_gemv#MAXM=1", "matmul_mxfp4_gemv#MAXM=2", "matmul_mxfp4_gemv#MAXM=4", "matmul_mxfp4_gemv#MAXM=8"];

/// [`serves_nvfp4_gemv`] for one activation row whose `k` floats fit the staged build's shared memory.
fn serves_nvfp4_gemv_xs(p: &[u32]) -> bool {
    serves_nvfp4_gemv(p) && p[0] == 1 && p[1] <= kernels_cuda::NVFP4_GEMV_XS_MAX_K
}

/// One block per 16 weight rows.
fn qgemv_blocks(p: &[u32], _tile: (u32, u32)) -> u32 {
    p[2].div_ceil(QGEMV_COLS)
}

/// One block per `tile.1` weight rows: the register-blocked NVFP4 GEMVs cover four rows per lane group.
fn qgemv_blocked_blocks(p: &[u32], tile: (u32, u32)) -> u32 {
    p[2].div_ceil(tile.1)
}

/// The gather's `[slots, k, n, xdiv]`.
fn serves_moe_nvfp4_gather(p: &[u32]) -> bool {
    matches!(p, [slots, k, n, xdiv] if *slots >= 1 && *n >= 1 && *k >= 64 && k % 64 == 0 && *xdiv >= 1
        && u64::from(*slots) * u64::from(n.div_ceil(QGEMV_COLS)) <= u64::from(u32::MAX))
}

/// One block per 16 weight rows of a slot, slot-major.
fn moe_nvfp4_gather_blocks(p: &[u32], _tile: (u32, u32)) -> u32 {
    p[0] * p[2].div_ceil(QGEMV_COLS)
}

/// The bindings of an FP8 candidate: params, the bf16 activation rows, the E4M3 weight bytes, the 128 x 128 block scales, the
/// output. The same four buffers as the int8 dequantize candidates, so one dispatch shape serves both.
const FP8_BINDINGS: &[BindKind] = I8_DEQUANT_BINDINGS;

/// The candidates of [`FP8_SLOT`], the FP8 linear, in preference order: the first row that serves a dispatch is the
/// untuned default, the rest are what [`crate::native_tune`] times against it. The dequantize-in-register candidates read
/// bf16 activations and decode the weight bytes times their block scale ([`Input::DEQUANT_BF16`]); the tensor-core GEMM
/// reads E4M3 activations and the weights as stored ([`Input::FP8_NATIVE`]); the bf16 forms come first, so an untuned
/// device keeps the activations at the finer resolution.
pub(crate) const FP8_ROWS: &[Row] = &[
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_dq_stream_r1"),
        bindings: FP8_BINDINGS,
        serves: serves_fp8_stream_narrow,
        blocks: i8_stream_blocks::<1>,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::DEQUANT_BF16,
        launch: fp8_dq_stream_launch(1, 64, kernels_cuda::I8_STREAM_MANY_ROWS, 3),
    },
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_dq_stream_r2"),
        bindings: FP8_BINDINGS,
        serves: serves_fp8_stream_narrow,
        blocks: i8_stream_blocks::<2>,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::DEQUANT_BF16,
        launch: fp8_dq_stream_launch(2, 64, kernels_cuda::I8_STREAM_MANY_ROWS, 3),
    },
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_dq_stream_r4"),
        bindings: FP8_BINDINGS,
        serves: serves_fp8_stream_narrow,
        blocks: i8_stream_blocks::<4>,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::DEQUANT_BF16,
        launch: fp8_dq_stream_launch(4, 64, kernels_cuda::I8_STREAM_MANY_ROWS, 3),
    },
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_dq_stream_q2"),
        bindings: FP8_BINDINGS,
        serves: serves_fp8_stream_wide,
        blocks: i8_stream_blocks::<2>,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::DEQUANT_BF16,
        launch: fp8_dq_stream_launch(2, 128, kernels_cuda::I8_DQ_STREAM_WIDE_ROWS, 3),
    },
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_dq_stream_q4"),
        bindings: FP8_BINDINGS,
        serves: serves_fp8_stream_wide,
        blocks: i8_stream_blocks::<4>,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::DEQUANT_BF16,
        launch: fp8_dq_stream_launch(4, 128, kernels_cuda::I8_DQ_STREAM_WIDE_ROWS, 3),
    },
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_gemv_f16_a1w4d3b3"),
        bindings: FP8_BINDINGS,
        serves: serves_fp8_gemv_f16,
        blocks: fp8_gemv_f16_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::DEQUANT_BF16,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::fp8_gemv_f16_dynamic_shared_bytes(1, 4, 3),
            shared_opt_in: true,
            ..CudaLaunch::NONE
        },
    },
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_gemv_f16_a1w4d4b5"),
        bindings: FP8_BINDINGS,
        serves: serves_fp8_gemv_f16,
        blocks: fp8_gemv_f16_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::DEQUANT_BF16,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::fp8_gemv_f16_dynamic_shared_bytes(1, 4, 4),
            shared_opt_in: true,
            ..CudaLaunch::NONE
        },
    },
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_gemv_f16_a1w2d6b6"),
        bindings: FP8_BINDINGS,
        serves: serves_fp8_gemv_f16,
        blocks: fp8_gemv_f16_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::DEQUANT_BF16,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::fp8_gemv_f16_dynamic_shared_bytes(1, 2, 6),
            shared_opt_in: true,
            ..CudaLaunch::NONE
        },
    },
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_gemv_f16_a2w4d4b3"),
        bindings: FP8_BINDINGS,
        serves: serves_fp8_gemv_f16,
        blocks: fp8_gemv_f16_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::DEQUANT_BF16,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::fp8_gemv_f16_dynamic_shared_bytes(2, 4, 4),
            shared_opt_in: true,
            ..CudaLaunch::NONE
        },
    },
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_gemv_f16x_t8w8d2b1"),
        bindings: FP8_BINDINGS,
        serves: serves_fp8_gemv_f16,
        blocks: fp8_gemv_f16_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::DEQUANT_BF16,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::fp8_gemv_f16x_dynamic_shared_bytes(8, 8, 2),
            shared_opt_in: true,
            ..CudaLaunch::NONE
        },
    },
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_gemv_f16x_t4w4d3b3"),
        bindings: FP8_BINDINGS,
        serves: serves_fp8_gemv_f16,
        blocks: fp8_gemv_f16_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::DEQUANT_BF16,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::fp8_gemv_f16x_dynamic_shared_bytes(4, 4, 3),
            shared_opt_in: true,
            ..CudaLaunch::NONE
        },
    },
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_dq_wgmma"),
        bindings: FP8_BINDINGS,
        serves: serves_fp8_wgmma,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::DEQUANT_BF16,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::FP8_DQ_WGMMA_DYNAMIC_SHARED_BYTES,
            shared_opt_in: true,
            arch: backend_api::ArchFeatures::Required,
            ..CudaLaunch::NONE
        },
    },
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_wgmma"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_fp8_wgmma,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::FP8_NATIVE,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::FP8_WGMMA_DYNAMIC_SHARED_BYTES,
            shared_opt_in: true,
            arch: backend_api::ArchFeatures::Required,
            ..CudaLaunch::NONE
        },
    },
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_wgmma_tma"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_fp8_wgmma,
        blocks: fp8_persistent_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::FP8_NATIVE,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::fp8_wgmma_tma_dynamic_shared_bytes(5),
            shared_opt_in: true,
            arch: backend_api::ArchFeatures::Required,
            ..CudaLaunch::NONE
        },
    },
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_wgmma_tma_n256"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_fp8_wgmma_tma_store,
        blocks: fp8_persistent_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::FP8_NATIVE,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::fp8_wgmma_tma_n256_dynamic_shared_bytes(4),
            shared_opt_in: true,
            arch: backend_api::ArchFeatures::Required,
            ..CudaLaunch::NONE
        },
    },
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_wgmma_tma_n256_bf16o"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_fp8_wgmma_tma_store_bf16o,
        blocks: fp8_persistent_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::FP8_NATIVE,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::fp8_wgmma_tma_n256_dynamic_shared_bytes(4),
            shared_opt_in: true,
            arch: backend_api::ArchFeatures::Required,
            ..CudaLaunch::NONE
        },
    },
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_wgmma_swap_n64b64"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_fp8_wgmma_swap::<64>,
        blocks: i8_stream_blocks::<1>,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::FP8_NATIVE,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::fp8_wgmma_swap_dynamic_shared_bytes(64, 64, 4),
            shared_opt_in: true,
            cluster: None,
            arch: backend_api::ArchFeatures::Required,
            ..CudaLaunch::NONE
        },
    },
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_wgmma_swap_n64b64s2"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_fp8_wgmma_swap::<64>,
        blocks: i8_stream_blocks::<2>,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::FP8_NATIVE,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::fp8_wgmma_swap_dynamic_shared_bytes(64, 64, 4),
            shared_opt_in: true,
            cluster: Some([2, 1, 1]),
            arch: backend_api::ArchFeatures::Required,
            ..CudaLaunch::NONE
        },
    },
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_wgmma_swap_n64b64s4"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_fp8_wgmma_swap::<64>,
        blocks: i8_stream_blocks::<4>,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::FP8_NATIVE,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::fp8_wgmma_swap_dynamic_shared_bytes(64, 64, 4),
            shared_opt_in: true,
            cluster: Some([4, 1, 1]),
            arch: backend_api::ArchFeatures::Required,
            ..CudaLaunch::NONE
        },
    },
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_wgmma_swap_n32b64"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_fp8_wgmma_swap::<32>,
        blocks: i8_stream_blocks::<1>,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::FP8_NATIVE,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::fp8_wgmma_swap_dynamic_shared_bytes(64, 32, 4),
            shared_opt_in: true,
            cluster: None,
            arch: backend_api::ArchFeatures::Required,
            ..CudaLaunch::NONE
        },
    },
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_wgmma_swap_n32b64s2"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_fp8_wgmma_swap::<32>,
        blocks: i8_stream_blocks::<2>,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::FP8_NATIVE,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::fp8_wgmma_swap_dynamic_shared_bytes(64, 32, 4),
            shared_opt_in: true,
            cluster: Some([2, 1, 1]),
            arch: backend_api::ArchFeatures::Required,
            ..CudaLaunch::NONE
        },
    },
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_wgmma_swap_n32b64s4"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_fp8_wgmma_swap::<32>,
        blocks: i8_stream_blocks::<4>,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::FP8_NATIVE,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::fp8_wgmma_swap_dynamic_shared_bytes(64, 32, 4),
            shared_opt_in: true,
            cluster: Some([4, 1, 1]),
            arch: backend_api::ArchFeatures::Required,
            ..CudaLaunch::NONE
        },
    },
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_wgmma_swap_n64b128s2"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_fp8_wgmma_swap::<64>,
        blocks: i8_stream_blocks::<2>,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::FP8_NATIVE,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::fp8_wgmma_swap_dynamic_shared_bytes(128, 64, 4),
            shared_opt_in: true,
            cluster: Some([2, 1, 1]),
            arch: backend_api::ArchFeatures::Required,
            ..CudaLaunch::NONE
        },
    },

































    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_wgmma_swap_tma_bn136c1"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_fp8_wgmma_swap_tma,
        blocks: fp8_persistent_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::FP8_NATIVE,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::fp8_wgmma_swap_tma_dynamic_shared_bytes(136, 8),
            shared_opt_in: true,
            arch: backend_api::ArchFeatures::Required,
            ..CudaLaunch::NONE
        },
    },
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_wgmma_swap_tma_bn144c1"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_fp8_wgmma_swap_tma,
        blocks: fp8_persistent_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::FP8_NATIVE,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::fp8_wgmma_swap_tma_dynamic_shared_bytes(144, 8),
            shared_opt_in: true,
            arch: backend_api::ArchFeatures::Required,
            ..CudaLaunch::NONE
        },
    },
    // The warp-level dequantising GEMM (compute capability 8.0, so the one prefill candidate of a device without warpgroup
    // tensor cores, and the one candidate of any device for a weight whose scale block is not 128 x 128): the weight bytes
    // decoded in registers after `ldmatrix`, any scale block `fp8_block_generic` admits; built for two blocks an SM, then its
    // bf16-output twin.
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_dq_mma_o2"),
        bindings: FP8_BINDINGS,
        serves: serves_fp8_dq_mma,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::DEQUANT_BF16,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::FP8_DQ_MMA_O2_DYNAMIC_SHARED_BYTES,
            shared_opt_in: true,
            ..CudaLaunch::NONE
        },
    },
    Row {
        slow: "matmul_fp8_gemv",
        target: Target::Named("matmul_fp8_dq_mma_o2_bf16o"),
        bindings: FP8_BINDINGS,
        serves: serves_fp8_dq_mma_bf16o,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::DEQUANT_BF16,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::FP8_DQ_MMA_O2_DYNAMIC_SHARED_BYTES,
            shared_opt_in: true,
            ..CudaLaunch::NONE
        },
    },
];

/// The candidates of [`PREFILL_SLOT`], the prefill-sized int8 GEMM, in preference order: the first row that serves
/// a dispatch is the untuned default (the routing the provider had before the slot was measured), the rest are
/// what [`crate::native_tune`] times against it. Every row states the capability it needs through its registry
/// entry's floor, so a device only ever sees the candidates it can run. `slow` names the kernel a handle must
/// register for these rows to exist: the provider's reference kernel.
/// Rows that serve EVERY compile-time specialisation of a templated WGSL kernel: `slow` is the kernel's registered name with
/// its constants section (the `#GRP=..,HD=..` that `kernels::template::variant_name` adds) left out and any storage-tier
/// suffix kept, so one row answers each specialisation a model registers ([`template_family`]); `serves` checks the
/// dispatch's own uniform for the shapes the native kernel takes. The fused GQA decode attention is specialised per head
/// width and group, and its native kernels per head width alone.
pub(crate) const TEMPLATE_ROWS: &[Row] = &[
    Row {
        slow: "paged_flash_decode_gqa#kv=int8",
        target: Target::Named("paged_flash_decode_gqa_hd256_kv8"),
        bindings: FLASH_DECODE_KV8_BINDINGS,
        serves: serves_flash_decode_hd256,
        blocks: flash_decode_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: flash_decode_kv8_launch(256),
    },
    Row {
        slow: "paged_flash_decode_gqa#kv=fp8",
        target: Target::Named("paged_flash_decode_gqa_hd256_kvfp8"),
        bindings: FLASH_DECODE_KV8_BINDINGS,
        serves: serves_flash_decode_hd256,
        blocks: flash_decode_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: flash_decode_kv8_launch(256),
    },
    Row {
        slow: "paged_flash_decode_gqa#kv=int8",
        target: Target::Named("paged_flash_decode_gqa_hd128_kv8"),
        bindings: FLASH_DECODE_KV8_BINDINGS,
        serves: serves_flash_decode_hd128,
        blocks: flash_decode_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: flash_decode_kv8_launch(128),
    },
    Row {
        slow: "paged_flash_decode_gqa#kv=fp8",
        target: Target::Named("paged_flash_decode_gqa_hd128_kvfp8"),
        bindings: FLASH_DECODE_KV8_BINDINGS,
        serves: serves_flash_decode_hd128,
        blocks: flash_decode_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: flash_decode_kv8_launch(128),
    },
    Row {
        slow: "paged_flash_decode_gqa#kv=bf16",
        target: Target::Named("paged_flash_decode_gqa_hd256_kvbf16"),
        bindings: FLASH_DECODE_BINDINGS,
        serves: serves_flash_decode_hd256,
        blocks: flash_decode_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: flash_decode_bf16_launch(256),
    },
    Row {
        slow: "paged_flash_decode_gqa#kv=bf16",
        target: Target::Named("paged_flash_decode_gqa_hd128_kvbf16"),
        bindings: FLASH_DECODE_BINDINGS,
        serves: serves_flash_decode_hd128,
        blocks: flash_decode_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: flash_decode_bf16_launch(128),
    },
    Row {
        slow: "paged_flash_decode_gqa",
        target: Target::Named("paged_flash_decode_gqa_hd256_f32"),
        bindings: FLASH_DECODE_BINDINGS,
        serves: serves_flash_decode_hd256,
        blocks: flash_decode_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "paged_flash_decode_gqa",
        target: Target::Named("paged_flash_decode_gqa_hd128_f32"),
        bindings: FLASH_DECODE_BINDINGS,
        serves: serves_flash_decode_hd128,
        blocks: flash_decode_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
];

/// `name` without its constants section: the `#K=v,K=v` segment of upper-case keys `kernels::template::variant_name`
/// appends, wherever it sits among the `#`-separated segments. A name with none is returned whole.
pub(crate) fn template_family(name: &str) -> std::borrow::Cow<'_, str> {
    let constants = |seg: &str| !seg.is_empty() && seg.split(',').all(|kv| kv.split_once('=').is_some_and(|(k, _)| !k.is_empty() && k.bytes().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_')));
    let mut segs = name.split('#');
    let base = segs.next().unwrap_or_default();
    let rest: Vec<&str> = segs.collect();
    if !rest.iter().any(|seg| constants(seg)) {
        return std::borrow::Cow::Borrowed(name);
    }
    let mut out = String::from(base);
    for seg in rest.into_iter().filter(|seg| !constants(seg)) {
        out.push('#');
        out.push_str(seg);
    }
    std::borrow::Cow::Owned(out)
}

pub(crate) const PREFILL_ROWS: &[Row] = &[
    Row {
        slow: "matmul_i8_dyn",
        target: Target::Named("matmul_i8_mma_m128"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_i8_prefill_small,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_i8_dyn",
        target: Target::Named("matmul_i8_mma"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_i8_prefill,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_i8_dyn",
        target: Target::Named("matmul_i8_dq_mma"),
        bindings: I8_DEQUANT_BINDINGS,
        serves: serves_i8_dq_prefill_k64,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::DEQUANT_BF16,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::I8_DQ_MMA_DYNAMIC_SHARED_BYTES,
            shared_opt_in: true,
            ..CudaLaunch::NONE
        },
    },
    Row {
        slow: "matmul_i8_dyn",
        target: Target::Named("matmul_i8_dq_mma_o2"),
        bindings: I8_DEQUANT_BINDINGS,
        serves: serves_i8_dq_prefill_k64,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::DEQUANT_BF16,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::I8_DQ_MMA_O2_DYNAMIC_SHARED_BYTES,
            shared_opt_in: true,
            ..CudaLaunch::NONE
        },
    },
    Row {
        slow: "matmul_i8_dyn",
        target: Target::Named("matmul_i8_dq_wgmma"),
        bindings: I8_DEQUANT_BINDINGS,
        serves: serves_i8_dq_prefill_k64,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::DEQUANT_BF16,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::I8_DQ_WGMMA_DYNAMIC_SHARED_BYTES,
            shared_opt_in: true,
            arch: backend_api::ArchFeatures::Required,
            ..CudaLaunch::NONE
        },
    },
    Row {
        slow: "matmul_i8_dyn",
        target: Target::Named("matmul_i8_dq_stream_q2"),
        bindings: I8_DEQUANT_BINDINGS,
        serves: serves_i8_dq_stream_wide,
        blocks: i8_stream_blocks::<2>,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::DEQUANT_BF16,
        launch: i8_dq_stream_launch(2, 128, kernels_cuda::I8_DQ_STREAM_WIDE_ROWS, 3),
    },
    Row {
        slow: "matmul_i8_dyn",
        target: Target::Named("matmul_i8_dq_stream_q4"),
        bindings: I8_DEQUANT_BINDINGS,
        serves: serves_i8_dq_stream_wide,
        blocks: i8_stream_blocks::<4>,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::DEQUANT_BF16,
        launch: i8_dq_stream_launch(4, 128, kernels_cuda::I8_DQ_STREAM_WIDE_ROWS, 3),
    },
    // The weight-streaming candidates of the many-row decode step (33-128 rows of x): the structure of the decode
    // linear's streaming set (`matmul_i8_stream_*`) with room for 128 rows of x.
    Row {
        slow: "matmul_i8_dyn",
        target: Target::Named("matmul_i8_stream_r1"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_i8_stream_many,
        blocks: i8_stream_blocks::<1>,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::PACKED,
        launch: i8_stream_launch(1, 64, kernels_cuda::I8_STREAM_MANY_ROWS, 3),
    },
    Row {
        slow: "matmul_i8_dyn",
        target: Target::Named("matmul_i8_stream_r2"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_i8_stream_many,
        blocks: i8_stream_blocks::<2>,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::PACKED,
        launch: i8_stream_launch(2, 64, kernels_cuda::I8_STREAM_MANY_ROWS, 3),
    },
    Row {
        slow: "matmul_i8_dyn",
        target: Target::Named("matmul_i8_stream_r4"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_i8_stream_many,
        blocks: i8_stream_blocks::<4>,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::PACKED,
        launch: i8_stream_launch(4, 64, kernels_cuda::I8_STREAM_MANY_ROWS, 3),
    },
    // The same for the many-row decode step (33-64 rows of x).
    Row {
        slow: "matmul_i8_dyn",
        target: Target::Named("matmul_i8_dq_stream_r1"),
        bindings: I8_DEQUANT_BINDINGS,
        serves: serves_i8_dq_stream_many,
        blocks: i8_stream_blocks::<1>,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::DEQUANT_BF16,
        launch: i8_dq_stream_launch(1, 64, 64, 3),
    },
    Row {
        slow: "matmul_i8_dyn",
        target: Target::Named("matmul_i8_dq_stream_r2"),
        bindings: I8_DEQUANT_BINDINGS,
        serves: serves_i8_dq_stream_many,
        blocks: i8_stream_blocks::<2>,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::DEQUANT_BF16,
        launch: i8_dq_stream_launch(2, 64, 64, 3),
    },
    Row {
        slow: "matmul_i8_dyn",
        target: Target::Named("matmul_i8_dq_stream_r4"),
        bindings: I8_DEQUANT_BINDINGS,
        serves: serves_i8_dq_stream_many,
        blocks: i8_stream_blocks::<4>,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::DEQUANT_BF16,
        launch: i8_dq_stream_launch(4, 64, 64, 3),
    },
    // The same, with the weights as the A operand of a warpgroup `wgmma` (`matmul_i8_wgstream.cu`).
    Row {
        slow: "matmul_i8_dyn",
        target: Target::Named("matmul_i8_wgstream_n64_s2"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_i8_wgstream::<64>,
        blocks: i8_stream_blocks::<2>,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::PACKED,
        launch: i8_wgstream_launch(2, 64),
    },
    Row {
        slow: "matmul_i8_dyn",
        target: Target::Named("matmul_i8_wgstream_n64_s4"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_i8_wgstream::<64>,
        blocks: i8_stream_blocks::<4>,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::PACKED,
        launch: i8_wgstream_launch(4, 64),
    },
    Row {
        slow: "matmul_i8_dyn",
        target: Target::Named("matmul_i8_wgstream_n128_s2"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_i8_wgstream::<128>,
        blocks: i8_stream_blocks::<2>,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::PACKED,
        launch: i8_wgstream_launch(2, 128),
    },
    Row {
        slow: "matmul_i8_dyn",
        target: Target::Named("matmul_i8_wgstream_n128_s4"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_i8_wgstream::<128>,
        blocks: i8_stream_blocks::<4>,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::PACKED,
        launch: i8_wgstream_launch(4, 128),
    },
    // The Hopper warpgroup GEMM: `wgmma` is arch-specific (`sm_90a`), so the launch requires it, and its ring of
    // stages is dynamic shared memory above the default limit.
    Row {
        slow: "matmul_i8_dyn",
        target: Target::Named("matmul_i8_wgmma"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_i8_prefill_wgmma,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::PACKED,
        launch: CudaLaunch {
            dynamic_shared_bytes: kernels_cuda::I8_WGMMA_DYNAMIC_SHARED_BYTES,
            shared_opt_in: true,
            arch: backend_api::ArchFeatures::Required,
            ..CudaLaunch::NONE
        },
    },
];

/// Contraction steps one warp of a `matmul_f32_split*` block stages at a time ([`SPLIT_WARPS`] warps split the axis).
const SPLIT_CHUNK: u32 = 16;
/// Warps of a `matmul_f32_split*` block, each summing its own chunks of the contraction.
const SPLIT_WARPS: u32 = 8;
/// The shortest contraction the split kernels spread over all their warps. Shorter, the 128 x 128 tile walks it in a
/// few steps and a starved grid costs nothing worth the split's fold.
const SPLIT_MIN_CONTRACTION: u32 = SPLIT_CHUNK * SPLIT_WARPS;

/// One rung of a training GEMM's [`Fp32Gemm::Fma`] ladder: a [`Row`] that serves only a handle running the fused
/// arithmetic, and the grid it needs to be taken.
pub(crate) struct Rung {
    pub row: Row,
    /// Served only while the launch has at least one block per multiprocessor of the device.
    pub fills_card: bool,
    /// The index in the caller's params of the contraction length, for a rung that is also served (whatever its grid)
    /// while that length is under [`SPLIT_MIN_CONTRACTION`].
    pub short_contraction: Option<usize>,
}

/// The candidates of one training GEMM under [`Fp32Gemm::Fma`], most efficient first. The 128 x 128 tile serves while
/// the output has a tile per multiprocessor, or the contraction is too short for splitting to pay (`contraction`, the
/// index of its length in the params); then the tile that splits the contraction over the warps of a block while its
/// grid fills the device; the small tile takes whatever remains, so every product the reference serves, this serves.
/// A rung is taken only after the one before it declined, so the order is the selection.
const fn ladder(slow: &'static str, serves: fn(&[u32]) -> bool, blocks: fn(&[u32], (u32, u32)) -> u32, contraction: usize, kernels: [&'static str; 3]) -> [Rung; 3] {
    const fn rung(slow: &'static str, serves: fn(&[u32]) -> bool, blocks: fn(&[u32], (u32, u32)) -> u32, kernel: &'static str, fills_card: bool, short_contraction: Option<usize>) -> Rung {
        Rung {
            row: Row { slow, target: Target::Named(kernel), bindings: F32_GEMM_BINDINGS, serves, blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
            fills_card,
            short_contraction,
        }
    }
    [
        rung(slow, serves, blocks, kernels[0], true, Some(contraction)),
        rung(slow, serves, blocks, kernels[1], true, None),
        rung(slow, serves, blocks, kernels[2], false, None),
    ]
}

const FWD_KERNELS: [&str; 3] = ["matmul_f32_fma", "matmul_f32_split", "matmul_f32_split_s"];
const DX_KERNELS: [&str; 3] = ["matmul_f32_dx_fma", "matmul_f32_dx_split", "matmul_f32_dx_split_s"];
const DW_KERNELS: [&str; 3] = ["matmul_f32_dw_fma", "matmul_f32_dw_split", "matmul_f32_dw_split_s"];

/// The fp32 training GEMMs a handle on [`Fp32Gemm::Fma`] redirects instead of the bit-exact `_reg` rows of [`ROWS`]
/// (the forward under each of its WGSL names, the input gradient, the accumulating weight gradient). `matmul_reg2` is
/// what a dense fp32 weight's row-window product binds (the vocabulary projection of a frozen fp32 base among them);
/// it has no bit-exact native row, so only a handle on the fused arithmetic leaves its WGSL kernel.
pub(crate) const FMA_LADDERS: &[[Rung; 3]] = &[
    ladder("matmul", serves_f32_gemm, gemm_blocks, 1, FWD_KERNELS),
    ladder("matmul_reg2", serves_f32_gemm, gemm_blocks, 1, FWD_KERNELS),
    ladder("matmul_reg3", serves_f32_gemm, gemm_blocks, 1, FWD_KERNELS),
    ladder("matmul_dx_reg", serves_f32_dx, dx_blocks, 2, DX_KERNELS),
    ladder("matmul_dw_reg", serves_f32_dw, dw_blocks, 0, DW_KERNELS),
];

pub(crate) const ROWS: &[Row] = &[
    Row {
        slow: "matmul_bf16_gemv#MAXM=1",
        target: Target::Named("matmul_bf16_gemv_m1"),
        bindings: BF16_GEMV_BINDINGS,
        serves: serves_bf16_gemv_m1,
        blocks: bf16_gemv_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_bf16_gemv#MAXM=2",
        target: Target::Named("matmul_bf16_gemv_m2"),
        bindings: BF16_GEMV_BINDINGS,
        serves: serves_bf16_gemv_m2,
        blocks: bf16_gemv_staged_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_bf16_gemv#MAXM=4",
        target: Target::Named("matmul_bf16_gemv_m4"),
        bindings: BF16_GEMV_BINDINGS,
        serves: serves_bf16_gemv_m4,
        blocks: bf16_gemv_staged_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_bf16_gemv#MAXM=8",
        target: Target::Named("matmul_bf16_gemv_m8"),
        bindings: BF16_GEMV_BINDINGS,
        serves: serves_bf16_gemv_m8,
        blocks: bf16_gemv_staged_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_fp8_gemv#MAXM=1",
        target: Target::Named("matmul_fp8_gemv_m1"),
        bindings: QGEMV_BINDINGS,
        serves: serves_fp8_gemv,
        blocks: qgemv_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_fp8_gemv#MAXM=2",
        target: Target::Named("matmul_fp8_gemv"),
        bindings: QGEMV_BINDINGS,
        serves: serves_fp8_gemv,
        blocks: qgemv_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_fp8_gemv#MAXM=4",
        target: Target::Named("matmul_fp8_gemv"),
        bindings: QGEMV_BINDINGS,
        serves: serves_fp8_gemv,
        blocks: qgemv_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_fp8_gemv#MAXM=8",
        target: Target::Named("matmul_fp8_gemv"),
        bindings: QGEMV_BINDINGS,
        serves: serves_fp8_gemv,
        blocks: qgemv_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_nvfp4_gemv#MAXM=1",
        target: Target::Named("matmul_nvfp4_gemv_m1_xs"),
        bindings: QGEMV_BINDINGS,
        serves: serves_nvfp4_gemv_xs,
        blocks: qgemv_blocked_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch { dynamic_shared_bytes: kernels_cuda::NVFP4_GEMV_XS_DYNAMIC_SHARED_BYTES, shared_opt_in: true, ..CudaLaunch::NONE },
    },
    Row {
        slow: "matmul_nvfp4_gemv#MAXM=1",
        target: Target::Named("matmul_nvfp4_gemv_m1"),
        bindings: QGEMV_BINDINGS,
        serves: serves_nvfp4_gemv,
        blocks: qgemv_blocked_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_nvfp4_gemv#MAXM=2",
        target: Target::Named("matmul_nvfp4_gemv_m2"),
        bindings: QGEMV_BINDINGS,
        serves: serves_nvfp4_gemv,
        blocks: qgemv_blocked_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_nvfp4_gemv#MAXM=4",
        target: Target::Named("matmul_nvfp4_gemv_m4"),
        bindings: QGEMV_BINDINGS,
        serves: serves_nvfp4_gemv,
        blocks: qgemv_blocked_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_nvfp4_gemv#MAXM=8",
        target: Target::Named("matmul_nvfp4_gemv"),
        bindings: QGEMV_BINDINGS,
        serves: serves_nvfp4_gemv,
        blocks: qgemv_blocked_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    // The MXFP4 GEMV's native twin at row capacity 1, timed against the WGSL kernel itself per shape class
    // (`native_tune::REFERENCE`): a class measured faster on the reference keeps it.
    Row {
        slow: "matmul_mxfp4_gemv#MAXM=1",
        target: Target::Named("matmul_mxfp4_gemv_m1"),
        bindings: QGEMV_BINDINGS,
        serves: serves_mxfp4_gemv::<1>,
        blocks: qgemv_blocked_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    // The MXFP4 GEMV's native twin at row capacity 2, timed against the WGSL kernel itself per shape class
    // (`native_tune::REFERENCE`): a class measured faster on the reference keeps it.
    Row {
        slow: "matmul_mxfp4_gemv#MAXM=2",
        target: Target::Named("matmul_mxfp4_gemv_m2"),
        bindings: QGEMV_BINDINGS,
        serves: serves_mxfp4_gemv::<2>,
        blocks: qgemv_blocked_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    // The MXFP4 GEMV's native twin at row capacity 4, timed against the WGSL kernel itself per shape class
    // (`native_tune::REFERENCE`): a class measured faster on the reference keeps it.
    Row {
        slow: "matmul_mxfp4_gemv#MAXM=4",
        target: Target::Named("matmul_mxfp4_gemv_m4"),
        bindings: QGEMV_BINDINGS,
        serves: serves_mxfp4_gemv::<4>,
        blocks: qgemv_blocked_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    // The MXFP4 GEMV's native twin at row capacity 8, timed against the WGSL kernel itself per shape class
    // (`native_tune::REFERENCE`): a class measured faster on the reference keeps it.
    Row {
        slow: "matmul_mxfp4_gemv#MAXM=8",
        target: Target::Named("matmul_mxfp4_gemv"),
        bindings: QGEMV_BINDINGS,
        serves: serves_mxfp4_gemv::<8>,
        blocks: qgemv_blocked_blocks,
        requires_wgsl_upgrade: false,
        align_words: 4,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "moe_router_topk",
        target: Target::Named("moe_router_topk"),
        bindings: MOE_ROUTER_TOPK_BINDINGS,
        serves: serves_moe_router_topk,
        blocks: moe_router_topk_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "moe_nvfp4_grouped",
        target: Target::Named("moe_nvfp4_grouped"),
        bindings: MOE_NVFP4_GROUPED_BINDINGS,
        serves: serves_moe_nvfp4_grouped,
        blocks: moe_nvfp4_grouped_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "moe_nvfp4_dx_gather",
        target: Target::Named("moe_nvfp4_dx_gather"),
        bindings: MOE_NVFP4_DX_GATHER_BINDINGS,
        serves: serves_moe_nvfp4_dx_gather,
        blocks: moe_dx_gather_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "moe_mxfp8_dx_gather",
        target: Target::Named("moe_mxfp8_dx_gather"),
        bindings: MOE_MXFP8_DX_GATHER_BINDINGS,
        serves: serves_moe_mxfp8_dx_gather,
        blocks: moe_dx_gather_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "moe_nvfp4_gemv_gather",
        target: Target::Named("moe_nvfp4_gemv_gather"),
        bindings: MOE_NVFP4_GATHER_BINDINGS,
        serves: serves_moe_nvfp4_gather,
        blocks: moe_nvfp4_gather_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "paged_kv_append_i8_clipped_batched",
        target: Target::Named("kv_append_i8_clipped"),
        bindings: KV_APPEND_I8_BINDINGS,
        serves: serves_kv_append_i8,
        blocks: kv_append_i8_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "paged_kv_append_batched_word#pool=bf16",
        target: Target::Named("kv_append_bf16"),
        bindings: KV_APPEND_BF16_BINDINGS,
        serves: serves_kv_append_bf16,
        blocks: kv_append_bf16_blocks,
        requires_wgsl_upgrade: false,
        // 16-byte loads of the source rows and 8-byte stores into the pool.
        align_words: 4,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "paged_flash_decode_gqa_combine",
        target: Target::Named("paged_flash_decode_gqa_combine"),
        bindings: COPY_BINDINGS,
        serves: serves_flash_combine,
        blocks: flash_combine_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    // The int8 decode linear is a CANDIDATE SET, not one redirect: every row below that serves a dispatch is a
    // candidate, `crate::native_tune` times them per device and shape class and `serving` takes its choice. The
    // first row is the untuned default - the dp4a/tensor-core GEMV, valid on every device that has `__dp4a`.
    // Each states the compute capability it needs through its registry entry's floor (`Target::Named` resolves
    // only at or above it) and the row counts and `K` multiples it serves through `serves`.
    Row {
        slow: "matmul_i8_gemv",
        target: Target::Named("matmul_i8_gemv"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_i8_gemv,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: true,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_i8_gemv",
        target: Target::Named("matmul_i8_gemv_wide"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_i8_gemv_wide,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: true,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_i8_gemv",
        target: Target::Named("matmul_i8_mma_m16"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_i8_mma_m16,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: true,
        align_words: 4,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_i8_gemv",
        target: Target::Named("matmul_i8_mma_m32"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_i8_mma_m32,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: true,
        align_words: 4,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    // The weight-streaming candidates (cp.async ring, ldmatrix, K split over a cluster of 1, 2, 4 or 8 blocks).
    Row {
        slow: "matmul_i8_gemv",
        target: Target::Named("matmul_i8_stream_s1"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_i8_stream,
        blocks: i8_stream_blocks::<1>,
        requires_wgsl_upgrade: true,
        align_words: 4,
        input: Input::PACKED,
        launch: i8_stream_launch(1, 64, 32, 5),
    },
    Row {
        slow: "matmul_i8_gemv",
        target: Target::Named("matmul_i8_stream_s2"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_i8_stream,
        blocks: i8_stream_blocks::<2>,
        requires_wgsl_upgrade: true,
        align_words: 4,
        input: Input::PACKED,
        launch: i8_stream_launch(2, 64, 32, 5),
    },
    Row {
        slow: "matmul_i8_gemv",
        target: Target::Named("matmul_i8_stream_s4"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_i8_stream,
        blocks: i8_stream_blocks::<4>,
        requires_wgsl_upgrade: true,
        align_words: 4,
        input: Input::PACKED,
        launch: i8_stream_launch(4, 64, 32, 5),
    },
    Row {
        slow: "matmul_i8_gemv",
        target: Target::Named("matmul_i8_stream_s8"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_i8_stream,
        blocks: i8_stream_blocks::<8>,
        requires_wgsl_upgrade: true,
        align_words: 4,
        input: Input::PACKED,
        launch: i8_stream_launch(8, 64, 32, 5),
    },
    Row {
        slow: "matmul_i8_gemv",
        target: Target::Named("matmul_i8_stream_w1"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_i8_stream,
        blocks: i8_stream_blocks::<1>,
        requires_wgsl_upgrade: true,
        align_words: 4,
        input: Input::PACKED,
        launch: i8_stream_launch(1, 128, 32, 4),
    },
    Row {
        slow: "matmul_i8_gemv",
        target: Target::Named("matmul_i8_stream_w2"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_i8_stream,
        blocks: i8_stream_blocks::<2>,
        requires_wgsl_upgrade: true,
        align_words: 4,
        input: Input::PACKED,
        launch: i8_stream_launch(2, 128, 32, 4),
    },
    Row {
        slow: "matmul_i8_gemv",
        target: Target::Named("matmul_i8_stream_w4"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_i8_stream,
        blocks: i8_stream_blocks::<4>,
        requires_wgsl_upgrade: true,
        align_words: 4,
        input: Input::PACKED,
        launch: i8_stream_launch(4, 128, 32, 4),
    },
    Row {
        slow: "matmul_i8_gemv",
        target: Target::Named("matmul_i8_stream_w8"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_i8_stream,
        blocks: i8_stream_blocks::<8>,
        requires_wgsl_upgrade: true,
        align_words: 4,
        input: Input::PACKED,
        launch: i8_stream_launch(8, 128, 32, 4),
    },
    // The q4 (W4A8) decode GEMV: the int8 row's structure over 4-bit weights,
    // bit-identical to `matmul_q4_gemv_reg` (`tests/q4_gemv_native.rs`).
    Row {
        slow: "matmul_q4_gemv",
        target: Target::Operator { op: Op::MatMul, weight: Dtype::Q4 },
        bindings: I8_GEMV_BINDINGS,
        serves: serves_q4_gemv,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: true,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    // The affine K-quant (Q4_K / Q5_K) decode GEMVs. They round once per
    // 32-element group where the WGSL tier rounds per quad, so they are held
    // to the fp32 summation bound against an f64 oracle rather than to the
    // WGSL tier's bits (`tests/kq_native.rs`). No WGSL upgrade precedes
    // them: the WGSL kernel is already the GEMV. Few rows take the block with
    // one weight row a thread; batched rows the one with four
    // ([`KQ_GEMV_WIDE_MIN_ROWS`]).
    Row {
        slow: "matmul_kq_gemv#CODE_BITS=4",
        target: Target::Operator { op: Op::MatMul, weight: Dtype::Q4K },
        bindings: KQ_GEMV_BINDINGS,
        serves: serves_kq_gemv_narrow,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_kq_gemv#CODE_BITS=4",
        target: Target::Named("matmul_kq4_gemv_wide"),
        bindings: KQ_GEMV_BINDINGS,
        serves: serves_kq_gemv_wide,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_kq_gemv#CODE_BITS=8",
        target: Target::Operator { op: Op::MatMul, weight: Dtype::Q8K },
        bindings: KQ_GEMV_BINDINGS,
        serves: serves_kq_gemv_narrow,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_kq_gemv#CODE_BITS=8",
        target: Target::Named("matmul_kq8_gemv_wide"),
        bindings: KQ_GEMV_BINDINGS,
        serves: serves_kq_gemv_wide,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    // The prefill/DiT GEMM, at every shape the WGSL kernel serves. Its
    // grouped int32 sums are exact and folded in the reference's order with
    // the reference's two roundings, so this row is bit-identical too
    // (`tests/i8_dyn_native.rs`).
    Row {
        slow: "matmul_i8_dyn",
        target: Target::Named("matmul_i8_dp4a"),
        bindings: I8_GEMV_BINDINGS,
        serves: serves_i8_dyn,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    // The affine K-quant prefill GEMMs: the int8 GEMM's block over K-quant
    // codes, held to the fp32 summation bound against an f64 oracle rather
    // than to the WGSL tier's bits (`tests/kq_native.rs`).
    Row {
        slow: "matmul_kq_dyn#CODE_BITS=4",
        target: Target::Named("matmul_kq4_dp4a"),
        bindings: KQ_GEMV_BINDINGS,
        serves: serves_kq_dyn,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_kq_dyn#CODE_BITS=8",
        target: Target::Named("matmul_kq8_dp4a"),
        bindings: KQ_GEMV_BINDINGS,
        serves: serves_kq_dyn,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    // The fp32 decode GEMV every model dispatches for `m <= 32` (`model::block::gemm_variant`): the WGSL tier reads one
    // word per lane and, with several rows of x, the activation from the cache once per weight row. The native kernel
    // keeps the WGSL kernel's 64 virtual accumulators and fold order, so it is bit-identical (`tests/f32_gemv_native.rs`).
    Row {
        slow: "matmul_gemv",
        target: Target::Named("matmul_f32_gemv"),
        bindings: F32_GEMM_BINDINGS,
        serves: serves_f32_gemv_one,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: true,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_gemv",
        target: Target::Named("matmul_f32_gemv_rows"),
        bindings: F32_GEMM_BINDINGS,
        serves: serves_f32_gemv_rows,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: true,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    // The plain one-thread-per-output fp32 GEMM: what a small output (a ViT tile's 101 rows, a conditioning row)
    // gets from `model::block::pick_gemm`, and far slower than the register-tiled kernel on a CUDA device. The
    // same arithmetic (one fp32 accumulator per output, product and sum each rounded, k ascending), so the same
    // native kernel serves it bit for bit (`tests/f32_reg_native.rs`).
    Row {
        slow: "matmul",
        target: Target::Named("matmul_f32_reg"),
        bindings: F32_GEMM_BINDINGS,
        serves: serves_f32_gemm,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    // The register-tiled fp32 GEMM half the workspace dispatches. One fp32
    // accumulator per output, product and sum each rounded, k ascending: the
    // reference's own arithmetic, so bit-identical (`tests/f32_reg_native.rs`).
    Row {
        slow: "matmul_reg3",
        target: Target::Named("matmul_f32_reg"),
        bindings: F32_GEMM_BINDINGS,
        serves: serves_f32_gemm,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    // Its input gradient: `Params { m, k, n, accumulate }`, the output `m x k`.
    Row {
        slow: "matmul_dx_reg",
        target: Target::Named("matmul_f32_dx_reg"),
        bindings: F32_GEMM_BINDINGS,
        serves: serves_f32_dx,
        blocks: dx_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    // The accumulating weight gradient: `Params { m, k, n }`, the output `n x k`.
    Row {
        slow: "matmul_dw_reg",
        target: Target::Named("matmul_f32_dw_reg"),
        bindings: F32_GEMM_BINDINGS,
        serves: serves_f32_dw,
        blocks: dw_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    // The grouped expert GEMMs on tensor cores, on the slots a model dispatches where it accepts bf16 operands
    // (`GROUPED_TC_SLOTS`); the plain slots keep the WGSL reference's bits. The tuner times each against that reference
    // (`native_tune::REFERENCE`) per shape class and a class measured faster on it keeps it.
    Row {
        slow: "matmul_reg3_grouped#tc",
        target: Target::Named("matmul_grouped_bf16_nt"),
        bindings: GROUPED_GEMM_BINDINGS,
        serves: serves_grouped,
        blocks: grouped_gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_reg3_grouped#tc",
        target: Target::Named("matmul_grouped_bf16_nt_o2"),
        bindings: GROUPED_GEMM_BINDINGS,
        serves: serves_grouped,
        blocks: grouped_gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_grouped_nn#tc",
        target: Target::Named("matmul_grouped_bf16_nn"),
        bindings: GROUPED_GEMM_BINDINGS,
        serves: serves_grouped,
        blocks: grouped_gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_grouped_nn#tc",
        target: Target::Named("matmul_grouped_bf16_nn_o2"),
        bindings: GROUPED_GEMM_BINDINGS,
        serves: serves_grouped,
        blocks: grouped_gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_grouped_dw#tc",
        target: Target::Named("matmul_grouped_bf16_dw"),
        bindings: GROUPED_DW_BINDINGS,
        serves: serves_grouped,
        blocks: grouped_dw_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "matmul_grouped_dw#tc",
        target: Target::Named("matmul_grouped_bf16_dw_o2"),
        bindings: GROUPED_DW_BINDINGS,
        serves: serves_grouped,
        blocks: grouped_dw_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    // The paged selection read for heads up to 256 wide (the cooperative WGSL twin holds 128): the dot products and
    // value sums reassociated, held to an f64 oracle and to the WGSL tier's error (`tests/paged_sparse_native.rs`).
    Row {
        slow: "paged_sparse_attn",
        target: Target::Named("paged_sparse_attn"),
        bindings: PAGED_SPARSE_ATTN_BINDINGS,
        serves: serves_paged_sparse_attn,
        blocks: sparse_attn_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    // The grouped K-quant expert products: the K-quant GEMV's block on one tile of an expert's slots. They round once
    // per 32-element group where the WGSL tier rounds per quad, so they are held to the fp32 summation bound against an
    // f64 oracle and to no worse than the WGSL tier (`model`'s `moe_kq_grouped` tests).
    Row {
        slow: "moe_kq_grouped#CODE_BITS=4",
        target: Target::Named("moe_kq4_grouped"),
        bindings: MOE_KQ_GROUPED_BINDINGS,
        serves: serves_moe_kq_grouped,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "moe_kq_grouped#CODE_BITS=8",
        target: Target::Named("moe_kq8_grouped"),
        bindings: MOE_KQ_GROUPED_BINDINGS,
        serves: serves_moe_kq_grouped,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    // The gathered K-quant expert products: the grouped form's tile code on one slot, so a slot's output is the grouped
    // product's bit for bit and a sublayer call computes one function whatever its row count (`model`'s
    // `moe_kq_grouped` tests).
    Row {
        slow: "moe_kq_gemv_gather#CODE_BITS=4",
        target: Target::Named("moe_kq4_gather"),
        bindings: MOE_KQ_GATHER_BINDINGS,
        serves: serves_moe_kq_gather,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "moe_kq_gemv_gather#CODE_BITS=8",
        target: Target::Named("moe_kq8_gather"),
        bindings: MOE_KQ_GATHER_BINDINGS,
        serves: serves_moe_kq_gather,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    // A prefill round: an expert's rows staged once for a run of its tiles. First, and the narrower registration
    // first: `apply` takes the first row that serves.
    Row {
        slow: "moe_i8_grouped",
        target: Target::Named("moe_i8_grouped_mma_runs_k512"),
        bindings: MOE_I8_GROUPED_BINDINGS,
        serves: serves_moe_i8_grouped_runs::<{ kernels_cuda::MOE_GROUPED_RUNS_KG[0] }>,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: moe_grouped_runs_launch(kernels_cuda::MOE_GROUPED_RUNS_KG[0]),
    },
    Row {
        slow: "moe_i8_grouped",
        target: Target::Named("moe_i8_grouped_mma_runs"),
        bindings: MOE_I8_GROUPED_BINDINGS,
        serves: serves_moe_i8_grouped_runs::<{ kernels_cuda::MOE_GROUPED_RUNS_KG[1] }>,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: moe_grouped_runs_launch(kernels_cuda::MOE_GROUPED_RUNS_KG[1]),
    },
    // Four tiles of an expert a warp, the per-group sum reassociated: after the bit-identical rows, so a device that
    // does not tune keeps an exact kernel; the tuner admits it against the int8 resolution and times it.
    Row {
        slow: "moe_i8_grouped",
        target: Target::Named("moe_i8_grouped_mma_wide"),
        bindings: MOE_I8_GROUPED_BINDINGS,
        serves: serves_moe_i8_grouped_dense,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    Row {
        slow: "moe_i8_grouped",
        target: Target::Operator { op: Op::MoeExpertLinear, weight: Dtype::I8 },
        bindings: MOE_I8_GROUPED_BINDINGS,
        serves: serves_moe_i8_grouped,
        blocks: gemm_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    // The 3x3 / stride-1 / pad-1 forward of a layer at least one 64-channel
    // tile wide, as a direct convolution: the same bits as the implicit GEMM
    // rows below (same reduction order, same fused multiply-adds), which
    // serve every other shape. These come FIRST: `apply` takes the first row
    // of a slot that serves the dispatch.
    Row { slow: "conv2d", target: Target::Named("conv2d_fwd3x3_f32"), bindings: CONV2D_BINDINGS, serves: serves_conv3x3, blocks: conv3x3_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "conv_bias", target: Target::Named("conv2d_bias_fwd3x3_f32"), bindings: CONV_BIAS_BINDINGS, serves: serves_conv3x3, blocks: conv3x3_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "conv_bias_reg", target: Target::Named("conv2d_bias_fwd3x3_f32"), bindings: CONV_BIAS_BINDINGS, serves: serves_conv3x3, blocks: conv3x3_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    // The fused conv -> BatchNorm-eval affine -> activation of the eval-mode
    // conv units: the same two kernels with the epilogue on the finished sum.
    Row { slow: "conv_act_reg", target: Target::Named("conv2d_act_fwd3x3_f32"), bindings: CONV_BIAS_BINDINGS, serves: serves_conv_act3x3, blocks: conv3x3_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "conv_act", target: Target::Named("conv2d_act_fwd3x3_f32"), bindings: CONV_BIAS_BINDINGS, serves: serves_conv_act3x3, blocks: conv3x3_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    // The dense convolution and its input gradient. Unlike the two rows above
    // these do NOT reproduce the WGSL kernel's bits: they sum the same
    // reduction in the same order with a fused multiply-add, one rounding
    // where the reference has two. Their gate (`tests/conv2d_native.rs`)
    // holds them to the fp32 summation-order bound instead of to raw bits.
    Row { slow: "conv2d", target: Target::Named("conv2d_fwd_f32"), bindings: CONV2D_BINDINGS, serves: serves_conv, blocks: conv2d_fwd_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "conv2d_dx", target: Target::Named("conv2d_dx_f32"), bindings: CONV2D_BINDINGS, serves: serves_conv, blocks: conv2d_dx_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    // The biased forward, and its register-tiled WGSL sibling (same uniform,
    // same bindings - only the WGSL dispatch geometry differs, and the native
    // kernel derives its own block count from the uniform).
    Row { slow: "conv_bias", target: Target::Named("conv2d_bias_fwd_f32"), bindings: CONV_BIAS_BINDINGS, serves: serves_conv, blocks: conv2d_fwd_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "conv_bias_reg", target: Target::Named("conv2d_bias_fwd_f32"), bindings: CONV_BIAS_BINDINGS, serves: serves_conv, blocks: conv2d_fwd_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "conv_act_reg", target: Target::Named("conv2d_act_fwd_f32"), bindings: CONV_BIAS_BINDINGS, serves: serves_conv_act, blocks: conv2d_fwd_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "conv_act", target: Target::Named("conv2d_act_fwd_f32"), bindings: CONV_BIAS_BINDINGS, serves: serves_conv_act, blocks: conv2d_fwd_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    // The weight gradient of a grouped or dilated conv (every depthwise layer):
    // one block per filter instead of one thread per weight, re-associated sums
    // gated like the dense gradient (`tests/conv2d_native.rs`).
    // The depthwise forward of the grouped / dilated family (the recognizers' mixing and context convs).
    Row { slow: "conv2d_gd", target: Target::Named("conv2d_gd_fwd_f32"), bindings: CONV2D_BINDINGS, serves: serves_conv_depthwise, blocks: conv_gd_fwd_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "conv2d_gd_reg", target: Target::Named("conv2d_gd_fwd_f32"), bindings: CONV2D_BINDINGS, serves: serves_conv_depthwise, blocks: conv_gd_fwd_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "conv2d_gd_dw", target: Target::Named("conv2d_gd_dw_f32"), bindings: CONV2D_BINDINGS, serves: serves_conv_gd, blocks: conv_gd_dw_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    // BatchNorm's per-channel reductions: one block per channel instead of
    // one thread. Re-associated sums, gated like the conv rows
    // (`tests/bn_native.rs`).
    Row { slow: "bn_stats", target: Target::Named("bn_stats_f32"), bindings: BN_STATS_BINDINGS, serves: serves_bn, blocks: bn_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "bn_dstats", target: Target::Named("bn_dstats_f32"), bindings: BN_FOUR_BINDINGS, serves: serves_bn, blocks: bn_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "bn_dgamma", target: Target::Named("bn_dgamma_f32"), bindings: BN_FOUR_BINDINGS, serves: serves_bn, blocks: bn_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "bn_dbeta", target: Target::Named("bn_dbeta_f32"), bindings: BN_DBETA_BINDINGS, serves: serves_bn, blocks: bn_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    // BatchNorm's elementwise passes: the same arithmetic per element as the
    // WGSL kernels, so these ARE bit-identical, and gated so.
    Row { slow: "bn_train", target: Target::Named("bn_train_f32"), bindings: BN_FOUR_BINDINGS, serves: serves_bn, blocks: bn_elem_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "bn_dx", target: Target::Named("bn_dx_f32"), bindings: BN_FOUR_BINDINGS, serves: serves_bn, blocks: bn_elem_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    // GroupNorm's apply pass, plane-blocked like BatchNorm's: the same
    // arithmetic per element, bit-identical (`tests/gn_apply_native.rs`).
    Row { slow: "gn_apply", target: Target::Named("gn_apply_f32"), bindings: BN_FOUR_BINDINGS, serves: serves_gn, blocks: bn_elem_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    // The row softmax with each lane's columns in registers: the WGSL
    // kernel's partition and fold order, bit-identical
    // (`tests/softmax_rows_native.rs`). One row per register bucket, the
    // smallest first - `apply` takes the first that serves the row length.
    // The cross-entropy backward's per-row statistics: a block per row. The sum is
    // reassociated, so it is held to the fp32 summation bound (`tests/ce_stats_native.rs`).
    // Gated DeltaNet's decay-scale gradient: a block per head (`tests/gdn_dscale_native.rs`).
    Row { slow: "gdn_state_decay_bwd_dscale", target: Target::Named("gdn_state_decay_bwd_dscale_f32"), bindings: DSCALE_BINDINGS, serves: serves_dscale, blocks: dscale_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "ce_stats", target: Target::Named("ce_stats_f32"), bindings: CE_STATS_BINDINGS, serves: serves_ce_stats, blocks: ce_stats_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "softmax_rows", target: Target::Named("softmax_rows_f32_k8"), bindings: COPY_BINDINGS, serves: serves_softmax_rows_k8, blocks: softmax_rows_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "softmax_rows", target: Target::Named("softmax_rows_f32_k16"), bindings: COPY_BINDINGS, serves: serves_softmax_rows_k16, blocks: softmax_rows_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "softmax_rows", target: Target::Named("softmax_rows_f32_k32"), bindings: COPY_BINDINGS, serves: serves_softmax_rows_k32, blocks: softmax_rows_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "softmax_rows", target: Target::Named("softmax_rows_f32_k64"), bindings: COPY_BINDINGS, serves: serves_softmax_rows_k64, blocks: softmax_rows_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    // The CSP plumbing and the SiLU pair: copies and elementwise expressions,
    // bit-identical, gated so (`tests/plumb_native.rs`).
    Row { slow: "concat_split", target: Target::Named("concat_split_f32"), bindings: COPY_BINDINGS, serves: serves_chan_window, blocks: chan_window_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "chan_place", target: Target::Named("chan_place_f32"), bindings: COPY_BINDINGS, serves: serves_chan_window, blocks: chan_window_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "concat2", target: Target::Named("concat2_f32"), bindings: CONCAT2_BINDINGS, serves: serves_concat2, blocks: concat2_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    // The transformer glue: bias add, residual add and the erf GELU, four elements a thread, bit-identical
    // (`tests/elementwise_native.rs`).
    Row { slow: "bias_add", target: Target::Named("bias_add_f32"), bindings: BIAS_ADD_BINDINGS, serves: serves_bias_add, blocks: bias_add_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "add2", target: Target::Named("add2_f32"), bindings: CONCAT2_BINDINGS, serves: serves_flat, blocks: flat_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "mul", target: Target::Named("mul_f32"), bindings: CONCAT2_BINDINGS, serves: serves_flat, blocks: flat_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    // A compact block into `dst` at a flat offset (the MLP row chunks, the vision splice): params [n, base].
    Row { slow: "splice_add", target: Target::Named("splice_add_f32"), bindings: COPY_BINDINGS, serves: serves_splice, blocks: flat_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "splice", target: Target::Named("splice_f32"), bindings: COPY_BINDINGS, serves: serves_splice, blocks: flat_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "gelu_erf", target: Target::Named("gelu_erf_f32"), bindings: COPY_BINDINGS, serves: serves_flat, blocks: flat_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "silu", target: Target::Named("silu_f32"), bindings: COPY_BINDINGS, serves: serves_flat, blocks: flat_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    Row { slow: "silu_bwd", target: Target::Named("silu_bwd_f32"), bindings: CONCAT2_BINDINGS, serves: serves_flat, blocks: flat_blocks, requires_wgsl_upgrade: false, align_words: 1, input: Input::PACKED, launch: CudaLaunch::NONE },
    // Bidirectional flash attention at head_dim 128. A reordered sum, so not
    // bit-identical: the gate holds both tiers to one stated tolerance
    // against an f64 oracle (`tests/flash_bidir_native.rs`).
    Row {
        slow: "flash_attn_bidir_reg2",
        target: Target::Named("flash_bidir_f32"),
        bindings: FLASH_BIDIR_BINDINGS,
        serves: serves_flash_bidir,
        blocks: flash_bidir_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    // The same at head_dim 64 (CLIP) on fp16 tensor cores: fp16 operands, fp32 accumulation, held to its own stated
    // tolerance (`tests/flash_attn_f16_native.rs`).
    Row {
        slow: "flash_attn_bidir_reg2",
        target: Target::Named("flash_bidir_f16_hd64"),
        bindings: FLASH_BIDIR_BINDINGS,
        serves: serves_flash_bidir_hd64,
        blocks: flash_bidir_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    // `minimaxh3`'s video sparse attention at head_dim 128: the bidir kernel's core over one
    // query tile's kept key tiles, held to the same tolerance (`tests/flash_vsa_native.rs`).
    Row {
        slow: "flash_attn_vsa",
        target: Target::Named("flash_vsa_f32"),
        bindings: FLASH_VSA_BINDINGS,
        serves: serves_flash_vsa,
        blocks: flash_vsa_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
    // SAM's relative-position-bias attention (windowed and global spans) at head_dim 64 on fp16 tensor cores.
    Row {
        slow: "flash_attn_cross_relpos",
        target: Target::Named("flash_cross_relpos_f16_hd64"),
        bindings: FLASH_CROSS_RELPOS_BINDINGS,
        serves: serves_flash_cross_relpos_hd64,
        blocks: flash_cross_relpos_blocks,
        requires_wgsl_upgrade: false,
        align_words: 1,
        input: Input::PACKED,
        launch: CudaLaunch::NONE,
    },
];

/// `flash_attn_cross_relpos.wgsl`'s bindings: params, `q`, `k`, `v`, `rel_h`, `rel_w`, the written `out`.
const FLASH_CROSS_RELPOS_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
];

/// The head width the fp16 tensor-core flash kernels are compiled for.
const FLASH_F16_HEAD_DIM: u32 = 64;

/// Query rows one block of the fp16 flash kernels covers - their registry tile.
const FLASH_F16_ROWS: u32 = 64;

/// The packed-slab params of `serves_flash_bidir`, at head_dim 64, with every row start and head offset a whole
/// number of 16-byte vectors (the kernel loads rows as float4).
fn serves_flash_bidir_hd64(p: &[u32]) -> bool {
    matches!(p, [bsz, heads, t, hd, stride, q_off, k_off, v_off, d_model]
        if *bsz >= 1 && *heads >= 1 && *t >= 1 && *hd == FLASH_F16_HEAD_DIM
        && [*stride, *q_off, *k_off, *v_off, *d_model].iter().all(|w| w % 4 == 0)
        && u64::from(*bsz) * u64::from(*heads) * u64::from(t.div_ceil(FLASH_F16_ROWS)) <= u64::from(u32::MAX))
}

/// `[bsz, n_heads, t_dec, t_enc, head_dim, q_stride, q_off, k_stride, k_off, v_stride, v_off, d_model, kh_ext, kw_ext]`
/// at head_dim 64 with 16-byte aligned rows and a key grid that covers the keys.
fn serves_flash_cross_relpos_hd64(p: &[u32]) -> bool {
    matches!(p, [bsz, heads, t_dec, t_enc, hd, qs, qo, ks, ko, vs, vo, d_model, kh, kw]
        if *bsz >= 1 && *heads >= 1 && *t_dec >= 1 && *t_enc >= 1 && *hd == FLASH_F16_HEAD_DIM && *kh >= 1 && *kw >= 1
        && u64::from(*kh) * u64::from(*kw) >= u64::from(*t_enc)
        && [*qs, *qo, *ks, *ko, *vs, *vo, *d_model].iter().all(|w| w % 4 == 0)
        && u64::from(*bsz) * u64::from(*heads) * u64::from(t_dec.div_ceil(FLASH_F16_ROWS)) <= u64::from(u32::MAX))
}

/// One block per `tile.0` query rows of one (span, head).
fn flash_cross_relpos_blocks(p: &[u32], tile: (u32, u32)) -> u32 {
    p[0] * p[1] * p[2].div_ceil(tile.0)
}

/// The flash attention family's bindings: params, the packed `qkv` slab, the
/// written `out`.
const FLASH_BIDIR_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageReadWrite];

/// The head width the native flash kernel is compiled for.
const FLASH_BIDIR_HEAD_DIM: u32 = 128;

/// Query rows one block of the native flash kernel covers - its registry
/// tile, which a unit test holds this to.
const FLASH_BIDIR_ROWS: u32 = 64;

/// `[bsz, n_heads, T, head_dim, qkv_stride, q_off, k_off, v_off, d_model]`
/// with something to attend, at the one head width the kernel serves, and a
/// grid the 32-bit block index covers.
fn serves_flash_bidir(p: &[u32]) -> bool {
    matches!(p, [bsz, heads, t, hd, _, _, _, _, _] if *bsz >= 1 && *heads >= 1 && *t >= 1 && *hd == FLASH_BIDIR_HEAD_DIM
        && u64::from(*bsz) * u64::from(*heads) * u64::from(t.div_ceil(FLASH_BIDIR_ROWS)) <= u64::from(u32::MAX))
}

/// One block per `tile.0` query rows of one (sample, head).
fn flash_bidir_blocks(p: &[u32], tile: (u32, u32)) -> u32 {
    p[0] * p[1] * p[2].div_ceil(tile.0)
}

/// `flash_attn_vsa.wgsl`'s bindings: params, the packed `qkv` slab, the written `out`, the tile slot map, the
/// tiles' live counts, the per-head keep mask.
const FLASH_VSA_BINDINGS: &[BindKind] =
    &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageReadWrite, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageRead];

/// `[tiles, n_heads, head_dim, qkv_stride, q_off, k_off, v_off, d_model]` with something to attend, at the head
/// width the kernel serves, and a grid the 32-bit block index covers.
fn serves_flash_vsa(p: &[u32]) -> bool {
    matches!(p, [tiles, heads, hd, _, _, _, _, _] if *tiles >= 1 && *heads >= 1 && *hd == FLASH_BIDIR_HEAD_DIM
        && u64::from(*tiles) * u64::from(*heads) <= u64::from(u32::MAX))
}

/// One block per (head, query tile): the WGSL kernel pairs two tiles a workgroup, the native one does not.
fn flash_vsa_blocks(p: &[u32], _tile: (u32, u32)) -> u32 {
    p[0] * p[1]
}

/// One read operand, one written output (`concat_split`, `chan_place`, `silu`).
const COPY_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageReadWrite];

/// Two read operands, one written output (`concat2`, `silu_bwd`).
const CONCAT2_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite];

/// `ce_stats.wgsl`'s bindings: params, logits, targets, the written statistics.
const CE_STATS_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite];

/// `gdn_state_decay_bwd_dscale.wgsl`'s bindings: params, `d_state`, `state_in`, `g_cs`, the accumulated `d_g_cs`.
const DSCALE_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite];

/// `[bh, dk, dv, c_len, g_cs_off, state_off]`, every extent non-zero.
fn serves_dscale(p: &[u32]) -> bool {
    matches!(p, [bh, dk, dv, c, _, _] if *bh >= 1 && *dk >= 1 && *dv >= 1 && *c >= 1)
}

/// A block per head.
fn dscale_blocks(p: &[u32], _tile: (u32, u32)) -> u32 {
    p[0]
}

/// `[n_rows, u_bins, ignore]`, both extents non-zero.
fn serves_ce_stats(p: &[u32]) -> bool {
    matches!(p, [rows, bins, _] if *rows >= 1 && *bins >= 1 && u64::from(*rows) * u64::from(*bins) <= u64::from(u32::MAX))
}

/// A block per row.
fn ce_stats_blocks(p: &[u32], _tile: (u32, u32)) -> u32 {
    p[0]
}

/// `[N, Ctot, Csrc, c_off, H, W]` with the window inside the wider map.
fn serves_chan_window(p: &[u32]) -> bool {
    matches!(p, [n, ctot, csrc, off, h, w] if *n >= 1 && *csrc >= 1 && *h >= 1 && *w >= 1
        && u64::from(*off) + u64::from(*csrc) <= u64::from(*ctot)
        && u64::from(*n) * u64::from(*ctot) * u64::from(*h) * u64::from(*w) <= u64::from(u32::MAX))
}

/// A block per run of `tile.1` floats of one window plane, plane-major (or per
/// run of that many consecutive elements when the planes are tiny).
fn chan_window_blocks(p: &[u32], tile: (u32, u32)) -> u32 {
    let hw = p[4] * p[5];
    if hw < SMALL_PLANE {
        return (p[0] * p[2] * hw).div_ceil(tile.1);
    }
    p[0] * p[2] * hw.div_ceil(tile.1)
}

/// Planes of fewer floats than this are copied flat, a block per run of
/// `tile.1` consecutive elements across planes (the kernels do the same
/// split on the same bound).
const SMALL_PLANE: u32 = 32;

/// `[N, Ca, Cb, H, W]`, both inputs non-empty.
fn serves_concat2(p: &[u32]) -> bool {
    matches!(p, [n, ca, cb, h, w] if *n >= 1 && *ca >= 1 && *cb >= 1 && *h >= 1 && *w >= 1
        && u64::from(*n) * (u64::from(*ca) + u64::from(*cb)) * u64::from(*h) * u64::from(*w) <= u64::from(u32::MAX))
}

/// A block per run of `tile.1` floats of one output plane, plane-major.
fn concat2_blocks(p: &[u32], tile: (u32, u32)) -> u32 {
    let hw = p[3] * p[4];
    if hw < SMALL_PLANE {
        return (p[0] * (p[1] + p[2]) * hw).div_ceil(tile.1);
    }
    p[0] * (p[1] + p[2]) * hw.div_ceil(tile.1)
}

/// `[total]`, non-empty.
fn serves_flat(p: &[u32]) -> bool {
    matches!(p, [total] if *total >= 1)
}

/// `[n, base]` with something to move; `base + n` must index with 32 bits.
fn serves_splice(p: &[u32]) -> bool {
    matches!(p, [n, base] if *n >= 1 && u64::from(*n) + u64::from(*base) <= u64::from(u32::MAX))
}

/// `bias_add.wgsl`'s bindings: params, the biased `out` (read and written), the `bias` row.
const BIAS_ADD_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageReadWrite, BindKind::StorageRead];

/// `[m, n]` with something to add; the whole product must index with 32 bits.
fn serves_bias_add(p: &[u32]) -> bool {
    matches!(p, [m, n] if *m >= 1 && *n >= 1 && u64::from(*m) * u64::from(*n) <= u64::from(u32::MAX))
}

/// A block per run of `tile.1` elements of the `m * n` array.
fn bias_add_blocks(p: &[u32], tile: (u32, u32)) -> u32 {
    (p[0] * p[1]).div_ceil(tile.1)
}

/// A block per run of `tile.1` elements.
fn flat_blocks(p: &[u32], tile: (u32, u32)) -> u32 {
    p[0].div_ceil(tile.1)
}

/// `brain_bn_train`/`brain_bn_dx`: one block per run of `tile.1` elements of
/// one `(n, c)` plane - the kernels number them plane-major.
fn bn_elem_blocks(p: &[u32], tile: (u32, u32)) -> u32 {
    p[0] * p[1] * (p[2] * p[3]).div_ceil(tile.1)
}

/// `bn_stats.wgsl`'s bindings: params, `x`, then the written `mean` and `var`.
const BN_STATS_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageReadWrite, BindKind::StorageReadWrite];

/// `bn_dstats.wgsl`'s and `bn_dgamma.wgsl`'s bindings: params, three read
/// operands, one written output.
const BN_FOUR_BINDINGS: &[BindKind] =
    &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite];

/// `bn_dbeta.wgsl`'s bindings: params, `dy`, the accumulated `dbeta`.
const BN_DBETA_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageReadWrite];

/// The BatchNorm uniform `[N, C, H, W]` with every extent non-zero.
fn serves_bn(p: &[u32]) -> bool {
    matches!(p, [n, c, h, w] if *n >= 1 && *c >= 1 && *h >= 1 && *w >= 1)
        && p.iter().map(|&v| u64::from(v)).product::<u64>() <= u64::from(u32::MAX)
}

/// The GroupNorm uniform `[N, C, H, W, G]`: every extent non-zero and the
/// channels a whole number of groups.
fn serves_gn(p: &[u32]) -> bool {
    matches!(p, [n, c, h, w, g] if *n >= 1 && *c >= 1 && *h >= 1 && *w >= 1 && *g >= 1 && c % g == 0)
        && p[..4].iter().map(|&v| u64::from(v)).product::<u64>() <= u64::from(u32::MAX)
}

/// Lanes a row of the native row softmax spreads over, and rows per block
/// (`BRAIN_SMR_LANES`, `BRAIN_SMR_ROWS` in `cu/softmax_rows_f32.cu`).
const SOFTMAX_ROWS_LANES: u32 = 64;
const SOFTMAX_ROWS_PER_BLOCK: u32 = 4;

/// `[rows, cols]` with `cols` in the register bucket `(lo, hi]` of `kmax`
/// values a lane.
fn serves_softmax_rows_bucket(p: &[u32], kmax: u32) -> bool {
    let (lo, hi) = ((kmax / 2) * SOFTMAX_ROWS_LANES, kmax * SOFTMAX_ROWS_LANES);
    let lo = if kmax == 8 { 0 } else { lo };
    matches!(p, [rows, cols] if *rows >= 1 && *cols > lo && *cols <= hi
        && u64::from(*rows) * u64::from(*cols) <= u64::from(u32::MAX))
}
fn serves_softmax_rows_k8(p: &[u32]) -> bool {
    serves_softmax_rows_bucket(p, 8)
}
fn serves_softmax_rows_k16(p: &[u32]) -> bool {
    serves_softmax_rows_bucket(p, 16)
}
fn serves_softmax_rows_k32(p: &[u32]) -> bool {
    serves_softmax_rows_bucket(p, 32)
}
fn serves_softmax_rows_k64(p: &[u32]) -> bool {
    serves_softmax_rows_bucket(p, 64)
}

/// Four rows per block.
fn softmax_rows_blocks(p: &[u32], _tile: (u32, u32)) -> u32 {
    p[0].div_ceil(SOFTMAX_ROWS_PER_BLOCK)
}

/// One block per channel./// One block per channel.
fn bn_blocks(p: &[u32], _tile: (u32, u32)) -> u32 {
    p[1]
}

/// A native kernel with no WGSL twin: it fuses a chain of dispatches the MODEL
/// builds, so there is nothing to redirect and a model asks for it by name -
/// [`crate::Gpu::fused_step`] - and keeps its own chain of WGSL dispatches for
/// every device that is not offered it.
///
/// The conditions are [`resolve`]'s, minus the first (there is no WGSL upgrade
/// to be active): a queried compute capability at or above the kernel's own
/// floor, a backend that accepts the source, and native kernels not withheld
/// ([`set_native_kernels`]). A shape outside [`Fused::serves`] is the caller's to route to its
/// WGSL chain, exactly like a redirected dispatch the native kernel declines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fused {
    /// `add_rms_quant`: residual add + RMSNorm + per-row int8 scale + pack.
    /// Params `[d, rows, eps (f32 bits), flags]` (flags bit 0: add `b` first);
    /// bindings `a, b, w` read, `sum, xn, xq, sx` written.
    AddRmsQuant,
    /// `add_rms_quant_e4m3`: [`Fused::AddRmsQuant`] writing the E4M3 rows of `xn` and their scales (`xq` is `[rows, d/4]` words, `sx`
    /// `[rows, d/128]` floats) instead of the int8 packing. Flags bit 0: add `b` first; bit 4: `xn` is not stored. `d` a multiple of
    /// 128.
    AddRmsQuantE4m3,
    /// The one-block form of [`Fused::AddRmsQuantE4m3`] (a row in one block of 256 threads): what the op runs at the many rows of a
    /// prefill or a mixed round, and on a device without block clusters. Same params and bindings; it exists for a gate that holds
    /// the two forms to the same bits and for a measurement of each.
    AddRmsQuantE4m3Block,
    /// The cluster form of [`Fused::AddRmsQuantE4m3`] (a row over a cluster of five blocks, Hopper): what the op runs at the few rows of
    /// a decode step ([`ADD_RMS_QUANT_E4M3_CLUSTER_MAX_ROWS`]). Same params and bindings.
    AddRmsQuantE4m3Cluster,
    /// `quant_epilogue`: an elementwise producer (`mode` 0 plain, 1 `silu(a) *
    /// b`, 2 `a * sigmoid(b)`) + per-row int8 scale + pack. Params `[k, rows,
    /// mode, 0]`; bindings `a, b` read, `y, xq, sx` written.
    QuantEpilogue,
    /// `gdn_decode`: `rows` consecutive Gated DeltaNet decode steps (conv, SiLU,
    /// L2 norm, gates, delta-rule state update, gated RMSNorm) of ONE sequence
    /// with 128-wide key and value heads and a 4-tap conv, taken in order in one
    /// launch. Params `[nkh, nvh, group, l2_eps, rms_eps, q_scale, rows, 0]`
    /// (floats as bits); `mixed`, `bproj`, `aproj`, `z` and `gated` carry one
    /// row per step. Bindings `mixed,
    /// conv_w, hist (RW), bproj, aproj, a_log, dt_bias, state (RW), z, norm_w`
    /// read, `gated` written. The head and conv shapes are the CALLER's to
    /// check - the params cannot say them.
    GdnDecode,
    /// `gdn_decode_pool`: [`Fused::GdnDecode`] for a BATCH of sequences whose
    /// recurrent state and conv window are rows of two pools: block (key head,
    /// batch row) runs the single-sequence body for one step on that row's
    /// inputs and pool row `rows[bi]`, updating the pools in place - no state is
    /// staged in or out. Params `[nkh, nvh, group, l2_eps, rms_eps, q_scale, b,
    /// 0]` (index 6 is the batch, not a step count); bindings as
    /// [`Fused::GdnDecode`] (`mixed`, `bproj`, `aproj`, `z`, `gated` carry a row
    /// per sequence; `hist` and `state` are the pools) plus `rows` read, last.
    GdnDecodePool,
    /// `gdn_decode_pool_bf16`: [`Fused::GdnDecodePool`] over pools that store the state and the conv window as bf16
    /// (`unsigned short` elements: widened on load, rounded to nearest even on store); the same params and bindings.
    GdnDecodePoolBf16,
    /// `gdn_conv_pool` and `gdn_conv_pool_bf16`: the first half of the split pooled decode - the causal conv + SiLU of every
    /// channel of the batch's sequences, windows slid in place in the pool rows, the activated channels written to a scratch
    /// `conv_out` (`[b, conv_dim]`). Params `[nkh, nvh, b, mixed_stride]` (`mixed_stride`: the row stride of a fused qkv|z product `mixed` is a view of, 0 for a `[b, conv_dim]` array); bindings `mixed`, `conv_w` read, `hist` (RW), `conv_out` written, `rows` read.
    GdnConvPool,
    GdnConvPoolBf16,
    /// `gdn_recur_pool` and `gdn_recur_pool_bf16`: the second half - per (sequence, value head) the L2 norms, gates, recurrence and
    /// gated norm on the sequence's pool row of `state`. Params as [`Fused::GdnDecodePool`]; bindings `conv_out`, `bproj`, `aproj`,
    /// `a_log`, `dt_bias` read, `state` (RW), `z`, `norm_w` read, `gated` written, `rows` read. Bit-identical to the pair
    /// [`Fused::GdnDecodePool`] replaces, with a block per value head and the conv outside, so many more blocks run at once.
    GdnRecurPool,
    GdnRecurPoolBf16,
    /// `gdn_recur_pool_reg`: [`Fused::GdnRecurPool`] over an f32 pool for a device below compute 8.0 (no `cp.async`, at most 48 KB of
    /// shared memory a block): each thread holds its state column in registers. Bit-identical to the fused body; params as
    /// [`Fused::GdnDecodePool`] with index 7 the gated norm's gate (0 SiLU, 1 sigmoid, as [`Fused::GdnDecode`]'s); the same bindings.
    GdnRecurPoolReg,
    /// `gdn_recur_pool_stream`: [`Fused::GdnRecurPool`] over an f32 pool built for the memory roof - the state tile arrives by one bulk
    /// copy before anything the conv kernel wrote is read, a thread owns two adjacent columns over half the rows, one bulk store returns
    /// the tile; agrees with the exact body to f32 reassociation. The same bindings; params as [`Fused::GdnDecodePool`], whose index 7
    /// is the row stride of the fused qkv|z product `z` is a view of (read after the `conv_dim` qkv columns of each row).
    GdnRecurPoolStream,
    /// `gdn_decode_pool_wide` and `gdn_decode_pool_wide_bf16`: [`Fused::GdnDecodePool`] built for occupancy (a lane pair per state
    /// column, 64 registers a thread), agreeing with the exact body to f32 reassociation rather than bit for bit; at most two
    /// value heads per key head. The same params and bindings.
    GdnDecodePoolWide,
    GdnDecodePoolWideBf16,
    /// `gdn_decode_pool_stream_bf16`: [`Fused::GdnDecodePool`] over bf16 pools built for the memory roof (a thread owns two
    /// state columns and streams all 128 rows through registers); agrees with the exact body to f32 reassociation and bf16
    /// storage rounding. At most three value heads per key head. The same params and bindings.
    GdnDecodePoolStreamBf16,
    /// `gdn_verify_pool`: [`Fused::GdnDecodePool`] for a speculative verify - each
    /// sequence of the batch takes `counts[bi]` (1..=8) consecutive steps, its
    /// inputs and outputs the rows `offs[bi] ..` of packed token arrays, and the
    /// state and conv window after every row but the last are written to
    /// `snap_state` / `snap_hist` row `offs[bi] + r`. Params as
    /// [`Fused::GdnDecodePool`] (index 6 is the number of sequences); bindings
    /// those of [`Fused::GdnDecodePool`] (through `rows`) plus `counts`, `offs`
    /// read and `snap_state`, `snap_hist` written. The caller guarantees every
    /// count is in 1..=8.
    GdnVerifyPool,
    /// `gdn_verify_pool_stream_bf16`: [`Fused::GdnVerifyPool`] over bf16 pools - the body of [`Fused::GdnDecodePoolStreamBf16`] run
    /// over a sequence's `counts[bi]` rows, each bit-identical to the plain streaming decode step it stands for (the state tile and
    /// the conv window rounded to bf16 after every row). The snapshots stay f32 (the widening of the bf16 values). The same params
    /// and bindings as [`Fused::GdnVerifyPool`], with `hist` and `state` bf16 pools.
    GdnVerifyPoolStreamBf16,
    /// `gdn_conv_verify_pool` and `gdn_recur_verify_pool`: [`Fused::GdnVerifyPool`] as the split form of the plain decode (a conv kernel per
    /// channel, a recurrence block per value head holding the state tile in shared memory), bit-identical to it and without the
    /// register spills the fused body's 384-thread block cannot avoid. The conv takes params `[nkh, nvh, b, mixed_stride]` and the bindings `mixed`, `conv_w`
    /// read, `hist` (RW), `conv_out` written, `rows`, `counts`, `offs` read, `snap_hist` written; the recurrence takes
    /// [`Fused::GdnDecodePool`]'s params and the bindings of [`Fused::GdnRecurPool`] then `counts`, `offs` read and `snap_state` written.
    GdnConvVerifyPool,
    GdnRecurVerifyPool,
    /// `gdn_recur_verify_pool_stream`: [`Fused::GdnRecurVerifyPool`] with the body of [`Fused::GdnRecurPoolStream`] run over a
    /// sequence's `counts[bi]` rows, each bit-identical to the plain streaming step it stands for. The same bindings as
    /// [`Fused::GdnRecurVerifyPool`]; params as [`Fused::GdnRecurPoolStream`]. The conv is [`Fused::GdnConvVerifyPool`], whose
    /// params gain the same fourth element as [`Fused::GdnConvPool`]'s.
    GdnRecurVerifyPoolStream,
    /// `gdn_commit_pool`: for each sequence with a selected snapshot row, copy
    /// that row of `snap_state` / `snap_hist` over its pool row. Params
    /// `[b, state_len, hist_len, 0]`; bindings `pool_state`, `pool_hist` (RW),
    /// `snap_state`, `snap_hist`, `rows`, `sel` read; `sel` of `u32::MAX` skips
    /// a sequence.
    GdnCommitPool,
    /// `gdn_commit_pool_bf16`: [`Fused::GdnCommitPool`] over bf16 pools - the pool buffers hold bf16 elements, the snapshots stay f32
    /// (the widening of bf16 values, narrowed back exactly). The same params and bindings.
    GdnCommitPoolBf16,
    /// `gqa_decode_prep`: for each of `rows` tokens of a gated-attention layer,
    /// the `[value|gate]` split, the per-head QK RMSNorm, the partial rotary
    /// rotation and the K/V append into the paged pools. Params `[nh, nkv,
    /// head_dim, half, eps (f32 bits), block_size, rows, 0]`; bindings `q_full,
    /// k, v, q_norm, k_norm, cos, sin, blocks, offsets` read (all but the two
    /// norm gains carry one row per token), `q_out, q_gate, pool_k, pool_v`
    /// written.
    GqaDecodePrep,
    /// `gqa_decode_prep_i8`: [`Fused::GqaDecodePrep`] for an int8 KV tier - the K and V of each key head are appended as clipped int8 words with a
    /// scale per (pool row, kv head), as `paged_kv_append_i8_clipped_batched` does. Params as [`Fused::GqaDecodePrep`] (`head_dim` a multiple of
    /// four); bindings `q_full, k, v, q_norm, k_norm, cos, sin, blocks, offsets` read, `q_out, q_gate` written, `clip_k, clip_v` read,
    /// `pool_k, pool_v` (int8 words) and `scales_k, scales_v` written.
    GqaDecodePrepI8,
    /// `moe_nvfp4_gateup_silu`: the gate and up projections of an NVFP4 expert bank for the same slots, and `silu(gate) * up`,
    /// in one launch. Params `[slots, k, n, xdiv]`; bindings `x, ids, wg, sg, gg, wu, su, gu` read, `h` written.
    MoeNvfp4GateUp,
    /// `moe_nvfp4_grouped_mma`: `moe_nvfp4_grouped`'s product on the bf16 tensor cores, the codes decoded in registers into the weight
    /// fragments and the activations read as bf16 (rounded, the operand rounding of a tensor-core tier). Params `[tiles, k, n, xdiv,
    /// ne]` (`k` a whole number of 128-weight groups); bindings `xb` (the activation rows rounded to bf16, `[rows, k]`), `tab`, `perm`,
    /// `w`, `s`, `gl` read, `out` (`[slots, n]` f32) written.
    MoeNvfp4GroupedMma,
    /// `moe_mxfp8_grouped_mma`: [`Fused::MoeNvfp4GroupedMma`] for an MXFP8 bank (E4M3 elements, an E8M0 scale per 32, no per-expert
    /// scale): the same params; bindings `xb, tab, perm, w, s` read, `out` written.
    MoeMxfp8GroupedMma,
    /// `matmul_nvfp4_mma8`, `..16`, `..32`, `..64`: an NVFP4 weight multiplied against up to 8, 16, 32 or 64 activation rows on the bf16
    /// tensor cores, the codes decoded in registers into the operand fragments (no bf16 copy of the weight). One build per
    /// activation-tile count, since the accumulators of a lane grow with it. Params `[m, k, count, first, pad, global_bits, pad,
    /// pad]` (`k` a whole number of 128-weight groups); bindings `xb` (the activations rounded to bf16, `[m, k]`), `w`, `s`
    /// read, `y` (`[m, count]` f32) written.
    MatmulNvfp4Mma8,
    /// [`Fused::MatmulNvfp4Mma8`] for up to 16 activation rows.
    MatmulNvfp4Mma16,
    /// [`Fused::MatmulNvfp4Mma8`] for up to 32 activation rows.
    MatmulNvfp4Mma32,
    /// [`Fused::MatmulNvfp4Mma8`] for up to 64 activation rows.
    MatmulNvfp4Mma64,
    /// `matmul_nvfp4_wgmma`: an NVFP4 weight against E4M3 activations on the Hopper warpgroup tensor cores, the weight tile decoded to E4M3 in shared
    /// memory. Params `[m, k, n, global_bits]` (`k` a multiple of 256, `n` even); bindings `xq` (E4M3 words `[m, k/4]`), `w`, `s` read, `sx` (f32
    /// `[m]`, one scale a row) read, `y` (`[m, n]` f32) written.
    MatmulNvfp4Wgmma,
    /// `matmul_nvfp4_mmae8`, `..16`, `..32`: an NVFP4 weight multiplied against up to 8, 16 or 32 E4M3 activation rows (one scale a row) on the FP8
    /// `mma.sync` tensor cores, the codes decoded in registers (no copy of the weight). Params and bindings as [`Fused::MatmulNvfp4Wgmma`]
    /// (`k` a whole number of 128-weight groups).
    MatmulNvfp4MmaE8,
    /// [`Fused::MatmulNvfp4MmaE8`] for up to 16 activation rows.
    MatmulNvfp4MmaE16,
    /// [`Fused::MatmulNvfp4MmaE8`] for up to 32 activation rows.
    MatmulNvfp4MmaE32,
    /// `matmul_i8_gemv_multi`: up to four int8 matrices that read ONE packed
    /// activation, multiplied in a single launch - each output bit-identical to
    /// the single `matmul_i8_gemv` on that matrix. Params `[m, kg, n0, n1, n2,
    /// n3]` (`n_i == 0` leaves set `i` unused); bindings `xq`, `sx`, then for
    /// each set its `wq`, `sw` (read) and `out` (written).
    I8GemvMulti,
    /// `matmul_q4_gemv_multi`: [`Fused::I8GemvMulti`] for q4 (W4A8) weights - up
    /// to four q4 matrices that read ONE packed int8 activation, in one launch,
    /// each output bit-identical to the single `matmul_q4_gemv`. Params `[m, k,
    /// n0, n1, n2, n3]` with the RAW `k` (the q4 GEMV's own contract); bindings
    /// as [`Fused::I8GemvMulti`].
    Q4GemvMulti,
    /// `matmul_bf16_gemv_multi`: up to four dense bf16 matrices that read ONE f32 activation (up to eight rows), multiplied
    /// in a single launch - each output bit-identical to the single `matmul_bf16_gemv` on that matrix. Params `[m, k, n0,
    /// n1, n2, n3]` (`n_i == 0` leaves set `i` unused); bindings `x`, then for each set its `w` (read) and `y` (written).
    Bf16GemvMulti,
    /// `matmul_bf16_gemv_splitk`: [`Fused::Bf16GemvMulti`]'s matrices for 2 to 16 rows (`m`), each `n_i` a multiple of 16 and `k` a
    /// multiple of 32 up to 8192, on Hopper: 16 weight rows a cluster of 8 blocks that split K, tensor-core products of the
    /// activations rounded to bf16 (what `cast_f32_bf16` makes of them) with f32 accumulation, no cast launch and no reduction
    /// launch. Params and bindings as [`Fused::Bf16GemvMulti`].
    Bf16GemvSplitK,
    /// `conv2d_dw_partial`: the dense conv weight gradient over `S` slices of
    /// `chunk` output positions each. Params: the conv uniform `[N, Cin, H, W,
    /// Cout, K, stride, pad, Ho, Wo]` then `[S, chunk]`; bindings `dy`, `x`
    /// read, `out` written. With `S == 1` `out` IS `dw` and is accumulated
    /// into, exactly like `conv2d_dw`; with `S > 1` it is an `[S, Cout,
    /// Cin*K*K]` scratch [`Fused::Conv2dDwReduce`] folds into `dw`.
    /// [`conv2d_dw_split`] picks `S` and `chunk`.
    Conv2dDwPartial,
    /// `conv2d_dw_reduce`: `dw[i] += part[0][i] + .. + part[S-1][i]`, the
    /// slices added in ascending order so the result does not depend on how
    /// the partial kernel's blocks were scheduled. Params `[total, S]`;
    /// bindings `part` read, `dw` read-written.
    Conv2dDwReduce,
    /// `conv2d_fwd_splitk`: the dense conv forward over `S` runs of whole 16-deep slices of its reduction, each run's
    /// partial sums written to its own plane of an `[S, N, Cout, Ho, Wo]` scratch. Params: the conv uniform `[N, Cin, H,
    /// W, Cout, K, stride, pad, Ho, Wo]` then `[S]`, with `S` the count [`conv2d_fwd_split`] derives from the run
    /// length (no run empty); bindings `x`, `w` read, `part` written. [`Fused::Conv2dActReduce`] finishes it.
    Conv2dFwdSplitK,
    /// `conv2d_act_reduce`: `y = act(sum(part[0..S]) * sb[2co] + sb[2co + 1])`, the planes added in ascending run order
    /// so the result does not depend on how the partial kernel's blocks were scheduled. Params `[total, Cout, Ho*Wo, S,
    /// act]` with `total = N * Cout * Ho * Wo` and `act` as `conv_act` takes it; bindings `part`, `sb` read, `y` written.
    Conv2dActReduce,
    /// `conv2d_i8_quant`: an fp32 NCHW activation packed into channels-last int8 words, `[N * H * W, C / 4]`, with one
    /// symmetric scale (`q = clamp(rint(x * inv_scale), -127, 127)`). Params `[N, C, H * W, inv_scale]` with the scale's
    /// reciprocal as f32 bits; bindings `x` read, `xq` written. The input of [`Fused::ConvI8Fwd`].
    ConvI8Quant,
    /// `conv2d_i8_fwd`: the dense conv forward over int8 operands with the dequantising BatchNorm-eval affine and the
    /// activation in the epilogue, `y = act(f32(sum xq * wq) * esb[2co] + esb[2co + 1])`. Params as `conv_act`'s eleven
    /// words, Cin a multiple of 16; bindings `xq` (channels-last words), `wq` (`[Cout, K * K * Cin / 4]` words, tap
    /// major) and `esb` read, `y` (NCHW f32) written.
    ConvI8Fwd,
    /// `conv2d_i8_fwd_splitk`: [`Fused::ConvI8Fwd`] over `S` runs of whole 16-word chunks of the reduction, each run's
    /// exact int32 sums written to its own plane of an `[S, N, Cout, Ho, Wo]` scratch. Params: the conv uniform then
    /// `[S]` ([`conv_i8_split`] derives it, no run empty); bindings `xq`, `wq` read, `part` written. [`Fused::ConvI8Reduce`]
    /// finishes it.
    ConvI8FwdSplitK,
    /// `conv2d_i8_reduce`: `y = act(f32(sum(part[0..S])) * esb[2co] + esb[2co + 1])`. Params `[total, Cout, Ho*Wo, S,
    /// act]` with `total = N * Cout * Ho * Wo`; bindings `part`, `esb` read, `y` written.
    ConvI8Reduce,
    /// `matmul_i8w_dx`: the input gradient of a linear whose frozen weight is
    /// resident as packed int8, `out[m,k] (+)= sum_n dy[m,n] * q[n,k] *
    /// sw[n,k/32]` - the weight dequantised exactly as it is staged, fp32
    /// fused multiply-adds. Params `[m, k, n, accumulate]` (K a multiple of
    /// 32); bindings `dy`, `wq` (`[n, k/4]` u32), `sw` (`[n, k/32]`) read,
    /// `out` read-written.
    I8wDx,
    /// `matmul_f32_fma`: `matmul_reg3`'s contract (params `[m, k, n]`,
    /// bindings `x`, `w` read, `out` written) with one fused multiply-add per
    /// term - for a trainer, whose gate is its host reference, not bits.
    F32Fma,
    /// `matmul_f32_dx_fma`: `matmul_dx_reg`'s contract (params `[m, k, n,
    /// accumulate]`) with fused multiply-adds.
    F32DxFma,
    /// `matmul_f32_dw_fma`: `matmul_dw_reg`'s contract (params `[m, k, n]`,
    /// always accumulating into the `n x k` output) with fused multiply-adds.
    F32DwFma,
    /// `softmax_rows_dx`: the softmax Jacobian `dx = y * (dy - sum(dy * y))`
    /// over `rows` contiguous rows of `k`, one warp per row. Params `[rows,
    /// k]`; bindings `y`, `dy` read, `dx` written. A reordered reduction of
    /// `softmax_k_dx`'s `M = 1` case - for a trainer, not a redirect.
    SoftmaxRowsDx,
    /// `flash_gqa_kmask_f32`: causal grouped-query attention with an additive
    /// per-key mask - `gqa_scores_kmask`, a row softmax and `gqa_apply` in one
    /// launch, at head_dim 128. Params `[bsz, n_heads, n_kv_heads, T,
    /// head_dim, group]` (the chain's own uniform); bindings `q`, `k`,
    /// `kmask`, `v` read, `out` written. Every query row must see a live key
    /// (key 0 live is the padded encoder's case). A reordered reduction of the
    /// chain, gated against an f64 oracle (`tests/flash_gqa_kmask_native.rs`).
    FlashGqaKmask,
}

/// Output positions one block of [`Fused::Conv2dDwPartial`] stages per
/// iteration - its slices are a whole number of these. `BRAIN_CV_DW_BP` in
/// `cu/conv2d_f32.cu`.
const CONV_DW_STAGE: u32 = 32;

/// Positions below which a slice of the weight-gradient reduction is not
/// worth its own block: each slice costs a full `[Cout, Cin*K*K]` plane of
/// scratch written once and read once by the reduction, so a slice must
/// carry enough multiply-adds to pay for that traffic many times over.
const CONV_DW_MIN_SLICE: u32 = 512;

/// Resident blocks per multiprocessor the slice count aims to fill several
/// waves of: the weight-gradient block's shared memory and registers allow
/// two per multiprocessor on any device whose limits are the portable ones.
const CONV_DW_WAVES_BLOCKS_PER_UNIT: u32 = 8;

/// How the dense conv weight gradient of `params` (the ten-word conv uniform)
/// is split over output positions on a device with `compute_units`
/// multiprocessors: `(S, chunk)`. The output alone is often a handful of
/// blocks (a 16-channel 3x3 layer's gradient is 16 x 144), while the reduction
/// runs over every position of the batch, so the positions are split until
/// the grid fills the device several times over - and no further than
/// [`CONV_DW_MIN_SLICE`] positions a slice. `None` for a shape the native
/// kernel does not serve.
pub fn conv2d_dw_split(params: &[u32], compute_units: u32) -> Option<(u32, u32)> {
    if !serves_conv(params) {
        return None;
    }
    let (n, cin, cout, k, ho, wo) = (params[0], params[1], params[4], params[5], params[8], params[9]);
    let positions = n * ho * wo;
    let tiles = cout.div_ceil(conv_rows_tile(cout)) * (cin * k * k).div_ceil(CONV_DW_COLS);
    let target = compute_units.max(1) * CONV_DW_WAVES_BLOCKS_PER_UNIT;
    let max_splits = (positions / CONV_DW_MIN_SLICE).max(1);
    let splits = target.div_ceil(tiles).clamp(1, max_splits);
    let chunk = positions.div_ceil(splits).div_ceil(CONV_DW_STAGE) * CONV_DW_STAGE;
    // Re-derive the count from the rounded slice so no slice is empty.
    Some((positions.div_ceil(chunk), chunk))
}

/// Weight-gradient columns `(ci, kh, kw)` one block of
/// [`Fused::Conv2dDwPartial`] covers: `BRAIN_CV_DW_BN` in `cu/conv2d_f32.cu`.
const CONV_DW_COLS: u32 = 64;

/// State elements one block of [`Fused::GdnCommitPool`] copies:
/// `BRAIN_GDN_COMMIT_TILE` in `cu/gdn_decode.cu`.
const GDN_COMMIT_TILE: u32 = 4096;

/// Threads per block of [`Fused::Conv2dDwReduce`], one weight element each.
const CONV_DW_REDUCE_BLOCK: u32 = 256;

/// Threads per block of [`Fused::Conv2dActReduce`], one output element each (`block_dim` of
/// `conv2d_act_reduce_f32`).
const CONV_ACT_REDUCE_BLOCK: u32 = 256;

/// Reduction depth one block of the conv forward stages per iteration: `BRAIN_CV_BK` in `cu/conv2d_f32.cu`.
const CONV_FWD_SLICE: u32 = 16;

/// Resident blocks per multiprocessor the split forward fills with one wave: the forward block's shared memory and
/// registers allow two. Measured on the YOLOv8n layers (`tests/conv_yolov8n_bench.rs`): the best run count puts
/// `tiles * runs` at about one such wave, a layer that already has a wave of tiles is slower split, and more runs than
/// that only add partial-sum traffic.
const CONV_FWD_SPLIT_BLOCKS_PER_UNIT: u32 = 2;

/// Slices of the reduction below which a run is not worth its own block: each run costs a plane of scratch written once
/// and read once by the reduction, and its prologue and epilogue do not shrink with it.
const CONV_FWD_MIN_RUN_SLICES: u32 = 4;

/// How the dense conv forward of `params` (the ten-word conv uniform) splits its reduction over blocks on a device
/// with `compute_units` multiprocessors: the run count `S`, `None` when one run is the whole reduction (the grid
/// already fills the device, or the reduction is too short to cut) or the shape is not served. The count is
/// re-derived from the rounded run length so no run is empty.
pub fn conv2d_fwd_split(params: &[u32], compute_units: u32) -> Option<u32> {
    if !serves_conv(params) {
        return None;
    }
    let (n, cin, cout, k, ho, wo) = (params[0], params[1], params[4], params[5], params[8], params[9]);
    let tiles = cout.div_ceil(conv_rows_tile(cout)) * (n * ho * wo).div_ceil(CONV_FWD_POSITIONS);
    let slices = (cin * k * k).div_ceil(CONV_FWD_SLICE);
    let target = compute_units.max(1) * CONV_FWD_SPLIT_BLOCKS_PER_UNIT;
    let splits = (target / tiles).min(slices / CONV_FWD_MIN_RUN_SLICES);
    if splits < 2 {
        return None;
    }
    let run = slices.div_ceil(splits);
    Some(slices.div_ceil(run)).filter(|s| *s > 1)
}

/// Threads per block of [`Fused::ConvI8Quant`] and [`Fused::ConvI8Reduce`], one output element each.
const CONV_I8_ELEMENTWISE_BLOCK: u32 = 256;

/// Reduction words one block of the int8 conv stages per chunk: `BRAIN_CI_KW` in `cu/conv2d_i8.cu`.
const CONV_I8_CHUNK_WORDS: u32 = 16;

/// Blocks per multiprocessor the split int8 forward aims one wave at. Measured on the YOLOv8n layers
/// (`tests/conv_yolov8n_bench.rs`, the convolutions' sum over the 56 served layers under a shared card, alternating
/// builds): two blocks per unit beat one, four and eight; each run beyond what hides the launch
/// adds a partial-sum plane the reduction reads.
const CONV_I8_SPLIT_BLOCKS_PER_UNIT: u32 = 2;

/// Chunks of the reduction below which an int8 run is not worth its own block.
const CONV_I8_MIN_RUN_CHUNKS: u32 = 2;

/// Output channels one block of the int8 conv covers: the SAME rule as `brain_ci_bm` in `cu/conv2d_i8.cu`.
fn conv_i8_rows_tile(cout: u32) -> u32 {
    if cout <= 32 { 32 } else { 64 }
}

/// Output positions one block of the int8 conv covers: `BRAIN_CI_BN_WIDE` for the 32-row tile, `BRAIN_CI_BN_NARROW`
/// for the 64-row one.
fn conv_i8_positions_tile(cout: u32) -> u32 {
    if cout <= 32 { 128 } else { 64 }
}

/// Blocks of the int8 conv forward over `params` (the ten conv words), one run.
fn conv_i8_blocks(params: &[u32]) -> u32 {
    let (n, cout, ho, wo) = (params[0], params[4], params[8], params[9]);
    cout.div_ceil(conv_i8_rows_tile(cout)) * (n * ho * wo).div_ceil(conv_i8_positions_tile(cout))
}

/// How the int8 conv forward of `params` (the ten conv words) splits its reduction over blocks on a device with
/// `compute_units` multiprocessors: the run count `S`, `None` when one run is the whole reduction or the shape is not
/// served. The count is re-derived from the rounded run length so no run is empty.
pub fn conv_i8_split(params: &[u32], compute_units: u32) -> Option<u32> {
    if !serves_conv_i8(params) {
        return None;
    }
    let (cin, k) = (params[1], params[5]);
    let chunks = (k * k * cin / 4).div_ceil(CONV_I8_CHUNK_WORDS);
    let target = compute_units.max(1) * CONV_I8_SPLIT_BLOCKS_PER_UNIT;
    let splits = (target / conv_i8_blocks(params)).min(chunks / CONV_I8_MIN_RUN_CHUNKS);
    if splits < 2 {
        return None;
    }
    let run = chunks.div_ceil(splits);
    Some(chunks.div_ceil(run)).filter(|s| *s > 1)
}

/// The ten conv words of a convolution the int8 forward serves: a dense conv whose input channels are a whole number
/// of 16-channel groups (a staged group of four words is then one tap's channels).
fn serves_conv_i8(p: &[u32]) -> bool {
    conv_shape(p).is_some() && p[1].is_multiple_of(16)
}

/// Output positions one block of the conv forward covers: `BRAIN_CV_BN` in `cu/conv2d_f32.cu`.
const CONV_FWD_POSITIONS: u32 = 128;

/// Blocks of one `quant_epilogue` row (`BRAIN_QE_CLUSTER` in its source).
const QUANT_EPILOGUE_CLUSTER: u32 = 4;

/// Blocks of one `add_rms_quant_e4m3` row (`BRAIN_ARE_CLUSTER` in its source): one 1024-element span of a row of at most 5120 each.
const ADD_RMS_QUANT_E4M3_CLUSTER: u32 = 5;

/// The most rows [`Fused::AddRmsQuantE4m3`] runs as clusters: a decode step's. Past it a launch has more clusters than the card
/// holds at once and the five blocks a row cost more than the one block saves.
pub const ADD_RMS_QUANT_E4M3_CLUSTER_MAX_ROWS: u32 = 32;

/// Blocks (K slices) of one 16-row tile of `matmul_bf16_gemv_splitk` (`BRAIN_BS_SPLIT` in its source).
const BF16_GEMV_SPLITK_CLUSTER: u32 = 8;

/// The most activation rows `matmul_bf16_gemv_splitk` serves (one m16 tile of the tensor-core product).
pub const BF16_GEMV_SPLITK_MAX_ROWS: u32 = 16;

/// `add_rms_quant`'s bindings: params, `a`, `b`, `w`, `sum`, `xn`, `xq`, `sx`.
const ADD_RMS_QUANT_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageReadWrite,
    BindKind::StorageReadWrite,
    BindKind::StorageReadWrite,
];

/// `quant_epilogue`'s bindings: params, `a`, `b`, `y`, `xq`, `sx`.
const QUANT_EPILOGUE_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageReadWrite,
    BindKind::StorageReadWrite,
];

/// `gdn_decode`'s bindings: params, `mixed`, `conv_w`, `hist`, `bproj`,
/// `aproj`, `a_log`, `dt_bias`, `state`, `z`, `norm_w`, `gated`.
const GDN_DECODE_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
];

/// `gdn_decode_pool`'s bindings: `gdn_decode`'s, then `rows`.
const GDN_DECODE_POOL_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageRead,
];

/// `gdn_conv_pool`'s bindings: params, `mixed`, `conv_w`, `hist` (RW), `conv_out`, `rows`.
const GDN_CONV_POOL_BINDINGS: &[BindKind] =
    &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite, BindKind::StorageReadWrite, BindKind::StorageRead];

/// `gdn_recur_pool`'s bindings: params, `conv_out`, `bproj`, `aproj`, `a_log`, `dt_bias`, `state` (RW), `z`, `norm_w`, `gated`, `rows`.
const GDN_RECUR_POOL_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageRead,
];

/// `gqa_decode_prep`'s bindings: params, `q_full`, `k`, `v`, `q_norm`,
/// `k_norm`, `cos`, `sin`, `blocks`, `offsets`, `q_out`, `q_gate`, `pool_k`,
/// `pool_v`.
const GQA_DECODE_PREP_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageReadWrite,
    BindKind::StorageReadWrite,
    BindKind::StorageReadWrite,
];

/// `gqa_decode_prep_i8`'s bindings: `gqa_decode_prep`'s through `q_gate`, then `clip_k`, `clip_v` (read), `pool_k`, `pool_v`, `scales_k`,
/// `scales_v` (written).
const GQA_DECODE_PREP_I8_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageReadWrite,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageReadWrite,
    BindKind::StorageReadWrite,
    BindKind::StorageReadWrite,
];

/// `matmul_i8_gemv_multi`'s bindings: params, `xq`, `sx`, then `wq`, `sw`, `out`
/// for each of four sets.
/// `matmul_bf16_gemv_multi`'s bindings: params, `x`, then `w` and `y` of each of four sets.
const BF16_GEMV_MULTI_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
];

const I8_GEMV_MULTI_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
];

/// `gdn_conv_verify_pool`'s bindings.
const GDN_CONV_VERIFY_POOL_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageReadWrite,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
];

/// `gdn_recur_verify_pool`'s bindings.
const GDN_RECUR_VERIFY_POOL_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
];

/// `gdn_verify_pool`'s bindings: `gdn_decode_pool`'s, then `counts`, `offs`,
/// `snap_state`, `snap_hist`.
const GDN_VERIFY_POOL_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageReadWrite,
];

/// `gdn_commit_pool`'s bindings: params, `pool_state`, `pool_hist`,
/// `snap_state`, `snap_hist`, `rows`, `sel`.
const GDN_COMMIT_POOL_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageReadWrite,
    BindKind::StorageReadWrite,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
];

/// `matmul_i8w_dx`'s bindings: params, `dy`, `wq`, `sw`, `out`.
const I8W_DX_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite];

/// `flash_gqa_kmask_f32`'s bindings: params, `q`, `k`, `kmask`, `v`, `out`.
const FLASH_GQA_KMASK_BINDINGS: &[BindKind] =
    &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite];

/// `conv2d_dw_partial`'s bindings: params, `dy`, `x`, `out`.
const CONV2D_DW_PARTIAL_BINDINGS: &[BindKind] = CONV2D_BINDINGS;

/// `conv2d_dw_reduce`'s bindings: params, `part`, `dw`.
const CONV2D_DW_REDUCE_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageReadWrite];

/// `conv2d_fwd_splitk`'s bindings: params, `x`, `w`, `part`.
const CONV2D_FWD_SPLITK_BINDINGS: &[BindKind] = CONV2D_BINDINGS;

/// `conv2d_i8_quant`'s bindings: params, `x`, `xq`.
const CONV2D_I8_QUANT_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageReadWrite];

/// `conv2d_act_reduce`'s bindings: params, `part`, `sb`, `y`.
const CONV2D_ACT_REDUCE_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite];

/// One Gated DeltaNet decode step of `b` sequences as the portable dispatches `model::gdn_mixer::gdn_mixer_decode_state_fwd`
/// issues, at the head shape the fused decode kernels serve (128-wide key and value heads, a 4-tap conv): what each of
/// them is priced as. Epsilons and the query scale are f32 bits, as in the kernels' params.
struct GdnDecodeChain {
    nkh: u32,
    nvh: u32,
    b: u32,
    l2_eps: u32,
    rms_eps: u32,
    q_scale: u32,
    /// The gated norm's gate kernel over z: `silu`, or `sigmoid` where the launch's params ask for it.
    gate: &'static str,
}

impl GdnDecodeChain {
    /// The head width the fused decode kernels serve, for keys and values alike.
    const HEAD: u32 = 128;
    /// Their conv taps.
    const TAPS: u32 = 4;

    /// From a pooled launch's params `[nkh, nvh, group, l2_eps, rms_eps, q_scale, b, ..]`.
    fn pooled(params: &[u32]) -> Option<GdnDecodeChain> {
        Some(GdnDecodeChain { nkh: *params.first()?, nvh: *params.get(1)?, l2_eps: *params.get(3)?, rms_eps: *params.get(4)?, q_scale: *params.get(5)?, b: *params.get(6)?, gate: "silu" })
    }

    fn dims(&self) -> (u32, u32, u32) {
        let (key_dim, value_dim) = (self.nkh * Self::HEAD, self.nvh * Self::HEAD);
        (key_dim, value_dim, 2 * key_dim + value_dim)
    }

    fn d(kernel: &'static str, params: Vec<u32>, threads: u32) -> backend_api::PortableDispatch {
        backend_api::PortableDispatch { kernel: kernel.into(), params, threads }
    }

    /// The streaming causal conv and its SiLU.
    fn conv(&self) -> Vec<backend_api::PortableDispatch> {
        let (b, conv_dim) = (self.b, self.dims().2);
        vec![Self::d("causal_conv1d_step", vec![b, conv_dim, Self::TAPS], b * conv_dim), Self::d("silu", vec![b * conv_dim], b * conv_dim)]
    }

    /// Everything after the conv: the q/k/v split, the L2 norms, the gates, the key-head expansion, the delta-rule update
    /// (`model::gdn::gdn_recurrent_step`) and the gated RMSNorm.
    fn recurrence(&self) -> Vec<backend_api::PortableDispatch> {
        let (b, nkh, nvh, hd) = (self.b, self.nkh, self.nvh, Self::HEAD);
        let (key_dim, value_dim, conv_dim) = self.dims();
        let group = nvh / nkh.max(1);
        let bh = b * nvh;
        let split = |width: u32, off: u32| Self::d("concat_split", vec![b, conv_dim, width, off, 1, 1], b * width);
        let l2 = || Self::d("l2norm_scale", vec![b * nkh, hd, self.l2_eps], b * key_dim);
        let expand = || Self::d("kv_expand", vec![b, nvh, group, hd, nvh / group.max(1) * hd, nvh * hd, 0], b * nvh * hd);
        let bmm = |kernel: &'static str, m: u32, k: u32, alpha: u32| Self::d(kernel, vec![bh, m, k, hd, 0, 0, alpha, 0, 0, 0], bh * m * hd);
        let n = b * value_dim;
        vec![
            split(key_dim, 0),
            split(key_dim, key_dim),
            split(value_dim, 2 * key_dim),
            l2(),
            l2(),
            Self::d("sigmoid", vec![bh], bh),
            Self::d("gdn_decay_gate", vec![b, nvh], bh),
            expand(),
            expand(),
            Self::d("gdn_state_decay", vec![bh, hd, hd, 1, 0], bh * hd * hd),
            bmm("bmm", 1, hd, crate::f(1.0)),
            Self::d("sub", vec![bh * hd, 0, 0], bh * hd),
            Self::d("scale_row", vec![bh * hd, hd], bh * hd),
            bmm("bmm_acc", hd, 1, crate::f(1.0)),
            bmm("bmm", 1, hd, self.q_scale),
            Self::d("rmsnorm", vec![hd, bh, self.rms_eps], bh),
            Self::d(self.gate, vec![n], n),
            Self::d("mul", vec![n], n),
        ]
    }

    /// `work` between the staging of the batch's pool rows in and out.
    fn staged(&self, work: Vec<backend_api::PortableDispatch>) -> Vec<backend_api::PortableDispatch> {
        let (state_len, hist_len) = (self.nvh * Self::HEAD * Self::HEAD, self.dims().2 * (Self::TAPS - 1));
        let stage = |kernel: &'static str| Self::d(kernel, vec![self.b, state_len, hist_len], self.b * (state_len + hist_len));
        std::iter::once(stage("pool_rows_gather2")).chain(work).chain([stage("pool_rows_scatter2")]).collect()
    }
}

impl Fused {
    /// The `kernels_cuda` registry entry's name.
    pub fn registry_name(self) -> &'static str {
        match self {
            Fused::AddRmsQuant => "add_rms_quant",
            Fused::AddRmsQuantE4m3 | Fused::AddRmsQuantE4m3Block => "add_rms_quant_e4m3",
            Fused::AddRmsQuantE4m3Cluster => "add_rms_quant_e4m3_cluster",
            Fused::QuantEpilogue => "quant_epilogue",
            Fused::GdnDecode => "gdn_decode",
            Fused::GdnDecodePool => "gdn_decode_pool",
            Fused::GdnDecodePoolBf16 => "gdn_decode_pool_bf16",
            Fused::GdnConvPool => "gdn_conv_pool",
            Fused::GdnConvPoolBf16 => "gdn_conv_pool_bf16",
            Fused::GdnRecurPool => "gdn_recur_pool",
            Fused::GdnRecurPoolBf16 => "gdn_recur_pool_bf16",
            Fused::GdnRecurPoolReg => "gdn_recur_pool_reg",
            Fused::GdnDecodePoolStreamBf16 => "gdn_decode_pool_stream_bf16",
            Fused::GdnDecodePoolWide => "gdn_decode_pool_wide",
            Fused::GdnDecodePoolWideBf16 => "gdn_decode_pool_wide_bf16",
            Fused::GdnVerifyPool => "gdn_verify_pool",
            Fused::GdnVerifyPoolStreamBf16 => "gdn_verify_pool_stream_bf16",
            Fused::GdnConvVerifyPool => "gdn_conv_verify_pool",
            Fused::GdnRecurVerifyPool => "gdn_recur_verify_pool",
            Fused::GdnRecurPoolStream => "gdn_recur_pool_stream",
            Fused::GdnRecurVerifyPoolStream => "gdn_recur_verify_pool_stream",
            Fused::GdnCommitPool => "gdn_commit_pool",
            Fused::GdnCommitPoolBf16 => "gdn_commit_pool_bf16",
            Fused::GqaDecodePrep => "gqa_decode_prep",
            Fused::GqaDecodePrepI8 => "gqa_decode_prep_i8",
            Fused::MoeNvfp4GateUp => "moe_nvfp4_gateup_silu",
            Fused::MoeNvfp4GroupedMma => "moe_nvfp4_grouped_mma",
            Fused::MoeMxfp8GroupedMma => "moe_mxfp8_grouped_mma",
            Fused::MatmulNvfp4Mma8 => "matmul_nvfp4_mma8",
            Fused::MatmulNvfp4Mma16 => "matmul_nvfp4_mma16",
            Fused::MatmulNvfp4Mma32 => "matmul_nvfp4_mma32",
            Fused::MatmulNvfp4Mma64 => "matmul_nvfp4_mma64",
            Fused::MatmulNvfp4Wgmma => "matmul_nvfp4_wgmma",
            Fused::MatmulNvfp4MmaE8 => "matmul_nvfp4_mmae8",
            Fused::MatmulNvfp4MmaE16 => "matmul_nvfp4_mmae16",
            Fused::MatmulNvfp4MmaE32 => "matmul_nvfp4_mmae32",
            Fused::I8GemvMulti => "matmul_i8_gemv_multi",
            Fused::Q4GemvMulti => "matmul_q4_gemv_multi",
            Fused::Bf16GemvMulti => "matmul_bf16_gemv_multi",
            Fused::Bf16GemvSplitK => "matmul_bf16_gemv_splitk",
            Fused::Conv2dDwPartial => "conv2d_dw_partial_f32",
            Fused::Conv2dDwReduce => "conv2d_dw_reduce_f32",
            Fused::Conv2dFwdSplitK => "conv2d_fwd_splitk_f32",
            Fused::Conv2dActReduce => "conv2d_act_reduce_f32",
            Fused::ConvI8Quant => "conv2d_i8_quant",
            Fused::ConvI8Fwd => "conv2d_i8_fwd",
            Fused::ConvI8FwdSplitK => "conv2d_i8_fwd_splitk",
            Fused::ConvI8Reduce => "conv2d_i8_reduce",
            Fused::I8wDx => "matmul_i8w_dx",
            Fused::F32Fma => "matmul_f32_fma",
            Fused::F32DxFma => "matmul_f32_dx_fma",
            Fused::F32DwFma => "matmul_f32_dw_fma",
            Fused::SoftmaxRowsDx => "softmax_rows_dx",
            Fused::FlashGqaKmask => "flash_gqa_kmask_f32",
        }
    }

    fn bindings(self) -> &'static [BindKind] {
        match self {
            Fused::AddRmsQuant | Fused::AddRmsQuantE4m3 | Fused::AddRmsQuantE4m3Block | Fused::AddRmsQuantE4m3Cluster => ADD_RMS_QUANT_BINDINGS,
            Fused::QuantEpilogue => QUANT_EPILOGUE_BINDINGS,
            Fused::GdnDecode => GDN_DECODE_BINDINGS,
            Fused::GdnDecodePool | Fused::GdnDecodePoolBf16 | Fused::GdnDecodePoolWide | Fused::GdnDecodePoolWideBf16 | Fused::GdnDecodePoolStreamBf16 => GDN_DECODE_POOL_BINDINGS,
            Fused::GdnConvPool | Fused::GdnConvPoolBf16 => GDN_CONV_POOL_BINDINGS,
            Fused::GdnRecurPool | Fused::GdnRecurPoolBf16 | Fused::GdnRecurPoolStream | Fused::GdnRecurPoolReg => GDN_RECUR_POOL_BINDINGS,
            Fused::GdnVerifyPool | Fused::GdnVerifyPoolStreamBf16 => GDN_VERIFY_POOL_BINDINGS,
            Fused::GdnConvVerifyPool => GDN_CONV_VERIFY_POOL_BINDINGS,
            Fused::GdnRecurVerifyPool | Fused::GdnRecurVerifyPoolStream => GDN_RECUR_VERIFY_POOL_BINDINGS,
            Fused::GdnCommitPool | Fused::GdnCommitPoolBf16 => GDN_COMMIT_POOL_BINDINGS,
            Fused::GqaDecodePrep => GQA_DECODE_PREP_BINDINGS,
            Fused::GqaDecodePrepI8 => GQA_DECODE_PREP_I8_BINDINGS,
            Fused::MoeNvfp4GateUp => MOE_NVFP4_GATEUP_BINDINGS,
            Fused::MoeNvfp4GroupedMma => MOE_NVFP4_GROUPED_BINDINGS,
            Fused::MoeMxfp8GroupedMma => MOE_MXFP8_GROUPED_MMA_BINDINGS,
            Fused::MatmulNvfp4Mma8 | Fused::MatmulNvfp4Mma16 | Fused::MatmulNvfp4Mma32 | Fused::MatmulNvfp4Mma64 => NVFP4_MMA_BINDINGS,
            Fused::MatmulNvfp4Wgmma | Fused::MatmulNvfp4MmaE8 | Fused::MatmulNvfp4MmaE16 | Fused::MatmulNvfp4MmaE32 => NVFP4_WGMMA_BINDINGS,
            Fused::I8GemvMulti | Fused::Q4GemvMulti => I8_GEMV_MULTI_BINDINGS,
            Fused::Bf16GemvMulti | Fused::Bf16GemvSplitK => BF16_GEMV_MULTI_BINDINGS,
            Fused::Conv2dDwPartial => CONV2D_DW_PARTIAL_BINDINGS,
            Fused::Conv2dDwReduce => CONV2D_DW_REDUCE_BINDINGS,
            Fused::Conv2dFwdSplitK => CONV2D_FWD_SPLITK_BINDINGS,
            Fused::Conv2dActReduce => CONV2D_ACT_REDUCE_BINDINGS,
            Fused::ConvI8Quant => CONV2D_I8_QUANT_BINDINGS,
            Fused::ConvI8Fwd => CONV_BIAS_BINDINGS,
            Fused::ConvI8FwdSplitK => CONV2D_BINDINGS,
            Fused::ConvI8Reduce => CONV2D_ACT_REDUCE_BINDINGS,
            Fused::I8wDx => I8W_DX_BINDINGS,
            Fused::F32Fma | Fused::F32DxFma | Fused::F32DwFma | Fused::SoftmaxRowsDx => F32_GEMM_BINDINGS,
            Fused::FlashGqaKmask => FLASH_GQA_KMASK_BINDINGS,
        }
    }

    /// The portable chain a launch with `params` replaces, as the dispatches it is priced as (`gpu_core::cost`), for a
    /// kernel whose chain its params fix: the WGSL kernels every caller's fallback dispatches at the same uniforms.
    /// `None` for a kernel whose chain depends on what only its caller knows (a product's weight tier, a model's
    /// layout), which that caller prices ([`backend_api::Step::priced_as`]). A cast or quantisation the portable path
    /// does not run (bf16 or E4M3 rows a float-reading product takes as they are) is not in the chain.
    pub fn portable(self, params: &[u32]) -> Option<Vec<backend_api::PortableDispatch>> {
        let d = |kernel: &'static str, params: Vec<u32>, threads: u32| backend_api::PortableDispatch { kernel: kernel.into(), params, threads };
        // The int8 activation packing `model::int8::quant_rows_steps` dispatches: per-group scales, then the pack.
        let pack = |rows: u32, k: u32| [d("max_abs_row", vec![rows, k], rows), d("quant_pack", vec![rows, k], rows * k / 4)];
        match self {
            // flags bit 0: `sum = a + b` first; bit 1: no int8 packing; bit 2: bf16 rows of `xn` (a cast).
            Fused::AddRmsQuant => {
                let [dm, rows, eps, flags] = *params else { return None };
                let mut work = Vec::new();
                if flags & 1 != 0 {
                    work.push(d("add2", vec![rows * dm], rows * dm));
                }
                work.push(d("rmsnorm", vec![dm, rows, eps], rows));
                if flags & 2 == 0 {
                    work.extend(pack(rows, dm));
                }
                Some(work)
            }
            // flags bit 0: the add; the E4M3 rows are what the float-reading FP8 product takes as it is.
            Fused::AddRmsQuantE4m3 | Fused::AddRmsQuantE4m3Block | Fused::AddRmsQuantE4m3Cluster => {
                let [dm, rows, eps, flags] = *params else { return None };
                let add = (flags & 1 != 0).then(|| d("add2", vec![rows * dm], rows * dm));
                Some(add.into_iter().chain([d("rmsnorm", vec![dm, rows, eps], rows)]).collect())
            }
            // mode 0 the activation as it is, 1 `silu(a) * b`, 2 `a * sigmoid(b)`; flags bit 0: no int8 packing.
            Fused::QuantEpilogue => {
                let (k, rows, mode, flags) = (*params.first()?, *params.get(1)?, *params.get(2)?, *params.get(3)?);
                let n = rows * k;
                let mut work = match mode {
                    0 => Vec::new(),
                    1 => vec![d("silu_mul", vec![n], n)],
                    2 => vec![d("sigmoid", vec![n], n), d("mul", vec![n], n)],
                    _ => return None,
                };
                if flags & 1 == 0 {
                    work.extend(pack(rows, k));
                }
                Some(work)
            }
            // `model::gqa_mixer::qkv_prepare_query` on the interleaved query (the per-head split, the QK norms, the partial
            // rotations) and the two KV appends of `model::block::gqa_decode_batched_step_kv`.
            Fused::GqaDecodePrep | Fused::GqaDecodePrepI8 => {
                let [nh, nkv, hd, half, eps, block_size, rows, _] = *params else { return None };
                let (qd, kvd) = (nh * hd, nkv * hd);
                let rope = |heads: u32, stride: u32| d("rope2d_partial", vec![rows, heads, half, stride, 0, rows, crate::f(1.0), hd], rows * heads * half);
                let append = if self == Fused::GqaDecodePrepI8 {
                    d("paged_kv_append_i8_clipped_batched", vec![rows, kvd, block_size, hd], rows * nkv)
                } else {
                    d("paged_kv_append_batched", vec![rows, kvd, block_size], rows * kvd)
                };
                Some(vec![
                    d("concat_split", vec![rows * nh, 2, 1, 0, 1, hd], rows * nh * hd),
                    d("concat_split", vec![rows * nh, 2, 1, 1, 1, hd], rows * nh * hd),
                    d("rmsnorm", vec![hd, rows * nh, eps], rows * nh),
                    d("rmsnorm", vec![hd, rows * nkv, eps], rows * nkv),
                    rope(nh, qd),
                    rope(nkv, kvd),
                    append.clone(),
                    append,
                ])
            }
            // `rows` decode steps of one sequence: the chain of `model::gdn_mixer::gdn_mixer_decode_state_fwd` on its own
            // buffers, once a step, with the gate params index 7 names.
            Fused::GdnDecode => {
                let (nkh, nvh, l2_eps, rms_eps, q_scale, rows) = (*params.first()?, *params.get(1)?, *params.get(3)?, *params.get(4)?, *params.get(5)?, *params.get(6)?);
                let gate = if *params.get(7)? == 0 { "silu" } else { "sigmoid" };
                let step = GdnDecodeChain { nkh, nvh, b: 1, l2_eps, rms_eps, q_scale, gate };
                Some((0..rows).flat_map(|_| step.conv().into_iter().chain(step.recurrence())).collect())
            }
            // One step of each of `b` sequences whose state and window are pool rows: the same chain with the rows
            // staged in (`pool_rows_gather2`) and out (`pool_rows_scatter2`). The split pair is priced as its halves,
            // the staging on the recurrence.
            Fused::GdnDecodePool | Fused::GdnDecodePoolBf16 | Fused::GdnDecodePoolWide | Fused::GdnDecodePoolWideBf16 | Fused::GdnDecodePoolStreamBf16 => {
                let step = GdnDecodeChain::pooled(params)?;
                Some(step.staged(step.conv().into_iter().chain(step.recurrence()).collect()))
            }
            Fused::GdnRecurPool | Fused::GdnRecurPoolBf16 | Fused::GdnRecurPoolStream => {
                let step = GdnDecodeChain::pooled(params)?;
                Some(step.staged(step.recurrence()))
            }
            Fused::GdnRecurPoolReg => {
                let gate = if *params.get(7)? == 0 { "silu" } else { "sigmoid" };
                let step = GdnDecodeChain { gate, ..GdnDecodeChain::pooled(params)? };
                Some(step.staged(step.recurrence()))
            }
            Fused::GdnConvPool | Fused::GdnConvPoolBf16 => {
                let (nkh, nvh, b) = (*params.first()?, *params.get(1)?, *params.get(2)?);
                // Only the conv's shape is read; the norms' epsilons and the scale belong to the recurrence.
                Some(GdnDecodeChain { nkh, nvh, b, l2_eps: 0, rms_eps: 0, q_scale: 0, gate: "silu" }.conv())
            }
            _ => None,
        }
    }

    /// Whether the kernel serves a dispatch with these `params`. A `false`
    /// means "use the WGSL chain", never an error.
    pub fn serves(self, params: &[u32]) -> bool {
        match self {
            // One 64-thread block per row keeps `d / 64` elements per thread in
            // registers: up to 80 of them (5120 wide), and a whole number of
            // 32-element scale groups.
            Fused::AddRmsQuant => matches!(params, [d, rows, _, _] if *rows >= 1 && *d >= 32 && d % 32 == 0 && *d <= 64 * 80),
            Fused::AddRmsQuantE4m3 | Fused::AddRmsQuantE4m3Block | Fused::AddRmsQuantE4m3Cluster => matches!(params, [d, rows, _, _] if *rows >= 1 && *d >= 128 && d % 128 == 0 && *d <= 64 * 80),
            // 1024 threads per row keep `k / 1024` elements each in registers:
            // up to 18 of them, in whole 32-element scale groups.
            // The inputs are rows of `stride` elements and `b` starts `b_offset` into each: both fit in the stride.
            Fused::QuantEpilogue => {
                matches!(params, [k, rows, mode, _, stride, b_offset] if *rows >= 1 && *k >= 32 && k % 32 == 0 && *k <= 1024 * 18 && *mode <= 2 && u64::from(*b_offset) + u64::from(*k) <= u64::from(*stride))
            }
            // A block is one key head's `group` value heads, 128 threads each
            // (3 is what one SM's registers hold at 128 live state words); the gate is SiLU (0) or sigmoid (1).
            Fused::GdnDecode => {
                matches!(params, [nkh, nvh, group, _, _, _, rows, gate] if *nkh >= 1 && (1..=3).contains(group) && *nvh == nkh * group && (1..=8).contains(rows) && *gate <= 1)
            }
            Fused::GdnDecodePoolWide | Fused::GdnDecodePoolWideBf16 => {
                matches!(params, [nkh, nvh, group, _, _, _, b, _] if *nkh >= 1 && (1..=2).contains(group) && *nvh == nkh * group && *b >= 1)
            }
            Fused::GdnDecodePool | Fused::GdnDecodePoolBf16 | Fused::GdnDecodePoolStreamBf16 | Fused::GdnVerifyPool | Fused::GdnVerifyPoolStreamBf16 | Fused::GdnRecurVerifyPool | Fused::GdnRecurVerifyPoolStream | Fused::GdnRecurPool | Fused::GdnRecurPoolBf16 | Fused::GdnRecurPoolStream => {
                matches!(params, [nkh, nvh, group, _, _, _, b, _] if *nkh >= 1 && (1..=3).contains(group) && *nvh == nkh * group && *b >= 1)
            }
            Fused::GdnRecurPoolReg => matches!(params, [nkh, nvh, group, _, _, _, b, gate] if *nkh >= 1 && (1..=3).contains(group) && *nvh == nkh * group && *b >= 1 && *gate <= 1),
            Fused::GdnConvPool | Fused::GdnConvPoolBf16 | Fused::GdnConvVerifyPool => matches!(params, [nkh, nvh, b, _] if *nkh >= 1 && *nvh >= *nkh && nvh % nkh == 0 && *b >= 1),
            Fused::GdnCommitPool | Fused::GdnCommitPoolBf16 => matches!(params, [b, state_len, hist_len, _] if *b >= 1 && *state_len >= 4 && state_len % 4 == 0 && hist_len % 4 == 0 && hist_len <= state_len),
            // A head is one 256-thread block holding up to 512 values; the
            // rotated span `2 * half` has to fit inside it.
            Fused::GqaDecodePrep => {
                matches!(params, [nh, nkv, hd, half, _, _, rows, _] if *nh >= 1 && *nkv >= 1 && nh % nkv == 0 && (2..=512).contains(hd) && *half >= 1 && 2 * half <= *hd && *rows >= 1)
            }
            Fused::GqaDecodePrepI8 => {
                matches!(params, [nh, nkv, hd, half, _, _, rows, _] if *nh >= 1 && *nkv >= 1 && nh % nkv == 0 && (4..=512).contains(hd) && hd % 4 == 0 && *half >= 1 && 2 * half <= *hd && *rows >= 1)
            }
            // The single GEMV's own contract for every matrix: one tile of x
            // rows per weight pass and K a whole number of 32-element groups.
            Fused::I8GemvMulti => {
                let rows = kernels_cuda::get("matmul_i8_gemv").map_or(0, |k| k.tile.0);
                matches!(params, [m, kg, n0, ..] if params.len() == 6 && *m >= 1 && *m <= rows && *kg >= 8 && kg % 8 == 0 && *n0 >= 1)
            }
            Fused::Q4GemvMulti => {
                let rows = self.tile().0;
                matches!(params, [m, k, n0, ..] if params.len() == 6 && *m >= 1 && *m <= rows && *k >= 32 && k % 32 == 0 && *n0 >= 1)
            }
            Fused::Bf16GemvMulti => matches!(params, [m, k, n0, ..] if params.len() == 6 && (1..=8).contains(m) && *k >= 8 && k % 8 == 0 && *n0 >= 1),
            Fused::Bf16GemvSplitK => {
                matches!(params, [m, k, n0, ..] if params.len() == 6 && (1..=BF16_GEMV_SPLITK_MAX_ROWS).contains(m) && *k >= 32 && k % 32 == 0 && *k <= 8192 && *n0 >= 1)
                    && params[2..6].iter().all(|n| n % 16 == 0)
            }
            // The dense conv uniform plus a split whose slices are whole
            // stages and together cover every position, none of them empty.
            Fused::Conv2dDwPartial => {
                params.len() == 12 && conv_shape(params).is_some() && {
                    let (splits, chunk) = (params[10], params[11]);
                    let positions = params[0] * params[8] * params[9];
                    splits >= 1 && chunk >= CONV_DW_STAGE && chunk % CONV_DW_STAGE == 0 && positions.div_ceil(chunk) == splits
                }
            }
            Fused::Conv2dDwReduce => matches!(params, [total, splits] if *total >= 1 && *splits >= 1),
            // The dense conv uniform plus a run count that leaves no run empty.
            Fused::Conv2dFwdSplitK => {
                params.len() == 11 && conv_shape(&params[..10]).is_some() && {
                    let slices = (params[1] * params[5] * params[5]).div_ceil(CONV_FWD_SLICE);
                    let run = slices.div_ceil(params[10].max(1));
                    params[10] >= 2 && slices.div_ceil(run) == params[10]
                }
            }
            Fused::Conv2dActReduce => matches!(params, [total, cout, howo, splits, act] if *total >= 1 && *cout >= 1 && *howo >= 1 && *splits >= 1 && *act <= 3 && total % (cout * howo) == 0),
            Fused::ConvI8Quant => matches!(params, [n, c, hw, _] if *n >= 1 && *c >= 1 && *hw >= 1 && u64::from(*n) * u64::from(*c) * u64::from(*hw) <= u64::from(i32::MAX as u32)),
            Fused::ConvI8Fwd => params.len() == 11 && params[10] <= 3 && serves_conv_i8(&params[..10]),
            // The int8 conv uniform plus a run count that leaves no run empty.
            Fused::ConvI8FwdSplitK => {
                params.len() == 11 && serves_conv_i8(&params[..10]) && {
                    let chunks = (params[1] / 4 * params[5] * params[5]).div_ceil(CONV_I8_CHUNK_WORDS);
                    let run = chunks.div_ceil(params[10].max(1));
                    params[10] >= 2 && chunks.div_ceil(run) == params[10]
                }
            }
            Fused::ConvI8Reduce => matches!(params, [total, cout, howo, splits, act] if *total >= 1 && *cout >= 1 && *howo >= 1 && *splits >= 1 && *act <= 3 && total % (cout * howo) == 0),
            Fused::I8wDx => matches!(params, [m, k, n, _] if *m >= 1 && *n >= 1 && *k >= 32 && k % 32 == 0
                && u64::from(*m) * u64::from(*k) <= u64::from(u32::MAX)),
            Fused::F32Fma => serves_f32_gemm(params),
            Fused::F32DxFma => serves_f32_dx(params),
            Fused::F32DwFma => serves_f32_dw(params),
            Fused::SoftmaxRowsDx => {
                matches!(params, [rows, k] if *rows >= 1 && *k >= 1 && u64::from(*rows) * u64::from(*k) <= u64::from(u32::MAX))
            }
            Fused::MoeNvfp4GateUp => serves_moe_nvfp4_gather(params),
            Fused::MoeNvfp4GroupedMma | Fused::MoeMxfp8GroupedMma => matches!(params, [tiles, k, n, xdiv, ne] if *tiles >= 1 && *n >= 1 && *xdiv >= 1 && *ne >= 1 && *k >= 128 && k % 128 == 0
                && u64::from(*tiles) * u64::from(n.div_ceil(self.tile().1)) <= u64::from(u32::MAX)),
            Fused::MatmulNvfp4Mma8 | Fused::MatmulNvfp4Mma16 | Fused::MatmulNvfp4Mma32 | Fused::MatmulNvfp4Mma64 => {
                matches!(params, [m, k, count, ..] if (1..=self.mma_rows()).contains(m) && *count >= 1 && *k >= 128 && k % 128 == 0)
            }
            Fused::MatmulNvfp4Wgmma => matches!(params, [m, k, n, _] if *m >= 1 && *n >= 2 && n % 2 == 0 && *k >= 256 && k % 256 == 0 && u64::from(*m) * u64::from(*n) <= u64::from(u32::MAX)),
            Fused::MatmulNvfp4MmaE8 | Fused::MatmulNvfp4MmaE16 | Fused::MatmulNvfp4MmaE32 => {
                matches!(params, [m, k, n, _] if (1..=self.mma_rows()).contains(m) && *n >= 1 && *k >= 128 && k % 128 == 0 && u64::from(*m) * u64::from(*n) <= u64::from(u32::MAX))
            }
            Fused::FlashGqaKmask => matches!(params, [bsz, nh, nkv, t, hd, group]
                if *bsz >= 1 && *nkv >= 1 && *t >= 1 && *hd == FLASH_BIDIR_HEAD_DIM && nh % nkv == 0 && *group == nh / nkv && *group >= 1
                    && u64::from(*bsz) * u64::from(*nh) * u64::from(t.div_ceil(FLASH_BIDIR_ROWS)) <= u64::from(u32::MAX)),
        }
    }

    /// Blocks a dispatch with these `params` launches.
    pub(crate) fn blocks(self, params: &[u32]) -> u32 {
        match self {
            Fused::AddRmsQuant | Fused::AddRmsQuantE4m3 | Fused::AddRmsQuantE4m3Block | Fused::AddRmsQuantE4m3Cluster | Fused::QuantEpilogue => params[1],
            Fused::GdnDecode => params[0],
            Fused::GdnDecodePool | Fused::GdnDecodePoolBf16 | Fused::GdnDecodePoolWide | Fused::GdnDecodePoolWideBf16 | Fused::GdnDecodePoolStreamBf16 | Fused::GdnVerifyPool | Fused::GdnVerifyPoolStreamBf16 => params[0] * params[6],
            // A block a (sequence, value head), and 256 channels a block.
            Fused::GdnRecurPool | Fused::GdnRecurPoolBf16 | Fused::GdnRecurPoolReg | Fused::GdnRecurVerifyPool | Fused::GdnRecurPoolStream | Fused::GdnRecurVerifyPoolStream => params[1] * params[6],
            Fused::GdnConvPool | Fused::GdnConvPoolBf16 | Fused::GdnConvVerifyPool => (params[2] * (2 * params[0] + params[1]) * 128).div_ceil(256),
            Fused::GdnCommitPool | Fused::GdnCommitPoolBf16 => params[0] * params[1].div_ceil(GDN_COMMIT_TILE),
            Fused::GqaDecodePrep | Fused::GqaDecodePrepI8 => (params[0] + params[1]) * params[6],
            Fused::MoeNvfp4GateUp => params[0] * params[2].div_ceil(QGEMV_COLS),
            // Tile-major: every column block of a tile, then the next tile.
            Fused::MoeNvfp4GroupedMma | Fused::MoeMxfp8GroupedMma => params[0] * params[2].div_ceil(self.tile().1),
            // The weight rows a block covers: two row-warps of the registry tile's rows.
            Fused::MatmulNvfp4Mma8 | Fused::MatmulNvfp4Mma16 | Fused::MatmulNvfp4Mma32 | Fused::MatmulNvfp4Mma64 => params[2].div_ceil(self.tile().1),
            Fused::MatmulNvfp4Wgmma => gemm_blocks(params, self.tile()).min(kernels_cuda::FP8_TMA_MAX_CTAS),
            Fused::MatmulNvfp4MmaE8 | Fused::MatmulNvfp4MmaE16 | Fused::MatmulNvfp4MmaE32 => params[2].div_ceil(self.tile().1),
            Fused::I8GemvMulti | Fused::Q4GemvMulti => {
                let (rows, cols) = self.tile();
                params[0].div_ceil(rows) * params[2..6].iter().map(|n| n.div_ceil(cols)).sum::<u32>()
            }
            // Channel tiles x column tiles x slices; the kernel numbers them
            // channel-tile fastest.
            Fused::Bf16GemvSplitK => params[2..6].iter().map(|n| n / 16).sum(),
            Fused::Bf16GemvMulti => {
                let cols = if params[0] == 1 { BF16_GEMV_COLS } else { BF16_GEMV_STAGED_COLS };
                params[2..6].iter().map(|n| n.div_ceil(cols)).sum::<u32>()
            }
            Fused::Conv2dDwPartial => {
                let (cin, cout, k) = (params[1], params[4], params[5]);
                cout.div_ceil(conv_rows_tile(cout)) * (cin * k * k).div_ceil(CONV_DW_COLS) * params[10]
            }
            Fused::Conv2dDwReduce => params[0].div_ceil(CONV_DW_REDUCE_BLOCK),
            Fused::Conv2dFwdSplitK => conv2d_fwd_blocks(&params[..10], self.tile()) * params[10],
            Fused::Conv2dActReduce => params[0].div_ceil(CONV_ACT_REDUCE_BLOCK),
            Fused::ConvI8Quant => (params[0] * params[1].div_ceil(4) * params[2]).div_ceil(CONV_I8_ELEMENTWISE_BLOCK),
            Fused::ConvI8Fwd => conv_i8_blocks(&params[..10]),
            Fused::ConvI8FwdSplitK => conv_i8_blocks(&params[..10]) * params[10],
            Fused::ConvI8Reduce => params[0].div_ceil(CONV_I8_ELEMENTWISE_BLOCK),
            Fused::I8wDx | Fused::F32DxFma => dx_blocks(params, self.tile()),
            Fused::F32Fma => gemm_blocks(params, self.tile()),
            Fused::F32DwFma => dw_blocks(params, self.tile()),
            Fused::SoftmaxRowsDx => params[0].div_ceil(self.tile().0),
            Fused::FlashGqaKmask => params[0] * params[1] * params[3].div_ceil(self.tile().0),
        }
    }

    /// The blocks of a cluster that serve one row of this kernel on a device of capability `cc`, where a block cluster exists
    /// (Hopper). `None`: one block a row.
    fn cluster_blocks(self, cc: kernels_cuda::Cc) -> Option<u32> {
        if cc < kernels_cuda::CLUSTER_MIN_CC {
            return None;
        }
        match self {
            Fused::QuantEpilogue => Some(QUANT_EPILOGUE_CLUSTER),
            Fused::AddRmsQuantE4m3Cluster => Some(ADD_RMS_QUANT_E4M3_CLUSTER),
            Fused::Bf16GemvSplitK => Some(BF16_GEMV_SPLITK_CLUSTER),
            _ => None,
        }
    }

    /// The registry entry this kernel resolves to on a device of capability `cc`.
    /// The name the form of this op that runs at capability `cc` is timed and reported under.
    pub(crate) fn reported_on(self, cc: kernels_cuda::Cc) -> Option<&'static str> {
        kernels_cuda::get(self.registry_name_on(cc)).map(|k| k.reported)
    }

    fn registry_name_on(self, cc: kernels_cuda::Cc) -> &'static str {
        if self.cluster_blocks(cc).is_some() && self == Fused::QuantEpilogue { "quant_epilogue_cluster" } else { self.registry_name() }
    }

    /// The form of this op that serves a launch with `params` on a device of capability `cc`: `AddRmsQuantE4m3` is the cluster
    /// form at a decode step's few rows and the one-block form at a prefill's many.
    pub(crate) fn form_for(self, params: &[u32], cc: Option<kernels_cuda::Cc>) -> Fused {
        let rows = params.get(1).copied().unwrap_or(u32::MAX);
        let clusters = cc.is_some_and(|cc| cc >= kernels_cuda::CLUSTER_MIN_CC);
        match self {
            Fused::AddRmsQuantE4m3 if clusters && rows <= ADD_RMS_QUANT_E4M3_CLUSTER_MAX_ROWS => Fused::AddRmsQuantE4m3Cluster,
            Fused::AddRmsQuantE4m3 => Fused::AddRmsQuantE4m3Block,
            _ => self,
        }
    }

    /// How it is launched on a device of capability `cc`. A device that cannot launch clusters declines the
    /// registration, and the caller keeps the WGSL chain.
    fn launch_on(self, cc: kernels_cuda::Cc) -> CudaLaunch {
        match self {
            _ if self.cluster_blocks(cc).is_some() => CudaLaunch { cluster: self.cluster_blocks(cc).map(|n| [n, 1, 1]), ..CudaLaunch::NONE },
            // The recurrence stages a head's whole 128 x 128 state in dynamic shared memory (f32, or bf16 at half the bytes).
            Fused::GdnRecurPool | Fused::GdnRecurVerifyPool | Fused::GdnRecurPoolStream | Fused::GdnRecurVerifyPoolStream => CudaLaunch { dynamic_shared_bytes: kernels_cuda::GDN_RECUR_TILE_F32_BYTES, shared_opt_in: true, ..CudaLaunch::NONE },
            Fused::MatmulNvfp4Wgmma => CudaLaunch { dynamic_shared_bytes: kernels_cuda::nvfp4_wgmma_dynamic_shared_bytes(3), shared_opt_in: true, arch: backend_api::ArchFeatures::Required, ..CudaLaunch::NONE },
            Fused::GdnRecurPoolBf16 => CudaLaunch { dynamic_shared_bytes: kernels_cuda::GDN_RECUR_TILE_F32_BYTES / 2, shared_opt_in: true, ..CudaLaunch::NONE },
            // The streaming decode stages the bf16 states of up to three value heads of a key head.
            Fused::GdnDecodePoolStreamBf16 | Fused::GdnVerifyPoolStreamBf16 => CudaLaunch { dynamic_shared_bytes: 3 * kernels_cuda::GDN_RECUR_TILE_F32_BYTES / 2, shared_opt_in: true, ..CudaLaunch::NONE },
            _ => CudaLaunch::NONE,
        }
    }

    /// Blocks a dispatch with these `params` launches on a device of capability `cc` ([`Self::blocks`], times the
    /// cluster where the kernel runs as one).
    pub(crate) fn blocks_on(self, params: &[u32], cc: Option<kernels_cuda::Cc>) -> u32 {
        let per = cc.and_then(|cc| self.cluster_blocks(cc)).unwrap_or(1);
        self.blocks(params) * per
    }

    /// Whether a CUDA device of capability `cc` is offered this kernel - what a
    /// memory plan asks before any device is opened.
    pub fn offered_at(self, cc: kernels_cuda::Cc) -> bool {
        !disabled() && kernels_cuda::get_at(self.registry_name_on(cc), cc).is_some()
    }

    /// Activation rows the tensor-core NVFP4 build serves (its accumulators hold `8 * tiles` columns).
    fn mma_rows(self) -> u32 {
        match self {
            Fused::MatmulNvfp4Mma8 | Fused::MatmulNvfp4MmaE8 => 8,
            Fused::MatmulNvfp4Mma16 | Fused::MatmulNvfp4MmaE16 => 16,
            Fused::MatmulNvfp4Mma32 | Fused::MatmulNvfp4MmaE32 => 32,
            _ => 64,
        }
    }

    /// The registry entry's output tile.
    fn tile(self) -> (u32, u32) {
        kernels_cuda::get(self.registry_name()).map_or((128, 128), |k| k.tile)
    }
}

/// The native id of `which` on this backend, or `None` where it is not
/// offered. Compiles on first use per backend, so a handle caches the answer.
pub(crate) fn resolve_fused(backend: &dyn Backend, which: Fused) -> Option<NativeId> {
    if disabled() {
        return None;
    }
    let cc = backend.caps().arch.compute_capability?;
    if !which.offered_at(cc) {
        return None;
    }
    let k = kernels_cuda::get(which.registry_name_on(cc))?;
    backend.register_native(&NativeSpec::Cuda {
        name: k.reported,
        src: k.src,
        entry: k.entry,
        block_dim: k.block_dim,
        bindings: which.bindings(),
        shared_bytes: k.shared_bytes,
        launch: CudaLaunch { programmatic: k.programmatic, ..which.launch_on(cc) },
    })
}

/// Whether native kernels are withheld - see [`set_native_kernels`].
static WITHHELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Offer native kernels (`true`, the default) or withhold them process-wide
/// (`false`), so every dispatch stays on the generated WGSL tier. A handle
/// settles which native kernels it uses when it is built and when it first
/// asks for a fused one, so this is set by the APPLICATION before it builds
/// any `Gpu` - the CLI from its `--no-native-kernels` flag, a benchmark that
/// measures the generated tier as its first statement. Never read from the
/// environment.
pub fn set_native_kernels(enabled: bool) {
    WITHHELD.store(!enabled, std::sync::atomic::Ordering::Relaxed);
}

/// Whether native kernels are offered (not withheld by
/// [`set_native_kernels`]). A test that asserts a native kernel ran asks this
/// rather than assuming it.
pub fn native_kernels_enabled() -> bool {
    !disabled()
}

fn disabled() -> bool {
    WITHHELD.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether a row belongs to a virtual tuning slot (a candidate set no model-registered kernel is redirected to) and which.
#[derive(Clone, Copy)]
enum Virtual {
    No,
    Prefill,
    Fp8,
    /// A [`GROUPED_DQ_SLOTS`] row: the slot's index.
    GroupedDq(usize),
    /// A [`TEMPLATE_ROWS`] row bound to the specialisation registered at this index.
    Template(usize),
}

/// One resolved redirect for a handle.
#[derive(Clone, Debug)]
pub(crate) struct Active {
    /// The pipeline slot the model registered and dispatches by index.
    pub slow: usize,
    /// The kernel name the slot was registered under.
    pub slot: &'static str,
    pub id: NativeId,
    /// The registry entry's name, for diagnostics.
    pub kernel: &'static str,
    /// The name the backend times its launches under.
    pub reported: &'static str,
    /// Output tile a block covers, as the registry entry declares it.
    pub tile: (u32, u32),
    pub serves: fn(&[u32]) -> bool,
    pub blocks: fn(&[u32], (u32, u32)) -> u32,
    pub align_words: u64,
    pub input: Input,
    /// Whether the row is a rung of [`FMA_LADDERS`].
    pub rung: bool,
    /// The fewest blocks a launch must have for the row to serve: the device's multiprocessor count for a row that is
    /// taken only while it fills the card ([`Rung::fills_card`]), else `0`.
    pub min_blocks: u32,
    /// [`Rung::short_contraction`]: the params index of a contraction length whose shortness waives `min_blocks`.
    pub short_contraction: Option<usize>,
}

impl Active {
    /// Whether a launch with `params` has the grid this row needs.
    fn grid_fits(&self, params: &[u32]) -> bool {
        self.min_blocks == 0
            || (self.blocks)(params, self.tile) >= self.min_blocks
            || self.short_contraction.is_some_and(|c| params.get(c).is_some_and(|&len| len < SPLIT_MIN_CONTRACTION))
    }
}

/// The active native redirects for a handle. Empty on every backend that
/// cannot compile the registry's source and on a device below the kernel's
/// capability floor. `wgsl_upgrades` is [`crate::upgrade::resolve`]'s answer
/// for the same handle (condition 1 in the module doc).
pub(crate) fn resolve(
    names: &[String],
    backend: &dyn Backend,
    wgsl_upgrades: &[crate::upgrade::Active],
) -> Vec<Active> {
    let Some(cc) = backend.caps().arch.compute_capability else {
        return Vec::new();
    };
    let prefill = names.iter().any(|n| n == "matmul_i8_dyn");
    // The FP8 linear's slot exists for a model that registers the FP8 GEMV (every variant carries the base name).
    let fp8 = names.iter().any(|n| n.starts_with("matmul_fp8_gemv"));
    // The stored-bank grouped GEMMs' slots exist for a model that offers the tensor-core grouped arithmetic (their portable path).
    let grouped_dq = names.iter().any(|n| n == GROUPED_TC_SLOTS[0]);
    ROWS.iter()
        .filter(|_| !disabled())
        .map(|row| (row, Virtual::No))
        .chain(PREFILL_ROWS.iter().filter(|_| prefill).map(|row| (row, Virtual::Prefill)))
        .chain(FP8_ROWS.iter().filter(|_| fp8 && !disabled()).map(|row| (row, Virtual::Fp8)))
        .chain(GROUPED_DQ_NT_ROWS.iter().filter(|_| grouped_dq && !disabled()).map(|row| (row, Virtual::GroupedDq(0))))
        .chain(GROUPED_DQ_NN_ROWS.iter().filter(|_| grouped_dq && !disabled()).map(|row| (row, Virtual::GroupedDq(1))))
        .chain(TEMPLATE_ROWS.iter().filter(|_| !disabled()).flat_map(|row| {
            names.iter().enumerate().filter(|(_, n)| template_family(n) == row.slow).map(move |(i, _)| (row, Virtual::Template(i)))
        }))
        .filter_map(|(row, virtual_slot)| {
            let slow = match virtual_slot {
                Virtual::No => names.iter().position(|n| n == row.slow)?,
                Virtual::Prefill => PREFILL_KIND,
                Virtual::Fp8 => FP8_KIND,
                Virtual::GroupedDq(d) => GROUPED_DQ_KINDS[d],
                Virtual::Template(i) => i,
            };
            if row.requires_wgsl_upgrade {
                wgsl_upgrades.iter().find(|a| a.slow == slow)?;
            }
            let slot = match virtual_slot {
                Virtual::No | Virtual::Template(_) => row.slow,
                Virtual::Prefill => PREFILL_SLOT,
                Virtual::Fp8 => FP8_SLOT,
                Virtual::GroupedDq(d) => GROUPED_DQ_SLOTS[d],
            };
            activate(row, slow, slot, backend, cc, None)
        })
        .collect()
}

/// Register `row` on `backend` as the redirect of pipeline slot `slow`, or `None` where the registry has no kernel
/// for the device or the backend declines its source.
fn activate(row: &Row, slow: usize, slot: &'static str, backend: &dyn Backend, cc: kernels_cuda::Cc, rung: Option<(u32, Option<usize>)>) -> Option<Active> {
    let k = row.target.resolve(cc)?;
    let id = backend.register_native(&NativeSpec::Cuda {
        name: k.reported,
        src: k.src,
        entry: k.entry,
        block_dim: k.block_dim,
        bindings: row.bindings,
        shared_bytes: k.shared_bytes,
        launch: CudaLaunch { programmatic: k.programmatic, ..row.launch },
    })?;
    Some(Active { slow, slot, id, kernel: k.name, reported: k.reported, tile: k.tile, serves: row.serves, blocks: row.blocks, align_words: row.align_words, input: row.input, rung: rung.is_some(), min_blocks: rung.map_or(0, |(min_blocks, _)| min_blocks), short_contraction: rung.and_then(|(_, short)| short) })
}

/// The redirects of [`FMA_LADDERS`] on this handle, in preference order (every slot's rungs, most efficient first).
/// Compiled when a handle first runs [`Fp32Gemm::Fma`], not at build: most handles never do. Empty where native
/// kernels are withheld, the backend cannot compile them or the model registers none of the slots.
pub(crate) fn resolve_ladders(names: &[String], backend: &dyn Backend) -> Vec<Active> {
    let Some(cc) = backend.caps().arch.compute_capability else {
        return Vec::new();
    };
    if disabled() {
        return Vec::new();
    }
    let units = backend.caps().compute_units.unwrap_or(0);
    FMA_LADDERS
        .iter()
        .flatten()
        .filter_map(|rung| {
            let slow = names.iter().position(|n| n == rung.row.slow)?;
            activate(&rung.row, slow, rung.row.slow, backend, cc, Some((if rung.fills_card { units } else { 0 }, rung.short_contraction)))
        })
        .collect()
}

/// The native pipeline and BLOCK count to dispatch instead of `kind`, or
/// `None` to keep the WGSL tier. `params` is the caller's own uniform; a call
/// without one (`Gpu::step_buf`, whose uniform lives in a caller-owned
/// buffer) is never redirected, exactly as a shape-specialised
/// [`crate::upgrade`] row is not. A slot may have several rows; `serving`
/// says which one a dispatch takes. A redirect keeps the WGSL kernel's own
/// bindings, so it only ever takes a candidate that reads the packed int8
/// activations.
#[inline]
pub(crate) fn apply(active: &[Active], kind: usize, params: &[u32], tuned: Option<&crate::native_tune::Tuned>, offsets: Option<&[(u64, u64)]>) -> Option<(NativeId, u32)> {
    let a = serving(active, kind, params, tuned, offsets, Some(ActFormat::Int8Group32), false)?;
    Some((a.id, (a.blocks)(params, a.tile)))
}

/// The active row of slot `kind` that serves `params`: the candidate the
/// device's tuned table names for this shape class when it names one this
/// dispatch can run, otherwise the first row that serves (the untuned
/// default, and the answer for every slot with a single candidate).
///
/// `supplies` is the activation form the caller can hand over (`None`: any). Only rows reading it are considered, so
/// a caller holding packed int8 activations never gets a candidate that needs the bf16 rows, and the table's choice
/// among the rest is the fastest candidate that reads that form.
///
/// `portable` says whether the caller can run the slot's portable path ([`crate::native_tune::PORTABLE`]) itself: then a
/// class whose measured winner is that path answers `None` (no native kernel for this class) and the caller takes it. A caller
/// that cannot (it has no portable path of its own to fall back on) gets the fastest native candidate the class timed.
///
/// Cost per dispatch: O(rows of slot `kind`) for the `serves` tests, plus the tuned table's O(1) class lookup
/// ([`crate::native_tune::Tuned::choice`]). Pass `active` as the slot's own rows ([`crate::Gpu`] does) so a
/// dispatch of a kernel with no native row pays one lookup of the slot, not a scan of every row on the handle.
#[inline]
pub(crate) fn serving<'a>(
    active: &'a [Active],
    kind: usize,
    params: &[u32],
    tuned: Option<&crate::native_tune::Tuned>,
    offsets: Option<&[(u64, u64)]>,
    supplies: Option<ActFormat>,
    portable: bool,
) -> Option<&'a Active> {
    // A candidate that needs aligned bindings is skipped when a sliced binding starts off its alignment.
    let runs = |a: &&Active| offsets.is_none_or(|o| o.iter().all(|&(off, _)| off % a.align_words == 0));
    let reads = |a: &Active| supplies.is_none_or(|f| a.input.act == f);
        let mut serving = active.iter().filter(|a| a.slow == kind && reads(a) && (a.serves)(params)).filter(|a| a.grid_fits(params)).filter(runs);
    let first = serving.next()?;
    // The WGSL reference is the slot's own pipeline: every dispatch reaching here can keep it.
    let accepts = |name: &str| (portable && name == crate::native_tune::PORTABLE) || name == crate::native_tune::REFERENCE || active.iter().any(|a| a.slow == kind && a.kernel == name && reads(a));
    // A forced candidate holds on a device whose slot was never tuned as well.
    let choice = match tuned {
        Some(t) => t.choice(first.slot, params, &accepts),
        None => crate::native_tune::forced_candidate(first.slot).map(std::borrow::Cow::Owned),
    };
    let Some(choice) = choice else { return Some(first) };
    if first.kernel == &*choice {
        return Some(first);
    }
    if &*choice == crate::native_tune::REFERENCE {
        return None;
    }
    if &*choice == crate::native_tune::PORTABLE {
        // Only a forced choice reaches here for a caller without a portable path: it keeps the default candidate.
        return (!portable).then_some(first);
    }
    Some(serving.find(|a| a.kernel == &*choice).unwrap_or(first))
}

/// Whether the device's tuned table (or a forced choice) names the portable path of slot `kind` for a dispatch of `params`
/// ([`crate::native_tune::PORTABLE`]): the class measured it faster than every native candidate that serves it. `false` when no
/// native candidate serves the dispatch at all (the caller's own fallback stands then without a table to ask) or the table
/// names a native one.
pub(crate) fn portable_chosen(active: &[Active], kind: usize, params: &[u32], tuned: Option<&crate::native_tune::Tuned>) -> bool {
    let Some(first) = active.iter().find(|a| a.slow == kind && (a.serves)(params)) else { return false };
    let accepts = |name: &str| name == crate::native_tune::PORTABLE || active.iter().any(|a| a.slow == kind && a.kernel == name);
    match tuned {
        Some(t) => t.choice(first.slot, params, &accepts).is_some_and(|c| &*c == crate::native_tune::PORTABLE),
        None => crate::native_tune::forced_candidate(first.slot).is_some_and(|c| c == crate::native_tune::PORTABLE),
    }
}

/// Every candidate row of slot `kind` that serves `params` on this handle, in preference order.
pub(crate) fn candidates<'a>(active: &'a [Active], kind: usize, params: &'a [u32]) -> impl Iterator<Item = &'a Active> {
    active.iter().filter(move |a| a.slow == kind && (a.serves)(params))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every row of a slot is a CANDIDATE the autotuner may choose: it names a registry entry that exists, states the
    /// capability it needs through that entry's floor, and the int8 decode linear offers a dp4a GEMV plus the
    /// tensor-core GEMV and GEMMs, so a device with tensor cores has a choice and one without keeps the GEMV.
    #[test]
    fn the_int8_decode_slot_is_a_candidate_set_with_declared_capabilities() {
        let rows: Vec<&Row> = ROWS.iter().filter(|r| r.slow == "matmul_i8_gemv").collect();
        let names: Vec<&str> = rows
            .iter()
            .map(|r| match r.target {
                Target::Named(n) => n,
                Target::Operator { .. } => panic!("the int8 slot's candidates are named"),
            })
            .collect();
        assert_eq!(names, ["matmul_i8_gemv", "matmul_i8_gemv_wide", "matmul_i8_mma_m16", "matmul_i8_mma_m32", "matmul_i8_stream_s1", "matmul_i8_stream_s2", "matmul_i8_stream_s4", "matmul_i8_stream_s8", "matmul_i8_stream_w1", "matmul_i8_stream_w2", "matmul_i8_stream_w4", "matmul_i8_stream_w8"], "first is the untuned default");
        for r in &rows {
            // The cluster-split streaming candidates need Hopper; every other candidate runs at the tensor-core floor.
            let at = if r.launch.cluster.is_some() { kernels_cuda::CLUSTER_MIN_CC } else { kernels_cuda::MMA_S8_MIN_CC };
            let k = r.target.resolve(at).expect("every candidate exists at its declared floor");
            assert!(k.min_cc <= at);
            if r.launch.cluster.is_none() {
                assert!(r.target.resolve(kernels_cuda::MMA_S8_MIN_CC).is_some());
            }
        }
        // A device below the tensor-core floor is offered the dp4a GEMV alone.
        let offered = rows.iter().filter(|r| r.target.resolve(kernels_cuda::DP4A_MIN_CC).is_some()).count();
        assert_eq!(offered, 1, "only the dp4a GEMV runs below the tensor-core floor");
        // The exact-decode contract: rows the single-row block computes bit for bit are served by it alone.
        for m in 1..kernels_cuda::I8_GEMV_MMA_MIN_ROWS {
            let p = [m, 1280, 1024];
            assert_eq!(rows.iter().filter(|r| (r.serves)(&p)).count(), 1, "m={m}");
        }
        for m in kernels_cuda::I8_GEMV_MMA_MIN_ROWS..=backend_api::select::DECODE_REGIME_MAX_ROWS {
            let p = [m, 1280, 1024];
            assert!(rows.iter().filter(|r| (r.serves)(&p)).count() >= 3, "m={m} should have a choice");
        }
    }

    /// The prefill slot's rows are candidates like the decode slot's: each names a registry entry that exists at
    /// the capability it declares, a device below a candidate's floor is never offered it, the first row that serves a
    /// shape is the untuned default (the routing the provider had before the slot was measured), and the decode
    /// regime - the GEMV slot's - is served by none of them.
    #[test]
    fn the_prefill_slot_is_a_candidate_set_with_declared_capabilities() {
        let name = |r: &Row| match r.target {
            Target::Named(n) => n,
            Target::Operator { .. } => panic!("the prefill candidates are named"),
        };
        let names: Vec<&str> = PREFILL_ROWS.iter().map(name).collect();
        assert_eq!(
            names,
            [
                "matmul_i8_mma_m128",
                "matmul_i8_mma",
                "matmul_i8_dq_mma",
                "matmul_i8_dq_mma_o2",
                "matmul_i8_dq_wgmma",
                "matmul_i8_dq_stream_q2",
                "matmul_i8_dq_stream_q4",
                "matmul_i8_stream_r1",
                "matmul_i8_stream_r2",
                "matmul_i8_stream_r4",
                "matmul_i8_dq_stream_r1",
                "matmul_i8_dq_stream_r2",
                "matmul_i8_dq_stream_r4",
                "matmul_i8_wgstream_n64_s2",
                "matmul_i8_wgstream_n64_s4",
                "matmul_i8_wgstream_n128_s2",
                "matmul_i8_wgstream_n128_s4",
                "matmul_i8_wgmma"
            ],
            "first is the untuned default"
        );
        let offered = |cc| PREFILL_ROWS.iter().filter(|r| r.target.resolve(cc).is_some()).map(name).collect::<Vec<_>>();
        assert!(offered(kernels_cuda::DP4A_MIN_CC).is_empty(), "no prefill candidate runs below the tensor-core floor");
        assert_eq!(
            offered(kernels_cuda::MMA_S8_MIN_CC),
            ["matmul_i8_mma_m128", "matmul_i8_mma", "matmul_i8_dq_mma", "matmul_i8_dq_mma_o2", "matmul_i8_stream_r1", "matmul_i8_dq_stream_r1"],
            "an Ampere card offers the warp-level dequantising GEMMs beside the packed ones"
        );
        assert_eq!(offered(kernels_cuda::WGMMA_MIN_CC), names, "Hopper offers the warpgroup GEMM too");
        // The untuned default is the first row reading the packed int8 activations, which is what the provider holds.
        let first = |p: &[u32]| PREFILL_ROWS.iter().find(|r| r.input == Input::PACKED && (r.serves)(p)).map(name);
        assert_eq!(first(&[33, 1280, 1024]), Some("matmul_i8_mma_m128"));
        assert_eq!(first(&[128, 1280, 1024]), Some("matmul_i8_mma_m128"));
        assert_eq!(first(&[129, 1280, 1024]), Some("matmul_i8_mma"));
        assert_eq!(first(&[4096, 1280, 1024]), Some("matmul_i8_mma"));
        assert_eq!(first(&[32, 1280, 1024]), None, "the decode regime is the GEMV slot's");
        assert_eq!(first(&[256, 1288, 1024]), None, "K must be a whole number of 64-element staged tiles (K = 5152 is not)");
        // The many-row streaming candidates serve the step of a large batch (33-64 or 33-128 rows) and nothing past it.
        for r in PREFILL_ROWS.iter().filter(|r| name(r).contains("stream_")) {
            let top = if name(r).contains("n128") || name(r).contains("dq_stream_q") { 128 } else { kernels_cuda::I8_STREAM_MANY_ROWS };
            let k = if name(r).contains("wgstream") { 1280 } else { 1288 };
            assert!((r.serves)(&[33, k, 1024]) && (r.serves)(&[top, k, 1024]), "{}", name(r));
            assert!(!(r.serves)(&[32, k, 1024]) && !(r.serves)(&[top + 1, k, 1024]), "{}", name(r));
        }
        let wgmma = PREFILL_ROWS.iter().find(|r| name(r) == "matmul_i8_wgmma").expect("the row");
        assert!((wgmma.serves)(&[256, 1280, 1024]));
        assert!(!(wgmma.serves)(&[256, 1296, 1024]), "the warpgroup GEMM wants whole 128-deep k-tiles (K = 5184 is 81 x 64)");
        assert_eq!(wgmma.launch.arch, backend_api::ArchFeatures::Required);
        assert_eq!(wgmma.launch.dynamic_shared_bytes, kernels_cuda::I8_WGMMA_DYNAMIC_SHARED_BYTES);
        for r in PREFILL_ROWS {
            assert_eq!(r.slow, "matmul_i8_dyn", "the rows exist on a handle whose model registers the provider's reference kernel");
            let bindings = if r.input == Input::PACKED { I8_GEMV_BINDINGS } else { I8_DEQUANT_BINDINGS };
            assert_eq!(r.bindings.len(), bindings.len(), "{}: a candidate takes the bindings of the form it reads", name(r));
        }
    }

    /// A candidate reading bf16 rows is bound to the five-binding list without an activation scale; every other
    /// candidate of the int8 slots keeps the WGSL kernel's six. The activation form a caller can supply decides which
    /// the dispatch considers, so a redirect of the WGSL pipeline never lands on a candidate it cannot feed.
    #[test]
    fn a_dispatch_only_considers_candidates_reading_the_form_it_supplies() {
        let rows = || ROWS.iter().chain(PREFILL_ROWS).filter(|r| r.slow == "matmul_i8_dyn" || r.slow == "matmul_i8_gemv");
        for r in rows() {
            let expected = if r.input.act == ActFormat::Bf16 { I8_DEQUANT_BINDINGS.len() } else { I8_GEMV_BINDINGS.len() };
            assert_eq!(r.bindings.len(), expected);
        }
        assert!(rows().any(|r| r.input == Input::DEQUANT_BF16), "the slots offer dequantize-in-register candidates");
        assert!(rows().filter(|r| r.input == Input::DEQUANT_BF16).all(|r| matches!(r.target, Target::Named(n) if n.starts_with("matmul_i8_dq_"))));
    }

    #[test]
    fn the_int8_gemv_row_names_a_registry_entry_with_its_own_bindings() {
        let row = ROWS.iter().find(|r| r.slow == "matmul_i8_gemv").expect("the row");
        let k = kernels_cuda::get("matmul_i8_gemv").expect("registry entry");
        assert_eq!(row.target.resolve(kernels_cuda::DP4A_MIN_CC).map(|r| r.name), Some(k.name));
        // Same binding list as the WGSL kernel's own declaration: one uniform
        // and five storage buffers.
        let wgsl = kernels::MATMUL_I8_GEMV_REG;
        let declared = wgsl.lines().filter(|l| l.trim_start().starts_with("@group(")).count();
        assert_eq!(declared, row.bindings.len());
    }

    #[test]
    fn the_grouped_moe_row_names_a_registry_entry_with_its_own_bindings() {
        let rows: Vec<&Row> = ROWS.iter().filter(|r| r.slow == "moe_i8_grouped").collect();
        let names: Vec<_> = rows.iter().map(|r| r.target.resolve(kernels_cuda::MMA_S8_MIN_CC).map(|k| k.name)).collect();
        // The staged runs first (the narrower registration first), then the one-pass-a-tile kernel every other round takes.
        assert_eq!(names, [Some("moe_i8_grouped_mma_runs_k512"), Some("moe_i8_grouped_mma_runs"), Some("moe_i8_grouped_mma_wide"), Some("moe_i8_grouped_mma")]);
        let declared = kernels::MOE_I8_GROUPED.lines().filter(|l| l.trim_start().starts_with("@group(")).count();
        for row in &rows {
            assert_eq!(declared, row.bindings.len());
            // No WGSL sibling exists to upgrade to, so the row must not wait for one.
            assert!(!row.requires_wgsl_upgrade);
        }
        assert!(serves_moe_i8_grouped(&[40, 512, 2048, 9, 257]));
        assert!(!serves_moe_i8_grouped(&[40, 516, 2048, 9, 257]), "K not a whole number of scale groups");
        assert!(!serves_moe_i8_grouped(&[40, 512, 2048]), "short params");
    }

    #[test]
    fn the_flash_row_agrees_with_its_registry_entry() {
        let row = ROWS.iter().find(|r| r.slow == "flash_attn_bidir_reg2").expect("the row");
        let k = row.target.resolve(kernels_cuda::BASELINE_MIN_CC).expect("registry entry");
        assert_eq!(k.tile.0, FLASH_BIDIR_ROWS);
        let declared = kernels::FLASH_ATTN_BIDIR_REG2.lines().filter(|l| l.trim_start().starts_with("@group(")).count();
        assert_eq!(declared, row.bindings.len());
        assert_eq!(flash_bidir_blocks(&[2, 24, 1792, 128, 9216, 0, 3072, 6144, 3072], k.tile), 2 * 24 * 28);
        assert!(!serves_flash_bidir(&[1, 24, 1792, 64, 9216, 0, 3072, 6144, 3072]), "another head width");
    }

    #[test]
    fn the_vsa_row_agrees_with_its_registry_entry() {
        let row = ROWS.iter().find(|r| r.slow == "flash_attn_vsa").expect("the row");
        let k = row.target.resolve(kernels_cuda::BASELINE_MIN_CC).expect("registry entry");
        let declared = kernels::FLASH_ATTN_VSA.lines().filter(|l| l.trim_start().starts_with("@group(")).count();
        assert_eq!(declared, row.bindings.len());
        assert_eq!(flash_vsa_blocks(&[243, 56, 128, 21504, 0, 7168, 14336, 7168], k.tile), 243 * 56);
        assert!(!serves_flash_vsa(&[243, 56, 64, 10752, 0, 3584, 7168, 3584]), "another head width");
    }

    #[test]
    fn only_shapes_the_kernel_serves_are_redirected() {
        assert!(serves_i8_gemv(&[1, 1280, 17408]));
        assert!(serves_i8_gemv(&[8, 8, 1]));
        assert!(!serves_i8_gemv(&[0, 1280, 64]), "no rows");
        assert!(serves_i8_gemv(&[9, 1280, 64]), "a second tile of x rows is more blocks, not another kernel");
        assert!(serves_i8_gemv(&[32, 1280, 64]));
        assert!(!serves_i8_gemv(&[33, 1280, 64]), "past the decode regime");
        assert!(!serves_i8_gemv(&[1, 1284, 64]), "K not a whole number of scale groups");
        assert!(!serves_i8_gemv(&[1, 1280]), "short params");
    }

    /// The FP8 linear's candidate set: every row is a registered FP8 kernel reading bf16 rows, the decode streaming kernels
    /// serve the rows they are sized for, the GEMMs the rows past the decode regime, nothing written for the 128 x 128 block
    /// serves a weight scaled by another, and nothing serves a width that is not a whole number of the candidates' K steps.
    #[test]
    fn the_fp8_linear_candidates_serve_the_shapes_they_are_built_for() {
        let name = |r: &Row| match r.target {
            Target::Named(n) => n,
            Target::Operator { .. } => unreachable!("named rows"),
        };
        for r in FP8_ROWS {
            let k = kernels_cuda::get(name(r)).unwrap_or_else(|| panic!("{} is not a registered kernel", name(r)));
            assert_eq!(k.weight, Dtype::F8E4M3, "{}", name(r));
            if r.input == Input::FP8_NATIVE {
                assert_eq!(r.bindings, I8_GEMV_BINDINGS, "{}", name(r));
            } else {
                assert_eq!(r.input, Input::DEQUANT_BF16, "{}", name(r));
                assert_eq!(r.bindings, FP8_BINDINGS);
            }
        }
        let serving_in = |p: &[u32]| FP8_ROWS.iter().filter(|r| (r.serves)(p)).map(name).collect::<Vec<_>>();
        let serving = |m: u32, kg: u32, n: u32| serving_in(&fp8_params(m, kg, n, FP8_BLOCK_128));
        // Decode of one token over a 5120 x 5120 weight (K = 5120 = 1280 words): the streaming kernels and the
        // tensor-map swap GEMM (its zero-filled x tile costs no weight bytes; the tuner times them).
        let one = serving(1, 1280, 5120);
        assert!(one.iter().any(|n| n.contains("swap_tma")), "{one:?}");
        assert!(one.iter().all(|n| n.contains("stream") || n.contains("gemv_f16") || n.contains("swap_tma")), "{one:?}");
        // The f16 weight streams stop at 16 rows.
        assert!(serving(16, 1280, 5120).iter().any(|n| n.contains("gemv_f16")));
        assert!(!serving(17, 1280, 5120).iter().any(|n| n.contains("gemv_f16")));
        // 100 rows: the wide streaming kernels and the GEMMs, not the narrow ones.
        let hundred = serving(100, 1280, 5120);
        assert!(hundred.contains(&"matmul_fp8_dq_stream_q2") && hundred.contains(&"matmul_fp8_dq_wgmma") && hundred.contains(&"matmul_fp8_dq_mma_o2") && !hundred.contains(&"matmul_fp8_dq_stream_r1"), "{hundred:?}");
        // A prefill round: the GEMMs (bf16 operands decoded in shared memory or registers, E4M3 operands as stored by cp.async
        // and by the tensor memory accelerator).
        assert_eq!(serving(1024, 1280, 17408), vec!["matmul_fp8_dq_wgmma", "matmul_fp8_wgmma", "matmul_fp8_wgmma_tma", "matmul_fp8_wgmma_tma_n256", "matmul_fp8_dq_mma_o2"]);
        // DeepSeek V4.1's 32 x 32 blocks: only the block-generic GEMM, at prefill rows; a decode row keeps the portable kernel.
        let ds = fp8_params(1024, 1536 / 4, 24576, (32, 32));
        assert_eq!(serving_in(&ds), vec!["matmul_fp8_dq_mma_o2"]);
        assert!(serving_in(&fp8_params(8, 1536 / 4, 24576, (32, 32))).is_empty());
        // Every round past the decode regime and every width: whether the portable path is faster there is the tuner's
        // measurement, not the candidate's admission.
        assert_eq!(serving_in(&fp8_params(1025, 1536 / 4, 24576, (32, 32))), vec!["matmul_fp8_dq_mma_o2"]);
        assert_eq!(serving_in(&fp8_params(1024, 7168 / 4, 2048, (32, 32))), vec!["matmul_fp8_dq_mma_o2"]);
        assert_eq!(serving_in(&fp8_params(4096, 7168 / 4, 256, (32, 32))), vec!["matmul_fp8_dq_mma_o2"]);
        assert!(serving(2048, 1280, 17408).contains(&"matmul_fp8_dq_mma_o2"));
        // Its bf16-output twins answer the output word.
        let mut asked = ds;
        asked[3] = FP8_OUT_BF16;
        assert_eq!(serving_in(&asked), vec!["matmul_fp8_dq_mma_o2", "matmul_fp8_dq_mma_o2_bf16o"]);
        // Scale blocks the generic GEMM cannot read (a band that splits a warp's 32 rows, a block that splits a 16-deep step),
        // and params without a block, are served by nothing.
        for block in [(16, 32), (48, 32), (32, 8), (32, 24), (0, 0)] {
            assert!(serving_in(&fp8_params(1024, 1280, 5120, block)).is_empty(), "{block:?}");
        }
        assert!(serving_in(&[1024, 1280, 5120]).is_empty(), "params without a scale block");
        // K = 5000 is not whole 128-wide blocks, nor whole 64-deep k-tiles.
        assert!(serving(1, 1250, 64).is_empty());
        assert!(serving(1024, 1250, 64).is_empty());
        // K = 5056 is whole 64-deep k-tiles but not whole 128-wide blocks: the generic GEMM reads a ragged last block.
        assert_eq!(serving_in(&fp8_params(1024, 1264, 4096, (32, 32))), vec!["matmul_fp8_dq_mma_o2"]);
        // The weight must stay addressable with 32-bit byte offsets.
        assert!(serving(1, 1280, 1 << 20).is_empty());
        assert!(serving(1024, 1280, 1 << 20).is_empty());
    }

    /// A window of single-element planes (the channel-window ops over a row-major
    /// matrix, `H = W = 1`) shares blocks across planes instead of launching one
    /// block per element.
    #[test]
    fn single_element_planes_share_blocks() {
        let tile = (1, 1024);
        // 4096 rows of a 20-channel matrix, a 7-channel window.
        assert!(chan_window_blocks(&[4096, 20, 7, 5, 1, 1], tile) <= (4096 * 7u32).div_ceil(1024));
        assert!(concat2_blocks(&[4096, 7, 9, 1, 1], tile) <= (4096 * 16u32).div_ceil(1024));
        // Large planes keep a block per run of one plane.
        assert_eq!(chan_window_blocks(&[8, 64, 32, 0, 64, 64], tile), 8 * 32 * 4);
        assert_eq!(concat2_blocks(&[8, 64, 128, 16, 16], tile), 8 * 192);
    }

    /// A templated kernel's native rows answer every specialisation of its constants, and only the storage tier they read: the
    /// fused GQA decode at any head width and group maps to its tier's family, and the tier suffix is never dropped.
    #[test]
    fn template_rows_answer_every_specialisation_of_their_tier() {
        let family = |n: &str| template_family(n).into_owned();
        assert_eq!(family("paged_flash_decode_gqa#GRP=6"), "paged_flash_decode_gqa");
        assert_eq!(family("paged_flash_decode_gqa#GRP=4,HD=128,HD4=32,HDS=7#kv=int8"), "paged_flash_decode_gqa#kv=int8");
        assert_eq!(family("paged_flash_decode_gqa#GRP=2,HD=128,HD4=32,HDS=7#kv=bf16"), "paged_flash_decode_gqa#kv=bf16");
        // Lower-case segments are storage rewrites, not constants, and a name without constants is its own family.
        assert_eq!(family("paged_decode_scores_batched#pool_k=kvfp8"), "paged_decode_scores_batched#pool_k=kvfp8");
        assert_eq!(family("matmul_i8_gemv"), "matmul_i8_gemv");
        // Every template row names a registry entry and serves exactly one head width at groups 1 to 8.
        for row in TEMPLATE_ROWS {
            let Target::Named(name) = row.target else { panic!("{}: a template row names its entry", row.slow) };
            assert!(kernels_cuda::get(name).is_some(), "{name} is a registry entry");
            let hd = if name.contains("_hd128_") { 128 } else { 256 };
            for group in 1..=8u32 {
                let p = [16, 8 * group, 8, hd, group, 64, 512, 4, 8];
                assert!((row.serves)(&p), "{name} serves group {group}");
                assert!(!(row.serves)(&[16, 8 * group, 8, 384 - hd, group, 64, 512, 4, 8]), "{name} serves only head width {hd}");
            }
            assert!(!(row.serves)(&[16, 72, 8, hd, 9, 64, 512, 4, 8]), "{name}: a group past the value product's 8 columns");
        }
    }
}
