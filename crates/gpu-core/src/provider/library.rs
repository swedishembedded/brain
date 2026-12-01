// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Dense GEMMs on the vendor library's tensor cores, for the frozen bf16
//! weights of LoRA/QLoRA training, chosen by the device and falling back to
//! brain's own fp32 kernels wherever the device cannot run them.
//!
//! Swedish Embedded AB implements tensor-core training stacks that degrade
//! gracefully on hardware without them. If your team needs expertise in
//! selecting vendor GEMM libraries by queried capability, with an exact
//! reference path behind them, you can procure our services by sending an email
//! to info@swedishembedded.com.
//!
//! # What decides the path
//!
//! [`GemmPath`] is decided once per device by [`decide`], from facts the
//! device reports and the caller's [`GemmPrecision`]:
//!
//! * the device reports a compute capability at all (a CUDA device);
//! * the backend can serve library products ([`crate::Gpu::library_gemm_unavailable`]:
//!   capability at the bf16 tensor-core floor, `libcublas` present, a handle
//!   that binds to the stream);
//! * the caller did not pin the fp32 reference tier.
//!
//! Anything else is [`GemmPath::Fp32Kernels`] with the reason, and the caller
//! runs the kernels it ran before this provider existed. Nothing here panics or
//! returns a typed error for a missing capability: a request the library path
//! cannot take ([`LibraryGemmProvider::forward`] and
//! [`LibraryGemmProvider::dx`] answer `false`) is served by the fp32 kernels
//! too. The chosen path is logged once per process.
//!
//! # Numerics
//!
//! The library path rounds the activation (or output gradient) operand to bf16
//! (round-to-nearest-even) and multiplies it with the stored bf16 weight in
//! fp32 accumulation, producing fp32: the recipe of mixed-precision LoRA/QLoRA
//! (QLoRA, arXiv 2305.14314). It is a tier chosen by [`GemmPrecision`], not a
//! silent change: gradient checks and cross-backend parity pin
//! [`GemmPrecision::Fp32Reference`] or run on backends that have no library.

use std::sync::atomic::{AtomicBool, Ordering};

use backend_api::{BindKind, LibraryDtype, LibraryGemm};
use kernels::template::DecodeFormat;

use crate::{DeviceBuffer, Gpu, Step};

/// Which arithmetic a training GEMM against a bf16 weight uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum GemmPrecision {
    /// Tensor cores wherever the device offers them, the fp32 kernels
    /// otherwise: bf16 products for bf16/NF4 weights and TF32 products
    /// (operands rounded to a 10-bit mantissa inside the multiply, binary32
    /// accumulation, no copy of either) for fp32 weights. The default: no
    /// flag, no failure on unsupported hardware.
    #[default]
    Auto,
    /// Always the fp32 kernels: the reference tier the gradient checks and
    /// cross-backend parity gates are stated against.
    Fp32Reference,
    /// Ask for the tensor-core path; a device that cannot run it still falls
    /// back (with a warning instead of an info line).
    Bf16TensorCore,
}

/// What the products of a provider are for: a training build may use an arithmetic a serving one must not (serving
/// parity gates are stated against the bit-exact fp32 kernels).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Workload {
    /// Inference and scoring.
    Serving,
    /// Forward, input-gradient and weight-gradient products of a training step.
    Training,
}

/// The arithmetic path a device was assigned.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum GemmPath {
    /// bf16 operands on the vendor library's tensor cores, fp32 accumulation.
    Bf16TensorCore,
    /// brain's own fp32 kernels, bit-identical to the reference: product and sum each rounded; carries why the library
    /// path was not taken.
    Fp32Kernels {
        /// Human-readable reason, for the log and for tests.
        reason: String,
    },
    /// brain's own fp32 kernels with one fused multiply-add per term, on the kernel shape that fills the card
    /// ([`crate::Fp32Gemm::Fma`]): what a training build runs on a CUDA device without tensor cores, at about twice
    /// the rate of the two-rounding kernels. Deterministic, within the fp32 summation bound of the exact result, not
    /// bit for bit the reference.
    Fp32Fma {
        /// Why the library path was not taken.
        reason: String,
    },
}

/// Decide the path from what the device reported. Pure, so every fallback is
/// testable without hardware: `workload` says whether the fused-multiply-add
/// kernels may stand in for the bit-exact ones, `compute_capability` is the device's reported
/// capability (`None` on a non-CUDA backend), `library_unavailable` the
/// backend's reason it cannot serve library products (`None` when it can).
pub fn decide(precision: GemmPrecision, workload: Workload, compute_capability: Option<(u32, u32)>, library_unavailable: Option<String>) -> GemmPath {
    let fp32 = |reason: String| GemmPath::Fp32Kernels { reason };
    if precision == GemmPrecision::Fp32Reference {
        return fp32("the fp32 reference tier was requested".to_string());
    }
    if compute_capability.is_none() {
        return fp32("the device reports no CUDA compute capability".to_string());
    }
    match (library_unavailable, workload) {
        (Some(reason), Workload::Training) => GemmPath::Fp32Fma { reason },
        (Some(reason), Workload::Serving) => fp32(reason),
        (None, _) => GemmPath::Bf16TensorCore,
    }
}

/// Elements of K (and of every leading dimension) a library product needs to be
/// a multiple of, so every operand row starts on a 16-byte boundary.
const ALIGN_ELEMS: u32 = 8;

/// Largest bf16 operand scratch one product may allocate. A bigger request is
/// declined (the fp32 kernels need no scratch) rather than risking the device
/// running out of memory mid-step.
const MAX_SCRATCH_BYTES: u64 = 2 << 30;

const CAST_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageReadWrite];
const SILU_MUL_TO_BF16_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite];
const SILU_MUL_BF16_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite, BindKind::StorageReadWrite];
const DEQUANT_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
];

/// Serves the bf16-weight GEMMs of one device through the vendor library when
/// [`decide`] chose it; otherwise answers `false` to every request.
#[derive(Clone)]
pub struct LibraryGemmProvider {
    path: GemmPath,
    /// Fp32-stored weights also run on tensor cores as TF32 (the device runs the library path
    /// and the precision is not the pinned fp32 reference).
    tf32: bool,
    /// The caller pinned the exact fp32 tier (it also bars the native fp16 attention kernels).
    reference: bool,
    /// The bf16 operand scratch of every product that rounds its own fp32 activation, one per size in words, once
    /// [`Self::share_product_casts`] turned it on; `None` gives each recorded product a scratch of its own.
    shared_casts: Option<std::sync::Arc<std::sync::Mutex<std::collections::HashMap<u64, DeviceBuffer>>>>,
}

/// A window of rows of a packed weight to decode ([`LibraryGemmProvider::dequant_bf16`]): the planes the
/// tier stores, bound at their ranges (a tier leaves the planes it does not use bound to any buffer).
pub struct Dequant<'a> {
    /// Which stored layout `codes` and the planes follow (`weight_decode.wgsl` documents each).
    pub format: DecodeFormat,
    /// The packed codes.
    pub codes: Operand<'a>,
    /// f32 scales (int8/int4/NF4/Q6_K groups, FP8 block grid).
    pub scales: Operand<'a>,
    /// Packed per-group sub-scales (affine K-quant).
    pub sub_scales: Operand<'a>,
    /// Packed per-super-block scales (affine K-quant).
    pub super_scales: Operand<'a>,
    /// First row of the window.
    pub row0: u32,
    /// Rows in the window.
    pub rows: u32,
    /// Row width.
    pub k: u32,
    /// FP8 scale block edge (1 for the other tiers).
    pub block: u32,
    /// The per-tensor f32 scale of NVFP4 (1.0 for every other tier).
    pub global: f32,
}

/// A product operand: a buffer and the `(word offset, word length)` it binds.
pub struct Operand<'a> {
    /// The buffer.
    pub buf: &'a DeviceBuffer,
    /// `(word offset, word length)`; length 0 means to the end.
    pub range: (u64, u64),
}

/// The geometry of a strided batch of row-major products (see [`LibraryGemmProvider::bmm_nt_tf32`]): `m x n` outputs
/// over a contraction of `k`, each matrix's row stride (`ld*`, in elements) and the distance between consecutive
/// matrices of the batch (`stride_*`, in elements).
#[derive(Clone, Copy, Debug)]
pub struct BatchedProduct {
    pub batch: u32,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub lda: u32,
    pub ldb: u32,
    pub ldc: u32,
    pub stride_a: i64,
    pub stride_b: i64,
    pub stride_c: i64,
    /// Scale of the product.
    pub alpha: f32,
}

/// A cast or quantiser that changes an operand's number format for a native product: the portable products read the
/// fp32 values as they are, so it has no portable counterpart and costs nothing in the operation's price (see
/// `backend_api::Lowering`); it is still accounted, under the kernel's own name.
fn operand_prep(step: Step, kernel: &kernels_cuda::CudaKernel) -> Step {
    step.with_lowering(backend_api::Lowering::helper(kernel.reported))
}

/// Round `count` fp32 values of `x` to a new bf16 buffer (round to nearest even, two to a word) and push the cast step.
/// This is the activation operand of every bf16 tensor-core product - the vendor library's and the int8 weights'
/// dequantize-in-register candidates - and does not depend on the library being active. `None` when the device
/// declines the cast kernel or the count / window is not one it takes.
pub fn cast_bf16(gpu: &Gpu, steps: &mut Vec<Step>, x: &Operand, count: u64) -> Option<DeviceBuffer> {
    if !casts_bf16(count, x) {
        return None;
    }
    // The cast writes all `count` values (an even multiple of ALIGN_ELEMS), so the scratch is not cleared.
    let scratch = gpu.storage_uninit(count.div_ceil(2));
    cast_bf16_into(gpu, steps, x, count, &scratch)?;
    Some(scratch)
}

/// [`cast_bf16`] into the first `count` values of a bf16 buffer the caller holds (`count / 2` words or more): an
/// activation scratch reused by every activation of one shape. `None` as there; nothing is pushed then.
pub fn cast_bf16_into(gpu: &Gpu, steps: &mut Vec<Step>, x: &Operand, count: u64, out: &DeviceBuffer) -> Option<()> {
    if !casts_bf16(count, x) {
        return None;
    }
    let kernel = kernels_cuda::get("cast_f32_bf16")?;
    let id = gpu.native_kernel(kernel, CAST_BINDINGS)?;
    let step = gpu.step_native_sliced(id, &[x.buf, out], &[(x.range.0, count), (0, 0)], &[count as u32], kernel.blocks_for(1, count as u32))?;
    steps.push(operand_prep(step, kernel));
    Some(())
}

/// Whether the bf16 cast takes `count` values from `x`'s window.
fn casts_bf16(count: u64, x: &Operand) -> bool {
    count > 0 && count.is_multiple_of(ALIGN_ELEMS as u64) && count * 2 <= MAX_SCRATCH_BYTES && x.range.0.is_multiple_of(4)
}

/// Widen the first `count` elements of the bf16 buffer `x` (two to a word) to a new fp32 buffer (exact) and push the step. `None`
/// when the device declines the kernel or `count` is not a multiple of four.
pub fn widen_bf16(gpu: &Gpu, steps: &mut Vec<Step>, x: &DeviceBuffer, count: u64) -> Option<DeviceBuffer> {
    if count == 0 || !count.is_multiple_of(ALIGN_ELEMS as u64) || count > u64::from(u32::MAX) {
        return None;
    }
    let kernel = kernels_cuda::get("cast_bf16_f32")?;
    let id = gpu.native_kernel(kernel, CAST_BINDINGS)?;
    let wide = gpu.storage_uninit(count);
    let step = gpu.step_native_sliced(id, &[x, &wide], &[(0, 0), (0, 0)], &[count as u32], kernel.blocks_for(1, count as u32))?;
    steps.push(operand_prep(step, kernel));
    Some(wide)
}

/// Bindings of `quant_e4m3_128`: params, the fp32 rows, the E4M3 bytes, the scales.
const QUANT_E4M3_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageReadWrite, BindKind::StorageReadWrite];

/// Quantise `rows` rows of `k` fp32 values of `x` to E4M3 with one scale per row per 128 elements and push the step: the
/// activation operand of the FP8 tensor-core GEMM. Returns the bytes (`rows * k / 4` words) and the scales
/// (`rows * k / 128` floats). `None` when the device declines the kernel or the window is not one it takes (`k` a multiple of 128,
/// the window 16-byte aligned).
pub fn quantize_e4m3_rows(gpu: &Gpu, steps: &mut Vec<Step>, x: &Operand, rows: u32, k: u32) -> Option<(DeviceBuffer, DeviceBuffer)> {
    let elems = u64::from(rows) * u64::from(k);
    if rows == 0 || !k.is_multiple_of(128) || elems > u64::from(u32::MAX) {
        return None;
    }
    // Every byte and every scale is written, so the scratch is not cleared.
    let q = gpu.storage_uninit(elems.div_ceil(4));
    let s = gpu.storage_uninit(elems / 128);
    quantize_e4m3_rows_into(gpu, steps, x, rows, k, &q, &s)?;
    Some((q, s))
}

/// [`quantize_e4m3_rows`] into the first `rows` rows of buffers the caller holds (`q`: `rows * k / 4` words or more, `s`:
/// `rows * k / 128` scales or more): the rows of a round a fused kernel did not quantise itself. `None` as there.
pub fn quantize_e4m3_rows_into(gpu: &Gpu, steps: &mut Vec<Step>, x: &Operand, rows: u32, k: u32, q: &DeviceBuffer, s: &DeviceBuffer) -> Option<()> {
    let elems = u64::from(rows) * u64::from(k);
    if rows == 0 || !k.is_multiple_of(128) || elems > u64::from(u32::MAX) || !x.range.0.is_multiple_of(4) {
        return None;
    }
    let kernel = kernels_cuda::get("quant_e4m3_128")?;
    let id = gpu.native_kernel(kernel, QUANT_E4M3_BINDINGS)?;
    let step = gpu.step_native_sliced(id, &[x.buf, q, s], &[(x.range.0, elems), (0, 0), (0, 0)], &[rows, k], kernel.blocks_for(1, elems as u32))?;
    steps.push(operand_prep(step, kernel));
    Some(())
}

/// [`quantize_e4m3_rows`] with ONE scale per row instead of one per 128 elements (`quant_e4m3_row`): the activation operand of the NVFP4
/// tensor-core GEMM. Returns the bytes (`rows * k / 4` words) and the scales (`rows` floats). `None` when the device declines the
/// kernel or the window is not one it takes (`k` a multiple of 128, the window 16-byte aligned).
pub fn quantize_e4m3_row_scaled(gpu: &Gpu, steps: &mut Vec<Step>, x: &Operand, rows: u32, k: u32) -> Option<(DeviceBuffer, DeviceBuffer)> {
    let elems = u64::from(rows) * u64::from(k);
    if rows == 0 || !k.is_multiple_of(128) || elems > u64::from(u32::MAX) || !x.range.0.is_multiple_of(4) {
        return None;
    }
    let kernel = kernels_cuda::get("quant_e4m3_row")?;
    let id = gpu.native_kernel(kernel, QUANT_E4M3_BINDINGS)?;
    let q = gpu.storage_uninit(elems.div_ceil(4));
    let s = gpu.storage_uninit(u64::from(rows));
    let step = gpu.step_native_sliced(id, &[x.buf, &q, &s], &[(x.range.0, elems), (0, 0), (0, 0)], &[rows, k], rows)?;
    steps.push(operand_prep(step, kernel));
    Some((q, s))
}

/// Bindings of `silu_mul_quant_e4m3_128`: params, gate rows, up rows, the fp32 product, the E4M3 bytes, the scales.
const SILU_MUL_QUANT_E4M3_BINDINGS: &[BindKind] =
    &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite, BindKind::StorageReadWrite, BindKind::StorageReadWrite];

/// Whether [`silu_mul_quantize_e4m3_rows`] runs for `rows` rows of `k` on this device: a caller that stores its inputs in
/// the bf16 form asks first, because only this kernel reads them.
pub fn silu_mul_quantize_e4m3_serves(gpu: &Gpu, rows: u32, k: u32) -> bool {
    let elems = u64::from(rows) * u64::from(k);
    rows > 0 && k.is_multiple_of(128) && elems <= u64::from(u32::MAX) && kernels_cuda::get("silu_mul_quant_e4m3_128").is_some_and(|kernel| gpu.native_kernel(kernel, SILU_MUL_QUANT_E4M3_BINDINGS).is_some())
}

/// `silu(gate) * up` of two `[rows, k]` buffers (`input` says whether their elements are fp32 or bf16 - the FP8 GEMM's
/// bf16 output) quantised to E4M3 in the same pass ([`quantize_e4m3_rows`] of the product, without reading it back):
/// pushes the step and returns the bytes and scales. The fp32 product is stored into `product` when one is given, which a
/// consumer of the fp32 rows (an adapter, a backward) needs; without it the pass writes 4 bytes an element less.
/// `None` when the device declines the kernel or the shape is not one it takes (`k` a multiple of 128).
pub fn silu_mul_quantize_e4m3_rows(gpu: &Gpu, steps: &mut Vec<Step>, gate: &DeviceBuffer, up: &DeviceBuffer, input: crate::ActPrecision, product: Option<&DeviceBuffer>, rows: u32, k: u32) -> Option<(DeviceBuffer, DeviceBuffer)> {
    silu_mul_quantize_e4m3_strided(gpu, steps, gate, up, input, product, rows, k, k, 0)
}

/// [`silu_mul_quantize_e4m3_rows`] over the two halves of ONE `[rows, 2 k]` product, gate columns first (the output of a
/// fused gate|up weight): the pass reads them in place, and its result equals the dense pair's over the halves copied apart.
pub fn silu_mul_quantize_e4m3_gate_up(gpu: &Gpu, steps: &mut Vec<Step>, gate_up: &DeviceBuffer, input: crate::ActPrecision, product: Option<&DeviceBuffer>, rows: u32, k: u32) -> Option<(DeviceBuffer, DeviceBuffer)> {
    silu_mul_quantize_e4m3_strided(gpu, steps, gate_up, gate_up, input, product, rows, k, 2 * k, k)
}

/// The kernel's one launch: element `c` of row `r` of the gate is `gate[r * stride + c]` and of the up
/// `up[r * stride + up_offset + c]` (a dense pair is stride `k`, offset 0).
#[allow(clippy::too_many_arguments)]
fn silu_mul_quantize_e4m3_strided(gpu: &Gpu, steps: &mut Vec<Step>, gate: &DeviceBuffer, up: &DeviceBuffer, input: crate::ActPrecision, product: Option<&DeviceBuffer>, rows: u32, k: u32, stride: u32, up_offset: u32) -> Option<(DeviceBuffer, DeviceBuffer)> {
    let elems = u64::from(rows) * u64::from(k);
    // Every element offset the pass computes is a 64-bit one; the alignment of its 16-byte accesses is the stride's and the offset's.
    if rows == 0 || !k.is_multiple_of(128) || elems > u64::from(u32::MAX) || !stride.is_multiple_of(8) || !up_offset.is_multiple_of(8) || u64::from(up_offset) + u64::from(k) > u64::from(stride) {
        return None;
    }
    let kernel = kernels_cuda::get("silu_mul_quant_e4m3_128")?;
    let id = gpu.native_kernel(kernel, SILU_MUL_QUANT_E4M3_BINDINGS)?;
    // Every byte and every scale is written, so the scratch is not cleared.
    let q = gpu.storage_uninit(elems.div_ceil(4));
    let s = gpu.storage_uninit(elems / 128);
    let flags = u32::from(product.is_some()) | if input == crate::ActPrecision::Bf16 { 2 } else { 0 };
    // Without a product the binding is still required; it aliases the bytes the pass writes anyway and is never stored to.
    let step = gpu.step_native(id, &[gate, up, product.unwrap_or(&q), &q, &s], &[rows, k, flags, stride, up_offset], kernel.blocks_for(1, elems as u32))?;
    // The portable `silu_mul`; the E4M3 rows are what the float-reading FP8 product takes as it is.
    steps.push(priced(step, vec![portable("silu_mul", vec![rows * k], rows * k)]));
    Some((q, s))
}

/// One portable dispatch a native helper is priced as.
fn portable(kernel: &'static str, params: Vec<u32>, threads: u32) -> backend_api::PortableDispatch {
    backend_api::PortableDispatch { kernel: kernel.into(), params, threads }
}

/// `step` (named, unpriced) priced as the portable `work` it replaces.
fn priced(step: Step, work: Vec<backend_api::PortableDispatch>) -> Step {
    match step.priced_as(work) {
        Some(priced) => priced,
        None => step,
    }
}

/// `concat_split` taking the query values (`half` 0) or the gates (`half` 1) of `rows` rows of `heads` heads of
/// `head_dim` out of the interleaved query projection, as `model::gqa_mixer::qkv_prepare_query` dispatches it.
fn query_half_split(rows: u32, heads: u32, head_dim: u32, half: u32) -> backend_api::PortableDispatch {
    portable("concat_split", vec![rows * heads, 2, 1, half, 1, head_dim], rows * heads * head_dim)
}

/// Bindings of `gate_mul_quant_e4m3_128`: params, the attention output, the query projection's output (the gate is read in
/// place), the fp32 product, the E4M3 bytes, the scales.
const GATE_MUL_QUANT_E4M3_BINDINGS: &[BindKind] =
    &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite, BindKind::StorageReadWrite, BindKind::StorageReadWrite];

/// Whether [`gate_mul_quantize_e4m3_rows`] runs for `rows` rows of `k` with heads of `head_dim` on this device.
pub fn gate_mul_quantize_e4m3_serves(gpu: &Gpu, rows: u32, k: u32, head_dim: u32) -> bool {
    let elems = u64::from(rows) * u64::from(k);
    rows > 0
        && head_dim > 0
        && head_dim.is_multiple_of(128)
        && k.is_multiple_of(head_dim)
        && 2 * elems <= u64::from(u32::MAX)
        && kernels_cuda::get("gate_mul_quant_e4m3_128").is_some_and(|kernel| gpu.native_kernel(kernel, GATE_MUL_QUANT_E4M3_BINDINGS).is_some())
}

/// `ctx * sigmoid(gate)` of a gated attention layer quantised to E4M3 in one pass: `ctx` is `[rows, k]`, `q_full` the query
/// projection's `[rows, 2 k]` output whose heads interleave `head_dim` query values and `head_dim` gate values (the gate is
/// read in place). Pushes the step and returns the bytes and scales; the fp32 product is stored into `product` when one is
/// given (an adapter or a backward reads it). `None` when the device declines or the shape is not one it takes.
pub fn gate_mul_quantize_e4m3_rows(gpu: &Gpu, steps: &mut Vec<Step>, ctx: &DeviceBuffer, q_full: &DeviceBuffer, product: Option<&DeviceBuffer>, rows: u32, k: u32, head_dim: u32) -> Option<(DeviceBuffer, DeviceBuffer)> {
    if !gate_mul_quantize_e4m3_serves(gpu, rows, k, head_dim) {
        return None;
    }
    let elems = u64::from(rows) * u64::from(k);
    let kernel = kernels_cuda::get("gate_mul_quant_e4m3_128")?;
    let id = gpu.native_kernel(kernel, GATE_MUL_QUANT_E4M3_BINDINGS)?;
    // Every byte and every scale is written, so the scratch is not cleared.
    let q = gpu.storage_uninit(elems.div_ceil(4));
    let s = gpu.storage_uninit(elems / 128);
    let step = gpu.step_native(id, &[ctx, q_full, product.unwrap_or(&q), &q, &s], &[rows, k, u32::from(product.is_some()), head_dim], kernel.blocks_for(1, elems as u32))?;
    // The gates the portable front half splits out of the query projection (this pass reads them in place), and the
    // portable gate `sigmoid` then `mul` (`model::gqa_mixer::gate_ctx`); the E4M3 rows are the FP8 product's to take.
    let n = rows * k;
    steps.push(priced(step, vec![query_half_split(rows, k / head_dim, head_dim, 1), portable("sigmoid", vec![n], n), portable("mul", vec![n], n)]));
    Some((q, s))
}

/// Bindings of `gqa_qk_prep`: params, the query projection, the key projection, the two gains, the two rotation tables, the
/// normalised and rotated query and key.
const GQA_QK_PREP_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageReadWrite,
];

/// Bindings of `qkv_split`: params, the fused product, four outputs.
const QKV_SPLIT_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageReadWrite, BindKind::StorageReadWrite, BindKind::StorageReadWrite, BindKind::StorageReadWrite];

/// The widths of one row of a gated attention layer's fused q|k|v product: `[q: heads x (hd values, hd gates) | k | v]`.
#[derive(Clone, Copy, Debug)]
pub struct QkvRow {
    pub rows: u32,
    /// Query values a row (`n_heads * head_dim`); the query projection is twice that.
    pub q_dim: u32,
    pub head_dim: u32,
    /// Key (and value) width a row.
    pub kv_dim: u32,
}

/// What [`qkv_split_rows`] hands back.
#[derive(Clone)]
pub enum QkvParts {
    /// `q_full` as the unfused projection writes it (value and gate interleaved by head), `k`, `v`.
    Interleaved { q_full: DeviceBuffer, k: DeviceBuffer, v: DeviceBuffer },
    /// The query values and the gates apart (what two `concat_split` launches make), `k`, `v`.
    Split { q_value: DeviceBuffer, q_gate: DeviceBuffer, k: DeviceBuffer, v: DeviceBuffer },
}

/// Whether [`qkv_split_rows`] runs for `row` on this device.
pub fn qkv_split_serves(gpu: &Gpu, row: &QkvRow) -> bool {
    let width = 2 * u64::from(row.q_dim) + 2 * u64::from(row.kv_dim);
    row.rows > 0
        && row.head_dim > 0
        && row.q_dim.is_multiple_of(row.head_dim)
        && [row.q_dim, row.head_dim, row.kv_dim].iter().all(|n| n.is_multiple_of(4))
        && u64::from(row.rows) * width <= u64::from(u32::MAX)
        && kernels_cuda::get("qkv_split").is_some_and(|kernel| gpu.native_kernel(kernel, QKV_SPLIT_BINDINGS).is_some())
}

/// The `[rows, 2 q_dim + 2 kv_dim]` product of a fused q|k|v weight taken apart in one launch into dense buffers, bit for
/// bit its elements: `deinterleave` also separates the query heads' values from their gates. `None` when the device declines
/// or the shape is not served (nothing is pushed).
pub fn qkv_split_rows(gpu: &Gpu, steps: &mut Vec<Step>, product: &DeviceBuffer, row: &QkvRow, deinterleave: bool) -> Option<QkvParts> {
    if !qkv_split_serves(gpu, row) {
        return None;
    }
    let kernel = kernels_cuda::get("qkv_split")?;
    let id = gpu.native_kernel(kernel, QKV_SPLIT_BINDINGS)?;
    let QkvRow { rows, q_dim, head_dim, kv_dim } = *row;
    let (rows64, q64, kv64) = (u64::from(rows), u64::from(q_dim), u64::from(kv_dim));
    // Every element of every output is written.
    let parts = if deinterleave {
        QkvParts::Split { q_value: gpu.storage_uninit(rows64 * q64), q_gate: gpu.storage_uninit(rows64 * q64), k: gpu.storage_uninit(rows64 * kv64), v: gpu.storage_uninit(rows64 * kv64) }
    } else {
        QkvParts::Interleaved { q_full: gpu.storage_uninit(rows64 * 2 * q64), k: gpu.storage_uninit(rows64 * kv64), v: gpu.storage_uninit(rows64 * kv64) }
    };
    let elems = rows * (2 * q_dim + 2 * kv_dim);
    let params = [rows, q_dim, head_dim, kv_dim, u32::from(deinterleave)];
    let step = match &parts {
        // (The fourth output is unwritten here; a binding must still be a buffer of its own.)
        QkvParts::Interleaved { q_full, k, v } => gpu.step_native(id, &[product, q_full, k, v, &gpu.storage_uninit(1)], &params, kernel.blocks_for(1, elems))?,
        QkvParts::Split { q_value, q_gate, k, v } => gpu.step_native(id, &[product, q_value, q_gate, k, v], &params, kernel.blocks_for(1, elems))?,
    };
    // The portable path multiplies q, k and v apart, so the layout copy alone has no counterpart; the query's values and
    // gates taken apart are its two `concat_split` launches.
    let heads = q_dim / head_dim;
    let work = if deinterleave { vec![query_half_split(rows, heads, head_dim, 0), query_half_split(rows, heads, head_dim, 1)] } else { Vec::new() };
    steps.push(priced(step, work));
    Some(parts)
}

const QK_NORM_ROPE_BINDINGS: &[BindKind] = &[BindKind::Uniform, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageRead, BindKind::StorageReadWrite];

/// The rows of a dense attention layer's query or key heads (see [`qk_norm_rope`]).
#[derive(Clone, Copy, Debug)]
pub struct QkNormRopeShape {
    /// Tokens; each has its own position.
    pub tokens: u32,
    /// Heads a token carries.
    pub heads: u32,
    pub head_dim: u32,
    pub rms_eps: f32,
    /// The rotary base (theta).
    pub rope_base: f32,
}

/// `out` = every head of `x` (`[tokens * heads, head_dim]`) RMS-normed with the gain `w` and rotated half-split by its token's
/// position (`positions[token]`): the portable `qknorm_rope_fused`'s contract and its bits, with the angles computed once
/// for four heads of a token. Pushes the step and returns `true`; `false`, nothing pushed, when the device declines or the
/// shape is not served (an odd head width or one past 256).
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope(gpu: &Gpu, steps: &mut Vec<Step>, shape: &QkNormRopeShape, x: &DeviceBuffer, w: &DeviceBuffer, positions: &DeviceBuffer, out: &DeviceBuffer) -> bool {
    let QkNormRopeShape { tokens, heads, head_dim, rms_eps, rope_base } = *shape;
    if !qk_norm_rope_serves(shape) {
        return false;
    }
    let rows = u64::from(tokens) * u64::from(heads);
    let Some(kernel) = kernels_cuda::get("qknorm_rope_rows") else {
        return false;
    };
    let Some(id) = gpu.native_kernel(kernel, QK_NORM_ROPE_BINDINGS) else {
        return false;
    };
    let rows = rows as u32;
    let params = vec![rows, heads, head_dim, rms_eps.to_bits(), rope_base.to_bits()];
    // A block is four heads of one token.
    let blocks = tokens * kernel.blocks_for(1, heads);
    let Some(step) = gpu.step_native(id, &[x, w, positions, out], &params, blocks) else {
        return false;
    };
    steps.push(priced(step, vec![portable("qknorm_rope_fused", params.clone(), rows)]));
    true
}

const QK_NORM_ROPE_QK_BINDINGS: &[BindKind] = &[
    BindKind::Uniform,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
    BindKind::StorageRead,
    BindKind::StorageRead,
    BindKind::StorageReadWrite,
];

/// [`qk_norm_rope`] over a layer's query (`shape`, `q`) and key (`k_heads` heads of `k`) of the same tokens in one launch:
/// `q` and `k` are `(x, w, out)`. The bits of the two separate calls. `false`, nothing pushed, where either is not served.
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_pair(gpu: &Gpu, steps: &mut Vec<Step>, shape: &QkNormRopeShape, k_heads: u32, q: [&DeviceBuffer; 3], k: [&DeviceBuffer; 3], positions: &DeviceBuffer) -> bool {
    let QkNormRopeShape { tokens, heads, head_dim, rms_eps, rope_base } = *shape;
    if !qk_norm_rope_serves(shape) || k_heads == 0 || !qk_norm_rope_serves(&QkNormRopeShape { heads: k_heads, ..*shape }) {
        return false;
    }
    let Some(kernel) = kernels_cuda::get("qknorm_rope_qk") else {
        return false;
    };
    let Some(id) = gpu.native_kernel(kernel, QK_NORM_ROPE_QK_BINDINGS) else {
        return false;
    };
    let rows = tokens * heads;
    let params = vec![rows, heads, head_dim, rms_eps.to_bits(), rope_base.to_bits(), k_heads];
    let blocks = tokens * (kernel.blocks_for(1, heads) + kernel.blocks_for(1, k_heads));
    let Some(step) = gpu.step_native(id, &[q[0], q[1], positions, q[2], k[0], k[1], k[2]], &params, blocks) else {
        return false;
    };
    let portable_of = |h: u32| portable("qknorm_rope_fused", vec![tokens * h, h, head_dim, rms_eps.to_bits(), rope_base.to_bits()], tokens * h);
    steps.push(priced(step, vec![portable_of(heads), portable_of(k_heads)]));
    true
}

/// Whether the native QK norm and rotation take `shape`: an even head width of at most 256, a 32-bit element count.
fn qk_norm_rope_serves(shape: &QkNormRopeShape) -> bool {
    let rows = u64::from(shape.tokens) * u64::from(shape.heads);
    shape.tokens > 0 && shape.heads > 0 && shape.head_dim > 0 && shape.head_dim.is_multiple_of(2) && shape.head_dim <= 256 && rows * u64::from(shape.head_dim) <= u64::from(u32::MAX)
}

/// The shape of a gated attention layer's front half over a block of rows (see [`gqa_qk_prepare`]).
#[derive(Clone, Copy, Debug)]
pub struct GqaQkShape {
    pub rows: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    /// Half the rotated width (`rope2d_partial`'s `half`).
    pub rotary_half: u32,
    pub rms_eps: f32,
}

/// Whether [`gqa_qk_prepare`] runs for `shape` on this device: heads of 256 and a rotated block that fits one.
pub fn gqa_qk_prepare_serves(gpu: &Gpu, shape: &GqaQkShape) -> bool {
    shape.rows > 0
        && shape.head_dim == 256
        && shape.n_heads > 0
        && shape.n_kv_heads > 0
        && shape.rotary_half <= shape.head_dim / 2
        && u64::from(shape.rows) * u64::from(shape.n_heads + shape.n_kv_heads) <= u64::from(u32::MAX) / 64
        && u64::from(shape.rows) * u64::from(shape.n_heads) * u64::from(2 * shape.head_dim) <= u64::from(u32::MAX)
        && kernels_cuda::get("gqa_qk_prep").is_some_and(|kernel| gpu.native_kernel(kernel, GQA_QK_PREP_BINDINGS).is_some())
}

/// The query and key of a gated attention layer, ready for the attention: `q_full` is the query projection's
/// `[rows, n_heads * 2 * head_dim]` output (per head the query values then the gate values), `k` the key projection's
/// `[rows, n_kv_heads * head_dim]`; each head is RMS-normed with its gain (`q_norm`, `k_norm`) and its first `2 * rotary_half`
/// channels rotated by row `r % rows` of `cos`/`sin`. Bit-identical to `concat_split`, `rmsnorm_rows` and `rope2d_partial` in
/// sequence, in one launch. Pushes the step and returns `(q, k)`; `None` when the device declines or the shape is not served.
#[allow(clippy::too_many_arguments)]
pub fn gqa_qk_prepare(gpu: &Gpu, steps: &mut Vec<Step>, shape: &GqaQkShape, q_full: &DeviceBuffer, k: &DeviceBuffer, q_norm: &DeviceBuffer, k_norm: &DeviceBuffer, cos: &DeviceBuffer, sin: &DeviceBuffer) -> Option<(DeviceBuffer, DeviceBuffer)> {
    if !gqa_qk_prepare_serves(gpu, shape) {
        return None;
    }
    let kernel = kernels_cuda::get("gqa_qk_prep")?;
    let id = gpu.native_kernel(kernel, GQA_QK_PREP_BINDINGS)?;
    let GqaQkShape { rows, n_heads, n_kv_heads, head_dim, rotary_half, rms_eps } = *shape;
    // Every channel of both outputs is written.
    let q_out = gpu.storage_uninit(u64::from(rows) * u64::from(n_heads * head_dim));
    let k_out = gpu.storage_uninit(u64::from(rows) * u64::from(n_kv_heads * head_dim));
    let heads = rows * (n_heads + n_kv_heads);
    let step = gpu.step_native(id, &[q_full, k, q_norm, k_norm, cos, sin, &q_out, &k_out], &[rows, n_heads, n_kv_heads, head_dim, rotary_half, rms_eps.to_bits(), rows], kernel.blocks_for(1, heads))?;
    // `model::gqa_mixer::qkv_prepare_query` up to the gates: the query values split out, the two QK norms, the two partial
    // rotations (`model::block::rope2d_partial_fwd`'s uniform).
    let rope = |heads: u32| portable("rope2d_partial", vec![rows, heads, rotary_half, heads * head_dim, 0, rows, crate::f(1.0), head_dim], rows * heads * rotary_half);
    let norm = |heads: u32| portable("rmsnorm", vec![head_dim, rows * heads, rms_eps.to_bits()], rows * heads);
    steps.push(priced(step, vec![query_half_split(rows, n_heads, head_dim, 0), norm(n_heads), norm(n_kv_heads), rope(n_heads), rope(n_kv_heads)]));
    Some((q_out, k_out))
}

impl LibraryGemmProvider {
    /// The provider for serving on `gpu` under `precision`, reading the backend's own
    /// availability answer. Logs the decision once per process.
    pub fn for_gpu(gpu: &Gpu, precision: GemmPrecision) -> LibraryGemmProvider {
        Self::for_workload(gpu, precision, Workload::Serving)
    }

    /// The provider for training on `gpu` under `precision`. Where the device has no tensor cores the path is
    /// [`GemmPath::Fp32Fma`], and `gpu` and every handle shared from it afterwards run the fp32 training GEMMs as
    /// [`crate::Fp32Gemm::Fma`]: the one place a training build's arithmetic is decided.
    pub fn for_training(gpu: &Gpu, precision: GemmPrecision) -> LibraryGemmProvider {
        Self::for_workload(gpu, precision, Workload::Training)
    }

    fn for_workload(gpu: &Gpu, precision: GemmPrecision, workload: Workload) -> LibraryGemmProvider {
        // The pinned reference tier never asks the backend: probing loads the
        // library and binds a handle, which a model that will not use it (every
        // inference build) should not pay for.
        let unavailable = if precision == GemmPrecision::Fp32Reference { None } else { gpu.library_gemm_unavailable() };
        Self::with_probe_for(gpu, precision, workload, unavailable)
    }

    /// [`Self::for_gpu`] with the backend's availability answer supplied: how a
    /// test simulates a missing library or a too-old device.
    pub fn with_probe(gpu: &Gpu, precision: GemmPrecision, library_unavailable: Option<String>) -> LibraryGemmProvider {
        Self::with_probe_for(gpu, precision, Workload::Serving, library_unavailable)
    }

    fn with_probe_for(gpu: &Gpu, precision: GemmPrecision, workload: Workload, library_unavailable: Option<String>) -> LibraryGemmProvider {
        let mut path = decide(precision, workload, gpu.caps().arch.compute_capability, library_unavailable);
        if workload == Workload::Training {
            // The handle follows the path, in both directions: a build pinned to the reference tier after an
            // automatic one on the same handle runs the bit-exact kernels again.
            let fused = matches!(path, GemmPath::Fp32Fma { .. });
            gpu.set_fp32_gemm(if fused { crate::Fp32Gemm::Fma } else { crate::Fp32Gemm::Reference });
            if let GemmPath::Fp32Fma { reason } = &path {
                // The claim is only as good as the handle's kernels: a backend that cannot compile them keeps the reference.
                if !gpu.offers_fp32_fma() {
                    gpu.set_fp32_gemm(crate::Fp32Gemm::Reference);
                    path = GemmPath::Fp32Kernels { reason: format!("the fused-multiply-add kernels are not offered on this device ({reason})") };
                }
            }
        }
        // A pinned reference tier is a choice, not a finding: it must not use
        // up the once-per-process report of what the device can do.
        if precision != GemmPrecision::Fp32Reference {
            report_once(&path, precision);
        }
        let tf32 = path == GemmPath::Bf16TensorCore;
        LibraryGemmProvider { path, tf32, reference: precision == GemmPrecision::Fp32Reference, shared_casts: None }
    }

    /// The arithmetic the fp32 training GEMMs run under this provider's path: what a model sets on the other handles
    /// it dispatches through ([`Gpu::set_fp32_gemm`]).
    pub fn fp32_arithmetic(&self) -> crate::Fp32Gemm {
        if matches!(self.path, GemmPath::Fp32Fma { .. }) { crate::Fp32Gemm::Fma } else { crate::Fp32Gemm::Reference }
    }

    /// Round the fp32 activation of every product into one bf16 scratch per size, reused by every later product of
    /// that size, instead of a fresh scratch per recorded product (which a recorded tape keeps alive: a layer stack
    /// then holds one rounded copy of each activation per layer, forward and backward). Sound where the steps of
    /// everything recorded through this provider run in submission order on one stream: the scratch is written by
    /// the step right before the product that reads it, so a later product of the same size cannot overwrite it
    /// first. Clones made after this call share the scratch.
    pub fn share_product_casts(&mut self) {
        self.shared_casts.get_or_insert_with(Default::default);
    }

    /// The bf16 rounding of `x` (`count` values) a product reads right after: the shared scratch of its size when
    /// [`Self::share_product_casts`] is on, else a new one. `None` as [`cast_bf16`]; nothing is pushed then.
    fn product_cast(&self, gpu: &Gpu, steps: &mut Vec<Step>, x: &Operand, count: u64) -> Option<DeviceBuffer> {
        let Some(shared) = &self.shared_casts else { return cast_bf16(gpu, steps, x, count) };
        if !casts_bf16(count, x) {
            return None;
        }
        let words = count.div_ceil(2);
        let scratch = shared.lock().unwrap_or_else(|e| e.into_inner()).entry(words).or_insert_with(|| gpu.storage_uninit(words)).clone();
        cast_bf16_into(gpu, steps, x, count, &scratch)?;
        Some(scratch)
    }

    /// Whether [`Self::share_product_casts`] is on.
    pub fn shares_product_casts(&self) -> bool {
        self.shared_casts.is_some()
    }

    /// The path this provider was assigned.
    pub fn path(&self) -> &GemmPath {
        &self.path
    }

    /// Whether this provider will take requests at all (the device runs the
    /// tensor-core path); a caller preparing an operand for it checks first.
    pub fn is_active(&self) -> bool {
        self.path == GemmPath::Bf16TensorCore
    }

    /// Whether the exact fp32 reference tier was pinned: gradient checks and parity gates pin it, and
    /// every native tensor-core kernel of the same pass (attention included) is then declined too.
    pub fn is_reference_pinned(&self) -> bool {
        self.reference
    }

    /// Whether fp32-stored weights take the TF32 tensor-core products
    /// ([`Self::forward_tf32`], [`Self::dx_tf32`]).
    pub fn tf32_enabled(&self) -> bool {
        self.tf32
    }

    /// Decode `elems` weights of an NF4 window (`packed`: eight codes a word;
    /// `scales`: one fp32 per 32 weights, both bound at their ranges) into a new
    /// bf16 buffer and push the step. The result is a whole-buffer bf16 weight
    /// for [`Self::forward`] / [`Self::dx`], valid until the step has run.
    /// `None` when the device declines the decode kernel or the window is not a
    /// whole number of 32-weight groups. [`Self::dequant_bf16`] with the NF4 format.
    pub fn dequant_nf4(&self, gpu: &Gpu, steps: &mut Vec<Step>, packed: &Operand, scales: &Operand, elems: u64) -> Option<DeviceBuffer> {
        if !elems.is_multiple_of(32) || elems > u32::MAX as u64 || !self.can_dequant_bf16(1, elems as u32) {
            return None;
        }
        let unused = Operand { buf: packed.buf, range: (0, 0) };
        let window = Dequant {
            format: DecodeFormat::Nf4,
            codes: Operand { buf: packed.buf, range: packed.range },
            scales: Operand { buf: scales.buf, range: scales.range },
            sub_scales: Operand { buf: unused.buf, range: unused.range },
            super_scales: Operand { buf: unused.buf, range: unused.range },
            row0: 0,
            rows: 1,
            k: elems as u32,
            block: 1,
            global: 1.0,
        };
        // The decode kernel writes every word, so the clear `storage` would add is skipped.
        let out = gpu.storage_uninit(elems / 2);
        self.dequant_bf16(gpu, steps, &window, &out).then_some(out)
    }

    /// Whether [`Self::dequant_bf16`] takes a window of `rows` rows of width `k`: the device runs the
    /// tensor-core path, `k` is a multiple of 8 and the bf16 window fits the scratch cap.
    pub fn can_dequant_bf16(&self, rows: u32, k: u32) -> bool {
        let elems = rows as u64 * k as u64;
        self.is_active() && elems > 0 && k.is_multiple_of(8) && elems * 2 <= MAX_SCRATCH_BYTES
    }

    /// Decode rows `row0 .. row0 + rows` of a packed weight of any tier ([`DecodeFormat`]) into `out`, a
    /// bf16 buffer of at least `rows * k / 2` words, and push the step: the operand a tensor-core GEMM
    /// reads in place of the packed bytes. The caller owns `out`, so a loop over row tiles reuses one
    /// scratch whatever the size of the tensor. `false` (nothing pushed) when [`Self::can_dequant_bf16`]
    /// says no or the device declines the kernel.
    pub fn dequant_bf16(&self, gpu: &Gpu, steps: &mut Vec<Step>, d: &Dequant, out: &DeviceBuffer) -> bool {
        if !self.can_dequant_bf16(d.rows, d.k) {
            return false;
        }
        let elems = d.rows as u64 * d.k as u64;
        let Some(kernel) = kernels_cuda::get("weight_dequant_bf16") else { return false };
        let Some(id) = gpu.native_kernel(kernel, DEQUANT_BINDINGS) else { return false };
        let params = [d.format as u32, d.row0, d.rows, d.k, d.block, d.k.div_ceil(d.block.max(1)), d.k.div_ceil(32).div_ceil(2), d.k.div_ceil(256), d.global.to_bits()];
        let step = gpu.step_native_sliced(
            id,
            &[d.codes.buf, d.scales.buf, d.sub_scales.buf, d.super_scales.buf, out],
            &[d.codes.range, d.scales.range, d.sub_scales.range, d.super_scales.range, (0, 0)],
            &params,
            kernel.blocks_for(1, (elems / 8) as u32),
        );
        match step {
            Some(step) => {
                // The portable tile decode (`weight_decode` at the uniform `model::ops::tiled` dispatches it with).
                let decode = portable("weight_decode", params[1..].to_vec(), d.rows * d.k);
                steps.push(priced(step, vec![decode]));
                true
            }
            None => false,
        }
    }

    /// `y[m, n] = x[m, k] @ W[n, k]^T` for a bf16 `w`, with the activation
    /// rounded to bf16. `false` (nothing pushed) when this device runs the fp32
    /// kernels or the shape is outside what the library path takes.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(&self, gpu: &Gpu, steps: &mut Vec<Step>, x: &Operand, w: &Operand, y: &Operand, m: u32, n: u32, k: u32) -> bool {
        self.forward_with(gpu, steps, ActSource::Fp32(x), w, y, m, n, k)
    }

    /// [`Self::forward`] over an activation already rounded to bf16 by
    /// [`Self::cast_bf16`] (several linears reading one activation share the cast).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_bf16(&self, gpu: &Gpu, steps: &mut Vec<Step>, x: &DeviceBuffer, w: &Operand, y: &Operand, m: u32, n: u32, k: u32) -> bool {
        self.forward_with(gpu, steps, ActSource::Bf16(x), w, y, m, n, k)
    }

    /// Whether [`Self::forward_bf16`] takes `y[m, n] = x[m, k] @ W^T` with the weight bound from word `w_offset`
    /// (output from word 0): what a caller asks before it writes an activation only that product can read.
    pub fn forward_bf16_serves(&self, m: u32, n: u32, k: u32, w_offset: u64) -> bool {
        self.is_active() && Self::eligible(&Self::forward_gemm(m, n, k), (m, k), w_offset, 0)
    }

    /// Row-major `y = x W^T` as the column-major `y^T[n, m] = W[k, n]^T x^T[k, m]`.
    fn forward_gemm(m: u32, n: u32, k: u32) -> LibraryGemm {
        LibraryGemm {
            trans_a: true,
            trans_b: false,
            m: n,
            n: m,
            k,
            lda: k,
            ldb: k,
            ldc: n,
            a: LibraryDtype::Bf16,
            b: LibraryDtype::Bf16,
            c: LibraryDtype::F32,
            alpha: 1.0,
            beta: 0.0,
            batch: 1,
            stride_a: 0,
            stride_b: 0,
            stride_c: 0,
            tf32: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with(&self, gpu: &Gpu, steps: &mut Vec<Step>, x: ActSource, w: &Operand, y: &Operand, m: u32, n: u32, k: u32) -> bool {
        let gemm = Self::forward_gemm(m, n, k);
        self.product(gpu, steps, x, (m, k), w, y, gemm)
    }

    /// `y[m, n] = x[m, k] @ W[n, k]^T` with fp32 `x` and fp32 `W` multiplied as TF32 on tensor cores
    /// (binary32 accumulation, binary32 output); nothing is copied or cast. `false` (nothing pushed)
    /// unless [`Self::tf32_enabled`] and the operands are 16-byte aligned.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tf32(&self, gpu: &Gpu, steps: &mut Vec<Step>, x: &Operand, w: &Operand, y: &Operand, m: u32, n: u32, k: u32) -> bool {
        // Row-major `y = x W^T` is column-major `y^T[n, m] = W[k, n]^T x^T[k, m]`.
        let gemm = Self::tf32_product(true, m, n, k, k, k, n, 0.0);
        self.tf32_step(gpu, steps, &gemm, &[w, x, y])
    }

    /// `dx[m, k] (+)= dy[m, n] @ W[n, k]` as [`Self::forward_tf32`] multiplies; `accumulate` adds to `dx`.
    #[allow(clippy::too_many_arguments)]
    pub fn dx_tf32(&self, gpu: &Gpu, steps: &mut Vec<Step>, dy: &Operand, w: &Operand, dx: &Operand, m: u32, n: u32, k: u32, accumulate: bool) -> bool {
        // Row-major `dx = dy W` is column-major `dx^T[k, m] = W[k, n] dy^T[n, m]`.
        let gemm = Self::tf32_product(false, m, k, n, k, n, k, if accumulate { 1.0 } else { 0.0 });
        self.tf32_step(gpu, steps, &gemm, &[w, dy, dx])
    }

    /// `dw[n, k] (+)= dy[m, n]^T @ x[m, k]` as [`Self::forward_tf32`] multiplies: the weight gradient of a
    /// linear, fp32 in and out, TF32 on the tensor cores; `accumulate` adds to `dw`.
    #[allow(clippy::too_many_arguments)]
    pub fn dw_tf32(&self, gpu: &Gpu, steps: &mut Vec<Step>, dy: &Operand, x: &Operand, dw: &Operand, m: u32, n: u32, k: u32, accumulate: bool) -> bool {
        // Row-major `dw = dy^T x` is column-major `dw^T[k, n] = x[k, m] dy[n, m]^T` (x and dy as stored are
        // column-major `[k, m]` and `[n, m]`).
        let mut gemm = Self::tf32_product(false, n, k, m, k, n, k, if accumulate { 1.0 } else { 0.0 });
        gemm.trans_b = true;
        self.tf32_step(gpu, steps, &gemm, &[x, dy, dw])
    }

    /// A strided batch of row-major fp32 products `C[i] = alpha . A[i] B[i]^T` on tensor cores as TF32 (binary32
    /// accumulation): `A[i]` is `m x k`, `B[i]` is `n x k`, `C[i]` is `m x n`, and entry `i` of each operand starts
    /// `stride` elements after the first. Attention's `Q K^T` over heads, whose operands are slices of one fused
    /// `[rows, 3 * d]` buffer, is this with `lda == ldb == 3 * d` and a stride of one head. `false` (nothing pushed)
    /// when the device runs no TF32 products or an operand is not 16-byte aligned.
    pub fn bmm_nt_tf32(&self, gpu: &Gpu, steps: &mut Vec<Step>, a: &Operand, b: &Operand, c: &Operand, shape: &BatchedProduct) -> bool {
        // Row-major `C = A B^T` is column-major `C^T[n, m] = B[k, n]^T A[k, m]`.
        let mut gemm = Self::tf32_product(true, shape.m, shape.n, shape.k, shape.ldb, shape.lda, shape.ldc, 0.0);
        Self::batch(&mut gemm, shape, shape.stride_b, shape.stride_a);
        self.tf32_step(gpu, steps, &gemm, &[b, a, c])
    }

    /// [`Self::bmm_nt_tf32`] for `C[i] = alpha . A[i] B[i]` with `B[i]` of shape `k x n`: attention's `P V`.
    pub fn bmm_nn_tf32(&self, gpu: &Gpu, steps: &mut Vec<Step>, a: &Operand, b: &Operand, c: &Operand, shape: &BatchedProduct) -> bool {
        // Row-major `C = A B` is column-major `C^T[n, m] = B[n, k] A[k, m]`.
        let mut gemm = Self::tf32_product(false, shape.m, shape.n, shape.k, shape.ldb, shape.lda, shape.ldc, 0.0);
        Self::batch(&mut gemm, shape, shape.stride_b, shape.stride_a);
        self.tf32_step(gpu, steps, &gemm, &[b, a, c])
    }

    fn batch(gemm: &mut LibraryGemm, shape: &BatchedProduct, stride_a: i64, stride_b: i64) {
        gemm.batch = shape.batch;
        gemm.alpha = shape.alpha;
        gemm.stride_a = stride_a;
        gemm.stride_b = stride_b;
        gemm.stride_c = shape.stride_c;
    }

    /// The column-major product of `forward_tf32`/`dx_tf32`: `C[rows, cols] = op(A) B` over `depth`.
    #[allow(clippy::too_many_arguments)]
    fn tf32_product(trans_a: bool, cols: u32, rows: u32, depth: u32, lda: u32, ldb: u32, ldc: u32, beta: f32) -> LibraryGemm {
        LibraryGemm {
            trans_a,
            trans_b: false,
            m: rows,
            n: cols,
            k: depth,
            lda,
            ldb,
            ldc,
            a: LibraryDtype::F32,
            b: LibraryDtype::F32,
            c: LibraryDtype::F32,
            alpha: 1.0,
            beta,
            batch: 1,
            stride_a: 0,
            stride_b: 0,
            stride_c: 0,
            tf32: true,
        }
    }

    /// `y[m, n] = x[m, k] @ W[n, k]^T` as [`Self::forward_tf32`] multiplies, but in binary32 throughout
    /// (`CUBLAS_COMPUTE_32F`): the vendor library's product for fp32 operands that must stay fp32 (weights stored
    /// fp32 and gated against an fp32 reference), on the CUDA cores. `false` (nothing pushed) unless the library is
    /// active and the operands are 16-byte aligned.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_f32(&self, gpu: &Gpu, steps: &mut Vec<Step>, x: &Operand, w: &Operand, y: &Operand, m: u32, n: u32, k: u32) -> bool {
        let mut gemm = Self::tf32_product(true, m, n, k, k, k, n, 0.0);
        gemm.tf32 = false;
        self.is_active() && self.library_step(gpu, steps, &gemm, &[w, x, y])
    }

    /// `y[m, n] (+)= x[m, k] @ W[n, k]^T` in binary32 throughout over strided views: row `i` of `x` starts `ldx`
    /// elements after row `i - 1` (likewise `ldw`, `ldy`), so a product can read every `j`-th block of a wider
    /// tensor - a convolution's tap `j` as a slice of its weight, a shifted window of its input - without a copy.
    /// `accumulate` adds to `y`. `false` (nothing pushed) unless the library is active and the operands are 16-byte
    /// aligned.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_f32_strided(&self, gpu: &Gpu, steps: &mut Vec<Step>, x: &Operand, ldx: u32, w: &Operand, ldw: u32, y: &Operand, ldy: u32, m: u32, n: u32, k: u32, accumulate: bool) -> bool {
        let mut gemm = Self::tf32_product(true, m, n, k, ldw, ldx, ldy, if accumulate { 1.0 } else { 0.0 });
        gemm.tf32 = false;
        self.is_active() && self.library_step(gpu, steps, &gemm, &[w, x, y])
    }

    /// `dx[m, k] (+)= dy[m, n] @ W[n, k]` in binary32 throughout, as [`Self::forward_f32`] multiplies.
    #[allow(clippy::too_many_arguments)]
    pub fn dx_f32(&self, gpu: &Gpu, steps: &mut Vec<Step>, dy: &Operand, w: &Operand, dx: &Operand, m: u32, n: u32, k: u32, accumulate: bool) -> bool {
        let mut gemm = Self::tf32_product(false, m, k, n, k, n, k, if accumulate { 1.0 } else { 0.0 });
        gemm.tf32 = false;
        self.is_active() && self.library_step(gpu, steps, &gemm, &[w, dy, dx])
    }

    /// `dw[n, k] (+)= dy[m, n]^T @ x[m, k]` in binary32 throughout, as [`Self::forward_f32`] multiplies.
    #[allow(clippy::too_many_arguments)]
    pub fn dw_f32(&self, gpu: &Gpu, steps: &mut Vec<Step>, dy: &Operand, x: &Operand, dw: &Operand, m: u32, n: u32, k: u32, accumulate: bool) -> bool {
        let mut gemm = Self::tf32_product(false, n, k, m, k, n, k, if accumulate { 1.0 } else { 0.0 });
        gemm.trans_b = true;
        gemm.tf32 = false;
        self.is_active() && self.library_step(gpu, steps, &gemm, &[x, dy, dw])
    }

    fn tf32_step(&self, gpu: &Gpu, steps: &mut Vec<Step>, gemm: &LibraryGemm, ops: &[&Operand; 3]) -> bool {
        self.tf32 && self.library_step(gpu, steps, gemm, ops)
    }

    /// One fp32-operand library product, or `false` when a dimension is empty or a sub-range is not 16-byte aligned.
    fn library_step(&self, gpu: &Gpu, steps: &mut Vec<Step>, gemm: &LibraryGemm, ops: &[&Operand; 3]) -> bool {
        // Sub-ranges must stay 16-byte aligned (4 words), as for the bf16 products.
        if ![gemm.m, gemm.n, gemm.k].iter().all(|&d| d > 0) || !ops.iter().all(|o| o.range.0.is_multiple_of(4)) {
            return false;
        }
        match gpu.step_library_gemm(gemm, &[ops[0].buf, ops[1].buf, ops[2].buf], &[ops[0].range, ops[1].range, ops[2].range]) {
            Some(step) => {
                steps.push(step);
                true
            }
            None => false,
        }
    }

    /// Round `count` fp32 values of `x` to a new bf16 buffer (the cast step is
    /// pushed), for [`Self::forward_bf16`]. `None` when the device declines.
    pub fn cast_bf16(&self, gpu: &Gpu, steps: &mut Vec<Step>, x: &Operand, count: u64) -> Option<DeviceBuffer> {
        if !self.is_active() {
            return None;
        }
        cast_bf16(gpu, steps, x, count)
    }

    /// `h = silu(gate) * up` and its bf16 rounding (the operand [`Self::forward_bf16`] reads) in one pass over
    /// `count` values: pushes the step and returns the bf16 buffer, with `h` (fp32) filled as `silu_mul` would.
    /// `None` when the device declines or `count` is not one the cast would take; nothing is pushed.
    pub fn silu_mul_bf16(&self, gpu: &Gpu, steps: &mut Vec<Step>, gate: &DeviceBuffer, up: &DeviceBuffer, h: &DeviceBuffer, count: u64) -> Option<DeviceBuffer> {
        if !self.is_active() || count == 0 || !count.is_multiple_of(ALIGN_ELEMS as u64) || count * 2 > MAX_SCRATCH_BYTES {
            return None;
        }
        let kernel = kernels_cuda::get("silu_mul_bf16")?;
        let id = gpu.native_kernel(kernel, SILU_MUL_BF16_BINDINGS)?;
        let bf16 = gpu.storage_uninit(count.div_ceil(2)); // the kernel writes every value, as `cast_bf16` does
        let step = gpu.step_native_sliced(id, &[gate, up, h, &bf16], &[(0, 0); 4], &[count as u32], kernel.blocks_for(1, count as u32))?;
        // The portable `silu_mul`; its bf16 rounding is a cast.
        steps.push(priced(step, vec![portable("silu_mul", vec![count as u32], count as u32)]));
        Some(bf16)
    }

    /// [`Self::silu_mul_bf16`] for a product whose only reader is the bf16 GEMM: writes the bf16 operand and no fp32 `h`.
    pub fn silu_mul_to_bf16(&self, gpu: &Gpu, steps: &mut Vec<Step>, gate: &DeviceBuffer, up: &DeviceBuffer, count: u64) -> Option<DeviceBuffer> {
        if !self.is_active() || count == 0 || !count.is_multiple_of(ALIGN_ELEMS as u64) || count * 2 > MAX_SCRATCH_BYTES {
            return None;
        }
        let kernel = kernels_cuda::get("silu_mul_to_bf16")?;
        let id = gpu.native_kernel(kernel, SILU_MUL_TO_BF16_BINDINGS)?;
        let bf16 = gpu.storage_uninit(count.div_ceil(2)); // every value is written
        let step = gpu.step_native_sliced(id, &[gate, up, &bf16], &[(0, 0); 3], &[count as u32], kernel.blocks_for(1, count as u32))?;
        steps.push(priced(step, vec![portable("silu_mul", vec![count as u32], count as u32)]));
        Some(bf16)
    }

    /// `dx[m, k] (+)= dy[m, n] @ W[n, k]` for a bf16 `w`, with `dy` rounded to
    /// bf16; `accumulate` adds to the existing `dx`. Same `false` contract as
    /// [`Self::forward`].
    #[allow(clippy::too_many_arguments)]
    pub fn dx(&self, gpu: &Gpu, steps: &mut Vec<Step>, dy: &Operand, w: &Operand, dx: &Operand, m: u32, n: u32, k: u32, accumulate: bool) -> bool {
        // Row-major `dx = dy W` is column-major `dx^T[k, m] = W[k, n] dy^T[n, m]`.
        let gemm = LibraryGemm {
            trans_a: false,
            trans_b: false,
            m: k,
            n: m,
            k: n,
            lda: k,
            ldb: n,
            ldc: k,
            a: LibraryDtype::Bf16,
            b: LibraryDtype::Bf16,
            c: LibraryDtype::F32,
            alpha: 1.0,
            beta: if accumulate { 1.0 } else { 0.0 },
            batch: 1,
            stride_a: 0,
            stride_b: 0,
            stride_c: 0,
            tf32: false,
        };
        self.product(gpu, steps, ActSource::Fp32(dy), (m, n), w, dx, gemm)
    }

    /// Whether [`Self::product`] takes `gemm` over an activation of `act_dims` (`(rows, cols)`) with the weight and the
    /// output bound from the word offsets `w_offset` and `out_offset`.
    fn eligible(gemm: &LibraryGemm, act_dims: (u32, u32), w_offset: u64, out_offset: u64) -> bool {
        let (rows, cols) = act_dims;
        [gemm.m, gemm.n, gemm.k].iter().all(|&d| d > 0)
            // Only the bf16 operands need 16-byte rows; the fp32 output may have any
            // row length (the ragged last window of a vocabulary-tiled head does).
            && [gemm.lda, gemm.ldb].iter().all(|&d| d.is_multiple_of(ALIGN_ELEMS))
            && cols.is_multiple_of(ALIGN_ELEMS)
            && rows as u64 * cols as u64 * 2 <= MAX_SCRATCH_BYTES
            // Bound sub-ranges must keep every operand 16-byte aligned (4 words).
            && [w_offset, out_offset].iter().all(|o| o.is_multiple_of(4))
    }

    /// Run `gemm` over the weight (its `A`), the activation rounded to bf16 (its
    /// `B`) and `out`.
    #[allow(clippy::too_many_arguments)]
    fn product(&self, gpu: &Gpu, steps: &mut Vec<Step>, act: ActSource, act_dims: (u32, u32), w: &Operand, out: &Operand, gemm: LibraryGemm) -> bool {
        if !self.is_active() {
            return false;
        }
        if !Self::eligible(&gemm, act_dims, w.range.0, out.range.0) {
            return false;
        }
        let count = act_dims.0 as u64 * act_dims.1 as u64;
        let mut prep = Vec::new();
        let scratch = match act {
            ActSource::Fp32(x) => match self.product_cast(gpu, &mut prep, x, count) {
                Some(b) => b,
                None => return false,
            },
            ActSource::Bf16(b) => b.clone(),
        };
        let Some(gemm_step) = gpu.step_library_gemm(&gemm, &[w.buf, &scratch, out.buf], &[w.range, (0, 0), out.range]) else {
            return false;
        };
        steps.append(&mut prep);
        steps.push(gemm_step);
        true
    }
}

/// Where a product's activation operand comes from.
enum ActSource<'a> {
    /// fp32 values to round to a bf16 scratch.
    Fp32(&'a Operand<'a>),
    /// A bf16 buffer an earlier [`LibraryGemmProvider::cast_bf16`] produced.
    Bf16(&'a DeviceBuffer),
}

/// A row-major fp32 product `C[m, n] = alpha * op(A) * op(B) + beta * C` for
/// [`LibraryGemmProvider::gemm_f32`]: `op(A)` is `m x k` (stored `[m, k]`, or
/// `[k, m]` when `trans_a`), `op(B)` is `k x n` (stored `[k, n]`, or `[n, k]`
/// when `trans_b`).
#[derive(Clone, Copy, Debug)]
pub struct F32Product {
    /// Rows of `C`.
    pub m: u32,
    /// Columns of `C`.
    pub n: u32,
    /// The reduction length.
    pub k: u32,
    /// `A` is stored transposed.
    pub trans_a: bool,
    /// `B` is stored transposed.
    pub trans_b: bool,
    /// Scale of the product.
    pub alpha: f32,
    /// Scale of the existing `C`: 0 overwrites, 1 accumulates.
    pub beta: f32,
    /// Round both operands to TF32 (10 mantissa bits) and run on tensor cores, accumulating in fp32. Off: no
    /// operand is rounded and the product runs on the fp32 CUDA cores.
    pub tf32: bool,
}

impl LibraryGemmProvider {
    /// A row-major fp32 product with fp32 accumulation: the small low-rank
    /// products of a LoRA adapter, whose serial kernels were the training
    /// step's second-largest cost. Operands are rounded only when
    /// [`F32Product::tf32`] asks for the tensor cores. `false` (nothing
    /// pushed) when this device runs the fp32 kernels.
    pub fn gemm_f32(&self, gpu: &Gpu, steps: &mut Vec<Step>, a: &Operand, b: &Operand, c: &Operand, p: F32Product) -> bool {
        if !self.is_active() || p.m == 0 || p.n == 0 || p.k == 0 {
            return false;
        }
        // Row-major `C = op(A) op(B)` is column-major `C^T = op(B)^T op(A)^T`: the
        // library's first operand is `B`, its second `A`, and a row-major
        // matrix is its column-major transpose with the row length as stride.
        let gemm = LibraryGemm {
            trans_a: p.trans_b,
            trans_b: p.trans_a,
            m: p.n,
            n: p.m,
            k: p.k,
            lda: if p.trans_b { p.k } else { p.n },
            ldb: if p.trans_a { p.m } else { p.k },
            ldc: p.n,
            a: LibraryDtype::F32,
            b: LibraryDtype::F32,
            c: LibraryDtype::F32,
            alpha: p.alpha,
            beta: p.beta,
            batch: 1,
            stride_a: 0,
            stride_b: 0,
            stride_c: 0,
            tf32: p.tf32,
        };
        match gpu.step_library_gemm(&gemm, &[b.buf, a.buf, c.buf], &[b.range, a.range, c.range]) {
            Some(step) => {
                steps.push(step);
                true
            }
            None => false,
        }
    }
}

static REPORTED: AtomicBool = AtomicBool::new(false);

/// Log the chosen path the first time any device decides one: info for the
/// automatic choice, a warning when the tensor-core tier was asked for by name
/// and the device cannot run it.
fn report_once(path: &GemmPath, precision: GemmPrecision) {
    if REPORTED.swap(true, Ordering::Relaxed) {
        return;
    }
    match (path, precision) {
        (GemmPath::Bf16TensorCore, _) => tracing::info!("gemm path: bf16 tensor cores through the vendor library (fp32 accumulation)"),
        (GemmPath::Fp32Kernels { reason }, GemmPrecision::Bf16TensorCore) => {
            tracing::warn!(%reason, "gemm path: the bf16 tensor-core tier was requested but is unavailable; using the fp32 kernels")
        }
        (GemmPath::Fp32Kernels { reason }, _) => tracing::info!(%reason, "gemm path: fp32 kernels"),
        (GemmPath::Fp32Fma { reason }, _) => tracing::info!(%reason, "gemm path: fp32 fused multiply-add kernels, split over the card (training)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOPPER: Option<(u32, u32)> = Some((9, 0));

    #[test]
    fn a_capable_device_with_the_library_takes_the_tensor_core_path() {
        assert_eq!(decide(GemmPrecision::Auto, Workload::Serving, HOPPER, None), GemmPath::Bf16TensorCore);
        assert_eq!(decide(GemmPrecision::Bf16TensorCore, Workload::Serving, HOPPER, None), GemmPath::Bf16TensorCore);
    }

    /// Each reason the library path is unavailable lands on the fp32 kernels,
    /// with that reason reported, for the automatic tier and the named one.
    #[test]
    fn every_missing_capability_falls_back_with_its_reason() {
        for precision in [GemmPrecision::Auto, GemmPrecision::Bf16TensorCore] {
            let missing_lib = decide(precision, Workload::Serving, HOPPER, Some("no usable cuBLAS".to_string()));
            assert!(matches!(&missing_lib, GemmPath::Fp32Kernels { reason } if reason.contains("cuBLAS")), "{missing_lib:?}");
            let old = decide(precision, Workload::Serving, Some((7, 5)), Some("compute capability 7.5 is below the 8.0 bf16 tensor-core floor".to_string()));
            assert!(matches!(&old, GemmPath::Fp32Kernels { reason } if reason.contains("7.5")), "{old:?}");
            let no_cuda = decide(precision, Workload::Serving, None, None);
            assert!(matches!(&no_cuda, GemmPath::Fp32Kernels { reason } if reason.contains("no CUDA")), "{no_cuda:?}");
        }
    }

    #[test]
    fn the_reference_tier_pins_fp32_even_on_a_capable_device() {
        assert!(matches!(decide(GemmPrecision::Fp32Reference, Workload::Serving, HOPPER, None), GemmPath::Fp32Kernels { .. }));
    }

    /// A training build on a CUDA device without the tensor-core library runs the fused-multiply-add kernels and names
    /// why; everything else keeps the path it had: serving stays on the bit-exact kernels, the reference tier is pinned,
    /// a non-CUDA backend has no such kernels and a capable device takes the tensor cores.
    #[test]
    fn training_without_the_library_takes_the_fused_kernels_and_only_then() {
        const PASCAL: Option<(u32, u32)> = Some((6, 1));
        let floor = || Some("compute capability 6.1 is below the 8.0 bf16 tensor-core floor".to_string());
        for precision in [GemmPrecision::Auto, GemmPrecision::Bf16TensorCore] {
            let path = decide(precision, Workload::Training, PASCAL, floor());
            assert!(matches!(&path, GemmPath::Fp32Fma { reason } if reason.contains("6.1")), "{path:?}");
            assert!(matches!(decide(precision, Workload::Serving, PASCAL, floor()), GemmPath::Fp32Kernels { .. }));
            assert!(matches!(decide(precision, Workload::Training, None, None), GemmPath::Fp32Kernels { .. }));
            assert_eq!(decide(precision, Workload::Training, HOPPER, None), GemmPath::Bf16TensorCore);
        }
        assert!(matches!(decide(GemmPrecision::Fp32Reference, Workload::Training, PASCAL, floor()), GemmPath::Fp32Kernels { .. }));
    }

    /// On a backend with no library (every one but CUDA) a request is answered
    /// `false` and pushes nothing, so the caller runs its fp32 kernels.
    #[test]
    fn a_backend_without_the_library_declines_every_request() {
        let gpu = crate::testgpu::dev(&[]);
        if gpu.kind() == "cuda" {
            return; // this box's test device is the CUDA backend; covered by the device test
        }
        let provider = LibraryGemmProvider::for_gpu(&gpu, GemmPrecision::Auto);
        assert!(matches!(provider.path(), GemmPath::Fp32Kernels { .. }));
        let buf = gpu.storage(1024);
        let op = Operand { buf: &buf, range: (0, 0) };
        let mut steps = Vec::new();
        assert!(!provider.forward(&gpu, &mut steps, &op, &op, &op, 8, 8, 8));
        assert!(steps.is_empty(), "a declined request pushes no step");
    }
}
