// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements memory-bounded training over quantized
// checkpoints for its clients. If your team needs expertise in running
// forward, input-gradient and weight-gradient products over packed weights
// with tensor cores and a scratch budget that does not grow with the model,
// you can procure our services by sending an email to info@swedishembedded.com.

//! The quantized-execution contract of [`Ops`]: for EVERY [`Weight`] tier a forward product
//! `Y = X W^T`, an input gradient `dX = dY W` and a weight gradient `dW = dY^T X` in a chosen gradient
//! dtype, through one path.
//!
//! # Contract
//!
//! * A tier that is not dense (`F16`, `I8`, `Q4`, `NF4`, `KQuant`, `FP8`, `Micro`) is multiplied by
//!   decoding a TILE of its rows to f32 (`weight_decode`, one kernel for all tiers, see
//!   `kernels::template::weight_decode_variants`) and running the dense product on the tile through the
//!   same entry points an f32 weight takes: the vendor-library TF32 tensor-core GEMM on a device that has
//!   it, the portable WGSL kernels elsewhere. The decoded values equal the host decode exactly.
//! * The scratch is at most [`Ops::tile_budget_bytes`] of decoded f32 plus one `[m, tile]` product tile,
//!   chosen from the budget and `k` by [`tile_rows`], never from the size of the tensor: a weight larger
//!   than the budget is processed in several tiles of one reused scratch. Nothing here allocates a
//!   full-size copy of a quantized weight.
//! * `BF16` and `F32` are dense: their own kernels and library paths (`matmul_rows`, `matmul_dx_rows`) are the
//!   same contract with nothing to decode. NF4 is a tile-decoded tier like the rest.
//! * The weight gradient does not read the weight at all (`dW = dY^T X`); its shape comes from the weight
//!   and its dtype ([`GradDtype`]) from the caller. An fp32 gradient is one GEMM into the caller's buffer;
//!   a bf16 gradient is computed per row tile into a bounded fp32 scratch and added with round to nearest
//!   even ([`Ops::weight_grad`]).
//! * The kernel path is a function of operand formats, shape and device capabilities only
//!   ([`plan_linear`]): no model-crate conditional picks a kernel.

use gpu_core::{DeviceBuffer, Step};
use kernels::template::DecodeFormat;

use super::*;
use crate::fp8::Fp8Format;

/// Decoded-f32 scratch one tile of a quantized product may use unless the caller asks otherwise.
pub const DEFAULT_TILE_BUDGET_BYTES: u64 = 256 << 20;

/// The dtype a weight gradient is accumulated into: fp32 (one word per element) or bf16 (two per word,
/// `crate::half::pack_bf16`'s layout, accumulated with round to nearest even). One type with the training
/// precision descriptors of `paramstore`.
pub use paramstore::precision::GradDtype;

/// The padding entry of a distinct-id list: the embedding-gradient kernels skip it.
pub const UNIQ_PAD: u32 = u32::MAX;

/// The distinct values of `ids`, ascending, padded with [`UNIQ_PAD`] to `capacity` entries: the `uniq` list of an
/// [`EmbeddingGrad`] whose dispatch must keep one shape from batch to batch (a recorded tape passes `capacity` as
/// `n_uniq`). Panics when `ids` holds more distinct values than `capacity`, or holds the padding value itself.
pub fn uniq_padded(ids: &[u32], capacity: usize) -> Vec<u32> {
    let mut v = ids.to_vec();
    v.sort_unstable();
    v.dedup();
    assert!(v.len() <= capacity, "uniq_padded: {} distinct ids for a list of {capacity}", v.len());
    assert!(v.last() != Some(&UNIQ_PAD), "uniq_padded: id {UNIQ_PAD} is the padding value, not a token");
    v.resize(capacity, UNIQ_PAD);
    v
}

/// One embedding-table gradient: `dw[uniq[u], :] += sum_{n : tokens[n] == uniq[u]} d_x[n, :]` over the `n_rows`
/// looked-up tokens, into `dw` (`[rows, width]`) stored as `grad`. `uniq` holds the `n_uniq` distinct token ids
/// (`model::block::uniq_u32` or [`uniq_padded`] of the same ids, which must all be present: a missing one's gradient
/// is dropped; [`UNIQ_PAD`] entries are skipped), so the cost is `distinct * width * n_rows` whatever the table's row
/// count.
pub struct EmbeddingGrad<'a> {
    pub tokens: &'a DeviceBuffer,
    pub uniq: &'a DeviceBuffer,
    pub n_uniq: u32,
    pub d_x: &'a DeviceBuffer,
    pub n_rows: u32,
    pub width: u32,
    pub dw: &'a DeviceBuffer,
    pub grad: GradDtype,
}

/// How a product against a weight runs, decided from formats, shapes and the device alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearPlan {
    /// The tier has a float-read kernel (or library path) of its own.
    Native,
    /// Decode `tile_rows` rows at a time to a scratch and run the dense product on each tile.
    TileDecode {
        /// Rows decoded per tile; the last tile may be shorter.
        tile_rows: u32,
        /// The scratch holds bf16 (the vendor-library tensor-core product reads it, half the bytes of
        /// f32); otherwise f32, read by the TF32 tensor-core product or the portable kernels.
        bf16: bool,
    },
}

/// The plan for a product over `rows` rows of a `k`-wide weight of `tier` under a scratch `budget_bytes`;
/// `bf16_scratch` says the device can decode this tier to bf16 for the library GEMM
/// ([`gpu_core::provider::library::LibraryGemmProvider::can_dequant_bf16`]).
///
/// `F32` and `BF16` are dense and keep their kernels and library paths. Every other tier - NF4 included -
/// decodes tiles.
pub fn plan_linear(tier: Dtype, rows: u32, k: u32, budget_bytes: u64, bf16_scratch: bool) -> LinearPlan {
    match tier {
        Dtype::F32 | Dtype::BF16 => LinearPlan::Native,
        _ => LinearPlan::TileDecode { tile_rows: tile_rows(rows, k, budget_bytes, if bf16_scratch { 2 } else { 4 }), bf16: bf16_scratch },
    }
}

/// Rows of a `k`-wide decoded tile of `elem_bytes` per element that fit `budget_bytes`, at least 1 and at
/// most `rows`.
pub fn tile_rows(rows: u32, k: u32, budget_bytes: u64, elem_bytes: u64) -> u32 {
    let fit = budget_bytes / (elem_bytes * k.max(1) as u64);
    fit.clamp(1, rows.max(1) as u64) as u32
}

/// Weights of a layer decoded to bf16 once and shared by every product of the open scope
/// ([`Ops::decoded_weights`]); keyed by the weight's code buffer and the window decoded.
#[derive(Default)]
pub(super) struct DecodedWeights {
    /// Open scopes (they nest: the outermost owns the cache).
    depth: u32,
    windows: std::collections::HashMap<(usize, u32, u32, u32), DeviceBuffer>,
}

/// The temporaries of the tiled products, one reused buffer per role. A tile is decoded and multiplied in
/// consecutive steps of one recording, and the work of an [`Ops`] is submitted in the order it is built, so the
/// next product's decode into the same buffer is ordered after this product's read of it. Allocating them per
/// call instead would make one recorded forward over a quantized model hold a decoded tile for every linear at
/// once - about the model's own size in f32 - and drop it all when the recording does.
#[derive(Clone, Copy)]
pub(super) enum Scratch {
    /// The decoded f32 tile of a weight.
    DecodeF32,
    /// The decoded bf16 tile of a weight.
    DecodeBf16,
    /// One `[m, tile]` product tile (a forward's output tile, or an input gradient's `dy` tile).
    ProductTile,
    /// The Walsh-rotated activation rows of a rotated-codebook product (`[m, kpad]`); in the A8 mode the int8 lanes of
    /// those rows, four to a word.
    Rotated,
    /// The per-group scales of the int8 rotated activations of an A8 rotated-codebook product.
    ActScales,
}

/// The buffers of [`Scratch`], each with its size in words; grown on demand, never shrunk.
#[derive(Default)]
pub(super) struct ScratchBuffers([Option<(u64, DeviceBuffer)>; 5]);

/// The scope in which [`Ops`] decodes a frozen quantized weight once however many products read it; dropping
/// the outermost guard releases the decoded copies.
#[must_use = "the decoded weights are released when this guard drops"]
pub struct DecodedWeightsScope<'a> {
    ops: &'a Ops,
}

impl Drop for DecodedWeightsScope<'_> {
    fn drop(&mut self) {
        let mut d = self.ops.decoded.lock().unwrap_or_else(|e| e.into_inner());
        d.depth -= 1;
        if d.depth == 0 {
            d.windows.clear();
        }
    }
}

impl Ops {
    /// Open a scope in which a quantized weight that the library product reads through a bf16 decode (a
    /// whole-weight window) is decoded the first time and reused by every later product of the scope.
    ///
    /// A training layer reads each frozen weight several times: the forward, the rebuild of its activations in
    /// the backward and the input gradient, and the MLP once per row chunk. Without a scope each read decodes
    /// again (a visible share of a W8K step at 27B width); with one a layer decodes each
    /// weight once per pass for the scratch of its largest consumers (a layer's weights in bf16, under 1 GB).
    ///
    /// The contract is the caller's: the weights do not change while a scope is open (a frozen base never does;
    /// an optimizer step belongs outside), and a scope is opened around work that is submitted in the order it
    /// is built, so a decode is on the stream before the products that read it. Scopes nest.
    pub fn decoded_weights(&self) -> DecodedWeightsScope<'_> {
        self.decoded.lock().unwrap_or_else(|e| e.into_inner()).depth += 1;
        DecodedWeightsScope { ops: self }
    }

    /// The reused buffer of `role`, at least `words` long. A larger request replaces it; a recording that
    /// already bound the old one keeps it alive until it drops.
    fn scratch(&self, role: Scratch, words: u64) -> DeviceBuffer {
        let mut held = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        match &held.0[role as usize] {
            Some((have, buf)) if *have >= words => buf.clone(),
            _ => {
                let buf = self.gpu.storage_uninit(words);
                held.0[role as usize] = Some((words, buf.clone()));
                buf
            }
        }
    }

    /// The bf16 decode of rows `first .. first + count` of `w` for the open scope: cached when it was decoded
    /// before, otherwise the decode step is pushed into `s` and the result cached. `None` outside a scope or
    /// when the device declines the decode (nothing pushed).
    fn scoped_decode_bf16(&self, s: &mut Vec<Step>, w: &Weight, first: u32, count: u32) -> Option<DeviceBuffer> {
        if self.decoded.lock().unwrap_or_else(|e| e.into_inner()).depth == 0 {
            return None;
        }
        let key = (self.decode_planes(w)[0].alloc_id() as usize, first, count, w.k());
        if let Some(hit) = self.decoded.lock().unwrap_or_else(|e| e.into_inner()).windows.get(&key) {
            return Some(hit.clone());
        }
        let out = self.gpu.storage_uninit(count as u64 * w.k() as u64 / 2);
        if !self.decode_tile_bf16(s, w, first, count, &out) {
            return None;
        }
        self.decoded.lock().unwrap_or_else(|e| e.into_inner()).windows.insert(key, out.clone());
        Some(out)
    }
}

impl Weight {
    /// The `weight_decode` format of this tier; `None` for `F32`, which is already dense.
    pub fn decode_format(&self) -> Option<DecodeFormat> {
        Some(match self {
            Weight::F32 { .. } => return None,
            Weight::BF16 { .. } => DecodeFormat::Bf16,
            Weight::F16 { .. } => DecodeFormat::F16,
            Weight::I8 { .. } => DecodeFormat::I8,
            Weight::Q4 { .. } => DecodeFormat::Q4,
            Weight::NF4 { .. } => DecodeFormat::Nf4,
            Weight::FP8 { fmt: Fp8Format::E4M3, .. } => DecodeFormat::Fp8E4m3,
            Weight::FP8 { fmt: Fp8Format::E5M2, .. } => DecodeFormat::Fp8E5m2,
            Weight::Micro { kind: MicroScaled::Nvfp4, .. } => DecodeFormat::Nvfp4,
            Weight::Micro { kind: MicroScaled::Mxfp4, .. } => DecodeFormat::Mxfp4,
            Weight::Micro { kind: MicroScaled::Mxfp8E4m3, .. } => DecodeFormat::Mxfp8E4m3,
            Weight::Micro { kind: MicroScaled::Mxfp8E5m2, .. } => DecodeFormat::Mxfp8E5m2,
            Weight::Cq { bits: 2, .. } => DecodeFormat::Cq2,
            Weight::Cq { bits: 3, .. } => DecodeFormat::Cq3,
            Weight::Cq { .. } => DecodeFormat::Cq4,
            Weight::KQuant { affine: true, bits: 4, .. } => DecodeFormat::KqAffine4,
            Weight::KQuant { affine: true, .. } => DecodeFormat::KqAffine8,
            Weight::KQuant { affine: false, bits: 8, group: 16, .. } => DecodeFormat::KqSym8,
            Weight::KQuant { bits, group, .. } => {
                panic!("Weight::KQuant bits={bits} group={group} has no tile decode: only Q4_K, Q5_K and Q6_K layouts are defined")
            }
        })
    }
}

/// Activation rows up to which a stored FP8 or NVFP4 weight is read by its own float-read GEMV kernel (decode batches)
/// instead of the tile decode: the weight's bytes are streamed once for all of the rows.
pub const GEMV_MAX_ROWS: u32 = 8;
/// The FP8 GEMV's row cap: it is decode-bound, and past two rows the tile decode feeding the bf16 tensor-core product reads
/// the weight once for all of the rows. Where there is no such tile product (`Ops::library_tile_product`) the GEMVs serve
/// up to [`GEMV_MAX_ROWS`].
const LIBRARY_GEMV_MAX_ROWS: u32 = 2;
/// The NVFP4 GEMV's row cap where the tensor-core product ([`Ops::nvfp4_mma`]) is offered: the register-blocked GEMV reads the
/// stored bytes once and takes 38 us for the decode token (17408 x 5120), the tensor-core product 55 us; from two rows the
/// product is faster (55 us against the GEMV's 70, and 56 us at eight rows where the GEMV takes 186 and the vendor library's
/// tile product 215; measured in `model/tests/qops_nvfp4_dense_shapes.rs`).
const NVFP4_GEMV_MAX_ROWS_WITH_MMA: u32 = 1;
/// The NVFP4 GEMV's row cap with the library present and no tensor-core product: the tile product first writes the whole weight
/// as bf16 (3.6 times the stored bytes) and reads it back, 215 us per 17408 x 5120 projection at every row count up to 256; the
/// staged GEMV takes 93 us at four rows and loses at eight.
const LIBRARY_NVFP4_GEMV_MAX_ROWS: u32 = 4;
/// Rows from which the NVFP4 product runs on the warpgroup GEMM ([`Ops::nvfp4_e4m3`]) instead of the `mma.sync` builds that decode in registers,
/// for a weight with at least [`NVFP4_WGMMA_FILL_TILES`] tiles of 128 rows (one tile a multiprocessor): the 17408 x 5120 gate/up projection takes
/// 53 us (E4M3 mma, 16 rows) against 112 (wgmma) and 118 against 106 at 32 rows, the LM head 614 against 1809 at 16 rows and 1455 against 960 at 32
/// (kernel times in `nvfp4_wgmma_native`).
const NVFP4_WGMMA_MIN_ROWS: u32 = 17;
/// A weight with fewer 128-row tiles (the 5120-row down projection has 40, a block a tile) leaves most multiprocessors idle at a few rows
/// and starts at [`NVFP4_WGMMA_MIN_ROWS_FEW_TILES`]: 75 us (E4M3 mma, 32 rows) against 117 (wgmma); past 32 rows the bf16 `mma` build takes 205 against 117 at 64.
const NVFP4_WGMMA_FILL_TILES: u32 = 96;
const NVFP4_WGMMA_MIN_ROWS_FEW_TILES: u32 = 33;

/// Activation rows up to which a dense bf16 weight is read by its own GEMV where the library's tensor-core tile product
/// ([`Ops::library_tile_product`]) is offered: the single decode token. The multi-row build is not competitive against it
/// (measured at eight rows: the library is three times faster). Without the tile product the GEMV serves every row count
/// up to [`GEMV_MAX_ROWS`]: the fallback is the portable skinny GEMM, which reads the weight at a few GB/s at the decode
/// shapes (`model/tests/it/qops_gemv_small_m.rs` measures both).
const LIBRARY_DENSE_GEMV_MAX_ROWS: u32 = 1;
/// Workgroups the GEMV grid aims at (about four per multiprocessor of a large GPU) and the most 4-row rounds one
/// workgroup walks.
const GEMV_TARGET_WORKGROUPS: u32 = 528;
const GEMV_MAX_ROUNDS: u32 = 16;

/// Activation rows up to which an int8-activation CQ product stays on the cooperative kernel.
const A8_COOPERATIVE_MAX_ROWS: u32 = 96;

/// The decode-regime product `y[yoff..][m, count] = x[xr0..][m, k] @ W[first..first + count]^T` of a stored FP8 (E4M3, block
/// or tensor scales), NVFP4, MXFP4 or MXFP8 (E4M3) weight by the float-read GEMV that reads the stored bytes once and decodes
/// them in registers (`matmul_fp8_gemv`, `matmul_nvfp4_gemv`, `matmul_mxfp4_gemv`, `matmul_mxfp8_gemv`, at the row capacity
/// that holds `m`; a native build of the same contract replaces one where `gpu_core::native_upgrade` measured it faster on
/// this device). The activations stay f32 and every decoded weight is exact, so the product is the f32 dot product of the
/// stored weight in the kernel's documented order. `None` (nothing to dispatch) when `m` is 0 or past [`GEMV_MAX_ROWS`], the
/// device runs no workgroup reductions (the CPU JIT), the weight's tier or shape is not one a kernel serves, or its kernel
/// is not registered ([`kernels::template::gemv_variants`]); the caller then takes another product.
#[allow(clippy::too_many_arguments)] // the product's operands, as `Ops::matmul_rows` takes them
pub fn stored_gemv_step(gpu: &gpu_core::Gpu, w: &Weight, rows: (u32, u32), x: &DeviceBuffer, xr0: u32, m: u32, y: &DeviceBuffer, yoff: u64) -> Option<Step> {
    let (first, count) = rows;
    let k = w.k();
    // The kernels reduce across lanes through workgroup memory and barriers; the CPU JIT cannot run them.
    if m == 0 || m > GEMV_MAX_ROWS || count == 0 || !gpu.caps().workgroup_reductions {
        return None;
    }
    // A workgroup covers 4 weight rows per round and amortises its decode table over `rpw` rounds, as many as keep
    // about 4 workgroups per multiprocessor busy: a tall weight (the LM head) walks many rounds, a short one few.
    let tiles = count.div_ceil(4);
    let rpw = (tiles / GEMV_TARGET_WORKGROUPS).clamp(1, GEMV_MAX_ROUNDS);
    let grid = gpu_core::Dispatch::Workgroups(tiles.div_ceil(rpw));
    // `y` is bound whole and the product's first word is a param (`y0`): a sub-range binding must start on a 256-byte
    // boundary, and a caller packing several products into one output (a grouped projection) starts them anywhere.
    let y0 = u32::try_from(yoff).ok().filter(|&y0| u64::from(y0) + u64::from(m) * u64::from(count) <= u64::from(u32::MAX))?;
    let kernel = |base: &str| gpu.kernel_index(&kernels::template::gemv_kernel_name(base, m));
    match w {
        Weight::FP8 { w: wb, s: sb, fmt: Fp8Format::E4M3, block, .. } if k.is_multiple_of(16) && block.is_multiple_of(16) => {
            let cb = k.div_ceil(*block);
            let params = [m, k, count, first, *block, cb, xr0, rpw, y0, 0, 0, 0];
            Some(gpu.dispatch(kernel("matmul_fp8_gemv")?, &[x, wb, sb, y], &params, grid))
        }
        Weight::Micro { w: wb, s: sb, kind: MicroScaled::Nvfp4, global, .. } if k.is_multiple_of(64) => {
            let params = [m, k, count, first, xr0, global.to_bits(), rpw, y0];
            Some(gpu.dispatch(kernel("matmul_nvfp4_gemv")?, &[x, wb, sb, y], &params, grid))
        }
        // MXFP4 has no global scale; a row's E8M0 scales start on a word when `k` is a multiple of 128.
        Weight::Micro { w: wb, s: sb, kind: MicroScaled::Mxfp4, .. } if k.is_multiple_of(128) => {
            let params = [m, k, count, first, xr0, 0, rpw, y0];
            Some(gpu.dispatch(kernel("matmul_mxfp4_gemv")?, &[x, wb, sb, y], &params, grid))
        }
        // MXFP8 has no global scale; a row's E8M0 scales start on a word when `k` is a multiple of 128. One round of
        // four rows a workgroup (the kernel keeps no decode table to amortise).
        Weight::Micro { w: wb, s: sb, kind: MicroScaled::Mxfp8E4m3, .. } if k.is_multiple_of(128) => {
            let params = [m, k, count, first, xr0, y0, 0, 0];
            Some(gpu.dispatch(kernel("matmul_mxfp8_gemv")?, &[x, wb, sb, y], &params, gpu_core::Dispatch::Workgroups(tiles)))
        }
        _ => None,
    }
}

impl Ops {
    /// `y[m, n] = act @ W^T` for a rotated-codebook weight, reading the stored indices in place: the activation
    /// groups are rotated once into a reused scratch (`cq_rotate`), then the selector's first candidate runs (the
    /// cooperative GEMV for few rows where the device has workgroup barriers, the barrier-free row-blocked product
    /// otherwise). The weight is never expanded. With [`crate::cq::CqActivations::A8`] the rotation also quantises each
    /// group to int8 and the integer variants of the same kernels run, on the same selector rule.
    pub(super) fn cq_product(&self, s: &mut Vec<Step>, w: &Weight, act: &Act, y: &DeviceBuffer, yoff: u64) {
        let Weight::Cq { w: codes, s: norms, book, n, k, bits } = w else { unreachable!("Ops::cq_product: not a CQ weight") };
        let (m, kpad) = (act.m, crate::cq::padded(*k as usize) as u32);
        let kernel = |name: &str| {
            self.gpu.kernel_index(name).unwrap_or_else(|| {
                panic!("Ops: kernel '{name}' is not registered on this Gpu -- products over CQ weights need model::ops::cq_kernels() in the kernel list")
            })
        };
        let a8 = self.cq_activations == crate::cq::CqActivations::A8;
        let groups = m * (kpad / crate::cq::GROUP as u32);
        // f32 mode: `[m, kpad]` rotated activations. A8 mode: the same rows as int8 (four lanes per word) and one scale per group.
        let rotated = self.scratch(Scratch::Rotated, if a8 { m as u64 * kpad as u64 / 4 } else { m as u64 * kpad as u64 });
        let scales = a8.then(|| self.scratch(Scratch::ActScales, groups as u64));
        let rotate_params = [m, *k, kpad, act.xr0];
        match (&scales, self.caps.workgroup_reductions) {
            // One workgroup per group: a few activation rows would otherwise leave the device on a handful of threads.
            (None, true) => s.push(self.gpu.dispatch(kernel("cq_rotate_wg"), &[&act.x, &rotated], &rotate_params, gpu_core::Dispatch::Workgroups(groups))),
            (None, false) => s.push(self.gpu.step(kernel("cq_rotate"), &[&act.x, &rotated], &rotate_params, groups)),
            (Some(scales), true) => s.push(self.gpu.dispatch(kernel("cq_rotate_a8_wg"), &[&act.x, &rotated, scales], &rotate_params, gpu_core::Dispatch::Workgroups(groups))),
            (Some(scales), false) => s.push(self.gpu.step(kernel("cq_rotate_a8"), &[&act.x, &rotated, scales], &rotate_params, groups)),
        }
        let shape = OpShape { m, n: *n, k: kpad, dtype: w.dtype() };
        let params = [m, kpad, *n, 0];
        let out = (yoff, m as u64 * *n as u64);
        let first = select::candidates(Op::MatMul, shape, &self.caps).first().copied().unwrap_or(KernelVariant::Reference);
        if let Some(scales) = &scales {
            // No dense A8 product exists (the weight would be expanded to f32 and the integer arithmetic lost), so the
            // many-row regime stays on the barrier-free kernel.
            // The dense product the selector offers from CQ_GEMV_MAX_ROWS rows has no int8 form: up to the range the
            // cooperative product was measured on (a decode batch) it stays on it, beyond it on the row-blocked kernel.
            let first = if first == KernelVariant::RegisterTiled && m <= A8_COOPERATIVE_MAX_ROWS { KernelVariant::WorkgroupPerOutput } else { first };
            let (name, grid) = match first {
                KernelVariant::WorkgroupPerOutput => (kernels::template::cq_a8_gemv_kernel_name(*bits, m), gpu_core::Dispatch::Workgroups(n.div_ceil(kernels::template::CQ_A8_GEMV_COLS) * m.div_ceil(kernels::template::GEMV_ROW_CAPACITIES[3]))),
                _ => (kernels::template::cq_a8_gemm_kernel_name(*bits), gpu_core::Dispatch::Threads(*n * m.div_ceil(kernels::template::CQ_GEMM_ROWS))),
            };
            s.push(self.gpu.dispatch_sliced(kernel(&name), &[&rotated, scales, codes, norms, book, y], &[WHOLE, WHOLE, WHOLE, WHOLE, WHOLE, out], &params, grid));
            return;
        }
        if first == KernelVariant::RegisterTiled {
            // Many rows: build the weight in the rotated domain (a lookup per stored index, no transform) and run
            // the dense GEMM against the rotated activations, which reads the weight once for all of the rows.
            let dense = self.scratch(Scratch::DecodeF32, *n as u64 * kpad as u64);
            let dequant = kernel(&kernels::template::cq_dequant_kernel_name(*bits));
            s.push(self.gpu.step(dequant, &[codes, norms, book, &dense], &[*n, kpad, 0, 0], *n * kpad));
            let rotated_act = self.act_f32(&rotated, 0, m, kpad);
            return self.matmul(s, &Weight::F32 { w: dense, n: *n, k: kpad }, &rotated_act, y, yoff);
        }
        let (name, grid) = match first {
            KernelVariant::WorkgroupPerOutput => (kernels::template::cq_gemv_kernel_name(*bits, m), gpu_core::Dispatch::Workgroups(n.div_ceil(kernels::template::CQ_GEMV_COLS) * m.div_ceil(kernels::template::GEMV_ROW_CAPACITIES[3]))),
            _ => (kernels::template::cq_gemm_kernel_name(*bits), gpu_core::Dispatch::Threads(*n * m.div_ceil(kernels::template::CQ_GEMM_ROWS))),
        };
        s.push(self.gpu.dispatch_sliced(kernel(&name), &[&rotated, codes, norms, book, y], &[WHOLE, WHOLE, WHOLE, WHOLE, out], &params, grid));
    }

    /// Whether a tile decode here feeds the vendor library's bf16 tensor-core product, the form the GEMV row caps hand
    /// over to. Without it (the library declines while a recording runs, the device is below its tensor-core floor, or
    /// the fp32 reference tier is pinned) the tile decode writes the whole weight out as f32 for the fp32 kernels at
    /// every row count, and the GEMV serves all of [`GEMV_MAX_ROWS`].
    pub(super) fn library_tile_product(&self) -> bool {
        !self.gpu.declines_library() && matches!(self.gemm.path(), gpu_core::provider::library::GemmPath::Bf16TensorCore)
    }

    /// The decode-regime product of an FP8 (E4M3, block or tensor scales), NVFP4, MXFP4 or MXFP8 (E4M3) weight against `act`'s few
    /// rows by the kernel that reads the stored bytes directly ([`stored_gemv_step`]). `false` when the weight, its shape, the row
    /// count or the registered kernels do not allow it; the caller then takes the tile decode.
    pub(super) fn small_m_gemv(&self, s: &mut Vec<Step>, w: &Weight, rows: (u32, u32), act: &Act, y: &DeviceBuffer, yoff: u64) -> bool {
        let max_rows = match w {
            Weight::Micro { kind: MicroScaled::Nvfp4, .. } if self.gpu.has_fused(gpu_core::Fused::MatmulNvfp4Mma8) => NVFP4_GEMV_MAX_ROWS_WITH_MMA,
            _ if !self.library_tile_product() => GEMV_MAX_ROWS,
            Weight::Micro { kind: MicroScaled::Nvfp4, .. } => LIBRARY_NVFP4_GEMV_MAX_ROWS,
            _ => LIBRARY_GEMV_MAX_ROWS,
        };
        if act.m > max_rows {
            return false;
        }
        match stored_gemv_step(&self.gpu, w, rows, &act.x, act.xr0, act.m, y, yoff) {
            Some(step) => {
                s.push(step);
                true
            }
            None => false,
        }
    }

    /// The grouped expert product of `bank` ([`MicroBank::grouped`]: `out[s, :] = W[expert(s)] @ x[s / xdiv, :]` for the slots
    /// `route` groups by expert, `x` holding `rows` rows) at this handle's arithmetic: on a tier that lets products round their
    /// operands (not [`GemmPrecision::Fp32Reference`]) an NVFP4 or MXFP8 bank runs on the bf16 tensor cores
    /// ([`gpu_core::Fused::MoeNvfp4GroupedMma`], [`gpu_core::Fused::MoeMxfp8GroupedMma`]: the weights decoded exactly, the
    /// activations rounded to bf16, f32 sums) where the device is offered the kernel; everything else is the bank's binary32
    /// kernel.
    #[allow(clippy::too_many_arguments)] // the bank product's own operands
    pub fn micro_grouped(&self, s: &mut Vec<Step>, bank: &MicroBank, x: &DeviceBuffer, rows: u32, route: &MicroRoute, out: &DeviceBuffer, xdiv: u32) -> Result<(), String> {
        let params = [route.tiles(), bank.k, bank.n, xdiv, route.ne];
        let which = match bank.kind {
            MicroScaled::Nvfp4 => Some(gpu_core::Fused::MoeNvfp4GroupedMma),
            MicroScaled::Mxfp8E4m3 => Some(gpu_core::Fused::MoeMxfp8GroupedMma),
            _ => None,
        };
        if let Some(which) = which.filter(|w| self.rounding_natives_allowed() && !fp32_kernels_active() && self.providers.runs("cuda") && w.serves(&params)) {
            let act = self.act_f32(x, 0, rows, bank.k);
            let mut prep = Vec::new();
            if let Some((xb, _)) = self.bf16_rows(&act, &mut prep) {
                let mut bufs = vec![&xb, &route.tab, &route.perm, &bank.w, &bank.s];
                if bank.kind == MicroScaled::Nvfp4 {
                    bufs.push(&bank.global);
                }
                bufs.push(out);
                if let Some(step) = self.gpu.fused_step(which, &bufs, &params) {
                    s.append(&mut prep);
                    s.push(step);
                    return Ok(());
                }
            }
        }
        s.push(bank.grouped(&self.gpu, x, &route.tab, &route.perm, out, route.tiles(), xdiv, route.ne)?);
        Ok(())
    }

    /// The product of an NVFP4 weight against up to 64 activation rows on the bf16 tensor cores by the kernel that decodes the
    /// stored codes into its operand fragments ([`gpu_core::Fused::MatmulNvfp4Mma8`] and its wider builds): the weight is read once at its stored
    /// bytes and no bf16 copy of it is written, which is what the tile decode feeding the vendor library does for every row count
    /// above the GEMV's. `false` (nothing pushed) when the weight is not NVFP4, the device or the shape is not served, or the
    /// activations cannot be rounded to bf16; the caller then takes the tile decode.
    pub(super) fn nvfp4_mma(&self, s: &mut Vec<Step>, w: &Weight, rows: (u32, u32), act: &Act, y: &DeviceBuffer, yoff: u64) -> bool {
        let Weight::Micro { w: wb, s: sb, kind: MicroScaled::Nvfp4, global, .. } = w else { return false };
        let (first, count) = rows;
        let (m, k) = (act.m, w.k());
        let params = [m, k, count, first, 0, global.to_bits(), 0, 0];
        let which = match m {
            0..=8 => gpu_core::Fused::MatmulNvfp4Mma8,
            9..=16 => gpu_core::Fused::MatmulNvfp4Mma16,
            17..=32 => gpu_core::Fused::MatmulNvfp4Mma32,
            _ => gpu_core::Fused::MatmulNvfp4Mma64,
        };
        if !self.rounding_natives_allowed() || !self.providers.runs("cuda") || !which.serves(&params) {
            return false;
        }
        let mut prep = Vec::new();
        let Some((xb, fresh)) = self.bf16_rows(act, &mut prep) else { return false };
        let Some(step) = self.gpu.fused_step_sliced(which, &[&xb, wb, sb, y], &[WHOLE, WHOLE, WHOLE, (yoff, m as u64 * count as u64)], &params) else { return false };
        s.append(&mut prep);
        s.push(step);
        if fresh {
            *act.bf16.borrow_mut() = Some(xb);
        }
        true
    }

    /// The product of an NVFP4 weight against `act`'s rows on the FP8 tensor cores: the activations quantised to E4M3 with one scale per row (made
    /// once for every product that reads these rows), the weight's codes and block scales decoded to E4M3 operands, so no bf16 copy of the weight
    /// exists and the tensor cores run at the FP8 rate. From [`NVFP4_WGMMA_MIN_ROWS`] rows ([`NVFP4_WGMMA_FILL_TILES`] says when) on the Hopper
    /// warpgroup GEMM that decodes a tile into shared memory ([`gpu_core::Fused::MatmulNvfp4Wgmma`]); from two rows up to there on the `mma.sync` builds
    /// that decode in registers ([`gpu_core::Fused::MatmulNvfp4MmaE8`] and its wider builds), which read the weight once for the few rows of a decode batch.
    /// `false` (nothing pushed) when the weight is not NVFP4, the activations are set to bf16 ([`Ops::set_linear_activations`]), the device, the
    /// shape or the row count is not served; the caller then takes the next form.
    pub(super) fn nvfp4_e4m3(&self, s: &mut Vec<Step>, w: &Weight, rows: (u32, u32), act: &Act, y: &DeviceBuffer, yoff: u64) -> bool {
        let Weight::Micro { w: wb, s: sb, kind: MicroScaled::Nvfp4, global, .. } = w else { return false };
        let (first, count) = rows;
        let (m, k) = (act.m, w.k());
        if m < 2 || !self.linear_activations.is_e4m3() || !self.rounding_natives_allowed() || !self.providers.runs("cuda") {
            return false;
        }
        let min_wgmma_rows = if count.div_ceil(128) >= NVFP4_WGMMA_FILL_TILES { NVFP4_WGMMA_MIN_ROWS } else { NVFP4_WGMMA_MIN_ROWS_FEW_TILES };
        let which = match m {
            _ if m >= min_wgmma_rows => gpu_core::Fused::MatmulNvfp4Wgmma,
            2..=8 => gpu_core::Fused::MatmulNvfp4MmaE8,
            9..=16 => gpu_core::Fused::MatmulNvfp4MmaE16,
            _ => gpu_core::Fused::MatmulNvfp4MmaE32,
        };
        let params = [m, k, count, global.to_bits()];
        if !self.gpu.has_fused(which) || !which.serves(&params) {
            return false;
        }
        let mut prep = Vec::new();
        let shared = act.e4m3_row.borrow().clone();
        let (xq, sx, fresh) = match shared {
            Some((xq, sx)) => (xq, sx, false),
            None => {
                let x_op = library::Operand { buf: &act.x, range: (act.xr0 as u64 * k as u64, m as u64 * k as u64) };
                let Some((xq, sx)) = library::quantize_e4m3_row_scaled(&self.gpu, &mut prep, &x_op, m, k) else { return false };
                (xq, sx, true)
            }
        };
        // The window's codes (eight to a word) and block scales (four to a word): whole rows of the stored planes.
        let (code_words, scale_words) = (u64::from(k) / 8, u64::from(k) / 64);
        let (code_window, scale_window) = if rows == (0, w.n()) { (WHOLE, WHOLE) } else { ((u64::from(first) * code_words, u64::from(count) * code_words), (u64::from(first) * scale_words, u64::from(count) * scale_words)) };
        let Some(step) = self.gpu.fused_step_sliced(which, &[&xq, wb, sb, &sx, y], &[WHOLE, code_window, scale_window, WHOLE, (yoff, m as u64 * count as u64)], &params) else {
            return false;
        };
        s.append(&mut prep);
        s.push(step);
        if fresh {
            *act.e4m3_row.borrow_mut() = Some((xq, sx));
        }
        true
    }

    /// Activation rows up to which a dense bf16 weight is read by its own GEMV on this device.
    pub(super) fn dense_gemv_max_rows(&self) -> u32 {
        if self.library_tile_product() {
            LIBRARY_DENSE_GEMV_MAX_ROWS
        } else {
            GEMV_MAX_ROWS
        }
    }

    /// The decode-regime product of a dense bf16 weight against `act`'s few rows by the kernel that reads the weight
    /// once and the f32 activations as they are: no activation cast launch, and a grid that fills the device at one
    /// row where the library's tensor-core product leaves the bandwidth idle. `false` when the weight, the row count or
    /// the registered kernels do not allow it; the caller then takes the library or the tiled kernels.
    pub(super) fn dense_small_m_gemv(&self, s: &mut Vec<Step>, w: &Weight, rows: (u32, u32), act: &Act, y: &DeviceBuffer, yoff: u64) -> bool {
        if act.m > self.dense_gemv_max_rows() {
            return false;
        }
        match self.dense_gemv_step(w, rows, &act.x, act.xr0, act.m, y, yoff) {
            Some(step) => {
                s.push(step);
                true
            }
            None => false,
        }
    }

    /// The bf16 GEMV over activation rows `[xr0, xr0 + m)` into `y` from word `yoff` (past [`GEMV_MAX_ROWS`] rows, in groups
    /// of that many, one launch), or `None` when the weight is not bf16 or the kernel cannot serve it. Every row capacity
    /// of the kernel sums an output in the same order, so a row's result does not depend on `m`.
    #[allow(clippy::too_many_arguments)]
    fn dense_gemv_step(&self, w: &Weight, rows: (u32, u32), x: &DeviceBuffer, xr0: u32, m: u32, y: &DeviceBuffer, yoff: u64) -> Option<Step> {
        let (first, count) = rows;
        let k = w.k();
        let Weight::BF16 { w: wb, .. } = w else { return None };
        if m == 0 || !k.is_multiple_of(8) || !self.gpu.caps().workgroup_reductions {
            return None;
        }
        let idx = self.gpu.kernel_index(&kernels::template::gemv_kernel_name("matmul_bf16_gemv", m))?;
        // One round per workgroup: a thread's loads are all the memory parallelism the kernel has, so the grid is as wide
        // as the weight is tall (the stored-format kernels amortise a decode table over rounds; this one has none).
        let grid = gpu_core::Dispatch::Workgroups(count.div_ceil(4) * m.div_ceil(GEMV_MAX_ROWS));
        let params = [m, k, count, first, xr0, 1, 0, 0];
        Some(self.gpu.dispatch_sliced(idx, &[x, wb, y], &[WHOLE, WHOLE, (yoff, m as u64 * count as u64)], &params, grid))
    }

    /// [`Ops::matmul`] under [`Ops::set_batch_invariant`]: the product of `w` (f32, bf16, or int8 read through packed
    /// activations) against `act` by its tier's decode GEMV over row groups (the bf16 GEMV takes them in one launch),
    /// each output summed in the order that GEMV uses at one row. `false` (nothing pushed) for any other tier, a device
    /// without the GEMVs (workgroup reductions) or row groups the int8 bindings cannot start at; the caller then takes
    /// the default products.
    pub(super) fn row_invariant_product(&self, s: &mut Vec<Step>, w: &Weight, act: &Act, y: &DeviceBuffer, yoff: u64) -> bool {
        let (m, n, k) = (act.m, w.n(), w.k());
        if m == 0 || !self.caps.workgroup_reductions {
            return false;
        }
        let groups = |rows: u32| (0..m.div_ceil(rows)).map(move |g| (g * rows, rows.min(m - g * rows)));
        let out = |r0: u32, rows: u32| (yoff + u64::from(r0) * u64::from(n), u64::from(rows) * u64::from(n));
        match w {
            Weight::BF16 { .. } => {
                let Some(step) = self.dense_gemv_step(w, (0, n), &act.x, act.xr0, m, y, yoff) else { return false };
                s.push(step);
                true
            }
            Weight::F32 { w: wb, .. } => {
                let Some(&idx) = self.idx.get(kname::MATMUL_GEMV) else { return false };
                for (r0, rows) in groups(select::exact_decode_group_rows(&self.caps, Dtype::F32)) {
                    let x = (u64::from(act.xr0 + r0) * u64::from(k), u64::from(rows) * u64::from(k));
                    s.push(self.gpu.dispatch_sliced(idx, &[&act.x, wb, y], &[x, WHOLE, out(r0, rows)], &[rows, k, n], gpu_core::Dispatch::Workgroups(n)));
                }
                true
            }
            Weight::I8 { w: wb, s: sw, .. } => {
                let rows = select::exact_decode_group_rows(&self.caps, Dtype::I8);
                let kg = k / 4;
                // A group's packed rows and scales are bound from its first row: the binding offsets must stay aligned.
                let aligned = |words: u32| (u64::from(rows) * u64::from(words)).is_multiple_of(64);
                let name = Self::bind(KernelVariant::WorkgroupPerOutput, Dtype::I8, w.group());
                let Some(&idx) = self.idx.get(name) else { return false };
                if act.fine.is_some() || !self.packed_int8_runs(1, k) || !aligned(kg) || !aligned(k / crate::int8::GROUP as u32) {
                    return false;
                }
                let quant = self.packed(s, act).expect("Ops::matmul: an int8 weight read through an activation built with Ops::act_f32");
                for (r0, rows) in groups(rows) {
                    let xr0 = act.xr0 + r0;
                    let x = (u64::from(xr0) * u64::from(kg), u64::from(rows) * u64::from(kg));
                    let sx = crate::int8::act_scale_range(xr0, rows, k);
                    s.push(self.gpu.dispatch_sliced(idx, &[quant.xq_for(k), wb, &quant.sx, sw, y], &[x, WHOLE, sx, WHOLE, out(r0, rows)], &[rows, kg, n], gpu_core::Dispatch::Workgroups(n)));
                }
                true
            }
            _ => false,
        }
    }

    /// Bytes of decoded f32 scratch a quantized product may use per tile (see the module doc).
    pub fn tile_budget_bytes(&self) -> u64 {
        self.tile_budget_bytes
    }

    /// Set the per-tile decode scratch budget. The tile shrinks to fit, down to one row.
    pub fn set_tile_budget_bytes(&mut self, bytes: u64) {
        assert!(bytes > 0, "Ops::set_tile_budget_bytes: the budget must be positive");
        self.tile_budget_bytes = bytes;
    }

    /// How a product over `rows` rows of `w` runs on this device (see [`plan_linear`]).
    pub fn linear_plan(&self, w: &Weight, rows: u32) -> LinearPlan {
        plan_linear(w.dtype(), rows, w.k(), self.tile_budget_bytes, self.gemm.can_dequant_bf16(1, w.k()))
    }

    pub(super) fn tiled_kernel(&self, name: &str) -> usize {
        self.gpu.kernel_index(name).unwrap_or_else(|| {
            panic!(
                "Ops: kernel '{name}' is not registered on this Gpu -- quantized products need \
                 model::ops::training_kernel_list() (the weight_decode variants and copy_cols)"
            )
        })
    }

    /// The planes `weight_decode` reads for `w`, in binding order (codes, f32 scales, sub-scales, super-scales);
    /// a tier binds a tiny dummy buffer for the planes it does not have.
    fn decode_planes<'a>(&'a self, w: &'a Weight) -> [&'a DeviceBuffer; 4] {
        let dummy = self.decode_dummy.get_or_init(|| self.gpu.storage(4));
        match w {
            Weight::BF16 { w: wb, .. } | Weight::F16 { w: wb, .. } => [wb, dummy, dummy, dummy],
            Weight::I8 { w: wb, s: sb, .. } | Weight::Q4 { w: wb, s: sb, .. } | Weight::NF4 { w: wb, s: sb, .. } | Weight::FP8 { w: wb, s: sb, .. } | Weight::Micro { w: wb, s: sb, .. } => {
                [wb, sb, dummy, dummy]
            }
            // The codebook rides the sub-scale plane: `weight_decode` reads its levels as f32 bits.
            Weight::Cq { w: wb, s: sb, book, .. } => [wb, sb, book, dummy],
            Weight::KQuant { w: wb, sz: KqScale::PlainF32(sb), .. } => [wb, sb, dummy, dummy],
            Weight::KQuant { w: wb, sz: KqScale::Packed { wsm, wd }, .. } => [wb, dummy, wsm, wd],
            Weight::F32 { .. } => unreachable!("an F32 weight is already dense"),
        }
    }

    fn check_decode_window(w: &Weight, row0: u32, rows: u32) {
        assert!(rows > 0 && row0 as u64 + rows as u64 <= w.n() as u64, "Ops::decode_tile: rows {row0}+{rows} outside the {} rows of the weight", w.n());
    }

    /// Push the step decoding rows `row0 .. row0 + rows` of `w` into `out` (`[rows, k]` f32).
    pub fn decode_tile(&self, s: &mut Vec<Step>, w: &Weight, row0: u32, rows: u32, out: &DeviceBuffer) {
        let fmt = w.decode_format().unwrap_or_else(|| panic!("Ops::decode_tile: an F32 weight is already dense"));
        Self::check_decode_window(w, row0, rows);
        let k = w.k();
        let [wb, sb, wsm, wd] = self.decode_planes(w);
        let block = if let Weight::FP8 { block, .. } = w { *block } else { 1 };
        let global = if let Weight::Micro { global, .. } = w { global.to_bits() } else { 0 };
        let params = [row0, rows, k, block, k.div_ceil(block), k.div_ceil(32).div_ceil(2), k.div_ceil(256), global];
        let name = fmt.kernel_name();
        s.push(self.gpu.step(self.tiled_kernel(&name), &[wb, sb, wsm, wd, out], &params, rows * k));
    }

    /// [`Self::decode_tile`] into a bf16 scratch (`rows * k / 2` words) for the library tensor-core product;
    /// `false` (nothing pushed) when the device declines ([`LibraryGemmProvider::can_dequant_bf16`]).
    pub fn decode_tile_bf16(&self, s: &mut Vec<Step>, w: &Weight, row0: u32, rows: u32, out: &DeviceBuffer) -> bool {
        let format = w.decode_format().unwrap_or_else(|| panic!("Ops::decode_tile_bf16: an F32 weight is already dense"));
        Self::check_decode_window(w, row0, rows);
        let [wb, sb, wsm, wd] = self.decode_planes(w);
        let whole = |buf| library::Operand { buf, range: WHOLE };
        let block = if let Weight::FP8 { block, .. } = w { *block } else { 1 };
        let window = library::Dequant {
            format,
            codes: whole(wb),
            scales: whole(sb),
            sub_scales: whole(wsm),
            super_scales: whole(wd),
            row0,
            rows,
            k: w.k(),
            block,
            global: if let Weight::Micro { global, .. } = w { *global } else { 1.0 },
        };
        self.gemm.dequant_bf16(&self.gpu, s, &window, out)
    }

    /// `dst[r * dst_stride + dst_off + j] = src[r * src_stride + src_off + j]` for `r < rows`, `j < cnt`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn copy_cols(&self, s: &mut Vec<Step>, src: &DeviceBuffer, dst: &DeviceBuffer, rows: u32, cnt: u32, src_stride: u32, src_off: u32, dst_stride: u32, dst_off: u32) {
        s.push(self.gpu.step(self.tiled_kernel("copy_cols"), &[src, dst], &[rows, cnt, src_stride, src_off, dst_stride, dst_off], rows * cnt));
    }

    /// `words` 32-bit words of `buf` from word `start`, through a bounded device copy: only a window around the range
    /// is bound (so a buffer larger than one storage binding can be read) and only the range reaches the host.
    pub fn read_range(&self, buf: &DeviceBuffer, start: u64, words: usize) -> Vec<f32> {
        read_range_with(&self.gpu, self.tiled_kernel("copy_cols"), buf, start, words)
    }

    /// [`Self::read_range`] into `out` (its length is the word count): the caller's buffer, reused from tile to tile,
    /// so a walk over a large buffer allocates and faults in no host memory per tile.
    pub fn read_range_into(&self, buf: &DeviceBuffer, start: u64, out: &mut [f32]) {
        read_range_into_with(&self.gpu, self.tiled_kernel("copy_cols"), buf, start, out)
    }

    /// The values `w` stores, as host f32: a dense weight is read as it is, every other tier is
    /// decoded on the device a bounded tile of rows at a time ([`Self::decode_tile`], the scratch is
    /// [`Self::tile_budget_bytes`], not the size of the tensor), so one read serves every tier a
    /// model can hold.
    pub fn read_host(&self, w: &Weight) -> Vec<f32> {
        let (n, k) = (w.n(), w.k());
        if let Weight::F32 { w: dense, .. } = w {
            return self.gpu.read(dense, n as usize * k as usize);
        }
        let tile = tile_rows(n, k, self.tile_budget_bytes, 4);
        let scratch = self.gpu.storage_uninit(tile as u64 * k as u64);
        let mut out = Vec::with_capacity(n as usize * k as usize);
        let mut row = 0;
        while row < n {
            let rows = tile.min(n - row);
            let mut steps = Vec::new();
            self.decode_tile(&mut steps, w, row, rows, &scratch);
            self.gpu.submit(&[], &steps);
            out.extend(self.gpu.read(&scratch, rows as usize * k as usize));
            row += rows;
        }
        out
    }

    /// The tile loop shared by the forward and input-gradient products: one scratch sized by the plan,
    /// each tile of `rows` decoded into it as a dense weight view that `product` multiplies.
    fn for_each_tile(&self, s: &mut Vec<Step>, w: &Weight, rows: (u32, u32), mut product: impl FnMut(&mut Vec<Step>, &Weight, u32, u32, u32)) {
        let (first, count) = rows;
        let k = w.k();
        let LinearPlan::TileDecode { tile_rows: tile, bf16 } = self.linear_plan(w, count) else {
            unreachable!("tile path taken for a tier with a native kernel")
        };
        if !bf16 {
            return self.for_each_tile_f32(s, w, rows, product);
        }
        if tile >= count {
            if let Some(decoded) = self.scoped_decode_bf16(s, w, first, count) {
                return product(s, &Weight::BF16 { w: decoded, n: count, k }, 0, count, tile);
            }
        }
        let scratch = self.scratch(Scratch::DecodeBf16, tile as u64 * k as u64 / 2);
        let mut done = 0;
        while done < count {
            let c = tile.min(count - done);
            if !self.decode_tile_bf16(s, w, first + done, c, &scratch) {
                // The device declined the native decode kernel (nothing was pushed for this tile).
                assert_eq!(done, 0, "Ops: the bf16 tile decode was declined mid-loop");
                return self.for_each_tile_f32(s, w, rows, product);
            }
            product(s, &Weight::BF16 { w: scratch.clone(), n: c, k }, done, c, tile);
            done += c;
        }
    }

    pub(super) fn for_each_tile_f32(&self, s: &mut Vec<Step>, w: &Weight, rows: (u32, u32), mut product: impl FnMut(&mut Vec<Step>, &Weight, u32, u32, u32)) {
        let (first, count) = rows;
        let k = w.k();
        let LinearPlan::TileDecode { tile_rows: tile, .. } = plan_linear(Dtype::I8, count, k, self.tile_budget_bytes, false) else { unreachable!() };
        let scratch = self.scratch(Scratch::DecodeF32, tile as u64 * k as u64);
        let mut done = 0;
        while done < count {
            let c = tile.min(count - done);
            self.decode_tile(s, w, first + done, c, &scratch);
            let dense = Weight::F32 { w: scratch.clone(), n: c, k };
            product(s, &dense, done, c, tile);
            done += c;
        }
    }

    /// [`Ops::matmul_rows`] for a tier without a float-read kernel: `y[yoff ..] = act @ W[first.., :]^T`
    /// in row tiles, each a dense product on a decoded tile.
    pub(super) fn forward_tiled(&self, s: &mut Vec<Step>, w: &Weight, rows: (u32, u32), act: &Act, y: &DeviceBuffer, yoff: u64) {
        let count = rows.1;
        let m = act.m;
        let mut ytile: Option<DeviceBuffer> = None;
        self.for_each_tile(s, w, rows, |s, dense, done, c, tile| {
            if tile >= count {
                return self.matmul_rows(s, dense, (0, c), act, y, yoff);
            }
            let yt = ytile.get_or_insert_with(|| self.scratch(Scratch::ProductTile, m as u64 * tile as u64)).clone();
            self.matmul_rows(s, dense, (0, c), act, &yt, 0);
            let dst_off = u32::try_from(yoff).expect("Ops::forward_tiled: output offset exceeds u32") + done;
            self.copy_cols(s, &yt, y, m, c, c, 0, count, dst_off);
        });
    }

    /// [`Ops::matmul_dx_rows`] for a tier without a float-read kernel: `dx[dx_row0 ..] (+)= dy @ W[first.., :]`
    /// with `dy` dense `[m, count]`, accumulating the row tiles' contributions into `dx`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dx_tiled(&self, s: &mut Vec<Step>, w: &Weight, rows: (u32, u32), dy: &DeviceBuffer, m: u32, dx: &DeviceBuffer, dx_row0: u32, accumulate: bool) {
        let count = rows.1;
        let mut dytile: Option<DeviceBuffer> = None;
        self.for_each_tile(s, w, rows, |s, dense, done, c, tile| {
            let acc = accumulate || done > 0;
            if tile >= count {
                return self.matmul_dx_rows(s, dense, (0, c), dy, m, dx, dx_row0, acc);
            }
            let dt = dytile.get_or_insert_with(|| self.scratch(Scratch::ProductTile, m as u64 * tile as u64)).clone();
            self.copy_cols(s, dy, &dt, m, c, count, done, c, 0);
            self.matmul_dx_rows(s, dense, (0, c), &dt, m, dx, dx_row0, acc);
        });
    }

    /// The weight gradient of `Y = X W^T` for the shape of `w`: `dW[n, k] += dY[m, n]^T X[m, k]`, into `dw`
    /// stored as `grad`. It never reads the weight's values, so every tier shares it; the weight only
    /// supplies `n` and `k`. `dw` accumulates (the caller zeroes it once per backward pass, exactly like
    /// [`Ops::matmul_dw`]). An fp32 gradient is one product straight into `dw`; a bf16 gradient is
    /// computed per row tile into a bounded fp32 scratch and added with round to nearest even.
    #[allow(clippy::too_many_arguments)]
    pub fn weight_grad(&self, s: &mut Vec<Step>, w: &Weight, x: &DeviceBuffer, dy: &DeviceBuffer, m: u32, dw: &DeviceBuffer, grad: GradDtype) {
        self.weight_grad_shape(s, w.n(), w.k(), x, dy, m, dw, grad);
    }

    /// [`Self::weight_grad`] for a gradient of shape `[n, k]` with no weight behind it: the product only ever needs
    /// the shape, so a gradient in a basis (`k` = the basis rank, [`crate::projgrad`]) takes the same path.
    #[allow(clippy::too_many_arguments)]
    pub fn weight_grad_shape(&self, s: &mut Vec<Step>, n: u32, k: u32, x: &DeviceBuffer, dy: &DeviceBuffer, m: u32, dw: &DeviceBuffer, grad: GradDtype) {
        match grad {
            GradDtype::F32 => self.dw_f32(s, x, dy, m, n, k, dw, 0),
            GradDtype::Bf16 => {
                assert!(k.is_multiple_of(2), "Ops::weight_grad: a bf16 gradient needs an even K (got {k})");
                let tile = tile_rows(n, k, self.tile_budget_bytes, 4);
                // Zero-initialised once; the accumulate kernel clears each tile after consuming it.
                let scratch = self.gpu.storage(tile as u64 * k as u64);
                let dytile = (tile < n).then(|| self.gpu.storage_uninit(m as u64 * tile as u64));
                let mut done = 0;
                while done < n {
                    let c = tile.min(n - done);
                    match &dytile {
                        None => self.dw_f32_overwrite_or_add(s, x, dy, m, c, k, &scratch),
                        Some(dt) => {
                            self.copy_cols(s, dy, dt, m, c, n, done, c, 0);
                            self.dw_f32_overwrite_or_add(s, x, dt, m, c, k, &scratch);
                        }
                    }
                    self.accumulate_bf16(s, &scratch, dw, c as u64 * k as u64, done as u64 * k as u64);
                    done += c;
                }
            }
        }
    }

    /// `dw[elem0 .. elem0 + elems] += tile[0 .. elems]` into a bf16 gradient (round to nearest even), clearing the
    /// f32 `tile` so the next product can accumulate into it again. `elem0` and `elems` are even.
    pub fn accumulate_bf16(&self, s: &mut Vec<Step>, tile: &DeviceBuffer, dw: &DeviceBuffer, elems: u64, elem0: u64) {
        assert!(elems.is_multiple_of(2) && elem0.is_multiple_of(2), "Ops::accumulate_bf16: a bf16 word holds two elements (elems {elems}, elem0 {elem0})");
        let words = u32::try_from(elems / 2).expect("Ops::accumulate_bf16: tile exceeds u32 words");
        let elem0 = u32::try_from(elem0).expect("Ops::accumulate_bf16: gradient exceeds u32 elements");
        s.push(self.gpu.step(self.tiled_kernel("accum_bf16"), &[tile, dw], &[words, elem0], words));
    }

    /// The gradient of an embedding table: see [`EmbeddingGrad`]. Like [`Self::weight_grad`] it accumulates and never
    /// reads the table's values, so every tier shares it.
    pub fn embedding_grad(&self, s: &mut Vec<Step>, g: &EmbeddingGrad<'_>) {
        let params = [g.n_rows, g.width, g.n_uniq];
        let binds = [g.tokens, g.uniq, g.d_x, g.dw];
        match g.grad {
            GradDtype::F32 => s.push(self.gpu.step(self.tiled_kernel("emb_bwd_uniq"), &binds, &params, g.n_uniq * g.width)),
            GradDtype::Bf16 => {
                assert!(g.width.is_multiple_of(2), "Ops::embedding_grad: a bf16 gradient needs an even width (got {})", g.width);
                s.push(self.gpu.step(self.tiled_kernel("emb_bwd_uniq_bf16"), &binds, &params, g.n_uniq * (g.width / 2)));
            }
        }
    }

    /// `dw[row0 * k ..] += dy[m, n]^T x[m, k]` in fp32: the library TF32 product where the device has it
    /// (accumulating into `dw`) and [`super::fp32_kernels`] does not pin the fp32 kernels, else the portable
    /// accumulating kernel.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dw_f32(&self, s: &mut Vec<Step>, x: &DeviceBuffer, dy: &DeviceBuffer, m: u32, n: u32, k: u32, dw: &DeviceBuffer, row0: u32) {
        let range = if row0 == 0 { WHOLE } else { (row0 as u64 * k as u64, n as u64 * k as u64) };
        let (dy_op, x_op) = (library::Operand { buf: dy, range: WHOLE }, library::Operand { buf: x, range: WHOLE });
        let pushed = s.len();
        if !super::fp32_kernels_active() && self.gemm.dw_tf32(&self.gpu, s, &dy_op, &x_op, &library::Operand { buf: dw, range }, m, n, k, true) {
            // Priced as the reference weight gradient it replaces (`Self::matmul_dw`'s kernel and uniform).
            Self::price_unpriced(&mut s[pushed..], || PortableDispatch { kernel: kname::MATMUL_DW.into(), params: vec![m, k, n], threads: n * k });
            return;
        }
        assert_eq!(row0, 0, "Ops::dw_f32: the portable kernel writes whole gradients");
        self.matmul_dw_portable(s, x, dy, m, n, k, dw);
    }

    /// The product of one gradient tile into the (zeroed) tile scratch: [`Self::dw_f32`] over the scratch.
    #[allow(clippy::too_many_arguments)]
    fn dw_f32_overwrite_or_add(&self, s: &mut Vec<Step>, x: &DeviceBuffer, dy: &DeviceBuffer, m: u32, c: u32, k: u32, scratch: &DeviceBuffer) {
        self.dw_f32(s, x, dy, m, c, k, scratch, 0);
    }
}

/// [`Ops::read_range`] on any handle that registered `copy_cols` (its index `copy_cols`).
pub(super) fn read_range_with(gpu: &gpu_core::Gpu, copy_cols: usize, buf: &DeviceBuffer, start: u64, words: usize) -> Vec<f32> {
    let mut out = vec![0f32; words];
    read_range_into_with(gpu, copy_cols, buf, start, &mut out);
    out
}

/// [`read_range_with`] into `out`, whose length is the word count.
pub(super) fn read_range_into_with(gpu: &gpu_core::Gpu, copy_cols: usize, buf: &DeviceBuffer, start: u64, out: &mut [f32]) {
    // A bound sub-range starts on a 256-byte boundary.
    const ALIGN_WORDS: u64 = 64;
    if out.is_empty() {
        return;
    }
    // A device that copies a sub-range back needs no bounded window: nothing is bound.
    if gpu.reads_ranges() {
        return gpu.read_into(buf, start, out);
    }
    let window0 = start / ALIGN_WORDS * ALIGN_WORDS;
    let lead = u32::try_from(start - window0).expect("an alignment remainder fits u32");
    let count = u32::try_from(out.len()).expect("read_range: a range exceeds u32 words");
    let staging = gpu.storage_uninit(out.len() as u64);
    let params = [1, count, lead + count, lead, count, 0];
    let copy = gpu.step_sliced(copy_cols, &[buf, &staging], &[(window0, (lead + count) as u64), WHOLE], &params, count);
    gpu.submit(&[], &[copy]);
    gpu.read_into(&staging, 0, out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_tiers_keep_their_kernels_and_quantized_tiers_tile_by_budget() {
        for tier in [Dtype::F32, Dtype::BF16] {
            assert_eq!(plan_linear(tier, 1000, 512, 1 << 20, true), LinearPlan::Native, "{tier:?}");
        }
        for tier in [Dtype::NF4, Dtype::F16, Dtype::I8, Dtype::Q4, Dtype::Q4K, Dtype::Q8K, Dtype::F8E4M3, Dtype::F8E5M2] {
            // 1 MiB of f32 over 512-wide rows is 512 rows per tile; a bf16 scratch fits twice the rows.
            assert_eq!(plan_linear(tier, 1000, 512, 1 << 20, false), LinearPlan::TileDecode { tile_rows: 512, bf16: false }, "{tier:?}");
            assert_eq!(plan_linear(tier, 1000, 512, 1 << 20, true), LinearPlan::TileDecode { tile_rows: 1000, bf16: true }, "{tier:?}");
        }
    }

    #[test]
    fn the_tile_is_bounded_by_the_budget_not_by_the_tensor() {
        assert_eq!(tile_rows(1_000_000, 4096, 64 << 20, 4), 4096);
        assert_eq!(tile_rows(10, 4096, 64 << 20, 4), 10, "never more rows than the weight has");
        assert_eq!(tile_rows(10, 1 << 20, 1024, 4), 1, "a row wider than the budget still makes progress");
    }
}
