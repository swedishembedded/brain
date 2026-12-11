// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Grouped expert GEMMs over expert banks held as the checkpoint stores them: MXFP4 (E2M1 codes, an E8M0 scale per 32 -
//! DeepSeek V4.1's routed experts) and FP8 E4M3 with a scale per 32 x 32 tile (its dense and shared-expert weights).
//!
//! A [`GroupedBank::Stored`] bank goes wherever the grouped forward and the grouped backward take an f32 bank
//! ([`super::expert_fwd_grouped_banks`], [`super::expert_bwd_grouped_banks`], [`super::ep::LocalBanks`]): the same compacted,
//! expert-ordered rows and per-expert 128-row tiles, the same outputs. Each product runs on the candidate the device's tuned
//! table names for its shape class (`gpu_core::GROUPED_DQ_SLOTS`: the rows rounded to bf16 once, the codes decoded times
//! their scale to bf16 as the tensor cores use them, fp32 accumulation), or, where no candidate serves or the table measured
//! it faster, on the portable path: the bank decoded to f32 (`weight_decode`, bit-equal to the host codec) and the grouped
//! slot of the caller's arithmetic ([`super::GroupedGemm`]). A stored bank is frozen: the backward gives the input and
//! routing gradients through it, never its own weight gradient.
//!
//! Numerics: every stored weight decodes exactly to bf16, and a DeepSeek V4.1 quantised linear's activations (E4M3 times a
//! power-of-two scale per 32) are exact in bf16 too, so on those inputs the native product is the reference's arithmetic up
//! to the order of the fp32 sum; other rows are rounded to bf16 once.
//!
//! How a model calls it (DeepSeek V4.1's forward): hold each layer's routed experts of a rank in two buffers per projection,
//! the codes `[E n, k / 8]` and the scales `[E n, k / 128]` (the per-expert tensors back to back in expert order, as
//! `checkpoint::packed` stores them), register [`kernels`] beside the grouped forward's kernels (with
//! [`super::GROUPED_TC_KERNELS`]), build one [`StoredBankCtx`] per device at load (it measures the candidates once), and pass
//! `GroupedBank::Stored(StoredExpertBank { w, s, format: StoredBank::Mxfp4, ctx: &ctx })` for `w1` (gate), `w3` (up) and `w2`
//! (down) to [`super::expert_fwd_grouped_banks`] or [`super::ep::moe_ep_fwd`]; rows quantised by the activation quantiser
//! (`model::act_quant::FakeQuant::DEEPSEEK_E4M3`) before the products give the reference's numbers.

use std::cell::RefCell;

use gpu_core::provider::library;
use gpu_core::{DeviceBuffer, Gpu, Step};

pub use gpu_core::StoredBank;

use super::{grouped_bank_indexable, GroupLayout, GROUP_GEMM_BM};

/// A binding of a whole buffer.
const WHOLE: (u64, u64) = (0, 0);

/// Decoded values one `weight_decode` dispatch covers at most: inside the kernel's 32-bit thread index.
const DECODE_CHUNK: u64 = 1 << 30;

/// The two `weight_decode` tiers of the portable path (`kernels::template::weight_decode_variants`).
fn decode_variant(bank: StoredBank) -> (&'static str, &'static str) {
    let fmt = match bank {
        StoredBank::Mxfp4 => kernels::template::DecodeFormat::Mxfp4,
        StoredBank::Fp8Tile32 => kernels::template::DecodeFormat::Fp8E4m3,
    };
    kernels::template::interned("weight_decode", kernels::WEIGHT_DECODE, &[("FMT", fmt as u32)]).expect("weight_decode.wgsl has the FMT constant")
}

/// The kernels the stored-bank products dispatch besides the grouped GEMMs of [`super::GROUPED_TC_KERNELS`] (whose
/// registration also makes a handle hold the native candidates' slots): the portable path's two `weight_decode` tiers.
pub fn kernels() -> Vec<(&'static str, &'static str)> {
    vec![decode_variant(StoredBank::Mxfp4), decode_variant(StoredBank::Fp8Tile32)]
}

/// What the stored-bank products of one device share: the portable path's decode kernels and two scratch buffers (the bf16
/// rows a native candidate reads, the f32 bank the portable path decodes into), each reused by every product of a step
/// list (the products run in order) and grown as needed.
pub struct StoredBankCtx {
    decode: [Option<usize>; 2],
    rows_bf16: RefCell<Option<(u64, DeviceBuffer)>>,
    decoded: RefCell<Option<(u64, DeviceBuffer)>>,
}

impl StoredBankCtx {
    /// The context for `g`, measuring the native candidates of this device once (or reading the stored table) now, outside
    /// any recorded step.
    pub fn new(g: &Gpu) -> StoredBankCtx {
        g.prepare_grouped_dq();
        let kind = |b| g.kernel_index(decode_variant(b).0);
        StoredBankCtx { decode: [kind(StoredBank::Mxfp4), kind(StoredBank::Fp8Tile32)], rows_bf16: RefCell::new(None), decoded: RefCell::new(None) }
    }

    /// A scratch of at least `words` words from `slot`, grown (a new buffer: the steps already recorded keep the old one).
    fn scratch(g: &Gpu, slot: &RefCell<Option<(u64, DeviceBuffer)>>, words: u64) -> DeviceBuffer {
        let mut s = slot.borrow_mut();
        match &*s {
            Some((have, buf)) if *have >= words => buf.clone(),
            _ => {
                let buf = g.storage_uninit(words.max(1));
                *s = Some((words, buf.clone()));
                buf
            }
        }
    }
}

/// An expert bank held as stored: `experts` weights of `n x k` (the checkpoint's `[out, in]`) back to back, codes `w` and
/// scales `s` in the layout of `format` (`gpu_core::StoredBank`).
#[derive(Clone, Copy)]
pub struct StoredExpertBank<'a> {
    pub w: &'a DeviceBuffer,
    pub s: &'a DeviceBuffer,
    pub format: StoredBank,
    pub ctx: &'a StoredBankCtx,
}

/// One projection bank of the grouped expert passes: f32 weights (`[n_experts, out, in]`), or held as stored.
#[derive(Clone, Copy)]
pub enum GroupedBank<'a> {
    F32(&'a DeviceBuffer),
    Stored(StoredExpertBank<'a>),
}

impl<'a> From<&'a DeviceBuffer> for GroupedBank<'a> {
    fn from(b: &'a DeviceBuffer) -> GroupedBank<'a> {
        GroupedBank::F32(b)
    }
}

impl GroupedBank<'_> {
    /// Whether the bank is f32 (its weight gradient can be taken).
    pub fn is_f32(&self) -> bool {
        matches!(self, GroupedBank::F32(_))
    }
}

/// The grouped product over a stored bank of `experts` weights of `n x k` on `layout`: the forward (`dir` 0) `out[rows, n]
/// = x[rows, k] @ W[e]^T`, or the input gradient (`dir` 1) `out[rows, k] (+)= x[rows, n] @ W[e]`, `x` the f32 rows. The
/// candidate of the tuned table, or the portable path through `fallback` (the grouped slot of the caller's arithmetic for
/// the direction: `matmul_reg3_grouped` or `matmul_grouped_nn`, plain or `#tc`).
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm(g: &Gpu, dir: usize, layout: &GroupLayout, x: &DeviceBuffer, bank: &StoredExpertBank, (k, n): (u32, u32), out: &DeviceBuffer, accumulate: bool, fallback: usize, steps: &mut Vec<Step>) {
    let (e, rows) = (layout.experts, layout.rows);
    if rows == 0 {
        return;
    }
    let width = if dir == 0 { k } else { n };
    let params = gpu_core::grouped_dq_params(k, n, e, rows, bank.format, accumulate);
    let count = u64::from(rows) * u64::from(width);
    if g.has_grouped_dq(dir, bank.format) {
        let xb = StoredBankCtx::scratch(g, &bank.ctx.rows_bf16, count.div_ceil(2));
        let mut prep = Vec::new();
        let cast = library::cast_bf16_into(g, &mut prep, &library::Operand { buf: x, range: (0, count) }, count, &xb);
        if cast.is_some() {
            let bufs = [&xb, bank.w, bank.s, out, layout.row_start, layout.row_count, layout.tile_start];
            if let Some((step, _)) = g.grouped_dq_step(dir, &bufs, &[WHOLE; 7], &params) {
                steps.append(&mut prep);
                steps.push(step);
                return;
            }
        }
    }
    // The portable path: the whole bank decoded to f32, then the f32 grouped GEMM.
    assert!(
        grouped_bank_indexable(e, n, k, false),
        "grouped stored-bank product: the portable path's f32 bank of {e} experts of {n} x {k} is past the grouped GEMM's 32-bit weight index; bind the bank in pieces"
    );
    let decode = bank.ctx.decode[bank.format as usize].unwrap_or_else(|| panic!("grouped stored-bank product: register model::moe::stored::kernels() for the portable path ({:?})", bank.format));
    let total = u64::from(e) * u64::from(n);
    let decoded = StoredBankCtx::scratch(g, &bank.ctx.decoded, total * u64::from(k));
    let chunk_rows = (DECODE_CHUNK / u64::from(k)).max(32) / 32 * 32;
    let mut row0 = 0u64;
    while row0 < total {
        let rows_here = chunk_rows.min(total - row0);
        let p = [row0 as u32, rows_here as u32, k, 32, k.div_ceil(32), 0, 0, 0];
        let elems = rows_here * u64::from(k);
        steps.push(g.dispatch_sliced(decode, &[bank.w, bank.s, bank.s, bank.s, &decoded], &[WHOLE, WHOLE, WHOLE, WHOLE, (row0 * u64::from(k), elems)], &p, gpu_core::Dispatch::Threads(elems as u32)));
        row0 += rows_here;
    }
    let worst = e + rows.div_ceil(GROUP_GEMM_BM);
    let bufs = [x, &decoded, out, layout.row_start, layout.row_count, layout.tile_start];
    if dir == 0 {
        steps.push(g.dispatch(fallback, &bufs, &[k, n, e, rows], gpu_core::Dispatch::Workgroups(worst * n.div_ceil(128))));
    } else {
        steps.push(g.dispatch(fallback, &bufs, &[n, k, e, rows, u32::from(accumulate)], gpu_core::Dispatch::Workgroups(worst * k.div_ceil(64))));
    }
}

/// The tile edge of a [`StoredBank::Fp8Tile32`] scale grid.
pub const FP8_TILE: u32 = 32;

/// `[n, k]` FP8 E4M3 weights with one scale per `block_rows x block_cols` tile (a checkpoint's `weight_block_size`, edge
/// tiles partial) as the scales of [`StoredBank::Fp8Tile32`]: one per 32 x 32 tile, row-major `[n / 32, k / 32]`. Every
/// 32 x 32 tile lies inside exactly one stored block when both block edges are multiples of 32, so each takes its
/// block's scale and the decoded values are the stored ones bit for bit. Refused, naming the geometry, when a block edge
/// is not a multiple of 32 (a finer grid has no 32-tile form), when `n` or `k` is not (a tile would straddle two
/// experts of the bank) or when `block_scales` is not the `[ceil(n / block_rows), ceil(k / block_cols)]` grid.
pub fn fp8_tile32_scales(block_scales: &[f32], (n, k): (usize, usize), (block_rows, block_cols): (usize, usize)) -> Result<Vec<f32>, String> {
    let tile = FP8_TILE as usize;
    if block_rows == 0 || block_cols == 0 || block_rows % tile != 0 || block_cols % tile != 0 {
        return Err(format!("an FP8 scale block of {block_rows} x {block_cols} has no {tile} x {tile} tile form (each edge must be a positive multiple of {tile})"));
    }
    if n % tile != 0 || k % tile != 0 {
        return Err(format!("an FP8 bank of [{n}, {k}] weights is not whole {tile} x {tile} tiles"));
    }
    let grid_cols = k.div_ceil(block_cols);
    if block_scales.len() != n.div_ceil(block_rows) * grid_cols {
        return Err(format!("{} block scales for a [{n}, {k}] weight in {block_rows} x {block_cols} blocks, which needs {}", block_scales.len(), n.div_ceil(block_rows) * grid_cols));
    }
    let (tiles_n, tiles_k) = (n / tile, k / tile);
    Ok((0..tiles_n * tiles_k).map(|t| block_scales[(t / tiles_k * tile / block_rows) * grid_cols + (t % tiles_k) * tile / block_cols]).collect())
}

/// The scale tile of `desc` when it is FP8 E4M3 under one two-dimensional scale grid (the form a block-quantised FP8
/// release stores), else `None`.
pub fn fp8_block_geometry(desc: &checkpoint::packed::TensorDescriptor) -> Option<(usize, usize)> {
    use checkpoint::packed::{Element, FloatFormat, ScaleGranularity};
    match (&desc.encoding.element, desc.encoding.scales.as_slice()) {
        (Element::Float(FloatFormat::E4M3Fn), [level]) => match level.granularity {
            ScaleGranularity::Tile2d { rows, cols } => Some((rows as usize, cols as usize)),
            _ => None,
        },
        _ => None,
    }
}

/// Upload the `[n, k]` FP8 weights `names` of `src` (each block-scaled, [`fp8_block_geometry`]) as one
/// [`StoredBank::Fp8Tile32`] bank in the order given: the E4M3 bytes as stored (codes `[E n, k / 4]` words) and each
/// weight's scale grid expanded to 32 x 32 tiles ([`fp8_tile32_scales`], lossless). One weight is staged on the host at
/// a time. `(codes, scales)` on `g`.
pub fn upload_fp8_tile32_bank(g: &Gpu, src: &dyn checkpoint::TensorSource, names: &[&str], (n, k): (usize, usize)) -> Result<(DeviceBuffer, DeviceBuffer), String> {
    use checkpoint::packed::{BoundedWorkspace, FloatFormat, LoadConfig, LoadPolicy, LoadRequest, MemoryBudget, MemorySink};
    let words_per = n * k / 4;
    let scales_per = n / FP8_TILE as usize * (k / FP8_TILE as usize);
    let what = format!("FP8 expert bank of {} x [{n}, {k}]", names.len());
    g.binds_whole(&what, (names.len() * n * k) as u64)?;
    let (codes, scales) = (g.storage((names.len() * words_per).max(1) as u64), g.storage((names.len() * scales_per).max(1) as u64));
    let workspace = BoundedWorkspace::new(MemoryBudget::new((n * k + 4 * scales_per) as u64 * 2, 0));
    for (e, name) in names.iter().enumerate() {
        let desc = src.packed_descriptor(name).ok_or_else(|| format!("{name}: the source has no packed view of it"))?;
        if desc.shape != [n as u64, k as u64] {
            return Err(format!("{name}: stored shape {:?}, the bank holds [{n}, {k}]", desc.shape));
        }
        let block = fp8_block_geometry(&desc).ok_or_else(|| format!("{name}: stored as {:?}, not block-scaled FP8 E4M3", desc.encoding))?;
        let mut sink = MemorySink::default();
        let req = LoadRequest { policy: &LoadPolicy::Preserve, workspace: &workspace, config: &LoadConfig { tile_bytes: u64::MAX } };
        src.load_packed(&[name], &req, &mut sink)?.ok_or_else(|| format!("{name}: the source cannot lend it as stored"))?;
        let raw = &sink.scales[0];
        let block_scales: Vec<f32> = match desc.encoding.scales[0].format {
            FloatFormat::F32 => raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
            FloatFormat::Bf16 => raw.chunks_exact(2).map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)).collect(),
            other => return Err(format!("{name}: {other:?} block scales")),
        };
        let tile_scales = fp8_tile32_scales(&block_scales, (n, k), block).map_err(|e| format!("{name}: {e}"))?;
        let words: Vec<u32> = sink.payload.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        g.write_at(&codes, (e * words_per) as u64, &words);
        g.write_f32_at(&scales, (e * scales_per) as u64, &tile_scales);
    }
    Ok((codes, scales))
}
