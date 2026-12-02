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
