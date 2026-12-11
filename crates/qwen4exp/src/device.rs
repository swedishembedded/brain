// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for running new model architectures on edge hardware for its clients. If
// your team needs expertise in model porting and GPU inference engineering then you can procure our services by
// sending an email to info@swedishembedded.com.

//! The Qwen4 text decoder on a device: [`crate::model::Qwen4Model`]'s forward with every stage a kernel, its
//! weights resident on the device and the per-sequence state ([`DeviceState`]) held there between calls.
//!
//! ```text
//! x      = embed(tokens) repeated into hc streams       Ops::embed, kv_expand
//! layer  = ple (PLE layers) -> gated residual(GDN | QSA) -> gated residual(MoE)
//! h      = read of the model-level mixer                 no final norm
//! logits = lm_head(h)                                    Ops::matmul
//! ```
//!
//! A gated residual is `rmsnorm_streams` (`hc_norm`), the down projection, SiLU, the up projection and
//! `gated_residual_read` into the sublayer input, the inject projection beside it, and `gated_residual_write` after
//! the sublayer. Its two projections that divide by the stream count (`down(n) / hc`, `W n / hc`) read the normalized
//! streams scaled by `1 / hc` (`axpy` into a zeroed buffer), so the weights stay as stored; for a power-of-two stream
//! count the scaling is exact.
//!
//! # Weights in the encoding they are stored in
//!
//! When the [`Weights`] have a stored form ([`Weights::stored`]: a safetensors release, a GGUF file) every linear is
//! held at the tier that keeps its stored encoding ([`Weights::stored_tier`]): BF16 as BF16, FP8 with its scale grid,
//! Q8_0 as group-wise int8 (a byte repack), Q4_K and Q5_K as K-quants; nothing is widened to f32. Norm gains,
//! convolution taps and the Gated DeltaNet decay vectors are small vectors the kernels read as f32. The routed experts
//! are held per projection as banks of the same kind ([`moe`]). The PLE table never comes to the device: a PLE layer
//! reads the rows its tokens hash to from the [`Weights`] per call. Weights without a stored form (the tiny reference
//! goldens' f32 tensors) are held as f32.
//!
//! What crosses to the host per call: the token ids (and, on PLE layers, the N-gram hash of them and the table rows it
//! names, read from the [`Weights`]) go up; the logits come back. Nothing else is read back unless a [`Trace`] asks
//! for its taps.
//!
//! # Over several cards
//!
//! [`Qwen4Device::new_sharded`] holds contiguous layer ranges on different cards (`model::shard::Shard`, placed by
//! `qwen4exp::placement`): the embedding on the first stage, the model-level mixer and the head on the last, each
//! layer's weights and every sequence's state in that layer on its own stage's card. The four-stream residual is the
//! only value that crosses a cut, carried through the host (`model::shard::carry`, lossless in f32), so a split
//! computes the single card's numbers; the stages of one call run one after the other. Every linear runs through `model::ops::Ops` (the provider and kernel-selection seam); the reference
//! kernels a faster candidate replaces are named where they are dispatched.
//!
//! # A batch of sequences in one forward
//!
//! [`Qwen4Device::forward_last_batch`] runs several sequences, each with its own [`DeviceState`] and its own number of
//! rows, as one call: their rows are stacked (sequence after sequence, a [`Span`] each), so every row-wise stage (the
//! embedding, the gated residuals' norms, projections, reads and writes, every linear of the token mixers and of the
//! PLE, the MoE block with its tokens grouped by expert across the whole batch, the head) runs once over the batch and
//! reads its weights once. Only what reads a sequence's own state runs per sequence over its rows: a PLE layer's
//! N-gram hash (host) and dilated convolution window, a GDN layer's convolution window and recurrent state (when every
//! sequence brings one row, the decode step over the whole batch, its states gathered into one slab and scattered
//! back: `model::gdn_mixer::gdn_mixer_decode_fwd`; otherwise each sequence's chunk in turn), and a QSA layer's cache
//! append, pooling, indexer scores, top-k selection and sparse read. A one-sequence call is the same code with one
//! span.

mod gdn;
mod moe;
mod mtp;
mod ple;
mod qsa;
mod verify;

use checkpoint::packed::{BoundedWorkspace, MemoryBudget};
use checkpoint::TensorSource;
use gpu_core::select::Dtype;
use gpu_core::{f, DeviceBuffer, Gpu, Step};
use model::ops::{Ops, Weight};

use crate::config::{LayerType, TextConfig};
use crate::import::Qwen4Source;
use crate::trace::Trace;
use crate::weights::Weights;
use crate::Qwen4Config;

pub use gdn::GdnStateView;
pub use mtp::{HeadSeq, HeadState, HeadStep};
pub use qsa::QsaCacheView;
pub use verify::VerifyTape;

use verify::LayerSnaps;

/// Elements of a tensor read from the [`Weights`] and uploaded at a time.
const UPLOAD_BLOCK: u64 = 1 << 22;

/// Host bytes a packed load stages at once (one tile of a tensor on its way to the device).
const STAGING_BYTES: u64 = 256 << 20;

/// The kernels the device forward dispatches beyond the host model's and the op façade's.
const KERNELS: &[(&str, &str)] = &[
    ("rmsnorm_streams", kernels::RMSNORM_STREAMS),
    ("gated_residual_read", kernels::GATED_RESIDUAL_READ),
    ("gated_residual_write", kernels::GATED_RESIDUAL_WRITE),
    ("qsa_pool_keys", kernels::QSA_POOL_KEYS),
    ("qsa_selection_rows", kernels::QSA_SELECTION_ROWS),
    ("paged_sparse_attn", kernels::PAGED_SPARSE_ATTN),
    ("engram_gated_value", kernels::ENGRAM_GATED_VALUE),
    ("rope2d_partial", kernels::ROPE2D_PARTIAL),
    ("copy_cols", kernels::COPY_COLS),
    ("causal_conv1d_step", kernels::CAUSAL_CONV1D_STEP),
    ("splice", kernels::SPLICE),
    ("kv_expand", kernels::KV_EXPAND),
    ("mirage_sigmoid_mul", kernels::MIRAGE_SIGMOID_MUL),
    ("silu", kernels::SILU),
    ("add2", kernels::ADD2),
    ("axpy", kernels::AXPY),
    ("router_topk_compact", kernels::ROUTER_TOPK_COMPACT),
    ("moe_group_counts", kernels::MOE_GROUP_COUNTS),
    ("moe_group_perm_emit", kernels::MOE_GROUP_PERM_EMIT),
    ("moe_group_combine", kernels::MOE_GROUP_COMBINE),
    ("scan_block", kernels::SCAN_BLOCK),
    ("scan_add", kernels::SCAN_ADD),
    ("matmul_reg3_grouped", kernels::MATMUL_REG3_GROUPED),
];

/// Every kernel a [`Qwen4Device`]'s `Gpu` must hold: the host model's ([`crate::model::pipelines`]), the op façade's
/// (`model::ops::kernel_list`, its norms), the indexer's (`model::lightning_index::KERNELS`) and the device forward's own.
#[must_use]
pub fn pipelines() -> Vec<(&'static str, &'static str)> {
    let mut list = crate::model::pipelines();
    model::ops::extend_kernel_list(&mut list, model::ops::kernel_list());
    model::ops::extend_kernel_list(&mut list, model::ops::norm_kernels());
    model::ops::extend_kernel_list(&mut list, &model::lightning_index::KERNELS);
    model::ops::extend_kernel_list(&mut list, KERNELS);
    // The weight-decode tiers a packed weight is read through on a device without its native product.
    model::ops::extend_kernel_list(&mut list, model::ops::training_kernel_list());
    model::ops::extend_kernel_list(&mut list, &moe::pipelines());
    list
}

/// Device bytes one sequence's state holds after `tokens` tokens: every Gated DeltaNet layer's recurrent state and
/// convolution window, every QSA cache at the capacity it has grown to, every PLE layer's convolution window.
#[must_use]
pub fn state_bytes(text: &TextConfig, tokens: usize) -> u64 {
    (0..text.num_hidden_layers).map(|l| layer_state_bytes(text, l, tokens)).sum()
}

/// Device bytes of decoder layer `l`'s state for one sequence of `tokens` tokens: what [`state_bytes`] sums over the
/// layers.
#[must_use]
pub fn layer_state_bytes(text: &TextConfig, l: usize, tokens: usize) -> u64 {
    let g = &text.gdn;
    let (key_dim, value_dim) = (g.num_key_heads * g.key_head_dim, g.num_value_heads * g.value_head_dim);
    let mixer = match text.layer_types[l] {
        LayerType::LinearAttention => 4 * (g.num_value_heads * g.key_head_dim * g.value_head_dim + (2 * key_dim + value_dim) * (g.conv_kernel_dim - 1)) as u64,
        LayerType::FullAttention => qsa::QsaCache::bytes(text, tokens),
    };
    let ple = if text.ple.layers.contains(&l) { 4 * (text.hc.count * text.hidden_size * (text.ple.conv_kernel_size - 1) * text.ple.ngram_size) as u64 } else { 0 };
    mixer + ple
}

/// Device bytes one sequence's MTP head cache holds after `tokens` tokens (the block's QSA cache).
#[must_use]
pub fn mtp_state_bytes(text: &TextConfig, tokens: usize) -> u64 {
    qsa::QsaCache::bytes(text, tokens)
}

/// Kernel slots on the model's device, resolved by name once.
#[derive(Clone, Copy)]
pub(crate) struct Slots {
    rmsnorm_streams: usize,
    read: usize,
    write: usize,
    kv_expand: usize,
    silu: usize,
    add2: usize,
    axpy: usize,
    copy_cols: usize,
}

impl Slots {
    fn resolve(g: &Gpu) -> Slots {
        let k = |name: &str| model::block::kernel_slot(g, name);
        Slots {
            rmsnorm_streams: k("rmsnorm_streams"),
            read: k("gated_residual_read"),
            write: k("gated_residual_write"),
            kv_expand: k("kv_expand"),
            silu: k("silu"),
            add2: k("add2"),
            axpy: k("axpy"),
            copy_cols: k("copy_cols"),
        }
    }
}

/// The rows one sequence holds in a batched call: `rows` rows from row `start` of every stacked buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Span {
    pub(crate) start: u32,
    pub(crate) rows: u32,
}

impl Span {
    /// The spans of sequences of `lens` rows stacked one after the other.
    fn stacked(lens: impl IntoIterator<Item = usize>) -> Vec<Span> {
        let mut start = 0;
        lens.into_iter()
            .map(|n| {
                let span = Span { start, rows: n as u32 };
                start += n as u32;
                span
            })
            .collect()
    }
}

/// What every sublayer forward shares: the device, the op façade, the kernel slots and the configuration.
pub(crate) struct Ctx {
    pub(crate) g: Gpu,
    pub(crate) ops: Ops,
    pub(crate) slots: Slots,
    pub(crate) text: TextConfig,
    /// The stored-bank products' context, made when the first FP8 expert bank is uploaded.
    pub(crate) stored_banks: std::cell::OnceCell<model::moe::StoredBankCtx>,
}

impl Ctx {
    /// `y [rows, n] = x [rows, k] @ wᵀ` through the op façade, appended to `s`.
    pub(crate) fn linear(&self, s: &mut Vec<Step>, w: &Weight, x: &DeviceBuffer, rows: u32) -> DeviceBuffer {
        let y = self.g.storage(u64::from(rows) * u64::from(w.n()));
        let act = self.ops.act_for(s, &[w], x, 0, rows, w.k());
        self.ops.matmul(s, w, &act, &y, 0);
        y
    }

    /// `out = a + b` over `total` elements.
    pub(crate) fn add(&self, a: &DeviceBuffer, b: &DeviceBuffer, total: u32) -> (DeviceBuffer, Step) {
        let out = self.g.storage(u64::from(total));
        let step = self.g.step(self.slots.add2, &[a, b, &out], &[total], total);
        (out, step)
    }

    /// `out = s * x` over `total` elements.
    pub(crate) fn scaled(&self, x: &DeviceBuffer, s: f32, total: u32) -> (DeviceBuffer, Step) {
        let out = self.g.storage(u64::from(total));
        let step = self.g.step(self.slots.axpy, &[&out, x], &[total, f(s)], total);
        (out, step)
    }

    /// `y [rows, n] = x [rows, k] @ wᵀ` for a projection held whole or in row blocks: the blocks' outputs are written
    /// side by side into one `[rows, n]` buffer.
    pub(crate) fn linear_any(&self, s: &mut Vec<Step>, lin: &Linear, x: &DeviceBuffer, rows: u32) -> DeviceBuffer {
        let parts = match lin {
            Linear::One(w) => return self.linear(s, w, x, rows),
            Linear::Parts(parts) => parts,
        };
        let n: u32 = parts.iter().map(Weight::n).sum();
        let y = self.g.storage(u64::from(rows) * u64::from(n));
        let mut col = 0;
        for w in parts {
            let part = self.linear(s, w, x, rows);
            s.push(self.copy_rows(&part, &y, rows, w.n(), (w.n(), 0), (n, col)));
            col += w.n();
        }
        y
    }

    /// `out = silu(x)` over `total` elements.
    pub(crate) fn silu(&self, x: &DeviceBuffer, total: u32) -> (DeviceBuffer, Step) {
        let out = self.g.storage(u64::from(total));
        let step = self.g.step(self.slots.silu, &[x, &out], &[total], total);
        (out, step)
    }

    /// `out [rows, streams * d] = rms(x per d-wide stream) * gain`, the gain spanning the row.
    pub(crate) fn rmsnorm_streams(&self, x: &DeviceBuffer, gain: &DeviceBuffer, rows: u32, streams: u32, d: u32) -> (DeviceBuffer, Step) {
        let out = self.g.storage(u64::from(rows * streams * d));
        let step = self.g.dispatch(self.slots.rmsnorm_streams, &[x, gain, &out], &[d, streams, rows, f(self.text.rms_norm_eps as f32)], gpu_core::Dispatch::Workgroups(rows * streams));
        (out, step)
    }

    /// Copies `rows` rows of `cnt` words from `src` (row stride `src_stride`) to `dst` (row stride `dst_stride`,
    /// starting at word `dst_off`).
    pub(crate) fn copy_rows(&self, src: &DeviceBuffer, dst: &DeviceBuffer, rows: u32, cnt: u32, (src_stride, src_off): (u32, u32), (dst_stride, dst_off): (u32, u32)) -> Step {
        self.g.step(self.slots.copy_cols, &[src, dst], &[rows, cnt, src_stride, src_off, dst_stride, dst_off], rows * cnt)
    }

    /// The rows of `span` of the stacked `[rows, width]` buffer `buf`: `buf` itself when the span is the whole batch,
    /// else a copy (submitted).
    pub(crate) fn span_rows(&self, buf: &DeviceBuffer, width: u32, span: Span, total_rows: u32) -> DeviceBuffer {
        if span.start == 0 && span.rows == total_rows {
            return buf.clone();
        }
        let out = self.g.storage(u64::from(span.rows * width));
        self.g.submit(&[], &[self.copy_rows(buf, &out, span.rows, width, (width, span.start * width), (width, 0))]);
        out
    }

    /// Writes the `[span.rows, width]` rows `part` into rows `span` of the stacked buffer `into` (submitted); nothing
    /// when `part` is `into`.
    pub(crate) fn put_span_rows(&self, part: &DeviceBuffer, into: &DeviceBuffer, width: u32, span: Span) {
        if part.alloc_id() == into.alloc_id() {
            return;
        }
        self.g.submit(&[], &[self.copy_rows(part, into, span.rows, width, (width, 0), (width, span.start * width))]);
    }

    /// Records `rows x width` words of `buf` under `name` when a trace is on.
    pub(crate) fn tap(&self, trace: &mut Option<&mut Trace>, name: impl FnOnce() -> String, buf: &DeviceBuffer, len: usize) {
        if let Some(trace) = trace {
            let values = self.g.read(buf, len);
            trace.put(name, &values);
        }
    }
}

/// A projection on the device: one weight, or row blocks stored in encodings that cannot be joined into one (each in
/// its own), whose outputs sit side by side.
pub(crate) enum Linear {
    One(Weight),
    Parts(Vec<Weight>),
}

impl Linear {
    pub(crate) fn weights(&self) -> &[Weight] {
        match self {
            Linear::One(w) => std::slice::from_ref(w),
            Linear::Parts(parts) => parts,
        }
    }
}

/// Reads canonical tensors from a [`Weights`] onto the device: vectors as f32 in bounded blocks, linears at the tier
/// that holds their stored encoding (see this module's doc).
pub(crate) struct Upload<'a> {
    pub(crate) g: &'a Gpu,
    pub(crate) ops: &'a Ops,
    pub(crate) w: &'a dyn Weights,
    /// The weights as stored ([`Weights::stored`]), taken once for the whole load.
    pub(crate) stored: Option<Box<dyn TensorSource + 'a>>,
    staging: BoundedWorkspace,
    /// The stored-bank products' context, made by the first FP8 expert bank and kept by the model's [`Ctx`].
    pub(crate) stored_banks: std::cell::OnceCell<model::moe::StoredBankCtx>,
}

impl<'a> Upload<'a> {
    /// An upload of `w`'s tensors onto `g` through `ops`, reading `w`'s stored form when it has one.
    pub(crate) fn new(g: &'a Gpu, ops: &'a Ops, w: &'a dyn Weights) -> Upload<'a> {
        Upload { g, ops, w, stored: w.stored(), staging: BoundedWorkspace::new(MemoryBudget::new(STAGING_BYTES, 0)), stored_banks: std::cell::OnceCell::new() }
    }

    /// `name` whole, as f32.
    pub(crate) fn tensor(&self, name: &str) -> Result<DeviceBuffer, String> {
        self.stacked(&[name])
    }

    /// The tensors `names` concatenated in order (rows stacked for row-major weights), as f32.
    pub(crate) fn stacked(&self, names: &[&str]) -> Result<DeviceBuffer, String> {
        let sizes = names.iter().map(|n| self.w.numel(n)).collect::<Result<Vec<u64>, String>>()?;
        let buf = self.g.storage(sizes.iter().sum::<u64>().max(1));
        let mut at = 0u64;
        for (name, &numel) in names.iter().zip(&sizes) {
            for start in (0..numel).step_by(UPLOAD_BLOCK as usize) {
                let len = UPLOAD_BLOCK.min(numel - start);
                self.g.write_f32_at(&buf, at + start, &self.w.read(name, start, len)?);
            }
            at += numel;
        }
        Ok(buf)
    }

    /// The `[n, k]` linear `name` as an op-façade weight, at the tier that holds its stored encoding.
    pub(crate) fn linear(&self, name: &str, n: usize, k: usize) -> Result<Weight, String> {
        let numel = self.w.numel(name)?;
        if numel != (n * k) as u64 {
            return Err(format!("qwen4exp: {name} holds {numel} values, a [{n}, {k}] linear needs {}", n * k));
        }
        match &self.stored {
            None => Ok(Weight::dense_f32(self.tensor(name)?, n as u32, k as u32)),
            Some(src) => stored_linear(self.ops, src.as_ref(), name, n, k, self.w.stored_tier(name)?, &self.staging),
        }
    }

    /// The linears `names` (`rows[i]` rows each, `k` columns) as one projection of their stacked rows: one weight when
    /// they are held at one float tier (joined exactly), else one weight per part in its own stored encoding.
    pub(crate) fn linear_rows(&self, names: &[&str], rows: &[usize], k: usize) -> Result<Linear, String> {
        let n: usize = rows.iter().sum();
        let Some(src) = self.stored.as_deref() else {
            return Ok(Linear::One(Weight::dense_f32(self.stacked(names)?, n as u32, k as u32)));
        };
        let tiers = names.iter().map(|name| self.w.stored_tier(name)).collect::<Result<Vec<_>, String>>()?;
        let float = |t: Dtype| matches!(t, Dtype::F32 | Dtype::BF16 | Dtype::F16);
        if float(tiers[0]) && tiers.iter().all(|t| *t == tiers[0]) {
            let w = model::ops::upload_fused_from_source(self.ops, src, names, n, k, tiers[0], &self.staging)?;
            return held_as(w, tiers[0], &format!("{names:?}"));
        }
        let mut parts = names.iter().zip(rows).map(|(name, &n)| self.linear(name, n, k)).collect::<Result<Vec<_>, String>>()?;
        Ok(if parts.len() == 1 { Linear::One(parts.remove(0)) } else { Linear::Parts(parts) })
    }
}

/// Upload `name` of `src` as an `[n, k]` weight of tier `tier`, the tier its stored encoding is held at: a K-quant from
/// its lent blocks, int8 by the bounded repack (a Q8_0 tensor exactly), a float tier chunk by chunk, FP8 and the
/// microscaled formats as stored.
fn stored_linear(ops: &Ops, src: &dyn TensorSource, name: &str, n: usize, k: usize, tier: Dtype, staging: &BoundedWorkspace) -> Result<Weight, String> {
    let w = match tier {
        Dtype::Q4K | Dtype::Q8K => gguf::upload_weight(ops, src, name, n, k, tier, staging).ok_or_else(|| format!("qwen4exp: {name} is not lent as {tier:?} blocks"))?,
        Dtype::F32 | Dtype::BF16 | Dtype::F16 | Dtype::I8 => Weight::upload_from(ops, src, name, n, k, tier)?,
        _ => model::ops::upload_preserved(ops, src, name, n, k, staging)?,
    };
    match held_as(w, tier, name)? {
        Linear::One(w) => Ok(w),
        Linear::Parts(_) => unreachable!("one weight in, one weight out"),
    }
}

/// `w`, refused by name when the device holds it at another tier than `tier` (a tier the device would widen).
fn held_as(w: Weight, tier: Dtype, what: &str) -> Result<Linear, String> {
    if w.dtype() != tier {
        return Err(format!("qwen4exp: {what} is stored as {tier:?} but the device would hold it as {:?}", w.dtype()));
    }
    Ok(Linear::One(w))
}

/// One gated residual's weights on the device: the `hc_norm` gain as applied, the low-rank read gate and (except for
/// the read-only model-level mixer) the inject projection, both divisions by the stream count folded in.
pub(crate) struct Residual {
    gain: DeviceBuffer,
    down: Weight,
    up: Weight,
    inject: Option<Weight>,
}

impl Residual {
    fn weights(&self) -> impl Iterator<Item = &Weight> {
        [&self.down, &self.up].into_iter().chain(self.inject.as_ref())
    }
}

/// What a gated residual's read produced: the sublayer input and the inject logits `W n / hc`.
pub(crate) struct Read {
    pub(crate) read: DeviceBuffer,
    inject: Option<DeviceBuffer>,
}

impl Residual {
    fn upload(up: &Upload, text: &TextConfig, prefix: &str, with_inject: bool) -> Result<Residual, String> {
        let (hc, width, rank) = (text.hc.count, text.hc.count * text.hidden_size, text.hc.lowrank);
        let name = |leaf: &str| format!("{prefix}.{leaf}.weight");
        let inject = if with_inject { Some(up.linear(&name("block_inject_weight"), hc, width)?) } else { None };
        Ok(Residual {
            gain: up.tensor(&name("hc_norm"))?,
            down: up.linear(&name("input_mix_weight_down"), rank, width)?,
            up: up.linear(&name("input_mix_weight_up"), width, rank)?,
            inject,
        })
    }

    /// The sublayer input `[rows, hidden]` of the streams `x [rows, hc * hidden]` and the inject logits, traced under
    /// `prefix`.
    fn read(&self, c: &Ctx, x: &DeviceBuffer, rows: u32, prefix: &str, trace: &mut Option<&mut Trace>) -> Read {
        let (hc, d) = (c.text.hc.count as u32, c.text.hidden_size as u32);
        let mut s = Vec::new();
        let (normed, step) = c.rmsnorm_streams(x, &self.gain, rows, hc, d);
        s.push(step);
        let (per_stream, step) = c.scaled(&normed, 1.0 / hc as f32, rows * hc * d);
        s.push(step);
        let pre = c.linear(&mut s, &self.down, &per_stream, rows);
        let (hidden, step) = c.silu(&pre, rows * self.down.n());
        s.push(step);
        let logits = c.linear(&mut s, &self.up, &hidden, rows);
        let read = c.g.storage(u64::from(rows * d));
        s.push(c.g.step(c.slots.read, &[&normed, &logits, &read], &[rows, hc, d], rows * d));
        let inject = self.inject.as_ref().map(|w| c.linear(&mut s, w, &per_stream, rows));
        c.g.submit(&[], &s);
        let len = (rows * hc * d) as usize;
        c.tap(trace, || format!("{prefix}.in"), x, len);
        c.tap(trace, || format!("{prefix}.hc_norm.out"), &normed, len);
        c.tap(trace, || format!("{prefix}.read"), &read, (rows * d) as usize);
        Read { read, inject }
    }

    /// `x + 2 sigmoid(inject) * out` into every stream, a new `[rows, hc * hidden]` buffer.
    fn write(&self, c: &Ctx, x: &DeviceBuffer, out: &DeviceBuffer, read: &Read, rows: u32) -> DeviceBuffer {
        let (hc, d) = (c.text.hc.count as u32, c.text.hidden_size as u32);
        let inject = read.inject.as_ref().expect("qwen4exp: a read-only gated residual has no write");
        let y = c.g.storage(u64::from(rows * hc * d));
        c.g.submit(&[], &[c.g.step(c.slots.write, &[x, out, inject, &y], &[rows, hc, d], rows * hc * d)]);
        y
    }
}

/// One decoder layer's token mixer on the device (boxed: the two differ in size by their kernel slots).
enum Mixer {
    Gdn(Box<gdn::GdnLayer>),
    Qsa(Box<qsa::QsaLayer>),
}

struct Layer {
    ple: Option<ple::PleLayer>,
    attn: Residual,
    mixer: Mixer,
    mlp: Residual,
    moe: moe::MoeLayer,
}

/// What one sequence carries in one layer on the device.
enum LayerState {
    /// A Gated DeltaNet layer: its recurrent state and convolution window.
    Gdn { gdn: gdn::GdnState, ple: Option<ple::PleState> },
    /// A QSA layer: its key/value and indexer cache.
    Qsa { cache: qsa::QsaCache, ple: Option<ple::PleState> },
}

/// One sequence's state in every layer, on the device, and how many tokens it has seen.
pub struct DeviceState {
    layers: Vec<LayerState>,
    len: usize,
}

impl DeviceState {
    /// Tokens the sequence has seen.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// The Qwen4 text decoder with every stage a kernel, weights resident on one card or split by layer range over
/// several (module documentation).
pub struct Qwen4Device<W: Weights> {
    weights: W,
    /// One context per card, in layer order: the first holds the embedding, the last the mixer and the head.
    stages: Vec<Ctx>,
    /// The stage each decoder layer is held on.
    stage_of: Vec<usize>,
    embed: Weight,
    head: Weight,
    mixer: Residual,
    layers: Vec<Layer>,
    /// The MTP head, on the last stage's card, when one is attached ([`Self::attach_mtp`]).
    mtp: Option<mtp::MtpBlock>,
}

impl Qwen4Device<Qwen4Source> {
    /// The decoder of an opened release.
    pub fn from_release(gpu: Gpu, cfg: &Qwen4Config, source: Qwen4Source) -> Result<Self, String> {
        Self::new(gpu, cfg.text.clone(), source)
    }
}

impl<W: Weights> Qwen4Device<W> {
    /// The decoder `text` describes over `weights`, uploaded to `gpu`, whose pipeline list must hold [`pipelines`].
    pub fn new(gpu: Gpu, text: TextConfig, weights: W) -> Result<Self, String> {
        let layers = text.num_hidden_layers;
        Self::new_sharded(vec![(gpu, model::Shard::whole(layers))], text, weights)
    }

    /// The decoder split over `stages`: each a card's device (whose pipeline list holds [`pipelines`]) and the
    /// contiguous layer range it holds, in layer order, the first holding the embedding and the last the head
    /// (`model::shard::plan_fewest_devices`' placements, `qwen4exp::placement::place`).
    pub fn new_sharded(stages: Vec<(Gpu, model::Shard)>, text: TextConfig, weights: W) -> Result<Self, String> {
        let n = text.num_hidden_layers;
        let shards: Vec<&model::Shard> = stages.iter().map(|(_, s)| s).collect();
        let contiguous = shards.windows(2).all(|w| w[0].end == w[1].start && !w[0].head && !w[1].embed);
        let ends = shards.first().is_some_and(|s| s.start == 0 && s.embed) && shards.last().is_some_and(|s| s.end == n && s.head);
        if !(contiguous && ends) || shards.iter().any(|s| s.start > s.end) {
            return Err(format!("qwen4exp: stages {:?} do not cover the {n} layers in order, embedding first and head last", shards.iter().map(|s| (s.start..s.end, s.embed, s.head)).collect::<Vec<_>>()));
        }
        let (d, vocab) = (text.hidden_size, text.vocab_size);
        let mut ctxs = Vec::with_capacity(stages.len());
        let mut stage_of = Vec::with_capacity(n);
        let mut layers = Vec::with_capacity(n);
        let (mut embed, mut head, mut mixer) = (None, None, None);
        for (s, (gpu, shard)) in stages.into_iter().enumerate() {
            if let Some((name, _)) = pipelines().into_iter().find(|(name, _)| gpu.kernel_index(name).is_none()) {
                return Err(format!("qwen4exp: kernel {name} is not in stage {s}'s pipeline list"));
            }
            let mut ops = Ops::new(gpu.share())?;
            // Int8 and K-quant weights stay packed on every device: one without native int8 products reads them as floats.
            ops.hold_packed_by_float_read();
            // A row's logits must not depend on how many rows share its forward (decode batches, verify rows, chunks).
            ops.set_batch_invariant(true);
            // Every call allocates its temporaries afresh (a decode step a few hundred): both handles keep the freed
            // blocks for the next call instead of returning them to the driver, whose free waits for the device.
            gpu.hold_freed_blocks(true);
            ops.gpu().hold_freed_blocks(true);
            let slots = Slots::resolve(&gpu);
            let stored_banks = {
                let up = Upload::new(&gpu, &ops, &weights);
                if shard.embed {
                    embed = Some(up.linear("tok.weight", vocab, d)?);
                }
                if shard.head {
                    head = Some(match (&embed, text.tie_word_embeddings) {
                        // A tied head on the embedding's own card is that weight; on another card it is uploaded again.
                        (Some(e), true) if shard.embed => e.clone(),
                        (_, true) => up.linear("tok.weight", vocab, d)?,
                        (_, false) => up.linear("lm_head.weight", vocab, d)?,
                    });
                    mixer = Some(Residual::upload(&up, &text, "hyper_connection_mixer", false)?);
                }
                for l in shard.start..shard.end {
                    let ple_index = text.ple.layers.iter().position(|&p| p == l);
                    let block = |sub: &str| format!("blocks.{l}.{sub}");
                    layers.push(Layer {
                        ple: ple_index.map(|i| ple::PleLayer::upload(&up, &text, l, i)).transpose()?,
                        attn: Residual::upload(&up, &text, &block("attn_hyper_connection"), true)?,
                        mixer: match text.layer_types[l] {
                            LayerType::LinearAttention => Mixer::Gdn(Box::new(gdn::GdnLayer::upload(&up, &text, l)?)),
                            LayerType::FullAttention => Mixer::Qsa(Box::new(qsa::QsaLayer::upload(&up, &text, l)?)),
                        },
                        mlp: Residual::upload(&up, &text, &block("mlp_hyper_connection"), true)?,
                        moe: moe::MoeLayer::upload(&up, &text, l)?,
                    });
                    stage_of.push(s);
                }
                up.stored_banks
            };
            ctxs.push(Ctx { g: gpu, ops, slots, text: text.clone(), stored_banks });
        }
        let missing = |what: &str| format!("qwen4exp: no stage holds the {what}");
        Ok(Qwen4Device { weights, stages: ctxs, stage_of, embed: embed.ok_or_else(|| missing("embedding"))?, head: head.ok_or_else(|| missing("head"))?, mixer: mixer.ok_or_else(|| missing("mixer"))?, layers, mtp: None })
    }

    pub fn text(&self) -> &TextConfig {
        &self.stages[0].text
    }

    /// The cards the model is held on, in layer order, with the layers each holds.
    pub fn stages(&self) -> Vec<(&Gpu, std::ops::Range<usize>)> {
        (0..self.stages.len()).map(|s| (&self.stages[s].g, self.stage_of.iter().position(|&o| o == s).unwrap_or(0)..self.stage_of.iter().rposition(|&o| o == s).map_or(0, |l| l + 1))).collect()
    }

    /// Layer `l`'s stage.
    fn ctx(&self, l: usize) -> &Ctx {
        &self.stages[self.stage_of[l]]
    }

    /// Device bytes of the weights by the tier each is held at (vectors and the f32 gains excluded): what the stored
    /// encodings cost on the card.
    pub fn held_bytes(&self) -> Vec<(Dtype, u64)> {
        let mut held: Vec<(Dtype, u64)> = Vec::new();
        let mut add = |(dtype, bytes): (Dtype, u64)| match held.iter_mut().find(|(d, _)| *d == dtype) {
            Some((_, total)) => *total += bytes,
            None => held.push((dtype, bytes)),
        };
        let of = |w: &Weight| (w.dtype(), w.resident_bytes());
        [&self.embed, &self.head].into_iter().chain(self.mixer.weights()).for_each(|w| add(of(w)));
        for layer in &self.layers {
            layer.attn.weights().chain(layer.mlp.weights()).for_each(|w| add(of(w)));
            layer.ple.iter().flat_map(|p| p.weights()).for_each(|w| add(of(w)));
            match &layer.mixer {
                Mixer::Gdn(g) => g.weights().into_iter().for_each(|w| add(of(w))),
                Mixer::Qsa(q) => q.weights().into_iter().for_each(|w| add(of(w))),
            }
            layer.moe.held().into_iter().for_each(&mut add);
        }
        if let Some(head) = &self.mtp {
            head.weights().into_iter().for_each(|w| add(of(w)));
            head.held().into_iter().for_each(&mut add);
        }
        held
    }

    /// The device the model runs on (its first stage's, when it is split).
    pub fn gpu(&self) -> &Gpu {
        &self.stages[0].g
    }

    /// The state of a sequence that has seen nothing.
    pub fn fresh_state(&self) -> DeviceState {
        let layers = self
            .layers
            .iter()
            .enumerate()
            .map(|(l, layer)| {
                let c = self.ctx(l);
                let ple = layer.ple.as_ref().map(|p| p.fresh_state(c));
                match &layer.mixer {
                    Mixer::Gdn(gdn) => LayerState::Gdn { gdn: gdn.fresh_state(c), ple },
                    Mixer::Qsa(_) => LayerState::Qsa { cache: qsa::QsaCache::new(c), ple },
                }
            })
            .collect();
        DeviceState { layers, len: 0 }
    }

    /// A copy of `state` on the device: a sequence resumed from it continues exactly as `state` would.
    pub fn fork_state(&self, state: &DeviceState) -> DeviceState {
        let layers = self
            .layers
            .iter()
            .zip(&state.layers)
            .enumerate()
            .map(|(l, (layer, s))| {
                let c = self.ctx(l);
                let fork_ple = |ple: &Option<ple::PleState>| ple.as_ref().map(|p| layer.ple.as_ref().expect("a PLE state belongs to a PLE layer").fork_state(c, p));
                match (&layer.mixer, s) {
                    (Mixer::Gdn(g), LayerState::Gdn { gdn, ple }) => LayerState::Gdn { gdn: g.fork_state(c, gdn), ple: fork_ple(ple) },
                    (Mixer::Qsa(_), LayerState::Qsa { cache, ple }) => LayerState::Qsa { cache: cache.fork(c), ple: fork_ple(ple) },
                    _ => unreachable!("a state is made for its model's layers"),
                }
            })
            .collect();
        DeviceState { layers, len: state.len }
    }

    /// Device bytes one sequence's state holds after `tokens` tokens ([`state_bytes`]).
    pub fn state_bytes(&self, tokens: usize) -> u64 {
        state_bytes(self.text(), tokens)
    }

    /// The next-token logits `[vocab]` after `tokens` (a prompt chunk or one decoded token), advancing `state`: the
    /// head runs on the last row only.
    pub fn forward_last(&self, state: &mut DeviceState, tokens: &[u32]) -> Result<Vec<f32>, String> {
        Ok(self.run(&mut [state], &[tokens], None, Pass::LAST, None)?.logits.remove(0))
    }

    /// [`Self::forward_last`] for several sequences in one forward (module documentation): `tokens[i]` (one decoded
    /// token, or a chunk) continues `states[i]`; the next-token logits `[vocab]` of each, in order. Every sequence's
    /// numbers are the ones it computes alone, up to the reduction order of the row-batched products.
    pub fn forward_last_batch(&self, states: &mut [&mut DeviceState], tokens: &[&[u32]]) -> Result<Vec<Vec<f32>>, String> {
        Ok(self.run(states, tokens, None, Pass::LAST, None)?.logits)
    }

    /// [`Self::forward_last_batch`] that also keeps the streams every row leaves the last decoder layer with, before the
    /// model-level mixer (`[rows, hc * hidden]`, stacked as the rows are, on the card that holds the head): the `h` the
    /// MTP head pairs with the next token.
    pub fn forward_last_batch_streams(&self, states: &mut [&mut DeviceState], tokens: &[&[u32]]) -> Result<(Vec<Vec<f32>>, DeviceBuffer), String> {
        let ran = self.run(states, tokens, None, Pass { all_rows: false, streams: true }, None)?;
        Ok((ran.logits, ran.streams.expect("the pass keeps its streams")))
    }

    /// A speculative verify (module [`verify`]): `tokens[i]` (a sequence's next input and the proposals after it) continues
    /// `states[i]` as a chunk would, every row's logits returned, and each sequence's state after every row but its last
    /// kept so that [`Self::commit_verify`] can return it to any row boundary. The Gated DeltaNet rows are decode steps
    /// taken one row at a time (the same kernels and order as a plain decode step), the QSA rows a chunk, the PLE rows a
    /// chunk whose window and history are also continued over each prefix.
    pub fn forward_verify(&self, states: &mut [&mut DeviceState], tokens: &[&[u32]]) -> Result<Verified, String> {
        let mut tape = VerifyTape::new(states.iter().map(|s| s.len).collect(), tokens.iter().map(|t| t.len()).collect(), self.layers.len());
        let ran = self.run(states, tokens, None, Pass { all_rows: true, streams: true }, Some(&mut tape))?;
        Ok(Verified { logits: ran.logits, streams: ran.streams.expect("the pass keeps its streams"), tape })
    }

    /// Settle a verify: sequence `i` keeps its first `keep[i]` rows (`1..=` the rows it verified) and is returned to the
    /// state after them: each Gated DeltaNet layer's recurrent state and window and each PLE layer's window and history
    /// taken from the tape, each QSA cache cut to the kept length. `states` are the verify's, in its order.
    pub fn commit_verify(&self, states: &mut [&mut DeviceState], tape: VerifyTape, keep: &[usize]) -> Result<(), String> {
        tape.commit(states, keep)
    }

    /// GDN layer `layer`'s recurrent state and convolution window in `state`, read back; `None` for a QSA layer.
    pub fn gdn_state(&self, state: &DeviceState, layer: usize) -> Option<GdnStateView> {
        match (&self.layers[layer].mixer, &state.layers[layer]) {
            (Mixer::Gdn(g), LayerState::Gdn { gdn, .. }) => Some(g.read_state(self.ctx(layer), gdn)),
            _ => None,
        }
    }

    /// QSA layer `layer`'s cache in `state`, read back; `None` for a GDN layer.
    pub fn qsa_cache(&self, state: &DeviceState, layer: usize) -> Option<QsaCacheView> {
        match (&self.layers[layer].mixer, &state.layers[layer]) {
            (Mixer::Qsa(q), LayerState::Qsa { cache, .. }) => Some(q.read_cache(self.ctx(layer), cache)),
            _ => None,
        }
    }

    /// PLE layer `layer`'s convolution window (read back) and cached context ids in `state`; `None` for another layer.
    pub fn ple_state(&self, state: &DeviceState, layer: usize) -> Option<(Vec<f32>, Vec<i64>)> {
        let ple_state = match &state.layers[layer] {
            LayerState::Gdn { ple, .. } | LayerState::Qsa { ple, .. } => ple.as_ref()?,
        };
        Some(self.layers[layer].ple.as_ref()?.read_state(self.ctx(layer), ple_state))
    }

    /// The logits `[rows, vocab]` of the next `tokens` of the sequence `state` holds (a prompt chunk, or one decoded
    /// token), advancing `state`; the stages a host forward records under the same names recorded in `trace` when one
    /// is given.
    pub fn forward(&self, state: &mut DeviceState, tokens: &[u32], trace: Option<&mut Trace>) -> Result<Vec<f32>, String> {
        Ok(self.run(&mut [state], &[tokens], trace, Pass::ALL, None)?.logits.remove(0))
    }

    /// The token ids of a batch checked and stacked: the ids on the first stage's card and each sequence's span.
    fn stack_tokens(&self, tokens: &[&[u32]]) -> Result<(Vec<u32>, Vec<Span>), String> {
        let vocab = self.text().vocab_size;
        if tokens.is_empty() || tokens.iter().any(|t| t.is_empty()) {
            return Err("qwen4exp: no tokens to run".into());
        }
        if let Some(t) = tokens.iter().flat_map(|t| t.iter()).find(|&&t| t as usize >= vocab) {
            return Err(format!("qwen4exp: token id {t} is outside the {vocab}-token vocabulary"));
        }
        let all: Vec<u32> = tokens.concat();
        u32::try_from(all.len()).map_err(|_| "qwen4exp: too many tokens in one call".to_string())?;
        Ok((all, Span::stacked(tokens.iter().map(|t| t.len()))))
    }

    /// The embedding rows `[rows, hidden]` of `all`, on the card of stage `to`.
    fn embed(&self, all: &[u32], to: usize, trace: &mut Option<&mut Trace>) -> DeviceBuffer {
        let c = &self.stages[0];
        let rows = all.len() as u32;
        let d = c.text.hidden_size as u32;
        let ids = c.g.storage(u64::from(rows));
        c.g.write_at(&ids, 0, all);
        let mut s = Vec::new();
        let embedded = c.g.storage(u64::from(rows * d));
        c.ops.embed(&mut s, &self.embed, &ids, rows, &embedded);
        c.g.submit(&[], &s);
        c.tap(trace, || "embed_tokens.out".into(), &embedded, (rows * d) as usize);
        if to == 0 {
            embedded
        } else {
            model::shard::carry(&c.g, &embedded, (rows * d) as usize, &self.stages[to].g)
        }
    }

    /// The logits of every sequence of a batch (module documentation), the head over every row or each sequence's last;
    /// each state advanced by its tokens. A trace records the batch's stacked rows. A verify pass keeps the per-row
    /// states in `tape`.
    fn run(&self, states: &mut [&mut DeviceState], tokens: &[&[u32]], mut trace: Option<&mut Trace>, pass: Pass, mut tape: Option<&mut VerifyTape>) -> Result<Ran, String> {
        let c = &self.stages[0];
        let text = &c.text;
        let (d, hc, vocab) = (text.hidden_size as u32, text.hc.count as u32, text.vocab_size);
        if states.len() != tokens.len() {
            return Err(format!("qwen4exp: {} states for {} token lists", states.len(), tokens.len()));
        }
        if let Some(st) = states.iter().find(|s| s.layers.len() != self.layers.len()) {
            return Err(format!("qwen4exp: a state of {} layers for a {}-layer model", st.layers.len(), self.layers.len()));
        }
        let (all, spans) = self.stack_tokens(tokens)?;
        let rows = all.len() as u32;
        let embedded = self.embed(&all, 0, &mut trace);
        let mut x = c.g.storage(u64::from(rows * hc * d));
        c.g.submit(&[], &[c.g.step(c.slots.kv_expand, &[&embedded, &x], &[rows, hc, hc, d, d, hc * d, 0], rows * hc * d)]);

        let width = (rows * hc * d) as usize;
        let mut at = 0;
        for (l, layer) in self.layers.iter().enumerate() {
            if self.stage_of[l] != at {
                x = model::shard::carry(&self.stages[at].g, &x, width, &self.ctx(l).g);
                at = self.stage_of[l];
            }
            let mut layer_states: Vec<&mut LayerState> = states.iter_mut().map(|st| &mut st.layers[l]).collect();
            let snaps = tape.as_deref_mut().map(|t| t.layer(l));
            x = self.layer(self.ctx(l), l, layer, &mut layer_states, tokens, &spans, &x, &mut trace, snaps)?;
        }
        for (st, t) in states.iter_mut().zip(tokens) {
            st.len += t.len();
        }
        let last = self.stages.len() - 1;
        if at != last {
            x = model::shard::carry(&self.stages[at].g, &x, width, &self.stages[last].g);
        }
        let c = &self.stages[last];

        let read = self.mixer.read(c, &x, rows, "hyper_connection_mixer", &mut trace);
        let mut s = Vec::new();
        let (head_in, head_rows) = if !pass.all_rows && rows as usize > spans.len() {
            let lasts = c.g.storage(u64::from(spans.len() as u32 * d));
            for (i, span) in spans.iter().enumerate() {
                s.push(c.copy_rows(&read.read, &lasts, 1, d, (d, (span.start + span.rows - 1) * d), (d, i as u32 * d)));
            }
            (lasts, spans.len() as u32)
        } else {
            (read.read, rows)
        };
        let logits = c.linear(&mut s, &self.head, &head_in, head_rows);
        c.g.submit(&[], &s);
        let logits = c.g.read(&logits, head_rows as usize * vocab);
        if let Some(trace) = trace {
            trace.put(|| "logits".into(), &logits);
        }
        let per_seq = |i: usize, span: &Span| if pass.all_rows { span.start as usize * vocab..(span.start + span.rows) as usize * vocab } else { i * vocab..(i + 1) * vocab };
        let logits = spans.iter().enumerate().map(|(i, span)| logits[per_seq(i, span)].to_vec()).collect();
        Ok(Ran { logits, streams: pass.streams.then_some(x) })
    }

    /// Decoder layer `l` (held on `c`) over the stacked streams `x [rows, hc * hidden]` of the batch's sequences
    /// (`spans`, each with its state in `states` and its `tokens`), the new streams returned, every state advanced. A
    /// verify pass (`snaps`) takes the Gated DeltaNet rows one at a time and keeps every state between them.
    #[allow(clippy::too_many_arguments)]
    fn layer(&self, c: &Ctx, l: usize, layer: &Layer, states: &mut [&mut LayerState], tokens: &[&[u32]], spans: &[Span], x: &DeviceBuffer, trace: &mut Option<&mut Trace>, snaps: Option<&mut LayerSnaps>) -> Result<DeviceBuffer, String> {
        let width = (c.text.hc.count * c.text.hidden_size) as u32;
        let rows: u32 = spans.iter().map(|s| s.rows).sum();
        c.tap(trace, || format!("layers.{l}.in"), x, (rows * width) as usize);
        let mut ple_states = Vec::with_capacity(states.len());
        let mut gdn_states = Vec::with_capacity(states.len());
        let mut qsa_caches = Vec::with_capacity(states.len());
        for st in states.iter_mut() {
            match &mut **st {
                LayerState::Gdn { gdn, ple } => {
                    ple_states.extend(ple.as_mut());
                    gdn_states.push(&*gdn);
                }
                LayerState::Qsa { cache, ple } => {
                    ple_states.extend(ple.as_mut());
                    qsa_caches.push(cache);
                }
            }
        }
        let (mut ple_snaps, mut gdn_snaps) = match snaps {
            Some(LayerSnaps { gdn, ple }) => (Some(&mut ple[..]), Some(&mut gdn[..])),
            None => (None, None),
        };
        let mut x = x.clone();
        if let Some(ple) = &layer.ple {
            if ple_states.len() != spans.len() {
                return Err(format!("qwen4exp: layer {l} is a PLE layer but {} of {} states carry its window", ple_states.len(), spans.len()));
            }
            let contribution = ple.forward(c, &self.weights, &mut ple_states, tokens, spans, &x, ple_snaps.take())?;
            c.tap(trace, || format!("layers.{l}.ple.out"), &contribution, (rows * width) as usize);
            let (sum, step) = c.add(&x, &contribution, rows * width);
            c.g.submit(&[], &[step]);
            x = sum;
        }

        let read = layer.attn.read(c, &x, rows, &format!("layers.{l}.attn_hyper_connection"), trace);
        let out = match &layer.mixer {
            Mixer::Gdn(gdn) if gdn_states.len() == spans.len() => match gdn_snaps.take() {
                Some(snaps) if spans.iter().any(|s| s.rows > 1) => verify::gdn_rows(c, l, gdn, &gdn_states, &read.read, spans, snaps),
                _ => gdn.forward(c, l, &gdn_states, &read.read, spans, trace),
            },
            Mixer::Qsa(qsa) if qsa_caches.len() == spans.len() => qsa.forward(c, l, &mut qsa_caches, &read.read, spans, trace)?,
            _ => return Err(format!("qwen4exp: layer {l}'s state is for another mixer")),
        };
        let x = layer.attn.write(c, &x, &out, &read, rows);
        c.tap(trace, || format!("layers.{l}.attn_hyper_connection.write"), &x, (rows * width) as usize);

        let read = layer.mlp.read(c, &x, rows, &format!("layers.{l}.mlp_hyper_connection"), trace);
        let out = layer.moe.forward(c, l, &read.read, rows, trace);
        let x = layer.mlp.write(c, &x, &out, &read, rows);
        c.tap(trace, || format!("layers.{l}.out"), &x, (rows * width) as usize);
        Ok(x)
    }
}

/// Which rows a forward's head reads and whether the streams entering the model-level mixer are kept.
#[derive(Clone, Copy)]
struct Pass {
    /// The head over every row; otherwise over each sequence's last.
    all_rows: bool,
    streams: bool,
}

impl Pass {
    const LAST: Pass = Pass { all_rows: false, streams: false };
    const ALL: Pass = Pass { all_rows: true, streams: false };
}

/// What a batched forward produced.
struct Ran {
    /// Per sequence: `[vocab]` (its last row) or `[rows, vocab]` (every row), as the pass asked.
    logits: Vec<Vec<f32>>,
    /// The stacked streams `[rows, hc * hidden]` entering the model-level mixer, on the last stage's card.
    streams: Option<DeviceBuffer>,
}

/// What [`Qwen4Device::forward_verify`] produced: every row's logits, the streams every row leaves the last layer with,
/// and the per-row states [`Qwen4Device::commit_verify`] settles from.
pub struct Verified {
    /// Per sequence, `[rows, vocab]`: row `j` scores the token after the sequence's `j`-th verified token.
    pub logits: Vec<Vec<f32>>,
    /// `[rows, hc * hidden]`, the sequences' rows stacked in order, on the card that holds the head.
    pub streams: DeviceBuffer,
    pub tape: VerifyTape,
}
