// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Qwen3.5's gated, doubled-`q_proj` GQA mixer internals: the per-head
//! [value|gate] de-interleave, QK-norm, partial M-RoPE, attention, and the
//! sigmoid output gate - everything between a layer's `q_proj`/`k_proj`/
//! `v_proj` and its `o_proj`. Both `qwen35` and `qwen35moe` run
//! byte-identical code here (verified by `crates/model/tests/
//! gdn_mixer_equivalence.rs`); only the projections around this differ per
//! model - see [`crate::gdn_mixer`]'s own doc for why this boundary matches
//! [`crate::block`]'s "linear projections stay in the model" principle.
//!
//! Distinct from [`crate::block::gqa_attn_sublayer_fwd`]: that helper's own
//! `GqaAttnWeights` embeds a PLAIN (non-doubled, non-gated) `q_proj`
//! directly, a different, simpler GQA shape (no output gate, no LoRA/int8
//! seam), not reusable for Qwen3.5's mixer.
//!
//! [`gqa_mixer_fwd`] takes the layer's ALREADY-projected `q_full` (the
//! doubled `[value|gate]` `q_proj` output), `k`, `v` and returns `ctx_gated`,
//! ready for the caller's own `o_proj`. [`gqa_mixer_bwd`] is the exact
//! mirror: it takes `d_ctx_gated` (the caller's own `o_proj` backward output)
//! and returns `(d_q_full, d_k, d_v)` for the caller's own `q_proj`/`k_proj`/
//! `v_proj` backward. [`gqa_layer_bwd`] is the whole layer's backward around
//! it, each projection's own backward asked of the model ([`ProjBwd`], [`GqaProj`]).

use gpu_core::provider::attention::AttnShape;
use gpu_core::provider::library::LibraryGemmProvider;
use gpu_core::{DeviceBuffer, Gpu, Step};

use crate::flash_ext::{flash_ext_bwd, flash_ext_fwd, flash_ext_paged_fwd, paged_index, AttnInputGrads, AttnInputs, AttnOptions, Contiguous, FlashExtIds, HeadShape, KvPlanes, PagedKv, PagedSeq};
use crate::kv_tier::{KvKernels, KvLayer};
use crate::block::{flash_gqa_causal_bwd, flash_gqa_causal_fwd, gqa_bwd, gqa_fwd, rmsnorm_bwd, rmsnorm_fwd, rope2d_partial_bwd, rope2d_partial_fwd, FlashGqaIds, Gqa, KernelIds, ProjBwd};
use crate::gdn_mixer::MixerParam;

/// Kernel-pipeline indices [`gqa_mixer_fwd`]/[`gqa_mixer_bwd`] dispatch,
/// beyond `kernels`. Resolved by the calling model against its own
/// registered pipeline list, same convention as [`crate::gdn_mixer::GdnMixerIds`].
#[derive(Clone, Copy)]
pub struct GqaMixerIds {
    /// `rmsnorm` (QK-norm) + `gqa_scores`/`attn_softmax`/`gqa_apply`
    /// (attention) + their backward twins.
    pub kernels: KernelIds,
    pub concat_split: usize,
    pub concat2: usize,
    pub sigmoid: usize,
    pub sigmoid_bwd: usize,
    pub mul: usize,
    /// Partial M-RoPE (`rope2d_partial.wgsl`) - see [`rope2d_partial_fwd`]'s doc.
    pub rope2d_partial: usize,
    /// A KV cache's encoding to round-trip the attention's keys and values through in the training forward
    /// (`kv_roundtrip_i8` or `kv_roundtrip_fp8`, [`crate::block::kv_roundtrip`]); `None` reads them as they are.
    pub kv_roundtrip: Option<usize>,
}

impl GqaMixerIds {
    /// Every slot resolved by name in `g`'s pipeline list ([`crate::block::kernel_slot`]); no KV round trip (a
    /// training build that wants one sets [`Self::kv_roundtrip`]).
    pub fn resolve(g: &Gpu) -> GqaMixerIds {
        let k = |name: &str| crate::block::kernel_slot(g, name);
        GqaMixerIds {
            kernels: KernelIds::resolve(g),
            concat_split: k("concat_split"),
            concat2: k("concat2"),
            sigmoid: k("sigmoid"),
            sigmoid_bwd: k("sigmoid_bwd"),
            mul: k("mul"),
            rope2d_partial: k("rope2d_partial"),
            kv_roundtrip: None,
        }
    }
}

/// The mixer's shape.
#[derive(Clone, Copy)]
pub struct GqaMixerShape {
    pub b: u32,
    pub t: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    /// `config.rotary_dim() / 2` - the M-RoPE table width (partial rotary
    /// factor already folded in).
    pub rotary_half: u32,
    /// The per-head QK-norm epsilon (the checkpoint's `rms_norm_eps`).
    pub rms_eps: f32,
}

impl GqaMixerShape {
    pub fn qd(&self) -> u32 {
        self.n_heads * self.head_dim
    }
    pub fn kvd(&self) -> u32 {
        self.n_kv_heads * self.head_dim
    }
    /// The widths the layer's projections map between, at residual width `d_model` (`q_proj` emits the doubled
    /// `[value|gate]` query).
    pub fn widths(&self, d_model: u32) -> GqaWidths {
        GqaWidths { d_model, q_proj_dim: 2 * self.qd(), q_dim: self.qd(), kv_dim: self.kvd(), head_dim: self.head_dim }
    }
}

/// The mixer's non-projection weights - never a LoRA target, never
/// quantized. `cos`/`sin` are the model-level `[block_size, rotary_half]`
/// M-RoPE tables (shared by every layer), not per-layer weights.
pub struct GqaMixerWeights<'a> {
    pub q_norm: &'a DeviceBuffer,
    pub k_norm: &'a DeviceBuffer,
    pub cos: &'a DeviceBuffer,
    pub sin: &'a DeviceBuffer,
}

/// [`GqaMixerWeights`]'s gradient buffers, for [`gqa_mixer_bwd`]. `None`
/// when the corresponding weight is Frozen.
pub struct GqaMixerGrads<'a> {
    pub q_norm: Option<&'a DeviceBuffer>,
    pub k_norm: Option<&'a DeviceBuffer>,
}

/// The QK-norm gains' checkpoint leaves within a layer's `self_attn.` scope.
const QK_NORM_LEAVES: [&str; 2] = ["q_norm.weight", "k_norm.weight"];

impl<'a> GqaMixerWeights<'a> {
    /// The QK-norm gains looked up by their checkpoint leaves (`q_norm.weight`, `k_norm.weight`) through the caller's
    /// `weight`, beside the rotary tables the call attends with.
    pub fn by_leaf(weight: impl Fn(&str) -> &'a DeviceBuffer, cos: &'a DeviceBuffer, sin: &'a DeviceBuffer) -> Self {
        let [q_norm, k_norm] = QK_NORM_LEAVES.map(weight);
        GqaMixerWeights { q_norm, k_norm, cos, sin }
    }
}

impl<'a> GqaMixerGrads<'a> {
    /// The gradient buffers of [`GqaMixerWeights::by_leaf`]'s gains, `None` where `grad` says the leaf is frozen.
    pub fn by_leaf(grad: impl Fn(&str) -> Option<&'a DeviceBuffer>) -> Self {
        let [q_norm, k_norm] = QK_NORM_LEAVES.map(grad);
        GqaMixerGrads { q_norm, k_norm }
    }
}

/// What the attention half of the forward saves for [`gqa_mixer_bwd`]: either
/// the materialised `[B,H,T,T]` softmax probabilities, or, on the flash path,
/// only the `[B,H,T]` row log-sum-exp the backward rebuilds each weight from.
pub enum AttnSaved {
    Probs(DeviceBuffer),
    Flash { lse: DeviceBuffer, ids: FlashGqaIds },
    /// The blockwise tensor-core path ([`gpu_core::provider::attention`]): the
    /// same row log-sum-exp, and the provider that ran the forward.
    Library { lse: DeviceBuffer, gemm: LibraryGemmProvider },
    /// The sliding-window path ([`gqa_mixer_fwd_windowed`], [`crate::flash_ext`]): the `[rows, n_heads]` row
    /// log-sum-exp and the window, for [`flash_ext_bwd`].
    Windowed { lse: DeviceBuffer, ids: Box<FlashExtIds>, window: u32 },
}

/// Everything [`gqa_mixer_bwd`] needs beyond what it recomputes fresh. The
/// caller's own `ctx_gated` (this function's forward return value) is NOT
/// included here - the caller already owns it.
pub struct GqaMixerActs {
    pub q_normed: DeviceBuffer, // post QK-norm AND post-RoPE (rope is in-place; gqa_bwd's own `q`)
    pub k_normed: DeviceBuffer, // post QK-norm AND post-RoPE (gqa_bwd's own `kbuf`)
    pub v: DeviceBuffer,        // raw v projection (gqa_bwd's own `v`)
    pub q_value: DeviceBuffer,  // pre q_norm (q_norm's rmsnorm_bwd `x`)
    pub k: DeviceBuffer,        // pre k_norm (k_norm's rmsnorm_bwd `x`)
    pub q_gate: DeviceBuffer,   // pre-sigmoid
    pub attn: AttnSaved,
    pub ctx: DeviceBuffer,
    pub gate: DeviceBuffer, // post-sigmoid (mul_bwd's other operand)
}

/// `q_full = q_proj(xn1)` (the doubled `[value|gate]` projection), `k =
/// k_proj(xn1)`, `v = v_proj(xn1)` -> `ctx_gated`, ready for the caller's own
/// `o_proj`. `n` is the row count (`b*t`); `is_train` gates whether the
/// activations [`gqa_mixer_bwd`] needs are saved.
pub fn gqa_mixer_fwd(g: &Gpu, ids: &GqaMixerIds, shape: &GqaMixerShape, w: &GqaMixerWeights, q_full: &DeviceBuffer, k: &DeviceBuffer, v: &DeviceBuffer, n: u32, is_train: bool) -> (DeviceBuffer, Option<GqaMixerActs>) {
    gqa_mixer_fwd_with(g, ids, None, shape, w, q_full, k, v, n, is_train)
}

/// [`gqa_mixer_fwd`] with the attention run by the causal GQA flash trio when
/// `flash` is `Some`: `O(T*head_dim)` memory instead of the `[B,H,T,T]` scores
/// and probabilities, which is what lets a sequence of tens of thousands of
/// tokens train. The caller decides (see [`FlashGqaIds::for_training`]); a
/// `Some` on a device that cannot run the trio is a caller bug and panics
/// rather than dispatching a kernel the device cannot execute. [`gqa_mixer_bwd`]
/// follows whichever path the forward took, through [`GqaMixerActs::attn`].
#[allow(clippy::too_many_arguments)]
pub fn gqa_mixer_fwd_with(
    g: &Gpu,
    ids: &GqaMixerIds,
    flash: Option<FlashGqaIds>,
    shape: &GqaMixerShape,
    w: &GqaMixerWeights,
    q_full: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    n: u32,
    is_train: bool,
) -> (DeviceBuffer, Option<GqaMixerActs>) {
    gqa_mixer_fwd_tc(g, ids, flash, None, shape, w, q_full, k, v, n, is_train)
}

/// [`gqa_mixer_fwd_with`] that, where `flash` selects the long-sequence path and
/// `tensor` is an active tensor-core provider that takes the problem, runs the
/// attention as blockwise bf16 library GEMMs instead of the scalar flash trio.
/// Anything the provider declines runs the trio (or the materialised chain)
/// exactly as before.
#[allow(clippy::too_many_arguments)]
pub fn gqa_mixer_fwd_tc(
    g: &Gpu,
    ids: &GqaMixerIds,
    flash: Option<FlashGqaIds>,
    tensor: Option<&LibraryGemmProvider>,
    shape: &GqaMixerShape,
    w: &GqaMixerWeights,
    q_full: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    n: u32,
    is_train: bool,
) -> (DeviceBuffer, Option<GqaMixerActs>) {
    gqa_mixer_fwd_core(g, ids, flash, tensor, None, shape, w, q_full, k, v, n, is_train)
}

/// A causal sliding window on the mixer's attention: query `i` reads keys `j`
/// with `i - window < j <= i`. `window >= shape.t` is plain causal attention.
#[derive(Clone, Copy, Debug)]
pub struct SlidingWindow {
    /// The windowed online-softmax attention ([`crate::flash_ext::pipelines`] registered by the caller).
    pub flash: FlashExtIds,
    /// Keys each query may look back over, itself included. At least 1.
    pub window: u32,
}

/// [`gqa_mixer_fwd`] with a sliding-window causal mask. The attention is the
/// windowed online-softmax kernel of [`crate::flash_ext`] (`O(T * head_dim)`
/// memory, never the `[B,H,T,T]` slabs), and [`gqa_mixer_bwd`] follows it through
/// [`AttnSaved::Windowed`]. The causal flash trio and the tensor-core path have no
/// window and are never selected for a window shorter than the sequence; a window
/// that covers it is plain causal attention and runs as [`gqa_mixer_fwd`] does.
#[allow(clippy::too_many_arguments)]
pub fn gqa_mixer_fwd_windowed(
    g: &Gpu,
    ids: &GqaMixerIds,
    window: SlidingWindow,
    shape: &GqaMixerShape,
    w: &GqaMixerWeights,
    q_full: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    n: u32,
    is_train: bool,
) -> (DeviceBuffer, Option<GqaMixerActs>) {
    assert!(window.window >= 1, "gqa_mixer_fwd_windowed: a window of 0 lets no key through");
    gqa_mixer_fwd_core(g, ids, None, None, Some(window), shape, w, q_full, k, v, n, is_train)
}

#[allow(clippy::too_many_arguments)]
fn gqa_mixer_fwd_core(
    g: &Gpu,
    ids: &GqaMixerIds,
    flash: Option<FlashGqaIds>,
    tensor: Option<&LibraryGemmProvider>,
    window: Option<SlidingWindow>,
    shape: &GqaMixerShape,
    w: &GqaMixerWeights,
    q_full: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    n: u32,
    is_train: bool,
) -> (DeviceBuffer, Option<GqaMixerActs>) {
    assert!(window.is_none() || (flash.is_none() && tensor.is_none()), "gqa_mixer: the flash and tensor-core attention paths have no sliding window");
    // A window that covers the sequence masks nothing: the plain causal attention is the same computation.
    let window = window.filter(|w| w.window < shape.t);
    let (nh, nkv, hd) = (shape.n_heads, shape.n_kv_heads, shape.head_dim);
    let qd = shape.qd();

    let prep = qkv_prepare(g, ids, shape, w, q_full, k, n);
    // A server's int8 or fp8 KV cache holds the rotated key and the value at its tier's precision: the attention reads
    // these, forward and backward (the gradient passes straight through; nothing in the backward reads the unrounded rows).
    if let Some(kernel) = ids.kv_roundtrip {
        g.submit(&[], &[crate::block::kv_roundtrip(g, kernel, &prep.k_normed, n, nkv, hd), crate::block::kv_roundtrip(g, kernel, v, n, nkv, hd)]);
    }

    let ctx = g.storage((n * qd) as u64);
    let ga = Gqa { b: shape.b, t: shape.t, n_heads: nh, n_kv_heads: nkv, head_dim: hd };
    let attn_shape = AttnShape { b: shape.b, t: shape.t, n_heads: nh, n_kv_heads: nkv, head_dim: hd, block_rows: None };
    let library = flash.and(tensor).filter(|tc| tc.attention_supported(&attn_shape)).and_then(|tc| {
        let lse = g.storage(shape.b as u64 * nh as u64 * shape.t as u64);
        tc.attention_fwd(g, &attn_shape, &prep.q_normed, &prep.k_normed, v, &ctx, &lse).map(|steps| {
            g.submit(&[], &steps);
            AttnSaved::Library { lse, gemm: tc.clone() }
        })
    });
    let attn = match flash {
        _ if library.is_some() => library.expect("checked"),
        _ if window.is_some() => {
            let win = window.expect("checked");
            let heads = HeadShape { n_heads: nh, n_kv_heads: nkv, head_dim: hd };
            let opts = AttnOptions { window: Some(win.window), ..AttnOptions::plain(1.0 / (hd as f32).sqrt()) };
            let lse = g.storage_uninit(u64::from(n) * u64::from(nh));
            let layout = Contiguous { b: shape.b, t: shape.t, pos0: 0 };
            g.submit(&[], &flash_ext_fwd(g, &win.flash, &heads, &opts, &AttnInputs::default(), layout, &prep.q_normed, &prep.k_normed, v, &ctx, &lse));
            AttnSaved::Windowed { lse, ids: Box::new(win.flash), window: win.window }
        }
        Some(fids) => {
            assert!(FlashGqaIds::supported(g, hd), "flash attention requested on a device that cannot run it at head_dim {hd}");
            let lse = g.storage(shape.b as u64 * nh as u64 * shape.t as u64);
            g.submit(&[], &[flash_gqa_causal_fwd(g, &fids, &ga, &prep.q_normed, &prep.k_normed, v, &ctx, &lse)]);
            AttnSaved::Flash { lse, ids: fids }
        }
        None => {
            let scores = g.storage(shape.b as u64 * nh as u64 * shape.t as u64 * shape.t as u64);
            let probs = g.storage(shape.b as u64 * nh as u64 * shape.t as u64 * shape.t as u64);
            g.submit(&[], &gqa_fwd(g, &ids.kernels, &ga, &prep.q_normed, &prep.k_normed, v, &scores, &probs, &ctx));
            AttnSaved::Probs(probs)
        }
    };

    let (gate, ctx_gated) = gate_ctx(g, ids, &ctx, &prep.q_gate, n, qd);

    let acts = is_train.then(|| GqaMixerActs {
        q_normed: prep.q_normed,
        k_normed: prep.k_normed,
        v: v.clone(),
        q_value: prep.q_value,
        k: k.clone(),
        q_gate: prep.q_gate,
        attn,
        ctx,
        gate,
    });
    (ctx_gated, acts)
}

/// The ring of a sliding-window layer's KV cache: exactly `window` rows per sequence however long it runs, position
/// `p` in row `p % window`. Softmax is order-invariant and positions are already rotated into the keys, so a decode
/// step attends the ring as an ordinary cache whose length is [`ring_live`] and whose write offset is
/// [`ring_row`]; nothing about the paged decode kernels changes. The two functions are the whole of that contract.
pub fn ring_row(pos: u32, window: u32) -> u32 {
    pos % window
}

/// Rows of the ring a token at `pos` attends (itself included): `min(pos + 1, window)`.
pub fn ring_live(pos: u32, window: u32) -> u32 {
    (pos + 1).min(window)
}

/// Where one chunk of a sliding-window prefill finds and leaves the ring (see [`gqa_mixer_ring_chunk_fwd`]).
pub struct RingChunk<'a> {
    /// The layer's cache; its planes are `f32` or `bf16` (flat words, or pairs packed in words).
    pub layer: &'a KvLayer,
    /// First row of this sequence's ring in the planes (`block * window` for a pool of rings).
    pub row0: u32,
    pub window: u32,
    /// Absolute position of the chunk's first token.
    pub start: u32,
    /// The windowed online-softmax attention ([`crate::flash_ext::pipelines`] registered by the caller).
    pub flash: FlashExtIds,
    /// The row copies in and out of the ring.
    pub copy: RingCopyIds,
    /// `gqa_ring_chunk_attn`, the fused windowed attention of a chunk (workgroup-cooperative): used where the device
    /// runs such kernels, the window fits it and the attention has no option beyond the window; `None` keeps the
    /// windowed online-softmax attention of [`crate::flash_ext`], the reference.
    pub ring_attn: Option<usize>,
}

/// The kernels that move rows between a ring plane and the f32 working buffers of a chunk. All three take their source
/// and destination offsets as parameters and bind both buffers whole: a ring row's word offset (`row * kvd`) is not
/// a multiple of the device's `min_storage_buffer_offset_alignment`, so it cannot be a `step_sliced` binding offset.
#[derive(Clone, Copy)]
pub struct RingCopyIds {
    /// `splice_at`: a word copy (f32 ring, and every f32 working-buffer to working-buffer move).
    pub splice_at: usize,
    /// `pack_bf16_at` / `unpack_bf16_at`: the rounding into, and exact widening out of, a bf16 ring.
    pub pack_at: usize,
    pub unpack_at: usize,
}

/// The ring-copy kernels a caller registers next to its own list (resolved by name through [`RingCopyIds::resolve`]).
#[must_use]
pub fn ring_copy_pipelines() -> [(&'static str, &'static str); 3] {
    [("splice_at", kernels::SPLICE_AT), ("pack_bf16_at", kernels::PACK_BF16_AT), ("unpack_bf16_at", kernels::UNPACK_BF16_AT)]
}

impl RingCopyIds {
    /// The indices of [`ring_copy_pipelines`] on `g`. Panics when a kernel is not registered: the ring cannot run without them.
    pub fn resolve(g: &Gpu) -> RingCopyIds {
        let at = |name: &str| g.kernel_index(name).unwrap_or_else(|| panic!("{name} is not registered on this Gpu (see model::gqa_mixer::ring_copy_pipelines)"));
        RingCopyIds { splice_at: at("splice_at"), pack_at: at("pack_bf16_at"), unpack_at: at("unpack_bf16_at") }
    }
}

/// A word offset or count as the kernels' `u32` parameter; the planes are bounded to a `u32` element index ([`crate::kv_tier::KvTier::fits_addressing`]).
fn word(x: u64) -> u32 {
    u32::try_from(x).expect("ring copy: word offset exceeds the kernels' u32 element index")
}

/// Copy `rows` rows of `kvd` words from `src` (starting at row `src_row`) to `dst` (from row `dst_row`).
fn copy_rows(g: &Gpu, copy: RingCopyIds, src: &DeviceBuffer, src_row: u64, dst: &DeviceBuffer, dst_row: u64, rows: u64, kvd: u64) -> Option<Step> {
    let n = rows * kvd;
    (n > 0).then(|| g.step(copy.splice_at, &[src, dst], &[word(n), word(src_row * kvd), word(dst_row * kvd)], n as u32))
}

/// Rows `row .. row + rows` of a ring plane into f32 `dst` (from row `dst_row`): a word copy for an f32 ring, an exact
/// widening for a bf16 one.
#[allow(clippy::too_many_arguments)]
fn ring_read(g: &Gpu, ring: &RingChunk, plane: &crate::kv_tier::KvPlane, row: u64, dst: &DeviceBuffer, dst_row: u64, rows: u64, kvd: u64) -> Option<Step> {
    if plane.tier() == crate::kv_tier::KvTier::F32 {
        return copy_rows(g, ring.copy, plane.data(), row, dst, dst_row, rows, kvd);
    }
    let n = rows * kvd;
    (n > 0).then(|| g.step(ring.copy.unpack_at, &[plane.data(), dst], &[word(n), word(row * kvd), word(dst_row * kvd)], n as u32))
}

/// f32 rows of `src` (from row `src_row`) into rows `row ..` of a ring plane: a word copy, or a rounding to bf16.
#[allow(clippy::too_many_arguments)]
fn ring_write(g: &Gpu, ring: &RingChunk, plane: &crate::kv_tier::KvPlane, row: u64, src: &DeviceBuffer, src_row: u64, rows: u64, kvd: u64) -> Option<Step> {
    if plane.tier() == crate::kv_tier::KvTier::F32 {
        return copy_rows(g, ring.copy, src, src_row, plane.data(), row, rows, kvd);
    }
    let n = rows * kvd;
    (n > 0).then(|| g.step(ring.copy.pack_at, &[src, plane.data()], &[word(n), word(src_row * kvd), word(row * kvd / 2)], n.div_ceil(2) as u32))
}

/// [`gqa_mixer_fwd`] for ONE CHUNK of `n` rows at positions `start ..` of a sliding-window layer, against the
/// sequence's ring ([`RingChunk`]) instead of a cache that grows with the sequence: the mixer's projections, then
/// [`ring_chunk_attend`] with the plain windowed attention, then the output gate. Equal to the same rows of a
/// whole-sequence windowed forward.
pub fn gqa_mixer_ring_chunk_fwd(g: &Gpu, ids: &GqaMixerIds, ring: &RingChunk, shape: &GqaMixerShape, w: &GqaMixerWeights, q_full: &DeviceBuffer, k: &DeviceBuffer, v: &DeviceBuffer, n: u32) -> DeviceBuffer {
    let prep = qkv_prepare(g, ids, shape, w, q_full, k, n);
    let heads = HeadShape { n_heads: shape.n_heads, n_kv_heads: shape.n_kv_heads, head_dim: shape.head_dim };
    let opts = AttnOptions { window: Some(ring.window), ..AttnOptions::plain(1.0 / (shape.head_dim as f32).sqrt()) };
    let ctx = ring_chunk_attend(g, ring, &heads, &opts, &AttnInputs::default(), &prep.q_normed, &prep.k_normed, v, n);
    gate_ctx(g, ids, &ctx, &prep.q_gate, n, shape.qd()).1
}

/// The attention of ONE CHUNK of `n` query rows at absolute positions `ring.start ..` of a sliding-window layer whose
/// keys live in a ring of `ring.window` rows per sequence: `q` `[n, n_heads*head_dim]`, the chunk's own keys and
/// values `k`/`v` `[n, n_kv_heads*head_dim]` (rotated, normed: what the cache stores). Returns the context
/// `[n, n_heads*head_dim]` and leaves the chunk's last `min(n, window)` keys and values in the ring.
///
/// The keys of the last `min(start, window)` positions are gathered out of the ring in logical order and the
/// chunk's own keys appended (a chunk's later rows cannot be written into the ring first: they would overwrite rows
/// its earlier queries still need); the queries attend that run under `opts` (whose window must not exceed the
/// ring's), with distances from absolute positions; then the chunk's last rows are written to their ring rows. The
/// attention is the fused `gqa_ring_chunk_attn` where `ring.ring_attn` names it, the device runs workgroup kernels
/// and `opts` is exactly the plain windowed attention it computes; any other option set runs the windowed
/// online-softmax attention of [`crate::flash_ext`]. `inputs` are the chunk's rows of the declared options.
#[allow(clippy::too_many_arguments)]
pub fn ring_chunk_attend(g: &Gpu, ring: &RingChunk, heads: &HeadShape, opts: &AttnOptions, inputs: &AttnInputs, q: &DeviceBuffer, k: &DeviceBuffer, v: &DeviceBuffer, n: u32) -> DeviceBuffer {
    assert!(
        [crate::kv_tier::KvTier::F32, crate::kv_tier::KvTier::BF16].contains(&ring.layer.k.tier()) && ring.layer.k.tier() == ring.layer.v.tier(),
        "ring_chunk_attend: the ring's planes must be f32 or bf16"
    );
    let (nh, nkv, hd) = (heads.n_heads, heads.n_kv_heads, heads.head_dim);
    let (qd, kvd) = (u64::from(nh * hd), u64::from(nkv * hd));
    assert!(kvd.is_multiple_of(2), "ring_chunk_attend: a bf16 ring packs pairs, so a row must be even");
    let (win, start) = (ring.window, ring.start);
    assert!(opts.window.is_some_and(|w| w <= win), "ring_chunk_attend: a ring of {win} rows needs a window of at most {win} keys, got {:?}", opts.window);

    let m = start.min(win);
    let len = m + n;
    let (ctx_k, ctx_v) = (g.storage_uninit(u64::from(len) * kvd), g.storage_uninit(u64::from(len) * kvd));
    let mut steps = Vec::new();
    // The previous `m` positions, in order, out of the ring (at most two runs: it wraps once).
    let (mut p, end) = (start - m, start);
    while p < end {
        let row = ring_row(p, win);
        let run = (end - p).min(win - row);
        for (plane, dst) in [(&ring.layer.k, &ctx_k), (&ring.layer.v, &ctx_v)] {
            steps.extend(ring_read(g, ring, plane, u64::from(ring.row0 + row), dst, u64::from(p - (start - m)), u64::from(run), kvd));
        }
        p += run;
    }
    // The chunk's own rows are read at the ring's tier, as every later read of them will be: rounded through bf16 on
    // a bf16 ring, so a position's attention does not depend on where a chunk boundary fell (a prefill cut anywhere
    // and a token-by-token decode read the same keys).
    let rounded = (ring.layer.k.tier() == crate::kv_tier::KvTier::BF16).then(|| g.storage_uninit((u64::from(n) * kvd).div_ceil(2)));
    for (src, dst) in [(k, &ctx_k), (v, &ctx_v)] {
        match &rounded {
            None => steps.extend(copy_rows(g, ring.copy, src, 0, dst, u64::from(m), u64::from(n), kvd)),
            Some(packed) => {
                let words = u64::from(n) * kvd;
                steps.push(g.step(ring.copy.pack_at, &[src, packed], &[word(words), 0, 0], words.div_ceil(2) as u32));
                steps.push(g.step(ring.copy.unpack_at, &[packed, dst], &[word(words), 0, word(u64::from(m) * kvd)], words as u32));
            }
        }
    }
    g.submit(&[], &steps);

    let plain_window = AttnOptions { window: Some(win), ..AttnOptions::plain(1.0 / (hd as f32).sqrt()) };
    let fused = ring.ring_attn.filter(|_| *opts == plain_window && g.caps().workgroup_reductions && win <= 2048 && hd <= 256);
    let ctx = g.storage_uninit(u64::from(n) * qd);
    if let Some(attn) = fused {
        g.submit(&[], &[g.dispatch(attn, &[q, &ctx_k, &ctx_v, &ctx], &[n, nh, nkv, hd, m, win], gpu_core::Dispatch::Workgroups(n * nh))]);
    } else {
        // The gathered run is one linear block whose slot 0 holds position `start - m`.
        let index = g.storage(4 + 1);
        g.write(&index, &paged_index(&[PagedSeq { q_row0: 0, n_q: n, q_pos0: start, kv_pos0: start - m }], &[&[0]], 1));
        let paged = PagedKv { index: &index, n_seqs: 1, max_q: n, n_rows: n, block_size: len, max_bt: 1, ring: 0 };
        let lse = g.storage_uninit(u64::from(n) * u64::from(nh));
        g.submit(&[], &flash_ext_paged_fwd(g, &ring.flash, heads, opts, inputs, &paged, q, KvPlanes::F32 { k: &ctx_k, v: &ctx_v }, &ctx, &lse));
    }

    // The chunk's last `window` positions become the ring.
    let keep = n.min(win);
    let (mut p, end) = (start + n - keep, start + n);
    let mut steps = Vec::new();
    while p < end {
        let row = ring_row(p, win);
        let run = (end - p).min(win - row);
        for (plane, src) in [(&ring.layer.k, k), (&ring.layer.v, v)] {
            steps.extend(ring_write(g, ring, plane, u64::from(ring.row0 + row), src, u64::from(p - start), u64::from(run), kvd));
        }
        p += run;
    }
    g.submit(&[], &steps);
    ctx
}

/// [`gqa_mixer_fwd`] for ONE CHUNK of a multi-round prefill: identical
/// projections-to-`ctx_gated` pipeline, but the attention runs against a
/// persistent per-layer KV cache ([`crate::block::gqa_chunk_step`]) instead of
/// recomputing an isolated `[T,T]` causal block over the chunk alone. Query
/// row `i` sits at absolute position `start+i` and attends everything the
/// earlier rounds already cached plus its own chunk's keys up to itself.
///
/// `w.cos`/`w.sin` must be the CHUNK's own `[n, rotary_half]` M-RoPE table
/// (rows for absolute positions `start..start+n`), not the model-level
/// whole-sequence table: `rope2d_partial_fwd`'s table lookup is `row % rows`,
/// so a chunk's row `i` always reads table row `i`.
///
/// Inference only (no `is_train` arm): the chunked-prefill path exists to
/// serve, and `gqa_mixer_bwd` reconstructs its gradient from a whole-sequence
/// `[T,T]` `probs` slab that this path deliberately never materialises.
/// `shape.b`/`shape.t` are unused here - a chunk is always one sequence's `n`
/// rows.
// Same reason `crate::block` allows this crate-wide: the arity IS the
// primitive's own contract (the mixer's ids/shape/weights, plus the four
// caller-owned cache buffers and the two chunk coordinates), and bundling it
// into a struct would put a second, drifting description of that contract
// next to this one.
#[allow(clippy::too_many_arguments)]
pub fn gqa_mixer_chunk_fwd(
    g: &Gpu,
    ids: &GqaMixerIds,
    chunk_ids: &crate::block::GqaChunkIds,
    shape: &GqaMixerShape,
    w: &GqaMixerWeights,
    q_full: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    n: u32,
    base_row: u32,
    start: u32,
    cap: u32,
    kcache: &DeviceBuffer,
    vcache: &DeviceBuffer,
    block_ids: &DeviceBuffer,
    seq_lens: &DeviceBuffer,
) -> DeviceBuffer {
    let (nh, nkv, hd) = (shape.n_heads, shape.n_kv_heads, shape.head_dim);
    let qd = shape.qd();

    let prep = qkv_prepare(g, ids, shape, w, q_full, k, n);

    let t_max = start + n;
    let scores = g.storage(n as u64 * nh as u64 * t_max as u64);
    let probs = g.storage(n as u64 * nh as u64 * t_max as u64);
    let ctx = g.storage((n * qd) as u64);
    g.submit(
        &[],
        &crate::block::gqa_chunk_step(
            g,
            chunk_ids,
            nh,
            nkv,
            hd,
            base_row,
            start,
            n,
            cap,
            &prep.q_normed,
            &prep.k_normed,
            v,
            kcache,
            vcache,
            block_ids,
            seq_lens,
            &scores,
            &probs,
            &ctx,
        ),
    );

    gate_ctx(g, ids, &ctx, &prep.q_gate, n, qd).1
}

/// The paged-KV coordinates one batched decode step needs - the four
/// `[batch]`/`[batch, max_bt]` index buffers plus the two pool dims, bundled
/// because one batch's set is shared UNCHANGED by every full-attention layer
/// in that step (unlike [`gqa_mixer_chunk_fwd`]'s two loose coordinates, which
/// are plain integers).
///
/// See [`crate::block::gqa_decode_batched_step`] for each buffer's exact
/// contract - this struct only carries them.
/// The pools themselves are NOT here: they are per LAYER, while everything in
/// this struct is per STEP.
pub struct PagedDecodeBatch<'a> {
    /// `[batch]` physical block / in-block offset of each sequence's new token.
    pub blocks: &'a DeviceBuffer,
    pub offsets: &'a DeviceBuffer,
    /// `[batch, max_bt]` per-sequence block table, and `[batch]` live-key
    /// counts INCLUDING this step's new token.
    pub block_tables: &'a DeviceBuffer,
    pub seq_lens: &'a DeviceBuffer,
    pub block_size: u32,
    pub max_bt: u32,
    /// The `scores`/`probs` row stride; `>=` every `seq_lens` entry.
    pub cap: u32,
    /// The exact-decode regime: size the fused decode's split count as a batch
    /// of one, so a row's online-softmax grouping is its own and not the
    /// batch's (see [`FlashDecodeShape::pin_splits`](crate::kv_tier::FlashDecodeShape::pin_splits)).
    pub pin_splits: bool,
}

/// [`gqa_mixer_fwd`] for one DECODE token of each of `batch` INDEPENDENT
/// sequences - the cross-sequence sibling of [`gqa_mixer_chunk_fwd`], and the
/// full-attention half of a hybrid decoder's batched decode step.
///
/// Identical projections-to-`ctx_gated` pipeline; only the attention differs,
/// running [`crate::block::gqa_decode_batched_step`] against one shared paged
/// pool instead of one sequence's own flat cache. `q_full`/`k`/`v` are
/// `[batch, ...]` with one row per sequence, and so is the returned
/// `ctx_gated`.
///
/// `w.cos`/`w.sin` must be a `[batch, rotary_half]` table whose row `b` is
/// sequence `b`'s OWN absolute decode position - the rows of one batch are
/// unrelated positions, which is the one thing that differs from a chunk's
/// contiguous `start..start+n` table. (`rope2d_partial_fwd`'s lookup is
/// `row % rows`, so at `rows = batch` row `b` always reads table row `b`.)
///
/// Inference only, for the same reason [`gqa_mixer_chunk_fwd`] is:
/// [`gqa_mixer_bwd`] reconstructs its gradient from a whole-sequence `[T,T]`
/// `probs` slab that no cached-KV path materialises.
pub fn gqa_mixer_decode_batched_fwd(
    g: &Gpu,
    ids: &GqaMixerIds,
    decode_ids: &crate::block::GqaDecodeBatchedIds,
    shape: &GqaMixerShape,
    w: &GqaMixerWeights,
    q_full: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    pool_k: &DeviceBuffer,
    pool_v: &DeviceBuffer,
    batch: u32,
    paged: &PagedDecodeBatch,
) -> DeviceBuffer {
    let (nh, nkv, hd) = (shape.n_heads, shape.n_kv_heads, shape.head_dim);
    let qd = shape.qd();

    let prep = qkv_prepare(g, ids, shape, w, q_full, k, batch);

    let scores = g.storage(batch as u64 * nh as u64 * paged.cap as u64);
    let probs = g.storage(batch as u64 * nh as u64 * paged.cap as u64);
    let ctx = g.storage((batch * qd) as u64);
    g.submit(
        &[],
        &crate::block::gqa_decode_batched_step(
            g,
            decode_ids,
            nh,
            nkv,
            hd,
            batch,
            paged.block_size,
            paged.max_bt,
            paged.cap,
            &prep.q_normed,
            &prep.k_normed,
            v,
            pool_k,
            pool_v,
            paged.blocks,
            paged.offsets,
            paged.block_tables,
            paged.seq_lens,
            &scores,
            &probs,
            &ctx,
        ),
    );

    gate_ctx(g, ids, &ctx, &prep.q_gate, batch, qd).1
}

/// [`gqa_mixer_chunk_fwd`] over a [`KvLayer`] in any `KvTier`, for a sequence
/// whose K/V may span several physical blocks: the same projections-to-`ctx_gated`
/// pipeline, with the attention run by [`crate::block::gqa_chunk_step_kv_paged`].
#[allow(clippy::too_many_arguments)]
pub fn gqa_mixer_chunk_kv_fwd_paged(
    g: &Gpu,
    ids: &GqaMixerIds,
    kv: &KvKernels,
    softmax: usize,
    shape: &GqaMixerShape,
    w: &GqaMixerWeights,
    q_full: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    n: u32,
    start: u32,
    layer: &KvLayer,
    paging: &crate::block::ChunkPaging<'_>,
    seq_lens: &DeviceBuffer,
) -> DeviceBuffer {
    let (nh, nkv, hd) = (shape.n_heads, shape.n_kv_heads, shape.head_dim);
    let qd = shape.qd();
    let prep = qkv_prepare(g, ids, shape, w, q_full, k, n);

    // Every head of every row is written by the attention kernel.
    let ctx = g.storage_uninit((n * qd) as u64);
    g.submit(&[], &crate::block::gqa_chunk_step_kv_paged(g, kv, softmax, nh, nkv, hd, start, n, &prep.q_normed, &prep.k_normed, v, layer, paging, seq_lens, &ctx));
    gate_ctx(g, ids, &ctx, &prep.q_gate, n, qd).1
}

/// [`gqa_mixer_decode_batched_fwd`] over a [`KvLayer`] in any `KvTier` - the
/// attention run by [`crate::block::gqa_decode_batched_step_kv`].
#[allow(clippy::too_many_arguments)]
pub fn gqa_mixer_decode_batched_kv_fwd(
    g: &Gpu,
    ids: &GqaMixerIds,
    kv: &KvKernels,
    softmax: usize,
    shape: &GqaMixerShape,
    w: &GqaMixerWeights,
    q_full: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    layer: &KvLayer,
    batch: u32,
    paged: &PagedDecodeBatch,
) -> DeviceBuffer {
    let (ctx, q_gate) = gqa_mixer_decode_batched_kv_attend(g, ids, kv, softmax, shape, w, q_full, k, v, layer, batch, paged);
    gate_ctx(g, ids, &ctx, &q_gate, batch, shape.qd()).1
}

/// [`gqa_mixer_decode_batched_kv_fwd`] up to, but NOT including, the sigmoid
/// output gate: returns `(ctx, q_gate)` - the attention output and the gate's
/// pre-activation, both `[batch, n_heads*head_dim]` - so a caller that fuses
/// `ctx * sigmoid(q_gate)` into the kernel that quantises it for `o_proj` can
/// do so. The gated result is `gate_ctx`'s: `ctx * (1 / (1 + exp(-q_gate)))`.
#[allow(clippy::too_many_arguments)]
pub fn gqa_mixer_decode_batched_kv_attend(
    g: &Gpu,
    ids: &GqaMixerIds,
    kv: &KvKernels,
    softmax: usize,
    shape: &GqaMixerShape,
    w: &GqaMixerWeights,
    q_full: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    layer: &KvLayer,
    batch: u32,
    paged: &PagedDecodeBatch,
) -> (DeviceBuffer, DeviceBuffer) {
    gqa_mixer_decode_batched_kv_attend_query(g, ids, kv, softmax, shape, w, QueryRows::Interleaved(q_full), k, v, layer, batch, paged)
}

/// [`gqa_mixer_decode_batched_kv_attend`] given the query projection either as it is written (value and gate interleaved by
/// head) or already taken apart (what one `qkv_split` launch makes of a fused q|k|v product, in place of the two
/// `concat_split` launches).
#[allow(clippy::too_many_arguments)]
pub fn gqa_mixer_decode_batched_kv_attend_query(
    g: &Gpu,
    ids: &GqaMixerIds,
    kv: &KvKernels,
    softmax: usize,
    shape: &GqaMixerShape,
    w: &GqaMixerWeights,
    query: QueryRows<'_>,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    layer: &KvLayer,
    batch: u32,
    paged: &PagedDecodeBatch,
) -> (DeviceBuffer, DeviceBuffer) {
    let (nh, nkv, hd) = (shape.n_heads, shape.n_kv_heads, shape.head_dim);
    let qd = shape.qd();
    let prep = qkv_prepare_query(g, ids, shape, w, query, k, batch);

    // Every head of every sequence is written by the attention kernel.
    let ctx = g.storage_uninit((batch * qd) as u64);
    g.submit(
        &[],
        &crate::block::gqa_decode_batched_step_kv(
            g,
            kv,
            softmax,
            nh,
            nkv,
            hd,
            batch,
            paged.block_size,
            paged.max_bt,
            paged.cap,
            paged.pin_splits,
            &prep.q_normed,
            &prep.k_normed,
            v,
            layer,
            paged.blocks,
            paged.offsets,
            paged.block_tables,
            paged.seq_lens,
            &ctx,
        ),
    );
    (ctx, prep.q_gate)
}

/// The uniform of the native decode front half (`gqa_decode_prep`) for a batch of `batch` rows.
fn decode_prep_params(shape: &GqaMixerShape, block_size: u32, batch: u32) -> [u32; 8] {
    [shape.n_heads, shape.n_kv_heads, shape.head_dim, shape.rotary_half, gpu_core::f(shape.rms_eps), block_size, batch, 0]
}

/// Which native decode front half serves `batch` rows of this layer: `Some(false)` the f32-KV one, `Some(true)` the int8-KV one
/// (`gqa_decode_prep_i8`), `None` where neither runs (an empty batch, a KV tier the kernels do not append, a device or a head
/// shape outside them, a chain whose QK norm is the per-element `rmsnorm` rather than the cooperative `rmsnorm_rows` the
/// kernels reproduce) and [`gqa_mixer_decode_fused_kv_attend`] declines. A caller that wants to know before it produces its
/// inputs - whether the chain of `concat_split`, norm and rotation will run on a de-interleaved query or the one kernel on the
/// projection's interleaved rows - asks here.
pub fn decode_prep_form(g: &Gpu, shape: &GqaMixerShape, layer: &KvLayer, batch: u32, block_size: u32) -> Option<bool> {
    use crate::kv_tier::{KvElement, KvTier};
    let int8 = layer.k.tier().element() == KvElement::Int8 && layer.v.tier().element() == KvElement::Int8;
    if batch == 0 || (!int8 && (layer.k.tier() != KvTier::F32 || layer.v.tier() != KvTier::F32)) {
        return None;
    }
    let norms_rows = crate::block::rms_rows_selected(g, batch * shape.n_heads, shape.head_dim) && crate::block::rms_rows_selected(g, batch * shape.n_kv_heads, shape.head_dim);
    let which = if int8 { gpu_core::Fused::GqaDecodePrepI8 } else { gpu_core::Fused::GqaDecodePrep };
    (norms_rows && g.has_fused(which) && which.serves(&decode_prep_params(shape, block_size, batch))).then_some(int8)
}

/// [`gqa_mixer_decode_batched_kv_attend`] with the whole front half - the
/// `[value|gate]` split, the per-head QK norm, the rotation and the K/V append,
/// for every row of the batch - as a single native launch (`gqa_decode_prep`),
/// followed by the attention dispatches over the layer it has just extended.
/// Returns `(ctx, q_gate)` like the chain it replaces, and leaves the layer
/// exactly as the chain does. The rows are the batch's own: unrelated
/// sequences, or consecutive tokens of one (a verify round) that differ only in
/// their `offsets`.
///
/// A layer on the int8 tier takes `gqa_decode_prep_i8`, which ends in the int8 append's own arithmetic (clipped per-head scale, four
/// int8 to a word).
///
/// `None` - nothing submitted, the layer untouched - where the device is not
/// offered the kernel or the shape is outside it: an empty batch, a
/// head wider than the block holds, or a layer stored in a compact `KvTier`
/// other than int8 (the kernel appends `f32` or int8 rows). The caller then runs
/// [`gqa_mixer_decode_batched_kv_attend`], which this is gated byte-for-byte
/// against (`tests/gqa_decode_prep_native.rs`).
#[allow(clippy::too_many_arguments)]
pub fn gqa_mixer_decode_fused_kv_attend(
    g: &Gpu,
    kv: &KvKernels,
    softmax: usize,
    shape: &GqaMixerShape,
    w: &GqaMixerWeights,
    q_full: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    layer: &KvLayer,
    batch: u32,
    paged: &PagedDecodeBatch,
) -> Option<(DeviceBuffer, DeviceBuffer)> {
    let int8 = decode_prep_form(g, shape, layer, batch, paged.block_size)?;
    let (nh, nkv, hd) = (shape.n_heads, shape.n_kv_heads, shape.head_dim);
    let qd = shape.qd();
    let q_out = g.storage((batch * qd) as u64);
    let q_gate = g.storage((batch * qd) as u64);
    let params = decode_prep_params(shape, paged.block_size, batch);
    let front: [&DeviceBuffer; 9] = [q_full, k, v, w.q_norm, w.k_norm, w.cos, w.sin, paged.blocks, paged.offsets];
    let prep = if int8 {
        let (Some(clip_k), Some(clip_v), Some(scales_k), Some(scales_v)) = (layer.k.clip(), layer.v.clip(), layer.k.scales(), layer.v.scales()) else { return None };
        let mut bufs: Vec<&DeviceBuffer> = front.to_vec();
        bufs.extend([&q_out, &q_gate, clip_k, clip_v, layer.k.data(), layer.v.data(), scales_k, scales_v]);
        g.fused_step(gpu_core::Fused::GqaDecodePrepI8, &bufs, &params)?
    } else {
        let mut bufs: Vec<&DeviceBuffer> = front.to_vec();
        bufs.extend([&q_out, &q_gate, layer.k.data(), layer.v.data()]);
        g.fused_step(gpu_core::Fused::GqaDecodePrep, &bufs, &params)?
    };
    g.submit(&[], &[prep]);

    let ctx = g.storage((batch * qd) as u64);
    g.submit(
        &[],
        &crate::block::gqa_decode_batched_attend_steps_kv(
            g,
            kv,
            softmax,
            nh,
            nkv,
            hd,
            batch,
            paged.block_size,
            paged.max_bt,
            paged.cap,
            paged.pin_splits,
            &q_out,
            layer,
            paged.block_tables,
            paged.seq_lens,
            &ctx,
        ),
    );
    Some((ctx, q_gate))
}

/// The mixer's projections-to-attention-inputs half, shared byte-for-byte by
/// [`gqa_mixer_fwd`] and [`gqa_mixer_chunk_fwd`]: the per-head `[value|gate]`
/// de-interleave, QK-norm, and partial M-RoPE. Only what happens BETWEEN
/// these outputs and the output gate differs between the two entry points.
pub struct QkvPrepared {
    pub q_normed: DeviceBuffer,
    pub k_normed: DeviceBuffer,
    pub q_value: DeviceBuffer,
    pub q_gate: DeviceBuffer,
}

/// The `[value|gate]` split, QK norm and rotation of `n` rows. Every step works on a row at a time, so the rows may
/// be any mix of sequences and positions: `w.cos`/`w.sin` carry one table row per row.
pub fn qkv_prepare(g: &Gpu, ids: &GqaMixerIds, shape: &GqaMixerShape, w: &GqaMixerWeights, q_full: &DeviceBuffer, k: &DeviceBuffer, n: u32) -> QkvPrepared {
    qkv_prepare_query(g, ids, shape, w, QueryRows::Interleaved(q_full), k, n)
}

/// The query projection's `n` rows as [`qkv_prepare`] takes them or already taken apart.
#[derive(Clone, Copy)]
pub enum QueryRows<'a> {
    /// `[n, n_heads * 2 * head_dim]`: per head the query values then the gate values.
    Interleaved(&'a DeviceBuffer),
    /// The query values and the gates, each `[n, n_heads * head_dim]`.
    Split { value: &'a DeviceBuffer, gate: &'a DeviceBuffer },
}

/// [`qkv_prepare`] over a query that may already be taken apart.
pub fn qkv_prepare_query(g: &Gpu, ids: &GqaMixerIds, shape: &GqaMixerShape, w: &GqaMixerWeights, query: QueryRows<'_>, k: &DeviceBuffer, n: u32) -> QkvPrepared {
    let (nh, nkv, hd) = (shape.n_heads, shape.n_kv_heads, shape.head_dim);
    let (qd, kvd) = (shape.qd(), shape.kvd());

    let (q_value, q_gate) = match query {
        QueryRows::Split { value, gate } => (value.clone(), gate.clone()),
        QueryRows::Interleaved(q_full) => {
            // Per-head de-interleaved split of q_full's [query|gate] halves - NOT a
            // whole-row split. Fold n_heads into concat_split's own N so each head's
            // 2*head_dim block splits into its own first/second half.
            let q_value = g.storage_uninit((n * qd) as u64);
            let q_gate = g.storage_uninit((n * qd) as u64);
            g.submit(
                &[],
                &[
                    // Each (row, head) is a batch entry of two channels (value, gate) of `hd`
                    // contiguous elements: a plane is a whole half, not one element.
                    g.step(ids.concat_split, &[q_full, &q_value], &[n * nh, 2, 1, 0, 1, hd], n * nh * hd),
                    g.step(ids.concat_split, &[q_full, &q_gate], &[n * nh, 2, 1, 1, 1, hd], n * nh * hd),
                ],
            );
            (q_value, q_gate)
        }
    };

    let q_normed = g.storage_uninit((n * qd) as u64);
    let k_normed = g.storage_uninit((n * kvd) as u64);
    g.submit(
        &[],
        &[
            rmsnorm_fwd(g, &ids.kernels, &q_value, w.q_norm, &q_normed, hd, n * nh, shape.rms_eps),
            rmsnorm_fwd(g, &ids.kernels, k, w.k_norm, &k_normed, hd, n * nkv, shape.rms_eps),
        ],
    );

    let half = shape.rotary_half;
    g.submit(
        &[],
        &[
            rope2d_partial_fwd(g, ids.rope2d_partial, &q_normed, w.cos, w.sin, n, nh, half, qd, 0, hd),
            rope2d_partial_fwd(g, ids.rope2d_partial, &k_normed, w.cos, w.sin, n, nkv, half, kvd, 0, hd),
        ],
    );

    QkvPrepared { q_normed, k_normed, q_value, q_gate }
}

/// The mixer's sigmoid output gate, shared by both forward entry points:
/// `(gate, ctx_gated) = (sigmoid(q_gate), ctx * gate)`.
pub fn gate_ctx(g: &Gpu, ids: &GqaMixerIds, ctx: &DeviceBuffer, q_gate: &DeviceBuffer, n: u32, qd: u32) -> (DeviceBuffer, DeviceBuffer) {
    let gate = g.storage_uninit((n * qd) as u64);
    let ctx_gated = g.storage_uninit((n * qd) as u64);
    g.submit(
        &[],
        &[
            g.step(ids.sigmoid, &[q_gate, &gate], &[n * qd], n * qd),
            g.step(ids.mul, &[ctx, &gate, &ctx_gated], &[n * qd], n * qd),
        ],
    );
    (gate, ctx_gated)
}

/// Reverse of [`gqa_mixer_fwd`]: `d_ctx_gated` (the caller's own `o_proj`
/// backward output) -> `(d_q_full, d_k, d_v)`, for the caller's own
/// `q_proj`/`k_proj`/`v_proj` backward. `n` must match the forward call's own.
pub fn gqa_mixer_bwd(g: &Gpu, ids: &GqaMixerIds, shape: &GqaMixerShape, w: &GqaMixerWeights, gw: &GqaMixerGrads, la: &GqaMixerActs, d_ctx_gated: &DeviceBuffer, n: u32) -> (DeviceBuffer, DeviceBuffer, DeviceBuffer) {
    let (nh, nkv, hd) = (shape.n_heads, shape.n_kv_heads, shape.head_dim);
    let (qd, kvd) = (shape.qd(), shape.kvd());

    // ---- ctx*gate backward, sigmoid backward ----
    // Elementwise products of exactly n rows: every word is written, so none is cleared.
    let d_ctx = g.storage_uninit((n * qd) as u64);
    let d_gate = g.storage_uninit((n * qd) as u64);
    let d_q_gate = g.storage_uninit((n * qd) as u64);
    g.submit(
        &[],
        &[
            g.step(ids.mul, &[d_ctx_gated, &la.gate, &d_ctx], &[n * qd], n * qd),
            g.step(ids.mul, &[d_ctx_gated, &la.ctx, &d_gate], &[n * qd], n * qd),
            g.step(ids.sigmoid_bwd, &[&la.q_gate, &d_gate, &d_q_gate], &[n * qd], n * qd),
        ],
    );

    // ---- gqa_bwd ----
    let ga = Gqa { b: shape.b, t: shape.t, n_heads: nh, n_kv_heads: nkv, head_dim: hd };
    let d_q_normed = g.storage((n * qd) as u64);
    let d_k_normed = g.storage((n * kvd) as u64);
    let d_v = g.storage((n * kvd) as u64);
    match &la.attn {
        AttnSaved::Probs(probs) => {
            let d_scores = g.storage(shape.b as u64 * nh as u64 * shape.t as u64 * shape.t as u64);
            g.submit(&[], &gqa_bwd(g, &ids.kernels, &ga, &la.q_normed, &la.k_normed, &la.v, probs, &d_ctx, &d_scores, &d_q_normed, &d_k_normed, &d_v));
        }
        AttnSaved::Library { lse, gemm } => {
            let attn_shape = AttnShape { b: shape.b, t: shape.t, n_heads: nh, n_kv_heads: nkv, head_dim: hd, block_rows: None };
            let steps = gemm
                .attention_bwd(g, &attn_shape, &la.q_normed, &la.k_normed, &la.v, &la.ctx, lse, &d_ctx, &d_q_normed, &d_k_normed, &d_v)
                .expect("the library attention accepted the forward, so it accepts the backward");
            g.submit(&[], &steps);
        }
        AttnSaved::Flash { lse, ids: fids } => {
            let dsum = g.storage(shape.b as u64 * nh as u64 * shape.t as u64);
            g.submit(&[], &flash_gqa_causal_bwd(g, fids, &ga, &la.q_normed, &la.k_normed, &la.v, &la.ctx, lse, &d_ctx, &dsum, &d_q_normed, &d_k_normed, &d_v));
        }
        AttnSaved::Windowed { lse, ids: fids, window } => {
            let heads = HeadShape { n_heads: nh, n_kv_heads: nkv, head_dim: hd };
            let opts = AttnOptions { window: Some(*window), ..AttnOptions::plain(1.0 / (hd as f32).sqrt()) };
            let layout = Contiguous { b: shape.b, t: shape.t, pos0: 0 };
            g.submit(&[], &flash_ext_bwd(g, fids, &heads, &opts, &AttnInputs::default(), layout, &la.q_normed, &la.k_normed, &la.v, &la.ctx, lse, &d_ctx, &d_q_normed, &d_k_normed, &d_v, &AttnInputGrads::default()));
        }
    }

    // ---- RoPE backward (in place, sign=-1) ----
    let half = shape.rotary_half;
    g.submit(
        &[],
        &[
            rope2d_partial_bwd(g, ids.rope2d_partial, &d_q_normed, w.cos, w.sin, n, nh, half, qd, 0, hd),
            rope2d_partial_bwd(g, ids.rope2d_partial, &d_k_normed, w.cos, w.sin, n, nkv, half, kvd, 0, hd),
        ],
    );

    // ---- per-head QK-norm backward ----
    let d_q_value = g.storage_uninit((n * qd) as u64);
    let d_k = g.storage_uninit((n * kvd) as u64);
    {
        let inv_q = g.storage_uninit((n * nh) as u64);
        let inv_k = g.storage_uninit((n * nkv) as u64);
        let mut s = Vec::new();
        s.extend(rmsnorm_bwd(g, &ids.kernels, &la.q_value, w.q_norm, &d_q_normed, &d_q_value, &inv_q, gw.q_norm, hd, n * nh, shape.rms_eps));
        s.extend(rmsnorm_bwd(g, &ids.kernels, &la.k, w.k_norm, &d_k_normed, &d_k, &inv_k, gw.k_norm, hd, n * nkv, shape.rms_eps));
        g.submit(&[], &s);
    }

    // ---- q_full [value|gate] split backward (concat2, per-head interleaved) ----
    let qpd = shape.n_heads * shape.head_dim * 2;
    let d_q_full = g.storage_uninit((n * qpd) as u64);
    g.submit(&[], &[g.step(ids.concat2, &[&d_q_value, &d_q_gate, &d_q_full], &[n * nh, 1, 1, 1, hd], n * nh * 2 * hd)]);

    (d_q_full, d_k, d_v)
}

/// A GQA layer's linear projections, by checkpoint name (owned here for the reason [`crate::gdn_mixer::GdnProj`]
/// gives).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GqaProj {
    Q,
    K,
    V,
    O,
}

/// The widths a GQA layer's tensors are sized by: the residual, the doubled `[value|gate]` query, the query value
/// width, the key/value width and the head width (the QK-norm gains).
#[derive(Clone, Copy, Debug)]
pub struct GqaWidths {
    pub d_model: u32,
    pub q_proj_dim: u32,
    pub q_dim: u32,
    pub kv_dim: u32,
    pub head_dim: u32,
}

impl GqaWidths {
    /// The layer's attention parameters under `prefix` (`blocks.{l}.`), in checkpoint order: `q_proj`, `k_proj`,
    /// `v_proj`, the two QK-norm gains and `o_proj`.
    pub fn params(&self, prefix: &str) -> Vec<MixerParam> {
        let linear = |proj: GqaProj| {
            let (out, inp) = proj.dims(self);
            MixerParam::Linear { name: format!("{prefix}{}", proj.tensor()), leaf: proj.leaf(), out: out as usize, inp: inp as usize }
        };
        let norm = |leaf: &str| MixerParam::Plain { name: format!("{prefix}{}.{leaf}", GqaProj::SCOPE), numel: self.head_dim as usize };
        let [q_norm, k_norm] = QK_NORM_LEAVES.map(norm);
        vec![linear(GqaProj::Q), linear(GqaProj::K), linear(GqaProj::V), q_norm, k_norm, linear(GqaProj::O)]
    }
}

impl GqaProj {
    /// Every projection, in the order a layer's parameters, adapter sites and weight tables list them.
    pub const ALL: [GqaProj; 4] = [GqaProj::Q, GqaProj::K, GqaProj::V, GqaProj::O];

    /// The attention's checkpoint scope within a layer (`blocks.{l}.self_attn.*`).
    pub const SCOPE: &'static str = "self_attn";

    /// The projection's weight `(out, in)`.
    pub const fn dims(self, w: &GqaWidths) -> (u32, u32) {
        match self {
            GqaProj::Q => (w.q_proj_dim, w.d_model),
            GqaProj::K | GqaProj::V => (w.kv_dim, w.d_model),
            GqaProj::O => (w.d_model, w.q_dim),
        }
    }

    /// The projection's weight within a layer: `self_attn.` then [`Self::weight`].
    pub const fn tensor(self) -> &'static str {
        match self {
            GqaProj::Q => "self_attn.q_proj.weight",
            GqaProj::K => "self_attn.k_proj.weight",
            GqaProj::V => "self_attn.v_proj.weight",
            GqaProj::O => "self_attn.o_proj.weight",
        }
    }

    /// The projection's checkpoint leaf within a layer's `self_attn.` scope, which is also its adapter site.
    pub const fn leaf(self) -> &'static str {
        match self {
            GqaProj::Q => "q_proj",
            GqaProj::K => "k_proj",
            GqaProj::V => "v_proj",
            GqaProj::O => "o_proj",
        }
    }

    /// The projection's weight leaf, [`Self::leaf`] then `.weight`.
    pub const fn weight(self) -> &'static str {
        match self {
            GqaProj::Q => "q_proj.weight",
            GqaProj::K => "k_proj.weight",
            GqaProj::V => "v_proj.weight",
            GqaProj::O => "o_proj.weight",
        }
    }
}

/// Everything a GQA layer's training forward keeps for [`gqa_layer_bwd`]: the mixer's saved state and its output
/// `ctx_gated`, `o_proj`'s input.
pub struct GqaLayerActs {
    pub internals: GqaMixerActs,
    pub ctx_gated: DeviceBuffer,
}

/// One GQA layer's backward: the mixer's shape and weights as the forward ran it, what the forward kept (`acts`),
/// the layer's input `xn1` (`[n, d_model]`, every projection's input), the gradient `d_out` into the layer's output
/// and `d_xn1`, which receives the input gradient.
pub struct GqaLayerBwd<'a> {
    pub shape: GqaMixerShape,
    pub weights: GqaMixerWeights<'a>,
    pub grads: GqaMixerGrads<'a>,
    pub acts: &'a GqaLayerActs,
    pub xn1: &'a DeviceBuffer,
    pub d_out: &'a DeviceBuffer,
    pub d_xn1: &'a DeviceBuffer,
    pub d_model: u32,
    pub n: u32,
}

/// The reverse of a GQA layer - `o_proj`, the mixer, then `q_proj`, `k_proj` and `v_proj` - with each projection's
/// backward run by the model's `proj_bwd`. `q_proj` writes `d_xn1` first, `k_proj` and `v_proj` accumulate onto it.
pub fn gqa_layer_bwd(g: &Gpu, ids: &GqaMixerIds, layer: &GqaLayerBwd, proj_bwd: &mut dyn FnMut(&mut Vec<Step>, GqaProj, &ProjBwd)) {
    let n = layer.n;
    let widths = layer.shape.widths(layer.d_model);
    let (xn1, d_xn1) = (layer.xn1, layer.d_xn1);
    let mut run = |s: &mut Vec<Step>, proj: GqaProj, d_out, x, dx, accumulate| {
        let (nout, k) = proj.dims(&widths);
        proj_bwd(s, proj, &ProjBwd { d_out, x, dx, m: n, k, nout, accumulate });
    };

    let d_ctx_gated = g.storage((n * widths.q_dim) as u64);
    let mut s = Vec::new();
    run(&mut s, GqaProj::O, layer.d_out, &layer.acts.ctx_gated, &d_ctx_gated, false);
    g.submit(&[], &s);

    let (d_q_full, d_k, d_v) = gqa_mixer_bwd(g, ids, &layer.shape, &layer.weights, &layer.grads, &layer.acts.internals, &d_ctx_gated, n);

    let mut s = Vec::new();
    run(&mut s, GqaProj::Q, &d_q_full, xn1, d_xn1, false);
    run(&mut s, GqaProj::K, &d_k, xn1, d_xn1, true);
    run(&mut s, GqaProj::V, &d_v, xn1, d_xn1, true);
    g.submit(&[], &s);
}

#[cfg(test)]
mod ring_copy_tests {
    use super::*;
    use crate::kv_tier::{KvLayer, KvTier};

    /// A ring write then read at row offsets that are NOT multiples of the 64-word binding grain (`row * kvd` with
    /// `kvd = 10`), through both ring tiers: the copies carry their offsets as kernel parameters, so the result does
    /// not depend on the device's `min_storage_buffer_offset_alignment` (the qwen35 `edgerock_serve` tests are the
    /// end-to-end check on a device that enforces it).
    #[test]
    fn ring_rows_round_trip_at_offsets_off_the_binding_grain() {
        let (kvd, window, row0) = (10u64, 7u32, 3u32);
        let mut list = ring_copy_pipelines().to_vec();
        crate::ops::extend_kernel_list(&mut list, &crate::flash_ext::pipelines());
        let g = Gpu::new_cpu(&list);
        let (copy, flash) = (RingCopyIds::resolve(&g), FlashExtIds::resolve(&g));
        for tier in [KvTier::F32, KvTier::BF16] {
            let layer = KvLayer::new(&g, tier, u64::from(row0 + window), kvd, 2);
            let ring = RingChunk { layer: &layer, row0, window, start: 0, flash, copy, ring_attn: None };
            // 5 source rows of small integers (exact in bf16); ring rows 2..5 take source rows 1..4.
            let src_data: Vec<f32> = (0..50).map(|i| i as f32 - 20.0).collect();
            let src = g.storage_init("src", &src_data);
            g.submit(&[], &ring_write(&g, &ring, &layer.k, u64::from(row0) + 2, &src, 1, 3, kvd).into_iter().collect::<Vec<_>>());
            let dst = g.storage_uninit(5 * kvd);
            g.submit(&[], &ring_read(&g, &ring, &layer.k, u64::from(row0) + 2, &dst, 2, 3, kvd).into_iter().collect::<Vec<_>>());
            let got = g.read(&dst, 50);
            assert_eq!(&got[20..50], &src_data[10..40], "{tier}: rows 2..5 of dst are rows 1..4 of src");
        }
    }
}
