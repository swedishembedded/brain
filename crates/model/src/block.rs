// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Reusable transformer-block Step-builders - the composable layer new
//! architectures build on instead of re-hand-rolling dispatch sequences.
//!
//! Each model maps its own PIPELINE kernel indices into [`KernelIds`] (so no
//! model has to reorder its pipeline list), then composes the forward/backward
//! graph from these helpers. They are pure dispatch assembly - no WGSL, no
//! ParamStore, no buffer ownership - so they stay decoupled from any one model
//! and are validated by each caller's gradient check.
//!
//! Covered: RMSNorm and LayerNorm fwd/bwd, the RoPE variants, causal
//! grouped-query and bidirectional attention (materialised, flash and chunked),
//! cross-attention, the decode and KV-cache steps, and the SwiGLU activation
//! fwd/bwd. Linear projections stay in the model (they carry model-specific
//! concerns such as LoRA adapters and bias); mixture-of-experts routing is in
//! `moe.rs`.

// Every builder here takes a device, a kernel-id set, the kernel's buffer
// bindings and its Params fields - so the arity IS the WGSL kernel's binding
// list. Packing those into a struct would put a second, drifting description
// of a kernel's signature next to the authoritative one in the .wgsl, which
// is a failure mode worth preventing.
#![allow(clippy::too_many_arguments)]

use gpu_core::select::{self, KernelVariant};
use gpu_core::{f, DeviceBuffer, DeviceCaps, DeviceClass, Gpu, Step};

use crate::kv_tier::{FlashDecodeShape, KvAppend, KvKernels, KvLayer, PrefillShape};
use crate::ops::PagedDecodeShape;

/// The "this model registered no kernel for this slot" sentinel, for every
/// index set in this module - the `model::block` twin of
/// [`crate::vit::UNREGISTERED`], and the same value.
///
/// A slot holding it must never be dispatched. The builders that can do
/// without a slot check for it; the ones that cannot fail loudly on an
/// out-of-range pipeline index instead of silently running whatever kernel
/// happens to sit at the index that was written there.
///
/// **Filling an unused slot with `0` instead is a silent-corruption defect,
/// not a harmless placeholder.** Index 0 is a real, registered kernel in every
/// PIPELINES list in this workspace, so a misroute through such a slot runs
/// that kernel with another kernel's bindings and uniform. On a GPU backend the
/// binding check turns it into a panic; on `backend-cpu` there is no
/// buffer-count or uniform-size check at dispatch, so it is an out-of-bounds
/// read that no unit test on that backend can see.
pub const UNREGISTERED: usize = usize::MAX;

/// The backward of one linear projection `y = x Wᵀ` a model runs with its own weight, tier and adapters - which is
/// why projections stay in the model, and why a shared layer backward ([`crate::gdn_mixer::gdn_layer_bwd`],
/// [`crate::gqa_mixer::gqa_layer_bwd`]) hands its projections to the model as these. `x` is the `[m, k]` input,
/// `d_out` the `[m, nout]` output gradient; the input gradient goes into `dx`, overwriting it unless `accumulate`.
pub struct ProjBwd<'a> {
    pub d_out: &'a DeviceBuffer,
    pub x: &'a DeviceBuffer,
    pub dx: &'a DeviceBuffer,
    pub m: u32,
    pub k: u32,
    pub nout: u32,
    pub accumulate: bool,
}

/// Kernel-pipeline indices a model supplies from its own PIPELINES list. Only
/// the kernels a given helper uses need valid indices; every other slot is
/// [`UNREGISTERED`].
#[derive(Clone, Copy)]
pub struct KernelIds {
    pub rmsnorm: usize,
    pub rms_inv: usize,
    pub rmsnorm_dx: usize,
    pub rmsnorm_dw: usize,
    pub rope: usize,
    pub rope_bwd: usize,
    pub gqa_scores: usize,
    pub gqa_apply: usize,
    pub attn_softmax: usize,
    pub gqa_dscores: usize,
    pub gqa_dv: usize,
    pub gqa_dq: usize,
    pub gqa_dk: usize,
    pub silu_mul: usize,
    pub silu_da: usize,
    pub silu_db: usize,
    /// The COALESCED RMSNorm forward twin (`rmsnorm_rows`), or [`UNREGISTERED`]
    /// when the model has not registered that pipeline. Purely a performance
    /// slot: [`rmsnorm_fwd`] selects between it and `rmsnorm` through
    /// [`rms_variant`], and a model that leaves it unregistered gets the twin
    /// the `Gpu` appends beside a canonical `rmsnorm` (`Gpu::twin_of`).
    ///
    /// It is a slot on [`KernelIds`] rather than an argument because the
    /// builders that pay the most for the naive kernel are the SHARED ones -
    /// `gqa_attn_qkv`'s three norms, [`crate::gqa_mixer::gqa_mixer_fwd`]'s
    /// QK-norms, [`crate::gdn_mixer::gdn_mixer_fwd`]'s gated norm - which no
    /// model can reach from its own call sites. Registering one pipeline and
    /// filling one slot switches every RMSNorm a model composes, including
    /// the ones inside those builders.
    pub rmsnorm_rows: usize,
    /// The COALESCED RMSNorm backward-x twin (`rmsnorm_dx_rows`), or
    /// [`UNREGISTERED`] when the model has not registered that pipeline -
    /// same convention as [`KernelIds::rmsnorm_rows`], for the backward half:
    /// [`rmsnorm_bwd`] selects between it and `rmsnorm_dx` through
    /// [`rms_variant`]. Unlike the forward kernel, `rmsnorm_dx.wgsl` has no
    /// cooperative sibling at all today (one thread walks the whole row
    /// TWICE, once per independent reduction) - this is the training-side
    /// half of that fix.
    pub rmsnorm_dx_rows: usize,
}

/// The slot `name` occupies in `g`'s pipeline list. A missing kernel is a build defect (the model's pipeline list
/// omits what its id set names), so it panics naming the kernel.
pub fn kernel_slot(g: &Gpu, name: &str) -> usize {
    g.kernel_index(name).unwrap_or_else(|| panic!("kernel '{name}' is not in this device's pipeline list"))
}

impl KernelIds {
    /// Every slot resolved by name in `g`'s pipeline list, once, where a model is built. `rope`/`rope_bwd` (a
    /// table-driven-rotary model registers neither) and the coalesced RMSNorm twins are [`UNREGISTERED`] when the
    /// list does not carry them; every other kernel must be there.
    pub fn resolve(g: &Gpu) -> KernelIds {
        let optional = |name: &str| g.kernel_index(name).unwrap_or(UNREGISTERED);
        let k = |name: &str| kernel_slot(g, name);
        KernelIds {
            rmsnorm: k("rmsnorm"),
            rms_inv: k("rms_inv"),
            rmsnorm_dx: k("rmsnorm_dx"),
            rmsnorm_dx_rows: optional("rmsnorm_dx_rows"),
            rmsnorm_dw: k("rmsnorm_dw"),
            rope: optional("rope"),
            rope_bwd: optional("rope_bwd"),
            gqa_scores: k("gqa_scores"),
            gqa_apply: k("gqa_apply"),
            attn_softmax: k("attn_softmax"),
            gqa_dscores: k("gqa_bwd_dscores"),
            gqa_dv: k("gqa_bwd_dv"),
            gqa_dq: k("gqa_bwd_dq"),
            gqa_dk: k("gqa_bwd_dk"),
            silu_mul: k("silu_mul"),
            silu_da: k("silu_bwd_da"),
            silu_db: k("silu_bwd_db"),
            rmsnorm_rows: optional("rmsnorm_rows"),
        }
    }

    /// Every slot, paired with its field name - the enumeration a model's own
    /// "no unused slot is dispatchable" gate walks. It lives here, next to the
    /// struct, so adding a field cannot leave a gate silently checking 17 of 18
    /// slots.
    pub fn slots(&self) -> [(&'static str, usize); 18] {
        [
            ("rmsnorm", self.rmsnorm),
            ("rmsnorm_rows", self.rmsnorm_rows),
            ("rms_inv", self.rms_inv),
            ("rmsnorm_dx", self.rmsnorm_dx),
            ("rmsnorm_dx_rows", self.rmsnorm_dx_rows),
            ("rmsnorm_dw", self.rmsnorm_dw),
            ("rope", self.rope),
            ("rope_bwd", self.rope_bwd),
            ("gqa_scores", self.gqa_scores),
            ("gqa_apply", self.gqa_apply),
            ("attn_softmax", self.attn_softmax),
            ("gqa_dscores", self.gqa_dscores),
            ("gqa_dv", self.gqa_dv),
            ("gqa_dq", self.gqa_dq),
            ("gqa_dk", self.gqa_dk),
            ("silu_mul", self.silu_mul),
            ("silu_da", self.silu_da),
            ("silu_db", self.silu_db),
        ]
    }
}

/// Grouped-query attention shape (MHA is the special case `n_kv_heads == n_heads`).
#[derive(Clone, Copy)]
pub struct Gqa {
    pub b: u32,
    pub t: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
}

impl Gqa {
    pub fn group(&self) -> u32 {
        self.n_heads / self.n_kv_heads
    }
    fn params(&self) -> [u32; 6] {
        [self.b, self.n_heads, self.n_kv_heads, self.t, self.head_dim, self.group()]
    }
}

/// RMSNorm forward: `out = (x / sqrt(mean(x^2) + eps)) * w` over the last
/// `dim` axis, one row per invocation (`rows` total).
///
/// `eps` is the checkpoint's own (`rms_norm_eps`): every RMSNorm kernel takes
/// it as a param, so no model is normalized with an epsilon it did not ask for.
///
/// Dispatches the coalesced `rmsnorm_rows` when the model registered it
/// ([`KernelIds::rmsnorm_rows`]) and the device can run a workgroup reduction,
/// the per-element `rmsnorm` otherwise - the choice is [`rms_variant`]'s, i.e.
/// `backend_api::select`'s, never a backend name's.
///
/// Why the seam is here and not only at model call sites: `rmsnorm.wgsl` gives
/// thread `t` row `t`, so a warp's 32 loads are `dim` floats apart and every
/// 32-byte sector fetched serves ONE useful float. That penalty is worst at
/// the `rows = 1` of a decode step - measured on a real two-card Qwen3.8-27B
/// it was the dominant share of device time per token, more than the whole int8 weight
/// stream underneath it - but the swept comparison in `rmsnorm_rows.wgsl` wins
/// at every row width. Models compose this builder from inside
/// `gqa_attn_qkv`, [`crate::gqa_mixer`] and [`crate::gdn_mixer`], so a
/// per-model fix cannot reach those norms at all.
///
/// NOT a bit-identical swap: 64 partial sums fold in a different order,
/// agreeing to ~3e-6 max_abs. That is why the swap is made here, at an explicit
/// seam, and not as a transparent dispatch rewrite, and why the shared
/// variant-agreement gate ([`assert_rmsnorm_variant_agrees`]) checks it against
/// a HOST reference.
pub fn rmsnorm_fwd(g: &Gpu, k: &KernelIds, x: &DeviceBuffer, w: &DeviceBuffer, out: &DeviceBuffer, dim: u32, rows: u32, eps: f32) -> Step {
    let coop = (k.rmsnorm_rows != UNREGISTERED).then_some(k.rmsnorm_rows);
    let (kind, grid) = rms_variant(g, k.rmsnorm, coop, rows, dim);
    g.dispatch(kind, &[x, w, out], &[dim, rows, f(eps)], grid)
}

/// [`rmsnorm_fwd`] over bound ranges of `x` and `out` (`(word offset, words)`, `(0, 0)` for the whole buffer): the
/// same variant choice, for rows that live inside a larger buffer (one pass's rows of a looped decoder's per-pass
/// slab).
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_fwd_sliced(g: &Gpu, k: &KernelIds, x: (&DeviceBuffer, (u64, u64)), w: &DeviceBuffer, out: (&DeviceBuffer, (u64, u64)), dim: u32, rows: u32, eps: f32) -> Step {
    let coop = (k.rmsnorm_rows != UNREGISTERED).then_some(k.rmsnorm_rows);
    let (kind, grid) = rms_variant(g, k.rmsnorm, coop, rows, dim);
    g.dispatch_sliced(kind, &[x.0, w, out.0], &[x.1, (0, 0), out.1], &[dim, rows, f(eps)], grid)
}

/// Rows from which the gain gradient runs in two stages ([`rmsnorm_dw_steps`]), and the rows one partial sums.
pub const RMSNORM_DW_SPLIT_ROWS: u32 = 2048;
const RMSNORM_DW_CHUNK: u32 = 64;

/// `gw[c] += Σ_n dy[n,c]·x[n,c]·inv[n]`: one thread per channel (the `rmsnorm_dw` kernel at index `rmsnorm_dw`) for a few rows; for many (a training
/// batch) chunked partial sums and their reduction (`rmsnorm_dw_part`, `rmsnorm_dw_sum`) when the `Gpu` registered
/// them, so the rows spread over `chunks * dim` threads instead of `dim`.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_dw_steps(g: &Gpu, rmsnorm_dw: usize, x: &DeviceBuffer, dy: &DeviceBuffer, inv: &DeviceBuffer, gw: &DeviceBuffer, dim: u32, rows: u32) -> Vec<Step> {
    match (rows >= RMSNORM_DW_SPLIT_ROWS, g.kernel_index("rmsnorm_dw_part"), g.kernel_index("rmsnorm_dw_sum")) {
        (true, Some(part_k), Some(sum_k)) => {
            let chunks = rows.div_ceil(RMSNORM_DW_CHUNK);
            let part = g.storage(chunks as u64 * dim as u64);
            vec![g.step(part_k, &[dy, x, inv, &part], &[dim, rows, RMSNORM_DW_CHUNK], chunks * dim), g.step(sum_k, &[&part, gw], &[dim, chunks], dim)]
        }
        _ => vec![g.step(rmsnorm_dw, &[dy, x, inv, gw], &[dim, rows], dim)],
    }
}

/// RMSNorm backward: always the input grad (`dx`); the gain grad (`gw`, needing
/// the per-row inverse `inv`) only when `gw` is `Some` (trainable gain).
///
/// `dx` dispatches the coalesced `rmsnorm_dx_rows` when the model registered
/// it ([`KernelIds::rmsnorm_dx_rows`]) and the device can run a workgroup
/// reduction, the per-element `rmsnorm_dx` otherwise - [`rms_variant`]'s
/// choice, same seam [`rmsnorm_fwd`] uses for the forward half (both are
/// `Op::RmsNorm`: same row mapping, same one-barrier cooperative constraint).
pub fn rmsnorm_bwd(
    g: &Gpu,
    k: &KernelIds,
    x: &DeviceBuffer,
    w: &DeviceBuffer,
    dy: &DeviceBuffer,
    dx: &DeviceBuffer,
    inv: &DeviceBuffer,
    gw: Option<&DeviceBuffer>,
    dim: u32,
    rows: u32,
    eps: f32,
) -> Vec<Step> {
    let mut s = Vec::new();
    if let Some(gw) = gw {
        s.push(g.step(k.rms_inv, &[x, inv], &[dim, rows, f(eps)], rows));
        s.extend(rmsnorm_dw_steps(g, k.rmsnorm_dw, x, dy, inv, gw, dim, rows));
    }
    let coop = (k.rmsnorm_dx_rows != UNREGISTERED).then_some(k.rmsnorm_dx_rows);
    let (kind, grid) = rms_variant(g, k.rmsnorm_dx, coop, rows, dim);
    s.push(g.dispatch(kind, &[x, w, dy, dx], &[dim, rows, f(eps)], grid));
    s
}

/// Half-split RoPE (forward) in place on a contiguous q/k buffer (one head-group
/// per row). `row_stride` is the per-row width; `theta` the rotary base.
pub fn rope_fwd(g: &Gpu, k: &KernelIds, buf: &DeviceBuffer, n: u32, n_heads: u32, head_dim: u32, row_stride: u32, t: u32, theta: f32) -> Step {
    let half = head_dim / 2;
    g.step(k.rope, &[buf], &[n, n_heads, head_dim, row_stride, 0, t, f(theta)], n * n_heads * half)
}

/// Table-driven interleaved M-RoPE (forward), in place on a contiguous q/k
/// buffer: the same half-split rotation `rope_fwd` applies, but the per-token
/// angle comes from a precomputed `[rows, head_dim/2]` `cos`/`sin` table
/// (`qwen3vl::mrope::mrope_tables`) instead of a single scalar position - the
/// seam that lets a caller feed genuinely divergent per-axis (text/image/
/// video/audio) positions, or the degenerate all-axes-equal case (which
/// `qwen3vl::mrope`'s own test proves collapses to identical output). `qwen3::
/// Qwen::rope2d_step` already dispatches this exact kernel for Qwen3-VL;
/// hoisted here so a second model (`qwen3omnimoe::thinker`) doesn't re-wire it.
///
/// `kernel` is `kernels::ROPE2D`'s pipeline index in the caller's own table -
/// not a [`KernelIds`] field, since it pairs with two extra buffer bindings
/// (`cos`/`sin`) `rope_fwd` doesn't have; folding it in would grow every
/// other model's `KernelIds` literal for a kernel most never dispatch (same
/// reasoning as `model::moe`'s separate `MoeIds`).
#[allow(clippy::too_many_arguments)]
pub fn rope2d_fwd(g: &Gpu, kernel: usize, buf: &DeviceBuffer, cos: &DeviceBuffer, sin: &DeviceBuffer, rows: u32, n_heads: u32, head_dim: u32, row_stride: u32) -> Step {
    let half = head_dim / 2;
    // tmod = rows: an exact per-token table, no frame-repeat (Omni's
    // get_rope_index already assigns one position per token, video included).
    g.step(kernel, &[buf, cos, sin], &[rows, n_heads, half, row_stride, 0, rows, f(1.0)], rows * n_heads * half)
}

/// Table-driven interleaved M-RoPE (forward), **partial**: rotates only the
/// first `rot_dim = 2*half` channels of each `head_dim`-wide head, leaving
/// `head_dim - rot_dim` channels untouched (Qwen3.5's
/// `partial_rotary_factor`). Dispatches `kernels::ROPE2D_PARTIAL`
/// (`rope2d_partial.wgsl`) - unlike `rope2d_fwd`, the per-head stride in the
/// buffer is the FULL `head_dim`, not `2*half`, so the two kernels are not
/// interchangeable at a partial rotary factor (see the kernel's header for
/// why a plain `rope2d` dispatch would corrupt every head after the first).
/// `half` is the table width (`rot_dim/2`), built by
/// `qwen3vl::mrope::mrope_tables` called with `head_dim = rot_dim`.
#[allow(clippy::too_many_arguments)]
pub fn rope2d_partial_fwd(
    g: &Gpu,
    kernel: usize,
    buf: &DeviceBuffer,
    cos: &DeviceBuffer,
    sin: &DeviceBuffer,
    rows: u32,
    n_heads: u32,
    half: u32,
    row_stride: u32,
    off: u32,
    head_dim: u32,
) -> Step {
    g.step(
        kernel,
        &[buf, cos, sin],
        &[rows, n_heads, half, row_stride, off, rows, f(1.0), head_dim],
        rows * n_heads * half,
    )
}

/// The exact inverse of [`rope2d_partial_fwd`] (`sign = -1`), for backward.
#[allow(clippy::too_many_arguments)]
pub fn rope2d_partial_bwd(
    g: &Gpu,
    kernel: usize,
    buf: &DeviceBuffer,
    cos: &DeviceBuffer,
    sin: &DeviceBuffer,
    rows: u32,
    n_heads: u32,
    half: u32,
    row_stride: u32,
    off: u32,
    head_dim: u32,
) -> Step {
    g.step(
        kernel,
        &[buf, cos, sin],
        &[rows, n_heads, half, row_stride, off, rows, f(-1.0), head_dim],
        rows * n_heads * half,
    )
}

/// Round-trip `buf` (`[rows, n_kv * head_dim]` f32, keys or values) in place through a KV cache's encoding with
/// `kernel` (`kv_roundtrip_i8` or `kv_roundtrip_fp8`): what the cache would hold for each (row, kv head). The training
/// attention then reads the cache's values, forward and backward; nothing in the backward reads the unquantised row, so the
/// gradient passes straight through.
pub fn kv_roundtrip(g: &Gpu, kernel: usize, buf: &DeviceBuffer, rows: u32, n_kv: u32, head_dim: u32) -> Step {
    g.step(kernel, &[buf], &[rows, n_kv * head_dim, head_dim, 0], rows * n_kv)
}

/// Half-split RoPE backward (in place on the grad buffer).
pub fn rope_bwd(g: &Gpu, k: &KernelIds, buf: &DeviceBuffer, n: u32, n_heads: u32, head_dim: u32, row_stride: u32, t: u32, theta: f32) -> Step {
    let half = head_dim / 2;
    g.step(k.rope_bwd, &[buf], &[n, n_heads, head_dim, row_stride, 0, t, f(theta)], n * n_heads * half)
}

/// GQA attention forward: `scores = qkᵀ/√d (+causal)`, `probs = softmax(scores)`,
/// `ctx = probs·v`. `q`/`ctx` are `[B*T, n_heads*head_dim]`; `k`/`v` are
/// `[B*T, n_kv_heads*head_dim]`; `scores`/`probs` are `[B*n_heads*T*T]`.
pub fn gqa_fwd(
    g: &Gpu,
    k: &KernelIds,
    a: &Gqa,
    q: &DeviceBuffer,
    kbuf: &DeviceBuffer,
    v: &DeviceBuffer,
    scores: &DeviceBuffer,
    probs: &DeviceBuffer,
    ctx: &DeviceBuffer,
) -> Vec<Step> {
    let p = a.params();
    vec![
        g.step(k.gqa_scores, &[q, kbuf, scores], &p, a.b * a.n_heads * a.t * a.t),
        g.step(k.attn_softmax, &[scores, probs], &[a.b, a.n_heads, a.t], a.b * a.n_heads * a.t),
        g.step(k.gqa_apply, &[probs, v, ctx], &p, a.b * a.n_heads * a.t * a.head_dim),
    ]
}

/// [`gqa_fwd`] with an additive per-key mask on the scores (the
/// `gqa_scores_kmask` kernel): `kmask[j]` is 0 for live keys, -3.4e38 for
/// excluded ones - right-padded encoder batches where pad tokens are queries
/// but must not be attended as keys. The kmask pipeline id is passed
/// explicitly so [`KernelIds`] (a struct literal at every call site in the
/// workspace) stays unchanged for models that never mask.
pub fn gqa_fwd_kmask(
    g: &Gpu,
    kmask_kernel: usize,
    k: &KernelIds,
    a: &Gqa,
    q: &DeviceBuffer,
    kbuf: &DeviceBuffer,
    kmask: &DeviceBuffer,
    v: &DeviceBuffer,
    scores: &DeviceBuffer,
    probs: &DeviceBuffer,
    ctx: &DeviceBuffer,
) -> Vec<Step> {
    let p = a.params();
    vec![
        g.step(kmask_kernel, &[q, kbuf, kmask, scores], &p, a.b * a.n_heads * a.t * a.t),
        g.step(k.attn_softmax, &[scores, probs], &[a.b, a.n_heads, a.t], a.b * a.n_heads * a.t),
        g.step(k.gqa_apply, &[probs, v, ctx], &p, a.b * a.n_heads * a.t * a.head_dim),
    ]
}

/// [`gqa_fwd`] with a sliding-window causal mask (the `gqa_scores_win`
/// kernel): key `j` is live only for `i-window < j <= i`. `window >= a.t`
/// degenerates to `gqa_fwd`'s plain causal mask exactly (see the kernel's own
/// doc), so a caller with no window requirement may always use this entry
/// point instead of keeping two call sites. The kernel id is passed
/// explicitly, same convention as [`gqa_fwd_kmask`], so [`KernelIds`] stays
/// unchanged for models that never window.
#[allow(clippy::too_many_arguments)]
pub fn gqa_fwd_win(
    g: &Gpu,
    win_kernel: usize,
    k: &KernelIds,
    a: &Gqa,
    window: u32,
    q: &DeviceBuffer,
    kbuf: &DeviceBuffer,
    v: &DeviceBuffer,
    scores: &DeviceBuffer,
    probs: &DeviceBuffer,
    ctx: &DeviceBuffer,
) -> Vec<Step> {
    let mut p = a.params().to_vec();
    p.push(window);
    vec![
        g.step(win_kernel, &[q, kbuf, scores], &p, a.b * a.n_heads * a.t * a.t),
        g.step(k.attn_softmax, &[scores, probs], &[a.b, a.n_heads, a.t], a.b * a.n_heads * a.t),
        g.step(k.gqa_apply, &[probs, v, ctx], &p[..6], a.b * a.n_heads * a.t * a.head_dim),
    ]
}

/// Kernel-pipeline indices for incremental KV-cache decode attention - the
/// O(cached length) twin of [`gqa_fwd`]'s O(T²) full recompute. Hoisted from
/// `qwen3::Qwen`'s `decode_steps` (`crates/qwen3/src/model.rs`) so a second
/// model (`qwen3omnimoe::thinker`, a 48-layer MoE decoder) reuses the exact same
/// dispatch sequence instead of re-deriving it - the "one implementation,
/// migrate existing users" rule this crate exists to enforce.
#[derive(Clone, Copy)]
pub struct GqaDecodeIds {
    pub kv_append: usize,
    pub attn_decode_scores: usize,
    pub decode_softmax: usize,
    pub attn_decode_apply: usize,
}

/// One incremental decode step of GQA attention: appends the new token's
/// (already QK-normed + RoPE'd) `k_new`/`v_new` into the persistent per-layer
/// `kcache`/`vcache` at row `pos`, then attends `q` (the same new token) against
/// all `pos+1` cached positions - O(cached length), not O(cached length)²,
/// and implicitly causal (only ever reads cache rows `0..=pos`, never later
/// ones, since none exist yet).
///
/// `q` is `[n_heads*head_dim]`; `k_new`/`v_new` are `[n_kv_heads*head_dim]`
/// (a SINGLE new token's row, batch-of-one - this is a decode primitive, not
/// a batched one). `kcache`/`vcache` are the persistent `[cap, n_kv_heads*
/// head_dim]` per-layer buffers the caller sized upfront for the whole
/// generation (`cap` = max sequence length, prompt + max_new_tokens);
/// `scores`/`probs` are `[n_heads, cap]`-strided scratch; `ctx` is
/// `[n_heads*head_dim]`, this step's attention output (feed straight into the
/// output projection, exactly like [`gqa_fwd`]'s `ctx`).
///
/// A batched prefill can reuse the SAME cache buffers without a per-token
/// loop: after a normal [`gqa_fwd`] pass over the prompt's `n` positions, bulk
/// -copy the resulting `k`/`v` (`[n, n_kv_heads*head_dim]`, contiguous, same
/// per-row layout as the cache) into `kcache`/`vcache` rows `0..n` with one
/// `kv_append` dispatch each (`width = n*n_kv_heads*head_dim, row = 0` - a
/// flat prefix copy), then decode steps continue from `pos = n`.
#[allow(clippy::too_many_arguments)]
pub fn gqa_decode_step(
    g: &Gpu,
    k: &GqaDecodeIds,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    pos: u32,
    cap: u32,
    q: &DeviceBuffer,
    k_new: &DeviceBuffer,
    v_new: &DeviceBuffer,
    kcache: &DeviceBuffer,
    vcache: &DeviceBuffer,
    scores: &DeviceBuffer,
    probs: &DeviceBuffer,
    ctx: &DeviceBuffer,
) -> Vec<Step> {
    let group = n_heads / n_kv_heads;
    let hkv = n_kv_heads * head_dim;
    let t = pos + 1;
    let scale = 1.0 / (head_dim as f32).sqrt();
    vec![
        g.step(k.kv_append, &[k_new, kcache], &[hkv, pos], hkv),
        g.step(k.kv_append, &[v_new, vcache], &[hkv, pos], hkv),
        g.step(k.attn_decode_scores, &[q, kcache, scores], &[n_heads, group, head_dim, t, cap, hkv, f(scale)], n_heads * t),
        g.step(k.decode_softmax, &[scores, probs], &[n_heads, t, cap], n_heads),
        g.step(k.attn_decode_apply, &[probs, vcache, ctx], &[n_heads, group, head_dim, t, cap, hkv], n_heads * head_dim),
    ]
}

/// Kernel-pipeline indices [`gqa_decode_batched_step`] dispatches - the
/// CROSS-SEQUENCE sibling of [`GqaDecodeIds`], and the decode-shaped sibling of
/// [`GqaChunkIds`].
#[derive(Clone, Copy)]
pub struct GqaDecodeBatchedIds {
    /// `paged_kv_append_batched.wgsl` - the batched twin of [`GqaDecodeIds::
    /// kv_append`]: one dispatch places EVERY sequence's new K (or V) row into
    /// its own `(block, offset)` slot of the shared pool.
    pub kv_append_batched: usize,
    /// `paged_decode_scores_batched.wgsl`.
    pub scores_batched: usize,
    /// `decode_softmax_batched.wgsl`.
    pub softmax_batched: usize,
    /// `paged_decode_apply_batched.wgsl`.
    pub apply_batched: usize,
}

/// One decode step for a BATCH of independent sequences sharing one physical
/// paged-KV pool - five dispatches total, whatever the batch size.
///
/// This is [`gqa_decode_step`] generalised across SEQUENCES exactly as
/// [`gqa_chunk_step`] generalises it across a chunk's TOKENS, and it is the
/// primitive a continuous-batching engine needs: every row of the batch is a
/// different request, at a different context length, whose cached history lives
/// in whatever physical blocks the allocator handed it. There is no
/// relationship at all between a row's position in the batch and where its
/// history sits in the pool - the two `[batch]`/`[batch, max_bt]` index buffers
/// are what carries it.
///
/// Buffer contracts:
/// * `q` is `[batch, n_heads*head_dim]`, `k_new`/`v_new` are
///   `[batch, n_kv_heads*head_dim]` - one row per sequence, this step's own
///   new token.
/// * `pool_k`/`pool_v` are the shared `[num_blocks*block_size,
///   n_kv_heads*head_dim]` pools. A flat per-sequence cache is the degenerate
///   `num_blocks = 1` case of one.
/// * `blocks`/`offsets` are `[batch]` u32: where sequence `b`'s NEW token is
///   written (`BlockTable::append`'s own return value). The append overwrites,
///   so a slot recycled from a finished sequence carries nothing stale.
/// * `block_tables` is `[batch, max_bt]` u32 - sequence `b`'s whole physical
///   block list, row-major, padded to `max_bt`. Entries past
///   `ceil(seq_lens[b]/block_size)` are never read.
/// * `seq_lens` is `[batch]` u32 and must COUNT THE NEW TOKEN
///   (`seq_lens[b] == offsets[b] + block_index*block_size + 1`): it is both the
///   causal bound and the softmax's own normalisation width.
/// * `cap` is the `scores`/`probs` row stride and must be `>=` every
///   `seq_lens[b]`; `scores`/`probs` are `[batch, n_heads, cap]`. It is pure
///   addressing, not a compute bound - a caller may size it for its engine's
///   whole per-sequence capacity while the live sequences are much shorter.
/// * `ctx` is `[batch, n_heads*head_dim]`, this step's attention output.
///
/// `blocks`/`offsets`/`block_tables`/`seq_lens` are caller-owned because one
/// batch's four index buffers are shared unchanged by every attention layer in
/// that step - rebuilding them per layer would be `n_full` identical host
/// writes per token.
///
/// Where the device runs the native batched decode attention for this head width
/// ([`native_paged_decode_batched`]: two or more sequences, a group of at most 8) the
/// triad is that one launch, which streams each K and V row once per kv head and
/// reads no score slab; `scores`/`probs` are then untouched.
pub fn gqa_decode_batched_step(
    g: &Gpu,
    k: &GqaDecodeBatchedIds,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    batch: u32,
    block_size: u32,
    max_bt: u32,
    cap: u32,
    q: &DeviceBuffer,
    k_new: &DeviceBuffer,
    v_new: &DeviceBuffer,
    pool_k: &DeviceBuffer,
    pool_v: &DeviceBuffer,
    blocks: &DeviceBuffer,
    offsets: &DeviceBuffer,
    block_tables: &DeviceBuffer,
    seq_lens: &DeviceBuffer,
    scores: &DeviceBuffer,
    probs: &DeviceBuffer,
    ctx: &DeviceBuffer,
) -> Vec<Step> {
    assert!(batch > 0, "gqa_decode_batched_step: empty batch");
    assert!(max_bt > 0, "gqa_decode_batched_step: max_bt must be >= 1");
    assert!(cap <= max_bt * block_size, "gqa_decode_batched_step: cap {cap} exceeds the addressable pool window {} per sequence", max_bt * block_size);
    let group = n_heads / n_kv_heads;
    let hkv = n_kv_heads * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let append_k = g.step(k.kv_append_batched, &[k_new, blocks, offsets, pool_k], &[batch, hkv, block_size], batch * hkv);
    let append_v = g.step(k.kv_append_batched, &[v_new, blocks, offsets, pool_v], &[batch, hkv, block_size], batch * hkv);
    if let Some(attend) = native_paged_decode_batched(g, false, &[q, pool_k, pool_v, block_tables, seq_lens, ctx], &[batch, n_heads, n_kv_heads, head_dim, group, block_size, max_bt]) {
        return vec![append_k, append_v, attend];
    }
    vec![
        append_k,
        append_v,
        g.step(
            k.scores_batched,
            &[q, pool_k, block_tables, seq_lens, scores],
            &[batch, n_heads, group, head_dim, block_size, hkv, cap, max_bt, f(scale)],
            batch * n_heads * cap,
        ),
        g.step(k.softmax_batched, &[scores, seq_lens, probs], &[batch, n_heads, cap], batch * n_heads),
        g.step(
            k.apply_batched,
            &[probs, pool_v, block_tables, seq_lens, ctx],
            &[batch, n_heads, group, head_dim, block_size, hkv, cap, max_bt],
            batch * n_heads * head_dim,
        ),
    ]
}

/// [`gqa_decode_batched_step`] over a [`KvLayer`] in any `KvTier`: the same
/// buffer contracts, with the pool a layer's K and V planes instead of two
/// `f32` buffers, so a compact tier changes what is resident and not what is
/// computed.
///
/// Where [`KvKernels::flash_decode_available`] (head_dim 256 on a device that
/// runs workgroup-barrier kernels) the attention is the fused split-key kernel:
/// two appends and two dispatches, no score slab. Otherwise it is the five
/// dispatches of [`gqa_decode_batched_step`] over the tier's kernels, with
/// `softmax` the caller's `decode_softmax_batched` pipeline and the
/// `[batch, n_heads, cap]` scores/probs scratch allocated here.
pub fn gqa_decode_batched_step_kv(
    g: &Gpu,
    kv: &KvKernels,
    softmax: usize,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    batch: u32,
    block_size: u32,
    max_bt: u32,
    cap: u32,
    pin_splits: bool,
    q: &DeviceBuffer,
    k_new: &DeviceBuffer,
    v_new: &DeviceBuffer,
    layer: &KvLayer,
    blocks: &DeviceBuffer,
    offsets: &DeviceBuffer,
    block_tables: &DeviceBuffer,
    seq_lens: &DeviceBuffer,
    ctx: &DeviceBuffer,
) -> Vec<Step> {
    assert!(batch > 0, "gqa_decode_batched_step_kv: empty batch");
    let append = KvAppend { batch, kv_stride: n_kv_heads * head_dim, block_size, head_dim };
    let mut steps = vec![kv.append(g, &layer.k, k_new, blocks, offsets, append), kv.append(g, &layer.v, v_new, blocks, offsets, append)];
    steps.extend(gqa_decode_batched_attend_steps_kv(g, kv, softmax, n_heads, n_kv_heads, head_dim, batch, block_size, max_bt, cap, pin_splits, q, layer, block_tables, seq_lens, ctx));
    steps
}

/// [`gqa_decode_batched_step_kv`] without the two KV appends: the attention
/// over a layer that already holds this step's new K and V row - the fused
/// split-key kernel where [`KvKernels::flash_decode_available`], the
/// scores/softmax/apply triad otherwise. For a caller whose own kernel has done
/// the appends (the fused decode prep writes them as it normalises and rotates
/// the head).
#[allow(clippy::too_many_arguments)]
pub fn gqa_decode_batched_attend_steps_kv(
    g: &Gpu,
    kv: &KvKernels,
    softmax: usize,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    batch: u32,
    block_size: u32,
    max_bt: u32,
    cap: u32,
    pin_splits: bool,
    q: &DeviceBuffer,
    layer: &KvLayer,
    block_tables: &DeviceBuffer,
    seq_lens: &DeviceBuffer,
    ctx: &DeviceBuffer,
) -> Vec<Step> {
    assert!(batch > 0, "gqa_decode_batched_step_kv: empty batch");
    assert!(max_bt > 0, "gqa_decode_batched_step_kv: max_bt must be >= 1");
    assert!(cap <= max_bt * block_size, "gqa_decode_batched_step_kv: cap {cap} exceeds the addressable pool window {} per sequence", max_bt * block_size);
    let kv_stride = n_kv_heads * head_dim;
    let shape = PagedDecodeShape { batch, n_heads, group: n_heads / n_kv_heads, head_dim, block_size, kv_stride, cap, max_bt, scale: 1.0 / (head_dim as f32).sqrt() };
    if kv.flash_decode_available(g, head_dim, n_heads / n_kv_heads) {
        let fused = FlashDecodeShape { batch, n_heads, n_kv_heads, head_dim, block_size, max_bt, cap, pin_splits };
        return kv.flash_decode(g, q, &layer.k, &layer.v, block_tables, seq_lens, ctx, fused);
    }
    let scores = g.storage(batch as u64 * n_heads as u64 * cap as u64);
    let probs = g.storage(batch as u64 * n_heads as u64 * cap as u64);
    vec![
        kv.scores(g, q, &layer.k, block_tables, seq_lens, &scores, shape),
        g.step(softmax, &[&scores, seq_lens, &probs], &[batch, n_heads, cap], batch * n_heads),
        kv.apply(g, &probs, &layer.v, block_tables, seq_lens, ctx, shape),
    ]
}

/// Bulk-fill a KV cache's rows `0..n` from a batched prefill's contiguous
/// `k`/`v` output - see [`gqa_decode_step`]'s doc for why one `kv_append`
/// dispatch suffices (a flat prefix copy, since the cache and the batched
/// buffer share the same per-row `n_kv_heads*head_dim` stride).
///
/// Rows `0..n` only: `kv_append.wgsl` writes at `row*width`, so widening
/// `width` to the whole chunk pins the destination to a multiple of the chunk
/// length. A prefill that consumes a prompt in SEVERAL rounds needs rows
/// `start..start+n` for an arbitrary `start` - use [`kv_cache_fill_at`].
pub fn kv_cache_fill(g: &Gpu, kv_append: usize, src: &DeviceBuffer, cache: &DeviceBuffer, n: u32, n_kv_heads: u32, head_dim: u32) -> Step {
    let width = n * n_kv_heads * head_dim;
    g.step(kv_append, &[src, cache], &[width, 0], width)
}

/// [`kv_cache_fill`] at an ARBITRARY row offset: fill a KV cache's rows
/// `start..start+n` from a chunk's contiguous `[n, n_kv_heads*head_dim]`
/// `k`/`v` output. The round-`>=2` primitive of a chunked prefill, where the
/// destination offset is the number of prompt tokens already consumed and has
/// no relation to the chunk length.
///
/// Dispatches `splice.wgsl` (`dst[base+i] = src[i]`, an independent compact
/// source and destination offset) rather than `kv_append.wgsl`, whose
/// destination is always `row*width` - see [`kv_cache_fill`]'s own doc for why
/// that cannot express this. Overwrites (never accumulates), so a cache row
/// pool reused across sequences carries no stale contribution.
pub fn kv_cache_fill_at(g: &Gpu, splice: usize, src: &DeviceBuffer, cache: &DeviceBuffer, start: u32, n: u32, n_kv_heads: u32, head_dim: u32) -> Step {
    let row = n_kv_heads * head_dim;
    g.step(splice, &[src, cache], &[n * row, start * row], n * row)
}

/// Kernel-pipeline indices [`gqa_chunk_step`] dispatches - the chunked
/// (multi-token-per-dispatch) sibling of [`GqaDecodeIds`].
#[derive(Clone, Copy)]
pub struct GqaChunkIds {
    /// `splice.wgsl` - [`kv_cache_fill_at`]'s own kernel.
    pub splice: usize,
    /// `paged_decode_scores_batched.wgsl`.
    pub scores_batched: usize,
    /// `decode_softmax_batched.wgsl`.
    pub softmax_batched: usize,
    /// `paged_decode_apply_batched.wgsl`.
    pub apply_batched: usize,
    /// `paged_flash_prefill.wgsl` - one dispatch replacing
    /// `scores_batched`/`softmax_batched`/`apply_batched` at `head_dim <= 128`,
    /// when the caller has it registered AND `Op::PagedAttentionFused`
    /// selects it for the caller's own head_dim ([`gqa_chunk_fused`]).
    pub fused_prefill: Option<usize>,
    /// `paged_flash_prefill_hd256.wgsl` - the same fused dispatch at
    /// `head_dim=256` (M2.6). `None` for a caller with no fused kernel for its
    /// own head_dim (e.g. `deepseek2`) - [`gqa_chunk_step`] then always takes
    /// the triad.
    pub fused_prefill_hd256: Option<usize>,
}

/// The fused prefill kernel [`gqa_chunk_step`] dispatches for `head_dim` on
/// `g`, or `None` when it takes the materialised triad: the caller must have
/// registered a fused kernel for that head_dim, and `Op::PagedAttentionFused`
/// must select it on this device (never on the CPU JIT, which cannot run a
/// barrier-shaped kernel). A caller sizing its own `scores`/`probs` scratch
/// asks this, because only the triad reads them.
pub fn gqa_chunk_fused(g: &Gpu, k: &GqaChunkIds, head_dim: u32) -> Option<usize> {
    let kernel = match head_dim {
        256 => k.fused_prefill_hd256,
        hd if hd <= 128 => k.fused_prefill,
        _ => None,
    }?;
    // `bsz: 0` - prefill's `k = 1` arm never reads `m` (this Op's own doc on
    // `paged_attention_fused` names why decode's arm is the only one
    // batch-dependent).
    paged_attention_fused(g, true, false, head_dim, 0).then_some(kernel)
}

/// [`gpu_core::provider::cuda::paged_flash_prefill_step`] where a native
/// backend exists at all; `None` (the portable kernel) on wasm.
#[cfg(not(target_arch = "wasm32"))]
pub fn native_paged_flash_prefill(g: &Gpu, head_dim: u32, bufs: &[&DeviceBuffer; 6], params: &[u32], blocks: u32) -> Option<Step> {
    gpu_core::provider::cuda::paged_flash_prefill_step(g, head_dim, bufs, params, blocks)
}

#[cfg(target_arch = "wasm32")]
pub fn native_paged_flash_prefill(_g: &Gpu, _head_dim: u32, _bufs: &[&DeviceBuffer; 6], _params: &[u32], _blocks: u32) -> Option<Step> {
    None
}

/// [`gpu_core::provider::cuda::add_rmsnorm_fwd_step`] (`sum = a + b; out = rmsnorm(sum) * w` as one launch) where a
/// native backend exists at all; `None` (an `add2` and a norm) on wasm.
#[cfg(not(target_arch = "wasm32"))]
pub fn native_add_rmsnorm(g: &Gpu, bufs: &[&DeviceBuffer; 5], d: u32, rows: u32, eps: f32) -> Option<Step> {
    gpu_core::provider::cuda::add_rmsnorm_fwd_step(g, bufs, d, rows, eps)
}

#[cfg(target_arch = "wasm32")]
pub fn native_add_rmsnorm(_g: &Gpu, _bufs: &[&DeviceBuffer; 5], _d: u32, _rows: u32, _eps: f32) -> Option<Step> {
    None
}

/// [`native_add_rmsnorm`] writing the normalised rows (`bufs[4]`) as the packed bf16 operand of the tensor-core product
/// that reads them; `None` where no native backend runs it.
#[cfg(not(target_arch = "wasm32"))]
pub fn native_add_rmsnorm_bf16(g: &Gpu, bufs: &[&DeviceBuffer; 5], d: u32, rows: u32, eps: f32) -> Option<Step> {
    gpu_core::provider::cuda::add_rmsnorm_fwd_bf16_step(g, bufs, d, rows, eps)
}

#[cfg(target_arch = "wasm32")]
pub fn native_add_rmsnorm_bf16(_g: &Gpu, _bufs: &[&DeviceBuffer; 5], _d: u32, _rows: u32, _eps: f32) -> Option<Step> {
    None
}

/// [`gpu_core::provider::cuda::paged_decode_batched_step`] where a native backend exists at all; `None` (the
/// portable triad) on wasm.
#[cfg(not(target_arch = "wasm32"))]
pub fn native_paged_decode_batched(g: &Gpu, int8: bool, bufs: &[&DeviceBuffer], params: &[u32]) -> Option<Step> {
    gpu_core::provider::cuda::paged_decode_batched_step(g, int8, bufs, params)
}

#[cfg(target_arch = "wasm32")]
pub fn native_paged_decode_batched(_g: &Gpu, _int8: bool, _bufs: &[&DeviceBuffer], _params: &[u32]) -> Option<Step> {
    None
}

/// [`gpu_core::provider::cuda::paged_flash_prefill_bf16_step`], the bf16-KV form.
#[cfg(not(target_arch = "wasm32"))]
pub fn native_paged_flash_prefill_bf16(g: &Gpu, head_dim: u32, bufs: &[&DeviceBuffer; 6], params: &[u32], blocks: u32) -> Option<Step> {
    gpu_core::provider::cuda::paged_flash_prefill_bf16_step(g, head_dim, bufs, params, blocks)
}

#[cfg(target_arch = "wasm32")]
pub fn native_paged_flash_prefill_bf16(_g: &Gpu, _head_dim: u32, _bufs: &[&DeviceBuffer; 6], _params: &[u32], _blocks: u32) -> Option<Step> {
    None
}

/// [`gpu_core::provider::cuda::paged_flash_prefill_kv8_step`], the int8-KV form.
#[cfg(not(target_arch = "wasm32"))]
pub fn native_paged_flash_prefill_kv8(g: &Gpu, head_dim: u32, bufs: &[&DeviceBuffer; 8], params: &[u32], blocks: u32) -> Option<Step> {
    gpu_core::provider::cuda::paged_flash_prefill_kv8_step(g, head_dim, bufs, params, blocks)
}

/// [`gpu_core::provider::cuda::paged_flash_prefill_kvfp8_step`], the FP8 E4M3-KV form.
#[cfg(not(target_arch = "wasm32"))]
pub fn native_paged_flash_prefill_kvfp8(g: &Gpu, head_dim: u32, bufs: &[&DeviceBuffer; 8], params: &[u32], blocks: u32) -> Option<Step> {
    gpu_core::provider::cuda::paged_flash_prefill_kvfp8_step(g, head_dim, bufs, params, blocks)
}

/// [`gpu_core::provider::cuda::paged_flash_prefill_wg_steps`], the warpgroup form over an fp32, bf16, int8 or FP8 E4M3 KV
/// cache of ONE sequence (`bufs` the six of an fp32 or bf16 cache, the eight of an 8-bit one), with the round's own scratch.
#[cfg(not(target_arch = "wasm32"))]
pub fn native_paged_flash_prefill_wg(g: &Gpu, head_dim: u32, bufs: &[&DeviceBuffer], params: &[u32], keys: u32, element: crate::kv_tier::KvElement) -> Option<Vec<Step>> {
    use crate::kv_tier::KvElement;
    use gpu_core::provider::cuda::{Scaled8, WgKv};
    let kv = match element {
        KvElement::F32 => WgKv::F32,
        KvElement::Bf16 => WgKv::Bf16,
        KvElement::Int8 => WgKv::Scaled(Scaled8::Int8),
        KvElement::Fp8E4m3 => WgKv::Scaled(Scaled8::Fp8E4m3),
    };
    gpu_core::provider::cuda::paged_flash_prefill_wg_steps(g, head_dim, bufs, params, keys, kv, None)
}

#[cfg(target_arch = "wasm32")]
pub fn native_paged_flash_prefill_wg(_g: &Gpu, _head_dim: u32, _bufs: &[&DeviceBuffer], _params: &[u32], _keys: u32, _element: crate::kv_tier::KvElement) -> Option<Vec<Step>> {
    None
}

#[cfg(target_arch = "wasm32")]
pub fn native_paged_flash_prefill_kvfp8(_g: &Gpu, _head_dim: u32, _bufs: &[&DeviceBuffer; 8], _params: &[u32], _blocks: u32) -> Option<Step> {
    None
}

#[cfg(target_arch = "wasm32")]
pub fn native_paged_flash_prefill_kv8(_g: &Gpu, _head_dim: u32, _bufs: &[&DeviceBuffer; 8], _params: &[u32], _blocks: u32) -> Option<Step> {
    None
}

/// One CHUNK of a prefill's GQA attention: append `n` already-QK-normed +
/// RoPE'd `k`/`v` rows into the persistent per-layer cache at rows
/// `start..start+n`, then attend all `n` new queries against cache rows
/// `0..=start+i` - causal WITHIN the chunk and fully attentive to everything
/// the earlier rounds already cached.
///
/// The `n = 1`, `start = pos` case is exactly [`gqa_decode_step`]; this is
/// that primitive generalised to many query rows so a prompt costs one
/// dispatch triad per layer per CHUNK instead of one per layer per TOKEN.
/// Causality is carried by `seq_lens` (one live-key count per query row)
/// rather than by a `j <= i` index comparison, since a chunk's query row `i`
/// sits at absolute position `start+i`, not `i`.
///
/// Buffer contracts:
/// * `q` is `[n, n_heads*head_dim]`, `k_new`/`v_new` are
///   `[n, n_kv_heads*head_dim]` - the chunk's own dense rows.
/// * `kcache`/`vcache` are either the FLAT `[cap, n_kv_heads*head_dim]`
///   per-layer cache [`gqa_decode_step`] takes, or one sequence's window of a
///   shared `[num_blocks*cap, n_kv_heads*head_dim]` pool. The two batched
///   attention kernels are block-table-indexed (they were written for a paged
///   pool), so their slot arithmetic is `(block_ids[i]*cap + j)*kv_stride`:
///   `block_ids` must be `[n]` u32 all holding this sequence's own physical
///   block (ZEROS for a flat dedicated cache, which is the `num_blocks = 1`
///   case of a pool), and `base_row` must be `block_id*cap` to match - it is
///   where the bulk K/V fill writes, and the one coordinate the two attention
///   kernels derive themselves rather than being told.
/// * `base_row` is a POOL row, `start` a position WITHIN the sequence: the
///   chunk's rows are filled at pool rows `base_row+start .. +n` and attend
///   sequence positions `0..=start+i`. They coincide (both `start`) only for a
///   flat dedicated cache.
/// * `seq_lens` must be `[n]` u32 with `seq_lens[i] == start+i+1`, and
///   `t_max == start+n` must be `<= cap`.
/// * `scores`/`probs` are `[n, n_heads, t_max]`-strided scratch. This is the
///   one cost a chunk pays that a decode step does not: the materialised
///   score slab grows with BOTH the chunk length and the context so far.
///   Callers bound it by bounding the chunk length.
/// * `ctx` is `[n, n_heads*head_dim]`, this chunk's attention output.
///
/// `block_ids`/`seq_lens` are caller-owned because one chunk's pair is shared
/// unchanged by every GQA layer in that chunk - building them per layer would
/// be `n_full` identical host writes per round.
pub fn gqa_chunk_step(
    g: &Gpu,
    k: &GqaChunkIds,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    base_row: u32,
    start: u32,
    n: u32,
    cap: u32,
    q: &DeviceBuffer,
    k_new: &DeviceBuffer,
    v_new: &DeviceBuffer,
    kcache: &DeviceBuffer,
    vcache: &DeviceBuffer,
    block_ids: &DeviceBuffer,
    seq_lens: &DeviceBuffer,
    scores: &DeviceBuffer,
    probs: &DeviceBuffer,
    ctx: &DeviceBuffer,
) -> Vec<Step> {
    let group = n_heads / n_kv_heads;
    let hkv = n_kv_heads * head_dim;
    let t_max = start + n;
    assert!(t_max <= cap, "gqa_chunk_step: chunk end {t_max} exceeds the cache capacity {cap}");
    assert!(base_row.is_multiple_of(cap), "gqa_chunk_step: base_row {base_row} is not a whole number of {cap}-row blocks, so no block_ids value can address it");
    let scale = 1.0 / (head_dim as f32).sqrt();
    // `max_bt = 1`: one physical block backs the whole sequence (see this
    // function's own doc), so a row's block table is a single entry, holding
    // `base_row / cap` for every row.
    let mut steps = vec![
        kv_cache_fill_at(g, k.splice, k_new, kcache, base_row + start, n, n_kv_heads, head_dim),
        kv_cache_fill_at(g, k.splice, v_new, vcache, base_row + start, n, n_kv_heads, head_dim),
    ];
    // One dispatch (no `scores`/`probs` at all) in place of the triad below,
    // wherever [`gqa_chunk_fused`] finds a fused kernel for this head_dim on
    // this device. Same `block_ids`/`cap`-as-`bs`/`max_bt=1`
    // degenerate-one-block convention the triad uses below - both fused
    // kernels are built on the same paged-attention contract those kernels
    // are, not a different addressing scheme.
    if let Some(fused) = gqa_chunk_fused(g, k, head_dim) {
        let params = [n, n_heads, n_kv_heads, head_dim, group, cap, 1];
        let blocks = n_heads * n.div_ceil(64);
        // A device with fp16 tensor cores runs the same fused dispatch on them
        // (`gpu_core::provider::cuda::paged_flash_prefill_step`: identical
        // buffers, uniform and launch geometry); anything else - and any
        // decline - keeps the portable kernel registered above.
        let portable = || g.dispatch(fused, &[q, kcache, vcache, block_ids, seq_lens, ctx], &params, gpu_core::Dispatch::Workgroups(blocks));
        let native = native_paged_flash_prefill(g, head_dim, &[q, kcache, vcache, block_ids, seq_lens, ctx], &params, blocks);
        // The native launch is priced as the portable dispatch at the same uniform, built and never submitted.
        steps.push(match native {
            Some(native) => g.priced_as_chain(native, &[portable()]),
            None => portable(),
        });
        return steps;
    }
    steps.push(g.step(k.scores_batched, &[q, kcache, block_ids, seq_lens, scores], &[n, n_heads, group, head_dim, cap, hkv, t_max, 1, f(scale)], n * n_heads * t_max));
    steps.push(g.step(k.softmax_batched, &[scores, seq_lens, probs], &[n, n_heads, t_max], n * n_heads));
    steps.push(g.step(k.apply_batched, &[probs, vcache, block_ids, seq_lens, ctx], &[n, n_heads, group, head_dim, cap, hkv, t_max, 1], n * n_heads * head_dim));
    steps
}

/// Where a chunk's rows live in the paged pool: each row's physical block and
/// its offset inside it (the append address), and each row's block table (the
/// attention's view of the sequence, `[n, max_bt]`).
pub struct ChunkPaging<'a> {
    /// Rows per physical block.
    pub block_size: u32,
    /// Entries of a row's block table: the sequence's capacity is
    /// `block_size * max_bt`.
    pub max_bt: u32,
    /// `[n]` u32: the physical block row `i`'s K/V is appended to.
    pub blocks: &'a DeviceBuffer,
    /// `[n]` u32: row `i`'s offset inside that block (`(start + i) % block_size`).
    pub offsets: &'a DeviceBuffer,
    /// `[n, max_bt]` u32: the sequence's physical blocks in logical order (every
    /// row of a 64-row query tile reads the first row's table).
    pub tables: &'a DeviceBuffer,
}

/// [`gqa_chunk_step`] over a [`KvLayer`] in any `KvTier`, for a sequence whose
/// K/V may span several physical blocks: the chunk's `n` K/V rows are appended
/// through the tier's own append kernel at `paging`'s `(blocks[i], offsets[i])`,
/// and the queries then attend rows `0..=start+i` through the block tables - by
/// the fused `head_dim = 256` prefill kernel where [`paged_attention_fused`]
/// selects it on this device, by the native tensor-core kernel at `head_dim = 128`,
/// and through the scores/softmax/apply triad (the `[n, n_heads, start+n]` score
/// slab [`gqa_chunk_step`] documents, allocated here) otherwise. `softmax` is the
/// caller's `decode_softmax_batched` pipeline.
#[allow(clippy::too_many_arguments)]
pub fn gqa_chunk_step_kv_paged(
    g: &Gpu,
    kv: &KvKernels,
    softmax: usize,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    start: u32,
    n: u32,
    q: &DeviceBuffer,
    k_new: &DeviceBuffer,
    v_new: &DeviceBuffer,
    layer: &KvLayer,
    paging: &ChunkPaging<'_>,
    seq_lens: &DeviceBuffer,
    ctx: &DeviceBuffer,
) -> Vec<Step> {
    let ChunkPaging { block_size, max_bt, blocks, offsets, tables } = *paging;
    let mut steps = kv_append_rows(g, kv, n_kv_heads, head_dim, block_size, n, k_new, v_new, layer, blocks, offsets);
    steps.extend(gqa_chunk_attend_steps_kv_paged(g, kv, softmax, n_heads, n_kv_heads, head_dim, start, n, q, layer, block_size, max_bt, tables, seq_lens, ctx));
    steps
}

/// The K/V appends of `n` rows to `layer`: row `i` lands at `offsets[i]` of block `blocks[i]`. The rows may belong to
/// any mix of sequences (a decode row, a prompt chunk's consecutive tokens), so a round appends all of its rows with
/// one pair of launches.
#[allow(clippy::too_many_arguments)]
pub fn kv_append_rows(
    g: &Gpu,
    kv: &KvKernels,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    n: u32,
    k_new: &DeviceBuffer,
    v_new: &DeviceBuffer,
    layer: &KvLayer,
    blocks: &DeviceBuffer,
    offsets: &DeviceBuffer,
) -> Vec<Step> {
    let append = KvAppend { batch: n, kv_stride: n_kv_heads * head_dim, block_size, head_dim };
    vec![kv.append(g, &layer.k, k_new, blocks, offsets, append), kv.append(g, &layer.v, v_new, blocks, offsets, append)]
}

/// [`gqa_chunk_step_kv_paged`]'s attention over keys already appended: `n` query rows of ONE sequence starting at
/// absolute position `start`, reading `layer` through `tables` (`[n, max_bt]`) and `seq_lens`.
#[allow(clippy::too_many_arguments)]
pub fn gqa_chunk_attend_steps_kv_paged(
    g: &Gpu,
    kv: &KvKernels,
    softmax: usize,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    start: u32,
    n: u32,
    q: &DeviceBuffer,
    layer: &KvLayer,
    block_size: u32,
    max_bt: u32,
    tables: &DeviceBuffer,
    seq_lens: &DeviceBuffer,
    ctx: &DeviceBuffer,
) -> Vec<Step> {
    let t_max = start + n;
    assert!(t_max <= block_size * max_bt, "gqa_chunk_attend_steps_kv_paged: chunk end {t_max} exceeds the cache capacity {}", block_size * max_bt);
    let kv_stride = n_kv_heads * head_dim;
    if head_dim == 256 && paged_attention_fused(g, true, false, head_dim, 0) {
        return kv.flash_prefill_hd256(g, q, &layer.k, &layer.v, tables, seq_lens, ctx, PrefillShape { n, n_heads, n_kv_heads, head_dim, block_size, max_bt, keys: t_max });
    }
    let shape = PagedDecodeShape { batch: n, n_heads, group: n_heads / n_kv_heads, head_dim, block_size, kv_stride, cap: t_max, max_bt, scale: 1.0 / (head_dim as f32).sqrt() };
    // Head width 128 has no portable fused kernel, but the native tensor-core one covers it on every tier that has one;
    // it is priced as the triad below.
    if head_dim == 128 {
        let prefill = PrefillShape { n, n_heads, n_kv_heads, head_dim, block_size, max_bt, keys: t_max };
        if let Some(mut native) = kv.native_flash_prefill(g, q, &layer.k, &layer.v, tables, seq_lens, ctx, prefill) {
            if let Some(work) = kv.triad_work(g, softmax, shape) {
                gpu_core::cost::price_lowered(&mut native, work);
            }
            return native;
        }
    }
    let scores = g.storage(n as u64 * n_heads as u64 * t_max as u64);
    let probs = g.storage(n as u64 * n_heads as u64 * t_max as u64);
    vec![
        kv.scores(g, q, &layer.k, tables, seq_lens, &scores, shape),
        g.step(softmax, &[&scores, seq_lens, &probs], &[n, n_heads, t_max], n * n_heads),
        kv.apply(g, &probs, &layer.v, tables, seq_lens, ctx, shape),
    ]
}

// ---- the full GQA attention SUBLAYER (norm -> QKV -> QK-norm -> RoPE ->
// attend -> out-proj -> residual), hoisted from qwen3omnimoe::thinker/qwen3omnimoe::talker ---
//
// The two omni decoders carried byte-identical copies of this whole sequence
// (batched AND decode-step variants), and the copy already cost a real
// regression: the Thinker copy got the accumulated-single-submit MoE fix
// while the Talker copy kept submitting per expert. Per the hoist-and-migrate
// policy, the sublayer lives here ONCE; a model that wants it supplies its
// kernel indices via [`GqaAttnIds`] and its dims via [`GqaAttnDims`].

/// Kernel indices for [`gqa_attn_sublayer_fwd`]/[`gqa_attn_sublayer_decode_step`],
/// resolved by the calling model against its own registered pipeline list.
#[derive(Clone, Copy)]
pub struct GqaAttnIds {
    /// The shared forward ids (`rmsnorm`, `gqa_scores`/`attn_softmax`/
    /// `gqa_apply`); backward slots are never dispatched by the sublayer.
    pub kernels: KernelIds,
    /// Naive matmul (`matmul.wgsl`'s `{x,w,out}`/`{m,k,n}` contract).
    pub matmul: usize,
    pub add2: usize,
    /// Table-driven M-RoPE (`rope2d.wgsl`) - see `rope2d_fwd`.
    pub rope2d: usize,
    /// `kv_append` for [`kv_cache_fill`] (prefill) and [`GqaDecodeIds`] (decode).
    pub kv_append: usize,
    /// The decode-step ids ([`gqa_decode_step`]).
    pub decode: GqaDecodeIds,
    /// `flash_attn_causal_gqa.wgsl`'s pipeline index, when a caller has
    /// registered it - `None` (every caller before this field existed)
    /// keeps [`gqa_attn_sublayer_fwd`] on the original `gqa_fwd` path
    /// (materialized `[H,T,T]` scores/probs), byte-for-byte unchanged.
    /// `Some` switches to the O(T*head_dim)-memory flash-attention kernel
    /// instead - see that kernel's doc for the real
    /// `ERROR_OUT_OF_DEVICE_MEMORY` (a real agent's long system prompt +
    /// tool schemas, thousands of tokens) this closes.
    pub flash_causal_gqa: Option<usize>,
}

/// The attention sublayer's shape parameters.
#[derive(Clone, Copy)]
pub struct GqaAttnDims {
    pub hidden: u32,
    pub head_dim: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    /// Qwen3-style per-head RMSNorm on Q/K after the projections.
    pub use_qk_norm: bool,
    /// Epsilon of the pre-attention and QK RMSNorms (`rms_norm_eps`).
    pub rms_eps: f32,
}

/// The sublayer's weights: pre-attention RMSNorm, QKV/out projections, and
/// (when `use_qk_norm`) the per-head Q/K norm weights.
pub struct GqaAttnWeights<'a> {
    pub ln1: &'a DeviceBuffer,
    pub wq: &'a DeviceBuffer,
    pub wk: &'a DeviceBuffer,
    pub wv: &'a DeviceBuffer,
    pub wo: &'a DeviceBuffer,
    pub q_norm: &'a DeviceBuffer,
    pub k_norm: &'a DeviceBuffer,
}

/// Shared head of both sublayer variants: RMSNorm -> QKV projections ->
/// optional per-head QK-norm -> RoPE, submitted as one batch. Returns the
/// post-RoPE `(q, k, v)` buffers (`[n, n_heads*head_dim]` /
/// `[n, n_kv_heads*head_dim]`).
fn gqa_attn_qkv(g: &Gpu, ids: &GqaAttnIds, dims: &GqaAttnDims, w: &GqaAttnWeights, x: &DeviceBuffer, cos: &DeviceBuffer, sin: &DeviceBuffer, n: u32) -> (DeviceBuffer, DeviceBuffer, DeviceBuffer) {
    let (d, hd, nh, nkv) = (dims.hidden, dims.head_dim, dims.n_heads, dims.n_kv_heads);
    let (hq, hkv) = (nh * hd, nkv * hd);

    let xn1 = g.storage((n * d) as u64);
    let mut steps = vec![rmsnorm_fwd(g, &ids.kernels, x, w.ln1, &xn1, d, n, dims.rms_eps)];

    let q_pre = g.storage((n * hq) as u64);
    let k_pre = g.storage((n * hkv) as u64);
    let v = g.storage((n * hkv) as u64);
    steps.push(g.step(ids.matmul, &[&xn1, w.wq, &q_pre], &[n, d, hq], n * hq));
    steps.push(g.step(ids.matmul, &[&xn1, w.wk, &k_pre], &[n, d, hkv], n * hkv));
    steps.push(g.step(ids.matmul, &[&xn1, w.wv, &v], &[n, d, hkv], n * hkv));

    let (q, k) = if dims.use_qk_norm {
        let q = g.storage((n * hq) as u64);
        let k = g.storage((n * hkv) as u64);
        steps.push(rmsnorm_fwd(g, &ids.kernels, &q_pre, w.q_norm, &q, hd, n * nh, dims.rms_eps));
        steps.push(rmsnorm_fwd(g, &ids.kernels, &k_pre, w.k_norm, &k, hd, n * nkv, dims.rms_eps));
        (q, k)
    } else {
        (q_pre, k_pre)
    };
    steps.push(rope2d_fwd(g, ids.rope2d, &q, cos, sin, n, nh, hd, hq));
    steps.push(rope2d_fwd(g, ids.rope2d, &k, cos, sin, n, nkv, hd, hkv));
    g.submit(&[], &steps);
    (q, k, v)
}

/// Shared tail of both sublayer variants: output projection + residual add.
/// Returns `xmid = x + ctx @ wo` (`[n, d]`).
fn gqa_attn_out(g: &Gpu, ids: &GqaAttnIds, dims: &GqaAttnDims, w: &GqaAttnWeights, x: &DeviceBuffer, ctx: &DeviceBuffer, n: u32) -> DeviceBuffer {
    let (d, hq) = (dims.hidden, dims.n_heads * dims.head_dim);
    let proj = g.storage((n * d) as u64);
    let xmid = g.storage((n * d) as u64);
    g.submit(&[], &[g.step(ids.matmul, &[ctx, w.wo, &proj], &[n, hq, d], n * d)]);
    g.submit(&[], &[g.step(ids.add2, &[x, &proj, &xmid], &[n * d], n * d)]);
    xmid
}

/// The full batched GQA attention sublayer: `x [n, d] -> xmid [n, d]`
/// (post-attention residual, ready for the caller's FFN/MoE sublayer).
/// `cos`/`sin` are the `[n, head_dim/2]` RoPE tables. `kv_cache`, when
/// `Some((kcache, vcache))`, bulk-fills the persistent per-layer cache with
/// the `n` post-RoPE key/value rows ([`kv_cache_fill`]) - purely additive,
/// `xmid` is identical either way.
#[allow(clippy::too_many_arguments)]
pub fn gqa_attn_sublayer_fwd(g: &Gpu, ids: &GqaAttnIds, dims: &GqaAttnDims, w: &GqaAttnWeights, x: &DeviceBuffer, cos: &DeviceBuffer, sin: &DeviceBuffer, n: u32, kv_cache: Option<(&DeviceBuffer, &DeviceBuffer)>) -> DeviceBuffer {
    let (hd, nh, nkv) = (dims.head_dim, dims.n_heads, dims.n_kv_heads);
    let (q, k, v) = gqa_attn_qkv(g, ids, dims, w, x, cos, sin, n);

    if let Some((kcache, vcache)) = kv_cache {
        g.submit(&[], &[kv_cache_fill(g, ids.kv_append, &k, kcache, n, nkv, hd), kv_cache_fill(g, ids.kv_append, &v, vcache, n, nkv, hd)]);
    }

    let ga = Gqa { b: 1, t: n, n_heads: nh, n_kv_heads: nkv, head_dim: hd };
    let ctx = g.storage((n * nh * hd) as u64);
    match ids.flash_causal_gqa {
        // Same gate every other `flash_bidir_fwd` caller in this codebase uses
        // (flux1/flux2/lfm/unet): shared memory + `workgroupBarrier` need real
        // workgroup cooperation, which the CPU JIT backend (and any other
        // backend that reports it) does not have -- dispatching there panics
        // instead of computing a wrong answer, so this falls back to the
        // materialized path rather than assuming every registered kernel id
        // is safe to run on every device. The kernel is also lane-split at a
        // fixed `@workgroup_size(256)` (see its own doc), so a device capped
        // below that - `flash_bidir_variant`'s own check for its split kernel -
        // falls back the same way rather than dispatching a workgroup size
        // the device cannot run.
        Some(flash) if g.caps().workgroup_reductions && g.caps().max_workgroup_size >= 256 => {
            let lse = g.storage((nh * n) as u64);
            g.submit(&[], &[flash_gqa_causal_fwd_portable(g, flash, &ga, &q, &k, &v, &ctx, &lse)])
        }
        _ => {
            let scores = g.storage((nh * n * n) as u64);
            let probs = g.storage((nh * n * n) as u64);
            g.submit(&[], &gqa_fwd(g, &ids.kernels, &ga, &q, &k, &v, &scores, &probs, &ctx));
        }
    }

    gqa_attn_out(g, ids, dims, w, x, &ctx, n)
}

/// One fused causal GQA flash-attention dispatch: [`gqa_fwd`]'s
/// scores -> softmax -> apply chain, FUSED into one tiled online-softmax
/// kernel (`crates/kernels/wgsl/flash_attn_causal_gqa.wgsl`) so the dense
/// `[H,T,T]` scores/probs slabs are never materialized - peak attention
/// memory is O(T*head_dim) instead of O(T*T). Same separate-q/k/v-buffer,
/// GQA-head-group layout `gqa_fwd` uses (unlike [`flash_bidir_fwd`]'s fused-
/// qkv, non-causal, plain-MHA shape) so it drops into
/// [`gqa_attn_sublayer_fwd`] with no upstream layout change.
///
/// Lane-split across `head_dim` (`flash_attn_bidir_split`'s own fix for the
/// same real Pascal register-spill bug, worth well over an order of magnitude
/// at head_dim=128 - see that kernel's header and this one's own doc for the
/// account of the register-per-thread design that was tried first and measured
/// unusably slow). Each row is split across 4 lanes (8 above `head_dim` 128),
/// so the workgroup's real thread count is `256` and it owns
/// [`flash_gqa_rows_per_workgroup`] query rows (64, or 32 for the wide heads).
///
/// `Gqa::params()`'s field order (`[b, n_heads, n_kv_heads, t, head_dim,
/// group]`) already matches the kernel's own `Params` struct exactly - same
/// contract `gqa_fwd`/`gqa_scores.wgsl`/`gqa_apply.wgsl` share.
///
/// `lse` (`[b, n_heads, t]`) receives each row's log-sum-exp of the scaled
/// scores - all [`flash_gqa_causal_bwd`] needs to rebuild the softmax.
#[allow(clippy::too_many_arguments)]
pub fn flash_gqa_causal_fwd(g: &Gpu, ids: &FlashGqaIds, a: &Gqa, q: &DeviceBuffer, k: &DeviceBuffer, v: &DeviceBuffer, ctx: &DeviceBuffer, lse: &DeviceBuffer) -> Step {
    // fp16 tensor cores where the device has them and the caller did not pin the fp32 tier (same buffers and
    // uniform as the portable kernel); `native_flash_gqa_fwd` answers `None` on any decline.
    if ids.native {
        assert!(a.head_dim <= FLASH_GQA_MAX_HEAD_DIM, "flash attention holds head_dim <= {FLASH_GQA_MAX_HEAD_DIM}, got {}", a.head_dim);
        if let Some(step) = native_flash_gqa_fwd(g, &[q, k, v, ctx, lse], &a.params()) {
            return step;
        }
    }
    flash_gqa_causal_fwd_portable(g, ids.fwd, a, q, k, v, ctx, lse)
}

/// [`flash_gqa_causal_fwd`] on the portable kernel `kernel` only: the exact fp32 forward.
#[allow(clippy::too_many_arguments)]
pub fn flash_gqa_causal_fwd_portable(g: &Gpu, kernel: usize, a: &Gqa, q: &DeviceBuffer, k: &DeviceBuffer, v: &DeviceBuffer, ctx: &DeviceBuffer, lse: &DeviceBuffer) -> Step {
    g.dispatch(kernel, &[q, k, v, ctx, lse], &a.params(), gpu_core::Dispatch::Workgroups(flash_gqa_workgroups(a, a.n_heads)))
}

/// [`gpu_core::provider::cuda::flash_causal_gqa_fwd_step`] where a native backend exists at all; `None` (the
/// portable kernel) on wasm.
#[cfg(not(target_arch = "wasm32"))]
fn native_flash_gqa_fwd(g: &Gpu, bufs: &[&DeviceBuffer; 5], params: &[u32]) -> Option<Step> {
    gpu_core::provider::cuda::flash_causal_gqa_fwd_step(g, bufs, params)
}

#[cfg(target_arch = "wasm32")]
fn native_flash_gqa_fwd(_g: &Gpu, _bufs: &[&DeviceBuffer; 5], _params: &[u32]) -> Option<Step> {
    None
}

/// Largest `head_dim` the flash trio's tiles hold: `CH = 32` channels per lane
/// times at most 8 lanes (see `flash_attn_causal_gqa.wgsl`).
pub const FLASH_GQA_MAX_HEAD_DIM: u32 = 256;

/// Query (or, in `bwd_dkv`, key) rows one workgroup of the flash trio covers
/// for a `head_dim`-wide head: the 256-thread workgroup is split into rows of
/// 4 lanes up to `head_dim` 128 and rows of 8 lanes above it, mirroring the
/// kernels' own `lanes = select(4, 8, hd > 128)`.
pub fn flash_gqa_rows_per_workgroup(head_dim: u32) -> u32 {
    if head_dim > 128 {
        32
    } else {
        64
    }
}

/// Workgroups of one flash-trio dispatch: `b * heads * ceil(t / rows)`, where
/// `heads` is the query heads for the forward and `bwd_dq`, and the kv heads
/// for `bwd_dkv`. The kernels address `(b * t + row) * heads * head_dim` in
/// u32, so a shape whose widest buffer would not index is refused here with
/// the numbers rather than wrapping silently on the device.
fn flash_gqa_workgroups(a: &Gqa, heads: u32) -> u32 {
    assert!(a.head_dim <= FLASH_GQA_MAX_HEAD_DIM, "flash attention holds head_dim <= {FLASH_GQA_MAX_HEAD_DIM}, got {}", a.head_dim);
    let widest = u64::from(a.b) * u64::from(a.t) * u64::from(a.n_heads) * u64::from(a.head_dim);
    assert!(widest <= u64::from(u32::MAX), "flash attention index overflow: b {} * t {} * heads {} * head_dim {} = {widest} elements exceeds u32", a.b, a.t, a.n_heads, a.head_dim);
    let wg = u64::from(a.b) * u64::from(heads) * u64::from(a.t.div_ceil(flash_gqa_rows_per_workgroup(a.head_dim)));
    u32::try_from(wg).unwrap_or_else(|_| panic!("flash attention needs {wg} workgroups, over u32"))
}

/// Pipeline indices of the causal GQA flash-attention training trio: the
/// forward that also writes the row log-sum-exp, and its two backward halves.
#[derive(Clone, Copy, Debug)]
pub struct FlashGqaIds {
    pub fwd: usize,
    pub bwd_dq: usize,
    pub bwd_dkv: usize,
    /// Offer the native fp16 tensor-core kernels (on a device that has them) before these portable ones. `false`
    /// pins the portable fp32 kernels: what gradient checks and parity gates are stated against.
    pub native: bool,
}

impl FlashGqaIds {
    /// Workgroup memory the larger backward kernel declares
    /// (`flash_attn_causal_gqa_bwd_dkv.wgsl`: two `[8,256]` tiles and two
    /// `[8,256]` partial buffers, plus its 8-row `lse_sh` and `d_sh`; the dq
    /// kernel has the four arrays only). A device with exactly 32 KiB cannot
    /// build the dkv kernel, so the gate must ask for the extra 64 bytes.
    pub const BWD_WORKGROUP_BYTES: u32 = 32 * 1024 + 2 * 8 * 4;

    /// Shortest sequence the training mixers hand to the trio by default. Below
    /// it the `[H,T,T]` slab is a few MiB and the materialised chain's
    /// dispatches are cheaper than the trio's tile setup; the chain also stays
    /// the reference oracle the trio is tested against.
    pub const MIN_TRAIN_T: u32 = 256;

    /// Whether `g` can run the trio for a `head_dim`-wide head: all three are
    /// shared-memory, barrier-cooperative kernels at a fixed 256-thread
    /// workgroup with head_dim tiles of up to 256. A device that cannot is
    /// served by the materialised [`gqa_fwd`]/[`gqa_bwd`] chain - same math,
    /// `[H,T,T]` memory - rather than dispatched a kernel it cannot execute.
    pub fn supported(g: &Gpu, head_dim: u32) -> bool {
        let caps = g.caps();
        caps.workgroup_reductions && caps.max_workgroup_size >= 256 && caps.workgroup_mem_bytes >= Self::BWD_WORKGROUP_BYTES && head_dim <= FLASH_GQA_MAX_HEAD_DIM
    }

    /// `Some(self)` when a training pass over `t` tokens of `head_dim`-wide
    /// heads should run the trio: the device supports it and `t` is at least
    /// [`Self::MIN_TRAIN_T`]. `None` selects the materialised chain.
    pub fn for_training(self, g: &Gpu, head_dim: u32, t: u32) -> Option<Self> {
        (Self::supported(g, head_dim) && t >= Self::MIN_TRAIN_T).then_some(self)
    }
}

/// The flash trio specialised for BIDIRECTIONAL attention (`CAUSAL = 0`: no mask, every query sees every key), for
/// a transformer that attends over a joint token set (a diffusion transformer, an encoder). Register the three
/// returned `(name, source)` pairs under their own names and build a [`FlashGqaIds`] from the pipelines they
/// become with `native: false` (the native tensor-core kernels are causal-only); [`flash_gqa_causal_fwd`] and
/// [`flash_gqa_causal_bwd`] then run them unchanged. `unit_scale` uses attention scale 1 instead of
/// `1/sqrt(head_dim)`, for a model that folded that factor into its query/key norm weight. Memory is
/// `O(T * head_dim)` per head, never the `[T, T]` scores and probabilities.
pub fn flash_bidir_kernels(unit_scale: bool) -> [(&'static str, &'static str); 3] {
    let params = [("CAUSAL", 0), ("UNIT_SCALE", u32::from(unit_scale))];
    let specialise = |base: &'static str, src: &'static str| kernels::template::interned(base, src, &params).expect("the flash kernels declare CAUSAL and UNIT_SCALE");
    [
        specialise("flash_attn_causal_gqa", kernels::FLASH_ATTN_CAUSAL_GQA),
        specialise("flash_attn_causal_gqa_bwd_dq", kernels::FLASH_ATTN_CAUSAL_GQA_BWD_DQ),
        specialise("flash_attn_causal_gqa_bwd_dkv", kernels::FLASH_ATTN_CAUSAL_GQA_BWD_DKV),
    ]
}

/// Backward of [`flash_gqa_causal_fwd`]: `d_q`, `d_k`, `d_v` from the context
/// gradient, the forward's `q`/`k`/`v`/`ctx` and its `lse` - never the
/// `[H,T,T]` probabilities [`gqa_bwd`] reads. `dsum` (`[b, n_heads, t]`) is
/// scratch the first kernel fills with `D_i = dO_i·O_i` for the second. All
/// three outputs are overwritten.
#[allow(clippy::too_many_arguments)]
pub fn flash_gqa_causal_bwd(
    g: &Gpu,
    ids: &FlashGqaIds,
    a: &Gqa,
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    ctx: &DeviceBuffer,
    lse: &DeviceBuffer,
    d_ctx: &DeviceBuffer,
    dsum: &DeviceBuffer,
    d_q: &DeviceBuffer,
    d_k: &DeviceBuffer,
    d_v: &DeviceBuffer,
) -> Vec<Step> {
    if ids.native {
        if let Some(steps) = native_flash_gqa_bwd(g, [q, k, v, ctx, d_ctx, lse, dsum, d_q, d_k, d_v], &a.params()) {
            return steps;
        }
    }
    vec![
        g.dispatch(ids.bwd_dq, &[q, k, v, ctx, d_ctx, lse, d_q, dsum], &a.params(), gpu_core::Dispatch::Workgroups(flash_gqa_workgroups(a, a.n_heads))),
        g.dispatch(ids.bwd_dkv, &[q, k, v, d_ctx, lse, dsum, d_k, d_v], &a.params(), gpu_core::Dispatch::Workgroups(flash_gqa_workgroups(a, a.n_kv_heads))),
    ]
}

/// [`gpu_core::provider::cuda::flash_causal_gqa_bwd_steps`] where a native backend exists at all; `None` (the
/// portable pair) on wasm. `bufs` is `[q, k, v, ctx, d_ctx, lse, dsum, d_q, d_k, d_v]`.
#[cfg(not(target_arch = "wasm32"))]
fn native_flash_gqa_bwd(g: &Gpu, bufs: [&DeviceBuffer; 10], params: &[u32]) -> Option<Vec<Step>> {
    let [q, k, v, o, d_o, lse, dsum, d_q, d_k, d_v] = bufs;
    gpu_core::provider::cuda::flash_causal_gqa_bwd_steps(g, &gpu_core::provider::cuda::FlashBwdBufs { q, k, v, o, d_o, lse, dsum, d_q, d_k, d_v }, params)
}

#[cfg(target_arch = "wasm32")]
fn native_flash_gqa_bwd(_g: &Gpu, _bufs: [&DeviceBuffer; 10], _params: &[u32]) -> Option<Vec<Step>> {
    None
}

/// The single-token incremental-decode twin of [`gqa_attn_sublayer_fwd`]:
/// one new token's row `x [1, d]` -> `xmid [1, d]`, attending against
/// `(kcache, vcache)`'s `pos+1` valid positions via [`gqa_decode_step`].
/// `cos`/`sin` are the 1-row RoPE table for this token's absolute position;
/// `cap` is the cache's allocated capacity.
#[allow(clippy::too_many_arguments)]
pub fn gqa_attn_sublayer_decode_step(g: &Gpu, ids: &GqaAttnIds, dims: &GqaAttnDims, w: &GqaAttnWeights, kv_cache: (&DeviceBuffer, &DeviceBuffer), x: &DeviceBuffer, cos: &DeviceBuffer, sin: &DeviceBuffer, pos: u32, cap: u32) -> DeviceBuffer {
    let (hd, nh, nkv) = (dims.head_dim, dims.n_heads, dims.n_kv_heads);
    let (q, k, v) = gqa_attn_qkv(g, ids, dims, w, x, cos, sin, 1);

    let scores = g.storage((nh * cap) as u64);
    let probs = g.storage((nh * cap) as u64);
    let ctx = g.storage((nh * hd) as u64);
    let (kcache, vcache) = kv_cache;
    g.submit(&[], &gqa_decode_step(g, &ids.decode, nh, nkv, hd, pos, cap, &q, &k, &v, kcache, vcache, &scores, &probs, &ctx));

    gqa_attn_out(g, ids, dims, w, x, &ctx, 1)
}

/// GQA attention backward: produces `d_scores`, `d_v`, `d_q`, `d_k` from the
/// context grad `d_ctx` and the cached `q`/`k`/`v`/`probs`.
pub fn gqa_bwd(
    g: &Gpu,
    k: &KernelIds,
    a: &Gqa,
    q: &DeviceBuffer,
    kbuf: &DeviceBuffer,
    v: &DeviceBuffer,
    probs: &DeviceBuffer,
    d_ctx: &DeviceBuffer,
    d_scores: &DeviceBuffer,
    d_q: &DeviceBuffer,
    d_k: &DeviceBuffer,
    d_v: &DeviceBuffer,
) -> Vec<Step> {
    let p = a.params();
    vec![
        g.step(k.gqa_dscores, &[d_ctx, v, probs, d_scores], &p, a.b * a.n_heads * a.t),
        g.step(k.gqa_dv, &[probs, d_ctx, d_v], &p, a.b * a.n_kv_heads * a.t * a.head_dim),
        g.step(k.gqa_dq, &[d_scores, kbuf, d_q], &p, a.b * a.n_heads * a.t * a.head_dim),
        g.step(k.gqa_dk, &[d_scores, q, d_k], &p, a.b * a.n_kv_heads * a.t * a.head_dim),
    ]
}

/// Bidirectional (encoder self-)attention shape over a fused qkv buffer
/// `[b*t, stride]` whose q/k/v regions each hold `n_heads*head_dim` floats at
/// `q_off`/`k_off`/`v_off`. MHA by construction - GQA projections are widened
/// first with [`kv_expand_fwd`] (group replication), which is what makes these
/// builders serve GQA encoders (LFM2.5) and plain MHA encoders (seq2seq) alike.
#[derive(Clone, Copy)]
pub struct Bidir {
    pub b: u32,
    pub t: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    /// Fused row width (typically `3*d_model`).
    pub stride: u32,
    pub q_off: u32,
    pub k_off: u32,
    pub v_off: u32,
}

/// Kernel-pipeline indices for the bidirectional attention family.
#[derive(Clone, Copy)]
pub struct BidirIds {
    pub scores: usize,
    pub softmax: usize,
    pub apply: usize,
    pub dscores: usize,
    pub dv: usize,
    pub dq: usize,
    pub dk: usize,
}

impl Bidir {
    fn d_model(&self) -> u32 {
        self.n_heads * self.head_dim
    }
}

/// Bidirectional attention forward: `scores = qkᵀ/√hd` (all j), `probs =
/// softmax(scores)`, `ctx = probs·v`. `ctx` is contiguous `[b*t, d_model]`;
/// `scores`/`probs` are `[b*n_heads*t*t]`.
pub fn bidir_fwd(
    g: &Gpu,
    k: &BidirIds,
    a: &Bidir,
    qkv: &DeviceBuffer,
    scores: &DeviceBuffer,
    probs: &DeviceBuffer,
    ctx: &DeviceBuffer,
) -> Vec<Step> {
    let (b, h, t, hd) = (a.b, a.n_heads, a.t, a.head_dim);
    vec![
        g.step(k.scores, &[qkv, scores], &[b, h, t, hd, a.stride, a.q_off, a.k_off], b * h * t * t),
        g.step(k.softmax, &[scores, probs], &[b, h, t], b * h * t),
        g.step(k.apply, &[probs, qkv, ctx], &[b, h, t, hd, a.stride, a.v_off, a.d_model()], b * h * t * hd),
    ]
}

/// Bidirectional attention backward: `d_scores` from the context grad `d_ctx`
/// (softmax jacobian folded in), then `d_q`/`d_k`/`d_v` written into their
/// regions of the fused `d_qkv` (disjoint assigns - no accumulation).
pub fn bidir_bwd(
    g: &Gpu,
    k: &BidirIds,
    a: &Bidir,
    qkv: &DeviceBuffer,
    probs: &DeviceBuffer,
    d_ctx: &DeviceBuffer,
    d_scores: &DeviceBuffer,
    d_qkv: &DeviceBuffer,
) -> Vec<Step> {
    let (b, h, t, hd) = (a.b, a.n_heads, a.t, a.head_dim);
    let pv = [b, h, t, hd, a.stride, a.v_off, a.d_model()];
    let pqk = [b, h, t, hd, a.stride, a.q_off, a.k_off];
    vec![
        g.step(k.dscores, &[d_ctx, qkv, probs, d_scores], &pv, b * h * t),
        g.step(k.dv, &[probs, d_ctx, d_qkv], &pv, b * h * t * hd),
        g.step(k.dq, &[d_scores, qkv, d_qkv], &pqk, b * h * t * hd),
        g.step(k.dk, &[d_scores, qkv, d_qkv], &pqk, b * h * t * hd),
    ]
}

/// Kernel-pipeline indices for the cross-attention trio (two lengths +
/// independent strides/offsets) - the substrate of query-chunked attention.
#[derive(Clone, Copy)]
pub struct CrossIds {
    pub scores: usize,
    pub softmax: usize,
    pub apply: usize,
}

/// The coalesced replacement for the `attn_scores_cross` dispatch: `kv_k_headt`
/// transposes a span's K region into the key-minor `[d_model, kn]` scratch
/// `kt`, and `attn_scores_cross_kt` reads that instead of the fused KV slab.
///
/// `attn_scores_cross` parallelises over the KEY index and reduces over
/// `head_dim`, so consecutive lanes land `kv_stride` floats apart and every
/// lane costs its own memory transaction. Its twin `attn_apply_cross` moves the
/// same bytes with a contiguous thread index and is several times faster on the
/// same device, which is what identifies this as a layout defect rather than a
/// roofline. The transpose is O(kn·d_model) and the sweep it feeds is
/// O(qn·kn·d_model), so it pays for itself as soon as a span has more than a
/// couple of query rows.
///
/// `None` at every call site leaves the fused-KV dispatch byte for byte what it
/// was, which is what lets a model adopt this one at a time against its own
/// parity numbers.
#[derive(Clone, Copy)]
pub struct KeyMinor<'a> {
    /// `kv_k_headt` pipeline index.
    pub transpose: usize,
    /// `attn_scores_cross_kt` pipeline index.
    pub scores: usize,
    /// `[d_model, max_kn]` scratch, `d_model = heads*head_dim`. Sized for the
    /// LONGEST span the caller will pass; it is rewritten per span.
    pub kt: &'a DeviceBuffer,
}

/// One score-slab dispatch, through whichever of the two paths the caller
/// enabled. Same output buffer, same `((h*qn)+i)*kn + j` layout, same values -
/// only where K is read from differs.
///
/// The `kt` path needs [`key_minor_step`] to have run for this span first, and
/// that dispatch must be HOISTED out of any query-chunk loop: K does not vary
/// with the query chunk, and re-transposing per chunk throws away the reuse the
/// transpose exists to buy.
///
/// `q_slice`/`kv_slice` are the binding-level `(offset, len)` in floats, for
/// callers that slice their row window rather than folding it into `q_off`/
/// `k_off`; `(0, 0)` binds whole.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cross_scores_step(
    g: &Gpu,
    k: &CrossIds,
    km: Option<&KeyMinor>,
    a: CrossScoreArgs,
    q: &DeviceBuffer,
    q_slice: (u64, u64),
    kv: &DeviceBuffer,
    kv_slice: (u64, u64),
    scores: &DeviceBuffer,
) -> Step {
    let CrossScoreArgs { heads, head_dim, q_stride, q_off, kv_stride, k_off, qn, kn } = a;
    match km {
        Some(km) => g.step_sliced(
            km.scores,
            &[q, km.kt, scores],
            &[q_slice, (0, 0), (0, 0)],
            &[1, heads, qn, kn, head_dim, q_stride, q_off],
            heads * qn * kn,
        ),
        None => g.step_sliced(
            k.scores,
            &[q, kv, scores],
            &[q_slice, kv_slice, (0, 0)],
            &[1, heads, qn, kn, head_dim, q_stride, kv_stride, q_off, k_off],
            heads * qn * kn,
        ),
    }
}

/// The nine numbers [`cross_scores_step`] needs that are not buffers - grouped
/// so the two layouts' parameter lists stay one argument list rather than two.
#[derive(Clone, Copy)]
pub(crate) struct CrossScoreArgs {
    pub heads: u32,
    pub head_dim: u32,
    pub q_stride: u32,
    pub q_off: u32,
    pub kv_stride: u32,
    pub k_off: u32,
    pub qn: u32,
    pub kn: u32,
}

/// The `kv_k_headt` dispatch that fills [`KeyMinor::kt`] with this span's `kn`
/// key rows. `k_off` is the region offset with the span's first row folded in
/// exactly as the scores kernel's own `k_off` carries it, unless the caller
/// slices `kv` instead (`kv_slice`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn key_minor_step(
    g: &Gpu,
    km: &KeyMinor,
    d_model: u32,
    kv: &DeviceBuffer,
    kv_slice: (u64, u64),
    kv_stride: u32,
    k_off: u32,
    kn: u32,
) -> Step {
    g.step_sliced(km.transpose, &[kv, km.kt], &[kv_slice, (0, 0)], &[kn, d_model, kv_stride, k_off], d_model * kn)
}

/// Span + query-chunked bidirectional self-attention over a fused qkv buffer:
/// for each span `(row0, len)`, queries attend that span's keys/values
/// (non-causal); results land in `ctx` at the same absolute rows. `chunk`
/// bounds the materialized score slab to `[heads, chunk, max_span]` - the
/// mechanism that keeps long-context (8k+) attention inside the per-binding
/// budget. Layout-generic: `stride` is the fused row width, `q/k/v_off` the
/// region offsets, `d_out` the context width (`heads*head_dim`).
///
/// `rel` adds SAM's decomposed relative-position bias
/// (`crate::vit::RelPos` - two hoisted `q·R` dispatches per span, then an
/// in-place fold into each chunk's score slab before the softmax). `None`
/// leaves the dispatch sequence byte-for-byte what it was; there is deliberately
/// no second copy of this loop for the biased case.
///
/// Every dispatch binds `qkv` and `ctx` whole and reaches a span's or chunk's rows through the kernels' word offsets
/// (`q_off`/`k_off`/`v_off` and `attn_apply_cross`'s `out_off`), so any width works: a sliced binding's offset would
/// have to sit on the storage-binding grain.
///
/// `km` swaps the score dispatch for the coalesced [`KeyMinor`] pair. This loop
/// is the best case for it: the transpose is hoisted to once per SPAN while the
/// score sweep runs once per query CHUNK, so a span of `len` rows at chunk size
/// `c` amortises one `len·d_out` transpose over `len/c` sweeps of `c·len·d_out`
/// reads each.
pub fn chunked_bidir_fwd(
    g: &Gpu,
    k: &CrossIds,
    km: Option<&KeyMinor>,
    heads: u32,
    head_dim: u32,
    d_out: u32,
    qkv: &DeviceBuffer,
    stride: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    ctx: &DeviceBuffer,
    scores: &DeviceBuffer,
    probs: &DeviceBuffer,
    spans: &[(u32, u32)],
    chunk: u32,
    rel: Option<&crate::vit::RelPos>,
    steps: &mut Vec<Step>,
) {
    for &(row0, len) in spans {
        if let Some(r) = rel {
            r.check_span(len);
            // The hoist covers the WHOLE span; the chunk loop only folds the
            // rows it owns, addressed by `q0`.
            r.qr_steps(g, heads, head_dim, qkv, stride, row_param(row0, stride, q_off), (r.rel_h, r.rel_w), (0, 0), 1, steps);
        }
        // The span's keys and values start at row `row0`.
        let (ko, vo) = (row_param(row0, stride, k_off), row_param(row0, stride, v_off));
        if let Some(km) = km {
            // Once per span, outside the chunk loop - see [`KeyMinor`].
            steps.push(key_minor_step(g, km, d_out, qkv, (0, 0), stride, ko, len));
        }
        let mut q0 = 0u32;
        while q0 < len {
            let qn = chunk.min(len - q0);
            // The chunk's queries and context rows start at row `row0 + q0`.
            let (qo, co) = (row_param(row0 + q0, stride, q_off), row_param(row0 + q0, d_out, 0));
            let sa = CrossScoreArgs { heads, head_dim, q_stride: stride, q_off: qo, kv_stride: stride, k_off: ko, qn, kn: len };
            steps.push(cross_scores_step(g, k, km, sa, qkv, (0, 0), qkv, (0, 0), scores));
            if let Some(r) = rel {
                steps.push(r.add_step(g, heads, qn, len, q0, scores));
            }
            steps.push(g.step(k.softmax, &[scores, probs], &[1, heads, qn, len], heads * qn));
            steps.push(g.step(
                k.apply,
                &[probs, qkv, ctx],
                &[1, heads, qn, len, head_dim, stride, vo, d_out, co],
                heads * qn * head_dim,
            ));
            q0 += qn;
        }
    }
}

/// A row offset folded into a kernel's own `q_off`/`k_off`/`v_off`/`out_off` Param: row `rows` of a buffer `stride`
/// words wide, plus `region`. Params are `u32` and the kernels index `array<f32>` with `u32`, so this is the same
/// ceiling the kernel already has - asserted where the shape that produced it is still in scope.
pub(crate) fn row_param(rows: u32, stride: u32, region: u32) -> u32 {
    let v = rows as u64 * stride as u64 + region as u64;
    assert!(v <= u32::MAX as u64, "attention row offset {v} overflows the kernels' u32 addressing");
    v as u32
}

/// Windowed twin of [`CrossIds`]'s materialized scores kernel - what
/// [`chunked_bidir_fwd_win`] dispatches through. softmax/apply are the SAME
/// kernels [`CrossIds`] already names: a masked score reads `-3.4e38`, which
/// exponentiates to 0, and a symmetric window always keeps `j == q0+i` live,
/// so no row is ever fully masked and neither kernel needs a windowed
/// variant.
#[derive(Clone, Copy)]
pub struct CrossWinIds {
    /// `attn_scores_cross_win` pipeline index.
    pub scores: usize,
}

/// Key-minor twin of [`CrossWinIds`], mirroring [`KeyMinor`]. The transpose
/// itself does not window - a span's keys are the same regardless of which
/// queries will end up masked from them - so `transpose` is the same
/// `kv_k_headt` pipeline index a caller already resolved for [`KeyMinor`].
#[derive(Clone, Copy)]
pub struct KeyMinorWin<'a> {
    /// `kv_k_headt` pipeline index.
    pub transpose: usize,
    /// `attn_scores_cross_kt_win` pipeline index.
    pub scores: usize,
    /// `[d_model, max_kn]` scratch, rewritten per span - same buffer a caller
    /// would size for [`KeyMinor::kt`].
    pub kt: &'a DeviceBuffer,
}

/// Windowed twin of [`cross_scores_step`]. `window`/`q0` are passed
/// separately rather than added to [`CrossScoreArgs`] because that struct is
/// shared by every UNWINDOWED caller (sam1, pulid, clip, moondream3,
/// toyseq2seq, deepseekocr, the vit gradcheck probes) and none of them needs
/// to grow two fields they would never set.
#[allow(clippy::too_many_arguments)]
fn cross_scores_win_step(
    g: &Gpu,
    k: &CrossWinIds,
    km: Option<&KeyMinorWin>,
    a: CrossScoreArgs,
    q0: u32,
    window: u32,
    q: &DeviceBuffer,
    q_slice: (u64, u64),
    kv: &DeviceBuffer,
    kv_slice: (u64, u64),
    scores: &DeviceBuffer,
) -> Step {
    let CrossScoreArgs { heads, head_dim, q_stride, q_off, kv_stride, k_off, qn, kn } = a;
    match km {
        Some(km) => g.step_sliced(
            km.scores,
            &[q, km.kt, scores],
            &[q_slice, (0, 0), (0, 0)],
            &[1, heads, qn, kn, head_dim, q_stride, q_off, q0, window],
            heads * qn * kn,
        ),
        None => g.step_sliced(
            k.scores,
            &[q, kv, scores],
            &[q_slice, kv_slice, (0, 0)],
            &[1, heads, qn, kn, head_dim, q_stride, kv_stride, q_off, k_off, q0, window],
            heads * qn * kn,
        ),
    }
}

/// Windowed twin of [`chunked_bidir_fwd`]: BIDIRECTIONAL local-window
/// self-attention over packed spans, for models (ModernBERT's local-attention
/// layers) whose layers bound `|global_i - global_j|` in BOTH directions,
/// rather than attending the whole span. Every parameter matches
/// [`chunked_bidir_fwd`] except the added `window` and the windowed kernel
/// ids - there is no `rel` (relative-position bias) parameter, since no
/// caller of this entry point needs one yet; add it if one does, following
/// [`chunked_bidir_fwd`]'s own precedent rather than guessing its shape now.
#[allow(clippy::too_many_arguments)]
pub fn chunked_bidir_fwd_win(
    g: &Gpu,
    k: &CrossWinIds,
    softmax: usize,
    apply: usize,
    km: Option<&KeyMinorWin>,
    window: u32,
    heads: u32,
    head_dim: u32,
    d_out: u32,
    qkv: &DeviceBuffer,
    stride: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    ctx: &DeviceBuffer,
    scores: &DeviceBuffer,
    probs: &DeviceBuffer,
    spans: &[(u32, u32)],
    chunk: u32,
    steps: &mut Vec<Step>,
) {
    // Whole buffers reached through word offsets, as in [`chunked_bidir_fwd`].
    for &(row0, len) in spans {
        let (ko, vo) = (row_param(row0, stride, k_off), row_param(row0, stride, v_off));
        if let Some(km) = km {
            // Once per span, outside the chunk loop - see [`KeyMinor`]'s own
            // doc for why the transpose is hoisted this way.
            steps.push(g.step(km.transpose, &[qkv, km.kt], &[len, d_out, stride, ko], d_out * len));
        }
        let mut q0 = 0u32;
        while q0 < len {
            let qn = chunk.min(len - q0);
            let (qo, co) = (row_param(row0 + q0, stride, q_off), row_param(row0 + q0, d_out, 0));
            let sa = CrossScoreArgs { heads, head_dim, q_stride: stride, q_off: qo, kv_stride: stride, k_off: ko, qn, kn: len };
            steps.push(cross_scores_win_step(g, k, km, sa, q0, window, qkv, (0, 0), qkv, (0, 0), scores));
            steps.push(g.step(softmax, &[scores, probs], &[1, heads, qn, len], heads * qn));
            steps.push(g.step(
                apply,
                &[probs, qkv, ctx],
                &[1, heads, qn, len, head_dim, stride, vo, d_out, co],
                heads * qn * head_dim,
            ));
            q0 += qn;
        }
    }
}

/// Backward of [`chunked_bidir_fwd_win`] - the windowed twin of
/// [`chunked_bidir_bwd`]. **Needs no new gradient kernel**: it recomputes each
/// chunk's scores/probs through the WINDOWED forward kernel
/// (`cross_scores_win_step`) exactly as [`chunked_bidir_fwd_win`] itself does,
/// then feeds the resulting `probs` into the SAME UNWINDOWED gradient kernels
/// [`chunked_bidir_bwd`] uses (`CrossBwdIds`'s `dscores`/`dq`/`dk_acc`/
/// `dv_acc`). That is sound because softmax's own adjoint,
/// `dScores_j = P_j * (dP_j - sum_k P_k*dP_k)`, is already exactly zero
/// wherever `P_j == 0` - which is exactly what the windowed forward kernel
/// produces at every masked position, so an unwindowed gradient kernel fed a
/// correctly-windowed `probs` naturally produces a zero gradient at every
/// masked position with no windowing logic of its own. This is a real,
/// verified property, not an assumed one - see
/// `crates/model/tests/it/chunked_bidir_bwd_win.rs`'s own finite-difference
/// check, which is what actually proves it rather than the reasoning above.
///
/// Every parameter matches [`chunked_bidir_bwd`] except the added `window`,
/// the windowed score-kernel ids (`CrossWinIds`/`KeyMinorWin`) and the
/// `softmax` kernel index passed explicitly rather than bundled into a
/// `CrossIds` - there is no `rel` parameter, mirroring
/// [`chunked_bidir_fwd_win`]'s own signature (no caller of the windowed path
/// needs a relative-position bias yet).
#[allow(clippy::too_many_arguments)]
pub fn chunked_bidir_bwd_win(
    g: &Gpu,
    fwd: &CrossWinIds,
    softmax: usize,
    km: Option<&KeyMinorWin>,
    bwd: &CrossBwdIds,
    window: u32,
    heads: u32,
    head_dim: u32,
    d_out: u32,
    qkv: &DeviceBuffer,
    stride: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    d_ctx: &DeviceBuffer,
    d_qkv: &DeviceBuffer,
    scores: &DeviceBuffer,
    probs: &DeviceBuffer,
    d_scores: &DeviceBuffer,
    spans: &[(u32, u32)],
    chunk: u32,
    steps: &mut Vec<Step>,
) {
    assert_row_windows_bindable("chunked_bidir_bwd_win", spans, chunk, &[("stride", stride), ("d_out", d_out)]);
    for &(row0, len) in spans {
        let kv_row_off = row0 as u64 * stride as u64;
        if let Some(km) = km {
            // Once per span, outside the chunk loop - see [`KeyMinor`]'s own
            // doc for why the transpose is hoisted this way. The transpose
            // itself does not window (see [`KeyMinorWin`]'s own doc).
            steps.push(g.step_sliced(
                km.transpose,
                &[qkv, km.kt],
                &[(kv_row_off, 0), (0, 0)],
                &[len, d_out, stride, k_off],
                d_out * len,
            ));
        }
        let mut q0 = 0u32;
        while q0 < len {
            let qn = chunk.min(len - q0);
            let q_row_off = (row0 + q0) as u64 * stride as u64;
            let dc_off = (row0 + q0) as u64 * d_out as u64;
            let p_qk = [1, heads, qn, len, head_dim, stride, stride, q_off, k_off];
            let p_v = [1, heads, qn, len, head_dim, stride, v_off, d_out];
            // Recompute this chunk's scores + probs through the WINDOWED
            // forward kernel - the only difference from `chunked_bidir_bwd`.
            let sa = CrossScoreArgs { heads, head_dim, q_stride: stride, q_off, kv_stride: stride, k_off, qn, kn: len };
            steps.push(cross_scores_win_step(g, fwd, km, sa, q0, window, qkv, (q_row_off, 0), qkv, (kv_row_off, 0), scores));
            steps.push(g.step(softmax, &[scores, probs], &[1, heads, qn, len], heads * qn));
            // From here down, byte-for-byte `chunked_bidir_bwd`'s own body:
            // the gradient kernels have no idea the probs they were handed
            // came from a windowed softmax.
            let (dsc_k, dsc_t) = dscores_variant(g, bwd, heads * qn, len);
            steps.push(g.dispatch_sliced(
                dsc_k,
                &[d_ctx, qkv, probs, d_scores],
                &[(dc_off, 0), (kv_row_off, 0), (0, 0), (0, 0)],
                &p_v,
                dsc_t,
            ));
            steps.push(g.step_sliced(
                bwd.dq,
                &[d_scores, qkv, d_qkv],
                &[(0, 0), (kv_row_off, 0), (q_row_off, 0)],
                &p_qk,
                heads * qn * head_dim,
            ));
            let acc = u32::from(q0 > 0);
            let mut p_qk_acc = [0u32; 10];
            p_qk_acc[..9].copy_from_slice(&p_qk);
            p_qk_acc[9] = acc;
            steps.push(g.step_sliced(
                bwd.dk_acc,
                &[d_scores, qkv, d_qkv],
                &[(0, 0), (q_row_off, 0), (kv_row_off, 0)],
                &p_qk_acc,
                heads * len * head_dim,
            ));
            let mut p_v_acc = [0u32; 9];
            p_v_acc[..8].copy_from_slice(&p_v);
            p_v_acc[8] = acc;
            steps.push(g.step_sliced(
                bwd.dv_acc,
                &[probs, d_ctx, d_qkv],
                &[(0, 0), (dc_off, 0), (kv_row_off, 0)],
                &p_v_acc,
                heads * len * head_dim,
            ));
            q0 += qn;
        }
    }
}

/// Kernel-pipeline indices for banded bidirectional sliding-window attention:
/// the score and apply kernels that address a `[rows, 2*window + 1]` slab, and
/// the row softmax, which is `attn_softmax_cross` itself run with the band width
/// as the row length (a slot outside the span holds `-3.4e38`, which
/// exponentiates to 0, and the centre slot is always live).
#[derive(Clone, Copy)]
pub struct BandIds {
    /// `attn_scores_band` pipeline index.
    pub scores: usize,
    /// `attn_softmax_cross` pipeline index.
    pub softmax: usize,
    /// `attn_apply_band` pipeline index.
    pub apply: usize,
}

/// The four gradient kernels of [`chunked_bidir_bwd_band`]: the dense backward's
/// `dscores`/`dq`/`dk`/`dv` re-addressed to the band slab.
#[derive(Clone, Copy)]
pub struct BandBwdIds {
    /// `attn_bwd_dscores_band` pipeline index.
    pub dscores: usize,
    /// `attn_bwd_dq_band` pipeline index.
    pub dq: usize,
    /// `attn_bwd_dk_band_acc` pipeline index.
    pub dk: usize,
    /// `attn_bwd_dv_band_acc` pipeline index.
    pub dv: usize,
}

/// Score and softmax of one query chunk over its band slab, shared by the
/// forward and by the backward's per-chunk recompute.
#[allow(clippy::too_many_arguments)]
fn band_scores_softmax(
    g: &Gpu,
    k: &BandIds,
    window: u32,
    heads: u32,
    head_dim: u32,
    (stride, q_off, k_off): (u32, u32, u32),
    (q0, qn, len): (u32, u32, u32),
    qkv: &DeviceBuffer,
    (q_row_off, kv_row_off): (u64, u64),
    scores: &DeviceBuffer,
    probs: &DeviceBuffer,
    steps: &mut Vec<Step>,
) {
    let band = 2 * window + 1;
    steps.push(g.step_sliced(
        k.scores,
        &[qkv, qkv, scores],
        &[(q_row_off, 0), (kv_row_off, 0), (0, 0)],
        &[1, heads, qn, len, head_dim, stride, stride, q_off, k_off, q0, window],
        heads * qn * band,
    ));
    steps.push(g.step(k.softmax, &[scores, probs], &[1, heads, qn, band], heads * qn));
}

/// Banded twin of [`chunked_bidir_fwd_win`]: the same bidirectional local
/// window (`|i - j| <= window`), computed over a `[heads, chunk, 2*window + 1]`
/// slab instead of `[heads, chunk, span]`, so a local layer costs
/// O(span * window) in memory and in score, softmax and apply work rather than
/// O(span^2). Every row's live keys and their softmax are exactly the dense
/// windowed result; only the dead slots are not stored.
///
/// `scores` and `probs` need `heads * chunk * (2*window + 1)` floats. A span no
/// longer than the band is still computed correctly (its out-of-span slots are
/// masked) but a caller that sized the slab for the span should use the dense
/// [`chunked_bidir_fwd_win`] for it, which is then the narrower slab.
#[allow(clippy::too_many_arguments)]
pub fn chunked_bidir_fwd_band(
    g: &Gpu,
    k: &BandIds,
    window: u32,
    heads: u32,
    head_dim: u32,
    d_out: u32,
    qkv: &DeviceBuffer,
    stride: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    ctx: &DeviceBuffer,
    scores: &DeviceBuffer,
    probs: &DeviceBuffer,
    spans: &[(u32, u32)],
    chunk: u32,
    steps: &mut Vec<Step>,
) {
    assert_row_windows_bindable("chunked_bidir_fwd_band", spans, chunk, &[("stride", stride), ("d_out", d_out)]);
    for &(row0, len) in spans {
        let kv_row_off = row0 as u64 * stride as u64;
        let mut q0 = 0u32;
        while q0 < len {
            let qn = chunk.min(len - q0);
            let q_row_off = (row0 + q0) as u64 * stride as u64;
            let ctx_off = (row0 + q0) as u64 * d_out as u64;
            band_scores_softmax(g, k, window, heads, head_dim, (stride, q_off, k_off), (q0, qn, len), qkv, (q_row_off, kv_row_off), scores, probs, steps);
            steps.push(g.step_sliced(
                k.apply,
                &[probs, qkv, ctx],
                &[(0, 0), (kv_row_off, 0), (ctx_off, 0)],
                &[1, heads, qn, len, head_dim, stride, v_off, d_out, q0, window],
                heads * qn * head_dim,
            ));
            q0 += qn;
        }
    }
}

/// Backward of [`chunked_bidir_fwd_band`]. Per query chunk it recomputes the
/// band scores and probabilities, then runs the four band gradient kernels.
/// `d_q` is assigned per row. `d_k` and `d_v` are summed over the chunks that
/// reach a key, and a chunk only dispatches the keys it can reach
/// (`[q0 - window, q0 + qn - 1 + window]`), so the key-side work is
/// O(span * window) as well. The first chunk to reach a key assigns it, so
/// `d_qkv` needs no clear: every key row of the span is reached by at least
/// the chunk holding its own query row.
///
/// `d_scores` takes the same `heads * chunk * (2*window + 1)` floats as the
/// forward slab, and may not alias `probs` (the dv kernel reads `probs` after
/// the score gradient is written).
#[allow(clippy::too_many_arguments)]
pub fn chunked_bidir_bwd_band(
    g: &Gpu,
    fwd: &BandIds,
    bwd: &BandBwdIds,
    window: u32,
    heads: u32,
    head_dim: u32,
    d_out: u32,
    qkv: &DeviceBuffer,
    stride: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    d_ctx: &DeviceBuffer,
    d_qkv: &DeviceBuffer,
    scores: &DeviceBuffer,
    probs: &DeviceBuffer,
    d_scores: &DeviceBuffer,
    spans: &[(u32, u32)],
    chunk: u32,
    steps: &mut Vec<Step>,
) {
    assert_row_windows_bindable("chunked_bidir_bwd_band", spans, chunk, &[("stride", stride), ("d_out", d_out)]);
    for &(row0, len) in spans {
        let kv_row_off = row0 as u64 * stride as u64;
        let mut q0 = 0u32;
        while q0 < len {
            let qn = chunk.min(len - q0);
            let q_row_off = (row0 + q0) as u64 * stride as u64;
            let dc_off = (row0 + q0) as u64 * d_out as u64;
            band_scores_softmax(g, fwd, window, heads, head_dim, (stride, q_off, k_off), (q0, qn, len), qkv, (q_row_off, kv_row_off), scores, probs, steps);

            // The keys this chunk reaches, and the first one no earlier chunk did
            // (chunks are contiguous, so the previous one ended at q0 - 1 + window).
            let j0 = q0.saturating_sub(window);
            let j_last = (q0 + qn - 1 + window).min(len - 1);
            let n_keys = j_last - j0 + 1;
            let fresh_from = if q0 == 0 { 0 } else { (q0 + window).min(len) };

            steps.push(g.step_sliced(
                bwd.dscores,
                &[d_ctx, qkv, probs, d_scores],
                &[(dc_off, 0), (kv_row_off, 0), (0, 0), (0, 0)],
                &[1, heads, qn, len, head_dim, stride, v_off, d_out, q0, window],
                heads * qn,
            ));
            steps.push(g.step_sliced(
                bwd.dq,
                &[d_scores, qkv, d_qkv],
                &[(0, 0), (kv_row_off, 0), (q_row_off, 0)],
                &[1, heads, qn, len, head_dim, stride, stride, q_off, k_off, q0, window],
                heads * qn * head_dim,
            ));
            steps.push(g.step_sliced(
                bwd.dk,
                &[d_scores, qkv, d_qkv],
                &[(0, 0), (q_row_off, 0), (kv_row_off, 0)],
                &[1, heads, qn, len, head_dim, stride, stride, q_off, k_off, q0, window, j0, n_keys, fresh_from],
                heads * n_keys * head_dim,
            ));
            steps.push(g.step_sliced(
                bwd.dv,
                &[probs, d_ctx, d_qkv],
                &[(0, 0), (dc_off, 0), (kv_row_off, 0)],
                &[1, heads, qn, len, head_dim, stride, v_off, d_out, q0, window, j0, n_keys, fresh_from],
                heads * n_keys * head_dim,
            ));
            q0 += qn;
        }
    }
}

/// The workspace-wide OUTER gate for asking any flash-attention family for a
/// dispatch at all - the check every caller must make BEFORE it may even call
/// [`flash_bidir_variant`] or [`flash_cross_supported`], both of which pick a
/// *rung* by shape/shared-memory fit and do not themselves read
/// `workgroup_reductions`. That field is a CORRECTNESS gate, not a tuning
/// input: false means the Cranelift CPU JIT's split-at-one-barrier execution
/// model cannot run these multi-barrier kernels at all (see the field's own
/// doc on [`gpu_core::DeviceCaps`]).
///
/// Before this function existed, four sites each reimplemented a different
/// subset of the same `workgroup_reductions` check: `wan::block::attn_mode`
/// (the check alone), `lfm2::Model::flash_selectable` (plus "the ladder
/// actually beat the materialised baseline rung"), `sdxlunet::Rec`'s
/// self-attention (plus "not a training/gradient-recording pass"), and
/// `ltxv::block::flash_self_attn`/`flash_cross_attn` (plus `head_dim <=
/// 128`) - lesson #78's exact shape ("a selection seam only reaches callers
/// that opt in"), just for a gate instead of a kernel: a future change to the
/// base check (say, a driver quirk that also needs excluding) would have had
/// to be hunted down and reapplied in four places, and silently missed in
/// whichever one nobody remembered.
///
/// `extra` is that call site's OWN additional requirement, kept an explicit
/// argument rather than folded into a config enum here: it is genuinely
/// different per site (train-mode exclusion, a measured "beats the baseline"
/// check, a `head_dim` ceiling) and forcing it into one shared type would
/// only move the duplication into deciding which variant of the enum each
/// site needs. A site with no extra condition of its own (`wan`) passes
/// `true`. The cross-attention family additionally requires the stricter,
/// already-centralised [`flash_cross_supported`] (shared memory + workgroup
/// size, on top of the same `workgroup_reductions` bit this function reads),
/// so a caller ANDs this with that rather than this function trying to guess
/// which ladder it is gating.
///
/// Pure in its inputs: `caps` comes from `DeviceCaps`, so no backend name is
/// consulted.
pub fn flash_gate(caps: &gpu_core::DeviceCaps, extra: bool) -> bool {
    caps.workgroup_reductions && extra
}

/// The interchangeable bidirectional flash-attention kernels, as a model's own
/// pipeline indices. Every field past `bidir` is optional (`None` = the model
/// has not registered that kernel), which keeps adoption additive.
///
/// All four compute the same thing to cosine 1.000000000 of each other and
/// differ only in how the inner loops are scheduled. They form a ladder, and
/// [`flash_bidir_variant`] walks it from the top:
///
/// | field | kernel | workgroup | BR | shared | needs |
/// |---|---|---|---|---|---|
/// | `reg2` | `flash_attn_bidir_reg2` | 256 | 128 | 48 KiB | `max_workgroup_size ≥ 256`, `workgroup_mem_bytes ≥ 49152` |
/// | `reg` | `flash_attn_bidir_reg` | 256 | 64 | 16 KiB | `max_workgroup_size ≥ 256` |
/// | `split` | `flash_attn_bidir_split` | 256 | 64 | 16 KiB | `max_workgroup_size ≥ 256` |
/// | `bidir` | `flash_attn_bidir` | 64 | 64 | 16 KiB | - |
///
/// What separates them is the ratio of shared-memory loads to fused
/// multiply-adds in the inner loops, which is what a Pascal-class SM is
/// actually limited by here: it issues an FFMA warp-instruction every clock
/// but retires a shared load only every fourth, so a 1:1 mix cannot exceed a
/// quarter of the card's fp32 rate however well it is laid out. `bidir` spills
/// its per-thread `q[128]`/`o[128]` to local memory and runs at local-memory
/// bandwidth; `split` fixed the spill but left the mix at 1:1; `reg` vectorises
/// the tile reads to 1:4; `reg2` adds a second query row per thread and a
/// software-pipelined tile for ~1:7, which also halves the kernel's global K/V
/// traffic because a workgroup owns twice the query rows.
///
/// Measured at Wan 1.3B's self-attention (T=14040, 12 heads, head_dim 128)
/// against the device's own measured fp32 roof (`brain perf flops`): `bidir` is off
/// the scale, `split` reaches a fifth of the roof, `reg` a little more, and
/// `reg2` close to what the register-tiled GEMM `matmul_reg3` itself reaches
/// on the same card - which is the point, since these ARE GEMMs. `reg2` wins
/// at every T measured from 256 to 14040, so the ladder is walked on device
/// caps alone and never on shape.
///
/// Both new kernels need `@workgroup_size(256)` and `reg2` additionally needs
/// 48 KiB of workgroup memory - four times the 16 KiB a Vulkan implementation
/// is only *required* to offer - so both are gated on queried `DeviceCaps`,
/// never assumed.
#[derive(Clone, Copy)]
pub struct FlashIds {
    pub bidir: usize,
    pub split: Option<usize>,
    pub reg: Option<usize>,
    pub reg2: Option<usize>,
}

/// Workgroup memory `flash_attn_bidir_reg2` needs: `ksh` + `vsh` (BC·HD·4 B
/// each) + `part0` + `part1` (BC·RG·4·4 B each) at its BC=16, RG=64, HD=128.
const FLASH_REG2_SHARED: u32 = 49152;

/// The flash variant to dispatch on this device: `(kernel index, query rows
/// per workgroup)`. BR is NOT a constant across the family -
/// `flash_attn_bidir_reg2` owns 128 query rows where the others own 64 - so a
/// caller must size its grid from this and never from a BR of its own. Pure in
/// its inputs: `caps` comes from `DeviceCaps`, so no backend name is consulted.
///
/// The per-workgroup THREAD count this used to return as well is gone: it was
/// the kernel's own `@workgroup_size` restated at the seam, which is exactly
/// what `gpu_core::Dispatch::Workgroups` exists to stop a caller doing.
pub fn flash_bidir_variant(ids: FlashIds, caps: &gpu_core::DeviceCaps) -> (usize, u32) {
    let wide = caps.max_workgroup_size >= 256;
    match (ids.reg2, ids.reg, ids.split) {
        (Some(i), _, _) if wide && caps.workgroup_mem_bytes >= FLASH_REG2_SHARED => (i, 128),
        (_, Some(i), _) if wide => (i, 64),
        (_, _, Some(i)) if wide => (i, 64),
        _ => (ids.bidir, 64),
    }
}

/// One fused bidirectional flash-attention dispatch over `bsz` samples of `t`
/// rows each in a packed qkv slab - the variant chosen by
/// [`flash_bidir_variant`]. Every kernel in the family takes the SAME Params
/// and produces the SAME output layout, so only the pipeline index, the
/// per-workgroup thread count and the query rows per workgroup differ - and
/// all three come from the selector, which is why BR is not a constant here.
///
/// `bsz > 1` is a **sample-major** slab: sample `b` occupies rows
/// `[b·t, (b+1)·t)` of `qkv` (`[bsz·t, 3·d_model]`) and of `ctx`
/// (`[bsz·t, d_model]`). One workgroup owns one `(b, head, query-tile)`, so
/// samples never mix and the per-query arithmetic is unchanged - a batched
/// dispatch is bit-identical to `bsz` separate ones.
pub fn flash_bidir_step(
    g: &Gpu,
    ids: FlashIds,
    bsz: u32,
    heads: u32,
    t: u32,
    head_dim: u32,
    d_model: u32,
    qkv: &DeviceBuffer,
    ctx: &DeviceBuffer,
) -> Step {
    assert!(head_dim <= 128, "flash_attn_bidir: head_dim {head_dim} > 128");
    let (kind, br) = flash_bidir_variant(ids, &g.caps());
    let nwg = bsz * heads * t.div_ceil(br);
    g.dispatch(
        kind,
        &[qkv, ctx],
        &[bsz, heads, t, head_dim, 3 * d_model, 0, d_model, 2 * d_model, d_model],
        gpu_core::Dispatch::Workgroups(nwg),
    )
}

/// Span-wise fused flash attention: one dispatch per span replaces the whole
/// scores/softmax/apply chain with an online-softmax tiled kernel - O(t·hd)
/// memory AND the tuned inner loops, where the chunked cross trio materializes
/// `[H, chunk, t]` slabs through naive kernels. Picks the kernel through
/// [`flash_bidir_variant`], so a caller that registers `flash_attn_bidir_split`
/// gets it here too. Forward-only and workgroup-cooperative: callers MUST gate
/// on `DeviceCaps::workgroup_reductions` (false on the CPU JIT) and fall back
/// to [`chunked_bidir_fwd`]. `head_dim` ≤ 128.
pub fn flash_bidir_fwd(
    g: &Gpu,
    ids: FlashIds,
    heads: u32,
    head_dim: u32,
    d_out: u32,
    qkv: &DeviceBuffer,
    stride: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    ctx: &DeviceBuffer,
    spans: &[(u32, u32)],
    steps: &mut Vec<Step>,
) {
    assert!(head_dim <= 128, "flash_attn_bidir: head_dim {head_dim} > 128");
    let (kind, br) = flash_bidir_variant(ids, &g.caps());
    // A run of back-to-back spans of one length is one sample-major dispatch (bit-identical to one per span, see
    // [`flash_bidir_step`]) bound at the run's first row, so a batch of equal sequences binds only offset 0 however
    // narrow its rows are; a span after a length change still binds its own start and must sit on the grain.
    for run in spans.chunk_by(|a, b| b.1 == a.1 && b.0 == a.0 + a.1) {
        let (row0, len) = run[0];
        let bsz = run.len() as u32;
        let nwg = bsz * heads * len.div_ceil(br);
        steps.push(g.dispatch_sliced(
            kind,
            &[qkv, ctx],
            &[(row0 as u64 * stride as u64, 0), (row0 as u64 * d_out as u64, 0)],
            &[bsz, heads, len, head_dim, stride, q_off, k_off, v_off, d_out],
            gpu_core::Dispatch::Workgroups(nwg),
        ));
    }
}

/// One dispatch of fused bidirectional attention over ALL spans.
///
/// [`flash_bidir_fwd`] dispatches once per span, which gives each one
/// `heads * ceil(len/BR)` workgroups. A packed encoder request is a couple of
/// long windows and a tail of very short option slots, so that is twelve to
/// twenty-four workgroups per dispatch against a card with thirty compute
/// units and up - most of the machine idle for the whole of it, however good
/// the kernel is. This dispatches the SUM instead, so the grid grows with the
/// batch and with the option count and fills a wider GPU by construction.
///
/// `work` must be the buffer [`flash_spans_table`] filled, for these spans.
/// The caller owns it because it only changes when the spans do, which is
/// exactly when a recorded step list is rebuilt.
///
/// Returns `None` when the device cannot run the kernel, so a caller falls
/// back to [`flash_bidir_fwd`] or the materialised trio rather than
/// discovering it at dispatch time.
#[allow(clippy::too_many_arguments)]
pub fn flash_bidir_spans_step(
    g: &Gpu,
    kind: usize,
    heads: u32,
    head_dim: u32,
    d_out: u32,
    qkv: &DeviceBuffer,
    stride: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    ctx: &DeviceBuffer,
    work: &DeviceBuffer,
    spans: &[(u32, u32)],
) -> Step {
    assert!(head_dim <= 128, "flash_attn_bidir_spans: head_dim {head_dim} > 128");
    let nwg = flash_spans_workgroups(heads, spans);
    g.dispatch(
        kind,
        &[qkv, ctx, work],
        // `bsz`, `n_heads` and `tcols` are carried for layout compatibility
        // with the rest of the family; this kernel reads its span, head and
        // tile from `work` and ignores them.
        &[1, heads, 0, head_dim, stride, q_off, k_off, v_off, d_out],
        gpu_core::Dispatch::Workgroups(nwg),
    )
}

/// Threads per workgroup the ragged kernel declares. Its `BR` is
/// [`FLASH_SPANS_BR`]; both are the kernel's, and a caller must size its grid
/// from these and never from figures of its own.
pub const FLASH_SPANS_WS: u32 = 256;
/// Query rows one ragged-span workgroup owns.
pub const FLASH_SPANS_BR: u32 = 128;
/// Workgroup memory the ragged kernel needs - the same tiles as
/// `flash_attn_bidir_reg2`, hence the same figure.
const FLASH_SPANS_SHARED: u32 = 49152;

/// Whether this device can run [`flash_bidir_spans_step`] at all.
///
/// `workgroup_reductions` is the correctness half - the kernel needs two
/// top-level barriers the Cranelift CPU JIT cannot split a body at - and the
/// other two are capacity. Read from `DeviceCaps`, never from a backend name,
/// so a device that gains the capability is served without an edit here.
pub fn flash_spans_supported(caps: &DeviceCaps) -> bool {
    caps.workgroup_reductions
        && caps.max_workgroup_size >= FLASH_SPANS_WS
        && caps.workgroup_mem_bytes >= FLASH_SPANS_SHARED
}

/// How many workgroups these spans need: one per (span, head, query tile).
pub fn flash_spans_workgroups(heads: u32, spans: &[(u32, u32)]) -> u32 {
    spans.iter().map(|&(_, len)| heads * len.div_ceil(FLASH_SPANS_BR)).sum()
}

/// The work table the ragged kernel reads: `(row0, len, head, q_tile)` per
/// workgroup, in dispatch order.
///
/// Built here rather than in the kernel because the alternative is a
/// prefix-sum search over spans inside every workgroup, recomputed by all 256
/// threads, to answer a question the host already knows.
pub fn flash_spans_table(heads: u32, spans: &[(u32, u32)]) -> Vec<u32> {
    let mut t = Vec::with_capacity(flash_spans_workgroups(heads, spans) as usize * 4);
    for &(row0, len) in spans {
        for h in 0..heads {
            for qt in 0..len.div_ceil(FLASH_SPANS_BR) {
                t.extend_from_slice(&[row0, len, h, qt]);
            }
        }
    }
    t
}

// ---- ragged-span self-attention BACKWARD ------------------------------------

/// Threads per workgroup every `*_spans` reverse kernel declares. A caller
/// must size its grid from this and never from a figure of its own.
pub const SPANS_BWD_WS: u32 = 64;

/// The six ragged-span reverse kernels, resolved by NAME.
///
/// The reverse twin of [`flash_bidir_spans_step`]: one dispatch per kernel
/// covers EVERY packed span, where [`chunked_bidir_bwd`] runs the same six
/// per span and points each one at its span with a non-zero storage-binding
/// offset. Two costs come off together. The dispatch count stops growing with
/// the option count - a request with one state window and eighteen options is
/// 114 per-span dispatches per layer against 6 here - and, because nothing is
/// bound at an offset any more, the batch stops tripping `backend-wgpu`'s
/// Intel ANV sliced-binding workaround, which serialises a whole flush into
/// one queue submit and fence PER DISPATCH.
///
/// `None` when the device has not registered them, so a caller falls back to
/// [`chunked_bidir_bwd`] rather than discovering it at dispatch time.
#[derive(Clone, Copy, Debug)]
pub struct SpansBwdIds {
    pub scores: usize,
    pub softmax: usize,
    pub dscores: usize,
    pub dq: usize,
    pub dk: usize,
    pub dv: usize,
}

impl SpansBwdIds {
    pub fn resolve(g: &Gpu) -> Option<SpansBwdIds> {
        Some(SpansBwdIds {
            scores: g.kernel_index("attn_scores_spans")?,
            softmax: g.kernel_index("attn_softmax_spans")?,
            dscores: g.kernel_index("attn_bwd_dscores_spans")?,
            dq: g.kernel_index("attn_bwd_dq_spans")?,
            dk: g.kernel_index("attn_bwd_dk_spans")?,
            dv: g.kernel_index("attn_bwd_dv_spans")?,
        })
    }
}

/// One ragged-span work table: `(row0, len, score_base, elem0)` per workgroup.
///
/// `per_wg` is how many of the kernel's units one workgroup owns and
/// `units(len)` how many a span has, so the SAME builder produces all four
/// tables the family needs - they differ only in what a unit is (a score
/// element, a score row, or an output channel of the q/k/v gradient).
fn spans_bwd_table(heads: u32, spans: &[(u32, u32)], per_wg: u32, units: impl Fn(u32) -> u32) -> Vec<u32> {
    let mut t = Vec::new();
    let mut sbase = 0u32;
    for &(row0, len) in spans {
        let n = units(len);
        let mut e0 = 0u32;
        while e0 < n {
            t.extend_from_slice(&[row0, len, sbase, e0]);
            e0 += per_wg;
        }
        sbase += heads * len * len;
    }
    t
}

/// The four work tables one set of spans needs, and the score-slab length
/// they address.
pub struct SpansBwdWork {
    /// Score ELEMENTS, 64 per workgroup - `attn_scores_spans`.
    pub qk: Vec<u32>,
    /// Score ROWS, 64 per workgroup - `attn_softmax_spans`.
    pub rows64: Vec<u32>,
    /// Score ROWS, ONE per workgroup - `attn_bwd_dscores_spans`, which is
    /// cooperative because every element of a row shares one reduction.
    pub rows1: Vec<u32>,
    /// q/k/v gradient channels, 64 per workgroup - `attn_bwd_d{q,k,v}_spans`.
    pub hd: Vec<u32>,
    /// Floats the `[span][head][query][key]` score slab occupies. A caller
    /// with a smaller slab must fall back rather than truncate.
    pub score_floats: u64,
}

/// Build the work tables for `spans`. Rebuilt only when the spans change,
/// which is exactly when a recorded step list is rebuilt.
pub fn spans_bwd_work(heads: u32, head_dim: u32, spans: &[(u32, u32)]) -> SpansBwdWork {
    SpansBwdWork {
        qk: spans_bwd_table(heads, spans, SPANS_BWD_WS, |l| heads * l * l),
        rows64: spans_bwd_table(heads, spans, SPANS_BWD_WS, |l| heads * l),
        rows1: spans_bwd_table(heads, spans, 1, |l| heads * l),
        hd: spans_bwd_table(heads, spans, SPANS_BWD_WS, |l| heads * l * head_dim),
        score_floats: spans.iter().map(|&(_, l)| heads as u64 * l as u64 * l as u64).sum(),
    }
}

/// Table ENTRIES (four `u32` each) the worst case for these limits needs, in
/// the order of [`SpansBwdWork`]'s fields, plus the score-slab floats.
///
/// The worst case is not "every row its own span" for every table: a table
/// counted in score elements peaks when the spans are as LONG as they may be,
/// and one counted per span peaks when they are as short. Both bounds are
/// taken, so a buffer sized from this fits any packing of `cap_rows` rows.
pub fn spans_bwd_capacity(heads: u32, head_dim: u32, cap_rows: u32, max_span: u32) -> ([usize; 4], u64) {
    let (r, m, h, hd) = (cap_rows as u64, max_span as u64, heads as u64, head_dim as u64);
    let cap = |units_total: u64| (units_total.div_ceil(u64::from(SPANS_BWD_WS)) + r) as usize;
    (
        [cap(h * m * r), cap(h * r), (h * r) as usize, cap(h * r * hd)],
        h * m * r,
    )
}

/// Record the whole span-local attention backward as SIX dispatches.
///
/// Same arithmetic as [`chunked_bidir_bwd`] with `chunk == len`: the scores
/// and probabilities are recomputed from the cached `qkv`, then the softmax
/// jacobian, then the three operand gradients. `d_qkv` needs no clear - a
/// span's whole query axis is covered by one dispatch, so the key and value
/// gradients ASSIGN rather than accumulate across chunks.
#[allow(clippy::too_many_arguments)]
pub fn spans_bidir_bwd(
    g: &Gpu,
    ids: &SpansBwdIds,
    heads: u32,
    head_dim: u32,
    d_model: u32,
    qkv: &DeviceBuffer,
    stride: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    d_ctx: &DeviceBuffer,
    d_qkv: &DeviceBuffer,
    scores: &DeviceBuffer,
    probs: &DeviceBuffer,
    d_scores: &DeviceBuffer,
    work: &SpansBwdBufs,
    counts: [u32; 4],
    steps: &mut Vec<Step>,
) {
    let p = |n_wg: u32| [n_wg, heads, head_dim, stride, q_off, k_off, v_off, d_model];
    // Every kernel in this family owns one work item per WORKGROUP, and
    // `counts` is already in that unit.
    let wg = gpu_core::Dispatch::Workgroups;
    let [n_qk, n_rows64, n_rows1, n_hd] = counts;
    steps.push(g.dispatch(ids.scores, &[&work.qk, qkv, scores], &p(n_qk), wg(n_qk)));
    steps.push(g.dispatch(ids.softmax, &[&work.rows64, scores, probs], &p(n_rows64), wg(n_rows64)));
    steps.push(g.dispatch(ids.dscores, &[&work.rows1, d_ctx, qkv, probs, d_scores], &p(n_rows1), wg(n_rows1)));
    steps.push(g.dispatch(ids.dq, &[&work.hd, d_scores, qkv, d_qkv], &p(n_hd), wg(n_hd)));
    steps.push(g.dispatch(ids.dk, &[&work.hd, d_scores, qkv, d_qkv], &p(n_hd), wg(n_hd)));
    steps.push(g.dispatch(ids.dv, &[&work.hd, probs, d_ctx, d_qkv], &p(n_hd), wg(n_hd)));
}

/// Device-side homes for [`SpansBwdWork`]'s four tables, owned by the model
/// because they change only when the spans do.
pub struct SpansBwdBufs {
    pub qk: DeviceBuffer,
    pub rows64: DeviceBuffer,
    pub rows1: DeviceBuffer,
    pub hd: DeviceBuffer,
}

impl SpansBwdBufs {
    /// Upload `w` and return each table's workgroup count, in the order
    /// [`spans_bidir_bwd`] takes them.
    pub fn upload(&self, g: &Gpu, w: &SpansBwdWork) -> [u32; 4] {
        for (buf, t) in [(&self.qk, &w.qk), (&self.rows64, &w.rows64), (&self.rows1, &w.rows1), (&self.hd, &w.hd)] {
            g.write(buf, t);
        }
        [
            (w.qk.len() / 4) as u32,
            (w.rows64.len() / 4) as u32,
            (w.rows1.len() / 4) as u32,
            (w.hd.len() / 4) as u32,
        ]
    }
}

/// Workgroup memory `flash_attn_cross_reg2` needs - the same tiles, hence the
/// same figure, as [`FLASH_REG2_SHARED`]; named separately so a future rung of
/// the cross ladder with different tiles cannot silently inherit this one.
const FLASH_CROSS_REG2_SHARED: u32 = 49152;

/// Query rows one `flash_attn_cross_reg2` workgroup owns (its `BR`), and its
/// thread count. A caller must size its grid from these and never from a `BR`
/// of its own - the same contract [`flash_bidir_variant`] states by returning
/// them.
const FLASH_CROSS_REG2_BR: u32 = 128;
const FLASH_CROSS_REG2_WS: u32 = 256;

/// Whether this device can run [`flash_cross_step`] at all.
///
/// Unlike the bidirectional family there is no ladder yet: `flash_attn_cross_
/// reg2` is the only cross rung in the tree, so the answer is a bool, not a
/// choice. A device that says no keeps whatever materialized
/// scores/softmax/apply trio the caller already had - which is the branch the
/// Cranelift CPU JIT takes (`workgroup_reductions == false`; the kernel needs
/// two top-level barriers where that JIT supports one) and therefore stays the
/// reference definition of the math.
///
/// Pure in its inputs: `caps` comes from `DeviceCaps`, so no backend name is
/// consulted.
pub fn flash_cross_supported(caps: &gpu_core::DeviceCaps) -> bool {
    !no_flash_cross() && caps.workgroup_reductions && caps.max_workgroup_size >= FLASH_CROSS_REG2_WS && caps.workgroup_mem_bytes >= FLASH_CROSS_REG2_SHARED
}

/// [`set_flash_cross`]`(false)` pins cross-attention to the caller's materialized
/// scores/softmax/apply trio - the A/B switch this kernel's speedup was
/// measured with, the way a correctness gate reaches the reference arm on a
/// device that would otherwise always take the fused one, and the fallback if
/// a driver ever mishandles a 48 KiB workgroup allocation.
///
/// Without a switch here an A/B on a capable device compares the fused path
/// against itself and reports a meaningless parity - which looks like evidence
/// and is not.
fn no_flash_cross() -> bool {
    NO_FLASH_CROSS.load(std::sync::atomic::Ordering::Relaxed)
}

static NO_FLASH_CROSS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether text cross-attention may take the fused flash kernel (`true`, the default) or stays on the materialized trio
/// (`false`; the CLI's `--no-flash-cross`). The APPLICATION sets it before it builds models and leaves it: the policy must
/// stay a pure function of its inputs for a given process. Never read from the environment.
pub fn set_flash_cross(on: bool) {
    NO_FLASH_CROSS.store(!on, std::sync::atomic::Ordering::Relaxed);
}

/// The seven layout numbers [`flash_cross_step`] needs beyond the buffers -
/// grouped because q, k and v are three independent operands here, each with
/// its own row width and region offset, and seven more positional `u32`s at
/// the call site is how a stride ends up in an offset slot.
#[derive(Clone, Copy)]
pub struct FlashCrossLayout {
    pub q_stride: u32,
    pub q_off: u32,
    pub k_stride: u32,
    pub k_off: u32,
    pub v_stride: u32,
    pub v_off: u32,
    /// Row width of the output context (`heads*head_dim` for an unsliced
    /// caller).
    pub d_out: u32,
}

/// One fused cross-attention dispatch: `nq` query rows attend `nk` key/value
/// rows out of three SEPARATE buffers, through an online softmax that never
/// materializes the `[heads, nq, nk]` score slab or its probabilities twin.
///
/// This is the cross-attention counterpart of [`flash_bidir_fwd`], and it
/// exists because neither of that family's members can express the shape:
/// they take one fused `[t, 3*d_model]` slab at a single `tcols`, and
/// `flash_attn_causal_gqa` additionally masks `j > i`. A caller with a decoder
/// stream and an encoder memory has two row counts and three buffers.
///
/// Callers MUST gate on [`flash_cross_supported`] and keep their materialized
/// trio as the fallback; `head_dim` ≤ 128. `bsz > 1` is sample-major in all
/// four buffers (q/out at `nq` rows per sample, k/v at `nk`).
///
/// The output is the same `[bsz*nq, d_out]` row-major context the trio's
/// `attn_apply_cross` writes, with the same `1/√head_dim` score scale, so
/// everything downstream is untouched by the choice. It is NOT bit-identical:
/// an online softmax reassociates both the score sum and the value
/// accumulation, so a caller's gate needs a tolerance (and, since the change
/// is a reassociation rather than a rescale, it needs relative L2 as well as
/// cosine - cosine is scale-invariant).
#[allow(clippy::too_many_arguments)]
pub fn flash_cross_step(
    g: &Gpu,
    kind: usize,
    bsz: u32,
    heads: u32,
    head_dim: u32,
    nq: u32,
    nk: u32,
    lay: FlashCrossLayout,
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    ctx: &DeviceBuffer,
) -> Step {
    assert!(head_dim <= 128, "flash_attn_cross: head_dim {head_dim} > 128");
    let nwg = bsz * heads * nq.div_ceil(FLASH_CROSS_REG2_BR);
    g.dispatch(
        kind,
        &[q, k, v, ctx],
        &[bsz, heads, nq, nk, head_dim, lay.q_stride, lay.q_off, lay.k_stride, lay.k_off, lay.v_stride, lay.v_off, lay.d_out],
        gpu_core::Dispatch::Workgroups(nwg),
    )
}

/// The fused relative-position cross-attention's dispatch: `bsz` spans of `nq = nk` rows of a window-partitioned
/// qkv slab attend inside themselves with SAM's decomposed bias added to each scaled score
/// (`flash_attn_cross_relpos.wgsl`). `rel_h`/`rel_w` are the hoisted `q . R` tables of every span at once
/// (`[bsz, heads, nq, kh]` and `[bsz, heads, nq, kw]`, see `RelPos::qr_steps`'s `rel_off`), and the keys of a span
/// are a `kh x kw` grid in row-major order. Gate on [`flash_cross_supported`], like [`flash_cross_step`].
#[allow(clippy::too_many_arguments)]
pub fn flash_cross_relpos_step(
    g: &Gpu,
    kind: usize,
    bsz: u32,
    heads: u32,
    head_dim: u32,
    n: u32,
    grid: (u32, u32),
    lay: FlashCrossLayout,
    qkv: &DeviceBuffer,
    rel_h: &DeviceBuffer,
    rel_w: &DeviceBuffer,
    ctx: &DeviceBuffer,
) -> Step {
    assert!(head_dim <= 128, "flash_attn_cross_relpos: head_dim {head_dim} > 128");
    assert_eq!(n, grid.0 * grid.1, "a span of {n} rows is not a {}x{} key grid", grid.0, grid.1);
    let nwg = bsz * heads * n.div_ceil(FLASH_CROSS_REG2_BR);
    g.dispatch(
        kind,
        &[qkv, qkv, qkv, rel_h, rel_w, ctx],
        &[bsz, heads, n, n, head_dim, lay.q_stride, lay.q_off, lay.k_stride, lay.k_off, lay.v_stride, lay.v_off, lay.d_out, grid.0, grid.1],
        gpu_core::Dispatch::Workgroups(nwg),
    )
}

/// Panic unless every row window the chunked attention entry points are about to bind starts on the storage-binding
/// alignment grain ([`gpu_core::STORAGE_BINDING_OFFSET_ALIGN_BYTES`], 64 words).
///
/// They bind a window of a `[rows, width]` buffer at `row * width` words, for the span start `row0` and every query
/// chunk start `row0 + q0` of `spans` split into `chunk` rows. For arbitrary rows that is aligned exactly when `width`
/// is a multiple of 64 words, which is the documented precondition; a toy-sized model whose windows happen to start on
/// aligned rows (one span from row 0 that fits one chunk, or spans of 16 rows at a width of 48) is legal and stays so.
/// Checking the offsets themselves, once per call, names the width and the row instead of surfacing as the backend's
/// `step_sliced` refusal at whichever recorded step first binds the offset.
pub(crate) fn assert_row_windows_bindable(entry: &str, spans: &[(u32, u32)], chunk: u32, widths: &[(&str, u32)]) {
    let grain_words = gpu_core::STORAGE_BINDING_OFFSET_ALIGN_BYTES / 4;
    for &(row0, len) in spans {
        let chunk_starts = (0..len.max(1)).step_by(chunk.max(1) as usize).map(|q0| row0 + q0);
        for row in std::iter::once(row0).chain(chunk_starts) {
            for &(name, width) in widths {
                let offset = u64::from(row) * u64::from(width);
                assert!(
                    offset % grain_words == 0,
                    "{entry}: the window starting at row {row} binds {name} at word {row} * {width} = {offset}, which is not a multiple of \
                     {grain_words} words ({} bytes, the storage-binding offset alignment); {name} must be a multiple of {grain_words} words \
                     (or every window must start on a row where row * {name} is)",
                    gpu_core::STORAGE_BINDING_OFFSET_ALIGN_BYTES
                );
            }
        }
    }
}

/// Round up to a 64-word (256B) boundary - `step_sliced`'s storage-buffer
/// `BufferBinding` offsets must satisfy `min_storage_buffer_offset_alignment`
/// (256B on the near-universal case), so every per-head/per-segment stride
/// used as an offset multiplier in [`gemm_bidir_fwd`] is padded to this grain.
pub fn pad64(words: u64) -> u64 {
    words.div_ceil(64) * 64
}

/// Kernel indices for GEMM attention (see [`gemm_bidir_fwd`]).
#[derive(Clone, Copy)]
pub struct GemmAttnIds {
    pub head_pack: usize,
    pub head_pack_t: usize,
    pub head_unpack: usize,
    /// `softmax_rows` - workgroup-per-row softmax over the `[H·chunk, len]`
    /// slab (GPU-only; the GEMM path is already gated on cooperative devices).
    pub softmax_rows: usize,
    pub matmul: usize,
    pub matmul_reg: usize,
}

/// Query-chunked bidirectional attention as REAL GEMMs: per-head packed
/// operands drive the register-tiled matmul instead of the naive
/// one-thread-per-score kernels. Measured motivation: at t=8192 the naive
/// trio (and the fused flash kernel - a memory escape hatch, not a fast
/// path) left the card at a low single-digit percent of peak; the same insight
/// already bought the CPU fast paths a large multiple (they route these
/// kernels to the native GEMM).
///
/// Layout: `packs` holds the three per-head-contiguous operands per span -
/// q (scaled by 1/√hd) at 0, k at `len·d_out`, vᵀ at `2·len·d_out` - with
/// GQA replication folded into the pack (`group` reads the NARROW k/v
/// projections; no expanded buffer exists). Scores/probs slabs stay
/// `[H, chunk, len]`; `ctx_pack` collects per-head context, unpacked into
/// the row-major `[rows, d_out]` `ctx` at the end of each span.
///
/// A span's rows start at `row0 * stride` words of `q`, `kv` and `ctx`, which for a narrow model is off the
/// storage-binding grain, so the pack and unpack kernels take that start as their `src_off`/`dst_off` param and bind
/// the whole buffer. Every other view starts at a padded per-head stride plus `q0 * head_dim` for the query chunk
/// starting at row `q0`, which is why a chunk shorter than its span must keep `chunk * head_dim` on the grain.
pub fn gemm_bidir_fwd(
    g: &Gpu,
    k: &GemmAttnIds,
    heads: u32,
    head_dim: u32,
    group: u32,
    q: &DeviceBuffer,
    q_stride: u32,
    kv: (&DeviceBuffer, &DeviceBuffer),
    kv_stride: u32,
    ctx: &DeviceBuffer,
    d_out: u32,
    packs: &DeviceBuffer,
    ctx_pack: &DeviceBuffer,
    scores: &DeviceBuffer,
    probs: &DeviceBuffer,
    spans: &[(u32, u32)],
    chunk: u32,
    force_naive: bool,
    steps: &mut Vec<Step>,
) {
    let hd = head_dim;
    let scale = 1.0 / (hd as f32).sqrt();
    let (kbuf, vbuf) = kv;
    let grain_words = gpu_core::STORAGE_BINDING_OFFSET_ALIGN_BYTES / 4;
    let row_start = |row0: u32, stride: u32| {
        u32::try_from(u64::from(row0) * u64::from(stride)).expect("gemm_bidir_fwd: a span's start word exceeds the u32 kernel param")
    };
    for &(row0, len) in spans {
        assert!(
            chunk >= len || (u64::from(chunk) * u64::from(hd)) % grain_words == 0,
            "gemm_bidir_fwd: query chunks of {chunk} rows of head_dim {hd} start off the storage-binding grain; \
             make chunk * head_dim a multiple of {grain_words} words or cover the {len}-row span in one chunk"
        );
        let hstride = pad64(len as u64 * hd as u64); // padded per-head stride: keeps every h*hstride offset 256B-aligned
        let seg = heads as u64 * hstride; // one pack region, f32 words
        let total = heads * len * hd;
        // Pack q (scale folded), k, vᵀ for this span, read from its first row through the kernels' source offset.
        steps.push(g.step(k.head_pack, &[q, packs], &[len, heads, 1, hd, q_stride, row_start(row0, q_stride), f(scale), hstride as u32], total));
        steps.push(g.step_sliced(
            k.head_pack,
            &[kbuf, packs],
            &[(0, 0), (seg, 0)],
            &[len, heads, group, hd, kv_stride, row_start(row0, kv_stride), f(1.0), hstride as u32],
            total,
        ));
        steps.push(g.step_sliced(
            k.head_pack_t,
            &[vbuf, packs],
            &[(0, 0), (2 * seg, 0)],
            &[len, heads, group, hd, kv_stride, row_start(row0, kv_stride), f(1.0), hstride as u32],
            total,
        ));
        let mut q0 = 0u32;
        while q0 < len {
            let qn = chunk.min(len - q0);
            let sp_stride = pad64(qn as u64 * len as u64); // padded per-head scores/probs stride, same alignment reason
            for h in 0..heads {
                let (mk, mt) = pick_gemm(qn as usize, len as usize, k.matmul, k.matmul_reg, force_naive);
                // scores[h] = q_pack[h][q0..q0+qn] · k_pack[h]ᵀ   ([qn,hd]·[len,hd]ᵀ)
                steps.push(g.dispatch_sliced(
                    mk,
                    &[packs, packs, scores],
                    &[(h as u64 * hstride + q0 as u64 * hd as u64, 0), (seg + h as u64 * hstride, 0), (h as u64 * sp_stride, 0)],
                    &[qn, hd, len],
                    mt,
                ));
            }
            // Per-head softmax: the shared row-softmax kernel only ever sees its own
            // head's contiguous [qn,len] sub-range, so the head-to-head padding gap
            // (needed for the matmul writes above) stays invisible to it.
            for h in 0..heads {
                steps.push(g.dispatch_sliced(k.softmax_rows, &[scores, probs], &[(h as u64 * sp_stride, 0), (h as u64 * sp_stride, 0)], &[qn, len], gpu_core::Dispatch::Workgroups(qn)));
            }
            for h in 0..heads {
                let (mk, mt) = pick_gemm(qn as usize, hd as usize, k.matmul, k.matmul_reg, force_naive);
                // ctx_pack[h][q0..] = probs[h] · V[h]   (A·Bᵀ with B = vᵀ[hd,len])
                steps.push(g.dispatch_sliced(
                    mk,
                    &[probs, packs, ctx_pack],
                    &[(h as u64 * sp_stride, 0), (2 * seg + h as u64 * hstride, 0), (h as u64 * hstride + q0 as u64 * hd as u64, 0)],
                    &[qn, len, hd],
                    mt,
                ));
            }
            q0 += qn;
        }
        // Scatter the span's per-head context back to row-major [len, d_out].
        steps.push(g.step(k.head_unpack, &[ctx_pack, ctx], &[len, heads, hd, d_out, row_start(row0, d_out), hstride as u32], total));
    }
}

/// Kernel indices for the query-chunked bidirectional backward: the cross
/// forward pair recomputes each chunk's scores/probs (nothing T×T is cached),
/// `dscores`/`dq` assign chunk-local rows, and the ACCUMULATING `dk_acc`/
/// `dv_acc` twins sum each chunk's partial contribution (their `acc_flag`
/// uniform assigns on a span's first chunk - no zero-clears to forget).
#[derive(Clone, Copy)]
pub struct CrossBwdIds {
    pub dscores: usize,
    /// `attn_bwd_dscores_cross_rows`, the workgroup-per-query-row twin, when
    /// the model registered it. `None` keeps the reference kernel - see
    /// [`CrossBwdIds::resolve`].
    pub dscores_rows: Option<usize>,
    pub dq: usize,
    pub dk_acc: usize,
    pub dv_acc: usize,
}

impl CrossBwdIds {
    /// Reference indices supplied by the model; the `_rows` twin resolved
    /// **by name** from this handle's pipeline list, exactly as
    /// [`LayerNormIds::resolve`] does it.
    ///
    /// Worth the seam because the reference kernel is the worst-shaped one in
    /// the cross-attention backward: it gives one THREAD the whole
    /// `(j, head_dim)` double loop, and then walks it TWICE - once to form the
    /// softmax jacobian's `dot`, once to use it. A packed encoder dispatches
    /// it once per span per layer at a few hundred threads, which leaves a
    /// large GPU almost entirely idle.
    pub fn resolve(g: &Gpu, dscores: usize, dq: usize, dk_acc: usize, dv_acc: usize) -> CrossBwdIds {
        CrossBwdIds { dscores, dscores_rows: g.kernel_index("attn_bwd_dscores_cross_rows"), dq, dk_acc, dv_acc }
    }
}

/// The embedding-table scatter's kernels: the reference, plus the compact
/// twin when the model registered it.
#[derive(Clone, Copy, Debug)]
pub struct EmbBwdIds {
    pub emb_bwd: usize,
    /// `emb_bwd_uniq`, resolved by name. `None` keeps the reference kernel.
    pub emb_bwd_uniq: Option<usize>,
}

impl EmbBwdIds {
    pub fn resolve(g: &Gpu, emb_bwd: usize) -> EmbBwdIds {
        EmbBwdIds { emb_bwd, emb_bwd_uniq: g.kernel_index("emb_bwd_uniq") }
    }
}

/// The distinct values of `ids`, ascending - the `uniq` list
/// [`emb_bwd_step`] wants.
///
/// Ascending rather than first-seen so the scatter's writes climb the table
/// in address order; the ORDER of the list does not affect the result, since
/// each entry owns a disjoint set of output elements.
pub fn uniq_u32(ids: &[u32]) -> Vec<u32> {
    let mut v = ids.to_vec();
    v.sort_unstable();
    v.dedup();
    v
}

/// One embedding-table scatter: `grad_table[index[n], :] += d_x[n, :]`.
///
/// `uniq` is `(buffer, count)` holding [`uniq_u32`] of the SAME ids that are
/// in `index`. Supplying it lets this dispatch the compact kernel, whose cost
/// is `n_uniq * width * n_rows` instead of `table_rows * width * n_rows` -
/// which on a vocabulary-sized table is the difference between the scatter
/// being the largest kernel in a reverse pass and it being invisible. Pass
/// `None` and the reference kernel runs, unchanged.
///
/// The compact kernel is chosen only when it has strictly less work to do, so
/// a caller that hands over a `uniq` list as long as the table itself is not
/// penalised for it.
///
/// **A `uniq` list missing an id silently drops that row's gradient**, so
/// build it with [`uniq_u32`] and from the same slice that was uploaded to
/// `index` - not from a longer buffer whose tail is stale.
#[allow(clippy::too_many_arguments)]
pub fn emb_bwd_step(
    g: &Gpu,
    k: &EmbBwdIds,
    index: &DeviceBuffer,
    uniq: Option<(&DeviceBuffer, u32)>,
    d_x: &DeviceBuffer,
    grad_table: &DeviceBuffer,
    n_rows: u32,
    width: u32,
    table_rows: u32,
) -> Step {
    match (k.emb_bwd_uniq, uniq) {
        (Some(kern), Some((buf, n_uniq))) if n_uniq < table_rows => {
            g.step(kern, &[index, buf, d_x, grad_table], &[n_rows, width, n_uniq], n_uniq * width)
        }
        _ => g.step(k.emb_bwd, &[index, d_x, grad_table], &[n_rows, width, table_rows], table_rows * width),
    }
}

/// Which cross-attention `d_scores` kernel to dispatch, and the resulting
/// thread count: the cooperative twin where the model registered it and the
/// device can run a workgroup reduction, else the reference.
///
/// Same shape and same policy source as [`ln_variant`] and
/// [`softmax_variant`]. NOT a `gpu_core::upgrade` row, and deliberately: the
/// twin splits the row's `dot` over 64 lanes, so it REASSOCIATES an fp32 sum
/// and its last bits differ. That is a visible seam's job, not an invisible
/// one's (`gpu_core::upgrade`'s own bar #2).
///
/// `rows` is `bsz * n_heads * t_dec`, the reference kernel's own thread count.
pub fn dscores_variant(g: &Gpu, k: &CrossBwdIds, rows: u32, cols: u32) -> (usize, gpu_core::Dispatch) {
    use gpu_core::select::{Dtype, KernelSelector, KernelVariant, Op, OpShape};
    let shape = OpShape { m: rows, n: cols, k: 0, dtype: Dtype::F32 };
    match k.dscores_rows {
        Some(i)
            if gpu_core::select::DefaultSelector.select(Op::AttnBwdDScores, shape, &g.caps())
                == KernelVariant::WorkgroupPerOutput =>
        {
            // One WORKGROUP per row, not `rows * wg_size` threads. The two
            // dispatch the same total, but a cooperative kernel's threads
            // share one output, so only the workgroup count describes it -
            // and `Gpu::step` refuses the raw count rather than letting a
            // caller mean one and write the other.
            (i, gpu_core::Dispatch::Workgroups(rows))
        }
        _ => (k.dscores, gpu_core::Dispatch::Threads(rows)),
    }
}

/// Backward of [`chunked_bidir_fwd`] with per-chunk score/softmax recompute -
/// what makes long-context (8k) training fit the per-binding budget: the
/// transient slabs stay `[heads, chunk, max_span]`. Writes `d_q`/`d_k`/`d_v`
/// into their regions of the fused `d_qkv`.
///
/// `rel` is the adjoint of [`chunked_bidir_fwd`]'s own `rel` - SAME `Option`,
/// SAME loop. Three things about it are load-bearing:
///  * the per-chunk score RECOMPUTE must re-apply the bias, or the softmax it
///    feeds is not the one the forward took;
///  * `d_rel_h`/`d_rel_w` are filled chunk by chunk (chunks partition the query
///    rows, so those two ASSIGN), and only then does the span-level pass run;
///  * that pass ACCUMULATES `dq` onto what `bwd.dq` already assigned, and
///    accumulates the dense-table adjoint across spans - every window of a
///    windowed block shares one table.
///
/// **Alignment:** `d_ctx`, `d_qkv` and `qkv` windows are sliced bindings at `row * d_out` and `row * stride` (the
/// backward kernels have no offset Param for `d_ctx`), so `stride` and `d_out` must be multiples of 64 words; a call
/// that breaks it panics, naming the width (`assert_row_windows_bindable`).
pub fn chunked_bidir_bwd(
    g: &Gpu,
    fwd: &CrossIds,
    km: Option<&KeyMinor>,
    bwd: &CrossBwdIds,
    heads: u32,
    head_dim: u32,
    d_out: u32,
    qkv: &DeviceBuffer,
    stride: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    d_ctx: &DeviceBuffer,
    d_qkv: &DeviceBuffer,
    scores: &DeviceBuffer,
    probs: &DeviceBuffer,
    d_scores: &DeviceBuffer,
    spans: &[(u32, u32)],
    chunk: u32,
    rel: Option<&crate::vit::RelPos>,
    steps: &mut Vec<Step>,
) {
    assert_row_windows_bindable("chunked_bidir_bwd", spans, chunk, &[("stride", stride), ("d_out", d_out)]);
    for (si, &(row0, len)) in spans.iter().enumerate() {
        if let Some(r) = rel {
            r.check_span(len);
            r.qr_steps(g, heads, head_dim, qkv, stride, row0 * stride + q_off, (r.rel_h, r.rel_w), (0, 0), 1, steps);
        }
        let kv_row_off = row0 as u64 * stride as u64;
        if let Some(km) = km {
            // Once per span, outside the chunk loop - see [`KeyMinor`].
            steps.push(key_minor_step(g, km, d_out, qkv, (kv_row_off, 0), stride, k_off, len));
        }
        let mut q0 = 0u32;
        while q0 < len {
            let qn = chunk.min(len - q0);
            let q_row_off = (row0 + q0) as u64 * stride as u64;
            let dc_off = (row0 + q0) as u64 * d_out as u64;
            let p_qk = [1, heads, qn, len, head_dim, stride, stride, q_off, k_off];
            let p_v = [1, heads, qn, len, head_dim, stride, v_off, d_out];
            // Recompute this chunk's scores + probs from the cached qkv.
            let sa = CrossScoreArgs { heads, head_dim, q_stride: stride, q_off, kv_stride: stride, k_off, qn, kn: len };
            steps.push(cross_scores_step(g, fwd, km, sa, qkv, (q_row_off, 0), qkv, (kv_row_off, 0), scores));
            if let Some(r) = rel {
                steps.push(r.add_step(g, heads, qn, len, q0, scores));
            }
            steps.push(g.step(fwd.softmax, &[scores, probs], &[1, heads, qn, len], heads * qn));
            // Softmax jacobian → d_scores (chunk-local).
            let (dsc_k, dsc_t) = dscores_variant(g, bwd, heads * qn, len);
            steps.push(g.dispatch_sliced(
                dsc_k,
                &[d_ctx, qkv, probs, d_scores],
                &[(dc_off, 0), (kv_row_off, 0), (0, 0), (0, 0)],
                &p_v,
                dsc_t,
            ));
            // d_q: chunk rows only (disjoint - plain assign into the q region).
            steps.push(g.step_sliced(
                bwd.dq,
                &[d_scores, qkv, d_qkv],
                &[(0, 0), (kv_row_off, 0), (q_row_off, 0)],
                &p_qk,
                heads * qn * head_dim,
            ));
            // d_k / d_v: sums over ALL queries - accumulate across chunks.
            let acc = u32::from(q0 > 0);
            let mut p_qk_acc = [0u32; 10];
            p_qk_acc[..9].copy_from_slice(&p_qk);
            p_qk_acc[9] = acc;
            steps.push(g.step_sliced(
                bwd.dk_acc,
                &[d_scores, qkv, d_qkv],
                &[(0, 0), (q_row_off, 0), (kv_row_off, 0)],
                &p_qk_acc,
                heads * len * head_dim,
            ));
            let mut p_v_acc = [0u32; 9];
            p_v_acc[..8].copy_from_slice(&p_v);
            p_v_acc[8] = acc;
            steps.push(g.step_sliced(
                bwd.dv_acc,
                &[probs, d_ctx, d_qkv],
                &[(0, 0), (dc_off, 0), (kv_row_off, 0)],
                &p_v_acc,
                heads * len * head_dim,
            ));
            // The bias is purely ADDITIVE, so d(bias) == d_scores exactly: the
            // two intermediates' adjoints are partial sums of this same slab.
            if let Some(r) = rel {
                r.drel_steps(g, heads, qn, len, q0, d_scores, steps);
            }
            q0 += qn;
        }
        // Span-level: dq (accumulating onto what `bwd.dq` assigned above) and
        // the dense-table adjoint (accumulating across spans).
        if let Some(r) = rel {
            let acc = si > 0 || r.bwd.as_ref().is_some_and(|b| b.acc0);
            r.span_bwd_steps(g, heads, head_dim, qkv, d_qkv, stride, row0 * stride + q_off, acc, steps);
        }
    }
}

/// GQA→MHA head replication into a fused-buffer region: dst head `ho` copies
/// src head `ho/group` (`repeat_kv` layout). `group == 1` is a strided copy -
/// the same dispatch places q. `src` is `[rows, (heads_out/group)*hd]`.
pub fn kv_expand_fwd(
    g: &Gpu,
    idx: usize,
    src: &DeviceBuffer,
    dst: &DeviceBuffer,
    rows: u32,
    heads_out: u32,
    group: u32,
    hd: u32,
    dst_stride: u32,
    dst_off: u32,
) -> Step {
    let src_stride = heads_out / group * hd;
    g.step(idx, &[src, dst], &[rows, heads_out, group, hd, src_stride, dst_stride, dst_off], rows * heads_out * hd)
}

/// Adjoint of [`kv_expand_fwd`]: group-sums the region grad back to the
/// narrow projection grad (overwrites `d_src`).
pub fn kv_expand_bwd(
    g: &Gpu,
    idx: usize,
    d_dst: &DeviceBuffer,
    d_src: &DeviceBuffer,
    rows: u32,
    heads_out: u32,
    group: u32,
    hd: u32,
    dst_stride: u32,
    dst_off: u32,
) -> Step {
    let src_stride = heads_out / group * hd;
    g.step(idx, &[d_dst, d_src], &[rows, heads_out, group, hd, src_stride, dst_stride, dst_off], rows * (heads_out / group) * hd)
}

/// RMSNorm forward on the per-element `rmsnorm` kernel at pipeline slot `idx`,
/// for a model that keeps its own kernel table rather than a [`KernelIds`]
/// (no cooperative-variant selection - that is [`rmsnorm_fwd`]'s seam).
pub fn rmsnorm_fwd_at(g: &Gpu, idx: usize, x: &DeviceBuffer, w: &DeviceBuffer, out: &DeviceBuffer, dim: u32, rows: u32, eps: f32) -> Step {
    g.step(idx, &[x, w, out], &[dim, rows, f(eps)], rows)
}

/// `(kernel index, dispatch threads)` for one RMSNorm - the RMSNorm twin of
/// `ln_variant`: the cooperative workgroup-per-row kernel (`rmsnorm_rows`,
/// measured a win at *every* row width, widest where rows are narrow, because
/// the per-element kernel's one-thread-per-row layout is uncoalesced) where the
/// model registered it and the device can run a workgroup reduction, else the
/// per-element reference (`rmsnorm`). `coop` is the twin the model registered, or `None` to take the one the `Gpu`
/// carries beside its `rmsnorm` ([`Gpu::twin_of`]): the handle appends `rmsnorm_rows` itself, so a model that never
/// listed it still gets the coalesced kernel and only the capability gate (or `--no-kernel-upgrade`) keeps the reference.
///
/// Both variants take the same buffers `[x, w, out]` and the same Params
/// `[d, rows, eps]`, so only the index and the thread count change - which is
/// why this returns them instead of building the `Step`: callers bind whole
/// buffers (`Gpu::step`) or slices (`Gpu::step_sliced`) and both must share one
/// selection rule.
///
/// The shared layout is now true of every RMSNorm kernel by construction:
/// `rmsnorm` used to hardcode 1e-6 and ignore the third word, so a model with
/// any other epsilon normalized differently depending on which variant the
/// DEVICE selected (measured a visible relative divergence for an `f32::EPSILON`
/// model between a backend with workgroup reductions and one without).
///
/// The policy itself lives in `backend_api::select`
/// (`Op::RmsNorm`) keyed on `DeviceCaps`, never on a backend name; the `*_rows`
/// kernels are `@workgroup_size(64)`, at or below the WebGPU floor of 256, so
/// no `max_workgroup_size` gate is needed on top of it.
pub fn rms_variant(g: &Gpu, reference: usize, coop: Option<usize>, rows: u32, d: u32) -> (usize, gpu_core::Dispatch) {
    use gpu_core::select::{Dtype, KernelSelector, KernelVariant, Op, OpShape};
    let shape = OpShape { m: rows, n: d, k: 0, dtype: Dtype::F32 };
    let coop = coop.or_else(|| g.twin_of(reference));
    match coop {
        Some(i)
            if gpu_core::select::DefaultSelector.select(Op::RmsNorm, shape, &g.caps())
                == KernelVariant::WorkgroupPerOutput =>
        {
            // One workgroup per row, counted in ROWS: the cooperative kernel's
            // own workgroup size is the device's to apply, not this seam's.
            (i, gpu_core::Dispatch::Workgroups(rows))
        }
        _ => (reference, gpu_core::Dispatch::Threads(rows)),
    }
}

/// Whether an RMSNorm of `rows` rows of `d` dispatched through [`rmsnorm_fwd`] on `g` runs the cooperative twin
/// (`rmsnorm_rows`) rather than the per-element `rmsnorm`: [`rms_variant`]'s choice for the handle's registered `rmsnorm`.
/// A fused kernel that promises the chain's bits reproduces the cooperative reduction and asks here whether the chain
/// takes it. `true` where `rmsnorm` is not registered: such a handle runs no chain the fused kernel could disagree with.
pub fn rms_rows_selected(g: &Gpu, rows: u32, d: u32) -> bool {
    g.kernel_index("rmsnorm").is_none_or(|reference| rms_variant(g, reference, None, rows, d).0 != reference)
}

/// Gate for a model that has just registered [`KernelIds::rmsnorm_rows`]:
/// assert the seam computes the reference normalization at every `(rows, dim)`
/// its own tapes dispatch one at.
///
/// Adopting `rmsnorm_rows` is a THROUGHPUT change to a kernel that is not
/// bit-identical to the one it replaces (64 partial sums fold in a different
/// order, agreeing to ~3e-6), so every adopting model owes a numerical gate.
/// The reference is a HOST one - [`crate::hostmath::rmsnorm_rows`], written to
/// match `rmsnorm.wgsl`'s reduction and epsilon placement exactly. Comparing
/// the two device kernels to each other would pass if both were wrong the same
/// way.
///
/// It lives here, next to the seam, because five models adopted it in one pass
/// and five byte-identical copies of this comparison is how a tolerance drifts.
/// Same "a production module can carry the one test helper for the thing it
/// implements" convention as `gpu_core::testgpu`.
///
/// `shapes` are `(rows, dim, what)`; `what` names the dispatch site so a
/// failure says which tape broke, not just which number.
pub fn assert_rmsnorm_variant_agrees(g: &Gpu, ids: &KernelIds, eps: f32, shapes: &[(u32, u32, &str)]) {
    // The kernels differ only in reduction ORDER over the same `dim` squares,
    // so the error is O(sqrt(dim) * eps) on a sum whose scale is `dim`;
    // `rmsnorm_rows`'s own header records 3.3e-6 max_abs over a wide sweep.
    // TIGHT on purpose: a real defect (a wrong eps, a missed tail element, a
    // mis-strided row) moves the answer by orders of magnitude more.
    const TOL: f32 = 2e-5;
    assert!(!shapes.is_empty(), "no shapes given, so this gate would pass vacuously");

    for &(rows, dim, what) in shapes {
        let (rows_u, dim_u) = (rows as usize, dim as usize);
        // Deterministic, no RNG (engine convention), and scaled well away from
        // 1.0 so a dropped `eps` or a wrong element count cannot hide inside a
        // coincidentally-unit normalization.
        let x: Vec<f32> = (0..rows_u * dim_u).map(|i| 3.0 * (i as f32 * 0.7 + 0.1).sin()).collect();
        let w: Vec<f32> = (0..dim_u).map(|i| 0.5 * (i as f32 * 0.31 + 0.2).cos()).collect();
        let want = crate::hostmath::rmsnorm_rows(&x, &w, rows_u, dim_u, eps);

        let xb = g.storage_init("rms_agree_x", &x);
        let wb = g.storage_init("rms_agree_w", &w);
        let ob = g.storage((rows_u * dim_u) as u64);
        g.submit(&[], &[rmsnorm_fwd(g, ids, &xb, &wb, &ob, dim, rows, eps)]);
        let got = g.read(&ob, rows_u * dim_u);

        assert!(got.iter().all(|v| v.is_finite()), "{what} ({rows}x{dim}): produced a non-finite value");
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
        let e = got.iter().zip(&want).fold(0.0f32, |m, (a, b)| m.max((a - b).abs())) / scale;
        assert!(e <= TOL, "{what} ({rows}x{dim}): relative error {e:e} exceeds {TOL:e}");
    }
}

/// [`rmsnorm_bwd`]'s backward-x twin of [`assert_rmsnorm_variant_agrees`]:
/// assert the seam computes the reference `dx` at every `(rows, dim)` its own
/// tapes dispatch one at, whichever kernel it selects.
///
/// Same reasons as the forward gate: `rmsnorm_dx_rows` folds its two row
/// reductions in a different order than `rmsnorm_dx`'s single-threaded loop,
/// so the two agree to floating-point rounding, not to the bit, and the
/// reference is a HOST one - [`crate::hostmath::rmsnorm_dx_rows`] - never the
/// two device kernels compared to each other.
///
/// `shapes` are `(rows, dim, what)`; `what` names the dispatch site so a
/// failure says which tape broke, not just which number.
pub fn assert_rmsnorm_dx_variant_agrees(g: &Gpu, ids: &KernelIds, eps: f32, shapes: &[(u32, u32, &str)]) {
    // Same tolerance and reasoning as `assert_rmsnorm_variant_agrees`: the
    // error is O(sqrt(dim) * eps) on a sum whose scale is `dim`, so this stays
    // tight enough that a real defect (wrong eps, a missed tail element, a
    // mis-strided row) moves the answer by orders of magnitude more.
    const TOL: f32 = 2e-5;
    assert!(!shapes.is_empty(), "no shapes given, so this gate would pass vacuously");

    for &(rows, dim, what) in shapes {
        let (rows_u, dim_u) = (rows as usize, dim as usize);
        let x: Vec<f32> = (0..rows_u * dim_u).map(|i| 3.0 * (i as f32 * 0.7 + 0.1).sin()).collect();
        let w: Vec<f32> = (0..dim_u).map(|i| 0.5 * (i as f32 * 0.31 + 0.2).cos()).collect();
        let dy: Vec<f32> = (0..rows_u * dim_u).map(|i| 0.4 * (i as f32 * 1.1 + 0.5).sin()).collect();
        let want = crate::hostmath::rmsnorm_dx_rows(&x, &w, &dy, rows_u, dim_u, eps);

        let xb = g.storage_init("rms_dx_agree_x", &x);
        let wb = g.storage_init("rms_dx_agree_w", &w);
        let dyb = g.storage_init("rms_dx_agree_dy", &dy);
        let dxb = g.storage((rows_u * dim_u) as u64);
        let inv = g.storage(rows_u as u64);
        g.submit(&[], &rmsnorm_bwd(g, ids, &xb, &wb, &dyb, &dxb, &inv, None, dim, rows, eps));
        let got = g.read(&dxb, rows_u * dim_u);

        assert!(got.iter().all(|v| v.is_finite()), "{what} ({rows}x{dim}): produced a non-finite value");
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
        let e = got.iter().zip(&want).fold(0.0f32, |m, (a, b)| m.max((a - b).abs())) / scale;
        assert!(e <= TOL, "{what} ({rows}x{dim}): relative error {e:e} exceeds {TOL:e}");
    }
}

/// [`rmsnorm_bwd`] over explicit pipeline slots (`rms_inv`, `rmsnorm_dw`,
/// `rmsnorm_dx`) for a model that keeps its own kernel table: input grad
/// always, gain grad only when `gw` is `Some` (the dw kernel is eps-free - eps
/// enters through the per-row inverse).
pub fn rmsnorm_bwd_at(
    g: &Gpu,
    inv_idx: usize,
    dw_idx: usize,
    dx_idx: usize,
    x: &DeviceBuffer,
    w: &DeviceBuffer,
    dy: &DeviceBuffer,
    dx: &DeviceBuffer,
    inv: &DeviceBuffer,
    gw: Option<&DeviceBuffer>,
    dim: u32,
    rows: u32,
    eps: f32,
) -> Vec<Step> {
    let mut s = Vec::new();
    if let Some(gw) = gw {
        s.push(g.step(inv_idx, &[x, inv], &[dim, rows, f(eps)], rows));
        s.push(g.step(dw_idx, &[dy, x, inv, gw], &[dim, rows], dim));
    }
    s.push(g.step(dx_idx, &[x, w, dy, dx], &[dim, rows, f(eps)], rows));
    s
}

/// LayerNorm kernel indices, with the workgroup-per-row variants **optional**
/// so a model can adopt them one at a time (and a model that has not registered
/// them keeps working unchanged). Added alongside [`KernelIds`] rather than
/// inside it, so no existing struct literal has to change.
///
/// The per-element kernels (`layernorm`, `ln_stats`, `layernorm_dx`) give
/// thread *t* row *t*: a warp's 32 loads are `d_model` floats apart, so each
/// 32-byte sector fetched serves one useful float. `layernorm_dx` walks its row
/// four times that way. The `*_rows` kernels give a whole 64-thread workgroup
/// to one row and are coalesced by construction - measured faster across
/// d_model 768-3072 x 512-2048 rows (`brain-gpu-core`'s `bench_layernorm`,
/// which is what to re-run on another card), winning at every shape including
/// the 1-row decode case.
#[derive(Clone, Copy)]
pub struct LayerNormIds {
    pub layernorm: usize,
    pub layernorm_rows: Option<usize>,
    pub ln_stats: usize,
    pub ln_stats_rows: Option<usize>,
    pub layernorm_dx: usize,
    pub layernorm_dx_rows: Option<usize>,
}

impl LayerNormIds {
    /// Reference indices supplied by the model; the `*_rows` variants resolved
    /// **by name** from this handle's pipeline list.
    ///
    /// The `Gpu` appends `layernorm_rows` / `ln_stats_rows` / `layernorm_dx_rows`
    /// beside the canonical reference kernels a model registered, so a model
    /// adopts the coalesced kernels without listing them and without every
    /// `KernelIds`-style struct literal in the workspace growing a field. A
    /// handle that carries no twin (the CPU JIT) resolves them to `None`. A
    /// model with its own fixed indices should build the struct literally
    /// instead (cheaper, and the indices stay greppable).
    pub fn resolve(g: &Gpu, layernorm: usize, ln_stats: usize, layernorm_dx: usize) -> LayerNormIds {
        LayerNormIds {
            layernorm,
            layernorm_rows: g.kernel_index("layernorm_rows"),
            ln_stats,
            ln_stats_rows: g.kernel_index("ln_stats_rows"),
            layernorm_dx,
            layernorm_dx_rows: g.kernel_index("layernorm_dx_rows"),
        }
    }

    /// [`LayerNormIds::resolve`] for a forward-only path: the LN backward
    /// helpers are never dispatched, so their slots mirror the forward kernel.
    pub fn resolve_fwd(g: &Gpu, layernorm: usize) -> LayerNormIds {
        LayerNormIds {
            layernorm,
            layernorm_rows: g.kernel_index("layernorm_rows"),
            ln_stats: layernorm,
            ln_stats_rows: None,
            layernorm_dx: layernorm,
            layernorm_dx_rows: None,
        }
    }
}

/// `(kernel index, dispatch threads)` for one LayerNorm-family op: the
/// cooperative kernel where the model registered it and the device can run a
/// workgroup reduction, else the reference.
///
/// `coop` is the twin the model registered, or `None` to take the one the `Gpu` carries beside the reference
/// ([`Gpu::twin_of`]); the handle appends the LayerNorm family's `_rows` kernels itself.
///
/// The policy itself lives in `backend_api::select` (`Op::LayerNorm`) and is
/// keyed on `DeviceCaps`, never a backend name. The `*_rows` kernels are
/// `@workgroup_size(64)` - at or below the WebGPU floor of 256 - so no
/// `max_workgroup_size` gate is needed on top of it.
///
/// Public for the same reason [`gemm_variant`] returns indices rather than a
/// `Step`: [`layernorm_fwd`] and friends bind whole buffers (`Gpu::step`), while
/// the DiT forwards normalise a ROW RANGE of a joint slab and must bind
/// sub-ranges (`Gpu::step_sliced`). Both shapes have to share ONE selection
/// rule - a second copy is a place a model silently keeps the slow kernel,
/// the most expensive class of defect there is.
pub fn ln_variant(g: &Gpu, reference: usize, coop: Option<usize>, rows: u32, d: u32) -> (usize, gpu_core::Dispatch) {
    use gpu_core::select::{Dtype, KernelSelector, KernelVariant, Op, OpShape};
    let shape = OpShape { m: rows, n: d, k: 0, dtype: Dtype::F32 };
    let coop = coop.or_else(|| g.twin_of(reference));
    match coop {
        Some(i)
            if gpu_core::select::DefaultSelector.select(Op::LayerNorm, shape, &g.caps())
                == KernelVariant::WorkgroupPerOutput =>
        {
            // One workgroup per row; the `* 64` this used to carry was a copy
            // of the `*_rows` kernels' `@workgroup_size` living at the seam.
            (i, gpu_core::Dispatch::Workgroups(rows))
        }
        _ => (reference, gpu_core::Dispatch::Threads(rows)),
    }
}

/// Which softmax kernel to dispatch (`softmax_rows` vs a caller-supplied
/// reference - `attn_softmax`/`decode_softmax`/`attn_softmax_{cross,bidir}`,
/// whichever shape the caller needs) and the resulting thread count. Same
/// shape as [`rms_variant`]/[`ln_variant`]: `coop` is `None` when the caller
/// never registered `softmax_rows` at all (walks straight to `reference`,
/// same as a model with no GEMV kernel falling through `Op::MatMul`'s head),
/// and the policy itself lives in `backend_api::select` (`Op::Softmax`),
/// keyed on `DeviceCaps`, never a backend name or an ad-hoc
/// `caps.workgroup_reductions` check at the call site - two of which
/// (`wan::block::Sel::new`, `ltxv::block::attn_softmax`) had independently
/// reimplemented this exact rule before this seam existed.
///
/// `rows` is the caller's own row count (`n_heads * query_positions`, or
/// `batch * n_heads` for a decode step - whatever the reference kernel's
/// own `Params` already uses), `cols` is the key axis being softmaxed over.
/// `softmax_rows.wgsl` is `@workgroup_size(64)`, at or below the WebGPU
/// floor, so no `max_workgroup_size` gate is needed on top of the seam.
pub fn softmax_variant(g: &Gpu, reference: usize, coop: Option<usize>, rows: u32, cols: u32) -> (usize, gpu_core::Dispatch) {
    use gpu_core::select::{Dtype, KernelSelector, KernelVariant, Op, OpShape};
    let shape = OpShape { m: rows, n: cols, k: 0, dtype: Dtype::F32 };
    match coop {
        Some(i)
            if gpu_core::select::DefaultSelector.select(Op::Softmax, shape, &g.caps())
                == KernelVariant::WorkgroupPerOutput =>
        {
            // `softmax_rows` gives one workgroup one row.
            (i, gpu_core::Dispatch::Workgroups(rows))
        }
        _ => (reference, gpu_core::Dispatch::Threads(rows)),
    }
}

/// Scores one `paged_decode_scores_wg` workgroup computes - `64 / LPS` in
/// that kernel's own header. A kernel-contract constant, not a model choice:
/// [`paged_scores_variant`] is the only caller and must match the WGSL
/// exactly, or the dispatch covers the wrong number of scores.
pub const PAGED_SCORES_PER_WORKGROUP: u32 = 16;

/// Which paged-attention decode SCORES kernel to dispatch
/// (`paged_decode_scores_wg` vs a caller-supplied reference -
/// `paged_decode_scores_batched`) and the resulting thread count. `coop` is
/// `None` when the caller never registered `paged_decode_scores_wg` at all
/// (walks straight to `reference`), same convention as
/// [`rms_variant`]/[`ln_variant`]/[`softmax_variant`] - but the thread-count
/// formula differs from those three: the cooperative kernel does not own
/// one row per workgroup, it owns [`PAGED_SCORES_PER_WORKGROUP`] scores per
/// workgroup, so this takes the TOTAL score count (`batch * n_heads`) and
/// the key axis (`cap`) rather than a plain row count, and computes the
/// dispatch accordingly. The policy itself lives in `backend_api::select`
/// (`Op::PagedAttention`), keyed on `DeviceCaps`, never an ad-hoc
/// `caps.workgroup_reductions` check at the call site -
/// `qwen3::serve::Engine::run_batched`'s own scores dispatch had
/// independently reimplemented exactly this rule before this seam existed.
///
/// Only the F32 tier is expressed here (this Op's `Dtype::I8` arm has no
/// cooperative sibling at all, and no capability gate either - see
/// `Op::PagedAttention`'s doc: unlike `Op::MatMul`'s DP4A-bound packed
/// GEMMs, the packed-int8 KV kernels are plain scalar WGSL, portable to
/// every backend); a caller dispatching the packed-int8 KV trio always
/// uses it unconditionally, with no `*_variant` seam needed on that side.
pub fn paged_scores_variant(g: &Gpu, reference: usize, coop: Option<usize>, batch_heads: u32, cap: u32) -> (usize, gpu_core::Dispatch) {
    paged_scores_variant_chosen_at(g, reference, coop, batch_heads, batch_heads, cap)
}

/// [`paged_scores_variant`] with the kernel chosen as for `chosen_at` (batch x heads) rows and the dispatch sized for
/// `batch_heads`: a batch-invariant caller chooses as for one sequence's heads at every batch size.
pub fn paged_scores_variant_chosen_at(g: &Gpu, reference: usize, coop: Option<usize>, chosen_at: u32, batch_heads: u32, cap: u32) -> (usize, gpu_core::Dispatch) {
    use gpu_core::select::{Dtype, KernelSelector, KernelVariant, Op, OpShape};
    let shape = OpShape { m: chosen_at, n: cap, k: 0, dtype: Dtype::F32 };
    let total = batch_heads.saturating_mul(cap);
    match coop {
        Some(i)
            if gpu_core::select::DefaultSelector.select(Op::PagedAttention, shape, &g.caps())
                == KernelVariant::WorkgroupPerOutput =>
        {
            // Workgroups, not threads: this kernel owns
            // `PAGED_SCORES_PER_WORKGROUP` scores per workgroup, so the count
            // of workgroups is the only figure this seam can state without
            // also restating the kernel's `@workgroup_size`.
            (i, gpu_core::Dispatch::Workgroups(total.div_ceil(PAGED_SCORES_PER_WORKGROUP)))
        }
        _ => (reference, gpu_core::Dispatch::Threads(total)),
    }
}

/// Whether `Op::PagedAttentionFused`'s selector picks the single fused
/// paged-attention dispatch over the multi-stage triad for this regime
/// (`causal_chunk`: prefill's single-sequence causal chunks vs decode's
/// independent-sequence rows - the two are different physical kernels the
/// selector's shape alone cannot tell apart, see that Op's own doc), KV
/// storage dtype, and `head_dim` (M2.6: the fused kernel is a separate WGSL
/// file per head_dim - `paged_flash_prefill` at 128, `paged_flash_prefill_
/// hd256` at 256 - so a caller at a head_dim neither exists for must NOT get
/// `true` here). Factored out of `qwen3::serve::Engine::run_batched_steps`
/// as its own free function - not inlined there - so that function's own
/// source never contains the literal identifier `KernelVariant`
/// (`qwen3/tests/no_kernel_names.rs`'s own gate bans exactly that, the same
/// reason `paged_scores_variant` above already lives here rather than in
/// `run_batched_steps` itself). `head_dim` is a genuine parameter, not
/// inferred, because this function has no model config to read it from -
/// every caller must pass its own real head_dim explicitly.
///
/// `bsz`: the selector's decode arm (`k = 0`, `shape.m`) is gated on the REAL
/// per-dispatch batch size at the F32 tier, whose split-key win only holds at
/// `batch == 1` (`Op::PagedAttentionFused`'s own doc has the measured A/B);
/// the I8 tier's batched kernel does not depend on it. A `causal_chunk = true`
/// caller may pass any value here (prefill's arm ignores `m`); a
/// `causal_chunk = false` (decode) caller MUST pass its own real batch size,
/// not a cached/sentinel one - decode's availability is not a load-time
/// constant for every tier.
pub fn paged_attention_fused(g: &Gpu, causal_chunk: bool, kv_int8: bool, head_dim: u32, bsz: u32) -> bool {
    paged_attention_fused_on(&g.caps(), causal_chunk, kv_int8, head_dim, bsz)
}

/// [`paged_attention_fused`] for a device described by its capabilities alone,
/// for planners that size memory before a device exists. One implementation,
/// so the plan and the dispatch cannot disagree.
pub fn paged_attention_fused_on(caps: &gpu_core::DeviceCaps, causal_chunk: bool, kv_int8: bool, head_dim: u32, bsz: u32) -> bool {
    use gpu_core::select::{Dtype, KernelSelector, KernelVariant, Op, OpShape};
    let dtype = if kv_int8 { Dtype::I8 } else { Dtype::F32 };
    let shape = OpShape { m: bsz, n: head_dim, k: causal_chunk as u32, dtype };
    gpu_core::select::DefaultSelector.select(Op::PagedAttentionFused, shape, caps) == KernelVariant::FusedFlash
}

/// LayerNorm forward: `y = (x-mean)/sqrt(var+eps) * gamma + beta` over `rows`
/// rows of `d` elements. Same math and Params either variant.
pub fn layernorm_fwd(
    g: &Gpu,
    k: &LayerNormIds,
    x: &DeviceBuffer,
    gamma: &DeviceBuffer,
    beta: &DeviceBuffer,
    out: &DeviceBuffer,
    d: u32,
    rows: u32,
    eps: f32,
) -> Step {
    let (kind, grid) = ln_variant(g, k.layernorm, k.layernorm_rows, rows, d);
    g.dispatch(kind, &[x, gamma, beta, out], &[d, rows, f(eps)], grid)
}

/// LayerNorm forward, WEIGHT-ONLY: `y = (x-mean)/sqrt(var+eps) * gamma`, no
/// bias term at all (not a biased LayerNorm riding a zeroed `beta` buffer -
/// `layernorm_nobias.wgsl` never allocates one). For architectures whose
/// `norm_bias: false` (ModernBERT/`brain-modernbert` today) means there is no
/// bias tensor in the checkpoint to load in the first place.
///
/// `kernel` is the caller's own `layernorm_nobias` pipeline index - no
/// `LayerNormIds`-style cooperative-variant seam yet, since the first adopter
/// (`crates/modernbert`) has no need for one at its current row counts; add
/// one here (mirroring [`ln_variant`]) if a future caller does.
pub fn layernorm_nobias_fwd(g: &Gpu, kernel: usize, x: &DeviceBuffer, gamma: &DeviceBuffer, out: &DeviceBuffer, d: u32, rows: u32, eps: f32) -> Step {
    g.step(kernel, &[x, gamma, out], &[d, rows, f(eps)], rows)
}

/// Per-row `mean` + `1/sqrt(var+eps)` (feeds `layernorm_dgamma`).
pub fn ln_stats_fwd(
    g: &Gpu,
    k: &LayerNormIds,
    x: &DeviceBuffer,
    mean: &DeviceBuffer,
    inv: &DeviceBuffer,
    d: u32,
    rows: u32,
    eps: f32,
) -> Step {
    let (kind, grid) = ln_variant(g, k.ln_stats, k.ln_stats_rows, rows, d);
    g.dispatch(kind, &[x, mean, inv], &[d, rows, f(eps)], grid)
}

/// LayerNorm backward w.r.t. `x` (mean/inv recomputed from `x`).
pub fn layernorm_dx_bwd(
    g: &Gpu,
    k: &LayerNormIds,
    x: &DeviceBuffer,
    gamma: &DeviceBuffer,
    dy: &DeviceBuffer,
    dx: &DeviceBuffer,
    d: u32,
    rows: u32,
    eps: f32,
) -> Step {
    let (kind, grid) = ln_variant(g, k.layernorm_dx, k.layernorm_dx_rows, rows, d);
    g.dispatch(kind, &[x, gamma, dy, dx], &[d, rows, f(eps)], grid)
}

/// Fallback per-binding budget (f32 words) for tiling an embedding / lm_head
/// over vocab, used only when the device's real limit is not available.
///
/// ~96 MiB, chosen for the smallest limit brain has met (128 MB on Mesa-GL).
/// [`set_tile_budget_words`] overrides everything (e.g. tiny, to force tiling in
/// tests).
pub const TILE_BUDGET_WORDS: u64 = 24 * 1024 * 1024;

/// Safety margin on the device's reported binding limit. The tiling rule sizes
/// the *weight* slice; the same dispatch also binds the logits and the hidden
/// state, so it does not spend the whole limit on one operand.
const TILE_BUDGET_FRACTION: u64 = 2;

pub fn tile_budget_words() -> u64 {
    forced_tile_budget_words().unwrap_or(TILE_BUDGET_WORDS)
}

static TILE_BUDGET_OVERRIDE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Force the tile budget of every device to `words`, process-wide (`None` restores the queried budgets): a test that
/// must reach the tiled paths on a device that would never tile, or an operator holding bindings small. Set before models
/// are built; [`with_tile_budget_words`] is the thread-scoped form a test suite running models side by side needs. Never
/// read from the environment.
pub fn set_tile_budget_words(words: Option<u64>) {
    TILE_BUDGET_OVERRIDE.store(words.filter(|&w| w > 0).unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
}

/// The budget a [`with_tile_budget_words`] scope or [`set_tile_budget_words`] forces, the scope first.
fn forced_tile_budget_words() -> Option<u64> {
    TILE_BUDGET_SCOPE.with(std::cell::Cell::get).or_else(|| Some(TILE_BUDGET_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed)).filter(|&w| w > 0))
}

/// The largest budget [`tile_budget_words_for`] can return on any device: a
/// storage binding's size is a `u32` byte count in both Vulkan and WebGPU. For
/// a pre-flight estimate made before a device exists, where an upper bound is
/// the safe side.
pub fn tile_budget_words_upper_bound() -> u64 {
    if let Some(w) = forced_tile_budget_words() {
        return w;
    }
    (u32::MAX as u64 / TILE_BUDGET_FRACTION / 4).max(TILE_BUDGET_WORDS)
}

thread_local! {
    static TILE_BUDGET_SCOPE: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Run `build` with the tile budget of the devices it builds on forced to
/// `words`, for this thread only: a model built inside it tiles its LM head
/// and weights as a small device would. The process-wide
/// [`set_tile_budget_words`] does the same for every thread, which a test
/// suite running models side by side cannot use. Scopes nest.
pub fn with_tile_budget_words<R>(words: u64, build: impl FnOnce() -> R) -> R {
    struct Restore(Option<u64>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TILE_BUDGET_SCOPE.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(TILE_BUDGET_SCOPE.with(|s| s.replace(Some(words))));
    build()
}

/// The budget for `gpu`, from its **queried** max storage-binding size.
///
/// The constant above is a floor for an unknown device, and using it on a known
/// one was expensive: a P40 reports 2047 MiB, so the fixed ~96 MiB tiled 21×
/// more finely than necessary. On Qwen3-0.6B that split the tied 151936×1024
/// head into **7 tiles**, and the caller only routes to the register-tiled GEMM
/// when the vocab collapses to ONE (a tiled head has to use `matmul_tile`, the
/// naive kernel). Measured: that head was nearly the entire T=512 prefill and
/// ran at a fraction of one percent of the compute roof, and letting it
/// collapse cut the whole pass by an order of magnitude.
///
/// A forced budget ([`with_tile_budget_words`], [`set_tile_budget_words`]) still wins, so tests can force tiling.
pub fn tile_budget_words_for(gpu: &Gpu) -> u64 {
    if let Some(w) = forced_tile_budget_words() {
        return w;
    }
    tile_budget_words_from(&gpu.memory_limits())
}

/// The tile budget a device with these limits supports: its **working set**,
/// not its binding ceiling. The binding is the most one dispatch may name; the
/// working set is how much of that a tiling pipeline should aim for, and the two
/// differ on a card with far more memory than the portable binding figure.
///
/// Queried, never assumed - and never smaller than the portable floor, so a
/// backend that under-reports cannot make the tiling worse than it was.
pub fn tile_budget_words_from(limits: &gpu_core::MemoryLimits) -> u64 {
    let bytes = limits.working_set_bytes / TILE_BUDGET_FRACTION;
    (bytes / 4).max(TILE_BUDGET_WORDS)
}

/// Vocab tiles `(v0, count)` sized so a `[count, d_model]` weight slice stays
/// within the per-binding budget. Small vocabularies yield a single tile.
///
/// Prefer [`vocab_tiles_on`] wherever a device is in hand: this form has to
/// assume the portable floor, and assuming it on a card that reports 20× more
/// is what made the Qwen3-0.6B head 90% of its own prefill.
pub fn vocab_tiles(vocab: u64, d_model: u64) -> Vec<(u32, u32)> {
    tiles_with_budget(vocab, d_model, tile_budget_words())
}

/// [`vocab_tiles`] against the device's own queried binding limit.
pub fn vocab_tiles_on(gpu: &Gpu, vocab: u64, d_model: u64) -> Vec<(u32, u32)> {
    tiles_with_budget(vocab, d_model, tile_budget_words_for(gpu))
}

/// The row-count granularity that keeps every tile boundary's WORD offset
/// (`v0 * d_model`) a multiple of [`pad64`]'s alignment grain (64 words =
/// 256B, `min_storage_buffer_offset_alignment` on every adapter this repo has
/// met) - the smallest `r > 0` with `r * d_model % 64 == 0`, i.e. `64 /
/// gcd(64, d_model)`. `d_model` a multiple of 64 (every real model shape)
/// yields `1` - no caller pays anything for this - but a `d_model` that is
/// not still gets a real, provably-correct bound instead of the "real models
/// happen to be aligned" assumption `embed_tiled`'s own doc used to lean on.
fn tile_row_align(d_model: u64) -> u64 {
    fn gcd(a: u64, b: u64) -> u64 {
        if b == 0 {
            a
        } else {
            gcd(b, a % b)
        }
    }
    64 / gcd(64, d_model.max(1))
}

fn tiles_with_budget(vocab: u64, d_model: u64, budget: u64) -> Vec<(u32, u32)> {
    let raw_rows = (budget / d_model.max(1)).max(1);
    // A tile boundary after the first is a `step_sliced` bind-group offset -
    // see `tile_row_align`'s own doc. A single tile needs no alignment at
    // all (its own offset is 0), so a vocab that already fits the raw budget
    // is returned untouched; rounding DOWN to the alignment grain (floored at
    // one grain, since a correct binding beats a budget no real device
    // imposes - the same trade-off `qwen3::model::align_head_tiles` already
    // makes for the lm_head's own tiling) keeps every tile inside the budget
    // it was sized for.
    let rows = if raw_rows < vocab {
        let align = tile_row_align(d_model);
        (raw_rows / align).max(1) * align
    } else {
        raw_rows
    };
    let mut out = Vec::new();
    let mut v0 = 0u64;
    while v0 < vocab {
        let cnt = rows.min(vocab - v0);
        out.push((v0 as u32, cnt as u32));
        v0 += cnt;
    }
    out
}

/// A device with every capability [`pick_gemm`]/[`gemm_variant`] can ever act
/// on already reported present - `workgroup_reductions: true`, from
/// [`DeviceCaps::portable_baseline`]'s WebGPU-conformant floor.
///
/// Neither function takes a device/caps parameter (their signatures predate
/// `backend_api::select` and are preserved as-is this phase), so they were
/// always device-BLIND: every caller got the fast tiers regardless of what
/// actually ran the dispatch. That was never a correctness bug because it
/// never actually mattered on the one backend it theoretically could -
/// `backend-cpu`'s own `dispatch` (`crates/backend-cpu/src/lib.rs`)
/// special-cases `matmul`/`matmul_reg`/`matmul_reg2`/`matmul_reg3` BY KERNEL
/// IDENTITY and routes all of them to the same native AVX2 GEMM regardless of
/// the WGSL kernel's nominal `workgroupBarrier()` - so filtering
/// `RegisterTiled` out on a real CPU JIT caps struct (`workgroup_reductions:
/// false`) would silently CHANGE behaviour these two functions never had, not
/// preserve it. Querying `select::candidates` against this always-capable
/// caps reproduces the two functions' historical device-blind behaviour
/// exactly.
fn fast_tier_caps() -> DeviceCaps {
    DeviceCaps::portable_baseline(DeviceClass::DiscreteGpu)
}

/// Pick the GEMM kernel + dispatch thread count for `[m,k]·[n,k]ᵀ`: the
/// register-tiled kernel (128×128 tile, 256 threads) when there is enough work
/// to fill tiles, else the naive one-thread-per-output kernel. Same math either
/// way - every variant is bit-identical to the naive reference (measured,
/// `max|Δ| = 0`), so this only changes speed. `force_naive` is a model's env
/// escape.
///
/// A thin adapter over `backend_api::select::candidates` (B2) - the crossover
/// constants (`GEMM_TILE_MIN_ROWS`/`GEMM_TILE_MIN_COLS`, with the measured P40
/// table that justifies them) now live there, as the one source every GEMM
/// picker in the workspace reads. This function's own callers never register a
/// GEMV kernel (there is no such parameter here), so the adapter skips
/// `WorkgroupPerOutput` in the candidate list and takes the first variant it
/// CAN express - `RegisterTiled` maps to `reg2`, anything else (`Reference`,
/// or every candidate filtered out) maps to `naive`.
/// Which of two register tilings of the same GEMM fills a given device at a
/// given shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmTile {
    /// The 128x128 output tile: more reuse per workgroup, fewer workgroups.
    Wide,
    /// The 64x64 output tile: four times as many workgroups over the same
    /// output, each doing a quarter of the work.
    Narrow,
}

/// Compute units to assume when the backend does not report them.
///
/// wgpu exposes no such query, so on every wgpu-backed device this is what
/// decides. It is the SM count of the card this rule was measured on, which
/// makes it a starting point rather than a constant: a backend that DOES
/// report `compute_units` - the CUDA path does - gets the right number for
/// its own hardware with nothing here to change. That is the whole reason
/// this reads `DeviceCaps` rather than taking a number from a table.
const ASSUMED_COMPUTE_UNITS: u32 = 30;

/// Pick the tiling by whether the wide one can cover this device even once.
///
/// A tile's advantage is reuse, and reuse can only be spent if there are
/// enough workgroups to keep the machine busy. Below one workgroup per
/// compute unit the wide tile leaves part of the device idle for the whole
/// dispatch, and the narrow one - four times the workgroups over the same
/// output - wins despite doing more total work. Measured at 541 packed rows
/// on a 30-SM card:
///
/// ```text
///   shape                 128x128    64x64    wide workgroups
///   541x384x1152          0.282 ms  0.330 ms       45
///   541x384x384           0.209 ms  0.174 ms       15
///   541x384x1536          0.268 ms  0.349 ms       60
///   541x1536x384          0.545 ms  0.416 ms       15
/// ```
///
/// [`GemmTile::Narrow`] is only ever ADVICE: this says which tiling would be
/// faster, not that the caller has one. A caller that registered no narrow
/// kernel ignores it, and a caller whose narrow kernel cannot run on this
/// device must check that itself - `matmul_reg3_64` is `@cpu no`, and the
/// class check below is why asking here is not enough on its own.
pub fn gemm_tile(m: u32, n: u32, caps: &DeviceCaps) -> GemmTile {
    // A device with no 256-thread workgroup runs neither tiling, and the CPU
    // JIT runs the wide one only because it has a native implementation of
    // it. Neither is a place to be recommending a different kernel.
    if caps.class == DeviceClass::Cpu || caps.max_workgroup_size < 256 {
        return GemmTile::Wide;
    }
    let units = caps.compute_units.unwrap_or(ASSUMED_COMPUTE_UNITS);
    if m.div_ceil(128) * n.div_ceil(128) >= units {
        GemmTile::Wide
    } else {
        GemmTile::Narrow
    }
}

pub fn pick_gemm(m: usize, n: usize, naive: usize, reg2: usize, force_naive: bool) -> (usize, gpu_core::Dispatch) {
    if force_naive || select::naive_gemm() {
        return (naive, gpu_core::Dispatch::Threads((m * n) as u32));
    }
    let shape = select::OpShape { m: m as u32, n: n as u32, k: 0, dtype: select::Dtype::F32 };
    let chosen = select::candidates(select::Op::MatMul, shape, &fast_tier_caps())
        .into_iter()
        .find(|v| *v != KernelVariant::WorkgroupPerOutput);
    match chosen {
        // One workgroup per 128x128 output tile. Returned as a COUNT OF
        // TILES rather than of threads: the register-tiled kernels are
        // workgroup-cooperative, so multiplying by the workgroup size is the
        // device's job, not each of this function's hundred-odd callers'.
        Some(KernelVariant::RegisterTiled) => {
            (reg2, gpu_core::Dispatch::Workgroups((m.div_ceil(128) * n.div_ceil(128)) as u32))
        }
        _ => (naive, gpu_core::Dispatch::Threads((m * n) as u32)),
    }
}

/// Which forward-GEMM kernels a model registered, for [`gemm_variant`].
///
/// `pick_gemm` above answers the *training-shaped* question ("is this output
/// big enough to fill a 128×128 tile?"). This answers the *inference-shaped*
/// one the DiT models ask: the graph is a fixed list of linears whose M is
/// either a whole token slab or a single conditioning row, and the tier
/// (naive reference vs. the fast kernels) is a property of the model, not of
/// the shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmVariants {
    /// One thread per output element. The portable reference: no workgroup
    /// reduction, no tiling, runs anywhere. Selected when the model is in its
    /// reference tier (`fast == false`).
    Reference(usize),
    /// The fast tier.
    Fast {
        /// Skinny-M GEMV - one WORKGROUP per output COLUMN, reading each weight
        /// row once and applying it to all M rows from registers. `None` when
        /// the model did not register it. **Requires `m <= 32`** (the kernel
        /// says so); `gemm_variant` enforces that, so a model may pass `Some`
        /// unconditionally.
        gemv: Option<usize>,
        /// 128×128 register-tiled GEMM, `@workgroup_size(256)`.
        tiled: usize,
    },
}

/// Pick the forward GEMM kernel + dispatch thread count for `[m,k]·[n,k]ᵀ`.
///
/// This exists because the rule was written twice and the two copies **drifted
/// apart in the useful direction**: `flux1` learned that a register-tiled GEMM
/// at M=1 wastes 127/128 of every tile and routed skinny-M to the GEMV kernels;
/// `flux2`, written first, never did, so every one of its per-token modulation
/// mat-vecs paid the full tile. That is a fast kernel a later model never
/// learned about, and the answer is to put the fix in *selection*, in one
/// place, not in a second copy.
///
/// The same rule serves the fp32 and the int8 (DP4A) tiers: the two families
/// take different buffers but identical dispatch geometry, so int8 callers pass
/// their own `matmul_i8_gemv` / `matmul_i8_dyn` indices and always the `Fast`
/// arm (the DP4A path is GPU-only and has no naive sibling).
///
/// Returns `(kernel index, invocation count)` rather than a `Step` for the same
/// reason [`rms_variant`] does: callers bind whole buffers (`Gpu::step`) or
/// sub-ranges (`Gpu::step_sliced`) and both must share one selection rule.
/// Every arm computes the same math - this only changes speed.
///
/// A thin adapter over `backend_api::select::candidates` (B2), delegating the
/// decode-regime cutoff (`m <= DECODE_REGIME_MAX_ROWS`) to the SAME rule
/// `pick_gemm` and `qwen3::serve::Engine::mm8`'s int8 path use, instead of its
/// own `m <= 32` copy. `GemmVariants::Fast` has no naive/reference kernel slot
/// at all (a model on this tier committed to the fast kernels), so unlike
/// `pick_gemm` there is nothing to fall back to but `tiled` - the adapter only
/// ever takes the GEMV branch when `select::candidates`'s head is actually
/// `WorkgroupPerOutput` AND the model registered a GEMV kernel; every other
/// case (no GEMV registered, or `m` past the decode regime, regardless of `n`)
/// uses `tiled`, exactly as before.
pub fn gemm_variant(v: GemmVariants, m: u32, n: u32) -> (usize, gpu_core::Dispatch) {
    match v {
        GemmVariants::Reference(k) => (k, gpu_core::Dispatch::Threads(m * n)),
        GemmVariants::Fast { gemv, tiled } => {
            let shape = select::OpShape { m, n, k: 0, dtype: select::Dtype::F32 };
            let head = select::candidates(select::Op::MatMul, shape, &fast_tier_caps())
                .into_iter()
                .next();
            match (gemv, head) {
                // One workgroup per output column, and one per 128x128 output
                // tile: both cooperative, both counted in their own unit.
                (Some(g), Some(KernelVariant::WorkgroupPerOutput)) => (g, gpu_core::Dispatch::Workgroups(n)),
                _ => (tiled, gpu_core::Dispatch::Workgroups(m.div_ceil(128) * n.div_ceil(128))),
            }
        }
    }
}

/// [`gemm_variant`] for an exact (batch-invariant) caller: the kernel `select::row_invariant_candidates` names, the
/// same one at every row count, so a row computes what it computes alone. The GEMV where the tier registers one, else
/// the tile (bit for bit the reference, a single accumulator per output); the dispatch is sized for the `m` rows.
pub fn gemm_variant_row_invariant(v: GemmVariants, m: u32, n: u32) -> (usize, gpu_core::Dispatch) {
    match v {
        GemmVariants::Reference(k) => (k, gpu_core::Dispatch::Threads(m * n)),
        GemmVariants::Fast { gemv, tiled } => {
            let shape = select::OpShape { m, n, k: 0, dtype: select::Dtype::F32 };
            let head = select::row_invariant_candidates(select::Op::MatMul, shape, &fast_tier_caps()).into_iter().next();
            match (gemv, head) {
                (Some(g), Some(KernelVariant::WorkgroupPerOutput)) => (g, gpu_core::Dispatch::Workgroups(n)),
                _ => (tiled, gpu_core::Dispatch::Workgroups(m.div_ceil(128) * n.div_ceil(128))),
            }
        }
    }
}

/// `Some(invocation count)` when THIS device and this shape want the skinny-M
/// `matmul_gemv` kernel (`[m,k]·[n,k]ᵀ`, one workgroup per output column);
/// `None` when the caller should fall back to whatever it selected before -
/// [`pick_gemm`] or [`gemm_variant`].
///
/// Same policy source as both of those (`backend_api::select`'s `Op::MatMul`
/// table, whose decode-regime head is `WorkgroupPerOutput`), but keyed on
/// `g.caps()` the way [`rms_variant`] already is rather than on
/// `fast_tier_caps`'s always-capable stand-in. That distinction is
/// load-bearing for a model whose graph runs on BOTH backends: `matmul_gemv`
/// needs `workgroup_reductions`, which `backend-cpu` reports as `false`, and
/// selecting it there would take the dispatch off that backend's native AVX2
/// GEMM - reached BY KERNEL NAME from its dispatch ladder, which knows the
/// whole `matmul{,_tiled,_reg,_reg2,_reg3,_reg4}` family and not
/// `matmul_gemv` - and onto the generic WGSL JIT. Branching on the QUERIED
/// capability at RECORD time, never at dispatch time, is what keeps a
/// build's kernel selection from silently changing between backends mid-run
/// - the same discipline this workspace already applies for correctness
///   (a workgroup-barrier reduction with no barrier-free sibling can otherwise
///   return a silently wrong result on exactly one backend); it applies to a
///   throughput choice for the same reason.
///
/// Returning an `Option` rather than a whole tier decision is deliberate: a
/// caller adopting the GEMV keeps its existing selection for every other
/// shape, byte for byte, instead of also silently changing which kernel its
/// non-decode shapes take.
pub fn gemv_tier(g: &Gpu, m: u32, n: u32) -> Option<gpu_core::Dispatch> {
    let shape = select::OpShape { m, n, k: 0, dtype: select::Dtype::F32 };
    match select::candidates(select::Op::MatMul, shape, &g.caps()).into_iter().next() {
        // One workgroup per output column, as the variant's name says. Given
        // as a workgroup count rather than `n * 64` so the caller never
        // restates the kernel's own workgroup size.
        Some(KernelVariant::WorkgroupPerOutput) => Some(gpu_core::Dispatch::Workgroups(n)),
        _ => None,
    }
}

/// SwiGLU activation forward: `h = SiLU(gate) * up`, elementwise over `total`.
pub fn swiglu_fwd(g: &Gpu, k: &KernelIds, gate: &DeviceBuffer, up: &DeviceBuffer, h: &DeviceBuffer, total: u32) -> Step {
    g.step(k.silu_mul, &[gate, up, h], &[total], total)
}

/// The fused native SwiGLU backward where a CUDA provider offers it; `None` elsewhere (and on wasm).
#[cfg(not(target_arch = "wasm32"))]
fn native_swiglu_bwd(g: &Gpu, bufs: [&DeviceBuffer; 5], total: u32) -> Option<Step> {
    gpu_core::provider::cuda::swiglu_bwd_fused_step(g, &bufs, total)
}

#[cfg(target_arch = "wasm32")]
fn native_swiglu_bwd(_g: &Gpu, _bufs: [&DeviceBuffer; 5], _total: u32) -> Option<Step> {
    None
}

/// SwiGLU backward: grads w.r.t. the gate pre-activation and the up projection. One native launch on a CUDA
/// device (the gate and up gradients share one read of the inputs), else the two portable dispatches.
pub fn swiglu_bwd(
    g: &Gpu,
    k: &KernelIds,
    gate: &DeviceBuffer,
    up: &DeviceBuffer,
    d_h: &DeviceBuffer,
    d_gate: &DeviceBuffer,
    d_up: &DeviceBuffer,
    total: u32,
) -> Vec<Step> {
    if let Some(fused) = native_swiglu_bwd(g, [gate, up, d_h, d_gate, d_up], total) {
        return vec![fused];
    }
    vec![
        g.step(k.silu_da, &[gate, up, d_h, d_gate], &[total], total),
        g.step(k.silu_db, &[gate, d_h, d_up], &[total], total),
    ]
}

/// [`gqa_decode_step`], called once per position `0..t`, must reproduce
/// [`gqa_fwd`]'s causal batched output exactly at every row - `gqa_scores.wgsl`
/// already masks `j > i` to `-inf` (see its header), so [`gqa_fwd`]'s row `i`
/// already only attends keys `0..=i`, the same set a decode step at `pos = i`
/// sees from the cache. This is the `model::block` twin of `qwen3::Qwen`'s own
/// `cache_matches_full_recompute` test, proving the hoisted primitive (not
/// just qwen's original inline copy) is algebraically exact before a second
/// model (`qwen3omnimoe::thinker`) builds on it.
#[cfg(test)]
mod kv_cache_tests {
    use super::*;
    use gpu_core::Gpu;

    #[test]
    fn decode_step_matches_causal_batched_attention_at_every_position() {
        let (t, n_heads, n_kv_heads, head_dim) = (5u32, 4u32, 2u32, 8u32);
        let (hq, hkv) = (n_heads * head_dim, n_kv_heads * head_dim);

        let gpu = Gpu::new_cpu(&[
            ("gqa_scores", kernels::GQA_SCORES),
            ("attn_softmax", kernels::ATTN_SOFTMAX),
            ("gqa_apply", kernels::GQA_APPLY),
            ("kv_append", kernels::KV_APPEND),
            ("attn_decode_scores", kernels::ATTN_DECODE_SCORES),
            ("decode_softmax", kernels::DECODE_SOFTMAX),
            ("attn_decode_apply", kernels::ATTN_DECODE_APPLY),
        ]);
        let ids = KernelIds {
            rmsnorm: 0,
            rms_inv: 0,
            rmsnorm_dx: 0,
            rmsnorm_dw: 0,
            rope: 0,
            rope_bwd: 0,
            gqa_scores: 0,
            gqa_apply: 2,
            attn_softmax: 1,
            gqa_dscores: 0,
            gqa_dv: 0,
            gqa_dq: 0,
            gqa_dk: 0,
            silu_mul: 0,
            silu_da: 0,
            silu_db: 0,
            rmsnorm_rows: UNREGISTERED,
            rmsnorm_dx_rows: UNREGISTERED,
        };
        let decode_ids = GqaDecodeIds { kv_append: 3, attn_decode_scores: 4, decode_softmax: 5, attn_decode_apply: 6 };

        // Deterministic pseudo-random q/k/v -- fixed formula, no RNG (engine convention).
        let mk = |n: u32, seed: f32| (0..n).map(|i| (i as f32 * 0.7 + seed).sin()).collect::<Vec<f32>>();
        let q_host = mk(t * hq, 0.1);
        let k_host = mk(t * hkv, 0.2);
        let v_host = mk(t * hkv, 0.3);

        // Full batched causal attention (the reference).
        let q = gpu.storage_init("q", &q_host);
        let k = gpu.storage_init("k", &k_host);
        let v = gpu.storage_init("v", &v_host);
        let scores_full = gpu.storage((n_heads * t * t) as u64);
        let probs_full = gpu.storage((n_heads * t * t) as u64);
        let ctx_full = gpu.storage((t * hq) as u64);
        let ga = Gqa { b: 1, t, n_heads, n_kv_heads, head_dim };
        gpu.submit(&[], &gqa_fwd(&gpu, &ids, &ga, &q, &k, &v, &scores_full, &probs_full, &ctx_full));
        let want = gpu.read(&ctx_full, (t * hq) as usize);

        // Incremental decode: append one position at a time, compare each
        // step's ctx row against the batched reference's same row.
        let cap = t;
        let kcache = gpu.storage((cap * hkv) as u64);
        let vcache = gpu.storage((cap * hkv) as u64);
        let scores = gpu.storage((n_heads * cap) as u64);
        let probs = gpu.storage((n_heads * cap) as u64);
        for pos in 0..t {
            let q_row = gpu.storage_init("q_row", &q_host[(pos * hq) as usize..((pos + 1) * hq) as usize]);
            let k_row = gpu.storage_init("k_row", &k_host[(pos * hkv) as usize..((pos + 1) * hkv) as usize]);
            let v_row = gpu.storage_init("v_row", &v_host[(pos * hkv) as usize..((pos + 1) * hkv) as usize]);
            let ctx = gpu.storage(hq as u64);
            gpu.submit(
                &[],
                &gqa_decode_step(&gpu, &decode_ids, n_heads, n_kv_heads, head_dim, pos, cap, &q_row, &k_row, &v_row, &kcache, &vcache, &scores, &probs, &ctx),
            );
            let got = gpu.read(&ctx, hq as usize);
            let want_row = &want[(pos * hq) as usize..((pos + 1) * hq) as usize];
            for (i, (g, w)) in got.iter().zip(want_row).enumerate() {
                assert!((g - w).abs() < 1e-4, "pos {pos} elem {i}: got {g}, want {w}");
            }
        }
    }

    /// [`kv_cache_fill`]'s bulk-copy path (batched prefill -> cache) must land
    /// the exact same bytes a per-row [`gqa_decode_step`] loop would have
    /// appended -- proven by filling one cache via the bulk path and a second
    /// via `kv_append` called once per row, then comparing.
    #[test]
    fn bulk_fill_matches_per_row_append() {
        let (n, n_kv_heads, head_dim) = (4u32, 2u32, 8u32);
        let hkv = n_kv_heads * head_dim;
        let gpu = Gpu::new_cpu(&[("kv_append", kernels::KV_APPEND)]);
        let src_host: Vec<f32> = (0..n * hkv).map(|i| i as f32 * 0.5).collect();
        let src = gpu.storage_init("src", &src_host);

        let bulk = gpu.storage((n * hkv) as u64);
        gpu.submit(&[], &[kv_cache_fill(&gpu, 0, &src, &bulk, n, n_kv_heads, head_dim)]);

        let per_row = gpu.storage((n * hkv) as u64);
        for row in 0..n {
            let row_buf = gpu.storage_init("row", &src_host[(row * hkv) as usize..((row + 1) * hkv) as usize]);
            gpu.submit(&[], &[gpu.step(0, &[&row_buf, &per_row], &[hkv, row], hkv)]);
        }

        assert_eq!(gpu.read(&bulk, (n * hkv) as usize), gpu.read(&per_row, (n * hkv) as usize));
    }
}

#[cfg(test)]
mod tests {
    use super::{
        flash_gate, flash_spans_supported, flash_spans_table, flash_spans_workgroups, gemm_tile,
        gemm_variant, pick_gemm, tile_budget_words_from, tiles_with_budget, GemmTile, GemmVariants, FLASH_SPANS_BR,
        TILE_BUDGET_FRACTION, TILE_BUDGET_WORDS,
    };
    use gpu_core::{DeviceCaps, DeviceClass};

    fn gpu_with(units: Option<u32>) -> DeviceCaps {
        DeviceCaps { compute_units: units, ..DeviceCaps::portable_baseline(DeviceClass::DiscreteGpu) }
    }

    /// The narrow tiling is never recommended to a device that cannot run it.
    ///
    /// `matmul_reg3_64` is `@cpu no`. The CPU JIT runs the wide one only
    /// because that kernel has a native implementation, so "which is faster"
    /// is the wrong question there and the answer must be the one that
    /// exists. This is a CORRECTNESS property, not a tuning one, and it is
    /// the reason this rule reads real caps instead of the discrete-GPU
    /// baseline `pick_gemm` assumes.
    #[test]
    fn a_device_that_cannot_run_the_narrow_tile_is_never_offered_it() {
        let cpu = DeviceCaps::portable_baseline(DeviceClass::Cpu);
        // A shape that would take the narrow tile on any GPU.
        assert_eq!(gemm_tile(541, 384, &cpu), GemmTile::Wide);
        let tiny_wg = DeviceCaps { max_workgroup_size: 64, ..gpu_with(Some(30)) };
        assert_eq!(gemm_tile(541, 384, &tiny_wg), GemmTile::Wide);
    }

    /// The crossover MOVES with the device, which is the whole point of
    /// reading caps rather than tabulating a threshold.
    ///
    /// `541x384` produces fifteen wide workgroups and `541x1536` produces
    /// sixty. A thirty-unit card should take the narrow tile for the first
    /// and the wide one for the second; a hundred-unit card should take the
    /// narrow tile for both, because sixty workgroups no longer fill it.
    #[test]
    fn the_crossover_follows_the_devices_own_width() {
        let small = gpu_with(Some(30));
        assert_eq!(gemm_tile(541, 384, &small), GemmTile::Narrow, "15 workgroups on 30 units");
        assert_eq!(gemm_tile(541, 1536, &small), GemmTile::Wide, "60 workgroups on 30 units");

        let big = gpu_with(Some(100));
        assert_eq!(gemm_tile(541, 1536, &big), GemmTile::Narrow, "60 workgroups on 100 units");
        // And a shape large enough to fill even that.
        assert_eq!(gemm_tile(4096, 4096, &big), GemmTile::Wide, "1024 workgroups on 100 units");
    }

    /// The ragged kernel is offered only where all three of its requirements
    /// hold, and `workgroup_reductions` is the one that is a CORRECTNESS gate
    /// rather than a capacity one: the Cranelift CPU JIT splits a kernel body
    /// at one barrier and this kernel needs two, so a device that says no must
    /// be refused however much workgroup memory it has.
    #[test]
    fn the_ragged_kernel_is_refused_unless_every_requirement_holds() {
        let base = || DeviceCaps {
            workgroup_mem_bytes: 49152,
            max_workgroup_size: 256,
            ..DeviceCaps::portable_baseline(DeviceClass::DiscreteGpu)
        };
        assert!(flash_spans_supported(&base()));
        assert!(!flash_spans_supported(&DeviceCaps { workgroup_reductions: false, ..base() }));
        assert!(!flash_spans_supported(&DeviceCaps { max_workgroup_size: 128, ..base() }));
        assert!(!flash_spans_supported(&DeviceCaps { workgroup_mem_bytes: 16384, ..base() }));
        assert!(!flash_spans_supported(&DeviceCaps::portable_baseline(DeviceClass::Cpu)));
    }

    /// The work table names every workgroup the dispatch will launch, in
    /// dispatch order, and nothing else. A table shorter than the grid leaves
    /// workgroups reading past it; a longer one launches none for the excess
    /// and silently drops queries.
    #[test]
    fn the_work_table_describes_exactly_the_workgroups_that_will_run() {
        // Ragged on purpose, including a span that needs three query tiles and
        // one far shorter than a tile.
        let spans = [(0u32, 13u32), (13, 300), (313, 128), (441, 129), (570, 7)];
        let heads = 12u32;
        let table = flash_spans_table(heads, &spans);
        let nwg = flash_spans_workgroups(heads, &spans);
        assert_eq!(table.len() as u32, nwg * 4, "one (row0, len, head, tile) per workgroup");

        // Every entry must name a real span, a real head, and a tile inside
        // that span.
        for e in table.chunks(4) {
            let (row0, len, head, qt) = (e[0], e[1], e[2], e[3]);
            assert!(spans.contains(&(row0, len)), "entry names a span that was not asked for");
            assert!(head < heads);
            assert!(qt < len.div_ceil(FLASH_SPANS_BR), "tile {qt} is past the end of a {len}-row span");
        }
        // And every (span, head, tile) appears exactly once.
        let mut seen: Vec<(u32, u32, u32)> =
            table.chunks(4).map(|e| (e[0], e[2], e[3])).collect();
        let before = seen.len();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), before, "a workgroup was named twice");
    }

    /// A backend that reports nothing still gets a defensible answer, and it
    /// is the same one the reporting path would give for this hardware.
    #[test]
    fn an_unreporting_backend_falls_back_rather_than_guessing_wildly() {
        assert_eq!(gemm_tile(541, 384, &gpu_with(None)), gemm_tile(541, 384, &gpu_with(Some(30))));
        assert_eq!(gemm_tile(541, 1536, &gpu_with(None)), gemm_tile(541, 1536, &gpu_with(Some(30))));
    }

    /// The shared outer gate is exactly `workgroup_reductions AND extra` - no
    /// more, no less - at all four truth-table points. This is what makes it
    /// safe for `wan`/`lfm2`/`sdxlunet`/`ltxv` to each hand it their own
    /// `extra` condition and trust the device half is applied identically:
    /// `caps.workgroup_reductions == false` must refuse a dispatch regardless
    /// of `extra` (the Cranelift CPU JIT correctness gate, not a preference),
    /// and a capable device must still refuse when the caller's own extra
    /// condition (train-mode, "beats the baseline", `head_dim <= 128`) fails.
    #[test]
    fn flash_gate_is_workgroup_reductions_and_the_callers_extra_condition() {
        let coop = DeviceCaps::portable_baseline(DeviceClass::DiscreteGpu);
        let non_coop = DeviceCaps { workgroup_reductions: false, ..DeviceCaps::portable_baseline(DeviceClass::DiscreteGpu) };

        assert!(flash_gate(&coop, true), "capable device, no extra condition: must dispatch");
        assert!(!flash_gate(&coop, false), "capable device but the caller's extra condition failed: must not dispatch");
        assert!(!flash_gate(&non_coop, true), "CPU-JIT-shaped device: must never dispatch regardless of extra");
        assert!(!flash_gate(&non_coop, false), "neither half holds");
    }

    /// Pins `pick_gemm`'s measured crossover (now delegated to
    /// `backend_api::select::candidates` - see that module's
    /// `GEMM_TILE_MIN_ROWS`/`GEMM_TILE_MIN_COLS`, B2) at the table's own
    /// (m, n) points, `force_naive`, and the narrow-`n` case the row count
    /// alone does not cover. This function had no dedicated test before B2 -
    /// its crossover was only pinned indirectly by whatever shapes each
    /// caller happened to exercise.
    #[test]
    fn pick_gemm_routes_by_the_measured_crossover() {
        let (naive, reg2) = (2usize, 9usize);
        // Below GEMM_TILE_MIN_ROWS (8): naive, at the table's own m values.
        for m in [1usize, 2, 4, 7] {
            assert_eq!(pick_gemm(m, 2560, naive, reg2, false), (naive, gpu_core::Dispatch::Threads((m * 2560) as u32)), "m={m}");
        }
        // At and above it: the tile.
        for m in [8usize, 12, 32, 33, 77, 512] {
            let want_tiles = (m.div_ceil(128) * 2560usize.div_ceil(128)) as u32;
            assert_eq!(pick_gemm(m, 2560, naive, reg2, false), (reg2, gpu_core::Dispatch::Workgroups(want_tiles)), "m={m}");
        }
        // A narrow n keeps the naive kernel even at a large m.
        assert_eq!(pick_gemm(512, 64, naive, reg2, false), (naive, gpu_core::Dispatch::Threads((512 * 64) as u32)));
        // `force_naive` overrides the shape entirely.
        assert_eq!(pick_gemm(512, 2560, naive, reg2, true), (naive, gpu_core::Dispatch::Threads((512 * 2560) as u32)));
    }

    /// Pins the three arms and, in particular, the `m <= 32` precondition the
    /// GEMV kernels state in their headers: violating it is silently wrong
    /// output, not a crash, so the bound belongs in the selector and nowhere
    /// else. The dispatch UNIT is pinned too - one workgroup per output
    /// column for the GEMV, one per 128x128 output tile for the register
    /// tile, one thread per output element for the reference - because that
    /// unit is the kernels' documented geometry, not a free parameter.
    #[test]
    fn gemm_variant_routes_skinny_m_to_the_gemv_kernel() {
        use gpu_core::Dispatch::{Threads, Workgroups};
        let fast = GemmVariants::Fast { gemv: Some(7), tiled: 9 };
        assert_eq!(gemm_variant(fast, 1, 3072), (7, Workgroups(3072)));
        assert_eq!(gemm_variant(fast, 32, 3072), (7, Workgroups(3072)));
        // One row past the kernel's stated limit: the tile takes over.
        assert_eq!(gemm_variant(fast, 33, 3072), (9, Workgroups(24)));
        assert_eq!(gemm_variant(fast, 512, 3072), (9, Workgroups(4 * 24)));

        // A model that never registered the GEMV kernel keeps the tiled arm at
        // every M - this is what makes the migration of an existing user
        // provably behaviour-preserving before the kernel is added.
        let no_gemv = GemmVariants::Fast { gemv: None, tiled: 9 };
        assert_eq!(gemm_variant(no_gemv, 1, 3072), (9, Workgroups(24)));
        assert_eq!(gemm_variant(no_gemv, 512, 3072), (9, Workgroups(4 * 24)));

        // The reference tier ignores both fast kernels at every shape.
        assert_eq!(gemm_variant(GemmVariants::Reference(2), 1, 3072), (2, Threads(3072)));
        assert_eq!(gemm_variant(GemmVariants::Reference(2), 512, 3072), (2, Threads(512 * 3072)));
    }

    /// The tiling rule, against the budget rather than against a device - the
    /// device half is one `max_storage_binding_bytes()` call.
    ///
    /// This exists because the fixed ~96 MiB budget is far smaller than what a
    /// P40 reports, which split Qwen3-0.6B's tied 151936x1024 head into 7 tiles;
    /// the caller only routes to the register-tiled GEMM when the vocab
    /// collapses to ONE tile, so the head ran the naive kernel at a fraction of
    /// one percent of the compute roof and was nearly the entire T=512 prefill
    /// (which collapsing it cut by an order of magnitude).
    #[test]
    fn a_real_lm_head_collapses_to_one_tile_on_a_device_that_reports_its_limit() {
        let (vocab, d) = (151936u64, 1024u64);

        // The portable floor still tiles it 7 ways - the behaviour that cost an
        // order of magnitude on the prefill.
        assert_eq!(tiles_with_budget(vocab, d, TILE_BUDGET_WORDS).len(), 7);

        // Half of a P40's reported 2047 MiB, in f32 words.
        let p40 = (2047 * 1024 * 1024 / TILE_BUDGET_FRACTION) / 4;
        assert_eq!(tiles_with_budget(vocab, d, p40).len(), 1);

        // A model too large for one binding still tiles, and every tile fits
        // inside the real limit with the safety fraction to spare: Qwen3-8B's
        // head is 151936x4096 = 2.49 GB, past the 2047 MiB binding ceiling.
        let big = tiles_with_budget(vocab, 4096, p40);
        assert!(big.len() > 1, "a 2.49 GB head must not become one binding");
        for (_, cnt) in &big {
            let bytes = *cnt as u64 * 4096 * 4;
            assert!(bytes <= 2047 * 1024 * 1024, "tile of {bytes} B exceeds the binding limit");
        }

        // Tiles cover the vocab exactly, with no gap and no overlap.
        let mut next = 0u32;
        for (v0, cnt) in &big {
            assert_eq!(*v0, next);
            next += cnt;
        }
        assert_eq!(next as u64, vocab);
    }

    /// The budget follows the working set, not the binding: a device whose
    /// binding is wide but whose working set is modest must not size tiles from
    /// the binding, and a device whose working set is wide gets the larger tile.
    #[test]
    fn the_tile_budget_is_derived_from_the_working_set() {
        let gib = 1u64 << 30;
        let l = gpu_core::MemoryLimits {
            max_allocation_bytes: 80 * gib,
            max_binding_bytes: 4 * gib - 1,
            workspace_bytes: gib,
            working_set_bytes: 2 * gib,
        };
        assert_eq!(tile_budget_words_from(&l), (2 * gib / TILE_BUDGET_FRACTION) / 4);
        let wide_binding = gpu_core::MemoryLimits { max_binding_bytes: 16 * gib, ..l };
        assert_eq!(tile_budget_words_from(&wide_binding), tile_budget_words_from(&l), "the binding ceiling must not move the tile budget");
        let uniform = gpu_core::MemoryLimits::uniform(2047 * 1024 * 1024, 8 * gib);
        assert_eq!(tile_budget_words_from(&uniform), (2047 * 1024 * 1024 / TILE_BUDGET_FRACTION) / 4, "a backend with one number keeps its pre-split budget");
    }

    /// A small budget must still force the tiled path, which is what
    /// `crates/t5/tests/smoke.rs` relies on to exercise the sliced-binding
    /// `embed_tile` branch at toy size (it sets a forced tile budget of 4096 words,
    /// and `tile_budget_words_for` honours that ahead of any device limit).
    #[test]
    fn a_small_budget_still_forces_the_tiled_path() {
        // 512 words / d_model 8 = 64 rows per tile over a 4096 vocab.
        let t = tiles_with_budget(4096, 8, 512);
        assert_eq!(t.len(), 64);
        assert_eq!(t[0], (0, 64));

        // A budget smaller than one row still yields whole rows, never zero -
        // a zero-row tile would loop forever.
        assert_eq!(tiles_with_budget(3, 1024, 1).len(), 3);
    }

    /// Every tile boundary after the first becomes a `step_sliced`
    /// `BufferBinding::offset` (`v0 * d_model` words) into the buffer it
    /// slices, so it must clear `min_storage_buffer_offset_alignment` (256B =
    /// 64 f32 words). `d_model` a multiple of 64 gets this for free (every
    /// `v0` works), which is the only case a real model ever presents - but
    /// nothing enforced it for a `d_model` that is NOT, and a caller whose
    /// budget forces multiple tiles at such a shape (a toy test config under
    /// a forced tile budget, or a real one racing a concurrently-running
    /// test that sets it) produced an unaligned offset and a
    /// `wgpu::Device::create_bind_group` validation panic - `qwen3::serve`'s
    /// `kv_probe_cfg` (`d_model: 20`) under a leaked forced tile budget of
    /// 128 words is the exact case that reproduced it (`v0 = 6` -> byte offset
    /// 480, not a multiple of 256).
    #[test]
    fn every_multi_tile_boundary_clears_the_storage_binding_alignment_at_any_d_model() {
        for d_model in [1u64, 3, 5, 7, 8, 9, 20, 33, 64, 100, 129] {
            for budget in [1u64, 8, 16, 32, 64, 100, 128, 512, 4096] {
                let tiles = tiles_with_budget(4096, d_model, budget);
                let mut next = 0u32;
                for &(v0, cnt) in &tiles {
                    assert_eq!(v0, next, "d_model={d_model} budget={budget}: tiles must cover the vocab with no gap/overlap");
                    let offset_bytes = v0 as u64 * d_model * 4;
                    assert_eq!(
                        offset_bytes % 256,
                        0,
                        "d_model={d_model} budget={budget}: tile at v0={v0} has offset {offset_bytes}B, not 256B-aligned"
                    );
                    next += cnt;
                }
                assert_eq!(next, 4096, "d_model={d_model} budget={budget}: tiles must cover the whole vocab exactly");
            }
        }

        // The exact regression: `kv_probe_cfg`'s d_model=20 under a leaked
        // a tile budget of 128 words must not reproduce the 480B offset.
        let tiles = tiles_with_budget(29, 20, 128);
        for &(v0, _) in &tiles {
            assert_eq!((v0 as u64 * 20 * 4) % 256, 0, "kv_probe_cfg regression: v0={v0} must be 256B-aligned at d_model=20");
        }
    }
}
