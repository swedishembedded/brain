// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The SAM-1 / ViTDet tower's forward and backward graph.
//!
//! Composed from the SHARED builders, never from private copies:
//!   * `model::vit` -- `WindowPlan::padded` / `WindowIndex` (the zero-padded
//!     window partition as a row permutation), `RelPosAxis` (the `get_rel_pos`
//!     resample+gather, itself composed from `embed`/`scale_row`/`add2`) and
//!     `RelPos` (the six `attn_relpos_*` dispatches);
//!   * `model::block` -- `chunked_bidir_fwd` / `chunked_bidir_bwd` with the
//!     rel-pos `Option` engaged;
//!   * `model::ops::Ops` -- the block LayerNorms, forward and adjoint;
//!   * `vision::blocks` -- `Conv` (patch embed, the two neck convs, the two
//!     compressor convs) and `LayerNorm2d` (channels-first, forward+backward).
//!
//! **It adds no kernel.** Everything below is a dispatch of something that was
//! already in `crates/kernels`.
//!
//! ## Why this block builder is not `model::vit::vit_block_fwd_cached`
//!
//! That builder's attention goes through `vit::cross_q_fwd` / `cross_q_bwd`,
//! which take no `RelPos` -- the rel-pos `Option` lives on
//! `block::chunked_bidir_{fwd,bwd}`, the *other* per-span attention path. SAM's
//! block therefore assembles the same pre-LN stages around that path instead.
//! Everything except the attention call itself is a dispatch of the same shared
//! kernels, in the same order, so the two cannot disagree about the block; they
//! disagree only about which attention builder they can reach. Giving
//! `cross_q_*` a rel-pos parameter (and a query-chunk loop, which it also lacks)
//! is the hoist that would collapse them, and it is a `model` change, not a
//! `sam1` one.
//!
//! ## Window padding -- where the pad happens, and why it is not negotiable
//!
//! `WindowPlan::padded` zero-pads the token grid bottom/right to a multiple of
//! the window, representing an out-of-grid position by the sentinel row
//! `rows()`. The pad is applied to the **post-`norm1`** activations, one step
//! BEFORE the qkv projection: a padded position's input is exactly zero, so its
//! key and value come out as the qkv **bias**, not zero, and it participates in
//! its window's softmax as a real extra key. Padding after the projection would
//! feed exact zeros and is a different model.
//!
//! Concretely: the `ln1` buffer carries `rows + 1` rows and is zero-cleared by
//! its own submit, `window_partition` gathers the sentinel into every pad slot
//! for free, and the projection runs over all `win_rows`. On the way back,
//! `window_reverse` reads only the real rows, so the pad's gradient is dropped
//! with no mask -- and the pad's *bias* gradient is not, because `bias_grad` runs
//! over the full `win_rows`.
//!
//! ## Training vs inference builds
//!
//! [`SamEncoder::new_on`]'s `train` flag decides two independent things, and
//! both matter at the tower's production 1024x1024 shape:
//!
//!  * **Parameter role.** `train` gives every tensor `Role::Trainable` (weight +
//!    gradient + the two AdamW moments, ~4x the raw parameter memory);
//!    `!train` gives every tensor `Role::Frozen`, which allocates the weight
//!    ONLY. At ViT-B that is ~1.4 GB vs ~0.36 GB.
//!  * **Backward scratch.** The SSA *forward* cache ([`Block`]'s `ln1`..`out`)
//!    is what the forward itself writes and is allocated either way. The
//!    backward's own scratch ([`BlockBwd`], [`SamBwd`]) is read by nothing but
//!    [`SamEncoder::backward`] / [`SamEncoder::block_bwd`], so an inference
//!    build does not allocate it. At production shape that is ~256 MB per
//!    windowed block and ~289 MB per global one - ~3.2 GB over the 12 blocks,
//!    the single largest line item in this tower.
//!
//! An inference build therefore has no `d_image`/neck/per-block adjoint
//! buffers; the accessors that hand those out say so rather than returning a
//! buffer that was never sized.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use gpu_core::provider::library::{BatchedProduct, GemmPrecision, LibraryGemmProvider, Operand};
use gpu_core::{f, DeviceBuffer, Gpu, Step};
use model::block::{self, CrossBwdIds, CrossIds};
use model::ops::{LayerNormGrad, NormRows, Ops};
use model::saved::SavedPolicy;
use model::vit::{
    scatter_rows, window_partition, window_reverse, RelPos, RelPosAxis, RelPosBwd, RelPosIds, RelPosTableIds,
    VitPermuteIds, WindowIndex, WindowPlan,
};
use paramstore::{ParamStore, Role};
use vision::{Act, Conv, ConvNames, ConvSpec, Ctx, LayerNorm2d, Ln2dNames, Norm, Shape};

use crate::config::{SamViTConfig, HD_ALPHA, NECK, NECK_HD};

/// The kernels this crate dispatches by its own name lookups. Nothing here holds a positional index:
/// `vision::ConvKernelIds::resolve` and `Gpu::kernel_index` both key on the name, so the order is irrelevant.
const OWN_PIPELINES: &[(&str, &str)] = &[
    // ---- conv half (patch embed, neck, compressor) ----
    ("conv2d", kernels::CONV2D),
    ("conv2d_dx", kernels::CONV2D_DX),
    ("conv2d_dw", kernels::CONV2D_DW),
    ("conv_bias", kernels::CONV_BIAS),
    ("nchw_nlc", kernels::NCHW_NLC),
    ("nlc_nchw", kernels::NLC_NCHW),
    // ---- linear algebra ----
    ("matmul", kernels::MATMUL),
    ("matmul_reg3", kernels::MATMUL_REG3),
    ("matmul_rows", kernels::MATMUL_ROWS),
    ("matmul_dx", kernels::MATMUL_DX),
    ("matmul_dw", kernels::MATMUL_DW),
    ("bias_add", kernels::BIAS_ADD),
    ("bias_grad", kernels::BIAS_GRAD),
    ("add2", kernels::ADD2),
    ("axpy", kernels::AXPY),
    // SAM's ViT MLP is `nn.GELU`, i.e. the EXACT erf form -- NOT the tanh
    // approximation `gelu.wgsl` computes. A swap is gradcheck-invisible.
    ("gelu_erf", kernels::GELU_ERF),
    ("gelu_erf_bwd", kernels::GELU_ERF_BWD),
    // ---- window partition (a row permutation) ----
    ("embed", kernels::EMBED),
    ("row_scatter", kernels::ROW_SCATTER),
    ("emb_bwd", kernels::EMB_BWD),
    ("scale_row", kernels::SCALE_ROW),
    // ---- attention ----
    ("attn_scores_cross", kernels::ATTN_SCORES_CROSS),
    ("attn_softmax_cross", kernels::ATTN_SOFTMAX_CROSS),
    ("attn_apply_cross", kernels::ATTN_APPLY_CROSS),
    ("attn_bwd_dscores_cross", kernels::ATTN_BWD_DSCORES_CROSS),
    ("attn_bwd_dq_cross", kernels::ATTN_BWD_DQ_CROSS),
    ("attn_bwd_dk_cross_acc", kernels::ATTN_BWD_DK_CROSS_ACC),
    ("attn_bwd_dv_cross_acc", kernels::ATTN_BWD_DV_CROSS_ACC),
    // ---- decomposed relative position bias ----
    ("attn_relpos_qr", kernels::ATTN_RELPOS_QR),
    ("attn_relpos_add", kernels::ATTN_RELPOS_ADD),
    ("attn_relpos_drh", kernels::ATTN_RELPOS_DRH),
    ("attn_relpos_drw", kernels::ATTN_RELPOS_DRW),
    ("attn_relpos_dq", kernels::ATTN_RELPOS_DQ),
    ("attn_relpos_dr", kernels::ATTN_RELPOS_DR),
    // ---- fused attention with that bias, for an inference build on a device that runs it ----
    ("flash_attn_cross_relpos", kernels::FLASH_ATTN_CROSS_RELPOS),
    // ---- row softmax of the tensor-core global attention (workgroup per row) ----
    ("softmax_rows", kernels::SOFTMAX_ROWS),
    ("attn_softmax_relpos", kernels::ATTN_SOFTMAX_RELPOS),
    // ---- coalesced cross-attention scores ----
    // `attn_scores_cross` reads the fused KV slab with the KEY index as the
    // fastest thread index, so every lane of a warp lands on its own cache
    // line. SAM-1 global attention is the worst case for that: one span of
    // 4096 keys re-read once per query chunk. Transposing K to key-minor
    // once per span buys the same sweep coalesced loads.
    ("kv_k_headt", kernels::KV_K_HEADT),
    ("attn_scores_cross_kt", kernels::ATTN_SCORES_CROSS_KT),
    // ---- neck resize (DeepSeek-VL: `F.interpolate(bilinear, align_corners=False)`) ----
    ("resize_bilinear", kernels::RESIZE_BILINEAR),
    ("resize_bilinear_dx", kernels::RESIZE_BILINEAR_DX),
    // ---- HD branch: `out = main + hd_alpha * hd` and `d hd_alpha = <d_out, hd>` ----
    ("scale_chan", kernels::SCALE_CHAN),
    ("mul", kernels::MUL),
    ("bias_grad_part", kernels::BIAS_GRAD_PART),
    ("bias_grad_final", kernels::BIAS_GRAD_FINAL),
];

/// Every kernel a `Gpu` running the tower registers, and what a caller building one for it (a vision tower that
/// embeds SAM-1) passes: [`OWN_PIPELINES`], then the shared façade's set, through which the block LayerNorms run
/// ([`Ops::layernorm`], [`Ops::layernorm_bwd`]); the neck's `LayerNorm2d` resolves the same LayerNorm kernels by name.
/// A kernel is compiled on its first dispatch, so the façade kernels the tower never runs cost nothing. Each name
/// once, [`OWN_PIPELINES`]' spelling first.
pub static PIPELINES: LazyLock<Vec<(&'static str, &'static str)>> = LazyLock::new(|| {
    let mut list = OWN_PIPELINES.to_vec();
    model::ops::extend_kernel_list(&mut list, model::ops::kernel_list());
    model::ops::extend_kernel_list(&mut list, model::ops::norm_kernels());
    list
});

/// Partial sums per `hd_alpha` gradient reduction: `bias_grad_part` over a
/// single column, so this is the reduction's whole parallelism. At DeepSeek-VL's
/// 1024x24x24 output each partial folds 2304 elements.
const ALPHA_GRAD_P: u32 = 256;

/// Pipeline indices resolved by NAME.
struct Ids {
    matmul: usize,
    matmul_reg3: usize,
    matmul_dx: usize,
    matmul_dw: usize,
    bias_add: usize,
    bias_grad: usize,
    add2: usize,
    axpy: usize,
    gelu: usize,
    gelu_bwd: usize,
    nlc_nchw: usize,
    nchw_nlc: usize,
    perm: VitPermuteIds,
    cross: CrossIds,
    /// `flash_attn_cross_relpos`, when this device runs it (workgroup reductions, 256-thread workgroups, 48 KiB of
    /// shared memory); an inference build then attends with it instead of the materialized chain.
    flash_rel: Option<usize>,
    /// `softmax_rows`, when this device runs workgroup reductions: the softmax of the tensor-core global attention.
    softmax_rows: Option<usize>,
    /// `attn_softmax_relpos`: the bias and the softmax in one pass; with it the tensor-core attention needs no `softmax_rows`.
    softmax_relpos: Option<usize>,
    /// The coalesced score path both the forward and the backward recompute
    /// dispatch through.
    key_minor: (usize, usize),
    cross_bwd: CrossBwdIds,
    rel: RelPosIds,
    tbl: RelPosTableIds,
    resize: usize,
    resize_dx: usize,
    scale_chan: usize,
    mul: usize,
    bias_grad_part: usize,
    bias_grad_final: usize,
}

impl Ids {
    fn new(g: &Gpu) -> Ids {
        let k = |n: &str| g.kernel_index(n).unwrap_or_else(|| panic!("sam1: kernel {n:?} not registered"));
        Ids {
            matmul: k("matmul"),
            matmul_reg3: k("matmul_reg3"),
            matmul_dx: k("matmul_dx"),
            matmul_dw: k("matmul_dw"),
            bias_add: k("bias_add"),
            bias_grad: k("bias_grad"),
            add2: k("add2"),
            axpy: k("axpy"),
            gelu: k("gelu_erf"),
            gelu_bwd: k("gelu_erf_bwd"),
            nlc_nchw: k("nlc_nchw"),
            nchw_nlc: k("nchw_nlc"),
            perm: VitPermuteIds { embed: k("embed"), row_scatter: k("row_scatter") },
            cross: CrossIds { scores: k("attn_scores_cross"), softmax: k("attn_softmax_cross"), apply: k("attn_apply_cross") },
            flash_rel: g.kernel_index("flash_attn_cross_relpos").filter(|_| block::flash_cross_supported(&g.caps())),
            softmax_rows: g.kernel_index("softmax_rows").filter(|_| g.caps().workgroup_reductions),
            softmax_relpos: g.kernel_index("attn_softmax_relpos").filter(|_| g.caps().workgroup_reductions && g.caps().max_workgroup_size >= 256),
            key_minor: (k("kv_k_headt"), k("attn_scores_cross_kt")),
            cross_bwd: CrossBwdIds::resolve(
                g,
                k("attn_bwd_dscores_cross"),
                k("attn_bwd_dq_cross"),
                k("attn_bwd_dk_cross_acc"),
                k("attn_bwd_dv_cross_acc"),
            ),
            rel: RelPosIds {
                qr: k("attn_relpos_qr"),
                add: k("attn_relpos_add"),
                drh: k("attn_relpos_drh"),
                drw: k("attn_relpos_drw"),
                dq: k("attn_relpos_dq"),
                dr: k("attn_relpos_dr"),
            },
            tbl: RelPosTableIds {
                embed: k("embed"),
                scale_row: k("scale_row"),
                add2: k("add2"),
                nlc_nchw: k("nlc_nchw"),
                emb_bwd: k("emb_bwd"),
            },
            resize: k("resize_bilinear"),
            resize_dx: k("resize_bilinear_dx"),
            scale_chan: k("scale_chan"),
            mul: k("mul"),
            bias_grad_part: k("bias_grad_part"),
            bias_grad_final: k("bias_grad_final"),
        }
    }
}

/// One block's backward scratch -- every buffer written or read ONLY by
/// [`SamEncoder::block_bwd`]. Absent from an inference build; see this module's
/// header for what that saves.
struct BlockBwd {
    d_rel_h: DeviceBuffer,
    d_rel_w: DeviceBuffer,
    d_rh: DeviceBuffer,
    d_rw: DeviceBuffer,
    tbl_scratch: DeviceBuffer,
    d_scores: DeviceBuffer,
    d_res: DeviceBuffer,
    d_ln: DeviceBuffer,
    tmp: DeviceBuffer,
    d_h: DeviceBuffer,
    d_h2: DeviceBuffer,
    d_proj: DeviceBuffer,
    d_ctx: DeviceBuffer,
    d_qkv: DeviceBuffer,
    d_wm: DeviceBuffer,
    d_ln1: DeviceBuffer,
    mean: DeviceBuffer,
    inv: DeviceBuffer,
    d_x: DeviceBuffer,
}

impl BlockBwd {
    /// Point every temporary but `d_x` at `donor`'s. `d_x` is the next block's upstream gradient, so it cannot be
    /// shared with a block whose backward runs adjacent to this one.
    fn share_temporaries(&mut self, donor: &BlockBwd) {
        self.d_rel_h = donor.d_rel_h.clone();
        self.d_rel_w = donor.d_rel_w.clone();
        self.d_rh = donor.d_rh.clone();
        self.d_rw = donor.d_rw.clone();
        self.tbl_scratch = donor.tbl_scratch.clone();
        self.d_scores = donor.d_scores.clone();
        self.d_res = donor.d_res.clone();
        self.d_ln = donor.d_ln.clone();
        self.tmp = donor.tmp.clone();
        self.d_h = donor.d_h.clone();
        self.d_h2 = donor.d_h2.clone();
        self.d_proj = donor.d_proj.clone();
        self.d_ctx = donor.d_ctx.clone();
        self.d_qkv = donor.d_qkv.clone();
        self.d_wm = donor.d_wm.clone();
        self.d_ln1 = donor.d_ln1.clone();
        self.mean = donor.mean.clone();
        self.inv = donor.inv.clone();
    }
}

/// One block's geometry, relative-position machinery and SSA activation cache.
///
/// Every buffer is allocated once and reused by every forward: a gradient check
/// runs hundreds of forwards, and per-forward allocation would dominate it.
struct Block {
    l: u32,
    /// `(qh, qw)` of one attention span -- the window, or the whole grid.
    qh: u32,
    qw: u32,
    /// Window-major rows the attention runs over. `rows` for a global block,
    /// `pad_h * pad_w` for a windowed one.
    attn_rows: u32,
    spans: Vec<(u32, u32)>,
    /// `None` for a global block.
    win: Option<WindowIndex>,

    ax_h: RelPosAxis,
    ax_w: RelPosAxis,
    rel_h: DeviceBuffer,
    rel_w: DeviceBuffer,
    /// The `q . R` tables of EVERY span at once (`[spans, heads, qn, kh]` and `[.., kw]`), for the fused attention
    /// (inference builds on a device that runs it); `None` keeps the span-at-a-time materialized chain.
    rel_all: Option<(DeviceBuffer, DeviceBuffer)>,

    // ---- forward cache (SSA) ----
    /// `[rows + 1, C]`. The extra row is `WindowPlan::padded`'s sentinel and is
    /// zero-cleared by every forward's own submit.
    ln1: DeviceBuffer,
    /// `[attn_rows, C]` -- window-major `ln1`; absent for a global block.
    wm: Option<DeviceBuffer>,
    qkv: DeviceBuffer,
    ctx: DeviceBuffer,
    scores: DeviceBuffer,
    probs: DeviceBuffer,
    /// `[c, max_span]` key-minor K for the coalesced score path.
    kt: DeviceBuffer,
    proj: DeviceBuffer,
    attn_out: DeviceBuffer,
    res: DeviceBuffer,
    ln2: DeviceBuffer,
    h: DeviceBuffer,
    h2: DeviceBuffer,
    mlp_out: DeviceBuffer,
    out: DeviceBuffer,

    /// Backward scratch -- `None` for an inference build.
    bwd: Option<BlockBwd>,
}

impl Block {
    fn new(g: &Gpu, cfg: &SamViTConfig, l: u32, train: bool, fused: bool) -> Block {
        let (c, rows, hd) = (cfg.d_model, cfg.rows(), cfg.head_dim());
        let (qh, qw) = cfg.attn_extent(l);
        let (rh_rows, rw_rows) = cfg.rel_pos_rows(l);
        let (attn_rows, spans, win) = if cfg.is_global(l) {
            (rows, vec![(0u32, rows)], None)
        } else {
            let plan = WindowPlan::padded(cfg.grid_h, cfg.grid_w, cfg.window_h, cfg.window_w);
            assert!(
                plan.ctx_bindable(c),
                "block {l}: a {}x{} window over a {}x{} grid at width {c} produces a span whose \
                 ctx binding offset is not 256 B aligned",
                cfg.window_h,
                cfg.window_w,
                cfg.grid_h,
                cfg.grid_w
            );
            (plan.win_rows(), plan.spans().to_vec(), Some(WindowIndex::new(g, &plan)))
        };
        let span_qn = qh * qw;
        assert_eq!(span_qn, spans[0].1, "block {l}: rel-pos extent {qh}x{qw} != span length {}", spans[0].1);
        let spans_n = spans.len();
        let slab = cfg.n_heads as u64 * cfg.attn_chunk.min(span_qn) as u64 * span_qn as u64;
        let ar = attn_rows as u64;
        let rc = rows as u64 * c as u64;
        let m = rows as u64 * cfg.ffn_hidden as u64;
        Block {
            l,
            qh,
            qw,
            attn_rows,
            spans,
            ax_h: RelPosAxis::new(g, qh, qh, hd, rh_rows),
            ax_w: RelPosAxis::new(g, qw, qw, hd, rw_rows),
            rel_h: g.storage((cfg.n_heads * span_qn * qh) as u64),
            rel_w: g.storage((cfg.n_heads * span_qn * qw) as u64),
            rel_all: (fused && !train).then(|| {
                let n = spans_n as u64 * cfg.n_heads as u64 * span_qn as u64;
                (g.storage(n * qh as u64), g.storage(n * qw as u64))
            }),
            bwd: train.then(|| BlockBwd {
                d_rel_h: g.storage((cfg.n_heads * span_qn * qh) as u64),
                d_rel_w: g.storage((cfg.n_heads * span_qn * qw) as u64),
                d_rh: g.storage((qh * qh * hd) as u64),
                d_rw: g.storage((qw * qw * hd) as u64),
                tbl_scratch: g.storage(((qh * qh).max(qw * qw) * hd) as u64),
                d_scores: g.storage(slab),
                d_res: g.storage(rc),
                d_ln: g.storage(rc),
                tmp: g.storage(rc),
                d_h: g.storage(m),
                d_h2: g.storage(m),
                d_proj: g.storage(ar * c as u64),
                d_ctx: g.storage(ar * c as u64),
                d_qkv: g.storage(ar * 3 * c as u64),
                d_wm: g.storage(ar * c as u64),
                d_ln1: g.storage(rc),
                mean: g.storage(rows as u64),
                inv: g.storage(rows as u64),
                d_x: g.storage(rc),
            }),
            ln1: g.storage((rows as u64 + 1) * c as u64),
            wm: win.is_some().then(|| g.storage(ar * c as u64)),
            qkv: g.storage(ar * 3 * c as u64),
            ctx: g.storage(ar * c as u64),
            scores: g.storage(slab),
            probs: g.storage(slab),
            kt: g.storage(c as u64 * span_qn as u64),
            proj: g.storage(ar * c as u64),
            attn_out: g.storage(rc),
            res: g.storage(rc),
            ln2: g.storage(rc),
            h: g.storage(m),
            h2: g.storage(m),
            mlp_out: g.storage(rc),
            out: g.storage(rc),
            win,
        }
    }

    /// An inference build runs its blocks one after another, so they need one set of activation buffers, not twelve: the blocks of one kind
    /// (global, windowed) share the first one's scratch. Each keeps its own `out` (the next block's input, and a tap the HD branch reads).
    /// A training build keeps every block's activations: its backward reads them. At the served size this is ~5 GiB per tower set.
    fn share_scratch(blocks: &mut [Block]) {
        for global in [true, false] {
            let kind: Vec<usize> = (0..blocks.len()).filter(|&i| blocks[i].win.is_none() == global).collect();
            let Some((&first, rest)) = kind.split_first() else { continue };
            let donor = (
                blocks[first].ln1.clone(),
                blocks[first].wm.clone(),
                blocks[first].qkv.clone(),
                blocks[first].ctx.clone(),
                blocks[first].scores.clone(),
                blocks[first].probs.clone(),
                blocks[first].kt.clone(),
                blocks[first].proj.clone(),
                blocks[first].attn_out.clone(),
                blocks[first].res.clone(),
                blocks[first].ln2.clone(),
                blocks[first].h.clone(),
                blocks[first].h2.clone(),
                blocks[first].mlp_out.clone(),
            );
            for &i in rest {
                let b = &mut blocks[i];
                (b.ln1, b.wm, b.qkv, b.ctx, b.scores, b.probs, b.kt, b.proj, b.attn_out, b.res, b.ln2, b.h, b.h2, b.mlp_out) = donor.clone();
            }
        }
    }

    /// The backward scratch, or a panic naming the build that lacks it.
    fn bwd(&self) -> &BlockBwd {
        self.bwd.as_ref().expect("sam1: this is an inference build (train = false); it has no backward scratch")
    }

    /// Whether `other` has this block's buffer shapes (windowed blocks share one, global blocks another).
    fn same_geometry(&self, other: &Block) -> bool {
        (self.attn_rows, self.qh, self.qw, self.win.is_some()) == (other.attn_rows, other.qh, other.qw, other.win.is_some())
    }

    /// Point every intermediate the backward reads, and every backward temporary but the input gradient `d_x`,
    /// at `donor`'s buffers, releasing this block's own. Only the output `out` stays the block's. The shared
    /// buffers hold whichever block last ran, so the backward rebuilds this block's before reading them
    /// ([`SamEncoder::block_fwd`]).
    fn share_intermediates(&mut self, donor: &Block) {
        assert!(self.same_geometry(donor), "sam1: block {} cannot share buffers with block {} of a different geometry", self.l, donor.l);
        self.ln1 = donor.ln1.clone();
        self.wm = donor.wm.clone();
        self.qkv = donor.qkv.clone();
        self.ctx = donor.ctx.clone();
        self.scores = donor.scores.clone();
        self.probs = donor.probs.clone();
        self.kt = donor.kt.clone();
        self.proj = donor.proj.clone();
        self.attn_out = donor.attn_out.clone();
        self.res = donor.res.clone();
        self.ln2 = donor.ln2.clone();
        self.h = donor.h.clone();
        self.h2 = donor.h2.clone();
        self.mlp_out = donor.mlp_out.clone();
        self.rel_h = donor.rel_h.clone();
        self.rel_w = donor.rel_w.clone();
        if let (Some(mine), Some(theirs)) = (&mut self.bwd, &donor.bwd) {
            mine.share_temporaries(theirs);
        }
    }

    fn p(&self, leaf: &str) -> String {
        format!("vision.sam.blocks.{}.{leaf}", self.l)
    }

    /// The block's tensor names, in manifest order -- used to prove this
    /// crate's graph and its config agree about what exists.
    fn param_names(&self) -> Vec<String> {
        [
            "norm1.weight",
            "norm1.bias",
            "attn.qkv.weight",
            "attn.qkv.bias",
            "attn.proj.weight",
            "attn.proj.bias",
            "attn.rel_pos_h",
            "attn.rel_pos_w",
            "norm2.weight",
            "norm2.bias",
            "mlp.fc1.weight",
            "mlp.fc1.bias",
            "mlp.fc2.weight",
            "mlp.fc2.bias",
        ]
        .iter()
        .map(|leaf| self.p(leaf))
        .collect()
    }

    /// This block's coalesced score path, bound to its own `kt` scratch.
    fn key_minor<'a>(&'a self, ids: &Ids) -> block::KeyMinor<'a> {
        block::KeyMinor { transpose: ids.key_minor.0, scores: ids.key_minor.1, kt: &self.kt }
    }

    fn relpos(&self, ids: &Ids, bwd: bool) -> RelPos<'_> {
        RelPos {
            ids: ids.rel,
            qh: self.qh,
            qw: self.qw,
            kh: self.qh,
            kw: self.qw,
            rh_t: &self.ax_h.r_t,
            rw_t: &self.ax_w.r_t,
            rel_h: &self.rel_h,
            rel_w: &self.rel_w,
            bwd: bwd.then(|| RelPosBwd {
                rh: &self.ax_h.r,
                rw: &self.ax_w.r,
                d_rh: &self.bwd().d_rh,
                d_rw: &self.bwd().d_rw,
                d_rel_h: &self.bwd().d_rel_h,
                d_rel_w: &self.bwd().d_rel_w,
                // The FIRST span assigns; every later window of the same block
                // accumulates onto it, which `chunked_bidir_bwd` handles.
                acc0: false,
            }),
        }
    }

    /// `[table_rows, head_dim]` -> the dense `[q_ext, k_ext, head_dim]` tables.
    /// Re-run every pass: the learned tables are leaf parameters and a
    /// gradient check moves them between forwards.
    fn build_tables(&self, g: &Gpu, ids: &Ids, ps: &ParamStore, steps: &mut Vec<Step>) {
        self.ax_h.build_fwd(g, &ids.tbl, ps.w(&self.p("attn.rel_pos_h")), steps);
        self.ax_w.build_fwd(g, &ids.tbl, ps.w(&self.p("attn.rel_pos_w")), steps);
    }
}

/// The tower-level backward scratch: the patch-embed adjoint and the image
/// gradient. Like [`BlockBwd`], nothing but [`SamEncoder::backward`] touches
/// it, so an inference build omits it.
struct SamBwd {
    /// `[1, 3, image_h, image_w]`.
    d_image: DeviceBuffer,
    d_embed_nchw: DeviceBuffer,
}

/// A raw (no norm, no activation, no bias) conv spec -- every conv of the
/// neck and the compressor.
fn raw_conv(cout: u32, k: u32, stride: u32, pad: u32) -> ConvSpec {
    ConvSpec { cout, k, stride, pad, groups: 1, dilation: 1, norm: Norm::None, act: Act::None, bias: false }
}

/// A bilinear resize, `align_corners = false` -- torch's `F.interpolate`
/// default half-pixel mapping.
struct Resize {
    src: Shape,
    dst: Shape,
    out: DeviceBuffer,
}

impl Resize {
    /// `resize_bilinear{,_dx}`'s `[N, C, H, W, Ho, Wo, align_corners]`.
    fn params(&self) -> [u32; 7] {
        [self.src.n, self.src.c, self.src.h, self.src.w, self.dst.h, self.dst.w, 0]
    }
}

/// One head's backward scratch, in adjoint order.
struct HeadBwd {
    d_comp1: DeviceBuffer,
    /// Present iff the head resizes.
    d_resized: Option<DeviceBuffer>,
    d_norm2: DeviceBuffer,
    d_conv2: DeviceBuffer,
    d_norm1: DeviceBuffer,
    d_conv1: DeviceBuffer,
    /// `[1, C, grid_h, grid_w]` -- the gradient w.r.t. the head's NCHW input.
    d_feats: DeviceBuffer,
    /// `[rows, C]` -- the same, back in NLC: the gradient w.r.t. the tapped
    /// block's output. Its own buffer, NOT that block's `d_x`, so no block ever
    /// reads and writes one buffer in the same submit.
    d_top: DeviceBuffer,
}

/// Everything after the ViT blocks on one path: NLC -> NCHW, the neck
/// (`Conv 1x1 -> LayerNorm2d -> Conv 3x3 -> LayerNorm2d`), the optional
/// [`SamViTConfig::neck_resize`], and the two stride-2 compressor convs.
///
/// The main path owns one and the HD branch a second. Both heads' compressor
/// convs name the SAME `vision.sam.compress.*` tensors: the weights are read
/// twice, and because `conv2d_dw` ACCUMULATES into the ParamStore gradient,
/// running both heads' backwards sums the two uses with no extra dispatch.
struct Head {
    /// `[1, C, grid_h, grid_w]` -- the tapped block's output, in NCHW.
    feats: DeviceBuffer,
    neck_c1: Conv,
    neck_n1: LayerNorm2d,
    neck_c2: Conv,
    neck_n2: LayerNorm2d,
    resize: Option<Resize>,
    comp_c1: Conv,
    comp_c2: Conv,
    bwd: Option<HeadBwd>,
}

impl Head {
    fn new(ctx: &Ctx, cfg: &SamViTConfig, neck: &str, train: bool) -> Head {
        let g = ctx.gpu;
        let grid = Shape::new(1, cfg.d_model, cfg.grid_h, cfg.grid_w);
        let conv = |name: &str, input: Shape, spec: ConvSpec| Conv::with_names(ctx, name, ConvNames::torch_flat(name), input, spec, false);
        let neck_c1 = conv(&format!("{neck}.conv1"), grid, raw_conv(cfg.neck_channels, 1, 1, 0));
        let neck_n1 = LayerNorm2d::new(ctx, Ln2dNames::torch(&format!("{neck}.norm1")), neck_c1.out_shape, cfg.eps);
        let neck_c2 = conv(&format!("{neck}.conv2"), neck_c1.out_shape, raw_conv(cfg.neck_channels, 3, 1, 1));
        let neck_n2 = LayerNorm2d::new(ctx, Ln2dNames::torch(&format!("{neck}.norm2")), neck_c2.out_shape, cfg.eps);
        let resize = cfg.neck_resize.map(|(h, w)| {
            let src = neck_n2.shape;
            let dst = Shape::new(src.n, src.c, h, w);
            Resize { src, dst, out: g.storage(dst.numel() as u64) }
        });
        let comp_in = resize.as_ref().map_or(neck_n2.shape, |r| r.dst);
        let comp_c1 = conv("vision.sam.compress.conv1", comp_in, raw_conv(cfg.compress_mid, 3, 2, 1));
        let comp_c2 = conv("vision.sam.compress.conv2", comp_c1.out_shape, raw_conv(cfg.compress_out, 3, 2, 1));
        let (ch, cw) = cfg.compress_grid();
        assert_eq!(comp_c2.out_shape, Shape::new(1, cfg.compress_out, ch, cw), "compressor output disagrees with the config");
        let st = |n: u32| g.storage(n as u64);
        let bwd = train.then(|| HeadBwd {
            d_comp1: st(comp_c1.out_shape.numel()),
            d_resized: resize.as_ref().map(|r| st(r.dst.numel())),
            d_norm2: st(neck_n2.shape.numel()),
            d_conv2: st(neck_c2.out_shape.numel()),
            d_norm1: st(neck_n1.shape.numel()),
            d_conv1: st(neck_c1.out_shape.numel()),
            d_feats: st(grid.numel()),
            d_top: st(grid.numel()),
        });
        Head { feats: st(grid.numel()), neck_c1, neck_n1, neck_c2, neck_n2, resize, comp_c1, comp_c2, bwd }
    }

    fn bwd(&self) -> &HeadBwd {
        self.bwd.as_ref().expect("sam1: this is an inference build (train = false); it has no backward scratch")
    }

    /// The neck's tensors (never the shared compressor's).
    fn neck_params(&self) -> Vec<String> {
        let convs = [&self.neck_c1, &self.neck_c2].into_iter().flat_map(|cv| cv.param_list());
        let norms = [&self.neck_n1, &self.neck_n2].into_iter().flat_map(|ln| ln.param_list());
        convs.chain(norms).map(|(n, _)| n).collect()
    }

    fn compressor_params(&self) -> Vec<String> {
        [&self.comp_c1, &self.comp_c2].into_iter().flat_map(|cv| cv.param_list()).map(|(n, _)| n).collect()
    }

    /// What the compressor reads: the resized neck output, or the neck output.
    fn compress_in(&self) -> &DeviceBuffer {
        self.resize.as_ref().map_or(self.neck_n2.out(), |r| &r.out)
    }

    fn output(&self) -> &DeviceBuffer {
        self.comp_c2.out()
    }

    /// `tokens` `[rows, C]` NLC -> the compressor output.
    fn forward(&self, ctx: &Ctx, ids: &Ids, ps: &ParamStore, tokens: &DeviceBuffer, perm: &[u32; 3]) {
        let g = ctx.gpu;
        g.submit(&[], &[g.step(ids.nlc_nchw, &[tokens, &self.feats], perm, perm[0])]);
        self.neck_c1.forward(ctx, ps, &self.feats);
        self.neck_n1.forward(ctx, ps, self.neck_c1.out());
        self.neck_c2.forward(ctx, ps, self.neck_n1.out());
        self.neck_n2.forward(ctx, ps, self.neck_c2.out());
        if let Some(r) = &self.resize {
            g.submit(&[], &[g.step(ids.resize, &[self.neck_n2.out(), &r.out], &r.params(), r.dst.numel())]);
        }
        self.comp_c1.forward(ctx, ps, self.compress_in());
        self.comp_c2.forward(ctx, ps, self.comp_c1.out());
    }

    /// `d_out` (w.r.t. the compressor output) -> [`HeadBwd::d_top`], parameter
    /// gradients accumulated into the ParamStore.
    fn backward(&self, ctx: &Ctx, ids: &Ids, ps: &ParamStore, d_out: &DeviceBuffer, perm: &[u32; 3]) {
        let g = ctx.gpu;
        let bw = self.bwd();
        self.comp_c2.backward(ctx, ps, self.comp_c1.out(), d_out, &bw.d_comp1);
        match (&self.resize, &bw.d_resized) {
            (Some(r), Some(d_resized)) => {
                self.comp_c1.backward(ctx, ps, &r.out, &bw.d_comp1, d_resized);
                // `resize_bilinear_dx` gathers, so it ASSIGNS every element of
                // `d_norm2` -- nothing to clear.
                g.submit(&[], &[g.step(ids.resize_dx, &[d_resized, &bw.d_norm2], &r.params(), r.src.numel())]);
            }
            _ => self.comp_c1.backward(ctx, ps, self.neck_n2.out(), &bw.d_comp1, &bw.d_norm2),
        }
        self.neck_n2.backward(ctx, ps, &bw.d_norm2, &bw.d_conv2);
        self.neck_c2.backward(ctx, ps, self.neck_n1.out(), &bw.d_conv2, &bw.d_norm1);
        self.neck_n1.backward(ctx, ps, &bw.d_norm1, &bw.d_conv1);
        self.neck_c1.backward(ctx, ps, &self.feats, &bw.d_conv1, &bw.d_feats);
        g.submit(&[], &[g.step(ids.nchw_nlc, &[&bw.d_feats, &bw.d_top], perm, perm[0])]);
    }

    /// The head's stages in dispatch order, each with its element count.
    fn stages(&self) -> Vec<(&'static str, &DeviceBuffer, usize)> {
        let n = |c: &Conv| c.out_shape.numel() as usize;
        let mut v = vec![
            ("neck_conv1", self.neck_c1.out(), n(&self.neck_c1)),
            ("neck_norm1", self.neck_n1.out(), self.neck_n1.shape.numel() as usize),
            ("neck_conv2", self.neck_c2.out(), n(&self.neck_c2)),
            ("neck_norm2", self.neck_n2.out(), self.neck_n2.shape.numel() as usize),
        ];
        if let Some(r) = &self.resize {
            v.push(("neck_resize", &r.out, r.dst.numel() as usize));
        }
        v.push(("compress1", self.comp_c1.out(), n(&self.comp_c1)));
        v.push(("compress2", self.comp_c2.out(), n(&self.comp_c2)));
        v
    }
}

/// DeepSeek-VL's HD branch ([`SamViTConfig::hd_branch`]): a second [`Head`]
/// over the first global block's output, scaled by `hd_alpha` and added to the
/// main head's output.
struct Hd {
    /// The tapped block.
    block: usize,
    head: Head,
    /// `hd_alpha * head output`.
    scaled: DeviceBuffer,
    /// The tower output: main head output + `scaled`.
    out: DeviceBuffer,
    bwd: Option<HdBwd>,
}

impl Hd {
    fn bwd(&self) -> &HdBwd {
        self.bwd.as_ref().expect("sam1: this is an inference build (train = false); it has no backward scratch")
    }
}

struct HdBwd {
    /// `hd_alpha * d_out` -- the HD head's upstream gradient.
    d_head: DeviceBuffer,
    /// `d_out * head output`, elementwise, reduced into `hd_alpha`'s gradient.
    prod: DeviceBuffer,
    part: DeviceBuffer,
    /// `[rows, C]` -- the tapped block's full upstream gradient: the next
    /// block's `d_x` plus the HD head's `d_top`.
    d_join: DeviceBuffer,
}

/// The SAM-1 tower: image in, `[1, compress_out, grid_h/4, grid_w/4]` out, plus
/// the full analytic backward of a scalar objective on that output.
pub struct SamEncoder {
    pub gpu: Gpu,
    /// The shared façade the block LayerNorms run through, on a handle shared with [`Self::gpu`].
    ops: Ops,
    pub cfg: SamViTConfig,
    pub ps: ParamStore,
    ids: Ids,
    conv_ids: vision::ConvKernelIds,

    patch: Conv,
    /// Neck, optional resize and compressor over the last block's output.
    head: Head,
    /// `None` without [`SamViTConfig::hd_branch`].
    hd: Option<Hd>,
    blocks: Vec<Block>,

    /// `[1, 3, image_h, image_w]` -- the fixed input.
    image: DeviceBuffer,
    /// `[rows, C]` NLC patch tokens, and the same plus `pos_embed`.
    patch_nlc: DeviceBuffer,
    embed: DeviceBuffer,

    /// Fixed unit-scale direction defining the scalar objective.
    dir: Vec<f32>,
    d_out: DeviceBuffer,
    fwd_done: Cell<bool>,
    /// What the backward keeps of the forward ([`SamEncoder::set_saved_policy`]).
    saved: SavedPolicy,
    /// Tower-level backward scratch -- `None` for an inference build.
    bwd: Option<SamBwd>,
    /// The tensor-core GEMM the inference build's linears run on, when the device has one. `None` for the
    /// training build (its gradient checks are stated against the fp32 kernels) and under a pinned reference.
    tensor_cores: Option<LibraryGemmProvider>,
    /// Scratch of the global blocks' attention on tensor cores; `Some` only with [`Self::tensor_cores`].
    tc_attn: Option<TcAttention>,
    /// Global blocks the last [`Self::run`] attended through tensor cores.
    tc_attn_blocks: Cell<u32>,
    /// The blocks' relative-position tables are current. They depend on weights alone, so an inference build derives them
    /// once, on its first pass, and again only after a weight write; a training build re-derives them every pass.
    tables_ready: Cell<bool>,
}

/// The score and probability slabs of attention on tensor cores, `[heads, chunk, keys]` each: a global block runs its
/// queries `chunk` rows at a time through `Q K^T`, the relative-position bias, a row softmax and `P V`.
struct TcAttention {
    scores: DeviceBuffer,
    probs: DeviceBuffer,
    /// Query rows per pass.
    chunk: u32,
}

/// Query rows a global block's tensor-core attention handles per pass: the score slab is `heads * chunk * keys`
/// floats (200 MB at SAM ViT-B's 4096 keys), twice.
const TC_ATTN_CHUNK: u32 = 1024;

/// Keys per row `attn_softmax_relpos` holds in registers (32 per thread of its 256).
const MAX_FUSED_SOFTMAX_KEYS: u32 = 8192;

impl SamEncoder {
    /// Trainable build from an eager map. Exactly
    /// [`Self::new_on`]`(gpu, cfg, init, seed, true)` - the signature and the
    /// behaviour every existing caller already has.
    pub fn new(gpu: Gpu, cfg: SamViTConfig, init: &HashMap<String, Vec<f32>>, seed: u64) -> SamEncoder {
        SamEncoder::new_on(gpu, cfg, init, seed, true)
    }

    /// Build the graph and upload the weights, streaming.
    ///
    /// `src` must name every tensor of [`SamViTConfig::param_list`]. It is a
    /// [`checkpoint::TensorSource`], so an eager `&HashMap<String, Vec<f32>>`
    /// coerces (that is what [`Self::new`] passes) **and** an mmap-backed
    /// `WeightReader` / `MmapGguf` works with peak host allocation of one
    /// tensor - the whole model is never a second host copy.
    ///
    /// `train` picks the parameter role and whether the backward scratch is
    /// allocated at all; see this module's header for the two costs it decides.
    /// Shaped after `DeepseekV2::new_on`, deliberately: one `_on` builder
    /// carrying both, with named wrappers over it.
    pub fn new_on(
        gpu: Gpu,
        cfg: SamViTConfig,
        src: &dyn checkpoint::TensorSource,
        seed: u64,
        train: bool,
    ) -> SamEncoder {
        cfg.check_bindable();
        let ids = Ids::new(&gpu);
        let conv_ids = vision::ConvKernelIds::resolve(&PIPELINES);
        let role = if train { Role::Trainable } else { Role::Frozen };
        let roles: Vec<(String, usize, Role)> =
            cfg.param_list().into_iter().map(|(n, numel)| (n, numel, role)).collect();
        let ps = ParamStore::new_with_roles_src(&gpu, roles, src);
        let (c, rows) = (cfg.d_model, cfg.rows());

        let ctx = Ctx::new(&gpu, &conv_ids);
        let img = Shape::new(1, 3, cfg.image_h(), cfg.image_w());
        let patch = Conv::with_names(
            &ctx,
            "vision.sam.patch_embed",
            ConvNames::torch_flat("vision.sam.patch_embed"),
            img,
            raw_conv(c, cfg.patch_size, cfg.patch_size, 0).with_bias(),
            false,
        );
        assert_eq!(patch.out_shape, Shape::new(1, c, cfg.grid_h, cfg.grid_w), "patch embed must produce the config's grid");

        let head = Head::new(&ctx, &cfg, NECK, train);
        let hd = cfg.hd_block().map(|l| {
            let head = Head::new(&ctx, &cfg, NECK_HD, train);
            let n = head.comp_c2.out_shape.numel() as u64;
            Hd {
                block: l as usize,
                bwd: train.then(|| HdBwd {
                    d_head: gpu.storage(n),
                    prod: gpu.storage(n),
                    part: gpu.storage(ALPHA_GRAD_P as u64),
                    d_join: gpu.storage(rows as u64 * c as u64),
                }),
                head,
                scaled: gpu.storage(n),
                out: gpu.storage(n),
            }
        });

        let mut blocks: Vec<Block> = (0..cfg.n_layers).map(|l| Block::new(&gpu, &cfg, l, train, ids.flash_rel.is_some() && cfg.head_dim() <= 128)).collect();
        if !train {
            Block::share_scratch(&mut blocks);
        }

        // Two-way coverage between the graph and the manifest: every tensor the
        // graph reads is declared, and every declared tensor is read. Without
        // this a renamed leaf is a silently frozen parameter, not an error.
        let mut used: Vec<String> = vec!["vision.sam.pos_embed".to_string()];
        used.extend(patch.param_list().into_iter().map(|(n, _)| n));
        used.extend(head.neck_params());
        used.extend(head.compressor_params());
        if let Some(hd) = &hd {
            used.extend(hd.head.neck_params());
            used.push(HD_ALPHA.to_string());
            // The HD head reads the main head's compressor tensors -- the one
            // intended double read, so it is asserted rather than counted.
            assert_eq!(hd.head.compressor_params(), head.compressor_params(), "the HD branch must share the compressor weights");
        }
        for b in &blocks {
            used.extend(b.param_names());
        }
        let declared: HashSet<String> = cfg.param_list().into_iter().map(|(n, _)| n).collect();
        let used_set: HashSet<String> = used.iter().cloned().collect();
        assert_eq!(used.len(), used_set.len(), "sam1: a tensor is claimed by two stages");
        let missing: Vec<&String> = declared.difference(&used_set).collect();
        let extra: Vec<&String> = used_set.difference(&declared).collect();
        assert!(missing.is_empty() && extra.is_empty(), "sam1 manifest/graph mismatch: unread {missing:?}, undeclared {extra:?}");

        let mut rng = data::rng::Rng::new(seed ^ 0x5A11);
        let image: Vec<f32> = (0..img.numel() as usize).map(|_| rng.next_f32() - 0.5).collect();
        let dir: Vec<f32> = (0..head.comp_c2.out_shape.numel() as usize).map(|_| rng.next_f32() - 0.5).collect();

        let bwd = train.then(|| SamBwd {
            d_image: gpu.storage(img.numel() as u64),
            d_embed_nchw: gpu.storage(rows as u64 * c as u64),
        });
        let tensor_cores = (!train).then(|| LibraryGemmProvider::for_gpu(&gpu, GemmPrecision::Auto)).filter(LibraryGemmProvider::tf32_enabled);
        let tc_attn = tensor_cores.as_ref().and_then(|_| Self::tc_attention(&gpu, &cfg, &ids));
        SamEncoder {
            image: gpu.storage_init("sam1_image", &image),
            patch_nlc: gpu.storage(rows as u64 * c as u64),
            embed: gpu.storage(rows as u64 * c as u64),
            d_out: gpu.storage_init("sam1_dir", &dir),
            bwd,
            dir,
            fwd_done: Cell::new(false),
            saved: SavedPolicy::Keep,
            ops: Ops::new(gpu.share()).unwrap_or_else(|e| panic!("sam1: the tower's Gpu lacks the shared kernel set (sam1::PIPELINES): {e}")),
            gpu,
            cfg,
            ps,
            ids,
            conv_ids,
            patch,
            head,
            hd,
            blocks,
            tensor_cores,
            tc_attn,
            tc_attn_blocks: Cell::new(0),
            tables_ready: Cell::new(false),
        }
    }

    /// The scratch for global blocks' attention on tensor cores, if the model has a global block and the device runs
    /// the row softmax.
    fn tc_attention(gpu: &Gpu, cfg: &SamViTConfig, ids: &Ids) -> Option<TcAttention> {
        ids.softmax_rows?;
        let keys = (0..cfg.n_layers).any(|l| cfg.is_global(l)).then(|| cfg.rows())?;
        let chunk = keys.min(TC_ATTN_CHUNK);
        let slab = cfg.n_heads as u64 * chunk as u64 * keys as u64;
        Some(TcAttention { scores: gpu.storage(slab), probs: gpu.storage(slab), chunk })
    }

    /// Pin the arithmetic of the inference build's linears: [`GemmPrecision::Fp32Reference`] runs the fp32
    /// kernels (what parity gates are stated against), anything else the tensor cores where the device has them.
    /// The training build is always the fp32 reference.
    pub fn set_gemm_precision(&mut self, precision: GemmPrecision) {
        self.tensor_cores = (self.bwd.is_none()).then(|| LibraryGemmProvider::for_gpu(&self.gpu, precision)).filter(LibraryGemmProvider::tf32_enabled);
        self.tc_attn = self.tensor_cores.as_ref().and_then(|_| Self::tc_attention(&self.gpu, &self.cfg, &self.ids));
    }

    /// Whether the linears run on tensor cores (TF32 products of the fp32 weights as stored).
    pub fn uses_tensor_cores(&self) -> bool {
        self.tensor_cores.is_some()
    }

    /// Frozen (forward-only) build: every parameter `Role::Frozen`, no backward
    /// scratch. The forward graph is bit-identically the one [`Self::new`]
    /// records - only what is *allocated* differs.
    pub fn new_inference(gpu: Gpu, cfg: SamViTConfig, src: &dyn checkpoint::TensorSource, seed: u64) -> SamEncoder {
        SamEncoder::new_on(gpu, cfg, src, seed, false)
    }

    /// Convenience: a fresh trainable encoder on `gpu` with deterministic dense
    /// weights.
    pub fn with_dense_init(gpu: Gpu, cfg: SamViTConfig, seed: u64) -> SamEncoder {
        let init = crate::init::init_dense(&cfg, seed);
        SamEncoder::new(gpu, cfg, &init, seed)
    }

    /// Keep what `policy` names of the forward: every block's intermediates ([`SavedPolicy::Keep`]), or only each
    /// block's output, the block rebuilt from its input before its backward ([`SavedPolicy::Recompute`]). The
    /// rebuilt values are the forward's, bit for bit (same kernels, same inputs). Blocks of one geometry share one
    /// set of intermediates and backward temporaries, and the blocks' input gradients alternate between two
    /// buffers. Under `Recompute` the per-block taps ([`Self::block_norm1`], [`Self::block_attn_res`]) hold the
    /// values of whichever block ran last. The tower has no residual stream to narrow, so a narrow saved format is
    /// refused by name, as is going back to keeping everything.
    pub fn set_saved_policy(&mut self, policy: SavedPolicy) -> Result<(), String> {
        if let SavedPolicy::Quantized(format) = policy {
            return Err(format!("sam1 recomputes its blocks from their f32 inputs; {format:?} saved boundaries do not apply"));
        }
        if !self.saved.narrows_to(policy) {
            return Err(format!("sam1: a tower keeping {:?} cannot go back to {policy:?}", self.saved));
        }
        if policy.recomputes() && !self.saved.recomputes() {
            for i in 1..self.blocks.len() {
                let (earlier, rest) = self.blocks.split_at_mut(i);
                if let Some(donor) = earlier.iter().find(|d| d.same_geometry(&rest[0])) {
                    rest[0].share_intermediates(donor);
                }
            }
            for i in 2..self.blocks.len() {
                let pair_x = self.blocks[i % 2].bwd.as_ref().map(|b| b.d_x.clone());
                if let (Some(x), Some(bwd)) = (pair_x, self.blocks[i].bwd.as_mut()) {
                    bwd.d_x = x;
                }
            }
            self.fwd_done.set(false);
        }
        self.saved = policy;
        Ok(())
    }

    /// Whether this build can run [`Self::backward`] (i.e. was built with
    /// `train = true`).
    pub fn is_trainable(&self) -> bool {
        self.bwd.is_some()
    }

    fn bwd(&self) -> &SamBwd {
        self.bwd.as_ref().expect(
            "sam1: this is an inference build (train = false); it allocated no gradient buffers. \
             Build with SamEncoder::new / new_on(.., train = true) to run the backward.",
        )
    }

    fn ctx(&self) -> Ctx<'_> {
        Ctx::new(&self.gpu, &self.conv_ids)
    }

    /// Forward-GEMM kernel + dispatch threads for a `[m,k]x[k,n]` linear,
    /// picked on the output dims -- `block::pick_gemm`'s measured crossover
    /// (`m >= 8 && n >= 128` takes the 128x128 register-tiled kernel), the same
    /// rule `crates/clip` and `crates/deepseekv2` already apply to their own
    /// GEMMs. Every block's QKV/proj/fc1/fc2 linear in this tower runs at
    /// `m` in the hundreds to thousands (windowed OR global -- both are far
    /// above the crossover), so this was previously ALWAYS the one-thread-
    /// per-output-element naive kernel: the register-tiled sibling
    /// (`matmul_reg3`) was registered by every other model in this crate's own
    /// composite (`crates/clip`, `crates/deepseekv2`) but never wired in here.
    fn gemm(&self, m: u32, n: u32) -> (usize, gpu_core::Dispatch) {
        block::pick_gemm(m as usize, n as usize, self.ids.matmul, self.ids.matmul_reg3, false)
    }

    /// `out[rows, n] = x[rows, k] . w[n, k]^T`: a tensor-core TF32 product where the device runs one, else the
    /// fp32 kernel [`Self::gemm`] picks.
    fn linear(&self, steps: &mut Vec<Step>, x: &DeviceBuffer, w: &DeviceBuffer, out: &DeviceBuffer, (rows, k, n): (u32, u32, u32)) {
        let whole = |buf| Operand { buf, range: (0, 0) };
        if let Some(tc) = &self.tensor_cores {
            if tc.forward_tf32(&self.gpu, steps, &whole(x), &whole(w), &whole(out), rows, n, k) {
                return;
            }
        }
        let (kernel, threads) = self.gemm(rows, n);
        steps.push(self.gpu.dispatch(kernel, &[x, w, out], &[rows, k, n], threads));
    }

    /// A global block's attention as two batched TF32 products around the bias and a row softmax, `chunk` query rows at a
    /// time: `S = Q K^T / sqrt(d)`, `S += rel_h + rel_w`, `P = softmax(S)`, `ctx = P V`. The fused kernel multiplies on
    /// fp32 cores and pads every tile to 128 channels; these are tensor-core products over the heads at once. Pushes
    /// nothing and answers `false` when the device offers no such products for these shapes.
    fn attend_on_tensor_cores(&self, b: &Block, rel: &RelPos<'_>, steps: &mut Vec<Step>) -> bool {
        let (Some(tc), Some(ws), Some(softmax)) = (&self.tensor_cores, &self.tc_attn, self.ids.softmax_rows) else { return false };
        let (g, cfg) = (&self.gpu, &self.cfg);
        let (c, heads, hd, keys) = (cfg.d_model, cfg.n_heads, cfg.head_dim(), b.attn_rows);
        let whole = |buf| Operand { buf, range: (0, 0) };
        let at = |buf, word: u32| Operand { buf, range: (word as u64, 0) };
        rel.check_span(keys);
        let mut local = Vec::new();
        rel.qr_steps(g, heads, hd, &b.qkv, 3 * c, 0, (&b.rel_h, &b.rel_w), (0, 0), 1, &mut local);
        let mut q0 = 0;
        while q0 < keys {
            let qn = ws.chunk.min(keys - q0);
            let scores = BatchedProduct { batch: heads, m: qn, n: keys, k: hd, lda: 3 * c, ldb: 3 * c, ldc: keys, stride_a: hd as i64, stride_b: hd as i64, stride_c: qn as i64 * keys as i64, alpha: 1.0 / (hd as f32).sqrt() };
            let apply = BatchedProduct { batch: heads, m: qn, n: hd, k: keys, lda: keys, ldb: 3 * c, ldc: c, stride_a: qn as i64 * keys as i64, stride_b: hd as i64, stride_c: hd as i64, alpha: 1.0 };
            let ok = tc.bmm_nt_tf32(g, &mut local, &at(&b.qkv, q0 * 3 * c), &at(&b.qkv, c), &whole(&ws.scores), &scores);
            if !ok {
                return false;
            }
            match self.ids.softmax_relpos.filter(|_| keys <= MAX_FUSED_SOFTMAX_KEYS) {
                // The bias and the softmax in one pass over the slab.
                Some(fused) => {
                    let p = [heads * qn, keys, qn, q0, rel.span_qn(), rel.kh, rel.kw];
                    local.push(g.dispatch(fused, &[&ws.scores, &b.rel_h, &b.rel_w, &ws.probs], &p, gpu_core::Dispatch::Workgroups(heads * qn)));
                }
                None => {
                    local.push(rel.add_step(g, heads, qn, keys, q0, &ws.scores));
                    local.push(g.dispatch(softmax, &[&ws.scores, &ws.probs], &[heads * qn, keys], gpu_core::Dispatch::Workgroups(heads * qn)));
                }
            }
            if !tc.bmm_nn_tf32(g, &mut local, &whole(&ws.probs), &at(&b.qkv, 2 * c), &at(&b.ctx, q0 * c), &apply) {
                return false;
            }
            q0 += qn;
        }
        steps.append(&mut local);
        self.tc_attn_blocks.set(self.tc_attn_blocks.get() + 1);
        true
    }

    /// Whether the fused relative-position attention runs on tensor cores for this block: the device redirects the
    /// kernel to its native fp16 form for the block's span shape. That one pass over q, k, v beats the batched
    /// products with a materialized score slab, so a global block prefers it.
    fn flash_on_tensor_cores(&self, b: &Block) -> bool {
        let (Some(kind), Some(_)) = (self.ids.flash_rel, &b.rel_all) else { return false };
        let (c, heads, hd, qn) = (self.cfg.d_model, self.cfg.n_heads, self.cfg.head_dim(), b.qh * b.qw);
        let params = [b.spans.len() as u32, heads, qn, qn, hd, 3 * c, 0, 3 * c, c, 3 * c, 2 * c, c, b.qh, b.qw];
        self.gpu.native_kernel_for(kind, &params).is_some()
    }

    /// How many global blocks the last [`Self::run`] attended through tensor cores (the rest, and every windowed
    /// block, attend with the fused kernel on fp32 cores).
    pub fn tensor_core_attention_blocks(&self) -> u32 {
        self.tc_attn_blocks.get()
    }

    /// `[rows, C]` NLC -> `[1, C, grid_h, grid_w]` NCHW (and back).
    fn perm_params(&self) -> [u32; 3] {
        let (c, rows) = (self.cfg.d_model, self.cfg.rows());
        [rows * c, c, rows]
    }

    /// The tower output -- the compressor output, plus `hd_alpha` times the
    /// HD branch's when there is one. Valid after [`Self::run`].
    pub fn output(&self) -> &DeviceBuffer {
        self.hd.as_ref().map_or(self.head.output(), |hd| &hd.out)
    }

    // -----------------------------------------------------------------------
    // forward
    // -----------------------------------------------------------------------

    /// The scalar objective `<output, dir>` of one [`Self::run`] -- the quantity
    /// [`Self::backward`] differentiates, and what a gradient check perturbs.
    /// A serving caller wants [`Self::run`], which leaves [`Self::output`] on
    /// the device and reads nothing back.
    pub fn objective(&self) -> f32 {
        self.run();
        // f64 accumulation: an element-wise check differences a loss that moves
        // by ~1e-3 of itself, so an f32 accumulator's round-off would land
        // straight in the numerator.
        let out = self.gpu.read(self.output(), self.dir.len());
        out.iter().zip(&self.dir).map(|(y, r)| *y as f64 * *r as f64).sum::<f64>() as f32
    }

    /// Run the whole tower on the fixed image, leaving the result in
    /// [`Self::output`] and every stage's activation cache in place for
    /// [`Self::backward`].
    pub fn run(&self) {
        let g = &self.gpu;
        let ctx = self.ctx();
        let (c, rows) = (self.cfg.d_model, self.cfg.rows());
        self.tc_attn_blocks.set(0);

        // ---- patch embed + learned absolute position ----
        self.patch.forward(&ctx, &self.ps, &self.image);
        let steps = vec![
            g.step(self.ids.nchw_nlc, &[self.patch.out(), &self.patch_nlc], &self.perm_params(), rows * c),
            g.step(self.ids.add2, &[&self.patch_nlc, self.ps.w("vision.sam.pos_embed"), &self.embed], &[rows * c], rows * c),
        ];
        g.submit(&[], &steps);

        // ---- blocks ----
        for i in 0..self.blocks.len() {
            let x = if i == 0 { &self.embed } else { &self.blocks[i - 1].out };
            self.block_fwd(&self.blocks[i], x);
        }
        self.tables_ready.set(!self.is_trainable());

        // ---- NLC -> NCHW, neck, (resize), compressor; then the HD branch ----
        let perm = self.perm_params();
        self.head.forward(&ctx, &self.ids, &self.ps, &self.blocks[self.blocks.len() - 1].out, &perm);
        if let Some(hd) = &self.hd {
            hd.head.forward(&ctx, &self.ids, &self.ps, &self.blocks[hd.block].out, &perm);
            let n = self.out_len() as u32;
            g.submit(
                &[],
                &[
                    g.step(self.ids.scale_chan, &[hd.head.output(), self.ps.w(HD_ALPHA), &hd.scaled], &[n, 1, 1], n),
                    g.step(self.ids.add2, &[self.head.output(), &hd.scaled, &hd.out], &[n], n),
                ],
            );
        }

        self.fwd_done.set(true);
    }

    fn block_fwd(&self, b: &Block, x: &DeviceBuffer) {
        let g = &self.gpu;
        let cfg = &self.cfg;
        let (c, rows, m) = (cfg.d_model, cfg.rows(), cfg.ffn_hidden);
        let ar = b.attn_rows;
        let w = |leaf: &str| self.ps.w(&b.p(leaf));
        let mut steps: Vec<Step> = Vec::new();

        if !self.tables_ready.get() {
            b.build_tables(g, &self.ids, &self.ps, &mut steps);
        }
        let ln = NormRows { dim: c, rows, eps: cfg.eps };
        self.ops.layernorm(&mut steps, ln, x, (w("norm1.weight"), w("norm1.bias")), &b.ln1);

        // Zero-padded window partition. The sentinel row of `ln1` is zero
        // because the submit below clears the whole buffer first, so a pad
        // slot's qkv comes out as the qkv BIAS -- see this module's header.
        let attn_in: &DeviceBuffer = match (&b.win, &b.wm) {
            (Some(wi), Some(wm)) => {
                steps.push(window_partition(g, &self.ids.perm, wi, &b.ln1, wm, c));
                wm
            }
            _ => &b.ln1,
        };
        self.linear(&mut steps, attn_in, w("attn.qkv.weight"), &b.qkv, (ar, c, 3 * c));
        steps.push(g.step(self.ids.bias_add, &[&b.qkv, w("attn.qkv.bias")], &[ar, 3 * c], ar * 3 * c));

        let rel = b.relpos(&self.ids, false);
        if !(b.win.is_none() && !self.flash_on_tensor_cores(b) && self.attend_on_tensor_cores(b, &rel, &mut steps)) {
        match (self.ids.flash_rel, &b.rel_all) {
            (Some(kind), Some((rel_h, rel_w))) => {
                // Every span's q.R tables in one dispatch per axis, then ONE fused dispatch over all spans (the windows are its batch axis).
                let (qn, heads) = (b.qh * b.qw, cfg.n_heads);
                let nspans = b.spans.len() as u32;
                for &(_, len) in &b.spans {
                    rel.check_span(len);
                }
                rel.qr_steps(g, heads, cfg.head_dim(), &b.qkv, 3 * c, 0, (rel_h, rel_w), (0, 0), nspans, &mut steps);
                let lay = block::FlashCrossLayout { q_stride: 3 * c, q_off: 0, k_stride: 3 * c, k_off: c, v_stride: 3 * c, v_off: 2 * c, d_out: c };
                steps.push(block::flash_cross_relpos_step(g, kind, b.spans.len() as u32, heads, cfg.head_dim(), qn, (b.qh, b.qw), lay, &b.qkv, rel_h, rel_w, &b.ctx));
            }
            _ => {
                let km = b.key_minor(&self.ids);
                block::chunked_bidir_fwd(
                    g, &self.ids.cross, Some(&km), cfg.n_heads, cfg.head_dim(), c, &b.qkv, 3 * c, 0, c, 2 * c, &b.ctx,
                    &b.scores, &b.probs, &b.spans, cfg.attn_chunk, Some(&rel), &mut steps,
                );
            }
        }
        }

        self.linear(&mut steps, &b.ctx, w("attn.proj.weight"), &b.proj, (ar, c, c));
        steps.push(g.step(self.ids.bias_add, &[&b.proj, w("attn.proj.bias")], &[ar, c], ar * c));
        let branch: &DeviceBuffer = match &b.win {
            Some(wi) => {
                steps.push(window_reverse(g, &self.ids.perm, wi, &b.proj, &b.attn_out, c));
                &b.attn_out
            }
            None => &b.proj,
        };
        steps.push(g.step(self.ids.add2, &[x, branch, &b.res], &[rows * c], rows * c));

        self.ops.layernorm(&mut steps, ln, &b.res, (w("norm2.weight"), w("norm2.bias")), &b.ln2);
        self.linear(&mut steps, &b.ln2, w("mlp.fc1.weight"), &b.h, (rows, c, m));
        steps.push(g.step(self.ids.bias_add, &[&b.h, w("mlp.fc1.bias")], &[rows, m], rows * m));
        steps.push(g.step(self.ids.gelu, &[&b.h, &b.h2], &[rows * m], rows * m));
        self.linear(&mut steps, &b.h2, w("mlp.fc2.weight"), &b.mlp_out, (rows, m, c));
        steps.push(g.step(self.ids.bias_add, &[&b.mlp_out, w("mlp.fc2.bias")], &[rows, c], rows * c));
        steps.push(g.step(self.ids.add2, &[&b.res, &b.mlp_out, &b.out], &[rows * c], rows * c));
        g.submit(&[&b.ln1], &steps);
    }

    // -----------------------------------------------------------------------
    // backward
    // -----------------------------------------------------------------------

    pub fn zero_grads(&self) {
        self.ps.zero_grads(&self.gpu);
    }

    /// Analytic gradients of `<output, dir>` into the ParamStore.
    ///
    /// `d_out` is seeded with `dir` directly: the objective is exactly linear
    /// in the compressor output.
    pub fn backward(&self) {
        if !self.fwd_done.get() {
            self.run();
        }
        let bw = self.bwd();
        let g = &self.gpu;
        let ctx = self.ctx();
        let (c, rows) = (self.cfg.d_model, self.cfg.rows());

        let perm = self.perm_params();
        self.head.backward(&ctx, &self.ids, &self.ps, &self.d_out, &perm);
        if let Some(hd) = &self.hd {
            let hb = hd.bwd();
            let n = self.out_len() as u32;
            let pp = [n, 1, ALPHA_GRAD_P];
            g.submit(
                &[],
                &[
                    g.step(self.ids.scale_chan, &[&self.d_out, self.ps.w(HD_ALPHA), &hb.d_head], &[n, 1, 1], n),
                    // `d hd_alpha += <d_out, hd head output>`: a whole-output
                    // reduction, split `ALPHA_GRAD_P` ways and folded into the
                    // (accumulating) ParamStore gradient.
                    g.step(self.ids.mul, &[&self.d_out, hd.head.output(), &hb.prod], &[n], n),
                    g.step(self.ids.bias_grad_part, &[&hb.prod, &hb.part], &pp, ALPHA_GRAD_P),
                    g.step(self.ids.bias_grad_final, &[&hb.part, self.ps.g(HD_ALPHA)], &pp, 1),
                ],
            );
            hd.head.backward(&ctx, &self.ids, &self.ps, &hb.d_head, &perm);
        }

        let last = self.blocks.len() - 1;
        for i in (0..self.blocks.len()).rev() {
            let x = if i == 0 { &self.embed } else { &self.blocks[i - 1].out };
            let downstream: &DeviceBuffer = if i == last { &self.head.bwd().d_top } else { &self.blocks[i + 1].bwd().d_x };
            // The tapped block's output feeds two consumers, so its adjoint is
            // the sum of both.
            let d_out: &DeviceBuffer = match &self.hd {
                Some(hd) if hd.block == i => {
                    let join = &hd.bwd().d_join;
                    g.submit(&[], &[g.step(self.ids.add2, &[downstream, &hd.head.bwd().d_top, join], &[rows * c], rows * c)]);
                    join
                }
                _ => downstream,
            };
            if self.saved.recomputes() {
                self.block_fwd(&self.blocks[i], x);
            }
            self.block_bwd(&self.blocks[i], x, d_out);
        }

        // pos_embed and the patch tokens share the same adjoint (a plain sum).
        let d_embed = &self.blocks[0].bwd().d_x;
        let steps = vec![
            g.step(self.ids.axpy, &[self.ps.g("vision.sam.pos_embed"), d_embed], &[rows * c, f(1.0)], rows * c),
            g.step(self.ids.nlc_nchw, &[d_embed, &bw.d_embed_nchw], &self.perm_params(), rows * c),
        ];
        g.submit(&[], &steps);
        self.patch.backward(&ctx, &self.ps, &self.image, &bw.d_embed_nchw, &bw.d_image);
        g.poll_wait();
    }

    /// One block's adjoint: upstream `d_out` `[rows, C]` -> `b.d_x`, parameter
    /// gradients accumulated into the ParamStore.
    fn block_bwd(&self, b: &Block, x: &DeviceBuffer, d_out: &DeviceBuffer) {
        let g = &self.gpu;
        let cfg = &self.cfg;
        let (c, rows, m) = (cfg.d_model, cfg.rows(), cfg.ffn_hidden);
        let (heads, hd) = (cfg.n_heads, cfg.head_dim());
        let ar = b.attn_rows;
        let bb = b.bwd();
        let w = |leaf: &str| self.ps.w(&b.p(leaf));
        let gr = |leaf: &str| self.ps.g(&b.p(leaf));
        let mut steps: Vec<Step> = Vec::new();

        // Rebuild the dense tables so the backward never depends on whichever
        // forward happened to run last.
        b.build_tables(g, &self.ids, &self.ps, &mut steps);

        // ---- MLP half ----
        steps.push(g.step(self.ids.matmul_dx, &[d_out, w("mlp.fc2.weight"), &bb.d_h2], &[rows, m, c, 0], rows * m));
        steps.push(g.step(self.ids.matmul_dw, &[d_out, &b.h2, gr("mlp.fc2.weight")], &[rows, m, c], c * m));
        steps.push(g.step(self.ids.bias_grad, &[d_out, gr("mlp.fc2.bias")], &[rows, c], c));
        steps.push(g.step(self.ids.gelu_bwd, &[&b.h, &bb.d_h2, &bb.d_h], &[rows * m], rows * m));
        steps.push(g.step(self.ids.matmul_dx, &[&bb.d_h, w("mlp.fc1.weight"), &bb.d_ln], &[rows, c, m, 0], rows * c));
        steps.push(g.step(self.ids.matmul_dw, &[&bb.d_h, &b.ln2, gr("mlp.fc1.weight")], &[rows, c, m], m * c));
        steps.push(g.step(self.ids.bias_grad, &[&bb.d_h, gr("mlp.fc1.bias")], &[rows, m], m));
        let ln = NormRows { dim: c, rows, eps: cfg.eps };
        let grad = LayerNormGrad { x: &b.res, gamma: w("norm2.weight"), dy: &bb.d_ln, dx: &bb.tmp, mean: &bb.mean, inv: &bb.inv, dgamma: gr("norm2.weight"), dbeta: gr("norm2.bias") };
        self.ops.layernorm_bwd(&mut steps, ln, &grad);
        steps.push(g.step(self.ids.add2, &[d_out, &bb.tmp, &bb.d_res], &[rows * c], rows * c));

        // ---- attention half (upstream d_res) ----
        // Adjoint of `window_reverse`: scatter the real rows back into their
        // window-major slots and leave the pad at ZERO (the pad's projection
        // output reaches no loss). `d_proj` is in the clear list for that.
        let d_branch: &DeviceBuffer = match &b.win {
            Some(wi) => {
                steps.push(scatter_rows(g, &self.ids.perm, &wi.inv, &bb.d_res, &bb.d_proj, rows, c, ar));
                &bb.d_proj
            }
            None => &bb.d_res,
        };
        steps.push(g.step(self.ids.matmul_dx, &[d_branch, w("attn.proj.weight"), &bb.d_ctx], &[ar, c, c, 0], ar * c));
        steps.push(g.step(self.ids.matmul_dw, &[d_branch, &b.ctx, gr("attn.proj.weight")], &[ar, c, c], c * c));
        steps.push(g.step(self.ids.bias_grad, &[d_branch, gr("attn.proj.bias")], &[ar, c], c));

        let rel = b.relpos(&self.ids, true);
        let km = b.key_minor(&self.ids);
        block::chunked_bidir_bwd(
            g, &self.ids.cross, Some(&km), &self.ids.cross_bwd, heads, hd, c, &b.qkv, 3 * c, 0, c, 2 * c, &bb.d_ctx,
            &bb.d_qkv, &b.scores, &b.probs, &bb.d_scores, &b.spans, cfg.attn_chunk, Some(&rel), &mut steps,
        );
        // Dense-table adjoint -> learned-table adjoint. `emb_bwd` ACCUMULATES,
        // which is what sums the two interpolation taps; the destination is a
        // ParamStore gradient and is cleared by `zero_grads`.
        b.ax_h.build_bwd(g, &self.ids.tbl, &bb.d_rh, gr("attn.rel_pos_h"), &bb.tbl_scratch, &mut steps);
        b.ax_w.build_bwd(g, &self.ids.tbl, &bb.d_rw, gr("attn.rel_pos_w"), &bb.tbl_scratch, &mut steps);

        let attn_in: &DeviceBuffer = b.wm.as_ref().unwrap_or(&b.ln1);
        steps.push(g.step(self.ids.matmul_dx, &[&bb.d_qkv, w("attn.qkv.weight"), &bb.d_wm], &[ar, c, 3 * c, 0], ar * c));
        steps.push(g.step(self.ids.matmul_dw, &[&bb.d_qkv, attn_in, gr("attn.qkv.weight")], &[ar, c, 3 * c], 3 * c * c));
        // `attn_rows`, NOT `rows`: for a windowed block the padded positions are
        // real keys/values whose input is zero, so they contribute the qkv BIAS
        // to every window's softmax and their gradient belongs in this sum.
        // Summing over `rows` instead is a several-percent error that the DIRECTIONAL
        // gradient check does not catch (measured: rel 6.28e-2, a pass) -- see
        // this crate's `windowed_pad_rows_contribute_to_the_qkv_bias_gradient`.
        steps.push(g.step(self.ids.bias_grad, &[&bb.d_qkv, gr("attn.qkv.bias")], &[ar, 3 * c], 3 * c));

        let d_ln1: &DeviceBuffer = match &b.win {
            Some(wi) => {
                // The adjoint of the padded gather, restricted to the real rows
                // -- which is exactly what `window_reverse` computes, so the pad's
                // gradient is dropped with no mask.
                steps.push(window_reverse(g, &self.ids.perm, wi, &bb.d_wm, &bb.d_ln1, c));
                &bb.d_ln1
            }
            None => &bb.d_wm,
        };
        let grad = LayerNormGrad { x, gamma: w("norm1.weight"), dy: d_ln1, dx: &bb.tmp, mean: &bb.mean, inv: &bb.inv, dgamma: gr("norm1.weight"), dbeta: gr("norm1.bias") };
        self.ops.layernorm_bwd(&mut steps, ln, &grad);
        steps.push(g.step(self.ids.add2, &[&bb.d_res, &bb.tmp, &bb.d_x], &[rows * c], rows * c));
        // `d_proj` is the ONE gradient buffer here that is not fully assigned by
        // its writer: the scatter touches only the real rows, and the pad slots
        // must arrive at the projection adjoint as zeros.
        let clears: Vec<&DeviceBuffer> = b.win.iter().map(|_| &bb.d_proj).collect();
        g.submit(&clears, &steps);
    }

    // -----------------------------------------------------------------------
    // composition seam (what `crates/deepseekocr` drives this tower through)
    // -----------------------------------------------------------------------
    //
    // The tower owns its input image and its output-gradient buffer, exactly
    // like every other model in this tree; a *composite* needs to drive both
    // from outside instead of from the constructor's own RNG. These accessors
    // are additive -- `run()`/`backward()` are unchanged and still read the
    // same two buffers -- and the per-stage taps are what a composite's parity
    // test compares against a reference dump. Nothing here allocates.

    /// Overwrite the fixed input image, `[1, 3, image_h, image_w]` NCHW.
    pub fn write_image(&self, px: &[f32]) {
        assert_eq!(px.len(), (3 * self.cfg.image_h() * self.cfg.image_w()) as usize, "image size mismatch");
        self.gpu.write_f32(&self.image, px);
        self.fwd_done.set(false);
    }

    /// The seed buffer [`Self::backward`] differentiates: `d<objective>/d output`,
    /// shaped like [`Self::output`]. Constructed holding a fixed random direction
    /// (which is what the gradient check wants); a composite overwrites it with
    /// the real upstream gradient before calling `backward`.
    pub fn d_out(&self) -> &DeviceBuffer {
        &self.d_out
    }

    /// `[3, image_h, image_w]` -- the gradient w.r.t. the input image. Panics on
    /// an inference build, which allocates no gradient buffers.
    pub fn d_image(&self) -> &DeviceBuffer {
        &self.bwd().d_image
    }

    /// `[rows, C]` patch tokens, before `pos_embed` is added.
    pub fn patch_tokens(&self) -> &DeviceBuffer {
        &self.patch_nlc
    }

    /// `[rows, C]` patch tokens + `pos_embed` -- block 0's input.
    pub fn embedded_tokens(&self) -> &DeviceBuffer {
        &self.embed
    }

    /// Block `l`'s `norm1` output. **`rows + 1` rows**: the last is
    /// `WindowPlan::padded`'s zero sentinel, not a token.
    pub fn block_norm1(&self, l: usize) -> &DeviceBuffer {
        &self.blocks[l].ln1
    }

    /// `[rows, C]` -- block `l` after the attention residual add, before `norm2`.
    pub fn block_attn_res(&self, l: usize) -> &DeviceBuffer {
        &self.blocks[l].res
    }

    /// `[rows, C]` -- block `l`'s output.
    pub fn block_out(&self, l: usize) -> &DeviceBuffer {
        &self.blocks[l].out
    }

    /// The main path's neck/compressor stages in dispatch order, each with its
    /// element count: `neck_conv1, neck_norm1, neck_conv2, neck_norm2,
    /// [neck_resize,] compress1, compress2` (`neck_resize` only with a
    /// [`SamViTConfig::neck_resize`]). Without the HD branch the last is
    /// [`Self::output`].
    pub fn neck_stages(&self) -> Vec<(&'static str, &DeviceBuffer, usize)> {
        self.head.stages()
    }

    /// The HD branch's stages, under the same names as [`Self::neck_stages`];
    /// `compress2` is the branch output BEFORE the `hd_alpha` scale. Empty
    /// without [`SamViTConfig::hd_branch`].
    pub fn hd_stages(&self) -> Vec<(&'static str, &DeviceBuffer, usize)> {
        self.hd.as_ref().map_or_else(Vec::new, |hd| hd.head.stages())
    }

    /// Element count of [`Self::output`] (`compress_out` x [`SamViTConfig::compress_grid`]).
    pub fn out_len(&self) -> usize {
        self.head.comp_c2.out_shape.numel() as usize
    }

    // -----------------------------------------------------------------------
    // parameter access (what a `gradcheck::CheckModel` wrapper forwards to)
    // -----------------------------------------------------------------------

    pub fn param_names(&self) -> Vec<String> {
        self.cfg.param_list().into_iter().map(|(n, _)| n).collect()
    }
    pub fn read_weight(&self, name: &str) -> Vec<f32> {
        self.ps.read_weight(&self.gpu, name)
    }
    pub fn write_weight(&self, name: &str, data: &[f32]) {
        assert_eq!(data.len(), self.ps.numel(name), "{name}: size mismatch");
        self.gpu.write_f32(self.ps.w(name), data);
        // A weight moved between passes invalidates the cached activations and the derived tables.
        self.fwd_done.set(false);
        self.tables_ready.set(false);
    }
    pub fn read_grad(&self, name: &str) -> Vec<f32> {
        self.ps.read_grad(&self.gpu, name)
    }
}
