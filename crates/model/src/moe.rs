// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Sparse top-k MoE expert FFN - router weights in, combined output out,
//! without evaluating every expert densely.
//!
//! `crates/glmdsa` (today's only HF-importable MoE forward) evaluates **every**
//! expert over the **whole** row batch and discards non-selected rows by
//! multiplying by a zero gate weight afterward (`Mlp::Moe` in
//! `crates/glmdsa/src/model.rs`, combining with `scale_add.wgsl`) - numerically
//! exact (`router_gate.wgsl`'s own doc comment proves it), but `n_experts`
//! times the FLOPs of an actual top-k dispatch. At 128 experts / top-8
//! (Qwen3-Omni's Thinker) that is sixteen times the necessary work, which
//! motivated this module.
//!
//! The fix here is deliberately the smallest one that removes the FLOPs
//! without adding new failure modes: `moe_linear_gated` is `matmul.wgsl`
//! with one extra check - a row whose gate weight for this expert is zero
//! writes 0 and returns *before* the K-reduction, instead of computing it and
//! discarding it downstream. Composing three of those (gate/up/down
//! projection) plus the existing `silu_mul`/`scale_add` kernels reproduces
//! [`expert_fwd`]'s per-expert step exactly, at a cost proportional to the
//! number of rows actually routed to that expert.
//!
//! [`expert_fwd_i8`] is the same trick over `model::int8`'s packed weights,
//! via a NEW naive (non-tiled) DP4A kernel rather than gating the existing
//! `matmul_i8_dyn`/`matmul_i8_gemv` - see `moe_linear_gated_i8.wgsl`'s doc for
//! why: those stage rows into workgroup-shared memory across a barrier, and a
//! per-thread early return ahead of a `workgroupBarrier()` that not every
//! thread in the workgroup reaches is undefined behaviour in WGSL. Row-level
//! gating safely at that tier needs compaction, which this workstream already
//! deferred for the fp32 tier for the same atomics-forbidden reason.
//!
//! Row compaction ([`MoeActs::compact`]) and a device-side row-permuted
//! grouped GEMM were added later (see the section of that name below); the
//! paragraphs above describe the first, per-row early-exit form, which the
//! uncompacted paths still use.
//!
//! **Backward** (this session's addition) is a hoist, not a from-scratch
//! derivation: two complete, gradient-checked MoE backwards already existed -
//! `crates/toymoe/src/train.rs`'s softmax-router training loop and
//! `crates/glmdsa/src/model.rs`'s sigmoid `noaux_tc` router MLP arm - and
//! comparing them line for line shows the expert half (SwiGLU backward,
//! `scale_add_dexp`/`scale_add_dgate` combine) is IDENTICAL; only the router
//! half differs. [`RouterKind`] parameterises that one difference so there is
//! one router entry point, not two implementations. See [`moe_layer_bwd`]'s
//! doc for the phase-ordering contract every caller must follow.

use gpu_core::{DeviceBuffer, Gpu, Step};

use crate::glu::{expert_bwd_glu, expert_fwd_glu, glu_act_bwd_step, glu_act_step, GluBwdScratch, GluProj, GluGrads, GluIds, GluScratch, GluSpec, GluWeights};
use crate::ops::MicroBank;

pub mod ep;
mod expert_lora;
pub mod stored;

pub use expert_lora::{ExpertAdapterGrads, ExpertAdapters, ExpertLora, ExpertLoraGrads, EXPERT_LORA_KERNELS};
pub use stored::{GroupedBank, StoredBank, StoredBankCtx, StoredExpertBank};

/// The three projection banks of a grouped expert pass: the gate (or fused gate/up) bank, the up bank for a separate layout,
/// and the down bank, each f32 or held as stored ([`GroupedBank`]).
pub type GroupedBanks<'a> = (GroupedBank<'a>, Option<GroupedBank<'a>>, GroupedBank<'a>);

/// f32 banks as [`GroupedBanks`].
fn f32_banks<'a>(banks: (&'a DeviceBuffer, Option<&'a DeviceBuffer>, &'a DeviceBuffer)) -> GroupedBanks<'a> {
    (GroupedBank::F32(banks.0), banks.1.map(GroupedBank::F32), GroupedBank::F32(banks.2))
}
use expert_lora::AdaptedProjections;

/// Kernel indices this module dispatches, resolved by the calling model crate
/// against its own registered pipeline list (same pattern as
/// [`crate::block::KernelIds`]).
#[derive(Clone, Copy)]
pub struct MoeIds {
    /// `router_gate.wgsl` (or `router_gate_train.wgsl` if probs are wanted) -
    /// softmax -> top-k -> renormalise into a dense `[rows, n_experts]` gate.
    pub router_gate: usize,
    /// `moe_linear_gated.wgsl` - `matmul.wgsl` with a per-row gate early-exit.
    pub linear_gated: usize,
    /// `silu_mul.wgsl` - shared with every other SwiGLU MLP in the engine.
    pub silu_mul: usize,
    /// `scale_add.wgsl` - the same combine step `crates/glmdsa` already uses.
    pub scale_add: usize,
}

/// The shape one call to [`router_fwd`]/[`expert_fwd`] operates over.
#[derive(Clone, Copy, Debug)]
pub struct MoeShape {
    pub rows: u32,
    pub d_model: u32,
    pub moe_ff: u32,
    pub n_experts: u32,
    pub top_k: u32,
}

/// Router forward: `logits [rows, n_experts] -> gate [rows, n_experts]`
/// (dense, nonzero only at the `top_k` selected experts). Plain softmax top-k -
/// Qwen3-Omni's Thinker and Talker routers both use this (no aux-loss-free
/// sigmoid/bias/group-limiting; that variant is `router_gate_sigmoid.wgsl`,
/// already in use by `crates/glmdsa`).
///
/// `norm_topk_prob` renormalises the selected probabilities to sum to 1 per row
/// (Switch/Mixtral, and what every caller in this workspace wants);
/// `routed_scaling` is DeepSeek's `routed_scaling_factor` applied on top
/// (`1.0` = none). Both are spelled at every call site rather than defaulted:
/// the pair is exactly the tail `RouterKind::SigmoidNoAuxTc` already carries,
/// and a forward that silently defaults one of them is a gradient the backward
/// cannot check - `router_bwd` must be handed the SAME two values.
pub fn router_fwd(
    g: &Gpu,
    ids: &MoeIds,
    shape: &MoeShape,
    logits: &DeviceBuffer,
    gate: &DeviceBuffer,
    norm_topk_prob: bool,
    routed_scaling: f32,
) -> Step {
    g.step(
        ids.router_gate,
        &[logits, gate],
        &[shape.rows, shape.n_experts, shape.top_k, norm_topk_prob as u32, gpu_core::f(routed_scaling)],
        shape.rows,
    )
}

/// Which router computes an MoE layer's per-token expert weights. The two
/// variants existing kernels support today - parameterising the difference
/// here means one router entry point ([`router_fwd_kind`]/[`router_bwd`]),
/// not two hand-duplicated implementations (confirmed by comparing
/// `crates/glmdsa/src/model.rs`'s MoE backward against `crates/toymoe/src/train.rs`'s
/// line for line: the expert halves are identical, only the router half
/// differs).
#[derive(Clone, Copy)]
pub enum RouterKind {
    /// `router_gate.wgsl` (fwd) + `router_bwd.wgsl` (bwd) - BOTH array-free
    /// (no expert-count cap): the backward since the #35-recurrence fix, the
    /// forward since the audit-F4 rewrite (its `array<f32,128>` scratch was
    /// the same silent-OOB literal one expert higher). Qwen3-Omni's
    /// Thinker/Talker.
    ///
    /// `norm_topk_prob`/`routed_scaling` are the SAME two knobs
    /// [`RouterKind::SigmoidNoAuxTc`] carries, now expressed on this family
    /// too: `true`/`1.0` is Switch/Mixtral (and what every caller in this
    /// workspace uses today), `false` keeps the RAW top-k softmax
    /// probabilities as combine weights. The backward has a genuinely
    /// different (simpler) form for `false` - see `router_bwd.wgsl`'s header.
    Softmax { aux_coef: f32, z_coef: f32, norm_topk_prob: bool, routed_scaling: f32 },
    /// `router_gate_sigmoid.wgsl` (fwd) + `router_bwd_sigmoid.wgsl` (bwd,
    /// already unbounded). `crates/glmdsa`'s GLM-5.2/DeepSeek-V3 "noaux_tc"
    /// router: per-expert selection bias, group-limited top-k, optional
    /// renormalisation. `router_gate_sigmoid.wgsl` no longer bounds the expert
    /// count; its group masking keeps fixed-size arrays of `MAX_GROUP`, so
    /// [`router_fwd_kind`] asserts `n_group <= 64`.
    SigmoidNoAuxTc { n_group: u32, topk_group: u32, norm_topk_prob: bool, routed_scaling: f32 },
    /// The same kernels with the "sqrtsoftplus" score `s = sqrt(softplus(logit))` in place of the sigmoid
    /// (DeepSeek-V4's `Gate`): the selection bias picks the top-k (shared, or one of several vectors chosen per row
    /// through [`router_fwd_biased`]), the combine weight is the raw score, renormalised as
    /// `s / (sum_selected s + 1e-20)` iff `norm_topk_prob` and then multiplied by `routed_scaling`. No group-limited
    /// selection. A reference that renormalises only when `top_k > 1` (DeepSeek-V4: `norm_topk_prob and topk > 1`)
    /// passes `norm_topk_prob && top_k > 1`.
    ///
    /// Ties among the biased scores go to the LOWER expert index (the kernel's ascending strict-greater scan). The
    /// reference's `torch.topk` promises no order among equal values (its CPU kernel returns `[1, 4, 2]` for
    /// `[1, 2, 2, 0, 2, 1, 0, 0]`, k = 3), so a tie at the k-th place is the one case brain and the reference may
    /// route differently; continuous fp32 scores tie with probability zero.
    SqrtSoftplusNoAuxTc { norm_topk_prob: bool, routed_scaling: f32 },
}

/// The selection bias of a "noaux_tc" router ([`RouterKind::SigmoidNoAuxTc`], [`RouterKind::SqrtSoftplusNoAuxTc`]).
#[derive(Clone, Copy)]
pub enum RouterBias<'a> {
    /// One `[n_experts]` vector for every row.
    Shared(&'a DeviceBuffer),
    /// `table` holds `sets` vectors back to back (`[sets, n_experts]`), and row `t` selects with `row_set[t]` (u32,
    /// [`crate::routing::upload_experts`] uploads one; an index `>= sets` reads the last vector). DeepSeek-V4: set 0
    /// is `gate.bias`, set 1 `gate.bias_vl`, and a token inside an image span selects 1.
    PerRow { table: &'a DeviceBuffer, sets: u32, row_set: &'a DeviceBuffer },
}

/// `(score function word, n_group, topk_group, norm, scale)` of a "noaux_tc" router; `None` for the softmax router.
fn noaux_words(kind: RouterKind) -> Option<(u32, u32, u32, bool, f32)> {
    match kind {
        RouterKind::Softmax { .. } => None,
        RouterKind::SigmoidNoAuxTc { n_group, topk_group, norm_topk_prob, routed_scaling } => Some((0, n_group, topk_group, norm_topk_prob, routed_scaling)),
        RouterKind::SqrtSoftplusNoAuxTc { norm_topk_prob, routed_scaling } => Some((1, 1, 1, norm_topk_prob, routed_scaling)),
    }
}

/// Router forward, dispatching whichever kernel `kind` selects. `bias`/
/// `probs` are REQUIRED (`Some`) for `SigmoidNoAuxTc` - `router_gate_sigmoid
/// .wgsl`'s mandatory 3rd/5th bindings (`probs` is written but never read
/// back by `router_bwd_sigmoid.wgsl`, which recomputes `sigmoid(logits)`
/// inline rather than reading a saved probability; the buffer must still
/// exist because the shader's own interface requires it) - and unused
/// (`None`, ignored) for `Softmax`, which has no bias/probs bindings at all.
pub fn router_fwd_kind(
    g: &Gpu,
    ids: &MoeIds,
    kind: RouterKind,
    shape: &MoeShape,
    logits: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    gate: &DeviceBuffer,
    probs: Option<&DeviceBuffer>,
) -> Step {
    match kind {
        RouterKind::Softmax { norm_topk_prob, routed_scaling, .. } => router_fwd(g, ids, shape, logits, gate, norm_topk_prob, routed_scaling),
        RouterKind::SigmoidNoAuxTc { .. } | RouterKind::SqrtSoftplusNoAuxTc { .. } => {
            let bias = bias.expect("a noaux_tc RouterKind requires a selection-bias buffer (router_gate_sigmoid.wgsl's 3rd binding)");
            router_fwd_biased(g, ids, kind, shape, logits, RouterBias::Shared(bias), gate, probs)
        }
    }
}

/// [`router_fwd_kind`] for the "noaux_tc" routers with the selection bias declared as [`RouterBias`]: one vector for
/// every row, or one of several chosen per row. `probs` (the scores, `[rows, n_experts]`) is required; it is what
/// the backward's `router_gate_sigmoid.wgsl` 5th binding holds, written and never read back. Panics for
/// [`RouterKind::Softmax`], which has no selection bias.
#[allow(clippy::too_many_arguments)]
pub fn router_fwd_biased(
    g: &Gpu,
    ids: &MoeIds,
    kind: RouterKind,
    shape: &MoeShape,
    logits: &DeviceBuffer,
    bias: RouterBias<'_>,
    gate: &DeviceBuffer,
    probs: Option<&DeviceBuffer>,
) -> Step {
    let (score, n_group, topk_group, norm_topk_prob, routed_scaling) = noaux_words(kind).expect("router_fwd_biased: the softmax router has no selection bias; use router_fwd_kind");
    // `router_gate_sigmoid.wgsl` is array-free in `n_experts` since
    // its M5.7 rewrite - the ONE
    // bound left is `n_group` (`MAX_GROUP = 64u` there, a genuinely
    // different and much smaller quantity), asserted here rather
    // than in `router_bwd` alone so an inference-only caller (no
    // backward ever dispatched) still fails loudly instead of
    // silently corrupting the forward's group-masking scratch.
    assert!(
        n_group <= 64,
        "RouterKind::SigmoidNoAuxTc: router_gate_sigmoid.wgsl's group-limited \
         masking hard-caps n_group at 64 (fixed-size array scratch), got {n_group}"
    );
    let probs = probs.expect("a noaux_tc RouterKind requires a probs scratch buffer (router_gate_sigmoid.wgsl's mandatory 5th binding, unread by backward)");
    // A shared bias binds itself as the (unread) per-row selector.
    let (table, sets, row_set) = match bias {
        RouterBias::Shared(b) => (b, 1, b),
        RouterBias::PerRow { table, sets, row_set } => {
            assert!(sets >= 1, "RouterBias::PerRow: at least one bias vector");
            (table, sets, row_set)
        }
    };
    g.step(
        ids.router_gate,
        &[logits, table, gate, probs, row_set],
        &[shape.rows, shape.n_experts, shape.top_k, n_group, topk_group, norm_topk_prob as u32, gpu_core::f(routed_scaling), score, sets],
        shape.rows,
    )
}

/// The replay kernel a model registers to force recorded routing ([`router_fwd_replay`]).
pub const ROUTER_REPLAY_KERNEL: (&str, &str) = ("router_gate_replay", kernels::ROUTER_GATE_REPLAY);

/// A recorded expert selection forced on one MoE call (routing replay, [`crate::routing`]): `experts` is the call's
/// `[rows, top_k]` u32 ids ([`crate::routing::RoutingReplay::upload_call`]), [`crate::routing::UNRECORDED`] on a row
/// the router keeps routing itself; `kernel` is [`ROUTER_REPLAY_KERNEL`]'s index in the model's pipeline list.
#[derive(Clone, Copy)]
pub struct RouterOverride<'a> {
    pub kernel: usize,
    pub experts: &'a DeviceBuffer,
}

/// Force a recorded selection onto the gate [`router_fwd_kind`] just wrote: on every recorded row the gate becomes the
/// router's own weights (`kind`'s formula over the current `logits`, with its `norm_topk_prob`/`routed_scaling`) at
/// the recorded experts and zero elsewhere, so [`router_bwd`] (which reads the selection as the gate's nonzero
/// pattern) differentiates it unchanged; unrecorded rows are left as the router wrote them. Replaying the router's own
/// selection reproduces its gate to the bit. `bias` is the sigmoid router's selection bias (it orders the
/// renormalising sum as the router's greedy top-k did), required for `SigmoidNoAuxTc` and unused for `Softmax`.
/// Dispatch it after [`router_fwd_kind`], on the same `gate`.
pub fn router_fwd_replay(g: &Gpu, over: RouterOverride<'_>, kind: RouterKind, shape: &MoeShape, logits: &DeviceBuffer, bias: Option<&DeviceBuffer>, gate: &DeviceBuffer) -> Step {
    assert!(
        (1..=crate::routing::MAX_REPLAY_TOP_K).contains(&shape.top_k),
        "router_fwd_replay: router_gate_replay.wgsl replays 1..={} experts per row, the call keeps {}",
        crate::routing::MAX_REPLAY_TOP_K,
        shape.top_k
    );
    let (kind_id, norm, scale, bias) = match kind {
        RouterKind::Softmax { norm_topk_prob, routed_scaling, .. } => (0u32, norm_topk_prob, routed_scaling, logits),
        RouterKind::SigmoidNoAuxTc { norm_topk_prob, routed_scaling, .. } => {
            (1u32, norm_topk_prob, routed_scaling, bias.expect("router_fwd_replay: RouterKind::SigmoidNoAuxTc orders its replay by the selection bias; pass it"))
        }
        RouterKind::SqrtSoftplusNoAuxTc { .. } => panic!("router_fwd_replay: router_gate_replay.wgsl recomputes sigmoid or softmax weights only; replaying a sqrt-softplus router is not implemented"),
    };
    g.step(over.kernel, &[logits, over.experts, bias, gate], &[shape.rows, shape.n_experts, shape.top_k, kind_id, norm as u32, gpu_core::f(scale)], shape.rows)
}

/// Kernel indices [`router_bwd`] dispatches, resolved by the calling model
/// against its own registered pipeline list.
#[derive(Clone, Copy)]
pub struct RouterBwdIds {
    /// `router_bwd.wgsl` (Softmax) or `router_bwd_sigmoid.wgsl` (SigmoidNoAuxTc).
    pub router_bwd: usize,
    /// `expert_counts.wgsl` - Softmax's aux-loss load-balancing fractions.
    /// `None` for SigmoidNoAuxTc: DeepSeek-V3's selection bias is a
    /// forward-only load-balancing heuristic, never backprop'd (matches
    /// `crates/glmdsa/src/model.rs`'s own note keeping `moe.router.bias`
    /// `Role::Frozen`, out of the optimiser).
    pub expert_counts: Option<usize>,
}

/// Router backward: gradient w.r.t. the router logits, dispatching whichever
/// kernel `kind` selects. Returns the full step list - `Softmax` needs an
/// extra `expert_counts` dispatch first (its aux-loss term needs per-expert
/// usage fractions); `SigmoidNoAuxTc` does not (no aux loss).
///
/// Does NOT touch `d_x` or the router weight's own gradient - those are an
/// ordinary dense-linear backward over `d_router_logits` (this fn's own
/// output), which is not MoE-specific math, so this module does not own its
/// GEMM-kernel choice (`crates/glmdsa`'s adaptive `pick_gemm` vs plain
/// `MATMUL_DW`/`MATMUL_DX`). See [`moe_layer_bwd`]'s doc for where that step
/// belongs in the required ordering.
pub fn router_bwd(
    g: &Gpu,
    ids: &RouterBwdIds,
    kind: RouterKind,
    shape: &MoeShape,
    logits: &DeviceBuffer,
    gate: &DeviceBuffer,
    d_gate: &DeviceBuffer,
    dlogits: &DeviceBuffer,
    fe: Option<&DeviceBuffer>,
) -> Vec<Step> {
    let (rows, e, top_k) = (shape.rows, shape.n_experts, shape.top_k);
    match kind {
        RouterKind::Softmax { aux_coef, z_coef, norm_topk_prob, routed_scaling } => {
            let fe = fe.expect("RouterKind::Softmax requires an fe (expert-usage) scratch buffer for the aux-loss term");
            let ec = ids.expert_counts.expect("RouterKind::Softmax requires RouterBwdIds::expert_counts");
            vec![
                g.step(ec, &[gate, fe], &[rows, e, top_k], e),
                g.step(
                    ids.router_bwd,
                    &[logits, gate, d_gate, fe, dlogits],
                    &[rows, e, top_k, 0, gpu_core::f(aux_coef), gpu_core::f(z_coef), norm_topk_prob as u32, gpu_core::f(routed_scaling)],
                    rows,
                ),
            ]
        }
        RouterKind::SigmoidNoAuxTc { .. } | RouterKind::SqrtSoftplusNoAuxTc { .. } => {
            let (score, n_group, _, norm_topk_prob, routed_scaling) = noaux_words(kind).expect("a noaux_tc router");
            assert!(n_group <= 64, "RouterKind::SigmoidNoAuxTc: router_gate_sigmoid.wgsl group masking holds at most 64 groups, n_group must be <=64 (got {n_group})");
            vec![g.step(ids.router_bwd, &[logits, gate, d_gate, dlogits], &[rows, e, top_k, norm_topk_prob as u32, gpu_core::f(routed_scaling), score], rows)]
        }
    }
}

/// Scratch buffers for one expert's FFN step, sized once by the caller and
/// reused across every expert (they are fully overwritten each call, so
/// nothing needs clearing between experts).
pub struct ExpertScratch<'a> {
    pub gate_pre: &'a DeviceBuffer,
    pub up: &'a DeviceBuffer,
    pub h: &'a DeviceBuffer,
    pub expert_out: &'a DeviceBuffer,
}

/// Element offset of expert `e_idx`'s `[out, in]` matrix inside a fused
/// `[n_experts, out, in]` weight bank - what [`expert_fwd`]/[`expert_bwd`]'s
/// `w_off` wants when a checkpoint stores a projection's experts back to back
/// (llama.cpp's `ffn_{gate,up,down}_exps` convention, which `crates/gguf`
/// imports verbatim) instead of one buffer per expert.
///
/// One value serves all three projections: gate/up are `[moe_ff, d_model]`
/// and down is `[d_model, moe_ff]`, so every per-expert matrix holds the same
/// `moe_ff * d_model` elements.
pub fn bank_offset(shape: &MoeShape, e_idx: u32) -> u32 {
    e_idx * shape.moe_ff * shape.d_model
}

/// One expert's gated SwiGLU FFN step, combined into `acc` - the sparse
/// replacement for `crates/glmdsa`'s dense per-expert loop body. `x` is the
/// (already normed) hidden state shared by every expert; `gate_w`/`up_w`/
/// `down_w` are expert `e_idx`'s own weights. `accumulate` is `false` only
/// for the very first expert in the layer's loop (matching `scale_add.wgsl`'s
/// own set-vs-add contract).
///
/// `w_off` is where expert `e_idx`'s matrix starts inside each of the three
/// weight buffers, in elements: `0` when the caller holds one buffer per
/// expert, [`bank_offset`] when all three are fused per-projection banks.
#[allow(clippy::too_many_arguments)]
pub fn expert_fwd(
    g: &Gpu,
    ids: &MoeIds,
    shape: &MoeShape,
    x: &DeviceBuffer,
    gate: &DeviceBuffer,
    gate_w: &DeviceBuffer,
    up_w: &DeviceBuffer,
    down_w: &DeviceBuffer,
    scratch: &ExpertScratch,
    acc: &DeviceBuffer,
    e_idx: u32,
    w_off: u32,
    accumulate: bool,
) -> [Step; 5] {
    expert_fwd_tiered(g, ids, None, shape, x, gate, gate_w, up_w, down_w, scratch, acc, e_idx, w_off, accumulate)
}

/// [`expert_fwd`] with a second, skinny-M tier for its three projections:
/// `moe_linear_gated_gemv.wgsl`, one WORKGROUP per output column instead of
/// one THREAD per output element.
///
/// Pass `Some(index)` when the model registered that kernel; this function
/// then takes it exactly when `block::gemv_tier` says this device and this
/// row count want it (`m <= 32` on a device with workgroup reductions), and
/// `ids.linear_gated` otherwise. `None` is [`expert_fwd`] unchanged.
///
/// **This is a call-site seam, not a `gpu_core::upgrade` row, and that is
/// deliberate**: the GEMV splits the K reduction across 64 lanes and folds
/// their partials, so it reassociates a SUM and is not bit-identical to
/// `moe_linear_gated` (they agree to ~1e-6, the same order `rmsnorm_rows`
/// differs from `rmsnorm`). `upgrade`'s own bar rules that out for an
/// invisible substitution - a model adopting it owes a visible numerical
/// gate, and a visible call site is where that obligation belongs.
///
/// Why a separate entry point rather than a field on [`MoeIds`]: every model
/// in the workspace builds one of those by struct literal, and a new required
/// field would make each of them state an answer to a question only a decode
/// path has. Adopting the tier stays additive.
#[allow(clippy::too_many_arguments)]
pub fn expert_fwd_tiered(
    g: &Gpu,
    ids: &MoeIds,
    linear_gated_gemv: Option<usize>,
    shape: &MoeShape,
    x: &DeviceBuffer,
    gate: &DeviceBuffer,
    gate_w: &DeviceBuffer,
    up_w: &DeviceBuffer,
    down_w: &DeviceBuffer,
    scratch: &ExpertScratch,
    acc: &DeviceBuffer,
    e_idx: u32,
    w_off: u32,
    accumulate: bool,
) -> [Step; 5] {
    let (m, d, ff, e) = (shape.rows, shape.d_model, shape.moe_ff, shape.n_experts);
    let lin = |x: &DeviceBuffer, w: &DeviceBuffer, out: &DeviceBuffer, k: u32, n: u32| {
        // The GEMV tier (`moe_linear_gated_gemv.wgsl`) has no `w_off` field: it
        // addresses `w` from element 0, so it is only correct for a caller
        // that holds one buffer per expert (`w_off == 0`, e.g. training's own
        // per-expert loop when it is not reading a fused bank). A fused-bank
        // caller (`w_off != 0`) always falls through to `ids.linear_gated`
        // (`moe_linear_gated.wgsl`), the one of the two that gained `w_off` to
        // address an expert's matrix inside a shared per-projection bank.
        if w_off == 0 {
            if let Some((kid, threads)) = linear_gated_gemv.zip(crate::block::gemv_tier(g, m, n)) {
                return g.dispatch(kid, &[x, w, gate, out], &[m, k, n, e, e_idx], threads);
            }
        }
        g.step(ids.linear_gated, &[x, w, gate, out], &[m, k, n, e, e_idx, w_off], m * n)
    };
    [
        lin(x, gate_w, scratch.gate_pre, d, ff),
        lin(x, up_w, scratch.up, d, ff),
        g.step(ids.silu_mul, &[scratch.gate_pre, scratch.up, scratch.h], &[m * ff], m * ff),
        lin(scratch.h, down_w, scratch.expert_out, ff, d),
        g.step(
            ids.scale_add,
            &[gate, scratch.expert_out, acc],
            &[m, d, e, e_idx, accumulate as u32],
            m * d,
        ),
    ]
}

/// Saved per-expert activations for backward - exactly [`ExpertScratch`]'s
/// four tensors, but OWNED per-expert rather than one shared scratch set
/// reused across experts. [`ExpertScratch`]'s forward-time contract (fully
/// overwritten each call, safe to alias across experts) does not hold for
/// training: backward needs EVERY expert's own `gate_pre`/`up`/`h`/
/// `expert_out`, not just whichever expert ran last. Allocates exactly what
/// `crates/glmdsa/src/model.rs`'s `Mlp::Moe` already allocates per layer
/// (`model.rs:463-466`) - memory-neutral, not a reduction. Recompute-in-
/// backward and true row compaction are follow-ups that compose over this
/// API unchanged; NOT part of this item.
pub struct MoeActs {
    gate_pre: Vec<DeviceBuffer>,
    up: Vec<DeviceBuffer>,
    h: Vec<DeviceBuffer>,
    expert_out: Vec<DeviceBuffer>,
    /// `Some` for row-compacted activations ([`Self::compact`]): expert `e` holds only its routed rows.
    routed: Option<RoutedRows>,
    /// `gate_pre` holds a fused `[rows, 2 * moe_ff]` gate/up projection output ([`Self::compact_for`]).
    fused: bool,
}

/// Which rows each expert of a row-compacted [`MoeActs`] holds: one index upload with every expert's region
/// ([`route_rows`]), and expert `e`'s `(start, count)` in it.
struct RoutedRows {
    idx: DeviceBuffer,
    /// Parallel to `idx`: the expert whose region each position lies in (what a microscaled bank's products read as
    /// the slots' ids).
    experts: DeviceBuffer,
    regions: Vec<(u32, u32)>,
}

impl RoutedRows {
    /// The largest number of rows routed to one expert (at least 1): what per-expert scratch is sized for.
    fn most_rows(&self) -> u64 {
        self.regions.iter().map(|r| r.1).max().unwrap_or(0).max(1) as u64
    }
}

/// The kernels the row-compacted training path dispatches beside a model's own MoE kernels, resolved by name: the
/// row gather (`embed.wgsl`), the gate-scaled scatter of an expert's output (`moe_scatter_scaled_add.wgsl`), the
/// scatter-add of its gradients (`rows_scatter_add.wgsl`) and the declared expert activation of an [`ExpertSet`]
/// (`glu_act.wgsl`, `glu_act_bwd.wgsl`). A model training through [`MoeActs::compact`] registers these.
pub const COMPACT_TRAIN_KERNELS: &[(&str, &str)] = &[
    ("embed", kernels::EMBED),
    ("moe_scatter_scaled_add", kernels::MOE_SCATTER_SCALED_ADD),
    ("rows_scatter_add", kernels::ROWS_SCATTER_ADD),
    ("glu_act", kernels::GLU_ACT),
    ("glu_act_bwd", kernels::GLU_ACT_BWD),
];

/// `pipelines` with every [`COMPACT_TRAIN_KERNELS`] entry it does not already name appended at the end, so the
/// positions a model's kernel constants index stay where they are.
pub fn with_compact_train_kernels(pipelines: &[(&'static str, &'static str)]) -> Vec<(&'static str, &'static str)> {
    let mut all = pipelines.to_vec();
    all.extend(COMPACT_TRAIN_KERNELS.iter().filter(|(name, _)| !pipelines.iter().any(|(n, _)| n == name)));
    all
}

fn compact_kernel(g: &Gpu, name: &str) -> usize {
    g.kernel_index(name).unwrap_or_else(|| panic!("model::moe: row-compacted training needs the `{name}` kernel registered (model::moe::COMPACT_TRAIN_KERNELS)"))
}

impl MoeActs {
    /// Every expert's activations for every row: `n_experts * rows * (3 * moe_ff + d_model)` floats a layer, most of
    /// them for rows the expert was not routed. [`Self::compact`] holds only the routed rows.
    pub fn new(g: &Gpu, shape: &MoeShape) -> MoeActs {
        let n = shape.n_experts as usize;
        let (rows, ff, d) = (shape.rows as u64, shape.moe_ff as u64, shape.d_model as u64);
        MoeActs {
            gate_pre: (0..n).map(|_| g.storage(rows * ff)).collect(),
            up: (0..n).map(|_| g.storage(rows * ff)).collect(),
            h: (0..n).map(|_| g.storage(rows * ff)).collect(),
            expert_out: (0..n).map(|_| g.storage(rows * d)).collect(),
            routed: None,
            fused: false,
        }
    }

    /// Row-compacted activations: expert `e` holds `(3 * moe_ff + d_model)` floats for each row routed to it and no
    /// others, `rows * top_k * (3 * moe_ff + d_model)` a layer in all instead of `n_experts` times `rows`. Built from
    /// the host readback of the layer's dense gate (`[rows, n_experts]`), the same routing the forward
    /// ([`experts_fwd_train`]) and [`moe_layer_bwd`] then follow.
    pub fn compact(g: &Gpu, shape: &MoeShape, host_gate: &[f32]) -> MoeActs {
        Self::compact_for(g, shape, host_gate, &GluSpec::default())
    }

    /// [`Self::compact`] for experts under a declared activation ([`ExpertSet`]): a fused gate/up layout saves its
    /// `[rows, 2 * moe_ff]` projection output where the separate layout saves `gate_pre` and `up`.
    pub fn compact_for(g: &Gpu, shape: &MoeShape, host_gate: &[f32], glu: &GluSpec) -> MoeActs {
        assert_eq!(host_gate.len(), (shape.rows * shape.n_experts) as usize, "MoeActs::compact: host_gate must be the full [rows, n_experts] gate");
        let (combined, regions) = route_rows(shape, host_gate);
        let idx = g.storage(combined.len().max(1) as u64);
        g.write(&idx, &combined);
        let mut owner = vec![0u32; combined.len().max(1)];
        for (e, &(start, count)) in regions.iter().enumerate() {
            owner[start as usize..(start + count) as usize].fill(e as u32);
        }
        let experts = g.storage(owner.len() as u64);
        g.write(&experts, &owner);
        let (ff, d) = (shape.moe_ff as u64, shape.d_model as u64);
        let rows = |e: usize| regions[e].1.max(1) as u64;
        let n = shape.n_experts as usize;
        let (gate_up, up) = if glu.is_fused() { (2 * ff, 0) } else { (ff, ff) };
        MoeActs {
            gate_pre: (0..n).map(|e| g.storage(rows(e) * gate_up)).collect(),
            up: (0..n).map(|e| g.storage((rows(e) * up).max(1))).collect(),
            h: (0..n).map(|e| g.storage(rows(e) * ff)).collect(),
            expert_out: (0..n).map(|e| g.storage(rows(e) * d)).collect(),
            routed: Some(RoutedRows { idx, experts, regions }),
            fused: glu.is_fused(),
        }
    }

    /// Expert `e`'s saved activations under a declared activation: the [`GluScratch`] [`expert_fwd_glu`] wrote.
    fn glu_at(&self, e: usize) -> GluScratch<'_> {
        GluScratch { gate_up: &self.gate_pre[e], up: (!self.fused).then_some(&self.up[e]), h: &self.h[e], expert_out: &self.expert_out[e] }
    }

    /// Expert `e`'s saved activations, as an [`ExpertScratch`] - the same
    /// value forward AND backward read for that expert (forward writes it
    /// during the layer's forward pass; backward reads it here unchanged).
    pub fn at(&self, e: usize) -> ExpertScratch<'_> {
        ExpertScratch { gate_pre: &self.gate_pre[e], up: &self.up[e], h: &self.h[e], expert_out: &self.expert_out[e] }
    }
}

/// One piece of a model's recorded training pass over MoE layers: the dispatches fixed when the pass was built, or one
/// MoE layer's routed experts over `rows` rows, whose shapes follow the rows routed to each expert in this pass
/// ([`MoeActs::compact`]) and which the model builds when the pass reaches them ([`experts_fwd_train`] in the
/// forward, [`moe_layer_bwd`] in the backward). `LayerBegin` and `LayerEnd` bracket each layer's part, where a
/// layer-streamed build loads the layer and finishes its update ([`crate::streamed::LayeredPass`]).
pub enum PassSeg {
    Steps(Vec<Step>),
    Experts { layer: usize, rows: u32, stage: ExpertStage },
    LayerBegin(usize),
    LayerEnd(usize),
}

/// What a [`PassSeg::Experts`] does with its layer's routed experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertStage {
    /// The forward. `keep` holds the activations for the backward; a pass that recomputes each layer before its
    /// backward drops them (the replay keeps its own).
    Forward { keep: bool },
    Backward,
}

/// The routed experts' training forward, accumulating every expert's gate-weighted output into `acc` (which the
/// caller zeroes) and saving what [`moe_layer_bwd`] reads into `acts`. Over row-compacted activations
/// ([`MoeActs::compact`]) each expert runs on its routed rows only: they are gathered, the expert's projections run on
/// them, and its output is scattered back gate-scaled. `weights[e]` is expert `e`'s ([`ExpertWeights`]).
pub fn experts_fwd_train(g: &Gpu, ids: &MoeIds, shape: &MoeShape, x: &DeviceBuffer, gate: &DeviceBuffer, weights: &[ExpertWeights], acts: &MoeActs, acc: &DeviceBuffer) -> Vec<Step> {
    assert_eq!(weights.len(), shape.n_experts as usize, "experts_fwd_train: one ExpertWeights per expert");
    let Some(routed) = &acts.routed else {
        let mut steps = Vec::new();
        for (e, w) in weights.iter().enumerate() {
            steps.extend(expert_fwd(g, ids, shape, x, gate, &w.gate_w, &w.up_w, &w.down_w, &acts.at(e), acc, e as u32, w.w_off, true));
        }
        return steps;
    };
    assert!(!acts.fused, "experts_fwd_train: SwiGLU over separate projections saves separate activations (MoeActs::compact)");
    compact_fwd(g, shape, x, gate, routed, acts, acc, |e, sub, x_c, gate_c, steps| {
        let w = &weights[e];
        // The expert's projections over its rows; its dense combine (the fifth step) gives way to the gate-scaled
        // scatter of the compacted output back to the rows it came from.
        let [gate_pre, up, silu, down, _combine] = expert_fwd(g, ids, sub, x_c, gate_c, &w.gate_w, &w.up_w, &w.down_w, &acts.at(e), acc, e as u32, w.w_off, true);
        steps.extend([gate_pre, up, silu, down]);
        Ok(())
    })
    .expect("the SwiGLU expert steps cannot fail")
}

/// The row-compacted training forward's frame, shared by every expert kind: per expert with routed rows, its rows of
/// `x` and of the gate are gathered (`[count, d_model]`, `[count, n_experts]`), `expert` emits the steps that write the
/// expert's output to `acts.expert_out[e]` from them, and that output is scattered back gate-scaled into `acc`.
#[allow(clippy::too_many_arguments)]
fn compact_fwd(
    g: &Gpu,
    shape: &MoeShape,
    x: &DeviceBuffer,
    gate: &DeviceBuffer,
    routed: &RoutedRows,
    acts: &MoeActs,
    acc: &DeviceBuffer,
    mut expert: impl FnMut(usize, &MoeShape, &DeviceBuffer, &DeviceBuffer, &mut Vec<Step>) -> Result<(), String>,
) -> Result<Vec<Step>, String> {
    let (d, ne) = (shape.d_model, shape.n_experts);
    let (gather, scatter) = (compact_kernel(g, "embed"), compact_kernel(g, "moe_scatter_scaled_add"));
    let most = routed.most_rows();
    let (x_c, gate_c) = (g.storage(most * d as u64), g.storage(most * ne as u64));
    let full = (0u64, 0u64);
    let mut steps = Vec::new();
    // Every `start` below (and in `CompactBwd`) is a region start from `route_rows`, which pads each to a multiple of
    // 64 words (256 bytes): the index-list bindings are aligned for any expert counts.
    for (e, &(start, count)) in routed.regions.iter().enumerate() {
        if count == 0 {
            continue;
        }
        let rows = (start as u64, count as u64);
        steps.push(g.step_sliced(gather, &[&routed.idx, x, &x_c], &[rows, full, full], &[d, count], count * d));
        steps.push(g.step_sliced(gather, &[&routed.idx, gate, &gate_c], &[rows, full, full], &[ne, count], count * ne));
        let sub = MoeShape { rows: count, ..*shape };
        expert(e, &sub, &x_c, &gate_c, &mut steps)?;
        steps.push(g.step_sliced(scatter, &[&routed.idx, gate, &acts.expert_out[e], acc], &[rows, full, full, full], &[count, d, ne, e as u32, 1], count * d));
    }
    Ok(steps)
}

/// Where the routed experts' projections of a training pass live ([`ExpertSet`]).
#[derive(Clone, Copy)]
pub enum ExpertBank<'a> {
    /// Device f32 matrices, one [`GluWeights`] per expert (its own buffers, or banks addressed by offsets), trainable
    /// ([`moe_layer_bwd_set`] writes the gradients [`GluGrads`] name) or frozen.
    Dense(&'a [GluWeights<'a>]),
    /// A frozen base held in its stored microscaled encoding ([`MicroBank`], NVFP4 or MXFP8 E4M3): `gate_up` is the
    /// gate projection `[n_experts, moe_ff, d_model]` with `up` beside it (the separate layout) or the fused
    /// `[n_experts, 2 * moe_ff, d_model]` (`up` absent), `down` is `[n_experts, d_model, moe_ff]`. The products read the
    /// codes in place (`moe_{nvfp4,mxfp8}_gemv_gather` forward, `moe_{..}_dx_gather` input gradient); a bank has no
    /// weight gradient, a trainable delta rides beside it as an adapter.
    Micro { gate_up: &'a MicroBank, up: Option<&'a MicroBank>, down: &'a MicroBank },
}

/// The routed experts of a row-compacted training pass ([`experts_fwd_train_set`], [`moe_layer_bwd_set`]): their
/// declared activation and gate/up layout ([`crate::glu`]) and where their weights live. A model registers
/// [`COMPACT_TRAIN_KERNELS`] (which carries the activation pair) and, for a [`ExpertBank::Micro`] bank,
/// [`crate::ops::micro_bank_kernels`].
#[derive(Clone, Copy)]
pub struct ExpertSet<'a> {
    pub glu: GluSpec,
    pub bank: ExpertBank<'a>,
}

impl ExpertSet<'_> {
    /// Every declared shape agrees with `shape`: one weight set per expert, `up` present exactly for the separate
    /// layout, bank dimensions and block counts as the module doc of [`ExpertBank`] states.
    pub fn check(&self, shape: &MoeShape) -> Result<(), String> {
        let (e, d, ff) = (shape.n_experts, shape.d_model, shape.moe_ff);
        let gate_rows = if self.glu.is_fused() { 2 * ff } else { ff };
        match self.bank {
            ExpertBank::Dense(w) => {
                if w.len() != e as usize {
                    return Err(format!("ExpertSet: {} expert weight sets for {e} experts", w.len()));
                }
                if let Some(i) = w.iter().position(|w| w.up_w.is_some() == self.glu.is_fused()) {
                    return Err(format!("ExpertSet: expert {i}'s up projection must be present exactly for the separate layout ({:?})", self.glu.layout));
                }
            }
            ExpertBank::Micro { gate_up, up, down } => {
                if up.is_some() == self.glu.is_fused() {
                    return Err(format!("ExpertSet: the up bank must be present exactly for the separate layout ({:?})", self.glu.layout));
                }
                let want = [("gate_up", Some(gate_up), gate_rows, d), ("up", up, ff, d), ("down", Some(down), d, ff)];
                for (name, bank, n, k) in want {
                    let Some(b) = bank else { continue };
                    if (b.blocks, b.n, b.k) != (e, n, k) {
                        return Err(format!("ExpertSet: the {name} bank is {} x [{}, {}], the layer wants {e} x [{n}, {k}]", b.blocks, b.n, b.k));
                    }
                }
            }
        }
        Ok(())
    }
}

/// The kernels of the declared activation, resolved by name from [`COMPACT_TRAIN_KERNELS`].
fn glu_ids(g: &Gpu) -> GluIds {
    GluIds { act: compact_kernel(g, "glu_act"), act_bwd: compact_kernel(g, "glu_act_bwd") }
}

/// The routed experts' row-compacted training forward under a declared activation and weight bank: [`experts_fwd_train`]
/// for an [`ExpertSet`]. `acts` are [`MoeActs::compact_for`] the set's activation (built from the readback of `gate`),
/// `acc` is zeroed by the caller and every routed expert's gate-weighted output is added into it. `ids` supplies the
/// gated projection and combine kernels a [`ExpertBank::Dense`] bank runs through. An error names a shape that does not
/// fit or a bank kernel that is not registered.
#[allow(clippy::too_many_arguments)]
pub fn experts_fwd_train_set(g: &Gpu, ids: &MoeIds, set: &ExpertSet, shape: &MoeShape, x: &DeviceBuffer, gate: &DeviceBuffer, acts: &MoeActs, acc: &DeviceBuffer) -> Result<Vec<Step>, String> {
    experts_fwd_train_adapted(g, ids, set, &ExpertAdapters::default(), shape, x, gate, acts, acc)
}

/// [`experts_fwd_train_set`] with low-rank adapters over the expert projections ([`ExpertAdapters`]): on each expert's
/// routed rows, an adapted projection's output gains `scale * B_e (A_e x)` before the activation (gate/up) or the
/// combine (down) reads it. Adapters ride beside a frozen [`ExpertBank::Micro`] bank; a [`ExpertBank::Dense`] bank with
/// adapters is refused (its weights train themselves). The model registers [`EXPERT_LORA_KERNELS`] beside the compacted
/// path's kernels.
#[allow(clippy::too_many_arguments)]
pub fn experts_fwd_train_adapted(g: &Gpu, ids: &MoeIds, set: &ExpertSet, adapters: &ExpertAdapters, shape: &MoeShape, x: &DeviceBuffer, gate: &DeviceBuffer, acts: &MoeActs, acc: &DeviceBuffer) -> Result<Vec<Step>, String> {
    set.check(shape)?;
    let routed = acts.routed.as_ref().ok_or("experts_fwd_train_set: the activations must be row-compacted (MoeActs::compact_for)")?;
    if acts.fused != set.glu.is_fused() {
        return Err(format!("experts_fwd_train_set: the activations were built for another gate/up layout than {:?}", set.glu.layout));
    }
    let lora = AdaptedProjections::new(g, adapters, shape, set.glu.is_fused(), matches!(set.bank, ExpertBank::Dense(_)), routed.most_rows())?;
    let glu = glu_ids(g);
    let ff = shape.moe_ff;
    compact_fwd(g, shape, x, gate, routed, acts, acc, |e, sub, x_c, gate_c, steps| {
        let saved = acts.glu_at(e);
        match set.bank {
            ExpertBank::Dense(w) => {
                let mut s = expert_fwd_glu(g, ids, &glu, &set.glu, sub, x_c, gate_c, &w[e], &saved, acc, e as u32, true);
                // The dense combine gives way to the gate-scaled scatter.
                s.pop();
                steps.extend(s);
            }
            ExpertBank::Micro { gate_up, up, down } => {
                let at = (&routed.experts, (routed.regions[e].0 as u64, sub.rows as u64));
                let eu = e as u32;
                steps.push(gate_up.gather_at(g, x_c, at, saved.gate_up, sub.rows, 1)?);
                lora.forward(g, 0, sub, eu, x_c, gate_c, saved.gate_up, steps);
                if let (Some(up), Some(up_out)) = (up, saved.up) {
                    steps.push(up.gather_at(g, x_c, at, up_out, sub.rows, 1)?);
                    lora.forward(g, 1, sub, eu, x_c, gate_c, up_out, steps);
                }
                steps.push(glu_act_step(g, &glu, &set.glu, sub.rows, ff, saved.gate_up, saved.up, saved.h));
                steps.push(down.gather_at(g, saved.h, at, saved.expert_out, sub.rows, 1)?);
                lora.forward(g, 2, sub, eu, saved.h, gate_c, saved.expert_out, steps);
            }
        }
        Ok(())
    })
}

/// Kernel indices [`expert_dgate`]/[`expert_bwd`] dispatch, resolved by the
/// calling model against its own registered pipeline list.
#[derive(Clone, Copy)]
pub struct MoeIdsBwd {
    pub scale_add_dexp: usize,
    pub scale_add_dgate: usize,
    pub silu_da: usize,
    pub silu_db: usize,
    /// `moe_linear_gated_dx.wgsl` when `linear_gated`, else `matmul_dx.wgsl`
    /// (or a tiled sibling with the same 4-buffer/4-param dense contract).
    pub linear_dx: usize,
    /// `moe_linear_gated_dw.wgsl` when `linear_gated`, else `matmul_dw.wgsl`
    /// (or a tiled sibling with the same 3-buffer/3-param dense contract).
    pub linear_dw: usize,
    /// Selects the gated kernels (5 bindings incl. `gate`, skip non-routed
    /// rows - bit-identical to the dense kernels over the same `dy`, since a
    /// non-routed row's `dy` is already exactly 0.0 there; see
    /// `moe_linear_gated_dx.wgsl`'s own doc) vs the dense ones (measure
    /// before committing either way).
    pub linear_gated: bool,
}

/// One expert's three projection weights, as [`moe_layer_bwd`] takes them.
///
/// The three handles may be that expert's own buffers (`w_off == 0`) or the
/// three per-projection `[n_experts, out, in]` banks every expert shares, in
/// which case `w_off` is [`bank_offset`] - the element offset of THIS
/// expert's matrix. One offset serves all three because every projection's
/// per-expert matrix holds the same `moe_ff * d_model` elements, and the
/// gradient buffers in the matching [`ExpertGrads`] have the identical
/// layout, so the same offset addresses those too.
#[derive(Clone)]
pub struct ExpertWeights {
    pub gate_w: DeviceBuffer,
    pub up_w: DeviceBuffer,
    pub down_w: DeviceBuffer,
    pub w_off: u32,
}

/// One expert's weight gradients - `None` skips that weight's dW entirely
/// (a frozen weight, or a caller that only wants dX for this expert).
#[derive(Clone, Copy)]
pub struct ExpertGrads<'a> {
    pub gate_w: Option<&'a DeviceBuffer>,
    pub up_w: Option<&'a DeviceBuffer>,
    pub down_w: Option<&'a DeviceBuffer>,
}

/// Scratch for one expert's backward pass, sized once by the caller and
/// reused across experts (fully overwritten each call).
pub struct ExpertBwdScratch<'a> {
    pub d_expert_out: &'a DeviceBuffer,
    pub d_h: &'a DeviceBuffer,
    pub d_gate_pre: &'a DeviceBuffer,
    pub d_up: &'a DeviceBuffer,
}

/// Phase A of an MoE layer's backward: gradient w.r.t. one expert's gate
/// weight (`scale_add_dgate.wgsl`), writing column `e_idx` of `d_gate` from
/// that expert's SAVED output (`saved.expert_out`, from [`MoeActs::at`]).
/// Must run for EVERY expert BEFORE [`router_bwd`] - the router needs the
/// WHOLE `d_gate` row, and this call only ever writes one column of it. See
/// [`moe_layer_bwd`]'s doc for the full ordering contract.
pub fn expert_dgate(g: &Gpu, ids: &MoeIdsBwd, shape: &MoeShape, saved: &ExpertScratch, d_acc: &DeviceBuffer, d_gate: &DeviceBuffer, e_idx: u32) -> Step {
    let (rows, d, e) = (shape.rows, shape.d_model, shape.n_experts);
    g.step(ids.scale_add_dgate, &[saved.expert_out, d_acc, d_gate], &[rows, d, e, e_idx], rows)
}

/// Phase C of an MoE layer's backward: one expert's SwiGLU backward,
/// accumulating dX into `d_x` (the shared input gradient every expert
/// contributes to). Must run AFTER [`router_bwd`] (see [`moe_layer_bwd`]'s
/// ordering contract) - mirrors `crates/toymoe/src/train.rs`'s Phase C loop and
/// `crates/glmdsa/src/model.rs`'s per-expert MLP backward arm exactly (both
/// already gradient-checked); this hoists that sequence, it does not
/// re-derive it.
///
/// `accumulate` governs only the FIRST touch to `d_x` within this call (the
/// up-projection's dX write) - mirroring [`expert_fwd`]'s own `accumulate`
/// semantics exactly (`false` only when nothing has written `d_x` yet for
/// this row, e.g. a frozen/non-dispatched router). The gate-projection's dX
/// write that follows always accumulates on top of whatever the up
/// projection just wrote, since both happen within this one expert's call.
/// Every current caller passes `true` (the router's own backward, run first
/// by [`moe_layer_bwd`], already established `d_x`'s base value).
///
/// `w_off` is [`expert_fwd`]'s, and addresses this expert's matrix inside
/// BOTH the weight buffers and `gr`'s gradient buffers - a fused weight bank
/// and its gradient have the same layout, so one offset covers both. The
/// non-gated (`ids.linear_gated == false`) `matmul_dx`/`matmul_dw` fallback
/// has no such field, so a caller on a fused bank must use the gated tier.
#[allow(clippy::too_many_arguments)]
pub fn expert_bwd(
    g: &Gpu,
    ids: &MoeIdsBwd,
    shape: &MoeShape,
    x: &DeviceBuffer,
    gate: &DeviceBuffer,
    gate_w: &DeviceBuffer,
    up_w: &DeviceBuffer,
    down_w: &DeviceBuffer,
    gr: &ExpertGrads,
    saved: &ExpertScratch,
    sb: &ExpertBwdScratch,
    d_acc: &DeviceBuffer,
    d_x: &DeviceBuffer,
    e_idx: u32,
    w_off: u32,
    accumulate: bool,
    steps: &mut Vec<Step>,
) {
    let (m, d, ff, e) = (shape.rows, shape.d_model, shape.moe_ff, shape.n_experts);
    assert!(
        w_off == 0 || ids.linear_gated,
        "expert_bwd: a fused expert bank (w_off={w_off}) needs the gated kernel tier - \
         matmul_dx/matmul_dw have no weight-offset field"
    );

    let dx = |g: &Gpu, dy: &DeviceBuffer, w: &DeviceBuffer, out: &DeviceBuffer, k: u32, n: u32, acc: u32, steps: &mut Vec<Step>| {
        if ids.linear_gated {
            steps.push(g.step(ids.linear_dx, &[dy, w, gate, out], &[m, k, n, e, e_idx, acc, w_off], m * k));
        } else {
            steps.push(g.step(ids.linear_dx, &[dy, w, out], &[m, k, n, acc], m * k));
        }
    };
    let dw = |g: &Gpu, dy: &DeviceBuffer, xin: &DeviceBuffer, dwbuf: &DeviceBuffer, k: u32, n: u32, steps: &mut Vec<Step>| {
        if ids.linear_gated {
            steps.push(g.step(ids.linear_dw, &[dy, xin, gate, dwbuf], &[m, k, n, e, e_idx, w_off], n * k));
        } else {
            steps.push(g.step(ids.linear_dw, &[dy, xin, dwbuf], &[m, k, n], n * k));
        }
    };

    // d_expert_out_e = gate[:,e] * d_moe_acc  (scale_add's own backward half 1)
    steps.push(g.step(ids.scale_add_dexp, &[gate, d_acc, sb.d_expert_out], &[m, d, e, e_idx], m * d));

    // down projection: dW (if trainable) + dX -> d_h (fresh per expert, accumulate=0)
    if let Some(w) = gr.down_w {
        dw(g, sb.d_expert_out, saved.h, w, ff, d, steps);
    }
    dx(g, sb.d_expert_out, down_w, sb.d_h, ff, d, 0, steps);

    // SwiGLU backward: d_h -> d_gate_pre, d_up (mirrors block::swiglu_bwd's
    // two-step body; not called directly to avoid pulling in block::KernelIds
    // for two lines this module already has its own ids for).
    steps.push(g.step(ids.silu_da, &[saved.gate_pre, saved.up, sb.d_h, sb.d_gate_pre], &[m * ff], m * ff));
    steps.push(g.step(ids.silu_db, &[saved.gate_pre, sb.d_h, sb.d_up], &[m * ff], m * ff));

    // up projection: dW (if trainable) + dX -> d_x (first touch: caller's accumulate)
    if let Some(w) = gr.up_w {
        dw(g, sb.d_up, x, w, d, ff, steps);
    }
    dx(g, sb.d_up, up_w, d_x, d, ff, accumulate as u32, steps);

    // gate projection: dW (if trainable) + dX -> d_x (always accumulates on
    // top of the up-projection's write above, within this same expert call)
    if let Some(w) = gr.gate_w {
        dw(g, sb.d_gate_pre, x, w, d, ff, steps);
    }
    dx(g, sb.d_gate_pre, gate_w, d_x, d, ff, 1, steps);
}

/// One MoE layer's full backward pass: Phase A (every expert's `d_gate`
/// column, [`expert_dgate`]) -> Phase B ([`router_bwd`]'s kernel-level
/// router backward, THEN the router weight's own dense-linear backward,
/// `router_weight_bwd` - caller-supplied since that GEMM's kernel/tiling
/// choice is not MoE-specific math this module should own, e.g.
/// `crates/glmdsa`'s adaptive `pick_gemm` vs plain `MATMUL_DW`/`MATMUL_DX`) ->
/// Phase C (every expert's SwiGLU backward, [`expert_bwd`], accumulating
/// into `d_x`).
///
/// This exact order is REQUIRED, not incidental: [`router_bwd`] needs the
/// WHOLE `d_gate` row (every expert's column written first, Phase A), and
/// running Phase C before `router_weight_bwd` would accumulate expert
/// gradients into `d_x` before the router's own base value exists there
/// (`router_weight_bwd`'s dX write must be the FIRST touch to `d_x`,
/// accumulate=0). Every caller should use this wrapper rather than the
/// three phases' primitives directly, so the ordering cannot silently drift
/// per call site - the exact failure class `gradcheck`'s own doc warns
/// about: a partial gradient that a scalar check alone can pass by
/// coincidence (the T5 `rel_bias` case: an error of a third of the value,
/// which `directional_check` alone reported as `rel_err = 6.2e-4`).
///
/// `router_weight_bwd`'s steps must reference the SAME `d_router_logits`
/// buffer [`router_bwd`] writes - `Step`s are plain dispatch descriptors
/// (kernel index + buffer handles + params), not lazily evaluated, so the
/// caller may build them before this call returns; only their POSITION in
/// the returned step list (after `router_bwd`'s steps, before Phase C)
/// matters, which this function fixes.
#[allow(clippy::too_many_arguments)]
pub fn moe_layer_bwd(
    g: &Gpu,
    router_bwd_ids: &RouterBwdIds,
    expert_bwd_ids: &MoeIdsBwd,
    kind: RouterKind,
    shape: &MoeShape,
    logits: &DeviceBuffer,
    gate: &DeviceBuffer,
    fe: Option<&DeviceBuffer>,
    d_gate: &DeviceBuffer,
    d_router_logits: &DeviceBuffer,
    router_weight_bwd: &[Step],
    x: &DeviceBuffer,
    expert_weights: &[ExpertWeights],
    expert_grads: &[ExpertGrads],
    acts: &MoeActs,
    sb: &ExpertBwdScratch,
    d_moe_acc: &DeviceBuffer,
    d_x: &DeviceBuffer,
) -> Vec<Step> {
    assert_eq!(expert_weights.len(), shape.n_experts as usize, "moe_layer_bwd: expert_weights.len() must equal shape.n_experts");
    assert_eq!(expert_grads.len(), shape.n_experts as usize, "moe_layer_bwd: expert_grads.len() must equal shape.n_experts");
    if let Some(routed) = &acts.routed {
        let ctx = CompactBwd { g, ids: expert_bwd_ids, shape, routed, acts, x, gate, d_moe_acc, d_x };
        let mut steps = ctx.dgate(d_gate);
        steps.extend(router_bwd(g, router_bwd_ids, kind, shape, logits, gate, d_gate, d_router_logits, fe));
        steps.extend_from_slice(router_weight_bwd);
        ctx.experts(&mut steps, |e, sub, x_c, gate_c, d_acc_c, dx_c, steps| {
            let w = &expert_weights[e];
            expert_bwd(g, expert_bwd_ids, sub, x_c, gate_c, &w.gate_w, &w.up_w, &w.down_w, &expert_grads[e], &acts.at(e), sb, d_acc_c, dx_c, e as u32, w.w_off, false, steps);
            Ok(())
        })
        .expect("the SwiGLU expert steps cannot fail");
        return steps;
    }

    let mut steps = Vec::new();

    // Phase A: every expert's d_gate column.
    for e_idx in 0..shape.n_experts as usize {
        steps.push(expert_dgate(g, expert_bwd_ids, shape, &acts.at(e_idx), d_moe_acc, d_gate, e_idx as u32));
    }

    // Phase B: router backward (kernel-level), then the router weight's own
    // dense-linear backward (caller-supplied -- see this fn's own doc).
    steps.extend(router_bwd(g, router_bwd_ids, kind, shape, logits, gate, d_gate, d_router_logits, fe));
    steps.extend_from_slice(router_weight_bwd);

    // Phase C: every expert's SwiGLU backward, accumulating into d_x (whose
    // base value router_weight_bwd's own dX write already established above).
    for (e_idx, w) in expert_weights.iter().enumerate() {
        expert_bwd(
            g,
            expert_bwd_ids,
            shape,
            x,
            gate,
            &w.gate_w,
            &w.up_w,
            &w.down_w,
            &expert_grads[e_idx],
            &acts.at(e_idx),
            sb,
            d_moe_acc,
            d_x,
            e_idx as u32,
            w.w_off,
            true,
            &mut steps,
        );
    }

    steps
}

/// Whether an MoE layer's backward differentiates through its routing weights ([`moe_layer_bwd_set`]).
pub enum RouterGrad<'a> {
    /// The full gradient: every expert's column of `d_gate` (Phase A), the router's kernel-level backward and then the
    /// router weight's own dense-linear backward (`router_weight_bwd`, caller-built, whose dX write must be the FIRST
    /// touch of `d_x`, accumulate 0) - exactly [`moe_layer_bwd`]'s ordering contract. `d_gate` must hold zeros.
    Full { ids: &'a RouterBwdIds, kind: RouterKind, logits: &'a DeviceBuffer, fe: Option<&'a DeviceBuffer>, d_gate: &'a DeviceBuffer, d_router_logits: &'a DeviceBuffer, router_weight_bwd: &'a [Step] },
    /// The routing weights held constant (a stop-gradient through the router: no gate gradient, no router backward,
    /// nothing written for the router weight). The input gradient is then the experts' part only, ADDED into whatever
    /// `d_x` holds (zero it, or pass the gradient other branches already wrote). A declared choice, never a fallback:
    /// the layer's true gradient also flows through the router.
    Detached,
}

/// One MoE layer's backward over row-compacted activations for an [`ExpertSet`]: [`moe_layer_bwd`] for a declared
/// activation and weight bank, with the router's part chosen by `router` ([`RouterGrad`]). `grads[e]` names the weight
/// gradients to write for a [`ExpertBank::Dense`] expert (`None` skips one) and must be empty for a frozen
/// [`ExpertBank::Micro`] bank, which has none: there the experts contribute their input gradient only, through the
/// transposed bank products. `sb` is sized for the largest expert's rows (`d_gate_up` `[rows, 2 * moe_ff]` for a fused
/// layout). Each expert's input gradient is added into `d_x` on its routed rows.
#[allow(clippy::too_many_arguments)]
pub fn moe_layer_bwd_set(
    g: &Gpu,
    router: RouterGrad,
    ids: &MoeIdsBwd,
    set: &ExpertSet,
    grads: &[GluGrads],
    shape: &MoeShape,
    x: &DeviceBuffer,
    gate: &DeviceBuffer,
    acts: &MoeActs,
    sb: &GluBwdScratch,
    d_moe_acc: &DeviceBuffer,
    d_x: &DeviceBuffer,
) -> Result<Vec<Step>, String> {
    moe_layer_bwd_adapted(g, router, ids, set, grads, &ExpertAdapters::default(), &ExpertAdapterGrads::default(), shape, x, gate, acts, sb, d_moe_acc, d_x)
}

/// [`moe_layer_bwd_set`] for a layer trained with [`experts_fwd_train_adapted`]'s adapters (the same `adapters`): the
/// adapters' shares of the down-projection input gradient and of the layer's input gradient flow on every routed row,
/// and each adapter with buffers in `adapter_grads` has its routed experts' `dA` / `dB` ADDED into them
/// ([`ExpertLoraGrads`]); an expert no row routes to is not written, and an adapter without buffers stays frozen.
#[allow(clippy::too_many_arguments)]
pub fn moe_layer_bwd_adapted(
    g: &Gpu,
    router: RouterGrad,
    ids: &MoeIdsBwd,
    set: &ExpertSet,
    grads: &[GluGrads],
    adapters: &ExpertAdapters,
    adapter_grads: &ExpertAdapterGrads,
    shape: &MoeShape,
    x: &DeviceBuffer,
    gate: &DeviceBuffer,
    acts: &MoeActs,
    sb: &GluBwdScratch,
    d_moe_acc: &DeviceBuffer,
    d_x: &DeviceBuffer,
) -> Result<Vec<Step>, String> {
    set.check(shape)?;
    let routed = acts.routed.as_ref().ok_or("moe_layer_bwd_set: the activations must be row-compacted (MoeActs::compact_for)")?;
    if acts.fused != set.glu.is_fused() {
        return Err(format!("moe_layer_bwd_set: the activations were built for another gate/up layout than {:?}", set.glu.layout));
    }
    match set.bank {
        ExpertBank::Dense(_) if grads.len() != shape.n_experts as usize => return Err(format!("moe_layer_bwd_set: {} gradient sets for {} experts", grads.len(), shape.n_experts)),
        ExpertBank::Micro { .. } if !grads.is_empty() => return Err("moe_layer_bwd_set: a microscaled bank is a frozen base and has no weight gradients".into()),
        _ => {}
    }
    adapter_grads.check(adapters)?;
    let lora = AdaptedProjections::new(g, adapters, shape, set.glu.is_fused(), matches!(set.bank, ExpertBank::Dense(_)), routed.most_rows())?;
    let ctx = CompactBwd { g, ids, shape, routed, acts, x, gate, d_moe_acc, d_x };
    let mut steps = Vec::new();
    if let RouterGrad::Full { ids: rids, kind, logits, fe, d_gate, d_router_logits, router_weight_bwd } = router {
        steps.extend(ctx.dgate(d_gate));
        steps.extend(router_bwd(g, rids, kind, shape, logits, gate, d_gate, d_router_logits, fe));
        steps.extend_from_slice(router_weight_bwd);
    }
    let glu = glu_ids(g);
    let ff = shape.moe_ff;
    ctx.experts(&mut steps, |e, sub, x_c, gate_c, d_acc_c, dx_c, steps| {
        let saved = acts.glu_at(e);
        match set.bank {
            ExpertBank::Dense(w) => expert_bwd_glu(g, ids, &glu, &set.glu, sub, x_c, gate_c, &w[e], &grads[e], &saved, sb, d_acc_c, dx_c, e as u32, false, steps),
            ExpertBank::Micro { gate_up, up, down } => {
                let at = (&routed.experts, (routed.regions[e].0 as u64, sub.rows as u64));
                // The expert's share of the combine, then the transposed products through the frozen bank.
                steps.push(g.step(ids.scale_add_dexp, &[gate_c, d_acc_c, sb.d_expert_out], &[sub.rows, sub.d_model, sub.n_experts, e as u32], sub.rows * sub.d_model));
                let eu = e as u32;
                steps.push(down.gather_dx_at(g, sb.d_expert_out, at, sb.d_h, sub.rows, false)?);
                lora.backward(g, 2, adapter_grads.down, sub, eu, saved.h, gate_c, sb.d_expert_out, sb.d_h, steps);
                steps.push(glu_act_bwd_step(g, &glu, &set.glu, sub.rows, ff, saved.gate_up, saved.up, sb.d_h, sb.d_gate_up, sb.d_up));
                match up {
                    Some(up) => {
                        steps.push(up.gather_dx_at(g, sb.d_up, at, dx_c, sub.rows, false)?);
                        steps.push(gate_up.gather_dx_at(g, sb.d_gate_up, at, dx_c, sub.rows, true)?);
                        lora.backward(g, 1, adapter_grads.up, sub, eu, x_c, gate_c, sb.d_up, dx_c, steps);
                    }
                    None => steps.push(gate_up.gather_dx_at(g, sb.d_gate_up, at, dx_c, sub.rows, false)?),
                }
                lora.backward(g, 0, adapter_grads.gate_up, sub, eu, x_c, gate_c, sb.d_gate_up, dx_c, steps);
            }
        }
        Ok(())
    })?;
    Ok(steps)
}

/// [`moe_layer_bwd`] over row-compacted activations: every expert's phases run on its routed rows, gathered from the
/// layer's buffers, and its gradients are added back to the rows they came from. `d_gate` must hold zeros (its
/// columns are added into, one expert each); `d_x` holds the router's input gradient, as for the dense form.
struct CompactBwd<'a> {
    g: &'a Gpu,
    ids: &'a MoeIdsBwd,
    shape: &'a MoeShape,
    routed: &'a RoutedRows,
    acts: &'a MoeActs,
    x: &'a DeviceBuffer,
    gate: &'a DeviceBuffer,
    d_moe_acc: &'a DeviceBuffer,
    d_x: &'a DeviceBuffer,
}

impl CompactBwd<'_> {
    /// `src`'s rows routed to the expert at `rows` (`(start, count)` in the index list), into `dst`. `start` is a
    /// `route_rows` region start, a multiple of 64 words, so the index-list binding is aligned.
    fn gather(&self, rows: (u32, u32), src: &DeviceBuffer, dst: &DeviceBuffer, width: u32) -> Step {
        let (start, count) = rows;
        let full = (0u64, 0u64);
        self.g.step_sliced(compact_kernel(self.g, "embed"), &[&self.routed.idx, src, dst], &[(start as u64, count as u64), full, full], &[width, count], count * width)
    }

    /// `out[row, col0 .. col0 + width] += src[i, col0 .. col0 + width]` for the expert's rows.
    fn scatter_add(&self, rows: (u32, u32), src: &DeviceBuffer, out: &DeviceBuffer, width: u32, stride: u32, col0: u32) -> Step {
        let (start, count) = rows;
        let full = (0u64, 0u64);
        self.g.step_sliced(
            compact_kernel(self.g, "rows_scatter_add"),
            &[&self.routed.idx, src, out],
            &[(start as u64, count as u64), full, full],
            &[count, width, stride, stride, col0],
            count * width,
        )
    }

    /// Phase A: every expert's column of `d_gate`, from its saved compacted output.
    fn dgate(&self, d_gate: &DeviceBuffer) -> Vec<Step> {
        let (d, ne) = (self.shape.d_model, self.shape.n_experts);
        let most = self.routed.most_rows();
        let (d_acc_c, d_gate_c) = (self.g.storage(most * d as u64), self.g.storage(most * ne as u64));
        let mut steps = Vec::new();
        for (e, &rows) in self.routed.regions.iter().enumerate().filter(|(_, r)| r.1 > 0) {
            let sub = MoeShape { rows: rows.1, ..*self.shape };
            steps.push(self.gather(rows, self.d_moe_acc, &d_acc_c, d));
            steps.push(expert_dgate(self.g, self.ids, &sub, &self.acts.at(e), &d_acc_c, &d_gate_c, e as u32));
            steps.push(self.scatter_add(rows, &d_gate_c, d_gate, 1, ne, e as u32));
        }
        steps
    }

    /// Phase C: every expert's backward on its rows: its rows of `x`, the gate and the output gradient gathered, `expert`
    /// writing the expert's input gradient `[count, d_model]` (overwriting, not adding) into the compacted buffer it is
    /// handed, which is then added into `d_x`.
    #[allow(clippy::type_complexity)]
    fn experts(
        &self,
        steps: &mut Vec<Step>,
        mut expert: impl FnMut(usize, &MoeShape, &DeviceBuffer, &DeviceBuffer, &DeviceBuffer, &DeviceBuffer, &mut Vec<Step>) -> Result<(), String>,
    ) -> Result<(), String> {
        let (d, ne) = (self.shape.d_model, self.shape.n_experts);
        let most = self.routed.most_rows();
        let g = self.g;
        let (x_c, gate_c, d_acc_c, dx_c) = (g.storage(most * d as u64), g.storage(most * ne as u64), g.storage(most * d as u64), g.storage(most * d as u64));
        for (e, &rows) in self.routed.regions.iter().enumerate().filter(|(_, r)| r.1 > 0) {
            let sub = MoeShape { rows: rows.1, ..*self.shape };
            steps.push(self.gather(rows, self.x, &x_c, d));
            steps.push(self.gather(rows, self.gate, &gate_c, ne));
            steps.push(self.gather(rows, self.d_moe_acc, &d_acc_c, d));
            expert(e, &sub, &x_c, &gate_c, &d_acc_c, &dx_c, steps)?;
            steps.push(self.scatter_add(rows, &dx_c, self.d_x, d, d, 0));
        }
        Ok(())
    }
}

/// int8 kernel indices, parallel to [`MoeIds`]. `max_abs_row`/`quant_pack` are
/// `model::int8`'s shared dynamic-activation-quantization pair (the same ones
/// every DP4A model in the engine uses), needed here because `h` (the
/// post-SiLU hidden, the down-projection's input) is expert-specific and so
/// cannot be quantized once per layer the way the shared input `x` can.
#[derive(Clone, Copy)]
pub struct MoeIds8 {
    /// `moe_linear_gated_i8.wgsl`.
    pub linear_gated_i8: usize,
    pub silu_mul: usize,
    pub scale_add: usize,
    /// `crate::int8::quant_rows_steps`'s `[max_abs_row, quant_pack]` pair.
    pub quant: [usize; 2],
}

/// One int8-quantized expert linear's weight, in `crate::int8::quantize_weight`'s
/// packed layout: `wq` is `[n, k/4]` u32, `sw` is `[n, k/32]` f32 group scale
/// (`crate::int8::GROUP`).
#[derive(Clone, Copy)]
pub struct Lin8<'a> {
    pub wq: &'a DeviceBuffer,
    pub sw: &'a DeviceBuffer,
}

/// Scratch for one expert's int8 FFN step. `gate_pre`/`up`/`h` stay fp32 (the
/// activation functions and quantization math are fp32 arithmetic, per the
/// engine-wide invariant - only storage is int8); `hq`/`sh` are `h` quantized
/// fresh each call, since `h` is a different tensor for every expert.
pub struct ExpertScratch8<'a> {
    pub gate_pre: &'a DeviceBuffer,
    pub up: &'a DeviceBuffer,
    pub h: &'a DeviceBuffer,
    pub hq: &'a DeviceBuffer,
    pub sh: &'a DeviceBuffer,
    pub expert_out: &'a DeviceBuffer,
}

/// int8 counterpart of [`expert_fwd`]. `xq`/`sx` are the shared input `x`,
/// ALREADY quantized once by the caller (via `crate::int8::quant_rows_steps`)
/// before the expert loop starts - every expert reads the same quantized
/// activation, so quantizing it 128 times would be pure waste.
#[allow(clippy::too_many_arguments)]
pub fn expert_fwd_i8(
    g: &Gpu,
    ids: &MoeIds8,
    shape: &MoeShape,
    xq: &DeviceBuffer,
    sx: &DeviceBuffer,
    gate: &DeviceBuffer,
    gate_w: Lin8,
    up_w: Lin8,
    down_w: Lin8,
    scratch: &ExpertScratch8,
    acc: &DeviceBuffer,
    e_idx: u32,
    accumulate: bool,
) -> Vec<Step> {
    let (m, d, ff, e) = (shape.rows, shape.d_model, shape.moe_ff, shape.n_experts);
    let lin = |xq: &DeviceBuffer, sx: &DeviceBuffer, w: Lin8, out: &DeviceBuffer, kg: u32, n: u32| {
        g.step(ids.linear_gated_i8, &[xq, w.wq, sx, w.sw, gate, out], &[m, kg, n, e, e_idx], m * n)
    };
    let quant_h = crate::int8::quant_rows_steps(
        g,
        crate::int8::QuantRows { kernels: ids.quant, x: scratch.h, sx: scratch.sh, xq: scratch.hq, xgs: None },
        0,
        m,
        ff,
    );
    let mut steps = vec![
        lin(xq, sx, gate_w, scratch.gate_pre, d / 4, ff),
        lin(xq, sx, up_w, scratch.up, d / 4, ff),
        g.step(ids.silu_mul, &[scratch.gate_pre, scratch.up, scratch.h], &[m * ff], m * ff),
    ];
    steps.extend(quant_h);
    steps.push(lin(scratch.hq, scratch.sh, down_w, scratch.expert_out, ff / 4, d));
    steps.push(g.step(ids.scale_add, &[gate, scratch.expert_out, acc], &[m, d, e, e_idx, accumulate as u32], m * d));
    steps
}

/// Affine K-quant (Q4_K/Q5_K) kernel indices, parallel to [`MoeIds8`]. Needs
/// one more prepass than the plain int8 tier: [`crate::int8::GROUP`]-wise
/// activation group sums (`quant_group_sum.wgsl`, M9's `xgs` seam) for BOTH
/// the shared input `x` (computed once by the caller, same as `MoeIds8`'s own
/// `xq`/`sx`) AND the expert-specific `h` (computed fresh per expert by this
/// module, the same way `hq`/`sh` already are) - every `moe_linear_gated_kq`
/// dispatch needs its OWN activation's group sums, since the correction is a
/// property of the activation being consumed, never the weight.
#[derive(Clone, Copy)]
pub struct MoeIdsKQ {
    /// `moe_linear_gated_kq.wgsl`.
    pub linear_gated_kq: usize,
    pub silu_mul: usize,
    pub scale_add: usize,
    /// `crate::int8::quant_rows_steps`'s `[max_abs_row, quant_pack]` pair.
    pub quant: [usize; 2],
    /// `quant_group_sum.wgsl` - the third step `crate::int8::quant_rows_steps`'s
    /// `xgs` seam appends.
    pub quant_group_sum: usize,
}

/// One affine K-quant expert linear's weight, in `model::ops::Weight::KQuant`'s
/// own device layout (that module's doc table): `wq` is `[n, k*CODE_BITS/32]`
/// u32 unsigned codes; `wsm`/`wd` (M14) are the packed scale/min plane -
/// `wsm` the per-group `(sc,m)` u8 pair (two groups/word), `wd` the
/// per-super-block `(d,dmin)` f16 pair. Read directly rather than through the
/// `Ops` façade - this module predates `Ops` and dispatches every kernel by
/// hand, the same precedent [`Lin8`] already set for the plain int8 tier.
#[derive(Clone, Copy)]
pub struct LinKQ<'a> {
    pub wq: &'a DeviceBuffer,
    pub wsm: &'a DeviceBuffer,
    pub wd: &'a DeviceBuffer,
}

/// Scratch for one expert's affine K-quant FFN step - [`ExpertScratch8`] plus
/// the `h` group-sum buffer the down-projection's affine correction needs
/// (`hgs`): `h` is a different tensor for every expert, so it cannot be
/// prepassed once per layer the way the shared input's `xgs` can, exactly the
/// reasoning `hq`/`sh` themselves already carry in [`ExpertScratch8`].
pub struct ExpertScratchKQ<'a> {
    pub gate_pre: &'a DeviceBuffer,
    pub up: &'a DeviceBuffer,
    pub h: &'a DeviceBuffer,
    pub hq: &'a DeviceBuffer,
    pub sh: &'a DeviceBuffer,
    pub hgs: &'a DeviceBuffer,
    pub expert_out: &'a DeviceBuffer,
}

/// Affine K-quant counterpart of [`expert_fwd_i8`]. `xq`/`sx`/`xgs` are the
/// shared input `x`, ALREADY quantized (and group-summed) once by the caller
/// via `crate::int8::quant_rows_steps`'s `xgs` seam (`model::ops::Ops::act_kq`'s
/// own recipe) - every expert reads the same prepass, so redoing it per
/// expert would be pure waste, the identical reasoning `expert_fwd_i8`
/// already established for `xq`/`sx` alone. `moe_linear_gated_kq.wgsl`'s own
/// `k` param is the RAW LOGICAL reduction length (never a packed-word count -
/// `xq` and `wq` have different word densities), so `lin` below passes `d`/
/// `ff` directly, unlike `expert_fwd_i8`'s `lin` which divides by 4.
#[allow(clippy::too_many_arguments)]
pub fn expert_fwd_kq(
    g: &Gpu,
    ids: &MoeIdsKQ,
    shape: &MoeShape,
    xq: &DeviceBuffer,
    sx: &DeviceBuffer,
    xgs: &DeviceBuffer,
    gate: &DeviceBuffer,
    gate_w: LinKQ,
    up_w: LinKQ,
    down_w: LinKQ,
    scratch: &ExpertScratchKQ,
    acc: &DeviceBuffer,
    e_idx: u32,
    accumulate: bool,
) -> Vec<Step> {
    let (m, d, ff, e) = (shape.rows, shape.d_model, shape.moe_ff, shape.n_experts);
    let lin = |xq: &DeviceBuffer, sx: &DeviceBuffer, xgs: &DeviceBuffer, w: LinKQ, out: &DeviceBuffer, k: u32, n: u32| {
        g.step(ids.linear_gated_kq, &[xq, w.wq, sx, w.wsm, w.wd, xgs, gate, out], &[m, k, n, e, e_idx], m * n)
    };
    let quant_h = crate::int8::quant_rows_steps(
        g,
        crate::int8::QuantRows {
            kernels: ids.quant,
            x: scratch.h,
            sx: scratch.sh,
            xq: scratch.hq,
            xgs: Some((ids.quant_group_sum, scratch.hgs)),
        },
        0,
        m,
        ff,
    );
    let mut steps = vec![
        lin(xq, sx, xgs, gate_w, scratch.gate_pre, d, ff),
        lin(xq, sx, xgs, up_w, scratch.up, d, ff),
        g.step(ids.silu_mul, &[scratch.gate_pre, scratch.up, scratch.h], &[m * ff], m * ff),
    ];
    steps.extend(quant_h);
    steps.push(lin(scratch.hq, scratch.sh, scratch.hgs, down_w, scratch.expert_out, ff, d));
    steps.push(g.step(ids.scale_add, &[gate, scratch.expert_out, acc], &[m, d, e, e_idx, accumulate as u32], m * d));
    steps
}

/// Kernel indices for [`shared_expert_fwd`] -- an always-active (non-gated)
/// dense SwiGLU, so it dispatches the plain `matmul.wgsl` rather than
/// [`MoeIds::linear_gated`]'s row-skipping variant.
#[derive(Clone, Copy)]
pub struct SharedExpertIds {
    pub matmul: usize,
    pub silu_mul: usize,
    /// `sigmoid.wgsl`.
    pub sigmoid: usize,
    /// `scale_row.wgsl` (`y[i] = s[i / m] * x[i]`).
    pub scale_row: usize,
    pub add2: usize,
}

/// Scratch for [`shared_expert_fwd`]'s dense SwiGLU + sigmoid gate, sized
/// once by the caller. `shared_ff` (the shared expert's own intermediate
/// width) is generally different from the routed experts' `moe_ff` -- e.g.
/// Qwen3-Omni's Talker: 768 vs 384 -- so these buffers are NOT the same size
/// as [`ExpertScratch`]'s and must not be reused across the two.
pub struct SharedExpertScratch<'a> {
    pub gate_pre: &'a DeviceBuffer,    // [rows, shared_ff]
    pub up: &'a DeviceBuffer,          // [rows, shared_ff]
    pub h: &'a DeviceBuffer,           // [rows, shared_ff]
    pub mlp_out: &'a DeviceBuffer,     // [rows, d_model]
    pub gate_logits: &'a DeviceBuffer, // [rows, 1]
    pub gate_scalar: &'a DeviceBuffer, // [rows, 1]
    pub scaled: &'a DeviceBuffer,      // [rows, d_model]
}

/// An MoE block's "always-active" shared expert: a dense SwiGLU MLP (own
/// gate/up/down weights, own intermediate width `shared_ff`) applied to
/// EVERY row (no top-k gating), added to `acc` (the routed [`expert_fwd`]
/// loop's output) into a fresh `out` buffer -- never in place on `acc`,
/// matching `add2.wgsl`'s own out-of-place convention.
///
/// `shared_gate_w` selects which of two real architectures this is:
/// - `Some(w)`: scaled per-row by `sigmoid(x @ w^T)` first. Matches HF
///   `Qwen3OmniMoeTalkerTextSparseMoeBlock.forward`'s `expert_output +
///   sigmoid(shared_expert_gate(x)) * shared_expert(x)` exactly (the routed
///   and shared paths read the SAME `x`, not the shared path reading the
///   routed output) -- Qwen3-Omni's Talker.
/// - `None`: added UNWEIGHTED, no gate at all. Matches `crates/glmdsa`'s shared
///   expert (`model.rs:794`, GLM-5.2/DeepSeek-V3's architecture) exactly --
///   a distinct real design, not a degenerate case of the gated one.
///
/// Its adjoint is [`shared_expert_bwd`], which covers BOTH arms.
#[allow(clippy::too_many_arguments)]
pub fn shared_expert_fwd(
    g: &Gpu,
    ids: &SharedExpertIds,
    rows: u32,
    d_model: u32,
    shared_ff: u32,
    x: &DeviceBuffer,
    gate_w: &DeviceBuffer,
    up_w: &DeviceBuffer,
    down_w: &DeviceBuffer,
    shared_gate_w: Option<&DeviceBuffer>,
    scratch: &SharedExpertScratch,
    acc: &DeviceBuffer,
    out: &DeviceBuffer,
) -> Vec<Step> {
    shared_expert_fwd_tiered(g, ids, None, rows, d_model, shared_ff, x, gate_w, up_w, down_w, shared_gate_w, scratch, acc, out)
}

/// [`shared_expert_fwd`] with a skinny-M tier for its dense projections:
/// `matmul_gemv.wgsl` (one WORKGROUP per output column) instead of
/// `matmul.wgsl` (one THREAD per output element) exactly when
/// [`crate::block::gemv_tier`] says this device and this row count want it.
///
/// `None` is [`shared_expert_fwd`] unchanged. Same rationale, and the same
/// numerical obligation, as [`expert_fwd_tiered`]: the GEMV reassociates the K
/// sum across 64 lanes, so a caller adopting it owes a gate rather than
/// getting it invisibly.
///
/// The optional sigmoid-gate projection is `n = 1`, where the GEMV's one
/// workgroup per column is one workgroup total - correct, and neither better
/// nor worse than the single thread it replaces; it goes through the same
/// selection so the arm has no second rule.
#[allow(clippy::too_many_arguments)]
pub fn shared_expert_fwd_tiered(
    g: &Gpu,
    ids: &SharedExpertIds,
    matmul_gemv: Option<usize>,
    rows: u32,
    d_model: u32,
    shared_ff: u32,
    x: &DeviceBuffer,
    gate_w: &DeviceBuffer,
    up_w: &DeviceBuffer,
    down_w: &DeviceBuffer,
    shared_gate_w: Option<&DeviceBuffer>,
    scratch: &SharedExpertScratch,
    acc: &DeviceBuffer,
    out: &DeviceBuffer,
) -> Vec<Step> {
    shared_expert_fwd_impl(g, ids, None, matmul_gemv, rows, d_model, shared_ff, x, gate_w, up_w, down_w, shared_gate_w, scratch, acc, out, None)
}

/// [`shared_expert_fwd_tiered`] under a declared activation ([`crate::glu::GatedAct`]) in place of SwiGLU, e.g.
/// DeepSeek-V4's clamped SwiGLU: the same dense projections, then `glu_act` over `gate_pre`/`up`. The shared expert
/// keeps two separate projections, so `spec.layout` must be [`crate::glu::GluLayout::Separate`]. Its adjoint is
/// [`shared_expert_bwd_glu`]. `down_quant` fake-quantizes the down projection's input (through `scratch.gate_pre`,
/// free once activated), as DeepSeek-V4's fp8 GEMM does; it needs `crate::act_quant::KERNELS` registered.
#[allow(clippy::too_many_arguments)]
pub fn shared_expert_fwd_glu(
    g: &Gpu,
    ids: &SharedExpertIds,
    glu: &GluIds,
    spec: &GluSpec,
    matmul_gemv: Option<usize>,
    rows: u32,
    d_model: u32,
    shared_ff: u32,
    x: &DeviceBuffer,
    gate_w: &DeviceBuffer,
    up_w: &DeviceBuffer,
    down_w: &DeviceBuffer,
    shared_gate_w: Option<&DeviceBuffer>,
    scratch: &SharedExpertScratch,
    acc: &DeviceBuffer,
    out: &DeviceBuffer,
    down_quant: Option<crate::act_quant::FakeQuant>,
) -> Vec<Step> {
    assert!(!spec.is_fused(), "shared_expert_fwd_glu: the shared expert has separate gate and up projections (GluLayout::Separate)");
    shared_expert_fwd_impl(g, ids, Some((glu, spec)), matmul_gemv, rows, d_model, shared_ff, x, gate_w, up_w, down_w, shared_gate_w, scratch, acc, out, down_quant)
}

#[allow(clippy::too_many_arguments)]
fn shared_expert_fwd_impl(
    g: &Gpu,
    ids: &SharedExpertIds,
    act: Option<(&GluIds, &GluSpec)>,
    matmul_gemv: Option<usize>,
    rows: u32,
    d_model: u32,
    shared_ff: u32,
    x: &DeviceBuffer,
    gate_w: &DeviceBuffer,
    up_w: &DeviceBuffer,
    down_w: &DeviceBuffer,
    shared_gate_w: Option<&DeviceBuffer>,
    scratch: &SharedExpertScratch,
    acc: &DeviceBuffer,
    out: &DeviceBuffer,
    down_quant: Option<crate::act_quant::FakeQuant>,
) -> Vec<Step> {
    let mm = |xin: &DeviceBuffer, w: &DeviceBuffer, o: &DeviceBuffer, k: u32, n: u32| {
        let (kid, threads) = match matmul_gemv.zip(crate::block::gemv_tier(g, rows, n)) {
            Some((kid, threads)) => (kid, threads),
            None => (ids.matmul, gpu_core::Dispatch::Threads(rows * n)),
        };
        g.dispatch(kid, &[xin, w, o], &[rows, k, n], threads)
    };
    let mut product = |proj: GluProj, xin: &DeviceBuffer, o: &DeviceBuffer, k: u32, n: u32| {
        let w = match proj {
            GluProj::Gate | GluProj::GateUp => gate_w,
            GluProj::Up => up_w,
            GluProj::Down => down_w,
        };
        vec![mm(xin, w, o, k, n)]
    };
    let shared_gate = shared_gate_w.map(|w| mm(x, w, scratch.gate_logits, d_model, 1));
    shared_expert_steps(g, ids, act, rows, d_model, shared_ff, x, shared_gate, scratch, acc, out, down_quant, &mut product)
}

/// [`shared_expert_fwd`] with its three projections made by `product(proj, x, out, k, n)` (`out [rows, n] = x
/// [rows, k] @ W_proj^T`, `proj` one of `Gate`, `Up`, `Down`) and the sigmoid gate's logit projection already
/// recorded by the caller as `shared_gate` (into `scratch.gate_logits`), so a caller holding the shared expert's
/// weights in a stored format runs them through the product that reads that format.
#[allow(clippy::too_many_arguments)]
pub fn shared_expert_fwd_by(
    g: &Gpu,
    ids: &SharedExpertIds,
    rows: u32,
    d_model: u32,
    shared_ff: u32,
    x: &DeviceBuffer,
    shared_gate: Step,
    scratch: &SharedExpertScratch,
    acc: &DeviceBuffer,
    out: &DeviceBuffer,
    product: &mut crate::glu::GluProduct<'_>,
) -> Vec<Step> {
    shared_expert_steps(g, ids, None, rows, d_model, shared_ff, x, Some(shared_gate), scratch, acc, out, None, product)
}

/// [`shared_expert_fwd_glu`] (no sigmoid gate) with its three projections made by `product(proj, x, out, k, n)` (`out
/// [rows, n] = x [rows, k] @ W_proj^T`, `proj` one of `Gate`, `Up`, `Down`), so a caller holding the shared expert's
/// weights in a stored format runs them through the product that reads that format.
#[allow(clippy::too_many_arguments)]
pub fn shared_expert_fwd_glu_by(
    g: &Gpu,
    ids: &SharedExpertIds,
    glu: &GluIds,
    spec: &GluSpec,
    rows: u32,
    d_model: u32,
    shared_ff: u32,
    x: &DeviceBuffer,
    scratch: &SharedExpertScratch,
    acc: &DeviceBuffer,
    out: &DeviceBuffer,
    down_quant: Option<crate::act_quant::FakeQuant>,
    product: &mut crate::glu::GluProduct<'_>,
) -> Vec<Step> {
    assert!(!spec.is_fused(), "shared_expert_fwd_glu_by: the shared expert has separate gate and up projections (GluLayout::Separate)");
    shared_expert_steps(g, ids, Some((glu, spec)), rows, d_model, shared_ff, x, None, scratch, acc, out, down_quant, product)
}

/// The shared expert's steps with its projections from `product`; `shared_gate` is the sigmoid gate's logit projection
/// (into `scratch.gate_logits`), when the expert has one.
#[allow(clippy::too_many_arguments)]
fn shared_expert_steps(
    g: &Gpu,
    ids: &SharedExpertIds,
    act: Option<(&GluIds, &GluSpec)>,
    rows: u32,
    d_model: u32,
    shared_ff: u32,
    x: &DeviceBuffer,
    shared_gate: Option<Step>,
    scratch: &SharedExpertScratch,
    acc: &DeviceBuffer,
    out: &DeviceBuffer,
    down_quant: Option<crate::act_quant::FakeQuant>,
    product: &mut crate::glu::GluProduct<'_>,
) -> Vec<Step> {
    let mut steps = product(GluProj::Gate, x, scratch.gate_pre, d_model, shared_ff);
    steps.extend(product(GluProj::Up, x, scratch.up, d_model, shared_ff));
    steps.push(match act {
        None => g.step(ids.silu_mul, &[scratch.gate_pre, scratch.up, scratch.h], &[rows * shared_ff], rows * shared_ff),
        Some((glu, spec)) => glu_act_step(g, glu, spec, rows, shared_ff, scratch.gate_pre, Some(scratch.up), scratch.h),
    });
    let down_in = match down_quant {
        Some(fq) => {
            steps.push(crate::act_quant::fake_quant_step(g, fq, scratch.h, scratch.gate_pre, rows, shared_ff).expect("down_quant: act_quant::KERNELS registered"));
            scratch.gate_pre
        }
        None => scratch.h,
    };
    steps.extend(product(GluProj::Down, down_in, scratch.mlp_out, shared_ff, d_model));
    match shared_gate {
        Some(gate_step) => {
            steps.push(gate_step);
            steps.push(g.step(ids.sigmoid, &[scratch.gate_logits, scratch.gate_scalar], &[rows], rows));
            steps.push(g.step(ids.scale_row, &[scratch.mlp_out, scratch.gate_scalar, scratch.scaled], &[rows * d_model, d_model], rows * d_model));
            steps.push(g.step(ids.add2, &[acc, scratch.scaled, out], &[rows * d_model], rows * d_model));
        }
        None => {
            steps.push(g.step(ids.add2, &[acc, scratch.mlp_out, out], &[rows * d_model], rows * d_model));
        }
    }
    steps
}

/// Kernel indices [`shared_expert_bwd`] dispatches, resolved by the calling
/// model against its own registered pipeline list. The last three are needed
/// ONLY by the sigmoid-gated (`Some`) arm; the unweighted arm never reads them
/// and may leave them at any value.
#[derive(Clone, Copy)]
pub struct SharedExpertBwdIds {
    /// `matmul_dx.wgsl` (`{d_out, w, dx}` / `{m, k, n, acc}`).
    pub linear_dx: usize,
    /// `matmul_dw.wgsl` (`{d_out, x, dw}` / `{m, k, n}`).
    pub linear_dw: usize,
    pub silu_da: usize,
    pub silu_db: usize,
    /// `scale_row.wgsl` - its OWN backward w.r.t. `x` (`dx = scale_row(dy, s)`;
    /// see that kernel's header). Gated arm only.
    pub scale_row: usize,
    /// `row_dot.wgsl` - the row-scale factor's gradient
    /// `ds[row] = sum_d dy[row,d]*x[row,d]`. Gated arm only.
    pub row_dot: usize,
    /// `sigmoid_bwd.wgsl`. Gated arm only.
    pub sigmoid_bwd: usize,
}

/// The forward activations [`shared_expert_bwd`] reads back.
///
/// A SUBSET of [`SharedExpertScratch`], not a copy of it: the backward never
/// reads the forward's `scaled` buffer, and the three gated-arm tensors are
/// `Option` because the unweighted arm's forward never produces them (
/// `crates/glmdsa` allocates no sigmoid-gate buffers at all). Build it from a
/// forward scratch with [`SharedExpertScratch::acts`], or by hand.
#[derive(Clone, Copy)]
pub struct SharedExpertActs<'a> {
    pub gate_pre: &'a DeviceBuffer, // [rows, shared_ff]
    pub up: &'a DeviceBuffer,       // [rows, shared_ff]
    pub h: &'a DeviceBuffer,        // [rows, shared_ff]
    /// The SwiGLU's output BEFORE the sigmoid scale. Gated arm only.
    pub mlp_out: Option<&'a DeviceBuffer>, // [rows, d_model]
    pub gate_logits: Option<&'a DeviceBuffer>, // [rows]
    pub gate_scalar: Option<&'a DeviceBuffer>, // [rows]
}

impl<'a> SharedExpertScratch<'a> {
    /// The subset of this forward scratch [`shared_expert_bwd`] reads. Always
    /// fills the gated arm's three `Option`s - a caller that ran the forward
    /// through this struct ran the gate projection into these buffers, so they
    /// are valid whenever the forward was called with `Some(shared_gate_w)`
    /// and simply unread otherwise.
    pub fn acts(&self) -> SharedExpertActs<'a> {
        SharedExpertActs {
            gate_pre: self.gate_pre,
            up: self.up,
            h: self.h,
            mlp_out: Some(self.mlp_out),
            gate_logits: Some(self.gate_logits),
            gate_scalar: Some(self.gate_scalar),
        }
    }
}

/// The shared expert's weight gradients - `None` skips that weight's dW
/// entirely (a frozen weight under a LoRA build, or a caller that only wants
/// dX). Same contract as [`ExpertGrads`], plus the sigmoid-gate projection.
#[derive(Clone, Copy, Default)]
pub struct SharedExpertGrads<'a> {
    pub gate_w: Option<&'a DeviceBuffer>,
    pub up_w: Option<&'a DeviceBuffer>,
    pub down_w: Option<&'a DeviceBuffer>,
    /// The `d_model -> 1` sigmoid-gate projection's dW. Gated arm only.
    pub shared_gate_w: Option<&'a DeviceBuffer>,
}

/// Scratch for [`shared_expert_bwd`], sized once by the caller. The last three
/// are required by the gated (`Some`) arm and unused by the unweighted one,
/// where `d_out` IS the gradient w.r.t. the SwiGLU's output.
pub struct SharedExpertBwdScratch<'a> {
    pub d_h: &'a DeviceBuffer,          // [rows, shared_ff]
    pub d_gate_pre: &'a DeviceBuffer,   // [rows, shared_ff]
    pub d_up: &'a DeviceBuffer,         // [rows, shared_ff]
    pub d_mlp_out: Option<&'a DeviceBuffer>,    // [rows, d_model]
    pub d_gate_scalar: Option<&'a DeviceBuffer>, // [rows]
    pub d_gate_logits: Option<&'a DeviceBuffer>, // [rows]
}

/// Adjoint of [`shared_expert_fwd`], for BOTH of its arms.
///
/// `d_out` is the gradient w.r.t. that function's `out`. Because the forward's
/// last step is `out = acc + (gated) mlp_out`, `d_out` is ALSO the gradient
/// w.r.t. `acc` unchanged - the routed experts' own backward consumes the same
/// buffer, and no kernel is needed to split it. That is why this function takes
/// no `d_acc` output.
///
/// `shared_gate_w` selects the arm, exactly as in the forward:
/// - `None` - unweighted. This is the composition `crates/glmdsa` hand-wrote
///   inline (`Mlp::Moe`'s shared-expert block) and now calls; the step sequence
///   below IS that code, moved, not re-derived.
/// - `Some(w)` - per-row `sigmoid(x @ wᵀ)` gate. `scale_row` is its own
///   backward w.r.t. `x`, `row_dot` gives the row-scale factor's gradient, and
///   `sigmoid_bwd` closes it. `crates/qwen35moe`'s `moe_sublayer_bwd` derived
///   this arm first; it is reproduced here so both real architectures have one
///   home.
///
/// `accumulate` governs only the FIRST touch to `d_x` (whichever step that is
/// in the selected arm), mirroring [`expert_bwd`]'s own semantics: `false` when
/// nothing has written `d_x` yet, `true` when the routed-MoE backward already
/// established its base value. Every later `d_x` write in this call accumulates.
///
/// ORDERING: this must run AFTER the routed [`moe_layer_bwd`] when both share
/// `d_x`, since that phase owns `d_x`'s first write in every current caller.
#[allow(clippy::too_many_arguments)]
pub fn shared_expert_bwd(
    g: &Gpu,
    ids: &SharedExpertBwdIds,
    rows: u32,
    d_model: u32,
    shared_ff: u32,
    x: &DeviceBuffer,
    gate_w: &DeviceBuffer,
    up_w: &DeviceBuffer,
    down_w: &DeviceBuffer,
    shared_gate_w: Option<&DeviceBuffer>,
    gr: &SharedExpertGrads,
    saved: &SharedExpertActs,
    sb: &SharedExpertBwdScratch,
    d_out: &DeviceBuffer,
    d_x: &DeviceBuffer,
    accumulate: bool,
) -> Vec<Step> {
    shared_expert_bwd_impl(g, ids, None, rows, d_model, shared_ff, x, gate_w, up_w, down_w, shared_gate_w, gr, saved, sb, d_out, d_x, accumulate)
}

/// Adjoint of [`shared_expert_fwd_glu`]: [`shared_expert_bwd`] with the declared activation's backward
/// (`glu_act_bwd`) in place of SwiGLU's, for both arms. `ids.silu_da`/`silu_db` are not read.
#[allow(clippy::too_many_arguments)]
pub fn shared_expert_bwd_glu(
    g: &Gpu,
    ids: &SharedExpertBwdIds,
    glu: &GluIds,
    spec: &GluSpec,
    rows: u32,
    d_model: u32,
    shared_ff: u32,
    x: &DeviceBuffer,
    gate_w: &DeviceBuffer,
    up_w: &DeviceBuffer,
    down_w: &DeviceBuffer,
    shared_gate_w: Option<&DeviceBuffer>,
    gr: &SharedExpertGrads,
    saved: &SharedExpertActs,
    sb: &SharedExpertBwdScratch,
    d_out: &DeviceBuffer,
    d_x: &DeviceBuffer,
    accumulate: bool,
) -> Vec<Step> {
    assert!(!spec.is_fused(), "shared_expert_bwd_glu: the shared expert has separate gate and up projections (GluLayout::Separate)");
    shared_expert_bwd_impl(g, ids, Some((glu, spec)), rows, d_model, shared_ff, x, gate_w, up_w, down_w, shared_gate_w, gr, saved, sb, d_out, d_x, accumulate)
}

/// The input gradient of [`shared_expert_fwd_glu_by`] over frozen weights: [`shared_expert_bwd_glu`] (no sigmoid gate,
/// no weight gradients) with each projection's input gradient made by `dx(proj, dy, dx, k, n, accumulate)` (`dx [rows,
/// k] (+)= dy [rows, n] @ W_proj`), so a caller holding the weights in a stored format runs them through the product
/// that reads that format. `d_x` is written, or added to with `accumulate`.
#[allow(clippy::too_many_arguments)]
pub fn shared_expert_bwd_glu_by(
    g: &Gpu,
    glu: &GluIds,
    spec: &GluSpec,
    rows: u32,
    d_model: u32,
    shared_ff: u32,
    saved: &SharedExpertActs,
    sb: &SharedExpertBwdScratch,
    d_out: &DeviceBuffer,
    d_x: &DeviceBuffer,
    accumulate: bool,
    dx: &mut crate::glu::GluDx<'_>,
) -> Vec<Step> {
    assert!(!spec.is_fused(), "shared_expert_bwd_glu_by: the shared expert has separate gate and up projections (GluLayout::Separate)");
    let (m, d, ff) = (rows, d_model, shared_ff);
    let mut steps = dx(GluProj::Down, d_out, sb.d_h, ff, d, false);
    steps.push(glu_act_bwd_step(g, glu, spec, m, ff, saved.gate_pre, Some(saved.up), sb.d_h, sb.d_gate_pre, sb.d_up));
    steps.extend(dx(GluProj::Up, sb.d_up, d_x, d, ff, accumulate));
    steps.extend(dx(GluProj::Gate, sb.d_gate_pre, d_x, d, ff, true));
    steps
}

#[allow(clippy::too_many_arguments)]
fn shared_expert_bwd_impl(
    g: &Gpu,
    ids: &SharedExpertBwdIds,
    act: Option<(&GluIds, &GluSpec)>,
    rows: u32,
    d_model: u32,
    shared_ff: u32,
    x: &DeviceBuffer,
    gate_w: &DeviceBuffer,
    up_w: &DeviceBuffer,
    down_w: &DeviceBuffer,
    shared_gate_w: Option<&DeviceBuffer>,
    gr: &SharedExpertGrads,
    saved: &SharedExpertActs,
    sb: &SharedExpertBwdScratch,
    d_out: &DeviceBuffer,
    d_x: &DeviceBuffer,
    accumulate: bool,
) -> Vec<Step> {
    let (m, d, ff) = (rows, d_model, shared_ff);

    let mut steps: Vec<Step> = Vec::new();
    // Backward of `y = x·Wᵀ`: weight grad (when trainable) then input grad -
    // the exact pair `crates/glmdsa`'s `mm_bwd` emits, in that order.
    let mm_bwd = |steps: &mut Vec<Step>, d_y: &DeviceBuffer, xin: &DeviceBuffer, w: &DeviceBuffer, dw: Option<&DeviceBuffer>, dx: &DeviceBuffer, k: u32, n: u32, acc: u32| {
        if let Some(dw) = dw {
            steps.push(g.step(ids.linear_dw, &[d_y, xin, dw], &[m, k, n], n * k));
        }
        steps.push(g.step(ids.linear_dx, &[d_y, w, dx], &[m, k, n, acc], m * k));
    };

    // Which gradient the SwiGLU's down-projection sees, and whether `d_x`'s
    // first touch has already happened by the time the SwiGLU runs.
    let (d_mlp_out, first_touch) = match shared_gate_w {
        None => (d_out, accumulate as u32),
        Some(sgw) => {
            let d_mlp_out = sb.d_mlp_out.expect("shared_expert_bwd: the gated arm needs SharedExpertBwdScratch::d_mlp_out");
            let d_gate_scalar = sb.d_gate_scalar.expect("shared_expert_bwd: the gated arm needs SharedExpertBwdScratch::d_gate_scalar");
            let d_gate_logits = sb.d_gate_logits.expect("shared_expert_bwd: the gated arm needs SharedExpertBwdScratch::d_gate_logits");
            // scaled = mlp_out * gate_scalar : d_mlp_out = d_out * gate_scalar
            // (scale_row is its own backward w.r.t. `x`), and the row-scale
            // factor's own gradient is the row dot with the forward's mlp_out.
            let gate_scalar = saved.gate_scalar.expect("shared_expert_bwd: the gated arm needs SharedExpertActs::gate_scalar");
            let saved_mlp_out = saved.mlp_out.expect("shared_expert_bwd: the gated arm needs SharedExpertActs::mlp_out");
            let gate_logits = saved.gate_logits.expect("shared_expert_bwd: the gated arm needs SharedExpertActs::gate_logits");
            steps.push(g.step(ids.scale_row, &[d_out, gate_scalar, d_mlp_out], &[m * d, d], m * d));
            steps.push(g.step(ids.row_dot, &[d_out, saved_mlp_out, d_gate_scalar], &[m, d, 0, 0, gpu_core::f(1.0)], m));
            steps.push(g.step(ids.sigmoid_bwd, &[gate_logits, d_gate_scalar, d_gate_logits], &[m], m));
            // gate projection (d_model -> 1) -- the gated arm's FIRST d_x touch.
            mm_bwd(&mut steps, d_gate_logits, x, sgw, gr.shared_gate_w, d_x, d, 1, accumulate as u32);
            (d_mlp_out as &DeviceBuffer, 1u32)
        }
    };

    // down projection: dW + dX -> d_h (fresh per call, acc=0)
    mm_bwd(&mut steps, d_mlp_out, saved.h, down_w, gr.down_w, sb.d_h, ff, d, 0);
    // SwiGLU backward: d_h -> d_gate_pre, d_up
    match act {
        None => {
            steps.push(g.step(ids.silu_da, &[saved.gate_pre, saved.up, sb.d_h, sb.d_gate_pre], &[m * ff], m * ff));
            steps.push(g.step(ids.silu_db, &[saved.gate_pre, sb.d_h, sb.d_up], &[m * ff], m * ff));
        }
        Some((glu, spec)) => steps.push(glu_act_bwd_step(g, glu, spec, m, ff, saved.gate_pre, Some(saved.up), sb.d_h, sb.d_gate_pre, sb.d_up)),
    }
    // up then gate projection, both into d_x
    mm_bwd(&mut steps, sb.d_up, x, up_w, gr.up_w, d_x, d, ff, first_touch);
    // always on top of the up projection's write above, within this one call
    mm_bwd(&mut steps, sb.d_gate_pre, x, gate_w, gr.gate_w, d_x, d, ff, 1);
    steps
}

/// Kernel indices [`shared_expert_fwd_i8`] dispatches. The gate/up/down
/// SwiGLU linears go through `matmul_i8_dyn` (`crate::int8`'s group-wise
/// weight scale + per-token dynamic activation scale - the SAME kernel
/// `qwen3::q8::Q8::mm8` uses), NOT [`expert_fwd_i8`]'s GATED
/// `moe_linear_gated_i8`: the shared expert applies to every row
/// unconditionally, so it has no per-row route/skip to express through a
/// gate array - using the gated kernel here would be dispatching the wrong
/// shape, not just a slower one. The tiny sigmoid-gate projection
/// (`d_model -> 1`) stays fp32 via the plain `matmul`, matching
/// [`expert_fwd_i8`]'s own "not worth quantizing a rank-1 output" scope.
#[derive(Clone, Copy)]
pub struct SharedExpertIds8 {
    pub matmul_i8: usize,
    pub matmul: usize,
    pub silu_mul: usize,
    pub sigmoid: usize,
    pub scale_row: usize,
    pub add2: usize,
    /// `crate::int8::quant_rows_steps`'s `[max_abs_row, quant_pack]` pair -
    /// used to quantize the intermediate `h` (the shared expert's OWN
    /// SwiGLU output, a different width than any routed expert's, so it
    /// cannot reuse `MoeIds8::quant`'s call site, only its kernel ids).
    pub quant: [usize; 2],
}

/// Scratch for [`shared_expert_fwd_i8`]. `hq`/`sh` are `h` quantized fresh
/// (the shared expert's own intermediate, `shared_ff` wide - not the same
/// buffer any routed expert's `ExpertScratch8::hq` uses).
pub struct SharedExpertScratch8<'a> {
    pub gate_pre: &'a DeviceBuffer,
    pub up: &'a DeviceBuffer,
    pub h: &'a DeviceBuffer,
    pub hq: &'a DeviceBuffer,
    pub sh: &'a DeviceBuffer,
    pub mlp_out: &'a DeviceBuffer,
    pub gate_logits: &'a DeviceBuffer,
    pub gate_scalar: &'a DeviceBuffer,
    pub scaled: &'a DeviceBuffer,
}

/// int8 counterpart of [`shared_expert_fwd`]. `xq`/`sx` are the SAME
/// quantized input the routed [`expert_fwd_i8`] loop already produced once
/// (the shared expert reads the identical `x` every routed expert does) -
/// reused here, not requantized. `x_fp32` is that same activation's
/// original fp32 form, needed only for the (unquantized) sigmoid-gate
/// projection when `shared_gate_w` is `Some`. Same two real architectures
/// as [`shared_expert_fwd`] (`Some`/`None` gate) - see that function's doc.
#[allow(clippy::too_many_arguments)]
pub fn shared_expert_fwd_i8(
    g: &Gpu,
    ids: &SharedExpertIds8,
    rows: u32,
    d_model: u32,
    shared_ff: u32,
    xq: &DeviceBuffer,
    sx: &DeviceBuffer,
    x_fp32: &DeviceBuffer,
    gate_w: Lin8,
    up_w: Lin8,
    down_w: Lin8,
    shared_gate_w: Option<&DeviceBuffer>,
    scratch: &SharedExpertScratch8,
    acc: &DeviceBuffer,
    out: &DeviceBuffer,
) -> Vec<Step> {
    let mm8 = |xq: &DeviceBuffer, sx: &DeviceBuffer, w: Lin8, out: &DeviceBuffer, kg: u32, n: u32| {
        g.dispatch(ids.matmul_i8, &[xq, w.wq, sx, w.sw, out], &[rows, kg, n], gpu_core::Dispatch::Workgroups(rows.div_ceil(128) * n.div_ceil(128)))
    };
    let mut steps = vec![
        mm8(xq, sx, gate_w, scratch.gate_pre, d_model / 4, shared_ff),
        mm8(xq, sx, up_w, scratch.up, d_model / 4, shared_ff),
        g.step(ids.silu_mul, &[scratch.gate_pre, scratch.up, scratch.h], &[rows * shared_ff], rows * shared_ff),
    ];
    steps.extend(crate::int8::quant_rows_steps(g, crate::int8::QuantRows { kernels: ids.quant, x: scratch.h, sx: scratch.sh, xq: scratch.hq, xgs: None }, 0, rows, shared_ff));
    steps.push(mm8(scratch.hq, scratch.sh, down_w, scratch.mlp_out, shared_ff / 4, d_model));
    match shared_gate_w {
        Some(shared_gate_w) => {
            steps.push(g.step(ids.matmul, &[x_fp32, shared_gate_w, scratch.gate_logits], &[rows, d_model, 1], rows));
            steps.push(g.step(ids.sigmoid, &[scratch.gate_logits, scratch.gate_scalar], &[rows], rows));
            steps.push(g.step(ids.scale_row, &[scratch.mlp_out, scratch.gate_scalar, scratch.scaled], &[rows * d_model, d_model], rows * d_model));
            steps.push(g.step(ids.add2, &[acc, scratch.scaled, out], &[rows * d_model], rows * d_model));
        }
        None => {
            steps.push(g.step(ids.add2, &[acc, scratch.mlp_out, out], &[rows * d_model], rows * d_model));
        }
    }
    steps
}

// ---- row-compacted sparse expert forward (tiled, not naive) ---------------
//
// `expert_fwd` above removes the redundant FLOPs of evaluating every expert
// densely, but stays naive-tier (one thread per output element, no tiling) --
// measured several times SLOWER than GLM's existing dense TILED path at
// GLM-5.2's real shape (`crates/glmdsa/examples/moe_migration_bench.rs`), because
// the naive kernel's per-FLOP inefficiency at ~64 rows/expert swamps the
// FLOP-count win sparsity promises. This
// section is the real fix: gather each expert's routed rows into a dense
// sub-batch, run the SAME
// `model::block::pick_gemm`-selected tiled GEMM the dense path already uses
// (unchanged, no new GEMM kernel), scatter the scaled result back.
//
// FIXED (was "audit F9, deliberate remainder"): [`expert_fwd_compact`] below
// does one host scan over `host_gate`, one index upload, and one `submit`
// PER EXPERT - at GLM-5.2 scale (~128 experts x ~48 MoE layers) that is
// ~6100 submits and small uploads per forward. Every per-expert count is
// knowable host-side from ONE pass over `host_gate`, and dispatch ordering
// within a submit already guarantees the shared scratch is safe to reuse
// across experts in a single batched submission, so [`expert_fwd_compact_layer`]
// below buckets rows for ALL experts in one pass, uploads one combined index
// list, and returns one `Vec<Step>` for the caller's existing per-layer
// submit to carry - no new kernel, no per-expert host round trip.
//
// This module's own comment previously named the call-site migration target
// as "crates/glm, crates/omni" - neither directory exists in this tree
// (checked, not assumed): the one real caller of [`expert_fwd_compact`] is
// `crates/glmdsa::model::Glm::forward_compact`, migrated onto
// [`expert_fwd_compact_layer`] in the same change that added it.
// [`expert_fwd_compact`] itself stays - `crates/model/tests/it/moe_compact_parity.rs`
// still exercises it directly as the simpler, still-correct per-expert
// primitive the layer version is built from.

/// Kernel indices [`expert_fwd_compact`] dispatches, resolved by the calling
/// model against its own registered pipeline list.
#[derive(Clone, Copy)]
pub struct CompactExpertFwdIds {
    /// `embed.wgsl`, reused unchanged as a generic row-gather-by-index
    /// kernel: `x_compact[i, :] = x[idx[i], :]` is exactly
    /// `emb_row[t, :] = emb[token[t], :]` with `idx` standing in for
    /// `token`.
    pub gather: usize,
    /// The naive reference GEMM (`matmul.wgsl`'s `{x,w,out}`/`{m,k,n}`
    /// contract) -- `model::block::pick_gemm` falls back to this for a
    /// compacted batch too small to fill a tile (a lightly-routed expert).
    pub gemm_naive: usize,
    /// The tiled GEMM (`matmul_reg3.wgsl`, SAME contract as `gemm_naive`) --
    /// `pick_gemm` selects this once the compacted row count clears its
    /// tiling threshold.
    pub gemm_tiled: usize,
    pub silu_mul: usize,
    /// `moe_scatter_scaled_add.wgsl`.
    pub scatter: usize,
}

/// Per-expert scratch for [`expert_fwd_compact`]/[`expert_fwd_compact_layer`],
/// sized ONCE by the caller for `capacity` rows and reused across every
/// expert in a layer (fully overwritten each call - the tail past this
/// call's `count` is simply unused, never read, so leftover data from a
/// larger previous expert is harmless). Pass `shape.rows` for the
/// unconditionally-safe `capacity` bound: every row could in principle route
/// to one expert.
///
/// `idx` alone is sized larger than `capacity`: [`expert_fwd_compact_layer`]
/// holds every expert's routed-row list in it SIMULTANEOUSLY (one shared
/// buffer, per-expert offset regions, one upload for the whole layer), so it
/// needs room for `shape.rows * shape.top_k` entries (the exact total across
/// all experts - every row selects exactly `top_k` of them) PLUS up to 63
/// wasted words per expert region (`model::block::pad64`'s padding: each
/// region's `step_sliced` offset must satisfy wgpu's
/// `min_storage_buffer_offset_alignment`, 256B = 64 words on the near-
/// universal case - a real validation failure caught by
/// `logits_all_compact_matches_logits_all`, not a theoretical concern), not
/// just one expert's worst case.
pub struct CompactExpertScratch {
    capacity: u32,
    idx: DeviceBuffer,
    x_compact: DeviceBuffer,
    gate_pre: DeviceBuffer,
    up: DeviceBuffer,
    h: DeviceBuffer,
    expert_out: DeviceBuffer,
}

impl CompactExpertScratch {
    /// `capacity` rows' worth of scratch - pass `shape.rows` for the
    /// unconditionally-safe bound, or a smaller measured high-watermark if
    /// the caller already knows routing is more balanced than that.
    pub fn new(g: &Gpu, shape: &MoeShape, capacity: u32) -> CompactExpertScratch {
        let (d, ff) = (shape.d_model as u64, shape.moe_ff as u64);
        let cap = capacity as u64;
        let idx_cap = cap.max(shape.rows as u64 * shape.top_k as u64 + shape.n_experts as u64 * 64);
        CompactExpertScratch {
            capacity,
            idx: g.storage(idx_cap),
            x_compact: g.storage(cap * d),
            gate_pre: g.storage(cap * ff),
            up: g.storage(cap * ff),
            h: g.storage(cap * ff),
            expert_out: g.storage(cap * d),
        }
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }
}

/// Row-compacted sparse expert forward - see this section's header doc.
///
/// `host_gate` MUST be the CURRENT contents of `gate` (`[shape.rows,
/// shape.n_experts]`), already read back by the caller (`Gpu::read`). This
/// function does NOT perform that readback itself, so the caller controls
/// exactly when the host/device round trip happens - once per LAYER (read
/// `gate` once, call this once per expert against the same `host_gate`), not
/// once per expert. Consequently this is NOT a pure step-builder like
/// [`expert_fwd`]: each expert's compacted row count is a value only the
/// HOST can know (discovered from `host_gate`), so this function builds AND
/// submits its own steps rather than returning a `Vec<Step>` for the caller
/// to batch - every other step-list builder in this engine always knows its
/// dispatch shapes before building a `Step`, which a data-dependent row
/// count breaks by construction. This is therefore a real synchronisation
/// point per expert (the `submit` below), acceptable for a BATCHED forward
/// (training/eval), not intended for a per-token decode loop.
///
/// Panics if expert `e_idx` routes more rows than `scratch`'s capacity -
/// size `scratch` via [`CompactExpertScratch::new`] with `shape.rows` to
/// make this impossible, rather than silently truncating which rows this
/// expert's output reaches.
///
/// Returns how many rows were routed to this expert, for the caller's own
/// diagnostics (e.g. confirming a benchmark's routing landed near its
/// expected average).
#[allow(clippy::too_many_arguments)]
pub fn expert_fwd_compact(
    g: &Gpu,
    ids: &CompactExpertFwdIds,
    shape: &MoeShape,
    host_gate: &[f32],
    x: &DeviceBuffer,
    gate: &DeviceBuffer,
    gate_w: &DeviceBuffer,
    up_w: &DeviceBuffer,
    down_w: &DeviceBuffer,
    scratch: &CompactExpertScratch,
    acc: &DeviceBuffer,
    e_idx: u32,
    accumulate: bool,
) -> usize {
    let (d, ff, e) = (shape.d_model, shape.moe_ff, shape.n_experts);
    // A short readback here previously panicked with a bare index message in
    // the filter below, while the capacity precondition next door got a
    // detailed assert - same rigor for both preconditions.
    assert_eq!(
        host_gate.len(),
        (shape.rows * e) as usize,
        "expert_fwd_compact: host_gate has {} elements, want rows*n_experts = {}x{} -- \
         pass the CURRENT full readback of `gate`",
        host_gate.len(),
        shape.rows,
        e
    );
    let rows: Vec<u32> = (0..shape.rows).filter(|&r| host_gate[(r * e + e_idx) as usize] > 0.0).collect();
    let count = rows.len() as u32;
    if count == 0 {
        // Nothing routed to this expert this call - still honour
        // `accumulate`'s set-vs-add contract: a zero-row expert must not
        // silently skip zeroing `acc` if it happens to be the first expert
        // in the layer's loop.
        if !accumulate {
            g.submit(&[acc], &[]);
        }
        return 0;
    }
    assert!(
        count <= scratch.capacity,
        "expert_fwd_compact: expert {e_idx} routed {count} rows, exceeding scratch capacity {} -- \
         size CompactExpertScratch::new with shape.rows to make this impossible",
        scratch.capacity
    );
    g.write(&scratch.idx, &rows);
    let lin = |x_in: &DeviceBuffer, w: &DeviceBuffer, out: &DeviceBuffer, k: u32, n: u32| {
        let (kid, threads) = crate::block::pick_gemm(count as usize, n as usize, ids.gemm_naive, ids.gemm_tiled, false);
        g.dispatch(kid, &[x_in, w, out], &[count, k, n], threads)
    };
    let steps = vec![
        g.step(ids.gather, &[&scratch.idx, x, &scratch.x_compact], &[d, count], count * d),
        lin(&scratch.x_compact, gate_w, &scratch.gate_pre, d, ff),
        lin(&scratch.x_compact, up_w, &scratch.up, d, ff),
        g.step(ids.silu_mul, &[&scratch.gate_pre, &scratch.up, &scratch.h], &[count * ff], count * ff),
        lin(&scratch.h, down_w, &scratch.expert_out, ff, d),
        g.step(
            ids.scatter,
            &[&scratch.idx, gate, &scratch.expert_out, acc],
            &[count, d, e, e_idx, accumulate as u32],
            count * d,
        ),
    ];
    g.submit(&[], &steps);
    count as usize
}

/// Every expert's routed rows, from the host readback of the dense gate (`[rows, n_experts]`, nonzero at a row's
/// `top_k` experts): one index list holding every expert's rows back to back, and expert `e`'s `(start, count)` in
/// it. Each region starts on a 64-word (256-byte) boundary, the storage-binding offset alignment a sliced dispatch of
/// it needs; the padding words are never bound.
pub fn route_rows(shape: &MoeShape, host_gate: &[f32]) -> (Vec<u32>, Vec<(u32, u32)>) {
    let e = shape.n_experts;
    let mut per_expert_rows: Vec<Vec<u32>> = vec![Vec::new(); e as usize];
    for r in 0..shape.rows {
        for ei in 0..e {
            if host_gate[(r * e + ei) as usize] > 0.0 {
                per_expert_rows[ei as usize].push(r);
            }
        }
    }
    let mut combined: Vec<u32> = Vec::with_capacity((shape.rows * shape.top_k) as usize);
    let regions = per_expert_rows
        .iter()
        .map(|rows| {
            let start = crate::block::pad64(combined.len() as u64) as u32;
            combined.resize(start as usize, 0);
            combined.extend_from_slice(rows);
            (start, rows.len() as u32)
        })
        .collect();
    (combined, regions)
}

/// One MoE layer's ENTIRE row-compacted sparse expert forward, as a SINGLE
/// `Vec<Step>` for the caller to fold into its own per-layer (or per-forward)
/// submit - the real fix this section's header comment names. Unlike
/// [`expert_fwd_compact`] (one host-driven `submit` PER expert), this
/// function does the routing decision for every expert up front from the
/// SAME `host_gate` readback, uploads every expert's routed-row list into
/// `scratch`'s shared `idx` buffer ONCE (per-expert regions, addressed via
/// [`Gpu::step_sliced`] offsets - never overlapping, since each row appears
/// in exactly `top_k` experts' regions and every region is a disjoint slice
/// of the same upload), and returns every expert's gather/GEMM/GEMM/
/// silu/GEMM/scatter steps as one list. Building these steps performs no
/// device submission at all (`Gpu::step`'s own doc: "RECORDED... only sent
/// to GPU on next read/write/poll"), so the ONLY new work this function adds
/// relative to zero is the one `Gpu::write` that uploads the combined index
/// list - not one `submit` per expert.
///
/// `acc` MUST already be zeroed by the caller (e.g. via `g.submit(&[acc], &[])`,
/// the same explicit pre-zero `crates/glmdsa::model::Glm::forward_compact`
/// already performs before its expert loop) - every expert here always
/// ACCUMULATES (`scale_add`'s `accumulate=true`), mirroring that caller's own
/// convention exactly. This is a narrower contract than
/// [`expert_fwd_compact`]'s per-call `accumulate` flag (which can also
/// perform the initial "set" itself): the narrower form is sufficient because
/// zeroing `acc` once per layer, before ANY expert's dispatch, is strictly
/// simpler than picking which per-expert call gets to zero it - the exact
/// bug class the [`expert_fwd_compact`] caller's own comment describes
/// avoiding ("a row whose top-k experts happen to exclude expert 0 would
/// never get `moe_acc` zeroed").
///
/// `host_gate` MUST be the CURRENT contents of `gate` (`[shape.rows,
/// shape.n_experts]`), already read back by the caller - see
/// [`expert_fwd_compact`]'s own doc for why this function cannot do that
/// readback itself. `expert_weights[e]` is expert `e`'s own
/// `(gate_w, up_w, down_w)`.
///
/// Panics if any expert routes more rows than `scratch`'s (per-expert, NOT
/// layer-total) capacity - same precondition as [`expert_fwd_compact`], see
/// [`CompactExpertScratch::new`]'s doc for the safe bound and the SEPARATE,
/// larger bound its shared `idx` buffer needs for this function specifically.
///
/// Returns `(steps, counts)`: `counts[e]` is how many rows expert `e`
/// routed, for the caller's own diagnostics - the same value
/// [`expert_fwd_compact`] already returns per call, gathered here for every
/// expert at once.
#[allow(clippy::too_many_arguments)]
pub fn expert_fwd_compact_layer(
    g: &Gpu,
    ids: &CompactExpertFwdIds,
    shape: &MoeShape,
    host_gate: &[f32],
    x: &DeviceBuffer,
    gate: &DeviceBuffer,
    expert_weights: &[(DeviceBuffer, DeviceBuffer, DeviceBuffer)],
    scratch: &CompactExpertScratch,
    acc: &DeviceBuffer,
) -> (Vec<Step>, Vec<usize>) {
    let (d, ff, e) = (shape.d_model, shape.moe_ff, shape.n_experts);
    assert_eq!(
        host_gate.len(),
        (shape.rows * e) as usize,
        "expert_fwd_compact_layer: host_gate has {} elements, want rows*n_experts = {}x{} -- \
         pass the CURRENT full readback of `gate`",
        host_gate.len(),
        shape.rows,
        e
    );
    assert_eq!(
        expert_weights.len(),
        e as usize,
        "expert_fwd_compact_layer: expert_weights.len() ({}) must equal shape.n_experts ({e})",
        expert_weights.len()
    );

    // One host pass buckets every row's routed experts; `combined` is the
    // WHOLE layer's index upload (every expert's region back to back) and
    // `regions[e]` is expert e's own `(start, count)` slice of it. Each
    // region's `start` is padded up to `model::block::pad64`'s 64-word
    // (256B) grain - `step_sliced`'s storage-buffer offsets must satisfy
    // wgpu's `min_storage_buffer_offset_alignment`, exactly the same
    // constraint `gemm_bidir_fwd` already pads its own per-head strides for.
    // The padding words themselves are never bound by any step (every
    // region's own `(start, count)` slice stops at its real row count), so
    // their content is irrelevant - `resize` fills them with 0 only because
    // `Vec` cannot have gaps.
    let (combined, regions) = route_rows(shape, host_gate);
    g.write(&scratch.idx, &combined);

    let full = (0u64, 0u64);
    let mut steps = Vec::new();
    let mut counts = Vec::with_capacity(e as usize);
    for (ei, &(start, count)) in regions.iter().enumerate() {
        counts.push(count as usize);
        if count == 0 {
            continue;
        }
        assert!(
            count <= scratch.capacity,
            "expert_fwd_compact_layer: expert {ei} routed {count} rows, exceeding scratch capacity {} -- \
             size CompactExpertScratch::new with shape.rows to make this impossible",
            scratch.capacity
        );
        // `start` is a `route_rows` region start (a multiple of 64 words), so this binding is aligned.
        let idx_slice = (start as u64, count as u64);
        let (gate_w, up_w, down_w) = &expert_weights[ei];
        steps.push(g.step_sliced(ids.gather, &[&scratch.idx, x, &scratch.x_compact], &[idx_slice, full, full], &[d, count], count * d));
        let lin = |x_in: &DeviceBuffer, w: &DeviceBuffer, out: &DeviceBuffer, k: u32, n: u32, steps: &mut Vec<Step>| {
            let (kid, threads) = crate::block::pick_gemm(count as usize, n as usize, ids.gemm_naive, ids.gemm_tiled, false);
            steps.push(g.dispatch(kid, &[x_in, w, out], &[count, k, n], threads));
        };
        lin(&scratch.x_compact, gate_w, &scratch.gate_pre, d, ff, &mut steps);
        lin(&scratch.x_compact, up_w, &scratch.up, d, ff, &mut steps);
        steps.push(g.step(ids.silu_mul, &[&scratch.gate_pre, &scratch.up, &scratch.h], &[count * ff], count * ff));
        lin(&scratch.h, down_w, &scratch.expert_out, ff, d, &mut steps);
        steps.push(g.step_sliced(
            ids.scatter,
            &[&scratch.idx, gate, &scratch.expert_out, acc],
            &[idx_slice, full, full, full],
            &[count, d, e, ei as u32, 1],
            count * d,
        ));
    }
    (steps, counts)
}

// ---- device-side row-permuted grouped GEMM (M5.10) -------------------------
//
// [`expert_fwd_compact_layer`] above removed the PER-EXPERT `submit`
// (M5.4), but its own comment records the reason it stopped there rather
// than going further: "the milestone brief's 'device-side token permutation
// + grouped GEMM' framing did not survive contact with source ... no
// indirect-dispatch primitive exists anywhere in this engine". That
// framing was correct about indirect dispatch's absence, but wrong about
// what that absence implies: EVERY row selects exactly `top_k` experts, so
// `rows * top_k` is a HOST-KNOWN CONSTANT before any device work runs, and
// the worst-case M-dimension tile grid a grouped GEMM needs is bounded by
// `n_experts + ceil(rows*top_k / BM)` - also entirely host-computable from
// `(rows, top_k, n_experts)`. A fixed, host-sized dispatch grid whose
// per-workgroup WORK is resolved from a device-computed table is not a new
// primitive this engine lacks - `splat_rasterize.wgsl` (dispatched at a
// fixed host tile grid, its inner loop bound read from a device-written
// `ranges` buffer) already ships exactly this pattern in production, and
// it is even `@cpu yes`.
//
// The pipeline below never reads anything back to the host: [`router_fwd`]
// already produced `gate`; [`router_topk_compact`]'s existing kernel turns
// it into per-row top-k expert ids; [`GroupedExpertFwdIds::group_counts`]
// (new, `moe_group_counts.wgsl`) counts each expert's routed rows AND the
// GEMM tiles that count needs in one pass; two device-side exclusive scans
// ([`gpu_core::sort::record_scan`]'s recursive `scan_block.wgsl`/
// `scan_add.wgsl` pattern) turn those counts into
// exclusive per-expert row and tile offsets; [`GroupedExpertFwdIds::
// perm_emit`] (new, `moe_group_perm_emit.wgsl`) emits BOTH the row
// permutation (`embed.wgsl`'s existing gather consumes it unchanged) and
// its inverse (which compacted row holds each of a row's own `top_k`
// contributions); [`GroupedExpertFwdIds::gemm_grouped`] (new,
// `matmul_reg3_grouped.wgsl`, a structural copy of `matmul_reg3.wgsl` - see
// its own doc for exactly what changed and, just as importantly, what did
// NOT: every barrier still gates only on `p.k`, never on anything storage-
// derived) computes gate/up/down for every expert in ONE dispatch each;
// [`GroupedExpertFwdIds::combine`] (new, `moe_group_combine.wgsl`) sums
// each row's (at most) `top_k` compacted contributions back into a plain
// `[rows, d_model]` output - a one-thread-per-output-element reduction, not
// a scatter-add, because a single dispatch spanning every expert cannot
// safely `+=` into the same output row from several threads without
// atomics (unlike [`expert_fwd_compact_layer`]'s `moe_scatter_scaled_add`,
// which is safe only because the HOST loop dispatches one expert at a
// time).
//
// The backward is [`expert_bwd_grouped_glu`] (its own section below), over the
// state this forward leaves in its scratch.

/// Kernel indices [`expert_fwd_grouped`] dispatches, resolved by the calling
/// model against its own registered pipeline list.
#[derive(Clone, Copy)]
pub struct GroupedExpertFwdIds {
    /// `router_topk_compact.wgsl` - EXISTING kernel, unchanged.
    pub router_topk_compact: usize,
    /// `moe_group_counts.wgsl` (new).
    pub group_counts: usize,
    /// `scan_block.wgsl` - EXISTING kernel, unchanged.
    pub scan_block: usize,
    /// `scan_add.wgsl` - EXISTING kernel, unchanged.
    pub scan_add: usize,
    /// `moe_group_perm_emit.wgsl` (new).
    pub perm_emit: usize,
    /// `embed.wgsl`, reused unchanged as the row-gather - see
    /// [`CompactExpertFwdIds::gather`]'s own doc.
    pub gather: usize,
    /// `matmul_reg3_grouped.wgsl` (new).
    pub gemm_grouped: usize,
    /// `silu_mul.wgsl` - EXISTING kernel, unchanged.
    pub silu_mul: usize,
    /// `moe_group_combine.wgsl` (new).
    pub combine: usize,
}

/// GEMM tile height `matmul_reg3_grouped.wgsl` hardcodes as `BM` - kept in
/// sync by [`expert_fwd_grouped`]'s own doc, not re-derived from the WGSL.
const GROUP_GEMM_BM: u32 = 128;

/// Scratch for [`expert_fwd_grouped`], sized for up to `shape.rows *
/// shape.top_k` compacted rows (the exact total across every expert - every
/// row selects exactly `top_k` of them, so this is tight, not a
/// worst-case-per-expert bound like [`CompactExpertScratch`]'s).
pub struct GroupedExpertScratch {
    n_experts: u32,
    /// `gate_pre` holds a fused `[cap, 2 * moe_ff]` projection output ([`Self::new_for`]).
    fused: bool,
    cap: u32,
    top_ids: DeviceBuffer,
    row_count: DeviceBuffer,
    row_start: DeviceBuffer,
    tile_start: DeviceBuffer,
    row_scan: gpu_core::sort::ScanScratch,
    tile_scan: gpu_core::sort::ScanScratch,
    perm: DeviceBuffer,
    pos_for_slot: DeviceBuffer,
    x_compact: DeviceBuffer,
    gate_pre: DeviceBuffer,
    up: DeviceBuffer,
    h: DeviceBuffer,
    expert_out: DeviceBuffer,
}

impl GroupedExpertScratch {
    /// `shape.rows` is the caller's OWN upper bound on the batch this
    /// scratch will ever be asked to serve - pass the largest `rows` any
    /// call will use, matching [`CompactExpertScratch::new`]'s convention.
    pub fn new(g: &Gpu, shape: &MoeShape) -> GroupedExpertScratch {
        Self::new_for(g, shape, &GluSpec::default())
    }

    /// [`Self::new`] for experts under a declared activation ([`expert_fwd_grouped_glu`]): a fused gate/up layout holds
    /// its `[cap, 2 * moe_ff]` projection output.
    pub fn new_for(g: &Gpu, shape: &MoeShape, glu: &GluSpec) -> GroupedExpertScratch {
        let (d, ff, e) = (shape.d_model as u64, shape.moe_ff as u64, shape.n_experts);
        let cap = (shape.rows as u64 * shape.top_k as u64).max(1);
        let (gate_up, up) = if glu.is_fused() { (2 * ff, 0) } else { (ff, ff) };
        GroupedExpertScratch {
            n_experts: e,
            fused: glu.is_fused(),
            cap: cap as u32,
            top_ids: g.storage(cap),
            row_count: g.storage(e as u64),
            row_start: g.storage(e as u64),
            tile_start: g.storage(e as u64),
            row_scan: gpu_core::sort::ScanScratch::new(g, (e as usize).max(1)),
            tile_scan: gpu_core::sort::ScanScratch::new(g, (e as usize).max(1)),
            perm: g.storage(cap),
            pos_for_slot: g.storage(cap),
            x_compact: g.storage(cap * d),
            gate_pre: g.storage(cap * gate_up),
            up: g.storage((cap * up).max(1)),
            h: g.storage(cap * ff),
            expert_out: g.storage(cap * d),
        }
    }
}

/// One MoE layer's ENTIRE device-side row-permuted grouped-GEMM forward, as
/// a single `Vec<Step>` for the caller to fold into its own submit - like
/// every other builder in this module except [`expert_fwd_compact`]/
/// [`expert_fwd_compact_layer`], this performs NO device readback and NO
/// `Gpu::submit` at all: every dispatch's thread count is either a plain
/// function of `(rows, top_k, n_experts)` (all host-known) or of `p.k`/
/// `p.n` (uniform, identical across experts) - see this section's header
/// doc for why that host-computable worst-case grid is sufficient.
///
/// `gate_w_all`/`up_w_all`/`down_w_all` must be ONE buffer per projection
/// with every expert's weight matrix concatenated back to back, identical
/// `(k, n)` shape per expert (`matmul_reg3_grouped.wgsl`'s own doc explains
/// why the per-expert offset is then plain arithmetic, not a lookup
/// table) - NOT the per-expert `Vec<DeviceBuffer>` [`expert_fwd_compact_
/// layer`] takes, which cannot be bound as one grouped-GEMM dispatch's
/// weight operand.
///
/// WRITES `out` directly (does not accumulate) - the combine step already
/// sums every selected expert's contribution for each row in this one call,
/// so unlike [`expert_fwd_compact_layer`] there is no partial value for the
/// caller to have pre-zeroed.
///
/// Panics if `shape.rows * shape.top_k` exceeds `scratch`'s capacity - size
/// `scratch` via [`GroupedExpertScratch::new`] with the largest `rows` any
/// call will use.
#[allow(clippy::too_many_arguments)]
pub fn expert_fwd_grouped(
    g: &Gpu,
    ids: &GroupedExpertFwdIds,
    shape: &MoeShape,
    x: &DeviceBuffer,
    gate: &DeviceBuffer,
    gate_w_all: &DeviceBuffer,
    up_w_all: &DeviceBuffer,
    down_w_all: &DeviceBuffer,
    scratch: &GroupedExpertScratch,
    out: &DeviceBuffer,
) -> Vec<Step> {
    assert!(!scratch.fused, "expert_fwd_grouped: SwiGLU over separate projections needs GroupedExpertScratch::new");
    grouped_fwd(g, ids, GroupedAct::SiluMul, shape, x, gate, f32_banks((gate_w_all, Some(up_w_all), down_w_all)), scratch, None, out)
}

/// [`expert_fwd_grouped`] under a declared expert activation and gate/up layout ([`crate::glu`]): `gate_up_all` is the
/// gate bank `[n_experts, moe_ff, d_model]` with `up_all` beside it (separate layout) or the fused
/// `[n_experts, 2 * moe_ff, d_model]` bank (`up_all` absent), read by the grouped GEMM with `n = 2 * moe_ff`; the
/// activation kernel applies the layout. `scratch` is [`GroupedExpertScratch::new_for`] the same spec.
#[allow(clippy::too_many_arguments)]
pub fn expert_fwd_grouped_glu(
    g: &Gpu,
    ids: &GroupedExpertFwdIds,
    glu: (&GluSpec, &GluIds),
    shape: &MoeShape,
    x: &DeviceBuffer,
    gate: &DeviceBuffer,
    gate_up_all: &DeviceBuffer,
    up_all: Option<&DeviceBuffer>,
    down_all: &DeviceBuffer,
    scratch: &GroupedExpertScratch,
    out: &DeviceBuffer,
) -> Vec<Step> {
    expert_fwd_grouped_banks(g, ids, glu, shape, x, gate, f32_banks((gate_up_all, up_all, down_all)), scratch, out)
}

/// [`expert_fwd_grouped_glu`] over banks that may be held as stored ([`GroupedBank::Stored`]: MXFP4 or FP8-tile experts,
/// multiplied without an f32 copy where the device has a native candidate, [`stored`]).
#[allow(clippy::too_many_arguments)]
pub fn expert_fwd_grouped_banks(
    g: &Gpu,
    ids: &GroupedExpertFwdIds,
    glu: (&GluSpec, &GluIds),
    shape: &MoeShape,
    x: &DeviceBuffer,
    gate: &DeviceBuffer,
    banks: GroupedBanks,
    scratch: &GroupedExpertScratch,
    out: &DeviceBuffer,
) -> Vec<Step> {
    let (spec, _) = glu;
    assert_eq!(banks.1.is_some(), !spec.is_fused(), "expert_fwd_grouped_glu: `up_all` must be present exactly for the separate layout");
    assert_eq!(scratch.fused, spec.is_fused(), "expert_fwd_grouped_glu: the scratch was built for another gate/up layout (GroupedExpertScratch::new_for)");
    grouped_fwd(g, ids, GroupedAct::Glu(glu.0, glu.1), shape, x, gate, banks, scratch, None, out)
}

/// Where a grouped expert forward applies each (row, expert) pair's routing weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RouteWeight {
    /// In the combine, after the down projection: `out[r] = sum_e w[r, e] * W2_e(act(x[r]))` (every grouped forward's
    /// default).
    AfterDown,
    /// Before the down projection, the scaled activation optionally fake-quantised: `out[r] = sum_e W2_e(q(w[r, e] *
    /// act(x[r])))`, the experts of DeepSeek V4 (`model.py` `Expert`: `w2((w * h))` under the activation quantiser),
    /// the per-expert path's [`crate::glu::expert_fwd_glu_weight_first`] grouped.
    BeforeDown { quant: Option<crate::act_quant::FakeQuant> },
}

/// The kernels [`RouteWeight::BeforeDown`] dispatches besides the grouped forward's (with
/// [`crate::act_quant::KERNELS`] for its fake-quant).
pub const ROUTE_WEIGHT_KERNELS: &[(&str, &str)] = &[("moe_group_scale_rows", kernels::MOE_GROUP_SCALE_ROWS)];

/// [`expert_fwd_grouped_banks`] with the routing weight applied where `weight` says. [`RouteWeight::BeforeDown`] scales
/// each compacted row of the activation by its pair's weight (`moe_group_scale_rows`), fake-quantises it when asked,
/// runs the down projection over it and sums each row's expert outputs unweighted, in the same top-k (ascending
/// expert) order. `Err` when its kernels are not registered ([`ROUTE_WEIGHT_KERNELS`], `act_quant::KERNELS`).
#[allow(clippy::too_many_arguments)]
pub fn expert_fwd_grouped_weighted(
    g: &Gpu,
    ids: &GroupedExpertFwdIds,
    glu: (&GluSpec, &GluIds),
    shape: &MoeShape,
    x: &DeviceBuffer,
    gate: &DeviceBuffer,
    banks: GroupedBanks,
    scratch: &GroupedExpertScratch,
    weight: RouteWeight,
    out: &DeviceBuffer,
) -> Result<Vec<Step>, String> {
    let (spec, _) = glu;
    assert_eq!(banks.1.is_some(), !spec.is_fused(), "expert_fwd_grouped_weighted: `up_all` must be present exactly for the separate layout");
    assert_eq!(scratch.fused, spec.is_fused(), "expert_fwd_grouped_weighted: the scratch was built for another gate/up layout (GroupedExpertScratch::new_for)");
    let RouteWeight::BeforeDown { quant } = weight else {
        return Ok(grouped_fwd(g, ids, GroupedAct::Glu(glu.0, glu.1), shape, x, gate, banks, scratch, None, out));
    };
    let scale = g.kernel_index("moe_group_scale_rows").ok_or("expert_fwd_grouped_weighted: register model::moe::ROUTE_WEIGHT_KERNELS")?;
    if quant.is_some() && g.kernel_index(crate::act_quant::KERNELS[0].0).is_none() {
        return Err("expert_fwd_grouped_weighted: register model::act_quant::KERNELS for the fake-quant before the down projection".into());
    }
    let hq = quant.map(|_| g.storage(u64::from(shape.rows * shape.top_k * shape.moe_ff).max(1)));
    let pre = PreDown { scale, gate, top_ids: &scratch.top_ids, pos_for_slot: &scratch.pos_for_slot, rows: shape.rows, n_experts: shape.n_experts, top_k: shape.top_k, quant: quant.zip(hq.as_ref()) };
    Ok(grouped_fwd(g, ids, GroupedAct::Glu(glu.0, glu.1), shape, x, gate, banks, scratch, Some(pre), out))
}

/// What [`RouteWeight::BeforeDown`] does between the activation and the down projection: the routing ([`grouped_route`]'s
/// `top_ids` and `pos_for_slot`) and gate the rows are scaled by, and the fake-quant into `hq` when asked.
#[derive(Clone, Copy)]
struct PreDown<'a> {
    scale: usize,
    gate: &'a DeviceBuffer,
    top_ids: &'a DeviceBuffer,
    pos_for_slot: &'a DeviceBuffer,
    rows: u32,
    n_experts: u32,
    top_k: u32,
    quant: Option<(crate::act_quant::FakeQuant, &'a DeviceBuffer)>,
}

/// The activation a grouped forward applies between its projections.
#[derive(Clone, Copy)]
enum GroupedAct<'a> {
    /// `silu_mul` over separate projections (`ids.silu_mul`).
    SiluMul,
    /// A declared activation and layout.
    Glu(&'a GluSpec, &'a GluIds),
}

#[allow(clippy::too_many_arguments)]
fn grouped_fwd(
    g: &Gpu,
    ids: &GroupedExpertFwdIds,
    act: GroupedAct,
    shape: &MoeShape,
    x: &DeviceBuffer,
    gate: &DeviceBuffer,
    banks: GroupedBanks,
    scratch: &GroupedExpertScratch,
    pre_down: Option<PreDown>,
    out: &DeviceBuffer,
) -> Vec<Step> {
    let (d, ff, e, rows, top_k) = (shape.d_model, shape.moe_ff, shape.n_experts, shape.rows, shape.top_k);
    assert_eq!(scratch.n_experts, e, "expert_fwd_grouped: scratch was built for a different n_experts");
    let compacted = rows * top_k;
    assert!(
        compacted <= scratch.cap,
        "expert_fwd_grouped: rows*top_k ({compacted}) exceeding GroupedExpertScratch capacity {} -- \
         size it via GroupedExpertScratch::new with the largest shape.rows any call will use",
        scratch.cap
    );

    let mut steps = Vec::new();
    grouped_route(g, ids, shape, x, gate, scratch, &mut steps);
    let layout = GroupLayout { row_start: &scratch.row_start, row_count: &scratch.row_count, tile_start: &scratch.tile_start, experts: e, rows: compacted };
    let work = GroupWork { gate_pre: &scratch.gate_pre, up: &scratch.up, h: &scratch.h, fused: scratch.fused };
    grouped_experts(g, ids, act, (d, ff), &layout, &scratch.x_compact, &work, banks, pre_down, &scratch.expert_out, &mut steps);
    match pre_down {
        // the weights are in the rows already: the combine sums them unweighted (a unit gate, read only where selected)
        Some(_) => {
            let unit = g.storage_init("unit gate", &vec![1f32; (rows * e) as usize]);
            steps.push(grouped_combine(g, ids, shape, &unit, scratch, &scratch.expert_out, out));
        }
        None => steps.push(grouped_combine(g, ids, shape, gate, scratch, &scratch.expert_out, out)),
    }
    steps
}

/// The routing half of [`expert_fwd_grouped`]: per-row top-k ids, per-expert counts and their scanned row and tile
/// offsets, the row permutation and its inverse, and `x`'s rows gathered expert by expert into `scratch.x_compact`
/// (in expert order, then row order within an expert).
fn grouped_route(g: &Gpu, ids: &GroupedExpertFwdIds, shape: &MoeShape, x: &DeviceBuffer, gate: &DeviceBuffer, scratch: &GroupedExpertScratch, steps: &mut Vec<Step>) {
    let (d, e, rows, top_k) = (shape.d_model, shape.n_experts, shape.rows, shape.top_k);
    let compacted = rows * top_k;
    steps.push(g.step(ids.router_topk_compact, &[gate, &scratch.top_ids], &[rows, e, top_k], rows));
    steps.push(g.step(
        ids.group_counts,
        &[gate, &scratch.row_count, &scratch.row_start, &scratch.tile_start],
        &[rows, e, GROUP_GEMM_BM],
        e,
    ));
    let scan = gpu_core::sort::ScanKernels { scan_block: ids.scan_block, scan_add: ids.scan_add };
    gpu_core::sort::record_scan(g, &scan, &scratch.row_start, e as usize, &scratch.row_scan, steps);
    gpu_core::sort::record_scan(g, &scan, &scratch.tile_start, e as usize, &scratch.tile_scan, steps);
    steps.push(g.step(
        ids.perm_emit,
        &[gate, &scratch.top_ids, &scratch.row_start, &scratch.perm, &scratch.pos_for_slot],
        &[rows, e, top_k],
        e,
    ));
    steps.push(g.step(ids.gather, &[&scratch.perm, x, &scratch.x_compact], &[d, compacted], compacted * d));
}

/// Where each expert's rows sit in a compacted, expert-ordered row block: `row_start`/`row_count`/`tile_start` per
/// expert (`u32`, `experts` of each), over at most `rows` rows in all.
struct GroupLayout<'a> {
    row_start: &'a DeviceBuffer,
    row_count: &'a DeviceBuffer,
    tile_start: &'a DeviceBuffer,
    experts: u32,
    rows: u32,
}

/// The intermediate projections of a grouped expert pass, sized for the layout's rows.
struct GroupWork<'a> {
    gate_pre: &'a DeviceBuffer,
    up: &'a DeviceBuffer,
    h: &'a DeviceBuffer,
    /// `gate_pre` holds the fused `[rows, 2 * moe_ff]` gate/up projection.
    fused: bool,
}

/// The expert half of [`expert_fwd_grouped`]: every expert's gate/up projection, activation and down projection over
/// its own rows of `x_in` (laid out as `layout` says), one grouped GEMM per projection, the unweighted outputs into
/// `out` row for row. `dims` is `(d_model, moe_ff)`; `banks` are the experts' weights back to back, expert `i` of the
/// layout reading bank slot `i`.
#[allow(clippy::too_many_arguments)]
/// Whether every projection bank of `e` experts (`d_model` `d`, expert width `ff`, gate and up fused into one bank of
/// `2 ff` rows when `fused`) is within the 32-bit weight index of `matmul_reg3_grouped.wgsl`, which addresses an
/// expert's weights at `e * k * n` values in `u32` (WGSL has no wider integer): a larger bank wraps and reads another
/// expert's weights without any error. DeepSeek-V4.1's 384 routed experts of 5120 x 2304 are 4.53e9 values a bank.
pub fn grouped_bank_indexable(e: u32, d: u32, ff: u32, fused: bool) -> bool {
    u64::from(e) * u64::from(d) * u64::from(ff) * if fused { 2 } else { 1 } <= 1u64 << 32
}

fn grouped_experts(
    g: &Gpu,
    ids: &GroupedExpertFwdIds,
    act: GroupedAct,
    dims: (u32, u32),
    layout: &GroupLayout,
    x_in: &DeviceBuffer,
    work: &GroupWork,
    banks: GroupedBanks,
    pre_down: Option<PreDown>,
    out: &DeviceBuffer,
    steps: &mut Vec<Step>,
) {
    let (d, ff) = dims;
    let (e, compacted) = (layout.experts, layout.rows);
    let fused = matches!(act, GroupedAct::Glu(spec, _) if spec.is_fused());
    assert!(
        !banks.0.is_f32() || grouped_bank_indexable(e, d, ff, fused),
        "grouped expert GEMM: a bank of {e} experts of {d} x {ff}{} is past the kernel's 32-bit weight index (2^32 values); bind the bank in pieces (expert-parallel shards, or several grouped dispatches)",
        if fused { " (gate and up fused)" } else { "" }
    );
    // Host-known upper bound on the M-dimension tile grid (matmul_reg3_
    // grouped.wgsl's own doc derives it): ceil(count_e/BM) <= count_e/BM + 1
    // for every expert, so the sum over experts is bounded without ever
    // knowing any individual count_e.
    let worst_case_tiles = e + compacted.div_ceil(GROUP_GEMM_BM);
    let gemm = |w: GroupedBank, x_in: &DeviceBuffer, out_buf: &DeviceBuffer, k: u32, n: u32, steps: &mut Vec<Step>| match w {
        GroupedBank::F32(w) => {
            let tiles = worst_case_tiles * n.div_ceil(128);
            steps.push(g.dispatch(
                ids.gemm_grouped,
                &[x_in, w, out_buf, layout.row_start, layout.row_count, layout.tile_start],
                &[k, n, e, compacted],
                gpu_core::Dispatch::Workgroups(tiles),
            ));
        }
        GroupedBank::Stored(bank) => stored::gemm(g, 0, layout, x_in, &bank, (k, n), out_buf, false, ids.gemm_grouped, steps),
    };
    let (gate_up_all, up_all, down_all) = banks;
    let gate_rows = if work.fused { 2 * ff } else { ff };
    gemm(gate_up_all, x_in, work.gate_pre, d, gate_rows, steps);
    if let Some(up_all) = up_all {
        gemm(up_all, x_in, work.up, d, ff, steps);
    }
    match act {
        GroupedAct::SiluMul => steps.push(g.step(ids.silu_mul, &[work.gate_pre, work.up, work.h], &[compacted * ff], compacted * ff)),
        GroupedAct::Glu(spec, glu) => steps.push(glu_act_step(g, glu, spec, compacted, ff, work.gate_pre, up_all.map(|_| work.up), work.h)),
    }
    let h = match pre_down {
        None => work.h,
        Some(p) => {
            steps.push(g.step(p.scale, &[p.gate, p.top_ids, p.pos_for_slot, work.h], &[p.rows, ff, p.n_experts, p.top_k], p.rows * p.top_k * ff));
            match p.quant {
                Some((fq, hq)) => {
                    steps.push(crate::act_quant::fake_quant_step(g, fq, work.h, hq, compacted, ff).expect("checked by expert_fwd_grouped_weighted"));
                    hq
                }
                None => work.h,
            }
        }
    };
    gemm(down_all, h, out, ff, d, steps);
}

/// The combine of [`expert_fwd_grouped`]: each row's (at most) `top_k` expert outputs, found through
/// `scratch.pos_for_slot` in `expert_out`, weighted by the row's gate and summed in top-k order into `out`.
fn grouped_combine(g: &Gpu, ids: &GroupedExpertFwdIds, shape: &MoeShape, gate: &DeviceBuffer, scratch: &GroupedExpertScratch, expert_out: &DeviceBuffer, out: &DeviceBuffer) -> Step {
    let (d, e, rows, top_k) = (shape.d_model, shape.n_experts, shape.rows, shape.top_k);
    g.step(ids.combine, &[gate, &scratch.top_ids, &scratch.pos_for_slot, expert_out, out], &[rows, d, e, top_k], rows * d)
}

// ---- The grouped backward ------------------------------------------------------------------------------------
//
// The reverse of [`expert_fwd_grouped_glu`] over the state its forward left in [`GroupedExpertScratch`] (the routing,
// the gathered rows, the projections, the activation and the unweighted expert outputs, all compacted): nothing is
// recomputed and nothing is read back to the host. It runs in the forward's three halves, reversed:
//
// - the combine's backward (`moe_group_dgate`, `moe_group_dexp`): the routing weights' gradient `d_gate[r, e] =
//   <expert_out[pos], d_out[r]>` at every selected expert, and each compacted row's output gradient
//   `gate[r, e] * d_out[r]`, scattered to the row's own compacted position (one writer per address);
// - the experts' backward ([`grouped_experts_bwd`]): the down projection's input gradient through the untransposed
//   bank (`matmul_grouped_nn`), the activation's backward (`glu_act_bwd`), the gate/up projections' input gradient,
//   and when asked each bank's weight gradient (`matmul_grouped_dw`), all over the forward's per-expert 128-row tiles;
// - the gather's backward (`moe_group_dx_sum`): each token row's input gradient, the sum of its compacted rows in top-k
//   (= expert) order.
//
// Every value is the per-expert path's arithmetic in the per-expert path's order (`scale_add_dgate`, `scale_add_dexp`,
// `moe_linear_gated_dx`/`_dw`, the expert-ordered scatter-add of the compacted training path), so on hardware that
// contracts the two kernels' folds alike the grouped backward reproduces [`moe_layer_bwd_set`] bit for bit.

/// The kernels the grouped backward dispatches beside the forward's ([`GroupedExpertFwdIds`]), resolved by
/// [`GroupedExpertBwdIds::resolve`].
pub const GROUPED_BWD_KERNELS: &[(&str, &str)] = &[
    ("moe_group_dgate", kernels::MOE_GROUP_DGATE),
    ("moe_group_dexp", kernels::MOE_GROUP_DEXP),
    ("moe_group_dx_sum", kernels::MOE_GROUP_DX_SUM),
    ("matmul_grouped_nn", kernels::MATMUL_GROUPED_NN),
    ("matmul_grouped_dw", kernels::MATMUL_GROUPED_DW),
    ("glu_act_bwd", kernels::GLU_ACT_BWD),
];

/// The arithmetic of the grouped expert GEMMs (forward up/gate and down, the backward's input and weight gradients), chosen
/// by the caller through the pipeline slots it dispatches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GroupedGemm {
    /// The WGSL references (`matmul_reg3_grouped`, `matmul_grouped_nn`, `matmul_grouped_dw`): fp32 products and sums,
    /// each rounded, in a fixed order, so every backend and every expert-parallel arrangement agrees bit for bit.
    #[default]
    Reference,
    /// The same kernels registered under the tensor-core slots ([`GROUPED_TC_KERNELS`], `gpu_core::GROUPED_TC_SLOTS`): on a
    /// device whose tuned table measured a native candidate faster (bf16 operands rounded to nearest even, fp32
    /// accumulation, admitted within the bf16 resolution of its inputs) a dispatch runs that candidate; elsewhere, and
    /// wherever the reference was measured faster, the reference itself.
    TensorCore,
}

impl GroupedGemm {
    /// The forward GEMM's slot ([`GroupedExpertFwdIds::gemm_grouped`]).
    pub fn forward_slot(self) -> &'static str {
        match self {
            GroupedGemm::Reference => "matmul_reg3_grouped",
            GroupedGemm::TensorCore => gpu_core::GROUPED_TC_SLOTS[0],
        }
    }

    /// The input-gradient and weight-gradient slots ([`GroupedExpertBwdIds::gemm_nn`], [`GroupedExpertBwdIds::gemm_dw`]).
    pub fn backward_slots(self) -> (&'static str, &'static str) {
        match self {
            GroupedGemm::Reference => ("matmul_grouped_nn", "matmul_grouped_dw"),
            GroupedGemm::TensorCore => (gpu_core::GROUPED_TC_SLOTS[1], gpu_core::GROUPED_TC_SLOTS[2]),
        }
    }
}

/// The grouped GEMMs under their tensor-core slots ([`GroupedGemm::TensorCore`]): the WGSL references' sources under
/// `gpu_core::GROUPED_TC_SLOTS`. A model that offers that arithmetic registers these beside the plain ones.
pub const GROUPED_TC_KERNELS: &[(&str, &str)] = &[
    (gpu_core::GROUPED_TC_SLOTS[0], kernels::MATMUL_REG3_GROUPED),
    (gpu_core::GROUPED_TC_SLOTS[1], kernels::MATMUL_GROUPED_NN),
    (gpu_core::GROUPED_TC_SLOTS[2], kernels::MATMUL_GROUPED_DW),
];

/// Kernel indices of the grouped backward ([`GROUPED_BWD_KERNELS`]).
#[derive(Clone, Copy, Debug)]
pub struct GroupedExpertBwdIds {
    /// `moe_group_dgate.wgsl`: the routing weights' gradient.
    pub dgate: usize,
    /// `moe_group_dexp.wgsl`: the compacted expert outputs' gradient.
    pub dexp: usize,
    /// `moe_group_dx_sum.wgsl`: the token rows' input gradient.
    pub dx_sum: usize,
    /// `matmul_grouped_nn.wgsl`: an input gradient through a bank.
    pub gemm_nn: usize,
    /// `matmul_grouped_dw.wgsl`: a bank's weight gradient.
    pub gemm_dw: usize,
}

impl GroupedExpertBwdIds {
    /// The indices of [`GROUPED_BWD_KERNELS`] in `g`'s registered pipelines; `Err` names the first one missing.
    pub fn resolve(g: &Gpu) -> Result<GroupedExpertBwdIds, String> {
        Self::resolve_for(g, GroupedGemm::Reference)
    }

    /// [`Self::resolve`] with the GEMMs under `arithmetic`'s slots ([`GROUPED_TC_KERNELS`] registered for
    /// [`GroupedGemm::TensorCore`]).
    pub fn resolve_for(g: &Gpu, arithmetic: GroupedGemm) -> Result<GroupedExpertBwdIds, String> {
        let k = |name: &str| g.kernel_index(name).ok_or_else(|| format!("the grouped MoE backward needs the kernel '{name}' registered (model::moe::GROUPED_BWD_KERNELS, GROUPED_TC_KERNELS)"));
        let (nn, dw) = arithmetic.backward_slots();
        Ok(GroupedExpertBwdIds { dgate: k("moe_group_dgate")?, dexp: k("moe_group_dexp")?, dx_sum: k("moe_group_dx_sum")?, gemm_nn: k(nn)?, gemm_dw: k(dw)? })
    }
}

/// Scratch of [`expert_bwd_grouped_glu`], sized like [`GroupedExpertScratch`] for up to `rows * top_k` compacted rows:
/// the compacted output gradient, the hidden and projection gradients, and the compacted input gradient. Fully
/// overwritten by each call; one set serves every layer.
pub struct GroupedExpertBwdScratch {
    fused: bool,
    cap: u32,
    d_expert_out: DeviceBuffer,
    d_h: DeviceBuffer,
    d_gate_up: DeviceBuffer,
    d_up: DeviceBuffer,
    d_x_compact: DeviceBuffer,
}

impl GroupedExpertBwdScratch {
    /// Scratch for the largest `shape.rows` any call will use, under the gate/up layout of `glu`.
    pub fn new_for(g: &Gpu, shape: &MoeShape, glu: &GluSpec) -> GroupedExpertBwdScratch {
        let (d, ff) = (shape.d_model as u64, shape.moe_ff as u64);
        let cap = (shape.rows as u64 * shape.top_k as u64).max(1);
        let gate_up = if glu.is_fused() { 2 * ff } else { ff };
        GroupedExpertBwdScratch {
            fused: glu.is_fused(),
            cap: cap as u32,
            d_expert_out: g.storage(cap * d),
            d_h: g.storage(cap * ff),
            d_gate_up: g.storage(cap * gate_up),
            // Bound (never written) for a fused layout: glu_act_bwd's second gradient binding.
            d_up: g.storage(if glu.is_fused() { 1 } else { cap * ff }),
            d_x_compact: g.storage(cap * d),
        }
    }
}

/// The weight-gradient banks of a grouped backward, each with its weight bank's layout (`[n_experts, out, in]`, the
/// experts back to back) and ADDED into; `None` leaves that bank frozen (no dW dispatched). `GroupedBankGrads::default()`
/// is a frozen expert set: the backward then produces the input and routing gradients only, the LoRA / QLoRA case.
#[derive(Clone, Copy, Default)]
pub struct GroupedBankGrads<'a> {
    /// The gate bank (separate layout) or the fused gate/up bank.
    pub gate_up: Option<&'a DeviceBuffer>,
    /// The up bank; must be `None` for a fused layout.
    pub up: Option<&'a DeviceBuffer>,
    pub down: Option<&'a DeviceBuffer>,
}

/// One MoE layer's grouped backward, the reverse of [`expert_fwd_grouped_glu`] (section doc above): from `d_out`, the
/// gradient of that forward's `out` (`[rows, d_model]`), and `saved`, the scratch that forward wrote (untouched since),
///
/// - `d_x` (`[rows, d_model]`) receives the experts' input gradient: written, or added to what it holds with
///   `accumulate` (the router's own input gradient, which [`moe_layer_bwd`]'s ordering contract writes first);
/// - `d_gate`, when given, is written whole (`[rows, n_experts]`, 0 at every expert a row did not select): the routing
///   weights' gradient, which [`router_bwd`] takes;
/// - every bank of `grads` that is `Some` has its experts' weight gradients added into it.
///
/// `gate`, the banks, `shape` and `glu` are the forward's. `sb` is [`GroupedExpertBwdScratch::new_for`] the same spec
/// with at least the forward's capacity. Like the forward this is a plain `Vec<Step>`: no submit, no readback.
#[allow(clippy::too_many_arguments)]
pub fn expert_bwd_grouped_glu(
    g: &Gpu,
    ids: &GroupedExpertBwdIds,
    glu: (&GluSpec, &GluIds),
    shape: &MoeShape,
    gate: &DeviceBuffer,
    d_out: &DeviceBuffer,
    banks: (&DeviceBuffer, Option<&DeviceBuffer>, &DeviceBuffer),
    grads: &GroupedBankGrads,
    saved: &GroupedExpertScratch,
    sb: &GroupedExpertBwdScratch,
    d_gate: Option<&DeviceBuffer>,
    d_x: &DeviceBuffer,
    accumulate: bool,
) -> Vec<Step> {
    expert_bwd_grouped_banks(g, ids, glu, shape, gate, d_out, f32_banks(banks), grads, saved, sb, d_gate, d_x, accumulate)
}

/// [`expert_bwd_grouped_glu`] over banks that may be held as stored ([`GroupedBank::Stored`], [`stored`]): a stored bank is
/// frozen, so its entry of `grads` must be `None`.
#[allow(clippy::too_many_arguments)]
pub fn expert_bwd_grouped_banks(
    g: &Gpu,
    ids: &GroupedExpertBwdIds,
    glu: (&GluSpec, &GluIds),
    shape: &MoeShape,
    gate: &DeviceBuffer,
    d_out: &DeviceBuffer,
    banks: GroupedBanks,
    grads: &GroupedBankGrads,
    saved: &GroupedExpertScratch,
    sb: &GroupedExpertBwdScratch,
    d_gate: Option<&DeviceBuffer>,
    d_x: &DeviceBuffer,
    accumulate: bool,
) -> Vec<Step> {
    let (spec, glu_ids) = glu;
    let (d, ff, e, rows, top_k) = (shape.d_model, shape.moe_ff, shape.n_experts, shape.rows, shape.top_k);
    let compacted = rows * top_k;
    assert_eq!(saved.n_experts, e, "expert_bwd_grouped_glu: the saved forward was built for a different n_experts");
    assert_eq!(saved.fused, spec.is_fused(), "expert_bwd_grouped_glu: the saved forward was built for another gate/up layout");
    assert_eq!(sb.fused, spec.is_fused(), "expert_bwd_grouped_glu: the backward scratch was built for another gate/up layout (GroupedExpertBwdScratch::new_for)");
    assert!(compacted <= saved.cap && compacted <= sb.cap, "expert_bwd_grouped_glu: rows*top_k ({compacted}) exceeds the forward scratch ({}) or the backward scratch ({})", saved.cap, sb.cap);
    assert_eq!(banks.1.is_some(), !spec.is_fused(), "expert_bwd_grouped_glu: the up bank must be present exactly for the separate layout");
    assert!(grads.up.is_none() || !spec.is_fused(), "expert_bwd_grouped_glu: a fused layout has no separate up bank to take a gradient");
    let mut steps = Vec::new();
    if rows == 0 {
        return steps;
    }
    if let Some(d_gate) = d_gate {
        steps.push(g.step(ids.dgate, &[&saved.top_ids, &saved.pos_for_slot, &saved.expert_out, d_out, d_gate], &[rows, d, e, top_k], rows * e));
    }
    steps.push(grouped_dexp(g, ids, shape, gate, &saved.top_ids, &saved.pos_for_slot, d_out, &sb.d_expert_out));
    let layout = GroupLayout { row_start: &saved.row_start, row_count: &saved.row_count, tile_start: &saved.tile_start, experts: e, rows: compacted };
    let work = GroupWork { gate_pre: &saved.gate_pre, up: &saved.up, h: &saved.h, fused: saved.fused };
    let bwd = GroupBwdWork { d_h: &sb.d_h, d_gate_up: &sb.d_gate_up, d_up: &sb.d_up };
    grouped_experts_bwd(g, ids, (spec, glu_ids), (d, ff), &layout, &saved.x_compact, &work, banks, grads, &sb.d_expert_out, &bwd, &sb.d_x_compact, &mut steps);
    steps.push(grouped_dx_sum(g, ids, shape, &saved.top_ids, &saved.pos_for_slot, &sb.d_x_compact, d_x, accumulate));
    steps
}

/// The combine's backward for the expert outputs: `d_expert_out[pos] = gate[r, e] * d_out[r]` at every selected slot.
#[allow(clippy::too_many_arguments)]
fn grouped_dexp(g: &Gpu, ids: &GroupedExpertBwdIds, shape: &MoeShape, gate: &DeviceBuffer, top_ids: &DeviceBuffer, pos_for_slot: &DeviceBuffer, d_out: &DeviceBuffer, d_expert_out: &DeviceBuffer) -> Step {
    let (d, e, rows, top_k) = (shape.d_model, shape.n_experts, shape.rows, shape.top_k);
    g.step(ids.dexp, &[gate, top_ids, pos_for_slot, d_out, d_expert_out], &[rows, d, e, top_k], rows * top_k * d)
}

/// The gather's backward: each token row's input gradient from its compacted rows, written or added into `d_x`.
#[allow(clippy::too_many_arguments)]
fn grouped_dx_sum(g: &Gpu, ids: &GroupedExpertBwdIds, shape: &MoeShape, top_ids: &DeviceBuffer, pos_for_slot: &DeviceBuffer, d_x_compact: &DeviceBuffer, d_x: &DeviceBuffer, accumulate: bool) -> Step {
    let (d, e, rows, top_k) = (shape.d_model, shape.n_experts, shape.rows, shape.top_k);
    g.step(ids.dx_sum, &[top_ids, pos_for_slot, d_x_compact, d_x], &[rows, d, e, top_k, accumulate as u32], rows * d)
}

/// The gradients of a grouped expert pass's intermediate values, sized for the layout's rows.
struct GroupBwdWork<'a> {
    d_h: &'a DeviceBuffer,
    /// `d_gate_pre` (separate) or the fused `[rows, 2 * moe_ff]` gradient.
    d_gate_up: &'a DeviceBuffer,
    /// Separate layout only; bound but never written for a fused one.
    d_up: &'a DeviceBuffer,
}

/// The experts' half of the grouped backward, the reverse of [`grouped_experts`] over the same `layout`: from the
/// unweighted outputs' gradient `d_y` (compacted, `[rows, d_model]`) and the forward's `x_in` and `work`, the compacted
/// input gradient into `dx_out` (written) and, for every bank of `grads` given, the experts' weight gradients (added).
/// The order is [`crate::glu::expert_bwd_glu`]'s: down (dW, then dX), activation, then up (dW, dX written) and gate (dW,
/// dX added) for a separate layout, or the fused bank (dW, dX written).
#[allow(clippy::too_many_arguments)]
fn grouped_experts_bwd(
    g: &Gpu,
    ids: &GroupedExpertBwdIds,
    glu: (&GluSpec, &GluIds),
    dims: (u32, u32),
    layout: &GroupLayout,
    x_in: &DeviceBuffer,
    work: &GroupWork,
    banks: GroupedBanks,
    grads: &GroupedBankGrads,
    d_y: &DeviceBuffer,
    bwd: &GroupBwdWork,
    dx_out: &DeviceBuffer,
    steps: &mut Vec<Step>,
) {
    let (spec, glu_ids) = glu;
    let (d, ff) = dims;
    let (e, compacted) = (layout.experts, layout.rows);
    let fused = spec.is_fused();
    assert!(
        !banks.0.is_f32() || grouped_bank_indexable(e, d, ff, fused),
        "grouped expert backward: a bank of {e} experts of {d} x {ff}{} is past the kernels' 32-bit weight index (2^32 values); bind the bank in pieces (expert-parallel shards, or several grouped dispatches)",
        if fused { " (gate and up fused)" } else { "" }
    );
    let worst_case_tiles = e + compacted.div_ceil(GROUP_GEMM_BM);
    // dx[rows, n] (+)= dy[rows, k] @ W[e] ([k, n] per expert: the forward's [n_fwd = k, k_fwd = n] bank).
    // A stored bank is the forward's `[n_fwd = k, k_fwd = n]` weight held as stored: its product takes the weight's geometry.
    let dx = |w: GroupedBank, dy: &DeviceBuffer, out: &DeviceBuffer, k: u32, n: u32, acc: bool, steps: &mut Vec<Step>| match w {
        GroupedBank::F32(w) => steps.push(g.dispatch(
            ids.gemm_nn,
            &[dy, w, out, layout.row_start, layout.row_count, layout.tile_start],
            &[k, n, e, compacted, acc as u32],
            gpu_core::Dispatch::Workgroups(worst_case_tiles * n.div_ceil(64)),
        )),
        GroupedBank::Stored(bank) => stored::gemm(g, 1, layout, dy, &bank, (n, k), out, acc, ids.gemm_nn, steps),
    };
    // dW[e][n, k] += dy[rows of e, n]^T x[rows of e, k].
    let dw = |grad: &DeviceBuffer, dy: &DeviceBuffer, x: &DeviceBuffer, k: u32, n: u32, steps: &mut Vec<Step>| {
        steps.push(g.step(ids.gemm_dw, &[dy, x, grad, layout.row_start, layout.row_count], &[k, n, e, compacted], e * n.div_ceil(4) * k.div_ceil(4)));
    };
    let (gate_up_all, up_all, down_all) = banks;
    assert!(
        (gate_up_all.is_f32() || grads.gate_up.is_none()) && (up_all.is_none_or(|b| b.is_f32()) || grads.up.is_none()) && (down_all.is_f32() || grads.down.is_none()),
        "grouped expert backward: a bank held as stored is frozen; it takes no weight gradient"
    );
    if let Some(grad) = grads.down {
        dw(grad, d_y, work.h, ff, d, steps);
    }
    dx(down_all, d_y, bwd.d_h, d, ff, false, steps);
    steps.push(glu_act_bwd_step(g, glu_ids, spec, compacted, ff, work.gate_pre, up_all.map(|_| work.up), bwd.d_h, bwd.d_gate_up, bwd.d_up));
    match up_all {
        Some(up_all) => {
            if let Some(grad) = grads.up {
                dw(grad, bwd.d_up, x_in, d, ff, steps);
            }
            dx(up_all, bwd.d_up, dx_out, ff, d, false, steps);
            if let Some(grad) = grads.gate_up {
                dw(grad, bwd.d_gate_up, x_in, d, ff, steps);
            }
            dx(gate_up_all, bwd.d_gate_up, dx_out, ff, d, true, steps);
        }
        None => {
            if let Some(grad) = grads.gate_up {
                dw(grad, bwd.d_gate_up, x_in, d, 2 * ff, steps);
            }
            dx(gate_up_all, bwd.d_gate_up, dx_out, 2 * ff, d, false, steps);
        }
    }
}

#[cfg(test)]
mod grouped_bank_tests {
    /// A DeepSeek-V4.1 expert bank on one device is past the grouped GEMM's 32-bit index; its four-way shard is not.
    #[test]
    fn a_grouped_bank_past_two_to_the_thirty_two_values_is_not_indexable() {
        assert!(!super::grouped_bank_indexable(384, 5120, 2304, false));
        assert!(super::grouped_bank_indexable(96, 5120, 2304, false));
        assert!(!super::grouped_bank_indexable(192, 5120, 2304, true), "fused gate and up double the bank");
        assert!(super::grouped_bank_indexable(1, 65536, 65536, false), "exactly 2^32 values still index");
    }
}
