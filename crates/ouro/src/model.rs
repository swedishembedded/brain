// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements looped-transformer execution - one shared
// stack run for a configurable number of passes with per-pass readouts - for
// its clients. If your team needs expertise in recurrent-depth inference or in
// training through repeated uses of the same weights then you can procure our
// services by sending an email to info@swedishembedded.com.

//! Ouro's execution graph.
//!
//! One forward runs the shared layer stack `total_ut_steps` times over the
//! whole sequence. Every pass is a full causal transformer pass over the same
//! weights; pass `p > 0` starts from pass `p-1`'s **normed** output (the
//! reference reassigns `hidden_states = norm(hidden_states)` at the end of
//! every pass), and each pass ends with the final RMSNorm plus the exit gate.
//!
//! Inference selects one pass - by step, or by the cumulative exit mass
//! crossing `early_exit_threshold`. Training follows the released objective:
//! every pass's cross-entropy is weighted by that pass's exit probability and
//! the weighted rows are summed, so the one shared parameter set accumulates
//! the gradient of every use.
//!
//! Boundary residuals are kept per `(pass, layer)` - `T · L + 1` buffers - so
//! the parity taps can hand back any pass's residual stream and the backward
//! pass rebuilds a layer from its input.

use std::cell::{Cell, RefCell};

use gpu_core::provider::library::GemmPrecision;
use gpu_core::{BufUsage, DeviceBuffer, Gpu, Step};
use model::block::{self, FlashGqaIds, Gqa, KernelIds};
use model::looped::VisitPlan;
use model::ops::{Ops, Weight};
use model::saved::{Residuals, SavedFormat, SavedPolicy};
use model::streamed::{LayeredPass, RevisitingPass, StreamedStore};
use model::segmented::SegmentedPass;
use paramstore::ParamStore;

use crate::config::OuroConfig;

/// Cross-entropy ignore index (unsupervised positions).
pub const IGNORE: u32 = 0xFFFF_FFFF;

// Slots the decode engine composes its own graph from.
pub(crate) const EMBED_ID: usize = EMBED;
pub(crate) const MATMUL_ID: usize = MATMUL;
pub(crate) const ADD2_ID: usize = ADD2;
pub(crate) const BIAS_ADD_ID: usize = BIAS_ADD;
pub(crate) const ROPE_AT_ID: usize = ROPE_AT;
pub(crate) const FLASH_GQA_ID: usize = FLASH_GQA_FWD;

// ---- kernel indices (order matches PIPELINES) ----
const EMBED: usize = 0;
const MATMUL: usize = 1;
const RMSNORM: usize = 2;
const RMS_INV: usize = 3;
const RMSNORM_DX: usize = 4;
const RMSNORM_DW: usize = 5;
const ROPE: usize = 6;
const ROPE_BWD: usize = 7;
const GQA_SCORES: usize = 8;
const ATTN_SOFTMAX: usize = 9;
const GQA_APPLY: usize = 10;
const GQA_DSCORES: usize = 11;
const GQA_DV: usize = 12;
const GQA_DQ: usize = 13;
const GQA_DK: usize = 14;
const SILU_MUL: usize = 15;
const SILU_DA: usize = 16;
const SILU_DB: usize = 17;
const ADD2: usize = 18;
const BIAS_ADD: usize = 19;
const CE_VALUE: usize = 20;
// Its slot is held so the later ones keep their positions; the product runs through `Ops` (or, for the
// gradient, the two-stage kernels) and only `kernel_slots_match_the_pipeline_list` names it.
#[allow(dead_code)]
const CE_GRAD: usize = 21;
// Its slot is held so the later ones keep their positions; the product runs through `Ops` (or, for the
// gradient, the two-stage kernels) and only `kernel_slots_match_the_pipeline_list` names it.
#[allow(dead_code)]
const MATMUL_DX: usize = 22;
// Its slot is held so the later ones keep their positions; the product runs through `Ops` (or, for the
// gradient, the two-stage kernels) and only `kernel_slots_match_the_pipeline_list` names it.
#[allow(dead_code)]
const MATMUL_DW: usize = 23;
const EMB_BWD: usize = 24;
const ADAMW: usize = 25;
const GRADNORM_SQ: usize = 26;
const GRAD_SCALE: usize = 27;
const CLIP_COEF: usize = 28;
const GRAD_SCALE_BUF: usize = 29;
const SCALE_ROW: usize = 30;
const AXPY: usize = 31;
const BIAS_GRAD: usize = 32;
const KV_APPEND: usize = 33;
const ATTN_DECODE_SCORES: usize = 34;
const DECODE_SOFTMAX: usize = 35;
const ATTN_DECODE_APPLY: usize = 36;
const ROPE_AT: usize = 37;
const PAGED_KV_APPEND_BATCHED: usize = 38;
const PAGED_DECODE_SCORES_BATCHED: usize = 39;
const DECODE_SOFTMAX_BATCHED: usize = 40;
const PAGED_DECODE_APPLY_BATCHED: usize = 41;
const FLASH_GQA_FWD: usize = 42;

/// Kernels resolved by name, past the hand-numbered [`PIPELINES`]: the training attention's flash backward and the
/// two-stage cross-entropy gradient.
const FLASH_GQA_BWD_DQ: &str = "flash_attn_causal_gqa_bwd_dq";
const FLASH_GQA_BWD_DKV: &str = "flash_attn_causal_gqa_bwd_dkv";
const CE_STATS: &str = "ce_stats";
const CE_GRAD_STATS: &str = "ce_grad_stats";

/// Every kernel a training or inference build compiles: [`PIPELINES`] (whose positions the constants above name),
/// then what the shared GEMM facade ([`model::ops::Ops`]), the device optimizer, the flash backward and the two-stage
/// cross-entropy gradient resolve by name, each name once.
pub fn pipelines() -> &'static [(&'static str, &'static str)] {
    static LIST: std::sync::OnceLock<Vec<(&'static str, &'static str)>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        let mut v = optim::with_moment_kernels(PIPELINES);
        let extra = [
            (FLASH_GQA_BWD_DQ, kernels::FLASH_ATTN_CAUSAL_GQA_BWD_DQ),
            (FLASH_GQA_BWD_DKV, kernels::FLASH_ATTN_CAUSAL_GQA_BWD_DKV),
            (CE_STATS, kernels::CE_STATS),
            (CE_GRAD_STATS, kernels::CE_GRAD_STATS),
            ("rmsnorm_dw_part", kernels::RMSNORM_DW_PART),
            ("rmsnorm_dw_sum", kernels::RMSNORM_DW_SUM),
        ];
        model::ops::extend_kernel_list(&mut v, model::ops::kernel_list());
        model::ops::extend_kernel_list(&mut v, &extra);
        model::ops::extend_kernel_list(&mut v, transitions::KERNELS);
        v
    })
}

pub const PIPELINES: &[(&str, &str)] = &[
    ("embed", kernels::EMBED),
    ("matmul", kernels::MATMUL),
    ("rmsnorm", kernels::RMSNORM),
    ("rms_inv", kernels::RMS_INV),
    ("rmsnorm_dx", kernels::RMSNORM_DX),
    ("rmsnorm_dw", kernels::RMSNORM_DW),
    ("rope_base", kernels::ROPE_BASE),
    ("rope_base_bwd", kernels::ROPE_BASE_BWD),
    ("gqa_scores", kernels::GQA_SCORES),
    ("attn_softmax", kernels::ATTN_SOFTMAX),
    ("gqa_apply", kernels::GQA_APPLY),
    ("gqa_bwd_dscores", kernels::GQA_BWD_DSCORES),
    ("gqa_bwd_dv", kernels::GQA_BWD_DV),
    ("gqa_bwd_dq", kernels::GQA_BWD_DQ),
    ("gqa_bwd_dk", kernels::GQA_BWD_DK),
    ("silu_mul", kernels::SILU_MUL),
    ("silu_bwd_da", kernels::SILU_BWD_DA),
    ("silu_bwd_db", kernels::SILU_BWD_DB),
    ("add2", kernels::ADD2),
    ("bias_add", kernels::BIAS_ADD),
    ("ce_value", kernels::CE_VALUE_MASKED),
    ("ce_grad", kernels::CE_GRAD_MASKED),
    ("matmul_dx", kernels::MATMUL_DX),
    ("matmul_dw", kernels::MATMUL_DW),
    ("emb_bwd", kernels::EMB_BWD),
    ("adamw", kernels::ADAMW),
    ("gradnorm_sq", kernels::GRADNORM_SQ),
    ("grad_scale", kernels::GRAD_SCALE),
    ("clip_coef", kernels::CLIP_COEF),
    ("grad_scale_buf", kernels::GRAD_SCALE_BUF),
    ("scale_row", kernels::SCALE_ROW),
    ("axpy", kernels::AXPY),
    ("bias_grad", kernels::BIAS_GRAD),
    ("kv_append", kernels::KV_APPEND),
    ("attn_decode_scores", kernels::ATTN_DECODE_SCORES),
    ("decode_softmax", kernels::DECODE_SOFTMAX),
    ("attn_decode_apply", kernels::ATTN_DECODE_APPLY),
    ("rope_at", kernels::ROPE_AT),
    ("paged_kv_append_batched", kernels::PAGED_KV_APPEND_BATCHED),
    ("paged_decode_scores_batched", kernels::PAGED_DECODE_SCORES_BATCHED),
    ("decode_softmax_batched", kernels::DECODE_SOFTMAX_BATCHED),
    ("paged_decode_apply_batched", kernels::PAGED_DECODE_APPLY_BATCHED),
    ("flash_attn_causal_gqa", kernels::FLASH_ATTN_CAUSAL_GQA),
    // Narrow boundary residuals (`model::saved::Residuals`), resolved by name.
    ("pack_bf16", kernels::PACK_BF16),
    ("unpack_bf16", kernels::UNPACK_BF16),
    ("pack_fp8_rows", kernels::PACK_FP8_ROWS),
    ("unpack_fp8_rows", kernels::UNPACK_FP8_ROWS),
    // A layer-streamed full fine-tune's device side (`model::ops::store_device_kernels`), resolved by name.
    ("copy_cols", kernels::COPY_COLS),
    ("gradnorm_part", kernels::GRADNORM_PART),
    ("gradnorm_part_bf16", kernels::GRADNORM_PART_BF16),
];

pub(crate) fn decode_batched_ids() -> block::GqaDecodeBatchedIds {
    block::GqaDecodeBatchedIds {
        kv_append_batched: PAGED_KV_APPEND_BATCHED,
        scores_batched: PAGED_DECODE_SCORES_BATCHED,
        softmax_batched: DECODE_SOFTMAX_BATCHED,
        apply_batched: PAGED_DECODE_APPLY_BATCHED,
    }
}

pub(crate) fn decode_ids() -> block::GqaDecodeIds {
    block::GqaDecodeIds {
        kv_append: KV_APPEND,
        attn_decode_scores: ATTN_DECODE_SCORES,
        decode_softmax: DECODE_SOFTMAX,
        attn_decode_apply: ATTN_DECODE_APPLY,
    }
}

pub(crate) fn kernel_ids() -> KernelIds {
    ids()
}

fn ids() -> KernelIds {
    KernelIds {
        rmsnorm: RMSNORM,
        rms_inv: RMS_INV,
        rmsnorm_dx: RMSNORM_DX,
        rmsnorm_dw: RMSNORM_DW,
        rope: ROPE,
        rope_bwd: ROPE_BWD,
        gqa_scores: GQA_SCORES,
        gqa_apply: GQA_APPLY,
        attn_softmax: ATTN_SOFTMAX,
        gqa_dscores: GQA_DSCORES,
        gqa_dv: GQA_DV,
        gqa_dq: GQA_DQ,
        gqa_dk: GQA_DK,
        silu_mul: SILU_MUL,
        silu_da: SILU_DA,
        silu_db: SILU_DB,
        rmsnorm_rows: block::UNREGISTERED,
        rmsnorm_dx_rows: block::UNREGISTERED,
    }
}

/// Per-layer forward scratch. Reused by every layer and every pass: a layer
/// consumes its input boundary residual and produces the next one, so internal
/// activations are dead as soon as the next layer starts. The backward pass
/// rebuilds each layer from its boundary residual before differentiating it.
struct Scratch {
    xn1: DeviceBuffer,
    q: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    ctx: DeviceBuffer,
    proj: DeviceBuffer,
    xn1_2: DeviceBuffer,
    xmid: DeviceBuffer,
    xn2: DeviceBuffer,
    gate_pre: DeviceBuffer,
    up: DeviceBuffer,
    mlp_h: DeviceBuffer,
    mlp_out: DeviceBuffer,
    xn2_2: DeviceBuffer,
    scores: DeviceBuffer,
    probs: DeviceBuffer,
}

/// Backward scratch (training builds only).
struct Grad {
    /// `T * L + 1` boundary gradients, `[n, d]` each.
    dres: Vec<DeviceBuffer>,
    /// `T` pass-output gradients, `[n, d]` each; the head writes it first and
    /// the next pass's first layer accumulates into it.
    dhs: Vec<DeviceBuffer>,
    /// `T` per-row exit probabilities used to weight each pass's CE gradient.
    exit_scale: Vec<DeviceBuffer>,
    /// `T` per-row gate-logit gradients (the last pass's gate is unused by the
    /// released objective, so its entry stays zero).
    gate_grad: Vec<DeviceBuffer>,
    dlogits: DeviceBuffer,
    dlogits_scaled: DeviceBuffer,
    rms_inv: DeviceBuffer,
    d_scores: DeviceBuffer,
    d_xmid: DeviceBuffer,
    d_tmp: DeviceBuffer,
    d_tmp2: DeviceBuffer,
    d_mlp_out: DeviceBuffer,
    d_mlp_h: DeviceBuffer,
    d_gate_pre: DeviceBuffer,
    d_up: DeviceBuffer,
    d_xn2: DeviceBuffer,
    d_proj: DeviceBuffer,
    d_xn1: DeviceBuffer,
    d_in: DeviceBuffer,
    d_ctx: DeviceBuffer,
    d_q: DeviceBuffer,
    d_k: DeviceBuffer,
    d_v: DeviceBuffer,
}

pub struct Ouro {
    pub gpu: Gpu,
    pub cfg: OuroConfig,
    pub ps: ParamStore,
    /// The shared GEMM facade every linear runs through: the vendor library's tensor-core products where the device
    /// has them and the precision allows ([`GemmPrecision`]), the WGSL kernels otherwise.
    ops: Ops,
    /// The flash attention trio (no `[t, t]` scores) where the device runs it, `None` for the materialized chain.
    flash: Option<FlashGqaIds>,
    /// Per-row log-sum-exp the flash forward leaves for its backward, `[b, n_heads, t]`, and the backward's
    /// `rowsum(dO·O)`.
    lse: DeviceBuffer,
    dsum: DeviceBuffer,
    /// Per-row softmax statistics of one pass's logits, `[rows, 2]` (the two-stage cross-entropy gradient).
    ce_stats: DeviceBuffer,
    ce_stats_k: usize,
    ce_grad_stats_k: usize,
    b: u32,
    t: u32,
    train: bool,
    count: Cell<f32>,
    /// Which rows the batch supervises (a target other than [`IGNORE`]): the rows the exit-entropy term counts.
    supervised: RefCell<Vec<bool>>,
    /// The weight of the exit-distribution entropy in the objective ([`model::Model::set_exit_entropy`]); 0: off.
    exit_entropy: Cell<f32>,

    /// Which layer runs at each logical depth: the whole stack, once per pass.
    plan: VisitPlan,
    tokens: DeviceBuffer,
    targets: DeviceBuffer,
    /// One boundary residual per visit plus the last output (`T * L + 1`), `[n, d]` each.
    res: Residuals,
    /// `T` pass outputs: the final-normed hidden state each pass ends on.
    hs: Vec<DeviceBuffer>,
    /// `T` exit-gate logits, `[n]` each (pre-sigmoid).
    gates: Vec<DeviceBuffer>,
    /// Logit buffers: `T` in training (every pass's loss is needed at once),
    /// one reused buffer in inference (only the selected pass is read).
    logits: Vec<DeviceBuffer>,
    /// Per-pass CE rows (training only).
    ce_rows: Vec<DeviceBuffer>,

    scratch: Scratch,
    grad: Option<Grad>,
    /// Trunk: embed once, then every pass of the shared stack plus its gate.
    trunk: SegmentedPass,
    /// One LM-head matmul per pass.
    heads: Vec<Vec<Step>>,
    /// Training forward: trunk + every pass's head + its CE rows.
    fwd_steps: SegmentedPass,
    /// Training backward: weighted head gradients, then the stack in reverse.
    bwd_steps: SegmentedPass,
    /// The per-layer tensors held in a device window of layers, when the run streams them
    /// ([`model::Model::set_resident`]); `None` keeps every layer in the store. Each layer runs once in every pass, so
    /// its gradient is carried between its visits and it is updated once the backward is complete.
    streamed: Option<StreamedStore>,
    /// A streamed build runs its backward inside the update: set by `backward`, taken by `adamw_step`.
    backward_pending: Cell<bool>,
    /// Runtime CE-gradient uniform (`[rows, vocab, ignore, count]`).
    ce_grad_uniform: DeviceBuffer,
    opt: Option<optim::Optim>,
    /// Last pass selection made by the inference forward, per row.
    exit: Cell<Vec<u32>>,
    /// Per-pass gate-logit gradients computed by the training forward and
    /// written to the device by `backward`.
    dgate: RefCell<Vec<Vec<f32>>>,
    /// Cross-loop KV memory ([`model::looped::LoopMemory::SameLayer`]); `None` under the released plan.
    memory: Option<LoopKv>,
    /// Auxiliary objective terms beside the exit-weighted loss (`Ouro::set_objectives_with`); `None` trains that loss.
    objectives: Option<RefCell<objectives::ObjectiveRun>>,
    /// HelixLoop loop transition blocks at every pass's exit ([`OuroConfig::loop_transition_rank`]); `None` runs the
    /// passes back to back as the released model does.
    transitions: Option<transitions::Transitions>,
}

/// [`Ouro::read_last_attention`]'s tap: rotated queries and context `[n, q_dim]`, and per attended source (remembered
/// slots in forward order, then the visit's own) its rotated keys and values `[n, kv_dim]`.
#[derive(Clone, Debug)]
pub struct LastAttention {
    pub q: Vec<f32>,
    pub ctx: Vec<f32>,
    pub sources: Vec<(Vec<f32>, Vec<f32>)>,
}

/// The state of cross-loop KV memory. Every visit keeps its rotated keys and values in its slot; a visit that
/// remembers `M` earlier slots attends over `S = M + 1` sources as ONE causal attention over an interleaved sequence of
/// `S t` rows: key `(m, j)` sits at row `j S + m` (its own source last) and the query of position `i` at row
/// `i S + S - 1`, so the causal mask `j S + m <= i S + S - 1` is exactly `j <= i` for every source. The other query
/// rows are copies whose output is dropped and whose gradient is zero. The interleave and the gathers are `copy_cols`;
/// the attention is the materialized `gqa_fwd`/`gqa_bwd` pair over the interleaved rows.
struct LoopKv {
    /// `copy_cols`, resolved by name.
    copy_cols: usize,
    /// Per slot, the visit's rotated keys and values, `[n, hkv]`.
    k: Vec<DeviceBuffer>,
    v: Vec<DeviceBuffer>,
    /// The interleaved queries, keys, values and context, sized for the most sources a visit reads.
    q_x: DeviceBuffer,
    k_x: DeviceBuffer,
    v_x: DeviceBuffer,
    ctx_x: DeviceBuffer,
    scores: DeviceBuffer,
    probs: DeviceBuffer,
    grad: Option<LoopKvGrad>,
}

/// The backward's share of [`LoopKv`].
struct LoopKvGrad {
    /// Per slot, the gradient later visits sent to its keys and values, accumulated over the backward (cleared before
    /// every backward).
    dk: Vec<DeviceBuffer>,
    dv: Vec<DeviceBuffer>,
    /// Per source count `S` (index `S - 2`), the interleaved context gradient: written only at the rows a query reads
    /// out, zero everywhere else for the build's life.
    d_ctx_x: Vec<DeviceBuffer>,
    dq_x: DeviceBuffer,
    dk_x: DeviceBuffer,
    dv_x: DeviceBuffer,
    d_scores: DeviceBuffer,
    /// One source's gathered key or value gradient before it is added to its slot.
    tmp: DeviceBuffer,
}

mod objectives;
pub(crate) mod transitions;

impl Ouro {
    /// Frozen-weight model over a checkpoint source (a brain checkpoint, an HF
    /// directory source, or an in-memory init map).
    pub fn new_inference(cfg: OuroConfig, b: u32, t: u32, src: &dyn checkpoint::TensorSource) -> Ouro {
        Ouro::build(cfg, b, t, src, false, None, GemmPrecision::Fp32Reference, None).unwrap_or_else(|e| panic!("ouro: {e}"))
    }

    /// Trainable model: weights, gradients and AdamW moments for every
    /// parameter, plus the backward graph.
    /// The products run in exact fp32 ([`GemmPrecision::Fp32Reference`]): what gradient checks and parity gates are
    /// stated against. A training run takes [`Ouro::new_train_with`] and the run's own precision.
    pub fn new_train(cfg: OuroConfig, b: u32, t: u32, init: &dyn checkpoint::TensorSource) -> Ouro {
        Ouro::new_train_with(cfg, b, t, init, GemmPrecision::Fp32Reference)
    }

    /// [`Ouro::new_train`] with the products at `gemm` ([`GemmPrecision::Auto`]: tensor cores where the device has
    /// them, the flash attention's fp16 tensor-core kernels included).
    pub fn new_train_with(cfg: OuroConfig, b: u32, t: u32, init: &dyn checkpoint::TensorSource, gemm: GemmPrecision) -> Ouro {
        Ouro::build(cfg, b, t, init, true, None, gemm, None).unwrap_or_else(|e| panic!("ouro: {e}"))
    }

    /// A training build forced to stop after `passes` loops (loop forcing, [`VisitPlan::forced`]): the first `passes`
    /// passes run, the exit distribution is over them (the last takes the remaining mass), and every per-pass buffer
    /// (hidden states, gates, logits, losses, their gradients) is sized for `passes`, not `total_ut_steps`. Refuses
    /// `passes` outside `1..=total_ut_steps` by name.
    pub fn new_train_forced(cfg: OuroConfig, b: u32, t: u32, init: &dyn checkpoint::TensorSource, passes: u32) -> Result<Ouro, String> {
        Ouro::new_train_forced_with(cfg, b, t, init, GemmPrecision::Fp32Reference, passes)
    }

    /// [`Ouro::new_train_forced`] with the products at `gemm`, as [`Ouro::new_train_with`] takes them: what a training
    /// run forced to `passes` loops ([`model::FitOpts::loop_passes`]) builds.
    pub fn new_train_forced_with(cfg: OuroConfig, b: u32, t: u32, init: &dyn checkpoint::TensorSource, gemm: GemmPrecision, passes: u32) -> Result<Ouro, String> {
        Ouro::build(cfg, b, t, init, true, None, gemm, Some(passes))
    }

    /// A training build whose per-layer tensors stream through a device window under `resident` from the start (see
    /// [`model::streamed`]): they are read from `src` into the window's host state and never all reach the device, so
    /// a model larger than it trains. The embedding, the head, the final norm and the exit gate load as usual.
    pub fn new_resident_on(cfg: OuroConfig, b: u32, t: u32, src: &dyn checkpoint::TensorSource, resident: &model::resident_ft::ResidentFtConfig) -> Result<Ouro, String> {
        Ouro::build(cfg, b, t, src, true, Some(resident), GemmPrecision::Fp32Reference, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn build(cfg: OuroConfig, b: u32, t: u32, src: &dyn checkpoint::TensorSource, train: bool, resident: Option<&model::resident_ft::ResidentFtConfig>, gemm: GemmPrecision, forced: Option<u32>) -> Result<Ouro, String> {
        cfg.validate().expect("ouro config");
        assert!(t <= cfg.block_size, "sequence {t} exceeds positional capacity {}", cfg.block_size);
        assert!(b > 0 && t > 0);
        if resident.is_some() && !train {
            return Err("ouro: only a training build streams its layers".into());
        }

        let gpu = Gpu::new(pipelines());
        let mut ops = Ops::new(gpu.share())?;
        ops.set_gemm_precision(gemm);
        let flash = FlashGqaIds { fwd: FLASH_GQA_FWD, bwd_dq: named(&gpu, FLASH_GQA_BWD_DQ)?, bwd_dkv: named(&gpu, FLASH_GQA_BWD_DKV)?, native: !ops.tensor_gemm().is_reference_pinned() }.for_training(&gpu, cfg.head_dim, t);
        let (ce_stats_k, ce_grad_stats_k) = (named(&gpu, CE_STATS)?, named(&gpu, CE_GRAD_STATS)?);
        let layer_of = |name: &str| model::streamed::blocks_layer(name);
        let roles = cfg
            .param_list()
            .into_iter()
            .map(|(n, c)| {
                let role = if !train {
                    paramstore::Role::Frozen
                } else if resident.is_some() && layer_of(&n).is_some() {
                    paramstore::Role::Streamed
                } else {
                    paramstore::Role::Trainable
                };
                (n, c, role)
            })
            .collect();
        let mut ps = ParamStore::new_with_roles_src(&gpu, roles, src);
        let streamed = resident.map(|r| StreamedStore::attach(&gpu, &mut ps, r.clone(), src, &layer_of)).transpose()?;
        let opt = train.then(|| optim::Optim::new(ADAMW, GRADNORM_SQ, GRAD_SCALE, CLIP_COEF, GRAD_SCALE_BUF));

        let n = (b * t) as u64;
        let d = cfg.d_model as u64;
        let ff = cfg.d_ff as u64;
        let v = cfg.vocab as u64;
        let hq = cfg.q_dim() as u64;
        let hkv = cfg.kv_dim() as u64;
        let st = |x: u64| gpu.storage(x);

        let tokens = gpu.buffer("tokens", n * 4, BufUsage::STORAGE | BufUsage::COPY_DST);
        let targets = gpu.buffer("targets", n * 4, BufUsage::STORAGE | BufUsage::COPY_DST);
        // A forced training build runs the first `forced` passes only ([`VisitPlan::forced`]), with every per-pass
        // buffer sized for them.
        let plan = match forced {
            None => cfg.visit_plan()?,
            Some(_) if !train => return Err("ouro: loop forcing is a training build's; an inference build runs every pass and selects its exit".into()),
            Some(p) => cfg.visit_plan()?.forced(p as usize).map_err(|e| format!("ouro: {e}"))?,
        };
        let passes = plan.shape().passes as u32;
        let boundaries = plan.boundaries();
        let res = Residuals::new((0..boundaries).map(|_| st(n * d)).collect(), 0..boundaries);
        let hs = (0..passes).map(|_| st(n * d)).collect::<Vec<_>>();
        let gates = (0..passes).map(|_| st(n)).collect::<Vec<_>>();
        let logits = if train {
            (0..passes).map(|_| st(n * v)).collect()
        } else {
            vec![st(n * v)]
        };
        let ce_rows = if train {
            (0..passes).map(|_| st(n)).collect()
        } else {
            Vec::new()
        };

        // The flash trio never materializes the `[b, h, t, t]` scores: they are allocated only for the chain.
        let bht2 = if flash.is_some() { 1 } else { (b as u64) * cfg.n_heads as u64 * (t as u64) * (t as u64) };
        assert!(bht2 <= u32::MAX as u64, "materialized attention exceeds u32 index space");
        let scratch = Scratch {
            xn1: st(n * d),
            q: st(n * hq),
            k: st(n * hkv),
            v: st(n * hkv),
            ctx: st(n * hq),
            proj: st(n * d),
            xn1_2: st(n * d),
            xmid: st(n * d),
            xn2: st(n * d),
            gate_pre: st(n * ff),
            up: st(n * ff),
            mlp_h: st(n * ff),
            mlp_out: st(n * d),
            xn2_2: st(n * d),
            scores: st(bht2),
            probs: st(bht2),
        };

        let grad = train.then(|| Grad {
            dres: (0..boundaries).map(|_| st(n * d)).collect(),
            dhs: (0..passes).map(|_| st(n * d)).collect(),
            exit_scale: (0..passes).map(|_| st(n)).collect(),
            gate_grad: (0..passes).map(|_| st(n)).collect(),
            dlogits: st(n * v),
            dlogits_scaled: st(n * v),
            rms_inv: st(n),
            d_scores: st(bht2),
            d_xmid: st(n * d),
            d_tmp: st(n * d),
            d_tmp2: st(n * d),
            d_mlp_out: st(n * d),
            d_mlp_h: st(n * ff),
            d_gate_pre: st(n * ff),
            d_up: st(n * ff),
            d_xn2: st(n * d),
            d_proj: st(n * d),
            d_xn1: st(n * d),
            d_in: st(n * d),
            d_ctx: st(n * hq),
            d_q: st(n * hq),
            d_k: st(n * hkv),
            d_v: st(n * hkv),
        });

        let memory = (plan.loop_memory() == model::looped::LoopMemory::SameLayer)
            .then(|| -> Result<LoopKv, String> {
                if resident.is_some() {
                    return Err("ouro: cross-loop KV memory is not implemented for a layer-streamed build".into());
                }
                let sources = (0..plan.len()).map(|i| plan.memory_slots(i).len() + 1).max().unwrap_or(1) as u64;
                let sx = sources * (t as u64);
                let wide = (b as u64) * cfg.n_heads as u64 * sx * sx;
                assert!(wide <= u32::MAX as u64, "interleaved cross-loop attention exceeds u32 index space");
                let grad = train.then(|| LoopKvGrad {
                    dk: (0..plan.slots()).map(|_| st(n * hkv)).collect(),
                    dv: (0..plan.slots()).map(|_| st(n * hkv)).collect(),
                    d_ctx_x: (2..=sources).map(|s| st(n * s * hq)).collect(),
                    dq_x: st(n * sources * hq),
                    dk_x: st(n * sources * hkv),
                    dv_x: st(n * sources * hkv),
                    d_scores: st(wide),
                    tmp: st(n * hkv),
                });
                Ok(LoopKv {
                    copy_cols: named(&gpu, "copy_cols")?,
                    k: (0..plan.slots()).map(|_| st(n * hkv)).collect(),
                    v: (0..plan.slots()).map(|_| st(n * hkv)).collect(),
                    q_x: st(n * sources * hq),
                    k_x: st(n * sources * hkv),
                    v_x: st(n * sources * hkv),
                    ctx_x: st(n * sources * hq),
                    scores: st(wide),
                    probs: st(wide),
                    grad,
                })
            })
            .transpose()?;
        let transitions = match cfg.transition_shape() {
            None => None,
            Some(_) if resident.is_some() => return Err("ouro: loop transition blocks are not implemented for a layer-streamed build".into()),
            Some(shape) => Some(transitions::Transitions::new(&gpu, shape, b * t, passes as usize, train)?),
        };
        let ce_grad_uniform = gpu.uniform_dynamic(4);
        let (lse, dsum) = (st(b as u64 * cfg.n_heads as u64 * t as u64), st(b as u64 * cfg.n_heads as u64 * t as u64));
        let ce_stats = st(2 * n);
        let mut m = Ouro {
            gpu,
            cfg: cfg.clone(),
            ps,
            ops,
            flash,
            lse,
            dsum,
            ce_stats,
            ce_stats_k,
            ce_grad_stats_k,
            b,
            t,
            train,
            count: Cell::new(1.0),
            supervised: RefCell::new(Vec::new()),
            exit_entropy: Cell::new(0.0),
            plan,
            tokens,
            targets,
            res,
            hs,
            gates,
            logits,
            ce_rows,
            scratch,
            grad,
            trunk: SegmentedPass::default(),
            heads: Vec::new(),
            fwd_steps: SegmentedPass::default(),
            bwd_steps: SegmentedPass::default(),
            streamed,
            backward_pending: Cell::new(false),
            ce_grad_uniform,
            opt,
            exit: Cell::new(vec![0; b as usize]),
            dgate: RefCell::new(Vec::new()),
            memory,
            objectives: None,
            transitions,
        };
        m.trunk = m.trunk_steps();
        m.heads = (0..passes).map(|p| m.head_steps(p as usize)).collect();
        if train {
            m.fwd_steps = m.training_forward_steps();
            m.bwd_steps = m.training_backward_steps();
        }
        Ok(m)
    }

    pub fn batch(&self) -> u32 {
        self.b
    }
    pub fn seq(&self) -> u32 {
        self.t
    }
    /// The passes this build runs: `total_ut_steps`, or fewer on a forced training build ([`Ouro::new_train_forced`]).
    pub fn steps(&self) -> u32 {
        self.passes()
    }

    fn passes(&self) -> u32 {
        self.plan.shape().passes as u32
    }

    /// Which layer runs at each logical depth (and in which KV slot).
    pub fn plan(&self) -> &VisitPlan {
        &self.plan
    }
    pub fn is_training(&self) -> bool {
        self.train
    }
    fn rows(&self) -> u32 {
        self.b * self.t
    }
    fn k(&self) -> KernelIds {
        ids()
    }

    /// Upload token ids for the next forward.
    pub fn set_tokens(&self, tokens: &[u32]) {
        assert_eq!(tokens.len(), self.rows() as usize, "tokens must be b*t");
        self.gpu.write(&self.tokens, bytemuck::cast_slice(tokens));
    }

    /// Upload a causal-LM batch (`targets` predict the next token; `IGNORE`
    /// masks a row).
    pub fn set_tokens_targets(&self, tokens: &[u32], targets: &[u32]) {
        assert_eq!(tokens.len(), self.rows() as usize, "tokens must be b*t");
        assert_eq!(targets.len(), self.rows() as usize, "targets must be b*t");
        self.gpu.write(&self.tokens, bytemuck::cast_slice(tokens));
        self.gpu.write(&self.targets, bytemuck::cast_slice(targets));
        let count = targets.iter().filter(|v| **v != IGNORE).count();
        self.count.set(count.max(1) as f32);
        *self.supervised.borrow_mut() = targets.iter().map(|v| *v != IGNORE).collect();
    }

    /// `y = x · Wᵀ` for the store's fp32 weight `w` (`[n, k]`) over `m` rows, through the shared GEMM facade.
    #[allow(clippy::too_many_arguments)]
    fn linear(&self, steps: &mut Vec<Step>, x: &DeviceBuffer, w: &str, y: &DeviceBuffer, m: u32, k: u32, n: u32) {
        let weight = Weight::dense_f32(self.ps.w(w).clone(), n, k);
        self.ops.matmul(steps, &weight, &self.ops.act_f32(x, 0, m, k), y, 0);
    }

    /// `dx (+)= dy · W` for the store's weight `w` (`[n, k]`).
    #[allow(clippy::too_many_arguments)]
    fn linear_dx(&self, steps: &mut Vec<Step>, dy: &DeviceBuffer, w: &str, dx: &DeviceBuffer, m: u32, k: u32, n: u32, accumulate: bool) {
        self.ops.matmul_dx(steps, &Weight::dense_f32(self.ps.w(w).clone(), n, k), dy, m, dx, accumulate);
    }

    /// `dW += dyᵀ · x` into the store's gradient of `w` (`[n, k]`).
    #[allow(clippy::too_many_arguments)]
    fn linear_dw(&self, steps: &mut Vec<Step>, dy: &DeviceBuffer, x: &DeviceBuffer, w: &str, m: u32, k: u32, n: u32) {
        self.ops.matmul_dw(steps, x, dy, m, n, k, self.ps.g(w));
    }

    /// One layer of the shared stack: sandwich RMSNorm, MHA with half-split
    /// RoPE, SwiGLU, two residual adds. Writes `h_out` and fills the reusable
    /// scratch the backward pass will differentiate.
    fn layer_steps_into(&self, steps: &mut Vec<Step>, l: usize, h_in: &DeviceBuffer, h_out: &DeviceBuffer, kv: Option<(&DeviceBuffer, &DeviceBuffer)>, visit: Option<usize>) {
        let cfg = &self.cfg;
        let ids = self.k();
        let n = self.rows();
        let (d, ff) = (cfg.d_model, cfg.d_ff);
        let (hq, hkv, nh, nkv, hd) = (cfg.q_dim(), cfg.kv_dim(), cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
        let s = &self.scratch;
        let ga = Gqa { b: self.b, t: self.t, n_heads: nh, n_kv_heads: nkv, head_dim: hd };

        steps.push(block::rmsnorm_fwd(&self.gpu, &ids, h_in, self.ps.w(&format!("blocks.{l}.ln1.weight")), &s.xn1, d, n, cfg.norm_eps));
        self.linear(steps, &s.xn1, &format!("blocks.{l}.attn.wq.weight"), &s.q, n, d, hq);
        self.linear(steps, &s.xn1, &format!("blocks.{l}.attn.wk.weight"), &s.k, n, d, hkv);
        self.linear(steps, &s.xn1, &format!("blocks.{l}.attn.wv.weight"), &s.v, n, d, hkv);
        steps.push(block::rope_fwd(&self.gpu, &ids, &s.q, n, nh, hd, hq, self.t, cfg.rope_theta));
        steps.push(block::rope_fwd(&self.gpu, &ids, &s.k, n, nkv, hd, hkv, self.t, cfg.rope_theta));
        if let Some((kc, vc)) = kv {
            steps.push(block::kv_cache_fill(&self.gpu, KV_APPEND, &s.k, kc, n, nkv, hd));
            steps.push(block::kv_cache_fill(&self.gpu, KV_APPEND, &s.v, vc, n, nkv, hd));
        }
        match (&self.flash, self.remembers(visit)) {
            (_, Some((own, mem))) if !mem.is_empty() => self.remembering_attention(steps, own, &mem),
            (_, remembered) => {
                if let (Some((own, _)), Some(m)) = (remembered, &self.memory) {
                    // A visit with nothing to remember still keeps its keys and values for the later passes.
                    steps.push(self.copy_rows(m.copy_cols, &s.k, &m.k[own], hkv, (1, 0), (1, 0)));
                    steps.push(self.copy_rows(m.copy_cols, &s.v, &m.v[own], hkv, (1, 0), (1, 0)));
                }
                match &self.flash {
                    Some(f) => steps.push(block::flash_gqa_causal_fwd(&self.gpu, f, &ga, &s.q, &s.k, &s.v, &s.ctx, &self.lse)),
                    None => steps.extend(block::gqa_fwd(&self.gpu, &ids, &ga, &s.q, &s.k, &s.v, &s.scores, &s.probs, &s.ctx)),
                }
            }
        }
        self.linear(steps, &s.ctx, &format!("blocks.{l}.attn.wo.weight"), &s.proj, n, hq, d);
        // Sandwich normalization: the attention output is normalized before the
        // residual add, and so is the MLP output.
        steps.push(block::rmsnorm_fwd(&self.gpu, &ids, &s.proj, self.ps.w(&format!("blocks.{l}.ln1_2.weight")), &s.xn1_2, d, n, cfg.norm_eps));
        steps.push(self.gpu.step(ADD2, &[h_in, &s.xn1_2, &s.xmid], &[n * d], n * d));
        steps.push(block::rmsnorm_fwd(&self.gpu, &ids, &s.xmid, self.ps.w(&format!("blocks.{l}.ln2.weight")), &s.xn2, d, n, cfg.norm_eps));
        self.linear(steps, &s.xn2, &format!("blocks.{l}.mlp.gate.weight"), &s.gate_pre, n, d, ff);
        self.linear(steps, &s.xn2, &format!("blocks.{l}.mlp.up.weight"), &s.up, n, d, ff);
        steps.push(block::swiglu_fwd(&self.gpu, &ids, &s.gate_pre, &s.up, &s.mlp_h, n * ff));
        self.linear(steps, &s.mlp_h, &format!("blocks.{l}.mlp.down.weight"), &s.mlp_out, n, ff, d);
        steps.push(block::rmsnorm_fwd(&self.gpu, &ids, &s.mlp_out, self.ps.w(&format!("blocks.{l}.ln2_2.weight")), &s.xn2_2, d, n, cfg.norm_eps));
        steps.push(self.gpu.step(ADD2, &[&s.xmid, &s.xn2_2, h_out], &[n * d], n * d));
    }

    /// The trunk: embed once, then `T` passes of the shared stack, each ending
    /// in the final norm and the exit gate. The embedding is applied exactly
    /// once - pass `p` consumes the previous pass's state, never `embed(x)`.
    fn trunk_steps(&self) -> SegmentedPass {
        let cfg = &self.cfg;
        let ids = self.k();
        let n = self.rows();
        let d = cfg.d_model;
        let t = self.plan.shape().passes;

        let mut pass = SegmentedPass::default();
        let mut steps = vec![self.gpu.step(EMBED, &[&self.tokens, self.ps.w("tok.weight"), &self.res[0]], &[d, n], n * d)];
        self.res.round_trip(&self.gpu, &mut steps, 0);
        for p in 0..t {
            pass.segment(&mut steps, None);
            for (l, v) in self.plan.pass(p).iter().enumerate() {
                let i = v.index;
                // The reference reassigns `hidden_states = norm(hidden_states)`
                // at the end of every pass, so pass p > 0 consumes the previous
                // pass's NORMED output, not its pre-norm residual.
                let h_in: &DeviceBuffer = if l == 0 && p > 0 { &self.hs[p - 1] } else { &self.res[i] };
                self.layer_steps_into(&mut steps, v.layer, h_in, &self.res[i + 1], None, Some(i));
                self.res.round_trip(&self.gpu, &mut steps, i + 1);
                pass.segment(&mut steps, Some(v.layer));
            }
            self.transition_steps(&mut steps, p);
            steps.push(block::rmsnorm_fwd(&self.gpu, &ids, self.pass_output(p), self.ps.w("norm.weight"), &self.hs[p], d, n, cfg.norm_eps));
            // Exit gate: one linear over the model width, plus its bias.
            self.linear(&mut steps, &self.hs[p], "gate.weight", &self.gates[p], n, d, 1);
            steps.push(self.gpu.step(BIAS_ADD, &[&self.gates[p], self.ps.w("gate.bias")], &[n, 1], n));
        }
        pass.segment(&mut steps, None);
        pass
    }

    /// The residual boundary pass `p` ends on (its last visit's output, before the final norm).
    fn pass_end(&self, p: usize) -> usize {
        self.plan.pass(p).last().expect("a pass has visits").index + 1
    }

    fn head_steps(&self, pass: usize) -> Vec<Step> {
        let n = self.rows();
        let (d, v) = (self.cfg.d_model, self.cfg.vocab);
        let out = &self.logits[if self.train { pass } else { 0 }];
        let mut steps = Vec::new();
        self.linear(&mut steps, &self.hs[pass], "lm_head.weight", out, n, d, v);
        steps
    }

    fn training_forward_steps(&self) -> SegmentedPass {
        let n = self.rows();
        let v = self.cfg.vocab;
        let mut pass = self.trunk_steps();
        let mut steps = Vec::new();
        for p in 0..self.passes() as usize {
            steps.extend(self.heads[p].iter().cloned());
            steps.push(self.gpu.step(CE_VALUE, &[&self.logits[p], &self.targets, &self.ce_rows[p]], &[n, v, IGNORE], n));
        }
        pass.segment(&mut steps, None);
        pass
    }

    /// The backward graph. Pass 1 of every layer's gradient is the update of
    /// the one shared parameter set; the pass loop is the "same weight, K
    /// uses" accumulation, and the kernels that write a parameter gradient
    /// (`matmul_dw`, `rmsnorm_dw`, `emb_bwd`, `matmul_dx` with `acc=1`) add
    /// into the buffer the trainer zeroed once per step.
    fn training_backward_steps(&self) -> SegmentedPass {
        let cfg = &self.cfg;
        let ids = self.k();
        let n = self.rows();
        let d = cfg.d_model;
        let v = cfg.vocab;
        let t = self.plan.shape().passes;
        let g = self.grad.as_ref().expect("training graph on an inference build");
        let mut pass = SegmentedPass::default();
        let mut steps = Vec::new();

        // Head phase, every pass. The CE gradient is divided by the supervised
        // count and then scaled per row by that row's exit probability for this
        // pass, so the shared head and trunk see the weighted sum.
        for p in 0..t {
            // Two stages: each row's softmax statistics once, then the O(rows * vocab) elementwise gradient (the
            // one-stage kernel re-reduces the row for every element of it).
            steps.push(self.gpu.step(self.ce_stats_k, &[&self.logits[p], &self.targets, &self.ce_stats], &[n, v, IGNORE], n));
            steps.push(self.gpu.step_buf(self.ce_grad_stats_k, &self.ce_grad_uniform, &[&self.logits[p], &self.targets, &self.ce_stats, &g.dlogits], n * v));
            steps.push(self.gpu.step(SCALE_ROW, &[&g.dlogits, &g.exit_scale[p], &g.dlogits_scaled], &[n * v, v], n * v));
            self.linear_dx(&mut steps, &g.dlogits_scaled, "lm_head.weight", &g.dhs[p], n, d, v, false);
            self.linear_dw(&mut steps, &g.dlogits_scaled, &self.hs[p], "lm_head.weight", n, d, v);
            // The auxiliary head terms' gradient of this pass's hidden state, exit-weighted on the host.
            self.objective_hidden_steps(&mut steps, p, &g.dhs[p]);
        }
        self.objective_head_steps(&mut steps);

        // Exit-gate phase. The loss depends on every pass's gate through its
        // exit probability, so the gate's input gradient lands on that pass's
        // hidden state (accumulated onto the head's assignment above). The
        // final pass's gate never enters the released objective: its
        // probability is the remaining mass, so its gradient stays zero.
        for p in 0..t.saturating_sub(1) {
            self.linear_dx(&mut steps, &g.gate_grad[p], "gate.weight", &g.dhs[p], n, d, 1, true);
            self.linear_dw(&mut steps, &g.gate_grad[p], &self.hs[p], "gate.weight", n, d, 1);
            steps.push(self.gpu.step(BIAS_GRAD, &[&g.gate_grad[p], self.ps.g("gate.bias")], &[n, 1], 1));
        }

        // Trunk phase, passes in reverse. Every boundary gradient has exactly
        // one producer except `dhs[p]`, which the head wrote and the next
        // pass's first layer accumulates into.
        for p in (0..t).rev() {
            let end = self.pass_end(p);
            self.res.restore(&self.gpu, &mut steps, end);
            if self.transitions.is_some() {
                if p == 0 {
                    self.res.restore(&self.gpu, &mut steps, self.plan.pass(0)[0].index);
                }
                self.transition_bwd_steps(&mut steps, p, &g.dhs[p], &g.dres[end], &g.rms_inv);
            } else {
                let last = &self.res[end];
                steps.extend(block::rmsnorm_bwd(&self.gpu, &ids, last, self.ps.w("norm.weight"), &g.dhs[p], &g.dres[end], &g.rms_inv, Some(self.ps.g("norm.weight")), d, n, cfg.norm_eps));
            }
            for (l, visit) in self.plan.pass(p).iter().enumerate().rev() {
                let i = visit.index;
                let enters = l == 0 && p > 0;
                let h_in: &DeviceBuffer = if enters { &self.hs[p - 1] } else { &self.res[i] };
                if !enters {
                    self.res.restore(&self.gpu, &mut steps, i);
                }
                // Rebuild the layer's internals from its boundary residual.
                pass.segment(&mut steps, None);
                self.layer_steps_into(&mut steps, visit.layer, h_in, &self.res[i + 1], None, Some(i));
                self.layer_bwd_into(&mut steps, visit.layer, h_in, &g.dres[i + 1], if enters { &g.dhs[p - 1] } else { &g.dres[i] }, enters, Some(i));
                // The final pass's residual entering this layer: the auxiliary residual terms' gradient joins it.
                if p + 1 == t && !enters {
                    self.objective_residual_steps(&mut steps, l, &g.dres[i]);
                }
                pass.segment(&mut steps, Some(visit.layer));
            }
        }

        self.transition_input_grad_steps(&mut steps, &g.dres[0]);
        steps.push(self.gpu.step(EMB_BWD, &[&self.tokens, &g.dres[0], self.ps.g("tok.weight")], &[n, d, v], v * d));
        pass.segment(&mut steps, None);
        pass
    }

    /// One layer's backward. `d_h_out` is the gradient of the layer's output;
    /// `dest` receives the input gradient, accumulated with [`AXPY`] when the
    /// input is a pass output that the head already wrote (`acc`).
    #[allow(clippy::too_many_arguments)]
    fn layer_bwd_into(&self, steps: &mut Vec<Step>, l: usize, h_in: &DeviceBuffer, d_h_out: &DeviceBuffer, dest: &DeviceBuffer, acc: bool, visit: Option<usize>) {
        let cfg = &self.cfg;
        let ids = self.k();
        let n = self.rows();
        let (d, ff) = (cfg.d_model, cfg.d_ff);
        let (hq, hkv, nh, nkv, hd) = (cfg.q_dim(), cfg.kv_dim(), cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
        let s = &self.scratch;
        let g = self.grad.as_ref().expect("training graph on an inference build");
        let ga = Gqa { b: self.b, t: self.t, n_heads: nh, n_kv_heads: nkv, head_dim: hd };
        let p = |name: &str| format!("blocks.{l}.{name}");

        // h_out = xmid + xn2_2
        steps.extend(block::rmsnorm_bwd(&self.gpu, &ids, &s.mlp_out, self.ps.w(&p("ln2_2.weight")), d_h_out, &g.d_mlp_out, &g.rms_inv, Some(self.ps.g(&p("ln2_2.weight"))), d, n, cfg.norm_eps));
        self.linear_dw(steps, &g.d_mlp_out, &s.mlp_h, &p("mlp.down.weight"), n, ff, d);
        self.linear_dx(steps, &g.d_mlp_out, &p("mlp.down.weight"), &g.d_mlp_h, n, ff, d, false);
        steps.extend(block::swiglu_bwd(&self.gpu, &ids, &s.gate_pre, &s.up, &g.d_mlp_h, &g.d_gate_pre, &g.d_up, n * ff));
        self.linear_dw(steps, &g.d_gate_pre, &s.xn2, &p("mlp.gate.weight"), n, d, ff);
        self.linear_dx(steps, &g.d_gate_pre, &p("mlp.gate.weight"), &g.d_xn2, n, d, ff, false);
        self.linear_dw(steps, &g.d_up, &s.xn2, &p("mlp.up.weight"), n, d, ff);
        self.linear_dx(steps, &g.d_up, &p("mlp.up.weight"), &g.d_xn2, n, d, ff, true);
        // xmid = h_in + xn1_2
        steps.extend(block::rmsnorm_bwd(&self.gpu, &ids, &s.xmid, self.ps.w(&p("ln2.weight")), &g.d_xn2, &g.d_tmp, &g.rms_inv, Some(self.ps.g(&p("ln2.weight"))), d, n, cfg.norm_eps));
        steps.push(self.gpu.step(ADD2, &[d_h_out, &g.d_tmp, &g.d_xmid], &[n * d], n * d));
        // Attention output (normalized before the residual add).
        steps.extend(block::rmsnorm_bwd(&self.gpu, &ids, &s.proj, self.ps.w(&p("ln1_2.weight")), &g.d_xmid, &g.d_proj, &g.rms_inv, Some(self.ps.g(&p("ln1_2.weight"))), d, n, cfg.norm_eps));
        self.linear_dw(steps, &g.d_proj, &s.ctx, &p("attn.wo.weight"), n, hq, d);
        self.linear_dx(steps, &g.d_proj, &p("attn.wo.weight"), &g.d_ctx, n, hq, d, false);
        match (&self.flash, self.remembers(visit)) {
            (_, Some((_, mem))) if !mem.is_empty() => self.remembering_attention_bwd(steps, &mem),
            (Some(f), _) => steps.extend(block::flash_gqa_causal_bwd(&self.gpu, f, &ga, &s.q, &s.k, &s.v, &s.ctx, &self.lse, &g.d_ctx, &self.dsum, &g.d_q, &g.d_k, &g.d_v)),
            (None, _) => steps.extend(block::gqa_bwd(&self.gpu, &ids, &ga, &s.q, &s.k, &s.v, &s.probs, &g.d_ctx, &g.d_scores, &g.d_q, &g.d_k, &g.d_v)),
        }
        // What the later passes' attention sent to this visit's keys and values (already complete: they ran first).
        if let (Some((own, _)), Some(mg)) = (self.remembers(visit), self.memory.as_ref().and_then(|m| m.grad.as_ref())) {
            steps.push(self.gpu.step(AXPY, &[&g.d_k, &mg.dk[own]], &[n * hkv, gpu_core::f(1.0)], n * hkv));
            steps.push(self.gpu.step(AXPY, &[&g.d_v, &mg.dv[own]], &[n * hkv, gpu_core::f(1.0)], n * hkv));
        }
        steps.push(block::rope_bwd(&self.gpu, &ids, &g.d_q, n, nh, hd, hq, self.t, cfg.rope_theta));
        steps.push(block::rope_bwd(&self.gpu, &ids, &g.d_k, n, nkv, hd, hkv, self.t, cfg.rope_theta));
        self.linear_dw(steps, &g.d_q, &s.xn1, &p("attn.wq.weight"), n, d, hq);
        self.linear_dx(steps, &g.d_q, &p("attn.wq.weight"), &g.d_xn1, n, d, hq, false);
        self.linear_dw(steps, &g.d_k, &s.xn1, &p("attn.wk.weight"), n, d, hkv);
        self.linear_dx(steps, &g.d_k, &p("attn.wk.weight"), &g.d_xn1, n, d, hkv, true);
        self.linear_dw(steps, &g.d_v, &s.xn1, &p("attn.wv.weight"), n, d, hkv);
        self.linear_dx(steps, &g.d_v, &p("attn.wv.weight"), &g.d_xn1, n, d, hkv, true);
        steps.extend(block::rmsnorm_bwd(&self.gpu, &ids, h_in, self.ps.w(&p("ln1.weight")), &g.d_xn1, &g.d_tmp2, &g.rms_inv, Some(self.ps.g(&p("ln1.weight"))), d, n, cfg.norm_eps));
        if acc {
            steps.push(self.gpu.step(ADD2, &[&g.d_xmid, &g.d_tmp2, &g.d_in], &[n * d], n * d));
            steps.push(self.gpu.step(AXPY, &[dest, &g.d_in], &[n * d, gpu_core::f(1.0)], n * d));
        } else {
            steps.push(self.gpu.step(ADD2, &[&g.d_xmid, &g.d_tmp2, dest], &[n * d], n * d));
        }
    }

    /// Visit `visit`'s own slot and the earlier slots it remembers, when the plan keeps cross-loop KV memory.
    fn remembers(&self, visit: Option<usize>) -> Option<(usize, Vec<usize>)> {
        let i = visit?;
        self.memory.as_ref()?;
        Some((self.plan.visits()[i].slot, self.plan.memory_slots(i)))
    }

    /// `copy_cols` of `cols` columns from every row of `src` (row stride `cols * from.0`, column offset `cols * from.1`)
    /// into `dst` (row stride `cols * to.0`, offset `cols * to.1`): the interleave and the gathers of [`LoopKv`].
    fn copy_rows(&self, kernel: usize, src: &DeviceBuffer, dst: &DeviceBuffer, cols: u32, from: (u32, u32), to: (u32, u32)) -> Step {
        let n = self.rows();
        self.gpu.step(kernel, &[src, dst], &[n, cols, cols * from.0, cols * from.1, cols * to.0, cols * to.1], n * cols)
    }

    /// The interleaved attention over the remembered slots `mem` and the visit's own (`own`) keys and values; see
    /// [`LoopKv`]. Leaves the visit's context in the scratch's `ctx`.
    fn remembering_attention(&self, steps: &mut Vec<Step>, own: usize, mem: &[usize]) {
        let (cfg, s) = (&self.cfg, &self.scratch);
        let m = self.memory.as_ref().expect("a remembering visit has cross-loop memory");
        let (hq, hkv) = (cfg.q_dim(), cfg.kv_dim());
        let sources = mem.len() as u32 + 1;
        steps.push(self.copy_rows(m.copy_cols, &s.k, &m.k[own], hkv, (1, 0), (1, 0)));
        steps.push(self.copy_rows(m.copy_cols, &s.v, &m.v[own], hkv, (1, 0), (1, 0)));
        for (i, &slot) in mem.iter().chain(std::iter::once(&own)).enumerate() {
            steps.push(self.copy_rows(m.copy_cols, &m.k[slot], &m.k_x, hkv, (1, 0), (sources, i as u32)));
            steps.push(self.copy_rows(m.copy_cols, &m.v[slot], &m.v_x, hkv, (1, 0), (sources, i as u32)));
            steps.push(self.copy_rows(m.copy_cols, &s.q, &m.q_x, hq, (1, 0), (sources, i as u32)));
        }
        let ga = Gqa { b: self.b, t: self.t * sources, n_heads: cfg.n_heads, n_kv_heads: cfg.n_kv_heads, head_dim: cfg.head_dim };
        steps.extend(block::gqa_fwd(&self.gpu, &self.k(), &ga, &m.q_x, &m.k_x, &m.v_x, &m.scores, &m.probs, &m.ctx_x));
        steps.push(self.copy_rows(m.copy_cols, &m.ctx_x, &s.ctx, hq, (sources, sources - 1), (1, 0)));
    }

    /// The backward of [`Self::remembering_attention`] (recomputed just before it): the queries' gradient into `d_q`,
    /// the own keys' and values' into `d_k`/`d_v`, each remembered slot's added to its accumulator.
    fn remembering_attention_bwd(&self, steps: &mut Vec<Step>, mem: &[usize]) {
        let cfg = &self.cfg;
        let g = self.grad.as_ref().expect("training graph on an inference build");
        let m = self.memory.as_ref().expect("a remembering visit has cross-loop memory");
        let mg = m.grad.as_ref().expect("a training build keeps the memory's gradients");
        let (hq, hkv) = (cfg.q_dim(), cfg.kv_dim());
        let sources = mem.len() as u32 + 1;
        let d_ctx_x = &mg.d_ctx_x[sources as usize - 2];
        steps.push(self.copy_rows(m.copy_cols, &g.d_ctx, d_ctx_x, hq, (1, 0), (sources, sources - 1)));
        let ga = Gqa { b: self.b, t: self.t * sources, n_heads: cfg.n_heads, n_kv_heads: cfg.n_kv_heads, head_dim: cfg.head_dim };
        steps.extend(block::gqa_bwd(&self.gpu, &self.k(), &ga, &m.q_x, &m.k_x, &m.v_x, &m.probs, d_ctx_x, &mg.d_scores, &mg.dq_x, &mg.dk_x, &mg.dv_x));
        // Only the read-out query rows carry a gradient; the copies' rows are exactly zero.
        steps.push(self.copy_rows(m.copy_cols, &mg.dq_x, &g.d_q, hq, (sources, sources - 1), (1, 0)));
        steps.push(self.copy_rows(m.copy_cols, &mg.dk_x, &g.d_k, hkv, (sources, sources - 1), (1, 0)));
        steps.push(self.copy_rows(m.copy_cols, &mg.dv_x, &g.d_v, hkv, (sources, sources - 1), (1, 0)));
        let n = self.rows();
        for (i, &slot) in mem.iter().enumerate() {
            for (dx, acc) in [(&mg.dk_x, &mg.dk[slot]), (&mg.dv_x, &mg.dv[slot])] {
                steps.push(self.copy_rows(m.copy_cols, dx, &mg.tmp, hkv, (sources, i as u32), (1, 0)));
                steps.push(self.gpu.step(AXPY, &[acc, &mg.tmp], &[n * hkv, gpu_core::f(1.0)], n * hkv));
            }
        }
    }

    /// A parity tap of the most recent forward's last visit under cross-loop KV memory: its rotated queries and
    /// context (`[n, q_dim]`) and, for every source it attended (its remembered slots in forward order, then its own),
    /// the rotated keys and values (`[n, kv_dim]`). `None` without memory.
    pub fn read_last_attention(&self) -> Option<LastAttention> {
        let m = self.memory.as_ref()?;
        let last = self.plan.len() - 1;
        let (n, hq, hkv) = (self.rows() as usize, self.cfg.q_dim() as usize, self.cfg.kv_dim() as usize);
        let mut slots = self.plan.memory_slots(last);
        slots.push(self.plan.visits()[last].slot);
        let sources = slots.iter().map(|&s| (self.gpu.read(&m.k[s], n * hkv), self.gpu.read(&m.v[s], n * hkv))).collect();
        Some(LastAttention { q: self.gpu.read(&self.scratch.q, n * hq), ctx: self.gpu.read(&self.scratch.ctx, n * hq), sources })
    }

    /// Run the trunk only (all passes and gates).
    pub fn trunk_forward(&self) {
        self.submit_forward(&self.trunk);
    }

    /// Submit a forward pass; a layer-streamed build loads each layer into its window slot at every visit.
    fn submit_forward(&self, pass: &SegmentedPass) {
        match &self.streamed {
            Some(stream) => stream.forward(&self.gpu, pass).unwrap_or_else(|e| panic!("ouro layer-streamed forward: {e}")),
            None => pass.submit(&self.gpu),
        }
    }

    /// Whether the layers stream through a device window (incremental decode then reads layers it does not hold).
    pub(crate) fn is_streamed(&self) -> bool {
        self.streamed.is_some()
    }

    fn holds_streamed(&self, name: &str) -> bool {
        self.streamed.as_ref().is_some_and(|s| s.holds(name))
    }

    /// Run the trunk, then the LM head for pass `pass`.
    pub fn forward_pass(&self, pass: usize) {
        self.trunk_forward();
        self.head_forward(pass);
    }

    /// Run the LM head for `pass` against the already-computed pass output.
    pub fn head_forward(&self, pass: usize) {
        assert!(pass < self.passes() as usize, "pass {pass} out of range");
        self.gpu.submit(&[], &self.heads[pass]);
        self.exit.set(vec![pass as u32; self.b as usize]);
    }

    /// Per-row exit **probabilities** for every pass: `p_t = λ_t·Π_{j<t}(1-λ_j)`
    /// and the final pass takes the remaining mass, exactly the reference's
    /// normalized distribution.
    pub fn exit_probabilities(&self) -> Vec<Vec<f32>> {
        let n = self.rows() as usize;
        let t = self.passes() as usize;
        let mut out = vec![vec![0.0f32; n]; t];
        let mut remaining = vec![1.0f64; n];
        for (pass, out_pass) in out.iter_mut().enumerate() {
            let gate = self.gpu.read(&self.gates[pass], n);
            for r in 0..n {
                let lambda = 1.0 / (1.0 + (-(gate[r] as f64)).exp());
                if pass + 1 < t {
                    out_pass[r] = (lambda * remaining[r]) as f32;
                    remaining[r] *= 1.0 - lambda;
                } else {
                    out_pass[r] = remaining[r] as f32;
                }
            }
        }
        out
    }

    /// The per-row exit pass implied by the gates and `early_exit_threshold`
    /// (the reference's CDF rule): the first pass whose cumulative exit mass
    /// reaches the threshold, else the final pass. Requires the trunk to have
    /// run.
    pub fn exit_steps(&self) -> Vec<u32> {
        let n = self.rows() as usize;
        let t = self.passes() as usize;
        let gates: Vec<Vec<f32>> = (0..t).map(|pass| self.gpu.read(&self.gates[pass], n)).collect();
        (0..n)
            .map(|r| {
                let row: Vec<f64> = gates.iter().map(|g| g[r] as f64).collect();
                exit_pass(&row, self.cfg.early_exit_threshold as f64) as u32
            })
            .collect()
    }

    /// Inference forward: trunk, exit selection, head for the selected pass.
    /// The selection must be uniform across rows for this entry point (batch
    /// 1, or equal prompts); a heterogeneous batch selects per row in the
    /// serving engine.
    pub fn forward_logits(&self) -> Vec<f32> {
        self.trunk_forward();
        let steps = self.exit_steps();
        let step = steps[0];
        assert!(steps.iter().all(|s| *s == step), "heterogeneous exit steps {steps:?} need the serving path");
        self.gpu.submit(&[], &self.heads[step as usize]);
        self.exit.set(steps);
        self.read_logits()
    }

    pub fn read_logits(&self) -> Vec<f32> {
        self.gpu.read(&self.logits[0], self.rows() as usize * self.cfg.vocab as usize)
    }

    /// That pass's logits (training mode keeps one buffer per pass).
    pub fn read_logits_pass(&self, pass: usize) -> Vec<f32> {
        self.gpu.read(&self.logits[pass], self.rows() as usize * self.cfg.vocab as usize)
    }

    /// `[n, d]` final-normed hidden state of pass `pass`.
    /// Pass `pass`'s stream after its loop transition block (`[n, d]`, before the final norm); `None` without blocks.
    pub fn read_transition(&self, pass: usize) -> Option<Vec<f32>> {
        self.transitions.as_ref().map(|tr| self.gpu.read(&tr.out[pass], self.rows() as usize * self.cfg.d_model as usize))
    }

    /// Pass `pass`'s input stream as the forward left it (`[n, d]`): the embedding for pass 0, the previous pass's
    /// final-normed output after.
    pub fn read_pass_input(&self, pass: usize) -> Vec<f32> {
        self.gpu.read(self.pass_input(pass), self.rows() as usize * self.cfg.d_model as usize)
    }

    pub fn read_hidden(&self, pass: usize) -> Vec<f32> {
        self.gpu.read(&self.hs[pass], self.rows() as usize * self.cfg.d_model as usize)
    }

    /// `[n]` exit-gate logits of pass `pass` (pre-sigmoid).
    pub fn read_gate(&self, pass: usize) -> Vec<f32> {
        self.gpu.read(&self.gates[pass], self.rows() as usize)
    }

    /// `[n, d]` residual stream entering layer `layer` of pass `pass` (layer
    /// `n_layers` is that pass's pre-norm output).
    pub fn read_res(&self, pass: usize, layer: usize) -> Vec<f32> {
        assert!(self.res.format() == SavedFormat::F32, "ouro: narrow boundary residuals keep no per-layer stream to read");
        assert!(layer <= self.cfg.n_layers as usize, "ouro: layer {layer} of a {}-layer stack", self.cfg.n_layers);
        let i = self.plan.pass(pass)[0].index + layer;
        self.gpu.read(&self.res[i], self.rows() as usize * self.cfg.d_model as usize)
    }
}

impl model::OffDeviceState for Ouro {
    fn commit(&self, dir: &std::path::Path, step: u32) -> std::io::Result<()> {
        let stream = self.streamed.as_ref().ok_or_else(|| std::io::Error::other("ouro: no streamed state to commit"))?;
        self.gpu.flush();
        stream.commit(&self.gpu, dir, step)
    }

    fn restore(&self, dir: &std::path::Path, step: u32) -> std::io::Result<()> {
        let stream = self.streamed.as_ref().ok_or_else(|| std::io::Error::other("ouro: no streamed state to restore"))?;
        self.gpu.flush();
        stream.restore(&self.gpu, dir, step)
    }
}

impl model::Model for Ouro {
    /// The passes this build runs: the configuration's loops, or the forced count of [`Ouro::new_train_forced_with`].
    fn loop_passes(&self) -> Option<u32> {
        Some(self.passes())
    }

    fn optimizer_state(&mut self) -> Option<model::OptimizerState<'_>> {
        Some(model::OptimizerState { gpu: &self.gpu, store: &mut self.ps, optim: self.opt.as_ref()? })
    }

    fn optimizer_parts(&self) -> Option<model::OptimizerParts<'_>> {
        Some(model::OptimizerParts { gpu: &self.gpu, store: &self.ps, optim: self.opt.as_ref()? })
    }

    /// Ouro keeps only the residual between the layers of every pass and rebuilds each layer before its backward (one
    /// scratch set serves every layer of every pass): it runs recompute, with the residuals in f32 or, once narrowed,
    /// in bf16 or FP8 ([`Residuals`]; each pass's normed output stays f32). Keeping every layer is refused by name.
    /// Stream every per-layer tensor through a device window under `cfg` (see [`model::streamed`]): each layer runs
    /// once in every pass, so each visit loads it, its gradient is carried on the host between visits, and it is
    /// updated once the backward is complete. The embedding, the head, the final norm and the exit gate stay in the
    /// store under its own optimizer.
    fn set_resident(&mut self, cfg: &model::resident_ft::ResidentFtConfig) -> Result<(), String> {
        if !self.train {
            return Err("ouro: an inference build has nothing to stream".into());
        }
        if self.streamed.is_some() {
            return Err("ouro: the layers already stream".into());
        }
        if self.memory.is_some() {
            return Err("ouro: cross-loop KV memory is not implemented for a layer-streamed build".into());
        }
        let stream = StreamedStore::convert(&self.gpu, &mut self.ps, cfg.clone(), &model::streamed::blocks_layer).map_err(|e| format!("ouro: {e}"))?;
        self.opt.as_ref().expect("a training build has an optimizer").invalidate();
        self.streamed = Some(stream);
        // The recorded passes bound the store's buffers as they were: record them again over the window's slots.
        self.trunk = self.trunk_steps();
        self.heads = (0..self.passes()).map(|p| self.head_steps(p as usize)).collect();
        self.fwd_steps = self.training_forward_steps();
        self.bwd_steps = self.training_backward_steps();
        Ok(())
    }

    fn set_exit_entropy(&mut self, beta: f32) -> Result<(), String> {
        if !(beta.is_finite() && beta >= 0.0) {
            return Err(format!("ouro: an exit-entropy weight must be finite and non-negative, got {beta}"));
        }
        self.exit_entropy.set(beta);
        Ok(())
    }

    fn set_saved_policy(&mut self, policy: SavedPolicy) -> Result<(), String> {
        let current = SavedPolicy::recompute_with(self.res.format());
        if !current.narrows_to(policy) {
            return Err(format!("ouro recomputes each layer of every pass from its {:?} residual in the backward; {policy:?} is not available", self.res.format()));
        }
        if let SavedPolicy::Quantized(format) = policy {
            if policy != current {
                self.res.quantize(&self.gpu, format, self.rows(), self.cfg.d_model).map_err(|e| format!("ouro: {e}"))?;
                self.trunk = self.trunk_steps();
                if self.train {
                    self.fwd_steps = self.training_forward_steps();
                    self.bwd_steps = self.training_backward_steps();
                }
            }
        }
        Ok(())
    }

    type Config = OuroConfig;

    fn new(cfg: Self::Config, b: u32, t: u32, init: &std::collections::HashMap<String, Vec<f32>>) -> Self {
        Ouro::new_train(cfg, b, t, init)
    }

    fn new_resident(cfg: Self::Config, b: u32, t: u32, init: &std::collections::HashMap<String, Vec<f32>>, resident: &model::resident_ft::ResidentFtConfig) -> Result<Self, String> {
        Ouro::new_resident_on(cfg, b, t, init, resident)
    }

    fn init_weights(cfg: &Self::Config, seed: u64) -> std::collections::HashMap<String, Vec<f32>> {
        crate::init::init_weights(cfg, seed)
    }

    fn config(&self) -> &Self::Config {
        &self.cfg
    }

    fn config_json(&self) -> serde_json::Value {
        self.cfg.to_json()
    }

    fn set_batch(&self, batch: model::Batch) {
        match batch {
            model::Batch::Lm { tokens, targets } => {
                self.set_tokens_targets(tokens, targets);
                self.objective_batch(targets);
            }
            other => panic!("ouro: unsupported batch shape {:?}", std::mem::discriminant(&other)),
        }
    }

    /// The released training objective: every pass's CE weighted by that pass's
    /// exit probability, summed over passes, averaged over supervised rows; with an exit-entropy weight `beta`
    /// ([`model::Model::set_exit_entropy`]), minus `beta` times the entropy of each supervised row's exit
    /// distribution (the entropy-regularised objective of arXiv:2510.25741, its masking and averaging applied to
    /// both terms).
    fn forward(&self) -> f32 {
        assert!(self.train, "forward on an inference-only build has no objective; read pass logits instead");
        self.submit_forward(&self.fwd_steps);
        let probs = self.exit_probabilities();
        for (p, row) in probs.iter().enumerate() {
            self.gpu.write_f32(&self.grad.as_ref().unwrap().exit_scale[p], row);
        }
        let n = self.rows() as usize;
        let t = self.passes() as usize;
        let count = self.count.get() as f64;
        let mut ce_rows = Vec::with_capacity(t);
        let mut loss = 0.0f64;
        for (p, row) in probs.iter().enumerate() {
            let ce = self.gpu.read(&self.ce_rows[p], n);
            for r in 0..n {
                loss += (row[r] as f64) * (ce[r] as f64);
            }
            ce_rows.push(ce);
        }
        // The entropy term: `beta * sum_t p_t ln p_t` per supervised row. Its derivative through `p_j` is
        // `beta * (ln p_j + 1)`, and the `+ 1` sums to zero over the exit distribution, so each pass's cost in the
        // gate gradient below is its CE plus `beta * ln p_j`.
        let beta = f64::from(self.exit_entropy.get());
        if beta > 0.0 {
            let supervised = self.supervised.borrow();
            for r in (0..n).filter(|&r| supervised.get(r).copied().unwrap_or(false)) {
                for (j, ce) in ce_rows.iter_mut().enumerate() {
                    let pj = f64::from(probs[j][r]).max(f64::MIN_POSITIVE);
                    loss += beta * pj * pj.ln();
                    ce[r] += (beta * pj.ln()) as f32;
                }
            }
        }
        // The auxiliary terms (`objectives`): each pass's head terms weighted by its exit probabilities, their
        // per-row costs joining that pass's in the gate gradient. The returned loss stays the next-token objective's.
        self.objective_forward(&probs, &mut ce_rows);
        // dL/dλ_t for every pass but the last, then through the sigmoid. The
        // products are evaluated directly rather than by dividing out
        // (1-λ_t), which is the wrong answer when a gate saturates.
        let mut lambda = vec![vec![0.0f64; n]; t];
        for (p, lambda_p) in lambda.iter_mut().enumerate() {
            let gate = self.gpu.read(&self.gates[p], n);
            for (l, g) in lambda_p.iter_mut().zip(&gate) {
                *l = 1.0 / (1.0 + (-(*g as f64)).exp());
            }
        }
        let mut dgate = vec![vec![0.0f32; n]; t];
        for p in 0..t.saturating_sub(1) {
            for r in 0..n {
                let mut d = 0.0f64;
                for j in p..t {
                    let mut prod = 1.0f64;
                    for (k, lambda_k) in lambda.iter().enumerate().take(j) {
                        if k != p {
                            prod *= 1.0 - lambda_k[r];
                        }
                    }
                    // p_j carries its own λ_j only for j != p; the derivative
                    // w.r.t. λ_p is the product of the other survival factors.
                    let coef = if j == p { 1.0 } else if j + 1 < t { lambda[j][r] } else { 1.0 };
                    // The pass's cost: its CE, plus the entropy term's `beta * ln p_j` on a supervised row.
                    let term = ce_rows[j][r] as f64 * prod * coef;
                    d += if j == p { term } else { -term };
                }
                dgate[p][r] = (d / count * lambda[p][r] * (1.0 - lambda[p][r])) as f32;
            }
        }
        *self.dgate.borrow_mut() = dgate;
        (loss / count) as f32
    }

    fn backward(&self) {
        assert!(self.train, "backward on an inference-only build");
        let (n, v) = (self.rows(), self.cfg.vocab);
        self.gpu.write(
            &self.ce_grad_uniform,
            &[n, v, IGNORE, gpu_core::f(self.count.get())],
        );
        let dgate = self.dgate.borrow();
        assert_eq!(dgate.len(), self.passes() as usize, "backward needs the training forward's gate gradients");
        let grad = self.grad.as_ref().expect("training graph on an inference build");
        for (p, row) in dgate.iter().enumerate() {
            self.gpu.write_f32(&grad.gate_grad[p], row);
        }
        if self.streamed.as_ref().is_some_and(StreamedStore::is_layer_streamed) {
            // The weights of a layer-streamed build are not all on the device: the backward runs layer by layer in
            // `adamw_step`, where the layers it loads are the ones it updates.
            assert!(!self.backward_pending.replace(true), "ouro layer-streamed full fine-tune: a second backward before the update (gradient accumulation) is not supported; every micro-batch is its own step");
            return;
        }
        if let Some(mg) = self.memory.as_ref().and_then(|m| m.grad.as_ref()) {
            // The remembered slots' gradients accumulate over one backward, from zero.
            let clears: Vec<&DeviceBuffer> = mg.dk.iter().chain(&mg.dv).collect();
            self.gpu.submit(&clears, &[]);
        }
        self.bwd_steps.submit(&self.gpu);
        if let Some(run) = &self.objectives {
            run.borrow_mut().terms.commit_backward();
        }
    }

    fn zero_grads(&self) {
        self.ps.zero_grads(&self.gpu);
        self.with_objective_terms(|t| t.zero_grads());
    }

    fn adamw_step(&self, t: u32, lr: f32, wd: f32, adam: model::Adam, clip: Option<f32>, extra_scale: f32) {
        let opt = self.opt.as_ref().expect("adamw_step on an inference-only build");
        match &self.streamed {
            Some(stream) => {
                if stream.is_layer_streamed() {
                    assert!(self.backward_pending.replace(false), "ouro layer-streamed full fine-tune: adamw_step without a backward");
                }
                let args = model::resident_ft::StepArgs { step: t, lr, wd, adam, clip, extra_scale };
                // A layer visited once per pass carries its gradient across its visits.
                let revisiting = RevisitingPass(&self.bwd_steps);
                let bwd: &dyn LayeredPass = if self.plan.revisits() { &revisiting } else { &self.bwd_steps };
                stream.adamw_step(&self.gpu, &self.ps, opt, bwd, &args).unwrap_or_else(|e| panic!("ouro layer-streamed update: {e}"));
            }
            None => opt.step(&self.gpu, &self.ps, t, lr, wd, adam, clip, extra_scale),
        }
        self.with_objective_terms(|terms| terms.adamw_step(t, lr, wd, adam, clip, extra_scale));
    }

    fn step_objective_heads(&self, t: u32, lr: f32, wd: f32, adam: model::Adam, clip: Option<f32>, extra_scale: f32) -> Result<(), String> {
        self.with_objective_terms(|terms| terms.adamw_step(t, lr, wd, adam, clip, extra_scale));
        Ok(())
    }

    fn objective_support(&self) -> model::objectives::ObjectiveSupport {
        self.objective_support_of()
    }

    fn set_objectives(&mut self, spec: &model::objectives::ObjectiveSpec, teacher: Option<&std::path::Path>) -> Result<(), String> {
        if teacher.is_some() {
            return Err("ouro: a teacher was given, and ouro runs no teacher terms".into());
        }
        self.set_objectives_with(spec)
    }

    fn objective_reports(&self) -> Vec<model::objectives::TermReport> {
        self.objective_reports_of()
    }

    fn begin_update(&mut self, t: u32) {
        self.with_objective_terms(|terms| terms.begin_update(t));
    }

    fn objective_state(&self) -> Vec<(String, Vec<f32>)> {
        self.with_objective_terms(|t| t.state_tensors()).unwrap_or_default()
    }

    fn restore_objective_state(&self, update: u32, tensors: &[(String, Vec<f32>)]) -> Result<(), String> {
        match self.with_objective_terms(|t| t.restore_state(update, tensors)) {
            Some(restored) => restored,
            None if tensors.is_empty() => Ok(()),
            None => Err("the saved state holds auxiliary objective heads, and this run trains no objective terms".into()),
        }
    }

    fn poll_wait(&self) {
        self.gpu.poll_wait();
    }

    fn param_names(&self) -> Vec<String> {
        self.cfg.param_list().into_iter().map(|(n, _)| n).collect()
    }

    /// The embedding (tied when the config ties the head to it), the untied head, every attention and MLP projection
    /// a hidden matrix, the norms' gains vectors, and the exit gate's `[1, d]` row and bias element-wise (a matrix
    /// rule does not take a single row); refused for a layer-streamed build, whose layers its own state updates.
    fn param_roles(&self) -> Result<Vec<model::roles::ParamInfo>, String> {
        if self.streamed.is_some() {
            return Err("a layer-streamed build updates its layers in its own streamed state".into());
        }
        let c = &self.cfg;
        let (d, ff, hq, hkv) = (c.d_model as usize, c.d_ff as usize, c.q_dim() as usize, c.kv_dim() as usize);
        let mut matrices = Vec::new();
        for l in 0..c.n_layers as usize {
            let p = |s: &str| format!("blocks.{l}.{s}");
            for (name, out, inn) in [("attn.wq.weight", hq, d), ("attn.wk.weight", hkv, d), ("attn.wv.weight", hkv, d), ("attn.wo.weight", d, hq), ("mlp.gate.weight", ff, d), ("mlp.up.weight", ff, d), ("mlp.down.weight", d, ff)] {
                matrices.push(model::roles::Matrix::hidden(p(name), out, inn));
            }
        }
        if let Some(shape) = c.transition_shape() {
            let (d, r) = (shape.d, shape.r);
            for pass in 0..c.total_ut_steps as usize {
                let p = |s: &str| format!("{}{s}.weight", OuroConfig::transition_prefix(pass));
                for (name, out, inn) in [("w_s", r, d), ("w_d", r, d), ("w_q", r, d), ("w_k", r, r), ("w_v", r, r), ("w_b", r, r), ("r_g", d, r), ("r_u", d, r)] {
                    matrices.push(model::roles::Matrix::hidden(p(name), out, inn));
                }
            }
        }
        let names = model::roles::DecoderNames { embedding: "tok.weight", head: (!c.tie_embeddings).then_some("lm_head.weight"), tied: c.tie_embeddings };
        model::roles::decoder_roles(&c.param_list(), &matrices, &["gate.weight".to_string()], &names, d)
    }

    fn read_weight(&self, name: &str) -> Vec<f32> {
        match &self.streamed {
            Some(stream) if stream.holds(name) => stream.read_weight(&self.gpu, name).unwrap_or_else(|e| panic!("ouro: reading {name}: {e}")),
            _ => self.ps.read_weight(&self.gpu, name),
        }
    }

    fn write_weight(&self, name: &str, data: &[f32]) {
        match &self.streamed {
            Some(stream) if stream.holds(name) => stream.write_weight(&self.gpu, name, data).unwrap_or_else(|e| panic!("ouro: writing {name}: {e}")),
            _ => self.gpu.write_f32(self.ps.w(name), data),
        }
    }

    fn read_grad(&self, name: &str) -> Vec<f32> {
        assert!(!self.holds_streamed(name), "ouro: {name} streams through a layer window; no gradient outlives its layer");
        self.ps.read_grad(&self.gpu, name)
    }

    /// Replace `name`'s gradient with the data-parallel reduction's: every trainable tensor of a resident build keeps
    /// its gradient in the parameter store, which the shared loop's optimizer step then reads. A layer-streamed
    /// build's layers keep none past their window, so a reduction there is refused by name.
    fn write_grad(&self, name: &str, data: &[f32]) -> Result<(), String> {
        if self.holds_streamed(name) {
            return Err(format!("ouro: {name} streams through a layer window and keeps no gradient for a reduction"));
        }
        if !self.ps.params.iter().any(|(n, _)| n == name) {
            return Err(format!("ouro: {name} is not a parameter of this model, so it has no gradient to reduce"));
        }
        if data.len() != self.ps.numel(name) {
            return Err(format!("ouro: {name}: a reduced gradient of {} values for a tensor of {}", data.len(), self.ps.numel(name)));
        }
        self.ps.write_grad(&self.gpu, name, data);
        Ok(())
    }

    fn off_device_state(&self) -> Option<&dyn model::OffDeviceState> {
        self.streamed.as_ref().map(|_| self as &dyn model::OffDeviceState)
    }

    fn logits_all(&self, tokens: &[u32]) -> Option<Vec<f32>> {
        self.set_tokens(tokens);
        self.trunk_forward();
        let last = self.passes() as usize - 1;
        self.gpu.submit(&[], &self.heads[last]);
        Some(self.gpu.read(&self.logits[if self.train { last } else { 0 }], self.rows() as usize * self.cfg.vocab as usize))
    }

    fn save(&self, path: &str) {
        let tensors: Vec<(String, Vec<u64>, Vec<f32>)> = self
            .ps
            .params
            .iter()
            .map(|(name, _)| (name.clone(), vec![self.ps.numel(name) as u64], self.read_weight(name)))
            .collect();
        let card = checkpoint::st::ModelCard::new("brain/ouro", "ouro");
        checkpoint::save_carded(path, self.cfg.to_json(), &tensors, &card);
    }
}

impl model::ModelConfig for OuroConfig {
    fn param_list(&self) -> Vec<(String, usize)> {
        OuroConfig::param_list(self)
    }
    fn to_json(&self) -> serde_json::Value {
        OuroConfig::to_json(self)
    }
    fn from_json(v: &serde_json::Value) -> Self {
        OuroConfig::from_json(v).expect("ouro config")
    }
    fn vocab(&self) -> u32 {
        self.vocab
    }
    fn block_size(&self) -> u32 {
        self.block_size
    }
    fn finalize_for_dataset(mut self, vocab: u32, block_size: u32) -> Self {
        self.vocab = vocab;
        self.block_size = block_size;
        self
    }
}


/// The exit pass of one row, the reference's CDF rule: pass `t` exits with
/// probability `sigmoid(gate[t])` of the mass still remaining (the last pass
/// takes all of it, so its gate is unused), and the chosen pass is the first
/// whose cumulative exit mass reaches `threshold`. `gates` holds one logit per
/// pass. Every exit decision (training's [`Ouro::exit_steps`], decode and
/// serving) goes through this one function.
pub fn exit_pass(gates: &[f64], threshold: f64) -> usize {
    let t = gates.len();
    let (mut remaining, mut cdf, mut out) = (1.0f64, 0.0f64, t - 1);
    for (pass, &gate) in gates.iter().enumerate() {
        let lambda = 1.0 / (1.0 + (-gate).exp());
        let p = if pass + 1 < t { lambda * remaining } else { remaining };
        remaining *= 1.0 - lambda;
        cdf += p;
        if cdf >= threshold {
            out = pass;
            break;
        }
    }
    out
}

/// The index of the kernel `name` in `gpu`'s pipeline set ([`pipelines`] registers it).
fn named(gpu: &Gpu, name: &str) -> Result<usize, String> {
    gpu.kernel_index(name).ok_or_else(|| format!("ouro: kernel {name} is not registered"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The model's and the serving engine's `Ops` share this list: it carries the whole `model::ops` façade set.
    #[test]
    fn pipelines_have_every_kernel_ops_new_requires() {
        model::ops::assert_kernel_list_complete(pipelines());
    }

    /// The hand-numbered slots index `PIPELINES` positionally; inserting a
    /// kernel without updating them would dispatch the wrong WGSL silently on
    /// the CPU backend. Pin every slot the graphs use.
    #[test]
    fn kernel_slots_match_the_pipeline_list() {
        for (slot, want) in [
            (EMBED, "embed"),
            (MATMUL, "matmul"),
            (RMSNORM, "rmsnorm"),
            (ROPE, "rope_base"),
            (GQA_SCORES, "gqa_scores"),
            (ATTN_SOFTMAX, "attn_softmax"),
            (GQA_APPLY, "gqa_apply"),
            (SILU_MUL, "silu_mul"),
            (ADD2, "add2"),
            (BIAS_ADD, "bias_add"),
            (CE_VALUE, "ce_value"),
            (CE_GRAD, "ce_grad"),
            (MATMUL_DX, "matmul_dx"),
            (MATMUL_DW, "matmul_dw"),
            (EMB_BWD, "emb_bwd"),
            (ADAMW, "adamw"),
            (GRADNORM_SQ, "gradnorm_sq"),
            (GRAD_SCALE, "grad_scale"),
            (CLIP_COEF, "clip_coef"),
            (GRAD_SCALE_BUF, "grad_scale_buf"),
            (SCALE_ROW, "scale_row"),
            (AXPY, "axpy"),
            (BIAS_GRAD, "bias_grad"),
            (ROPE_AT, "rope_at"),
            (PAGED_KV_APPEND_BATCHED, "paged_kv_append_batched"),
            (PAGED_DECODE_SCORES_BATCHED, "paged_decode_scores_batched"),
            (DECODE_SOFTMAX_BATCHED, "decode_softmax_batched"),
            (PAGED_DECODE_APPLY_BATCHED, "paged_decode_apply_batched"),
            (FLASH_GQA_FWD, "flash_attn_causal_gqa"),
        ] {
            assert_eq!(PIPELINES[slot].0, want, "slot {slot} is not {want}");
        }
    }

    #[test]
    fn every_registered_kernel_has_a_cost_formula() {
        for (name, _) in PIPELINES {
            assert!(gpu_core::cost::covers(name), "kernel {name} has no cost formula");
        }
    }
}
