// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for fine-tuning new model architectures on accelerators, with every device
// gradient held to a host reference, for its clients. If your team needs expertise in GPU training of hybrid sparse
// decoders then you can procure our services by sending an email to info@swedishembedded.com.

//! Training the Qwen4 text decoder on a device: [`crate::train`]'s math (the host trainer, f64-gradchecked) with every
//! stage a kernel and the parameters, gradients and optimizer state resident on the device.
//!
//! ```text
//! x      = embed(tokens) repeated into hc streams                 Ops::embed, kv_expand        (emb_bwd)
//! layer  : x += ple(x, tokens)                                    engram gate, dilated conv    (their backwards)
//!          x  = write(x, mixer(read_attn(x)), inject_attn(x))      gated_residual_read/write    (gated_residual_*_bwd)
//!          x  = write(x, moe(read_mlp(x)), inject_mlp(x))          model::moe compacted experts (moe_layer_bwd)
//! logits = lm_head(hyper_connection_mixer.read(x));  loss = sum_t w_t CE_t / sum_t w_t      ce_stats, ce_grad_stats
//! ```
//!
//! The token mixers are the shared device layers: Gated DeltaNet is `model::gdn_mixer`'s portable chain forward and
//! backward (the native fused kernels are SiLU-only; the chain takes the sigmoid gate), QSA's attention given its
//! selection is native sparse attention (`model::lsa::native`, 256-wide heads, up to eight query heads per KV head).
//! Every linear runs through `model::ops::Ops` (`matmul`, `matmul_dx`, `matmul_dw`); an adapted linear adds
//! `scale * B (A x)` and differentiates `A` and `B` from the activations, never forming a dense weight gradient.
//!
//! Discrete choices are made as on the host and replay the same way ([`crate::train::Routes`]): the MoE selection is
//! the device router's (its gate is read back once per layer to compact the experts' rows, as `model::moe` does), the
//! QSA selection is the indexer's, computed on the host from the layer input read back once per QSA layer
//! (`crate::train::qsa::index_selection`, the serving cache's own code). The indexer and the PLE tables are frozen;
//! the tables are read by row on the host and never densified.
//!
//! A batch runs layer by layer over all its sequences under the shared saved-activation policy
//! (`model::saved::BlockStack`: every layer's activations kept, or each layer rebuilt from its input when the backward
//! reaches it, replaying its routes). That order is also what a layer-streamed full fine-tune needs
//! ([`DeviceTrainer::stream_layers`], `model::streamed::StreamedStore`): a layer's weights are loaded into the window
//! before its forward and its backward, and it is updated as soon as its gradient is complete.

mod edit;
mod gdn;
mod moe;
mod ple;
mod qsa;

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};

use adamw::Adam;
use gpu_core::{f, DeviceBuffer, Gpu, Step};
use model::ops::{Ops, Weight};
use model::saved::{BlockStack, SavedPolicy};
use model::segmented::SegmentEdge;
use model::streamed::{LayeredPass, StreamedStore};
use paramstore::{ParamStore, Role};

use crate::config::{LayerType, Qwen4Config, TextConfig};
use crate::train::{Example, FullConfig, Params, Routes};
use crate::weights::Weights;

pub use edit::{Captured, RowReplacement};

/// The ignore sentinel of the cross-entropy kernels' targets.
const IGNORE: u32 = u32::MAX;

/// Kernels the trainer dispatches beyond the device forward's ([`crate::device::pipelines`]), by registry name.
const TRAIN_KERNELS: &[&str] = &[
    "gated_residual_read_bwd",
    "gated_residual_write_bwd",
    "rmsnorm_streams_bwd",
    "bias_grad",
    "glu",
    "glu_bwd",
    "sigmoid",
    "sigmoid_bwd",
    "silu_bwd",
    "silu_mul",
    "silu_bwd_da",
    "silu_bwd_db",
    "scale_row",
    "row_dot",
    "emb_bwd",
    "embed",
    "kv_expand_bwd",
    "ce_stats",
    "ce_value_masked",
    "ce_grad_stats",
    "mul",
    // The Gated DeltaNet chain's backward (`model::gdn_mixer::GdnMixerIds::resolve`).
    "rms_inv",
    "rmsnorm_dx",
    "rmsnorm_dw",
    "gqa_scores",
    "gqa_apply",
    "attn_softmax",
    "gqa_bwd_dscores",
    "gqa_bwd_dv",
    "gqa_bwd_dq",
    "gqa_bwd_dk",
    "conv1d_dx",
    "conv1d_dw",
    "splice_add",
    "scale_add",
    "gdn_chunk_reverse_cumsum_step",
    "gdn_ut_bwd_dattn0",
    "gdn_ut_bwd_dtmat",
    "gdn_mask_strict_lower_bwd",
    "gdn_decay_mask_bwd",
    "gdn_decay_scale_bwd",
    "gdn_decay_scale_bwd_last",
    "gdn_state_decay_bwd_dscale",
    "l2norm_scale_dx",
    "gdn_decay_gate_bwd",
    // The routed experts' training forward and backward (`model::moe`).
    "router_gate",
    "router_gate_replay",
    "moe_linear_gated",
    "scale_add_dexp",
    "scale_add_dgate",
    "moe_linear_gated_dx",
    "moe_linear_gated_dw",
    "router_bwd",
    "expert_counts",
    "moe_scatter_scaled_add",
    "rows_scatter_add",
    "glu_act",
    "glu_act_bwd",
    // The device optimizer (`optim::Optim`).
    "adamw",
    "gradnorm_sq",
    "grad_scale",
    "clip_coef",
    "grad_scale_buf",
];

/// Every kernel a [`DeviceTrainer`]'s device must hold: the device forward's, the trainer's own, native sparse
/// attention's and the layer-streaming store's.
#[must_use]
pub fn pipelines() -> Vec<(&'static str, &'static str)> {
    let mut list = crate::device::pipelines();
    let own: Vec<(&'static str, &'static str)> = TRAIN_KERNELS.iter().map(|&n| (n, kernels::src(n))).collect();
    model::ops::extend_kernel_list(&mut list, &own);
    model::ops::extend_kernel_list(&mut list, &model::lsa::native::KERNELS);
    model::ops::extend_kernel_list(&mut list, model::ops::store_device_kernels());
    list
}

/// Kernel slots the trainer's own stages dispatch, resolved by name once.
#[derive(Clone, Copy)]
pub(crate) struct Slots {
    rmsnorm_streams: usize,
    rmsnorm_streams_bwd: usize,
    read: usize,
    read_bwd: usize,
    write: usize,
    write_bwd: usize,
    bias_grad: usize,
    silu: usize,
    silu_bwd: usize,
    add2: usize,
    axpy: usize,
    mul: usize,
    copy_cols: usize,
    kv_expand: usize,
    kv_expand_bwd: usize,
    emb_bwd: usize,
    scale_row: usize,
    ce_stats: usize,
    ce_value: usize,
    ce_grad: usize,
}

impl Slots {
    fn resolve(g: &Gpu) -> Slots {
        let k = |name: &str| model::block::kernel_slot(g, name);
        Slots {
            rmsnorm_streams: k("rmsnorm_streams"),
            rmsnorm_streams_bwd: k("rmsnorm_streams_bwd"),
            read: k("gated_residual_read"),
            read_bwd: k("gated_residual_read_bwd"),
            write: k("gated_residual_write"),
            write_bwd: k("gated_residual_write_bwd"),
            bias_grad: k("bias_grad"),
            silu: k("silu"),
            silu_bwd: k("silu_bwd"),
            add2: k("add2"),
            axpy: k("axpy"),
            mul: k("mul"),
            copy_cols: k("copy_cols"),
            kv_expand: k("kv_expand"),
            kv_expand_bwd: k("kv_expand_bwd"),
            emb_bwd: k("emb_bwd"),
            scale_row: k("scale_row"),
            ce_stats: k("ce_stats"),
            ce_value: k("ce_value_masked"),
            ce_grad: k("ce_grad_stats"),
        }
    }
}

/// An adapted linear: the base `W [n, k]` plus `scale * B A` with `A [rank, k]` and `B [n, rank]`, each a trained
/// parameter of the store under its `model::adapter` name.
struct LoraSite {
    a: String,
    b: String,
    rank: u32,
    scale: f32,
}

/// Where a stored frozen base's decoder layers live ([`DeviceTrainer::lora_stored`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BaseResidency {
    /// Every layer's linears on the device for the whole run.
    Resident,
    /// One layer's linears at a time, uploaded from the release before each use.
    Streamed,
}

/// What a trainer's frozen base is built from.
#[derive(Clone, Copy)]
enum Base<'p> {
    F32(&'p Params<f32>),
    Stored,
    StoredStreamed,
}

/// The streamed layers of a stored base: each layer's frozen linears with their `[n, k]`, and the layer held now.
struct BaseWindow {
    layers: Vec<Vec<(String, (u32, u32))>>,
    held: RefCell<(Option<usize>, HashMap<String, Weight>)>,
    /// Each K-quant linear in the layout the device binds, relaid out from the stored blocks on its first load and
    /// uploaded from here on every later one: a layer is loaded twice a step (its forward, its backward), and for the
    /// routed experts the host relayout, not the copy, is what a load costs (the ledger has the measurement). About
    /// the size of the stored experts in host memory.
    relaid: RefCell<HashMap<String, gguf::KqRect>>,
}

/// The decoder layer a canonical tensor `name` belongs to.
fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("blocks.")?.split('.').next()?.parse().ok()
}

/// What the run trains and how it steps.
enum Tuning {
    Full(FullConfig),
    Lora { lr: f32, adam: Adam },
}

/// The device trainer.
pub struct DeviceTrainer<'a> {
    pub(crate) g: Gpu,
    pub(crate) ops: Ops,
    pub(crate) text: TextConfig,
    pub(crate) slots: Slots,
    table: Box<dyn Weights + 'a>,
    ps: ParamStore,
    /// `[n, k]` of every two-dimensional parameter (a vector is `[1, len]`).
    shapes: HashMap<String, (u32, u32)>,
    zero_centred: BTreeSet<String>,
    trainable: BTreeSet<String>,
    lora: BTreeMap<String, LoraSite>,
    /// The frozen linears held in their stored encoding ([`Self::lora_stored`]), outside the parameter store.
    stored: HashMap<String, Weight>,
    /// The decoder layers' frozen linears of a streamed stored base, one layer on the device at a time.
    base_window: Option<BaseWindow>,
    /// Edits written into frozen linears held in their stored encoding: each linear's f32 difference `D [n, k]` from
    /// its stored value, added by every product of it (`y += D x`), so the stored weight is never rewritten.
    deltas: RefCell<HashMap<String, (DeviceBuffer, Weight)>>,
    /// Whether a backward computes input gradients only (an edit's residual gradient): no trained tensor's gradient.
    input_only: Cell<bool>,
    /// The streams a forward that replaced rows reached at the replaced boundary (before the replacement), by boundary
    /// and token sequence: an edit's search runs the same sequences again and again with every weight unchanged, so
    /// a later forward starts there instead of running the layers below. Emptied by every change of a weight.
    reached: RefCell<HashMap<(usize, Vec<u32>), DeviceBuffer>>,
    /// Whether the routed experts run one by one through the trainer's linears (adapted or stored experts).
    linear_experts: bool,
    /// Host copies of the QSA layers' indexer tensors (frozen): the selection is made on the host.
    indexer: HashMap<String, Vec<f32>>,
    ones: DeviceBuffer,
    optim: optim::Optim,
    tuning: Tuning,
    saved: SavedPolicy,
    stream: Option<StreamedStore>,
    t: u32,
    /// The latest [`Self::forward_rows`]'s pass, held for [`Self::backward`].
    pending: Option<Pending>,
}

/// One sequence as the device trains it: its tokens, the target of each position ([`model::IGNORE`] where the
/// position is not scored) and each position's loss weight.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub tokens: Vec<u32>,
    pub targets: Vec<u32>,
    pub weights: Vec<f32>,
}

impl Row {
    /// Next-token prediction over `ex`: position `t` predicts token `t + 1` at the example's weight (1 without
    /// weights), the last position nothing.
    fn next_token(ex: &Example) -> Row {
        let n = ex.tokens.len();
        let weights: Vec<f32> = (0..n).map(|t| if t + 1 < n { ex.weights.as_ref().map_or(1.0, |w| w[t]) } else { 0.0 }).collect();
        let targets = (0..n).map(|t| if weights[t] != 0.0 { ex.tokens[t + 1] } else { IGNORE }).collect();
        Row { tokens: ex.tokens.clone(), targets, weights }
    }
}

/// One sequence's forward state at a layer boundary, as the batch moves through the layers together.
struct Seq {
    row: Row,
    tokens: DeviceBuffer,
    rows: u32,
}

/// A batch after its forward and head, held until its backward runs.
struct Pending {
    seqs: Vec<Seq>,
    stack: Stack,
    heads: Vec<Head>,
    routes: Vec<Vec<LayerRoute>>,
    /// The boundary whose rows the forward replaced, when it replaced some.
    replaced: Option<usize>,
}

/// What one sublayer stack's forward keeps for the backward, per sequence.
pub(crate) struct LayerActs {
    ple: Option<ple::PleActs>,
    attn: ResidualActs,
    mixer: MixerActs,
    mixer_out: DeviceBuffer,
    mlp: ResidualActs,
    moe: moe::MoeActs,
    moe_out: DeviceBuffer,
}

enum MixerActs {
    Gdn(gdn::GdnActs),
    Qsa(qsa::QsaActs),
}

/// A gated residual's forward, kept for its backward.
pub(crate) struct ResidualActs {
    x: DeviceBuffer,
    normed: DeviceBuffer,
    per_stream: DeviceBuffer,
    pre: DeviceBuffer,
    hidden: DeviceBuffer,
    logits: DeviceBuffer,
    pub(crate) read: DeviceBuffer,
    inject: Option<DeviceBuffer>,
}

/// The head of one sequence: the final streams' read, the logits' gradient and the per-position cross-entropy.
struct Head {
    read: ResidualActs,
    dlogits: DeviceBuffer,
}

/// The result of one forward and backward over a batch.
pub struct DeviceStep {
    /// The weighted mean cross-entropy of the batch, before any update.
    pub loss: f64,
    /// Each sequence's routing and selection.
    pub routes: Vec<Routes>,
    /// Layer caches the saved-activation policy held after the forward: every layer's when keeping, none when
    /// recomputing.
    pub held_layers: usize,
}

/// The layers' inputs (one stream buffer per sequence) and their caches, under the saved-activation policy.
type Stack = BlockStack<Vec<DeviceBuffer>, Option<Vec<LayerActs>>>;

/// A batch after its layers: each sequence's final streams, the stack and each sequence's per-layer routes.
type Forwarded = (Vec<DeviceBuffer>, Stack, Vec<Vec<LayerRoute>>);

impl<'a> DeviceTrainer<'a> {
    /// A full fine-tune of `model` from `params` (the stored convention, [`crate::train::load`]) on `gpu` (holding
    /// [`pipelines`]), every tensor `cfg.targets` names trained with the device AdamW.
    pub fn full(gpu: Gpu, model: &Qwen4Config, params: &Params<f32>, table: impl Weights + 'a, cfg: FullConfig) -> Result<DeviceTrainer<'a>, String> {
        let trainable = crate::train::full_trainable(model, cfg.targets)?;
        Self::build(gpu, model, Base::F32(params), Box::new(table), trainable, Vec::new(), Tuning::Full(cfg))
    }

    /// LoRA over the frozen `params`: the adapter's tensors (named by `model::adapter`, a down factor `[rank, in]` and
    /// an up factor `[out, rank]` per site, as [`crate::train::Adapter::to_tensors`] writes them) are the only trained
    /// parameters, each site adding `scale * B A`. A routed expert's site runs its expert through the trainer's
    /// linears ([`moe`]'s expert-by-expert path).
    pub fn lora(gpu: Gpu, model: &Qwen4Config, params: &Params<f32>, table: impl Weights + 'a, adapter: &[(String, Vec<usize>, Vec<f32>)], scale: f32, lr: f32) -> Result<DeviceTrainer<'a>, String> {
        Self::build(gpu, model, Base::F32(params), Box::new(table), BTreeSet::new(), adapter.to_vec(), Tuning::Lora { lr, adam: Adam::default() }).map(|mut t| {
            t.lora.values_mut().for_each(|s| s.scale = scale);
            t
        })
    }

    /// [`Self::lora`] over the frozen base of `source` held as it is stored: every frozen linear (the routed experts,
    /// the projections, the embedding and head) uploaded in its stored encoding the way the serving decoder holds it
    /// (`crate::device::Upload`: BF16, FP8 blocks, int8 for Q8_0, the K-quants), never widened to f32; the gains,
    /// convolutions, gates and the indexer (small) in f32. The products and their input gradients run through the
    /// op façade's dequantizing kernels for each tier (`Ops::matmul`, `Ops::matmul_dx`), so the base gets no weight
    /// gradient and only the factors train. With [`BaseResidency::Streamed`] only one decoder layer's linears are on the
    /// device at a time: each is uploaded from `source` before the layer's forward and again before its backward, so
    /// the device holds the embedding, the head, one layer and the training state, whatever the depth.
    pub fn lora_stored(gpu: Gpu, model: &Qwen4Config, source: impl Weights + 'a, adapter: &[(String, Vec<usize>, Vec<f32>)], scale: f32, lr: f32, residency: BaseResidency) -> Result<DeviceTrainer<'a>, String> {
        let base = match residency {
            BaseResidency::Resident => Base::Stored,
            BaseResidency::Streamed => Base::StoredStreamed,
        };
        Self::build(gpu, model, base, Box::new(source), BTreeSet::new(), adapter.to_vec(), Tuning::Lora { lr, adam: Adam::default() }).map(|mut t| {
            t.lora.values_mut().for_each(|s| s.scale = scale);
            t
        })
    }

    /// The trainer over `base`: the f32 parameters given (the stored convention), or `table`'s tensors with the frozen
    /// linears in their stored encoding (all resident, or each layer's streamed) and the rest decoded to f32.
    fn build(gpu: Gpu, model: &Qwen4Config, base: Base<'_>, table: Box<dyn Weights + 'a>, trainable: BTreeSet<String>, adapter: Vec<(String, Vec<usize>, Vec<f32>)>, tuning: Tuning) -> Result<DeviceTrainer<'a>, String> {
        let text = model.text.clone();
        let held = crate::train::params::held_params(model)?;
        let mut shapes = HashMap::new();
        let mut zero_centred = BTreeSet::new();
        let mut roles = Vec::new();
        let mut init: HashMap<String, Vec<f32>> = HashMap::new();
        let mut ops = Ops::new(gpu.share())?;
        let indexer_names: BTreeSet<String> = text
            .layer_types
            .iter()
            .enumerate()
            .filter(|(_, ty)| **ty == LayerType::FullAttention)
            .flat_map(|(l, _)| crate::train::qsa::INDEXER_LEAVES.iter().map(move |leaf| format!("blocks.{l}.self_attn.{leaf}")))
            .collect();
        // A tensor in the stored convention (a zero-centred gain without its 1).
        let params = match base {
            Base::F32(p) => Some(p),
            Base::Stored | Base::StoredStreamed => None,
        };
        let read = |name: &str, zc: bool| -> Result<Vec<f32>, String> {
            match params {
                Some(p) => Ok(p.get(name)?.to_vec()),
                None => {
                    let mut v = table.tensor(name)?;
                    if zc {
                        v.iter_mut().for_each(|g| *g -= 1.0);
                    }
                    Ok(v)
                }
            }
        };
        let mut stored = HashMap::new();
        let mut streamed: Vec<Vec<(String, (u32, u32))>> = vec![Vec::new(); text.num_hidden_layers];
        if params.is_none() {
            // As the serving decoder holds them: int8 and K-quant weights stay packed on a device without native int8
            // products, read as floats.
            ops.hold_packed_by_float_read();
        }
        for (name, shape, zc) in &held {
            // A vector is one row; a higher-rank tensor (a depthwise convolution's `[c, 1, taps]`) its first axis by
            // the rest.
            let (n, k) = match shape.as_slice() {
                [len] => (1, *len as u32),
                [n, rest @ ..] if !rest.is_empty() => (*n as u32, rest.iter().product::<usize>() as u32),
                other => return Err(format!("qwen4exp device trainer: {name} has shape {other:?}")),
            };
            shapes.insert(name.clone(), (n, k));
            if *zc {
                zero_centred.insert(name.clone());
            }
            let linear = shape.len() == 2 && name.ends_with(".weight") && !indexer_names.contains(name);
            if params.is_none() && linear && !trainable.contains(name) {
                if let (Base::StoredStreamed, Some(l)) = (base, layer_of(name)) {
                    streamed[l].push((name.clone(), (n, k)));
                    continue;
                }
                let up = crate::device::Upload::new(&gpu, &ops, table.as_ref());
                stored.insert(name.clone(), up.linear(name, n as usize, k as usize)?);
                continue;
            }
            let role = if trainable.contains(name) { Role::Trainable } else { Role::Frozen };
            roles.push((name.clone(), (n * k) as usize, role));
            init.insert(name.clone(), read(name, *zc)?);
        }
        let mut lora = BTreeMap::new();
        let mut factors: HashMap<String, (Vec<usize>, Vec<f32>)> = adapter.into_iter().map(|(n, s, d)| (n, (s, d))).collect();
        // In the model's parameter order, never a hash map's: the store lays the trained tensors out in the order they
        // are registered, and a clipped step reduces their gradient norm in that order, so another order is another
        // f32 sum and another update: two runs of one seed would part, and a resumed run leave the one it continued.
        for (site, _, _) in &held {
            let Some(&(n, k)) = shapes.get(site) else { continue };
            let Some(stem) = site.strip_suffix(".weight") else { continue };
            let (a, b) = model::adapter::device::lora_names(stem);
            let (Some((sa, da)), Some((sb, db))) = (factors.remove(&a), factors.remove(&b)) else { continue };
            let rank = match (sa.as_slice(), sb.as_slice()) {
                ([r, c], [o, r2]) if *c as u32 == k && *o as u32 == n && r == r2 && *r > 0 => *r as u32,
                _ => return Err(format!("qwen4exp device trainer: the adapter of {site} [{n}, {k}] has factors {sa:?} and {sb:?}")),
            };
            for (name, data, shape) in [(&a, da, (rank, k)), (&b, db, (n, rank))] {
                shapes.insert(name.clone(), shape);
                roles.push((name.clone(), data.len(), Role::Trainable));
                init.insert(name.clone(), data);
            }
            lora.insert(site.clone(), LoraSite { a, b, rank, scale: 1.0 });
        }
        if let Some(name) = factors.keys().next() {
            return Err(format!("qwen4exp device trainer: adapter tensor {name} adapts no parameter of the model"));
        }
        let indexer = indexer_names.iter().map(|name| Ok((name.clone(), init.get(name).cloned().ok_or_else(|| format!("qwen4exp device trainer: no indexer tensor {name}"))?))).collect::<Result<HashMap<_, _>, String>>()?;
        // Experts with an adapter or in a stored encoding run one by one through the trainer's linears.
        let linear_experts = lora.keys().chain(stored.keys()).chain(streamed.iter().flatten().map(|(n, _)| n)).any(|n| n.contains(".mlp.experts."));
        let base_window = matches!(base, Base::StoredStreamed).then(|| BaseWindow { layers: streamed, held: RefCell::new((None, HashMap::new())), relaid: RefCell::new(HashMap::new()) });
        let ps = ParamStore::new_with_roles(&gpu, roles, &init);
        drop(init);
        let trained: BTreeSet<String> = ps.trainable.iter().map(|(n, _)| n.clone()).collect();
        let ones_len = shapes.values().map(|&(n, k)| n.max(k)).max().unwrap_or(1).max(text.hc.count as u32 * text.hidden_size as u32);
        let ones = gpu.storage_init("qwen4exp_train_ones", &vec![1.0; ones_len as usize]);
        let k = |name: &str| model::block::kernel_slot(&gpu, name);
        let optim = optim::Optim::new(k("adamw"), k("gradnorm_sq"), k("grad_scale"), k("clip_coef"), k("grad_scale_buf"));
        let slots = Slots::resolve(&gpu);
        let saved = match &tuning {
            Tuning::Full(c) => c.saved,
            Tuning::Lora { .. } => SavedPolicy::Keep,
        };
        Ok(DeviceTrainer { g: gpu, ops, text, slots, table, ps, shapes, zero_centred, trainable: trained, lora, stored, base_window, deltas: RefCell::new(HashMap::new()), input_only: Cell::new(false), reached: RefCell::new(HashMap::new()), linear_experts, indexer, ones, optim, tuning, saved, stream: None, t: 0, pending: None })
    }

    /// How many frozen linears are held in their stored encoding ([`Self::lora_stored`]), by the tier holding them.
    pub fn stored_tiers(&self) -> Vec<(gpu_core::select::Dtype, usize)> {
        let mut tiers: Vec<(gpu_core::select::Dtype, usize)> = Vec::new();
        for w in self.stored.values() {
            match tiers.iter_mut().find(|(d, _)| *d == w.dtype()) {
                Some((_, n)) => *n += 1,
                None => tiers.push((w.dtype(), 1)),
            }
        }
        tiers
    }

    /// The tensors the run trains (the adapter's factors under LoRA).
    pub fn trainable(&self) -> &BTreeSet<String> {
        &self.trainable
    }

    /// Keep every layer's activations, or rebuild each from its input in the backward.
    pub fn set_saved_policy(&mut self, policy: SavedPolicy) {
        self.saved = policy;
    }

    /// Stream the layers of a full fine-tune through a window of the device (`precision`: a training-precision spec
    /// such as `weights=f32,window=1`, `model::TrainPrecision`), the shared layer-streaming trainer
    /// (`model::streamed::StreamedStore`): only the window's layers are on the device, each layer is updated as its
    /// gradient completes, and a step is one micro-batch.
    pub fn stream_layers(&mut self, precision: &str) -> Result<(), String> {
        if !matches!(self.tuning, Tuning::Full(_)) {
            return Err("qwen4exp device trainer: only a full fine-tune streams its layers".into());
        }
        if self.stream.is_some() {
            return Err("qwen4exp device trainer: the layers already stream".into());
        }
        let cfg = model::TrainPrecision::parse(precision)?.resident_config(None)?.ok_or_else(|| format!("qwen4exp device trainer: {precision:?} names no resident window"))?;
        let stream = StreamedStore::convert(&self.g, &mut self.ps, cfg, &model::streamed::blocks_layer).map_err(|e| format!("qwen4exp device trainer: {e}"))?;
        self.optim.invalidate();
        self.stream = Some(stream);
        Ok(())
    }

    /// The current value of parameter `name`; a frozen linear held in its stored encoding decoded from the release,
    /// with any edit written into it.
    pub fn read_weight(&self, name: &str) -> Result<Vec<f32>, String> {
        if let Some(s) = self.stream.as_ref().filter(|s| s.holds(name)) {
            return s.read_weight(&self.g, name).map_err(|e| e.to_string());
        }
        if self.holds_stored(name) {
            let mut w = self.table.tensor(name)?;
            if let Some((d, _)) = self.deltas.borrow().get(name) {
                let (n, k) = self.shape_of(name);
                let delta = self.g.read(d, (n * k) as usize);
                w.iter_mut().zip(delta).for_each(|(v, dv)| *v += dv);
            }
            return Ok(w);
        }
        self.check(name)?;
        Ok(self.ps.read_weight(&self.g, name))
    }

    /// Whether `name` is a frozen linear held in its stored encoding (resident or streamed by layer).
    fn holds_stored(&self, name: &str) -> bool {
        self.stored.contains_key(name) || self.base_window.as_ref().is_some_and(|w| w.layers.iter().flatten().any(|(n, _)| n == name))
    }

    /// The gradient [`Self::gradients`] left for trained parameter `name`.
    pub fn read_grad(&self, name: &str) -> Result<Vec<f32>, String> {
        if !self.trainable.contains(name) {
            return Err(format!("qwen4exp device trainer: {name} is not trained"));
        }
        Ok(self.ps.read_grad(&self.g, name))
    }

    /// Live device bytes, where the backend accounts for its allocations.
    pub fn live_bytes(&self) -> Option<u64> {
        self.g.memory_usage().map(|u| u.live)
    }

    fn check(&self, name: &str) -> Result<(), String> {
        if self.holds_stored(name) {
            return Err(format!("qwen4exp device trainer: {name} is a frozen base linear held in its stored encoding"));
        }
        if self.ps.holds(name) {
            Ok(())
        } else {
            Err(format!("qwen4exp device trainer: no parameter {name}"))
        }
    }

    // ---- primitives -------------------------------------------------------------------------------------------

    pub(crate) fn shape_of(&self, name: &str) -> (u32, u32) {
        *self.shapes.get(name).unwrap_or_else(|| panic!("qwen4exp device trainer: no parameter {name}"))
    }

    fn weight(&self, name: &str) -> Weight {
        if let Some(w) = self.stored.get(name) {
            return w.clone();
        }
        if let Some(w) = self.base_window.as_ref().and_then(|b| b.held.borrow().1.get(name).cloned()) {
            return w;
        }
        let (n, k) = self.shape_of(name);
        Weight::dense_f32(self.ps.w(name).clone(), n, k)
    }

    /// Bring decoder layer `layer`'s frozen linears of a streamed stored base onto the device, the layer held before
    /// released; nothing for any other build, or when `layer` is the one held.
    fn load_base_layer(&self, layer: usize) -> Result<(), String> {
        let Some(window) = &self.base_window else { return Ok(()) };
        let mut held = window.held.borrow_mut();
        if held.0 == Some(layer) {
            return Ok(());
        }
        held.1.clear();
        held.0 = None;
        let up = crate::device::Upload::new(&self.g, &self.ops, self.table.as_ref());
        let mut relaid = window.relaid.borrow_mut();
        for (name, (n, k)) in &window.layers[layer] {
            let (n, k) = (*n as usize, *k as usize);
            let tier = self.table.stored_tier(name)?;
            let w = match (tier, up.stored.as_deref()) {
                (gpu_core::select::Dtype::Q4K | gpu_core::select::Dtype::Q8K, Some(view)) => {
                    if !relaid.contains_key(name) {
                        let rect = gguf::try_kq_rect(view, name, k, 0, n, 0, k).filter(|r| gguf::held_tier(r.3.ty) == tier).ok_or_else(|| format!("qwen4exp device trainer: {name} is not lent as {tier:?} blocks"))?;
                        relaid.insert(name.clone(), rect);
                    }
                    gguf::upload_kq_rect(&self.ops, &relaid[name])
                }
                _ => up.linear(name, n, k)?,
            };
            held.1.insert(name.clone(), w);
        }
        held.0 = Some(layer);
        Ok(())
    }

    /// Whether the routed experts run one by one through [`Self::lin`] (see [`moe`]).
    pub(crate) fn linear_experts(&self) -> bool {
        self.linear_experts
    }

    pub(crate) fn w(&self, name: &str) -> &DeviceBuffer {
        self.ps.w(name)
    }

    /// The gradient buffer of `name` when it trains.
    pub(crate) fn grad(&self, name: &str) -> Option<&DeviceBuffer> {
        (!self.input_only.get() && self.trainable.contains(name)).then(|| self.ps.g(name))
    }

    /// The gain `name` as the kernels apply it: `1 + w` for a zero-centred gain, `w` otherwise. Its gradient is the
    /// stored tensor's.
    pub(crate) fn gain(&self, s: &mut Vec<Step>, name: &str) -> DeviceBuffer {
        let w = self.ps.w(name);
        if !self.zero_centred.contains(name) {
            return w.clone();
        }
        let len = self.ps.numel(name) as u32;
        let out = self.g.storage(u64::from(len));
        s.push(self.g.step(self.slots.add2, &[w, &self.ones, &out], &[len], len));
        out
    }

    /// `y [rows, n] = x [rows, k] @ (W + scale B A)ᵀ` for the parameter `name`.
    pub(crate) fn lin(&self, s: &mut Vec<Step>, name: &str, x: &DeviceBuffer, rows: u32) -> DeviceBuffer {
        let w = self.weight(name);
        let y = self.g.storage(u64::from(rows) * u64::from(w.n()));
        let act = self.ops.act_for(s, &[&w], x, 0, rows, w.k());
        self.ops.matmul(s, &w, &act, &y, 0);
        if let Some(site) = self.lora.get(name) {
            let (a, b) = (self.weight(&site.a), self.weight(&site.b));
            let xa = self.g.storage(u64::from(rows * site.rank));
            let act = self.ops.act_for(s, &[&a], x, 0, rows, a.k());
            self.ops.matmul(s, &a, &act, &xa, 0);
            let delta = self.g.storage(u64::from(rows) * u64::from(w.n()));
            let act = self.ops.act_for(s, &[&b], &xa, 0, rows, b.k());
            self.ops.matmul(s, &b, &act, &delta, 0);
            let total = rows * w.n();
            s.push(self.g.step(self.slots.axpy, &[&y, &delta], &[total, f(site.scale)], total));
        }
        if let Some((_, d)) = self.deltas.borrow().get(name) {
            let edit = self.g.storage(u64::from(rows) * u64::from(w.n()));
            let act = self.ops.act_for(s, &[d], x, 0, rows, d.k());
            self.ops.matmul(s, d, &act, &edit, 0);
            let total = rows * w.n();
            s.push(self.g.step(self.slots.axpy, &[&y, &edit], &[total, f(1.0)], total));
        }
        y
    }

    /// The backward of [`Self::lin`] for `dy [rows, n]`: the input gradient into `dx` (overwritten, or added with
    /// `accumulate`) when given, the weight's gradient when it trains, the adapter's when the site is adapted.
    pub(crate) fn lin_bwd(&self, s: &mut Vec<Step>, name: &str, x: &DeviceBuffer, dy: &DeviceBuffer, rows: u32, dx: Option<(&DeviceBuffer, bool)>) {
        let w = self.weight(name);
        let (n, k) = (w.n(), w.k());
        if let Some((dx, accumulate)) = dx {
            self.ops.matmul_dx(s, &w, dy, rows, dx, accumulate);
        }
        if let Some(gw) = self.grad(name) {
            self.ops.matmul_dw(s, x, dy, rows, n, k, gw);
        }
        if let Some(site) = self.lora.get(name) {
            let (a, b, r) = (self.weight(&site.a), self.weight(&site.b), site.rank);
            let train = !self.input_only.get();
            let (dys, step) = self.scaled(dy, site.scale, rows * n);
            s.push(step);
            if train {
                let xa = self.g.storage(u64::from(rows * r));
                let act = self.ops.act_for(s, &[&a], x, 0, rows, k);
                self.ops.matmul(s, &a, &act, &xa, 0);
                self.ops.matmul_dw(s, &xa, &dys, rows, n, r, self.ps.g(&site.b));
            }
            let dxa = self.g.storage(u64::from(rows * r));
            self.ops.matmul_dx(s, &b, &dys, rows, &dxa, false);
            if train {
                self.ops.matmul_dw(s, x, &dxa, rows, r, k, self.ps.g(&site.a));
            }
            if let Some((dx, _)) = dx {
                self.ops.matmul_dx(s, &a, &dxa, rows, dx, true);
            }
        }
        if let (Some((_, d)), Some((dx, _))) = (self.deltas.borrow().get(name), dx) {
            self.ops.matmul_dx(s, d, dy, rows, dx, true);
        }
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

    /// `out += s * x` over `total` elements.
    pub(crate) fn axpy(&self, out: &DeviceBuffer, x: &DeviceBuffer, s: f32, total: u32) -> Step {
        self.g.step(self.slots.axpy, &[out, x], &[total, f(s)], total)
    }

    pub(crate) fn silu(&self, x: &DeviceBuffer, total: u32) -> (DeviceBuffer, Step) {
        let out = self.g.storage(u64::from(total));
        let step = self.g.step(self.slots.silu, &[x, &out], &[total], total);
        (out, step)
    }

    /// `dx = dy * silu'(x)`.
    pub(crate) fn silu_bwd(&self, x: &DeviceBuffer, dy: &DeviceBuffer, total: u32) -> (DeviceBuffer, Step) {
        let out = self.g.storage(u64::from(total));
        let step = self.g.step(self.slots.silu_bwd, &[x, dy, &out], &[total], total);
        (out, step)
    }

    pub(crate) fn mul(&self, a: &DeviceBuffer, b: &DeviceBuffer, total: u32) -> (DeviceBuffer, Step) {
        let out = self.g.storage(u64::from(total));
        let step = self.g.step(self.slots.mul, &[a, b, &out], &[total], total);
        (out, step)
    }

    /// Copies `rows` rows of `cnt` words from `src` (row stride, offset) to `dst` (row stride, offset).
    pub(crate) fn copy_rows(&self, src: &DeviceBuffer, dst: &DeviceBuffer, rows: u32, cnt: u32, (src_stride, src_off): (u32, u32), (dst_stride, dst_off): (u32, u32)) -> Step {
        self.g.step(self.slots.copy_cols, &[src, dst], &[rows, cnt, src_stride, src_off, dst_stride, dst_off], rows * cnt)
    }

    /// `out [rows, streams * d]`: each `d`-wide stream RMS-normalised and scaled by its slice of `gain`.
    pub(crate) fn rms_streams(&self, x: &DeviceBuffer, gain: &DeviceBuffer, rows: u32, streams: u32, d: u32) -> (DeviceBuffer, Step) {
        let out = self.g.storage(u64::from(rows * streams * d));
        let step = self.g.dispatch(self.slots.rmsnorm_streams, &[x, gain, &out], &[d, streams, rows, f(self.text.rms_norm_eps as f32)], gpu_core::Dispatch::Workgroups(rows * streams));
        (out, step)
    }

    /// The backward of [`Self::rms_streams`]: the input gradient, and the gain's gradient summed over the rows into
    /// `name`'s gradient when it trains.
    pub(crate) fn rms_streams_bwd(&self, s: &mut Vec<Step>, name: &str, x: &DeviceBuffer, gain: &DeviceBuffer, dy: &DeviceBuffer, rows: u32, streams: u32, d: u32) -> DeviceBuffer {
        let (dx, dwrow) = (self.g.storage(u64::from(rows * streams * d)), self.g.storage(u64::from(rows * streams * d)));
        s.push(self.g.dispatch(self.slots.rmsnorm_streams_bwd, &[x, gain, dy, &dx, &dwrow], &[d, streams, rows, f(self.text.rms_norm_eps as f32)], gpu_core::Dispatch::Workgroups(rows * streams)));
        if let Some(gw) = self.grad(name) {
            let width = streams * d;
            s.push(self.g.step(self.slots.bias_grad, &[&dwrow, gw], &[rows, width], width));
        }
        dx
    }

    // ---- gated residual ---------------------------------------------------------------------------------------

    fn residual_name(prefix: &str, leaf: &str) -> String {
        format!("{prefix}.{leaf}.weight")
    }

    /// The read of `prefix`'s gated residual over the streams `x [rows, hc * hidden]`, and its inject logits.
    pub(crate) fn residual_fwd(&self, prefix: &str, x: &DeviceBuffer, rows: u32, inject: bool) -> ResidualActs {
        let (hc, d) = (self.text.hc.count as u32, self.text.hidden_size as u32);
        let width = rows * hc * d;
        let mut s = Vec::new();
        let gain = self.gain(&mut s, &Self::residual_name(prefix, "hc_norm"));
        let (normed, step) = self.rms_streams(x, &gain, rows, hc, d);
        s.push(step);
        let (per_stream, step) = self.scaled(&normed, 1.0 / hc as f32, width);
        s.push(step);
        let down = Self::residual_name(prefix, "input_mix_weight_down");
        let pre = self.lin(&mut s, &down, &per_stream, rows);
        let rank = self.shape_of(&down).0;
        let (hidden, step) = self.silu(&pre, rows * rank);
        s.push(step);
        let logits = self.lin(&mut s, &Self::residual_name(prefix, "input_mix_weight_up"), &hidden, rows);
        let read = self.g.storage(u64::from(rows * d));
        s.push(self.g.step(self.slots.read, &[&normed, &logits, &read], &[rows, hc, d], rows * d));
        let inject = inject.then(|| self.lin(&mut s, &Self::residual_name(prefix, "block_inject_weight"), &per_stream, rows));
        self.g.submit(&[], &s);
        ResidualActs { x: x.clone(), normed, per_stream, pre, hidden, logits, read, inject }
    }

    /// The backward of [`Self::residual_fwd`] from the read's gradient and (with an inject) the inject logits'
    /// gradient: the streams' gradient through the read and the gates, without the write's identity path.
    pub(crate) fn residual_bwd(&self, prefix: &str, a: &ResidualActs, dread: &DeviceBuffer, dinject: Option<&DeviceBuffer>, rows: u32) -> DeviceBuffer {
        let (hc, d) = (self.text.hc.count as u32, self.text.hidden_size as u32);
        let width = rows * hc * d;
        let mut s = Vec::new();
        let (dn, du) = (self.g.storage(u64::from(width)), self.g.storage(u64::from(width)));
        s.push(self.g.step(self.slots.read_bwd, &[dread, &a.normed, &a.logits, &dn, &du], &[rows, hc, d], width));
        let down = Self::residual_name(prefix, "input_mix_weight_down");
        let rank = self.shape_of(&down).0;
        let dhidden = self.g.storage(u64::from(rows * rank));
        self.lin_bwd(&mut s, &Self::residual_name(prefix, "input_mix_weight_up"), &a.hidden, &du, rows, Some((&dhidden, false)));
        let (dpre, step) = self.silu_bwd(&a.pre, &dhidden, rows * rank);
        s.push(step);
        let dper = self.g.storage(u64::from(width));
        self.lin_bwd(&mut s, &down, &a.per_stream, &dpre, rows, Some((&dper, false)));
        if let (Some(dq), Some(_)) = (dinject, &a.inject) {
            self.lin_bwd(&mut s, &Self::residual_name(prefix, "block_inject_weight"), &a.per_stream, dq, rows, Some((&dper, true)));
        }
        s.push(self.axpy(&dn, &dper, 1.0 / hc as f32, width));
        let norm = Self::residual_name(prefix, "hc_norm");
        let gain = self.gain(&mut s, &norm);
        let dx = self.rms_streams_bwd(&mut s, &norm, &a.x, &gain, &dn, rows, hc, d);
        self.g.submit(&[], &s);
        dx
    }

    /// `x + 2 sigmoid(inject) * out` into every stream.
    pub(crate) fn write(&self, x: &DeviceBuffer, out: &DeviceBuffer, inject: &DeviceBuffer, rows: u32) -> DeviceBuffer {
        let (hc, d) = (self.text.hc.count as u32, self.text.hidden_size as u32);
        let y = self.g.storage(u64::from(rows * hc * d));
        self.g.submit(&[], &[self.g.step(self.slots.write, &[x, out, inject, &y], &[rows, hc, d], rows * hc * d)]);
        y
    }

    /// The backward of [`Self::write`]: the block output's and the inject logits' gradients (the streams' own is `dy`).
    pub(crate) fn write_bwd(&self, dy: &DeviceBuffer, out: &DeviceBuffer, inject: &DeviceBuffer, rows: u32) -> (DeviceBuffer, DeviceBuffer) {
        let (hc, d) = (self.text.hc.count as u32, self.text.hidden_size as u32);
        let (dout, dq) = (self.g.storage(u64::from(rows * d)), self.g.storage(u64::from(rows * hc)));
        self.g.submit(&[], &[self.g.step(self.slots.write_bwd, &[dy, out, inject, &dout, &dq], &[rows, hc, d], rows * d + rows * hc)]);
        (dout, dq)
    }

    // ---- layers -----------------------------------------------------------------------------------------------

    fn layer_fwd(&self, layer: usize, seq: &Seq, x: &DeviceBuffer, replay: Option<&LayerRoute>, routes: &mut LayerRoute) -> Result<(DeviceBuffer, LayerActs), String> {
        let text = &self.text;
        let rows = seq.rows;
        let (ple, x) = match text.ple.layers.iter().position(|&l| l == layer) {
            Some(index) => {
                let (out, acts) = ple::forward(self, layer, index, &seq.row.tokens, x)?;
                (Some(acts), out)
            }
            None => (None, x.clone()),
        };
        let attn = self.residual_fwd(&format!("blocks.{layer}.attn_hyper_connection"), &x, rows, true);
        let (mixer_out, mixer) = match text.layer_types[layer] {
            LayerType::LinearAttention => {
                let (o, a) = gdn::forward(self, layer, &attn.read, rows);
                (o, MixerActs::Gdn(a))
            }
            LayerType::FullAttention => {
                let (o, a) = qsa::forward(self, layer, &attn.read, rows, replay.and_then(|r| r.selection.as_ref()))?;
                routes.selection = Some(a.selection().clone());
                (o, MixerActs::Qsa(a))
            }
        };
        let mid = self.write(&x, &mixer_out, attn.inject.as_ref().expect("an attention residual injects"), rows);
        let mlp = self.residual_fwd(&format!("blocks.{layer}.mlp_hyper_connection"), &mid, rows, true);
        let (moe_out, moe, experts) = moe::forward(self, layer, &mlp.read, rows, replay.map(|r| r.experts.as_slice()))?;
        routes.experts = experts;
        let out = self.write(&mid, &moe_out, mlp.inject.as_ref().expect("an MLP residual injects"), rows);
        Ok((out, LayerActs { ple, attn, mixer, mixer_out, mlp, moe, moe_out }))
    }

    fn layer_bwd(&self, layer: usize, seq: &Seq, a: &LayerActs, dout: &DeviceBuffer) -> Result<DeviceBuffer, String> {
        let text = &self.text;
        let rows = seq.rows;
        let width = rows * text.hc.count as u32 * text.hidden_size as u32;
        let (dmoe, dq2) = self.write_bwd(dout, &a.moe_out, a.mlp.inject.as_ref().expect("injects"), rows);
        let dread = moe::backward(self, layer, &a.moe, &a.mlp.read, &dmoe, rows);
        let dmid_r = self.residual_bwd(&format!("blocks.{layer}.mlp_hyper_connection"), &a.mlp, &dread, Some(&dq2), rows);
        let (dmid, step) = self.add(&dmid_r, dout, width);
        self.g.submit(&[], &[step]);
        let (dmix, dq1) = self.write_bwd(&dmid, &a.mixer_out, a.attn.inject.as_ref().expect("injects"), rows);
        let dread = match &a.mixer {
            MixerActs::Gdn(g) => gdn::backward(self, layer, g, &a.attn.read, &dmix, rows),
            MixerActs::Qsa(q) => qsa::backward(self, layer, q, &a.attn.read, &dmix, rows)?,
        };
        let dx_r = self.residual_bwd(&format!("blocks.{layer}.attn_hyper_connection"), &a.attn, &dread, Some(&dq1), rows);
        let (dx, step) = self.add(&dx_r, &dmid, width);
        self.g.submit(&[], &[step]);
        match &a.ple {
            Some(p) => Ok(ple::backward(self, layer, p, &dx, rows)),
            None => Ok(dx),
        }
    }

    fn head_name(&self) -> &'static str {
        if self.text.tie_word_embeddings {
            "tok.weight"
        } else {
            "lm_head.weight"
        }
    }

    /// The streams entering layer 0 for `seq`: its embedding rows repeated into every stream.
    fn embed(&self, seq: &Seq) -> DeviceBuffer {
        let (hc, d) = (self.text.hc.count as u32, self.text.hidden_size as u32);
        let rows = seq.rows;
        let mut s = Vec::new();
        let embedded = self.g.storage(u64::from(rows * d));
        self.ops.embed(&mut s, &self.weight("tok.weight"), &seq.tokens, rows, &embedded);
        let x = self.g.storage(u64::from(rows * hc * d));
        s.push(self.g.step(self.slots.kv_expand, &[&embedded, &x], &[rows, hc, hc, d, d, hc * d, 0], rows * hc * d));
        self.g.submit(&[], &s);
        x
    }

    /// The head of `seq` over its final streams: the weighted cross-entropy sum, each position's cross-entropy (0 where
    /// it is not scored) and the logits' gradient scaled by `1 / denom`.
    fn head_fwd(&self, seq: &Seq, x: &DeviceBuffer, denom: f64) -> (f64, Vec<f32>, Head) {
        let (rows, vocab) = (seq.rows, self.text.vocab_size as u32);
        let read = self.residual_fwd("hyper_connection_mixer", x, rows, false);
        let mut s = Vec::new();
        let logits = self.lin(&mut s, self.head_name(), &read.read, rows);
        let tgt = self.g.storage(rows as u64);
        self.g.write(&tgt, &seq.row.targets);
        let (stats, ce, raw) = (self.g.storage(2 * rows as u64), self.g.storage(rows as u64), self.g.storage(u64::from(rows) * u64::from(vocab)));
        s.push(self.g.step(self.slots.ce_stats, &[&logits, &tgt, &stats], &[rows, vocab, IGNORE], rows));
        s.push(self.g.step(self.slots.ce_value, &[&logits, &tgt, &ce], &[rows, vocab, IGNORE], rows));
        s.push(self.g.step(self.slots.ce_grad, &[&logits, &tgt, &stats, &raw], &[rows, vocab, IGNORE, f(denom as f32)], rows * vocab));
        let wbuf = self.g.storage_init("qwen4exp_train_ce_weights", &seq.row.weights);
        let dlogits = self.g.storage(u64::from(rows) * u64::from(vocab));
        s.push(self.g.step(self.slots.scale_row, &[&raw, &wbuf, &dlogits], &[rows * vocab, vocab], rows * vocab));
        self.g.submit(&[], &s);
        let ce = self.g.read(&ce, rows as usize);
        let sum = ce.iter().zip(&seq.row.weights).zip(&seq.row.targets).filter(|(_, &t)| t != IGNORE).map(|((&c, &w), _)| f64::from(w) * f64::from(c)).sum::<f64>();
        (sum, ce, Head { read, dlogits })
    }

    fn head_bwd(&self, seq: &Seq, head: &Head) -> DeviceBuffer {
        let (rows, d) = (seq.rows, self.text.hidden_size as u32);
        let dread = self.g.storage(u64::from(rows * d));
        let mut s = Vec::new();
        self.lin_bwd(&mut s, self.head_name(), &head.read.read, &head.dlogits, rows, Some((&dread, false)));
        self.g.submit(&[], &s);
        self.residual_bwd("hyper_connection_mixer", &head.read, &dread, None, rows)
    }

    fn embed_bwd(&self, seq: &Seq, dx: &DeviceBuffer) {
        let Some(gw) = self.grad("tok.weight") else { return };
        let (hc, d, vocab) = (self.text.hc.count as u32, self.text.hidden_size as u32, self.text.vocab_size as u32);
        let rows = seq.rows;
        let de = self.g.storage(u64::from(rows * d));
        let s = [
            self.g.step(self.slots.kv_expand_bwd, &[dx, &de], &[rows, hc, hc, d, d, hc * d, 0], rows * d),
            self.g.step(self.slots.emb_bwd, &[&seq.tokens, &de, gw], &[rows, d, vocab], vocab * d),
        ];
        self.g.submit(&[], &s);
    }

    // ---- a step -----------------------------------------------------------------------------------------------

    /// `batch` as next-token rows, and the sum of their prediction weights (the loss denominator).
    fn example_rows(&self, batch: &[Example]) -> Result<(Vec<Row>, f64), String> {
        if batch.is_empty() {
            return Err("qwen4exp device trainer: an empty batch".into());
        }
        let mut total = 0f64;
        let mut rows = Vec::with_capacity(batch.len());
        for ex in batch {
            if ex.tokens.len() < 2 {
                return Err(format!("qwen4exp device trainer: a sequence of {} tokens has nothing to predict", ex.tokens.len()));
            }
            match &ex.weights {
                Some(w) if w.len() != ex.tokens.len() - 1 => return Err(format!("qwen4exp device trainer: {} weights for {} predictions", w.len(), ex.tokens.len() - 1)),
                Some(w) if w.iter().any(|v| !v.is_finite() || *v < 0.0) => return Err("qwen4exp device trainer: a prediction weight is negative or not finite".into()),
                Some(w) => total += w.iter().map(|&v| f64::from(v)).sum::<f64>(),
                None => total += (ex.tokens.len() - 1) as f64,
            }
            rows.push(Row::next_token(ex));
        }
        if total <= 0.0 {
            return Err("qwen4exp device trainer: every prediction of the batch is masked".into());
        }
        Ok((rows, total))
    }

    /// `rows` validated against the vocabulary and uploaded.
    fn sequences(&self, rows: Vec<Row>) -> Result<Vec<Seq>, String> {
        let vocab = self.text.vocab_size;
        rows.into_iter()
            .map(|row| {
                let n = row.tokens.len();
                if n == 0 || row.targets.len() != n || row.weights.len() != n {
                    return Err(format!("qwen4exp device trainer: a row of {n} tokens with {} targets and {} weights", row.targets.len(), row.weights.len()));
                }
                if let Some(t) = row.tokens.iter().chain(row.targets.iter().filter(|&&t| t != IGNORE)).find(|&&t| t as usize >= vocab) {
                    return Err(format!("qwen4exp device trainer: token id {t} is outside the {vocab}-token vocabulary"));
                }
                if row.weights.iter().any(|v| !v.is_finite() || *v < 0.0) {
                    return Err("qwen4exp device trainer: a loss weight is negative or not finite".into());
                }
                let tokens = self.g.storage(n as u64);
                self.g.write(&tokens, &row.tokens);
                Ok(Seq { row, tokens, rows: n as u32 })
            })
            .collect()
    }

    /// The forward of the first `probe.depth` layers over the batch, layer by layer, loading each layer of a streamed
    /// build first, `probe` replacing and reading along the way.
    fn forward(&self, seqs: &[Seq], replay: Option<&[Routes]>, probe: &mut edit::LayerProbe<'_>) -> Result<Forwarded, String> {
        let layers = probe.depth.min(self.text.num_hidden_layers);
        let mut stack: Stack = BlockStack::new("qwen4exp", self.saved)?;
        let mut routes: Vec<Vec<LayerRoute>> = vec![Vec::with_capacity(layers); seqs.len()];
        let (start, mut xs) = match probe.resume(self, seqs) {
            Some(resumed) => resumed,
            None => (0, seqs.iter().map(|s| self.embed(s)).collect()),
        };
        // the layers below a resumed boundary hold its streams in their place: a backward that stops at the boundary
        // never visits them
        for _ in 0..start {
            stack.push(&xs, None);
            routes.iter_mut().for_each(|r| r.push(LayerRoute::default()));
        }
        for layer in start..=layers {
            probe.reach(self, seqs, &xs, layer)?;
            if layer == layers {
                break;
            }
            if let Some(stream) = &self.stream {
                self.g.flush();
                stream.load_layer(&self.g, layer).map_err(|e| e.to_string())?;
            }
            self.load_base_layer(layer)?;
            let mut outs = Vec::with_capacity(seqs.len());
            let mut acts = Vec::with_capacity(seqs.len());
            for (i, seq) in seqs.iter().enumerate() {
                let rp = replay.map(|r| LayerRoute::of(&r[i], layer));
                let mut route = LayerRoute::default();
                let (out, a) = self.layer_fwd(layer, seq, &xs[i], rp.as_ref(), &mut route)?;
                probe.ran(self, i, seq, layer, &a);
                routes[i].push(route);
                outs.push(out);
                acts.push(a);
            }
            stack.push(&xs, Some(acts));
            xs = outs;
        }
        Ok((xs, stack, routes))
    }

    /// One forward and backward over `batch`, every trained gradient left in the store (zeroed first), replaying
    /// `replay`'s per-sequence routes when given. Not for a layer-streamed build, whose gradients live only inside its
    /// update ([`Self::step`]).
    pub fn gradients(&mut self, batch: &[Example], replay: Option<&[Routes]>) -> Result<DeviceStep, String> {
        self.unstreamed("takes its gradients inside its step")?;
        self.ps.zero_grads(&self.g);
        let (rows, total) = self.example_rows(batch)?;
        let seqs = self.sequences(rows)?;
        if replay.is_some_and(|r| r.len() != seqs.len()) {
            return Err("qwen4exp device trainer: one replayed route set per sequence".into());
        }
        let (loss, _, pending) = self.prepare(seqs, total, replay)?;
        let held_layers = pending.stack.held_caches();
        let routes = pending.routes();
        self.run_backward(&pending)?;
        Ok(DeviceStep { loss, routes, held_layers })
    }

    /// The forward and the head of a step (the loss and each sequence's per-position cross-entropy); the backward is
    /// the returned pass.
    fn prepare(&self, seqs: Vec<Seq>, denom: f64, replay: Option<&[Routes]>) -> Result<(f64, Vec<Vec<f32>>, Pending), String> {
        self.prepare_probed(seqs, denom, replay, None)
    }

    /// [`Self::prepare`] with `replace`'s rows put in place of the streams at its boundary.
    fn prepare_probed(&self, seqs: Vec<Seq>, denom: f64, replay: Option<&[Routes]>, replace: Option<&RowReplacement>) -> Result<(f64, Vec<Vec<f32>>, Pending), String> {
        let mut probe = edit::LayerProbe::whole(self.text.num_hidden_layers, replace);
        let (xs, stack, routes) = self.forward(&seqs, replay, &mut probe)?;
        let mut loss = 0f64;
        let mut heads = Vec::with_capacity(seqs.len());
        let mut ces = Vec::with_capacity(seqs.len());
        for (seq, x) in seqs.iter().zip(&xs) {
            let (sum, ce, head) = self.head_fwd(seq, x, denom);
            loss += sum / denom;
            heads.push(head);
            ces.push(ce);
        }
        Ok((loss, ces, Pending { seqs, stack, heads, routes, replaced: replace.map(|r| r.boundary) }))
    }

    /// The backward of `pending`, every trained gradient added into the store.
    fn run_backward(&self, pending: &Pending) -> Result<(), String> {
        self.run_backward_to(pending, 0).map(drop)
    }

    /// The backward of `pending` through the layers at and above `stop`: each sequence's gradient of the streams
    /// entering layer `stop` (boundary `stop`; the head's input when it is the last), every trained gradient added into
    /// the store unless the build differentiates inputs only.
    fn run_backward_to(&self, pending: &Pending, stop: usize) -> Result<Vec<DeviceBuffer>, String> {
        let pass = Backward::new(self, pending, stop);
        pass.submit_hooked(&self.g, &mut |_| {});
        pass.finish()?;
        self.g.flush();
        Ok(pass.inputs.take())
    }

    fn unstreamed(&self, what: &str) -> Result<(), String> {
        match self.stream {
            Some(_) => Err(format!("qwen4exp device trainer: a layer-streamed build {what}")),
            None => Ok(()),
        }
    }

    /// One optimizer step on `batch`; returns the loss before it. A full fine-tune steps every trained tensor with the
    /// device AdamW (clipped by the global gradient norm when the run asks); LoRA steps the adapter's factors.
    pub fn step(&mut self, batch: &[Example]) -> Result<f64, String> {
        let (lr, wd, adam, clip) = match &self.tuning {
            Tuning::Full(c) => (c.lr, c.weight_decay, c.adam, c.clip),
            Tuning::Lora { lr, adam } => (*lr, 0.0, *adam, None),
        };
        self.t += 1;
        self.reached.borrow_mut().clear();
        if let Some(stream) = &self.stream {
            self.ps.zero_grads(&self.g);
            let (rows, total) = self.example_rows(batch)?;
            let seqs = self.sequences(rows)?;
            let (loss, _, pending) = self.prepare(seqs, total, None)?;
            let pass = Backward::new(self, &pending, 0);
            let args = model::resident_ft::StepArgs { step: self.t, lr, wd, adam, clip, extra_scale: 1.0 };
            // A window runs the backward inside the update, layer by layer; every layer held runs it first.
            if !stream.is_layer_streamed() {
                pass.submit_hooked(&self.g, &mut |_| {});
                pass.finish()?;
            }
            stream.adamw_step(&self.g, &self.ps, &self.optim, &pass, &args).map_err(|e| e.to_string())?;
            pass.finish()?;
            return Ok(loss);
        }
        let step = self.gradients(batch, None)?;
        if !step.loss.is_finite() {
            return Err(format!("qwen4exp device trainer: a non-finite loss at step {}", self.t));
        }
        self.optim.step(&self.g, &self.ps, self.t, lr, wd, adam, clip, 1.0);
        Ok(step.loss)
    }

    /// The batch's loss under the current parameters (a forward and the head, no backward).
    pub fn loss(&mut self, batch: &[Example]) -> Result<f64, String> {
        let (rows, total) = self.example_rows(batch)?;
        let seqs = self.sequences(rows)?;
        let saved = std::mem::replace(&mut self.saved, SavedPolicy::Recompute);
        let result = self.prepare(seqs, total, None).map(|(loss, _, _)| loss);
        self.saved = saved;
        result
    }

    // ---- the generic model interface (`model::Model`, through `crate::train::finetune`) -----------------------

    /// The forward of `rows` with the loss divided by `denom`, its pass held for [`Self::backward`] (under the
    /// saved-activation policy): the loss and each row's per-position log-probability of its target (0 where the
    /// position is not scored). An empty batch holds nothing and has loss 0.
    pub fn forward_rows(&mut self, rows: Vec<Row>, denom: f64) -> Result<(f64, Vec<Vec<f32>>), String> {
        self.forward_rows_with(rows, denom, None)
    }

    fn forward_rows_with(&mut self, rows: Vec<Row>, denom: f64, replace: Option<&RowReplacement>) -> Result<(f64, Vec<Vec<f32>>), String> {
        self.unstreamed("runs its backward inside its update")?;
        self.pending = None;
        if rows.is_empty() {
            return Ok((0.0, Vec::new()));
        }
        if !(denom.is_finite() && denom > 0.0) {
            return Err(format!("qwen4exp device trainer: a loss denominator of {denom}"));
        }
        let seqs = self.sequences(rows)?;
        let (loss, ces, pending) = self.prepare_probed(seqs, denom, None, replace)?;
        let logprobs = pending.seqs.iter().zip(ces).map(|(seq, ce)| ce.iter().zip(&seq.row.targets).map(|(&c, &t)| if t == IGNORE { 0.0 } else { -c }).collect()).collect();
        self.pending = Some(pending);
        Ok((loss, logprobs))
    }

    /// The backward of the latest [`Self::forward_rows`], its gradients added to the ones already accumulated. A
    /// second call without a forward between them is refused.
    pub fn backward(&mut self) -> Result<(), String> {
        let pending = self.pending.take().ok_or("qwen4exp device trainer: a backward without a forward before it")?;
        if pending.replaced.is_some() {
            return Err("qwen4exp device trainer: a forward with replaced rows is differentiated only to them (replaced_rows_grad)".into());
        }
        self.run_backward(&pending)
    }

    /// Zero every trained gradient.
    pub fn zero_grads(&self) {
        self.ps.zero_grads(&self.g);
    }

    /// One AdamW update of every trained parameter at step `t` from the accumulated gradients, multiplied by
    /// `extra_scale` and clipped to the global norm `clip` when given.
    pub fn adamw_step(&mut self, t: u32, lr: f32, wd: f32, adam: Adam, clip: Option<f32>, extra_scale: f32) -> Result<(), String> {
        self.unstreamed("updates inside its backward")?;
        self.pending = None;
        self.reached.borrow_mut().clear();
        self.t = t;
        self.optim.step(&self.g, &self.ps, t, lr, wd, adam, clip, extra_scale);
        Ok(())
    }

    /// The global gradient norm the latest clipped [`Self::adamw_step`] measured.
    pub fn last_grad_norm(&self) -> Option<f32> {
        self.optim.last_grad_norm(&self.g, &self.ps)
    }

    /// The logits `[tokens.len(), vocab]` of `tokens` under the current parameters.
    pub fn logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let n = tokens.len();
        let row = Row { tokens: tokens.to_vec(), targets: vec![IGNORE; n], weights: vec![0.0; n] };
        let seqs = self.sequences(vec![row])?;
        let saved = std::mem::replace(&mut self.saved, SavedPolicy::Recompute);
        let forwarded = self.forward(&seqs, None, &mut edit::LayerProbe::whole(self.text.num_hidden_layers, None));
        self.saved = saved;
        let (xs, _, _) = forwarded?;
        let read = self.residual_fwd("hyper_connection_mixer", &xs[0], n as u32, false);
        let mut s = Vec::new();
        let logits = self.lin(&mut s, self.head_name(), &read.read, n as u32);
        self.g.submit(&[], &s);
        Ok(self.g.read(&logits, n * self.text.vocab_size))
    }

    /// Replace the value of parameter `name` (trained or frozen). A frozen linear held in its stored encoding (resident
    /// or streamed by layer) keeps it: `data`'s difference from the stored value is held in f32 beside it and added by
    /// every product (an edit's write), none when `data` is the stored value.
    pub fn write_weight(&mut self, name: &str, data: &[f32]) -> Result<(), String> {
        self.unstreamed("holds its layers off the device")?;
        self.reached.borrow_mut().clear();
        if self.holds_stored(name) {
            let (n, k) = self.shape_of(name);
            if data.len() != (n * k) as usize {
                return Err(format!("qwen4exp device trainer: {} values for {name} of {}", data.len(), n * k));
            }
            let stored = self.table.tensor(name)?;
            let delta: Vec<f32> = data.iter().zip(&stored).map(|(v, s)| v - s).collect();
            let mut deltas = self.deltas.borrow_mut();
            if delta.iter().all(|&v| v == 0.0) {
                deltas.remove(name);
            } else {
                let buf = self.g.storage_init("qwen4exp_train_edit_delta", &delta);
                deltas.insert(name.to_string(), (buf.clone(), Weight::dense_f32(buf, n, k)));
            }
            return Ok(());
        }
        self.check(name)?;
        if data.len() != self.ps.numel(name) {
            return Err(format!("qwen4exp device trainer: {} values for {name} of {}", data.len(), self.ps.numel(name)));
        }
        self.g.write_f32(self.ps.w(name), data);
        Ok(())
    }

    /// Replace the accumulated gradient of trained parameter `name`.
    pub fn write_grad(&self, name: &str, data: &[f32]) -> Result<(), String> {
        if !self.trainable.contains(name) || data.len() != self.ps.numel(name) {
            return Err(format!("qwen4exp device trainer: {} gradient values for {name}, which is not a trained parameter of that size", data.len()));
        }
        self.ps.write_grad(&self.g, name, data);
        Ok(())
    }

    /// The AdamW moments of trained parameter `name`.
    pub fn read_moments(&self, name: &str) -> Option<(Vec<f32>, Vec<f32>)> {
        self.trainable.contains(name).then(|| optim::read_moments(&self.g, &self.ps, name)).flatten()
    }

    /// Restore the AdamW moments of trained parameter `name`.
    pub fn write_moments(&self, name: &str, m: &[f32], v: &[f32]) -> Result<(), String> {
        if !self.trainable.contains(name) {
            return Err(format!("qwen4exp device trainer: {name} is not trained"));
        }
        optim::write_moments(&self.g, &self.ps, name, m, v)
    }
}

/// One layer's discrete choices for one sequence.
#[derive(Clone, Debug, Default)]
pub(crate) struct LayerRoute {
    pub(crate) experts: Vec<u32>,
    pub(crate) selection: Option<model::lsa::Selection>,
}

impl LayerRoute {
    fn of(r: &Routes, layer: usize) -> LayerRoute {
        LayerRoute { experts: r.experts[layer].clone(), selection: r.selections[layer].clone() }
    }
}

/// The backward of a prepared batch as a layered pass: the head first, then every layer last to first, each reported
/// between [`SegmentEdge::Before`] and [`SegmentEdge::After`] (where a layer-streamed build loads the layer and
/// finishes its update), the embedding last.
struct Backward<'p, 'a> {
    t: &'p DeviceTrainer<'a>,
    p: &'p Pending,
    failure: RefCell<Option<String>>,
    index: Cell<usize>,
    /// The lowest layer differentiated: the pass stops at boundary `stop` (0: through the embedding).
    stop: usize,
    /// Each sequence's gradient of the streams at boundary `stop`, once the pass has run.
    inputs: RefCell<Vec<DeviceBuffer>>,
}

impl Pending {
    fn routes(&self) -> Vec<Routes> {
        self.routes.iter().map(|layers| Routes { experts: layers.iter().map(|l| l.experts.clone()).collect(), selections: layers.iter().map(|l| l.selection.clone()).collect() }).collect()
    }
}

impl<'p, 'a> Backward<'p, 'a> {
    fn new(t: &'p DeviceTrainer<'a>, p: &'p Pending, stop: usize) -> Backward<'p, 'a> {
        Backward { t, p, failure: RefCell::new(None), index: Cell::new(0), stop, inputs: RefCell::new(Vec::new()) }
    }

    fn finish(&self) -> Result<(), String> {
        self.failure.borrow_mut().take().map_or(Ok(()), Err)
    }

    fn fail(&self, e: String) {
        self.failure.borrow_mut().get_or_insert(e);
    }

    fn edge_before(&self, edge: &mut dyn FnMut(SegmentEdge), layer: usize) {
        if let Err(e) = self.t.load_base_layer(layer) {
            self.fail(e);
        }
        let index = self.index.get();
        edge(SegmentEdge::Before { index, layer: Some(layer) });
    }

    fn edge_after(&self, edge: &mut dyn FnMut(SegmentEdge), layer: usize) {
        let index = self.index.get();
        self.t.g.flush();
        edge(SegmentEdge::After { index, layer: Some(layer) });
        self.index.set(index + 1);
    }
}

impl LayeredPass for Backward<'_, '_> {
    fn submit_hooked(&self, _gpu: &Gpu, edge: &mut dyn FnMut(SegmentEdge)) {
        let (t, p) = (self.t, self.p);
        let mut dx: Vec<DeviceBuffer> = p.seqs.iter().zip(&p.heads).map(|(seq, head)| t.head_bwd(seq, head)).collect();
        // The layer whose `Before` edge was reported by a rebuild (a recomputing stack rebuilds before it visits).
        let announced = Cell::new(None);
        let edge = RefCell::new(edge);
        p.stack.rev_for_each(
            |layer, inputs| {
                if self.failure.borrow().is_some() || layer < self.stop {
                    return None;
                }
                self.edge_before(*edge.borrow_mut(), layer);
                announced.set(Some(layer));
                let mut rebuilt = Vec::with_capacity(inputs.len());
                for (i, (seq, x)) in p.seqs.iter().zip(inputs).enumerate() {
                    let mut route = LayerRoute::default();
                    match t.layer_fwd(layer, seq, x, Some(&p.routes[i][layer]), &mut route) {
                        Ok((_, a)) => rebuilt.push(a),
                        Err(e) => {
                            self.fail(e);
                            return None;
                        }
                    }
                }
                Some(rebuilt)
            },
            |layer, acts| {
                if self.failure.borrow().is_some() || layer < self.stop {
                    return;
                }
                if announced.take() != Some(layer) {
                    self.edge_before(*edge.borrow_mut(), layer);
                }
                let Some(acts) = acts else {
                    self.fail(format!("qwen4exp device trainer: layer {layer} was not rebuilt"));
                    return;
                };
                for (i, (seq, a)) in p.seqs.iter().zip(acts).enumerate() {
                    match t.layer_bwd(layer, seq, a, &dx[i]) {
                        Ok(g) => dx[i] = g,
                        Err(e) => {
                            self.fail(e);
                            return;
                        }
                    }
                }
                self.edge_after(*edge.borrow_mut(), layer);
            },
        );
        if self.failure.borrow().is_none() && self.stop == 0 {
            for (seq, d) in p.seqs.iter().zip(&dx) {
                t.embed_bwd(seq, d);
            }
        }
        *self.inputs.borrow_mut() = dx;
    }
}
