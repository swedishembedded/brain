// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! LoRA / QLoRA training of DeepSeek V4.1 Flash over its frozen weights as the checkpoint stores them (fp8 32 x 32
//! tiles, MXFP4 experts, bf16), one sequence of next-token prediction per call, layer-streamed with activation
//! checkpointing, on the shared training blocks:
//!
//! - the adapters are `model::adapter` LoRA tensors in a `paramstore::ParamStore`, run by
//!   `model::adapter::exec::AdapterRuntime` (forward correction, `A`/`B` gradients and the input-gradient share) and
//!   stepped by `optim::Optim`'s device AdamW; they sit on the attention's dense projections (`wq_a`, `wq_b`, `wkv`,
//!   `wo_b`: [`lora_targets`]), whose products [`Model::set_adapter`] corrects in the forward itself;
//! - the loss is `model::head_ce::HeadCe` (chunked head cross-entropy over the frozen head);
//! - every mechanism's backward is a shared op: the hyper-connection mixers, collapse and expansion (`model::mhc`), the
//!   RMSNorms (`model::block::rmsnorm_bwd_at`), the sparse attention with its sink
//!   (`model::sparse_attn_sink::sparse_attn_sink_bwd_steps`), RoPE (the inverse rotation), the grouped low-rank output
//!   projection (`model::grouped_oproj::grouped_oproj_bwd_steps_by`), the KV compressor's gated pool
//!   (`model::kv_compress::gated_pool_bwd_step`), the Engram gate (`model::engram::engram_gate_bwd`), the sqrt-softplus
//!   router (`model::moe::router_bwd`), the routed experts through the grouped backward over frozen banks
//!   (`model::moe::expert_bwd_grouped_banks`, `GroupedBank::Stored` for MXFP4 experts as stored) and the shared expert
//!   (`model::moe::shared_expert_bwd_glu_by`, its products as the frozen dense weights' below);
//! - the frozen dense weights' input gradients run through the op façade's tiled decode of the stored weight
//!   (`model::ops::Ops::matmul_dx`) or, for an exact reference, through their f32 decode and `matmul_dx`.
//!
//! What has no gradient: the lightning indexer and the candidate blocks only select which compressed rows a query
//! attends (a discrete choice; the reference defines no indexer loss, `deepseek41.md` §14 item 8), the router's bias
//! only selects experts, and the embedding, Engram tables and every base weight are frozen. The training forward is the
//! model's: the activation-f32 one ([`Fp32`](super::Numerics::Fp32), every product exact in f32: the gradient check's),
//! or the served arithmetic ([`Quant`](super::Numerics::Quant): the reference's activation fake-quants in front of every
//! fp8/fp4 product, whose e4m3 rows are exact in bf16, so the frozen products run on the op façade's tensor-core paths
//! as inference runs them), each fake-quant's gradient the straight-through identity and each adapter's gradient taken
//! at the (quantised) input its forward multiplied.
//!
//! One step: the forward runs layer by layer as the inference forward does (the same per-layer code: Engram, mixers,
//! attention with its compressor, indexer and shared state, the MoE), keeping only each layer's input stream and
//! collapse gains, the index lists and candidate masks its sources published, and the Engram rows; the loss and the
//! head's backward follow; then the layers run in reverse, each recomputed from its kept input with every intermediate
//! held (the forward's own taps, `Run::keep`), its backward run and its activations dropped. A compressed-KV source's
//! latent gradient collects from every later layer that attends its latents before its own compressor's backward.
//! The routed experts of a layer run through the grouped forward and backward over a bank of the experts the sequence
//! selected (compacted, the router's gate remapped to them), so a step touches only those.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::rc::Rc;
use std::time::Instant;

use data::rng::Lcg;
use gpu_core::provider::library::{GemmPrecision, LibraryGemmProvider};
use gpu_core::{f, DeviceBuffer, Step};
use model::adapter::device::{apply_groups, init_of, role_of, LoraCfg};
use model::adapter::exec::AdapterRuntime;
use model::adapter::ParamInit;
use model::engram::EngramGateShape;
use model::glu::GluProj;
use model::grouped_oproj::{grouped_oproj_bwd_steps_by, OprojShape};
use model::head_ce::{HeadCe, HeadCeConfig, HeadKernels, IGNORE};
use model::index_share::{CandidateRole, Producer, SharedState, Slot};
use model::kv_compress::{compressed_len, compressed_positions, gated_pool_bwd_step};
use model::mhc::{self, MhcIds, MixerGrads, MixerWeights, PreGains};
use model::moe::{
    expert_bwd_grouped_banks, expert_fwd_grouped_banks, router_bwd, router_fwd_biased, shared_expert_bwd_glu_by, GroupedBank, GroupedBankGrads, GroupedBanks, GroupedExpertBwdIds,
    GroupedExpertBwdScratch, GroupedExpertFwdIds, GroupedExpertScratch, GroupedGemm, MoeShape, RouterBias, RouterBwdIds, RouterKind, SharedExpertActs, SharedExpertBwdScratch, SharedExpertScratch,
    StoredBank, StoredBankCtx, StoredExpertBank,
};
use model::ops::Weight;
use model::rope_table::{rope_pairs_at_step, DeviceRope, PairWindow};
use model::sparse_attn_sink::{bwd_scratch_words, inverse_lists, sparse_attn_sink_bwd_steps, SparseBwd, SparseShape};
use optim::{Adam, Optim};
use paramstore::ParamStore;

use super::{Attn, Cache, ExpertPlan, Lane, LaneLists, LayerWeights, LinearAdapter, Model, Pre, Run};

/// How many sequences' expert selections a trainer remembers to plan their next step's expert reads.
const PLANNED_SEQUENCES: usize = 256;

pub mod edit;

/// The attention projections the adapters sit on by default: the low-rank query's two products, the window KV and the
/// output projection's dense half (`wo_a` is block-diagonal per group and stays frozen).
pub fn lora_targets() -> Vec<String> {
    ["wq_a", "wq_b", "wkv", "wo_b"].iter().map(|s| s.to_string()).collect()
}

/// A [`LoraCfg`] over [`lora_targets`].
pub fn lora_cfg(rank: u32, alpha: f32) -> LoraCfg {
    LoraCfg::new(rank, alpha, lora_targets())
}

/// Every kernel training dispatches: the forward's ([`super::kernels`]) and the backward ops', the adapter runtime's,
/// the optimiser's and the head's.
pub fn kernels() -> &'static [(&'static str, &'static str)] {
    static LIST: std::sync::OnceLock<Vec<(&'static str, &'static str)>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        let mut list = super::kernels().to_vec();
        let more: &[(&'static str, &'static str)] = &[
            ("rmsnorm_dx", kernels::RMSNORM_DX),
            ("matmul_dx", kernels::MATMUL_DX),
            ("matmul_dw", kernels::MATMUL_DW),
            ("grad_scale", kernels::GRAD_SCALE),
            ("adamw", kernels::ADAMW),
            ("gradnorm_sq", kernels::GRADNORM_SQ),
            ("clip_coef", kernels::CLIP_COEF),
            ("grad_scale_buf", kernels::GRAD_SCALE_BUF),
            ("router_bwd_sigmoid", kernels::ROUTER_BWD_SIGMOID),
            ("router_topk_compact", kernels::ROUTER_TOPK_COMPACT),
            ("moe_group_counts", kernels::MOE_GROUP_COUNTS),
            ("scan_block", kernels::SCAN_BLOCK),
            ("scan_add", kernels::SCAN_ADD),
            ("moe_group_perm_emit", kernels::MOE_GROUP_PERM_EMIT),
            ("embed", kernels::EMBED),
            ("matmul_reg3_grouped", kernels::MATMUL_REG3_GROUPED),
            ("moe_group_combine", kernels::MOE_GROUP_COMBINE),
        ];
        for set in [more, &mhc::KERNELS[..], model::moe::GROUPED_BWD_KERNELS, model::moe::GROUPED_TC_KERNELS, &model::moe::stored::kernels()[..], model::head_ce::kernels(), model::ops::frozen_base_kernels()] {
            model::ops::extend_kernel_list(&mut list, set);
        }
        for set in [&model::sparse_attn_sink::BWD_KERNELS[..], &model::kv_compress::BWD_KERNELS[..], &model::grouped_oproj::BWD_KERNELS[..]] {
            model::ops::extend_kernel_list(&mut list, set);
        }
        list
    })
}

/// How the routed experts a sequence selected are held for the grouped products.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertBanks {
    /// As stored (MXFP4 codes and scales, copied into one bank of the selected experts): the tuned stored-bank GEMMs.
    Stored,
    /// Decoded to f32 on the device: the WGSL reference GEMMs, exact (the gradient check's arithmetic).
    Decoded,
}

/// How a training step runs its products.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainOptions {
    pub banks: ExpertBanks,
    /// The frozen dense weights' input gradients through the op façade's tiled decode of the stored weight
    /// (`Ops::matmul_dx`); `false`: their f32 decode and the reference `matmul_dx` (exact).
    pub stored_dx: bool,
}

impl TrainOptions {
    /// Every product exact in f32 (the reference GEMMs, decoded weights): the gradient check's arithmetic.
    pub fn exact() -> TrainOptions {
        TrainOptions { banks: ExpertBanks::Decoded, stored_dx: false }
    }

    /// The weights read as stored wherever a tuned product takes them: training a real checkpoint.
    pub fn stored() -> TrainOptions {
        TrainOptions { banks: ExpertBanks::Stored, stored_dx: true }
    }
}

/// The adapters: their tensors, the runtime that applies and differentiates them, and the base weights they adapt.
struct Lora {
    ps: ParamStore,
    rt: AdapterRuntime,
    names: HashSet<String>,
    /// The adapters' products: the fp32 reference ([`TrainOptions::exact`], or a device that declines the vendor
    /// library), else the device's tensor-core path where it has one (TF32 for these f32 tensors).
    gemm: LibraryGemmProvider,
}

impl LinearAdapter for Lora {
    fn forward(&self, name: &str, x: &DeviceBuffer, y: &DeviceBuffer, m: u32, k: u32, n: u32) -> Vec<Step> {
        let mut s = Vec::new();
        if self.names.contains(name) {
            self.rt.forward(&self.gemm, &mut s, &self.ps, name, x, y, m, k, n);
        }
        s
    }
}

/// Kernel indices of the backward.
struct TKern {
    rms_dx: usize,
    dx: usize,
    bmm: usize,
    axpy: usize,
    mhc: MhcIds,
    router: RouterBwdIds,
    gf: GroupedExpertFwdIds,
    gb: GroupedExpertBwdIds,
    attn: (usize, usize),
    pool: usize,
}

/// Wall time of the phases of the last step, in seconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct StepTimes {
    pub forward: f64,
    pub head: f64,
    pub backward: f64,
    pub optimizer: f64,
}

/// One sequence's state through a step: the cache the forward's attention writes (window rings, compressed KV, index
/// keys), positions, RoPE tables, the index lists and candidate masks each source published (kept for the recompute
/// of the layers that read them), the Engram hash ids and rows.
struct Pass {
    s: usize,
    cache: Cache,
    pos: DeviceBuffer,
    ropes: Rc<Vec<DeviceRope>>,
    topk: SharedState<LaneLists>,
    cand: SharedState<Vec<Option<DeviceBuffer>>>,
    topk_of: HashMap<usize, LaneLists>,
    cand_of: HashMap<usize, Vec<Option<DeviceBuffer>>>,
    hash: Vec<i64>,
    rows: Vec<Option<Vec<f32>>>,
}

/// The routed experts selected by a sequence, as one bank each for `w1`, `w3`, `w2` in selection order.
enum Banks {
    F32([DeviceBuffer; 3]),
    Stored([(DeviceBuffer, DeviceBuffer); 3]),
}

/// What the MoE sublayer's backward reads of its forward.
struct MoeActs {
    out: DeviceBuffer,
    /// The experts' input: the fake-quant's under the quant numerics.
    xq: DeviceBuffer,
    shape: MoeShape,
    gate: DeviceBuffer,
    logits: DeviceBuffer,
    /// The router's rows of the selected experts, `[n_sel, d]`.
    wg: DeviceBuffer,
    banks: Banks,
    scratch: GroupedExpertScratch,
    /// The shared expert's gate projection, up projection and activation, `[s, ff]` each.
    shared: [DeviceBuffer; 3],
}

/// A frozen linear's weight as its input gradient reads it.
enum Base {
    Dense(DeviceBuffer),
    Stored(Weight),
}

/// The tensors the backward of one layer keeps from its recompute: every tapped intermediate by name.
type Keep = HashMap<String, (DeviceBuffer, usize)>;

/// LoRA training over a [`Model`] (module doc), in the model's numerics; it runs on one device (no expert parallelism).
pub struct Trainer<'m, 'g> {
    m: &'m Model<'g>,
    lora: Rc<Lora>,
    opt: Optim,
    head: HeadCe,
    k: TKern,
    opts: TrainOptions,
    ctx: Option<StoredBankCtx>,
    rows: usize,
    times: RefCell<StepTimes>,
    /// Discrete choices held fixed ([`Trainer::freeze_choices`]): the experts each row of a layer selected and the
    /// index lists of the index sources.
    frozen: RefCell<Option<Choices>>,
    /// The choices the running forward makes, while [`Trainer::freeze_choices`] records them.
    recording: RefCell<Option<Choices>>,
    /// The routed experts each layer selected in the last forward of a sequence (by a hash of its tokens), oldest
    /// first: the plan of its next forward's expert reads ([`Trainer::plan`]).
    seen: RefCell<Seen>,
    /// The experts each layer of the running pass selected.
    selected: RefCell<Vec<Vec<usize>>>,
    /// The distinct (layer, expert) pairs the last pass selected.
    last_selected: Cell<usize>,
}

/// Per sequence (a hash of its tokens) the experts each layer selected in its last forward, and the sequences in the
/// order first seen.
type Seen = (HashMap<u64, Vec<Vec<usize>>>, VecDeque<u64>);

/// The discrete choices of one forward: per MoE layer the `[rows, experts]` selection mask, per index source its list.
#[derive(Default)]
struct Choices {
    experts: HashMap<usize, Vec<bool>>,
    lists: HashMap<usize, LaneLists>,
}

impl Drop for Trainer<'_, '_> {
    fn drop(&mut self) {
        self.m.set_adapter(None);
    }
}

impl<'m, 'g> Trainer<'m, 'g> {
    /// Adapters `cfg` on every layer the model runs, drawn from `seed` (`A` scaled by `1 / sqrt(in)`, `B` zero), for
    /// sequences of up to `rows` tokens. The model's device must register [`kernels`].
    pub fn new(m: &'m Model<'g>, cfg: LoraCfg, rows: usize, seed: u64, opts: TrainOptions) -> Result<Trainer<'m, 'g>, String> {
        if m.ep.is_some() {
            return Err("train: an expert-parallel model trains on one device only".into());
        }
        let g = m.g;
        let need = |n: &str| g.kernel_index(n).ok_or_else(|| format!("train: kernel {n} is not registered (deepseek41::train::kernels)"));
        let (nn, dw) = GroupedGemm::TensorCore.backward_slots();
        let fwd_slot = match opts.banks {
            ExpertBanks::Stored => GroupedGemm::TensorCore.forward_slot(),
            ExpertBanks::Decoded => GroupedGemm::Reference.forward_slot(),
        };
        let gb = match opts.banks {
            ExpertBanks::Stored => GroupedExpertBwdIds { dgate: need("moe_group_dgate")?, dexp: need("moe_group_dexp")?, dx_sum: need("moe_group_dx_sum")?, gemm_nn: need(nn)?, gemm_dw: need(dw)? },
            ExpertBanks::Decoded => GroupedExpertBwdIds::resolve(g)?,
        };
        let k = TKern {
            rms_dx: need("rmsnorm_dx")?,
            dx: need("matmul_dx")?,
            bmm: need("bmm")?,
            axpy: need("axpy")?,
            mhc: MhcIds::resolve(g).ok_or("train: the hyper-connection backward kernels are not registered (model::mhc::KERNELS)")?,
            router: RouterBwdIds { router_bwd: need("router_bwd_sigmoid")?, expert_counts: None },
            gf: GroupedExpertFwdIds {
                router_topk_compact: need("router_topk_compact")?,
                group_counts: need("moe_group_counts")?,
                scan_block: need("scan_block")?,
                scan_add: need("scan_add")?,
                perm_emit: need("moe_group_perm_emit")?,
                gather: need("embed")?,
                gemm_grouped: need(fwd_slot)?,
                silu_mul: need("silu_mul")?,
                combine: need("moe_group_combine")?,
            },
            gb,
            attn: (need("sparse_attn_sink_bwd_q")?, need("sparse_attn_sink_bwd_kv")?),
            pool: need("gated_pool_bwd")?,
        };
        let c = &m.cfg;
        let (d, nq, ql, hd, wr) = (c.dim as usize, (c.heads * c.head_dim) as usize, c.q_lora as usize, c.head_dim as usize, (c.o_groups * c.o_lora) as usize);
        let dims = |leaf: &str| -> Result<(usize, usize), String> {
            Ok(match leaf {
                "wq_a" => (ql, d),
                "wq_b" => (nq, ql),
                "wkv" => (hd, d),
                "wo_b" => (d, wr),
                other => return Err(format!("train: no adapter site '{other}' (the sites are {:?})", lora_targets())),
            })
        };
        let hp = cfg.hp();
        let mut rng = Lcg::new(seed);
        let (mut names, mut roles, mut init, mut max_out) = (HashSet::new(), Vec::new(), HashMap::new(), 0usize);
        for l in 0..m.layers {
            for leaf in &cfg.targets {
                let (out, inn) = dims(leaf)?;
                max_out = max_out.max(out);
                let base = format!("layers.{l}.attn.{leaf}.weight");
                for (name, n) in cfg.param_list(&base, out, inn) {
                    let v = match init_of(&name) {
                        Some(ParamInit::Zeros) => vec![0.0; n],
                        _ => rng.vec_scaled(n, (inn as f32).powf(-0.5)),
                    };
                    roles.push((name.clone(), n, role_of(&name, &hp)));
                    init.insert(name, v);
                }
                names.insert(base);
            }
        }
        let mut ps = ParamStore::new_with_roles(g, roles, &init);
        apply_groups(&mut ps, &hp);
        let rt = AdapterRuntime::new(g, &cfg, rows as u32, max_out.max(1) as u32);
        let opt = Optim::new(need("adamw")?, need("gradnorm_sq")?, need("grad_scale")?, need("clip_coef")?, need("grad_scale_buf")?);
        let ops = m.ops().ok_or("train: the op façade cannot be built on this device")?;
        let vocab = c.vocab as usize;
        let head_w = Weight::dense_f32(m.head_weight()?.clone(), vocab as u32, d as u32);
        let chunk = model::head_ce::rows_for_budget(rows as u64, vocab as u64, 1 << 28) as u32;
        let head = HeadCe::new(ops, d as u32, vocab as u32, &head_w, HeadCeConfig { rows_per_chunk: chunk, tile_budget_words: None }, HeadKernels::from_gpu(g)?)?;
        let ctx = (opts.banks == ExpertBanks::Stored).then(|| StoredBankCtx::new(g));
        let tensor = opts.banks == ExpertBanks::Stored && !g.declines_library();
        let precision = if tensor { GemmPrecision::Auto } else { GemmPrecision::Fp32Reference };
        let lora = Rc::new(Lora { ps, rt, names, gemm: LibraryGemmProvider::for_gpu(g, precision) });
        m.set_adapter(Some(lora.clone()));
        Ok(Trainer {
            m,
            lora,
            opt,
            head,
            k,
            opts,
            ctx,
            rows,
            times: RefCell::new(StepTimes::default()),
            frozen: RefCell::new(None),
            recording: RefCell::new(None),
            seen: RefCell::new((HashMap::new(), VecDeque::new())),
            selected: RefCell::new(Vec::new()),
            last_selected: Cell::new(0),
        })
    }

    /// The trained tensors (every adapter's `A` and `B`), sorted.
    pub fn adapter_names(&self) -> Vec<String> {
        let mut v: Vec<String> = self.lora.ps.trained_params().map(|(n, _)| n.clone()).collect();
        v.sort();
        v
    }

    pub fn read_adapter(&self, name: &str) -> Vec<f32> {
        self.lora.ps.read_weight(self.m.g, name)
    }

    pub fn write_adapter(&self, name: &str, v: &[f32]) {
        self.m.g.write_f32(self.lora.ps.w(name), v);
    }

    /// The gradient the last backward accumulated into adapter tensor `name`.
    pub fn read_grad(&self, name: &str) -> Vec<f32> {
        self.lora.ps.read_grad(self.m.g, name)
    }

    pub fn zero_grads(&self) {
        self.lora.ps.zero_grads(self.m.g);
    }

    /// The saved-activation policy (`model::saved`): this trainer keeps each layer's input stream and recomputes the
    /// layer before its backward, so [`model::saved::SavedPolicy::Recompute`] is what it does and the others are refused.
    pub fn set_saved_policy(&self, policy: model::saved::SavedPolicy) -> Result<(), String> {
        model::saved::recompute_only("deepseek41 training", policy)
    }

    /// Wall time of the last step's phases.
    pub fn times(&self) -> StepTimes {
        *self.times.borrow()
    }

    /// The distinct routed experts, as (layer, expert) pairs, the last pass selected: a step reads each at most once in
    /// its forward and once more in its recompute (where the cache could not keep it).
    pub fn selected_experts(&self) -> usize {
        self.last_selected.get()
    }

    /// Hold the discrete choices of the forward of `tokens` fixed from now on: the experts each row selects (the
    /// routing weights recomputed from the router's logits over the held selection, as the router computes them) and
    /// the indexer's lists. The loss is then a smooth function of the adapters, which is what a finite-difference check
    /// of the gradient needs (the gradient holds them fixed anyway). `None` releases them.
    pub fn freeze_choices(&self, tokens: Option<&[u32]>) -> Result<(), String> {
        *self.frozen.borrow_mut() = None;
        if let Some(tokens) = tokens {
            *self.recording.borrow_mut() = Some(Choices::default());
            let r = self.pass(tokens, false);
            *self.frozen.borrow_mut() = self.recording.borrow_mut().take();
            r?;
        }
        Ok(())
    }

    /// The mean next-token cross-entropy of `tokens` (every position but the last predicts the next): the forward only.
    pub fn loss(&self, tokens: &[u32]) -> Result<f32, String> {
        self.pass(tokens, false)
    }

    /// The loss of `tokens` and its gradient added into every adapter's gradient.
    pub fn forward_backward(&self, tokens: &[u32]) -> Result<f32, String> {
        self.pass(tokens, true)
    }

    /// One optimiser step (AdamW, step `t` from 1, learning rate `lr`, no decay, gradient norm clipped to 1) from the
    /// gradients accumulated since [`Trainer::zero_grads`].
    pub fn adamw(&self, t: u32, lr: f32) {
        let t0 = Instant::now();
        self.opt.step(self.m.g, &self.lora.ps, t, lr, 0.0, Adam::default(), Some(1.0), 1.0);
        self.m.g.poll_wait();
        self.times.borrow_mut().optimizer = t0.elapsed().as_secs_f64();
    }

    /// [`Trainer::zero_grads`], [`Trainer::forward_backward`] and [`Trainer::adamw`]: one training step on one
    /// sequence; returns its loss before the update.
    pub fn step(&self, tokens: &[u32], t: u32, lr: f32) -> Result<f32, String> {
        self.zero_grads();
        let loss = self.forward_backward(tokens)?;
        self.adamw(t, lr);
        Ok(loss)
    }

    fn new_pass(&self, tokens: &[u32]) -> Result<Pass, String> {
        let m = self.m;
        let s = tokens.len();
        let mut cache = m.cache(s);
        if cache.capacity < s {
            return Err(format!("train: {s} tokens are past the model's {} positions", cache.capacity));
        }
        let hash = match &m.layout {
            Some(layout) => {
                let cids: Vec<Option<i64>> = tokens.iter().map(|&t| Some(i64::from(m.token_class[t as usize]))).collect();
                cache.ngram.hash(layout, &cids)
            }
            None => Vec::new(),
        };
        let mut rows = Vec::new();
        for (ei, e) in m.cfg.engram.iter().enumerate() {
            rows.push(if (e.layer as usize) < m.layers { Some(m.w.rows(&format!("layers.{}.engram.embed.weight", e.layer), &m.engram_ids(ei, &hash, s))?) } else { None });
        }
        let pos: Vec<u32> = (0..s as u32).collect();
        Ok(Pass {
            s,
            cache,
            pos: model::routing::upload_experts(m.g, &pos),
            ropes: m.ropes(s),
            topk: SharedState::default(),
            cand: SharedState::default(),
            topk_of: HashMap::new(),
            cand_of: HashMap::new(),
            hash,
            rows,
        })
    }

    /// The pass's plan of routed-expert reads for the model's cache (`Model::plan_experts`): the forward's layers in
    /// order (each with the experts it selected the last time this sequence ran, else not known yet), then, with a
    /// backward, the recompute's in reverse (the forward's selections).
    fn plan(&self, tokens: &[u32], backward: bool) -> ExpertPlan {
        let layers = self.m.layers;
        let seen = self.seen.borrow();
        let last = seen.0.get(&tokens_key(tokens));
        let mut slots: Vec<(usize, Option<Vec<usize>>)> = (0..layers).map(|l| (l, last.and_then(|v| v.get(l).cloned()))).collect();
        if backward {
            slots.extend((0..layers).rev().map(|l| (l, None)));
        }
        ExpertPlan::new(slots)
    }

    /// Remember the experts the forward of `tokens` selected (the plan of its next pass).
    fn remember(&self, tokens: &[u32]) {
        let sel = std::mem::take(&mut *self.selected.borrow_mut());
        self.last_selected.set(sel.iter().map(Vec::len).sum());
        let key = tokens_key(tokens);
        let mut seen = self.seen.borrow_mut();
        if seen.0.insert(key, sel).is_none() {
            seen.1.push_back(key);
            while seen.1.len() > PLANNED_SEQUENCES {
                let old = seen.1.pop_front().expect("longer than the bound");
                seen.0.remove(&old);
            }
        }
    }

    fn pass(&self, tokens: &[u32], backward: bool) -> Result<f32, String> {
        self.m.plan_experts(Some(self.plan(tokens, backward)));
        *self.selected.borrow_mut() = vec![Vec::new(); self.m.layers];
        let r = self.pass_planned(tokens, backward);
        self.m.plan_experts(None);
        r
    }

    fn pass_planned(&self, tokens: &[u32], backward: bool) -> Result<f32, String> {
        let m = self.m;
        let g = m.g;
        let s = tokens.len();
        if s < 2 || s > self.rows {
            return Err(format!("train: a sequence of {s} tokens (2 ..= {} for this trainer)", self.rows));
        }
        if let Some(&t) = tokens.iter().find(|&&t| t >= m.cfg.vocab || t == m.image_token) {
            return Err(format!("train: token {t} is out of range or an image token"));
        }
        g.hold_freed_blocks(true);
        let t0 = Instant::now();
        let (d, hc) = (m.cfg.dim as usize, m.cfg.hc as usize);
        let mut pass = self.new_pass(tokens)?;
        let mut run = Run { g, k: &m.k, steps: Vec::new(), tap: None, keep: None };
        let embed = m.w.get("embed.weight")?;
        let x0: Vec<f32> = tokens.iter().flat_map(|&t| std::iter::repeat_n(&embed[t as usize * d..(t as usize + 1) * d], hc).flatten().copied()).collect();
        let mut x = run.upload("x", &x0);
        let mut pre = Pre::Plain(run.upload("pre", &mhc::host::identity_pre(&m.hc, s)));
        let (mut xs, mut pres) = (Vec::with_capacity(m.layers), Vec::with_capacity(m.layers));
        for l in 0..m.layers {
            let lw = m.layer_weights(l, None)?;
            xs.push(x.clone());
            pres.push(pre.clone());
            let (xo, fmaps, _) = self.layer(&mut run, &lw, l, &x, &pre, &mut pass)?;
            self.capture(l, &mut pass)?;
            run.flush();
            (x, pre) = (xo, Pre::Maps(fmaps));
        }
        self.remember(tokens);
        let z = g.storage((s * d) as u64);
        run.push(mhc::pre_step(g, &m.k.mhc, &m.hc, s as u32, &x, pre.gains(&m.hc), &z));
        let zn = run.rms(&z, &m.norm, s, d, m.eps);
        run.flush();
        let t1 = Instant::now();
        let labels: Vec<u32> = tokens[1..].iter().copied().chain(std::iter::once(IGNORE)).collect();
        let ops = m.ops().ok_or("train: the op façade cannot be built on this device")?;
        let hl = self.head.forward(ops, &zn, s as u32, &labels, None, 1.0);
        let loss = (hl.loss_sum / f64::from(hl.count.max(1))) as f32;
        if !backward {
            *self.times.borrow_mut() = StepTimes { forward: t1.duration_since(t0).as_secs_f64(), head: t1.elapsed().as_secs_f64(), ..StepTimes::default() };
            return Ok(loss);
        }
        let dzn = g.storage((s * d) as u64);
        self.head.backward(ops, &zn, &dzn, s as u32, &labels, None, 1.0 / hl.count.max(1) as f32, 1.0, None);
        let mix = m.hc.mix() as usize;
        let dz = g.storage((s * d) as u64);
        self.rms_bwd(&mut run, &z, &m.norm, &dzn, &dz, s, d);
        let (mut dx, mut dmaps) = (g.storage((s * hc * d) as u64), g.storage((s * mix) as u64));
        run.push(mhc::pre_bwd_step(g, &self.k.mhc, &m.hc, s as u32, &dz, &x, pre.gains(&m.hc), &dx, &dmaps, false));
        run.flush();
        let t2 = Instant::now();
        let mut dckv: HashMap<usize, DeviceBuffer> = HashMap::new();
        for l in (0..m.layers).rev() {
            let lw = m.layer_weights(l, None)?;
            self.restore(l, &mut pass)?;
            let mut rk = Run { g, k: &m.k, steps: Vec::new(), tap: None, keep: Some(HashMap::new()) };
            let (_, _, moe) = self.layer(&mut rk, &lw, l, &xs[l], &pres[l], &mut pass)?;
            let keep = rk.keep.take().expect("set above");
            let (dxi, dpre) = self.layer_bwd(&mut rk, &lw, l, &keep, &moe, &pres[l], &dx, &dmaps, &mut pass, &mut dckv)?;
            rk.flush();
            (dx, dmaps) = (dxi, dpre);
        }
        g.poll_wait();
        *self.times.borrow_mut() = StepTimes { forward: t1.duration_since(t0).as_secs_f64(), head: t2.duration_since(t1).as_secs_f64(), backward: t2.elapsed().as_secs_f64(), optimizer: 0.0 };
        Ok(loss)
    }

    /// Keep what layer `l` published for the layers after it (its index list, its candidate masks).
    fn capture(&self, l: usize, pass: &mut Pass) -> Result<(), String> {
        let m = self.m;
        let role = *m.roles.layer(l);
        if role.topk == Producer::Own {
            let li = pass.topk.read(&m.roles, l, Slot::TopK)?.clone();
            if let Some(rec) = self.recording.borrow_mut().as_mut() {
                rec.lists.insert(l, li.clone());
            }
            pass.topk_of.insert(l, li);
        }
        // a frozen list skipped the indexer, which publishes the candidates
        if role.candidates == CandidateRole::Produce {
            if let Ok(c) = pass.cand.read(&m.roles, l, Slot::Candidates) {
                pass.cand_of.insert(l, c.clone());
            }
        }
        Ok(())
    }

    /// Before recomputing layer `l`: publish again what it reads from earlier layers, and rewind its own compressed KV.
    fn restore(&self, l: usize, pass: &mut Pass) -> Result<(), String> {
        let m = self.m;
        let role = *m.roles.layer(l);
        if let Producer::From(src) = role.topk {
            let v = pass.topk_of.get(&src).ok_or_else(|| format!("train: layer {l} reads the index list of {src}, never published"))?.clone();
            pass.topk.publish(&m.roles, src, Slot::TopK, v)?;
        }
        if let CandidateRole::Consume(c) = role.candidates {
            if let Some(v) = pass.cand_of.get(&c) {
                pass.cand.publish(&m.roles, c, Slot::Candidates, v.clone())?;
            }
        }
        if role.kv == Producer::Own {
            pass.cache.rows[l] = 0;
        }
        Ok(())
    }

    /// Layer `l`'s forward from stream `x` and collapse gains `pre`: the inference forward's block (Engram, the two
    /// hyper-connected sublayers, the attention through [`Model::attention`]) with the MoE of [`Trainer::moe`]. Returns
    /// the output stream, the FFN mixer's maps (the next collapse's gains) and the MoE's saved state.
    fn layer(&self, run: &mut Run, lw: &LayerWeights, l: usize, x: &DeviceBuffer, pre: &Pre, pass: &mut Pass) -> Result<(DeviceBuffer, DeviceBuffer, MoeActs), String> {
        let m = self.m;
        let g = m.g;
        let s = pass.s;
        let (d, hc) = (m.cfg.dim as usize, m.cfg.hc as usize);
        let p = |what: &str| format!("layers.{l}.{what}");
        let mut x = x.clone();
        if let Some(ei) = m.cfg.engram.iter().position(|e| e.layer as usize == l) {
            let rows = pass.rows[ei].clone().ok_or_else(|| format!("train: engram layer {l} has no rows"))?;
            x = m.engram(run, lw, l, ei, &x, &pass.hash, s, rows)?;
        }
        run.tap(&p("in.x"), &x, s * hc * d);
        let amaps = m.mixer(run, lw, l, "attn", &x, s);
        let u = g.storage((s * d) as u64);
        run.push(mhc::pre_step(g, &m.k.mhc, &m.hc, s as u32, &x, pre.gains(&m.hc), &u));
        run.tap(&p("hc_pre_attn"), &u, s * d);
        let a = run.rms(&u, lw.w(&p("attn_norm.weight")), s, d, m.eps);
        run.tap(&p("attn_norm.out"), &a, s * d);
        let lanes = [Lane { r0: 0, s, start: 0 }];
        let fo = {
            let mut caches = [&mut pass.cache];
            let frozen = self.frozen.borrow();
            let lists = frozen.as_ref().map(|f| &f.lists);
            let mut at = Attn { caches: &mut caches, lanes: &lanes, s, pos: &pass.pos, ropes: pass.ropes.as_slice(), topk: &mut pass.topk, cand: &mut pass.cand, lists };
            m.attention(run, lw, l, &mut at, &a)?
        };
        let y = g.storage((s * hc * d) as u64);
        run.push(mhc::post_step(g, &m.k.mhc, &m.hc, s as u32, &fo, &x, &amaps, &y));
        run.tap(&p("hc_post_attn"), &y, s * hc * d);
        let fmaps = m.mixer(run, lw, l, "ffn", &y, s);
        let u2 = g.storage((s * d) as u64);
        run.push(mhc::pre_step(g, &m.k.mhc, &m.hc, s as u32, &y, PreGains::maps(&m.hc, &amaps), &u2));
        run.tap(&p("hc_pre_ffn"), &u2, s * d);
        let a2 = run.rms(&u2, lw.w(&p("ffn_norm.weight")), s, d, m.eps);
        let moe = self.moe(run, lw, l, &a2, s)?;
        let xo = g.storage((s * hc * d) as u64);
        run.push(mhc::post_step(g, &m.k.mhc, &m.hc, s as u32, &moe.out, &y, &fmaps, &xo));
        Ok((xo, fmaps, moe))
    }

    /// The MoE sublayer for training: the router as the inference forward runs it, the selected experts as one bank
    /// (compacted, the gate and logits remapped to its columns) through the grouped forward (routing weight after the
    /// down projection: in f32 activations the same product as the reference's weight-first order up to rounding), the
    /// shared expert as the inference forward runs it (`Model::shared_expert`); both over the input's fake-quant under
    /// [`Numerics::Quant`](super::Numerics::Quant).
    fn moe(&self, run: &mut Run, lw: &LayerWeights, l: usize, x: &DeviceBuffer, s: usize) -> Result<MoeActs, String> {
        let m = self.m;
        let g = m.g;
        let c = &m.cfg;
        let (d, ff, ne) = (c.dim as usize, c.moe_inter as usize, c.experts as usize);
        let t = &c.raw.text_config;
        let f = |what: &str| format!("layers.{l}.ffn.{what}");
        let kind = RouterKind::SqrtSoftplusNoAuxTc { norm_topk_prob: t.norm_topk_prob, routed_scaling: t.routed_scaling_factor as f32 };
        let spec = m.glu_spec();
        let shape = MoeShape { rows: s as u32, d_model: d as u32, moe_ff: ff as u32, n_experts: ne as u32, top_k: c.top_k };
        let xq = run.maybe_fq(x, s, d, m.quant())?;
        let logits = m.base_linear(run, lw, &f("gate.weight"), x, s, d, ne, false);
        let row_set = model::routing::upload_experts(g, &vec![0u32; s]);
        let (gate, probs) = (g.storage((s * ne) as u64), g.storage((s * ne) as u64));
        run.push(router_fwd_biased(g, &m.k.moe, kind, &shape, &logits, RouterBias::PerRow { table: lw.w(&f("gate.bias_sets")), sets: 2, row_set: &row_set }, &gate, Some(&probs)));
        let mut gate_h = run.read_at(&gate, 0, s * ne);
        let logits_h = run.read_at(&logits, 0, s * ne);
        if let Some(mask) = self.frozen.borrow().as_ref().and_then(|f| f.experts.get(&l)) {
            gate_h = held_gate(&logits_h, mask, ne, t.norm_topk_prob, t.routed_scaling_factor as f32);
        }
        if let Some(rec) = self.recording.borrow_mut().as_mut() {
            rec.experts.insert(l, gate_h.iter().map(|&w| w != 0.0).collect());
        }
        let sel: Vec<usize> = (0..ne).filter(|&e| (0..s).any(|r| gate_h[r * ne + e] != 0.0)).collect();
        if sel.len() < c.top_k as usize {
            return Err(format!("train: layer {l}: {} experts selected, fewer than top-k {}", sel.len(), c.top_k));
        }
        let n_sel = sel.len();
        if let Some(v) = self.selected.borrow_mut().get_mut(l) {
            v.clone_from(&sel);
        }
        let compact = |v: &[f32]| -> Vec<f32> { (0..s).flat_map(|r| sel.iter().map(move |&e| v[r * ne + e])).collect() };
        let (gate_c, logits_c) = (run.upload("gate", &compact(&gate_h)), run.upload("logits", &compact(&logits_h)));
        let sel_u: Vec<u32> = sel.iter().map(|&e| e as u32).collect();
        let wg = g.storage((n_sel * d) as u64);
        let gw = m.dense(run, lw, &f("gate.weight"));
        m.gather_rows(run, &gw, &sel_u, &wg, d);
        let shape_c = MoeShape { n_experts: n_sel as u32, ..shape };
        let banks = self.banks(run, l, &sel)?;
        let scratch = GroupedExpertScratch::new_for(g, &shape_c, &spec);
        let routed = g.storage((s * d) as u64);
        for st in expert_fwd_grouped_banks(g, &self.k.gf, (&spec, &m.k.glu), &shape_c, &xq, &gate_c, self.grouped(&banks), &scratch, &routed) {
            run.push(st);
        }
        let shared = [g.storage((s * ff) as u64), g.storage((s * ff) as u64), g.storage((s * ff) as u64)];
        let (tmp, mlp_out, unused, out) = (g.storage((s * d) as u64), g.storage((s * d) as u64), g.storage(s as u64), g.storage((s * d) as u64));
        let sc = SharedExpertScratch { gate_pre: &shared[0], up: &shared[1], h: &shared[2], mlp_out: &mlp_out, gate_logits: &unused, gate_scalar: &unused, scaled: &tmp };
        for st in m.shared_expert(run, lw, l, &xq, s, &sc, &routed, &out) {
            run.push(st);
        }
        // the down projection's input (what an edit of it is keyed on; `Model::shared_expert` applies its adapter)
        run.tap(&f("shared_experts.h"), &shared[2], s * ff);
        Ok(MoeActs { out, xq, shape: shape_c, gate: gate_c, logits: logits_c, wg, banks, scratch, shared })
    }

    /// The selected experts of layer `l` (`sel`, ascending) as one bank per projection, in their order.
    fn banks(&self, run: &mut Run, l: usize, sel: &[usize]) -> Result<Banks, String> {
        let m = self.m;
        let g = m.g;
        let (d, ff) = (m.cfg.dim as usize, m.cfg.moe_inter as usize);
        let n = sel.len();
        // (rows, cols) of w1, w3, w2
        let dims = [(ff, d), (ff, d), (d, ff)];
        // each projection's bank is bound whole by the grouped products: fp32 decoded, or the stored MXFP4 codes
        let bank_bytes = match self.opts.banks {
            ExpertBanks::Decoded => 4 * (n * ff * d) as u64,
            ExpertBanks::Stored => (n * ff * d / 2) as u64,
        };
        g.binds_whole(&format!("train: layer {l}'s bank of {n} selected experts"), bank_bytes)?;
        match self.opts.banks {
            ExpertBanks::Decoded => {
                let b = dims.map(|(r, c)| g.storage((n * r * c) as u64));
                let tmp = dims.map(|(r, c)| g.storage((r * c) as u64));
                m.each_expert(run, l, sel, &mut |run, i, ws| {
                    for j in 0..3 {
                        run.push(m.decode_step(&ws[j], &tmp[j]));
                        run.copy_rows(&tmp[j], 0, &b[j], i * dims[j].0, dims[j].0, dims[j].1);
                    }
                })?;
                Ok(Banks::F32(b))
            }
            ExpertBanks::Stored => {
                // MXFP4: half a byte a code and one E8M0 byte per 32, back to back in expert order (the stored layout)
                let bytes = dims.map(|(r, c)| ((r * c / 2) as u64, (r * c / 32) as u64));
                let b = bytes.map(|(w, s)| (g.storage_uninit((n as u64 * w).div_ceil(4)), g.storage_uninit((n as u64 * s).div_ceil(4))));
                let mut bad = None;
                m.each_expert(run, l, sel, &mut |_, i, ws| {
                    for j in 0..3 {
                        if !ws[j].fp4 || (ws[j].n, ws[j].k) != dims[j] {
                            bad = Some(format!("train: layer {l}: a routed expert not held as MXFP4 [{}, {}]", dims[j].0, dims[j].1));
                            return;
                        }
                        g.copy_to(&ws[j].w, 0, g, &b[j].0, i as u64 * bytes[j].0, bytes[j].0);
                        g.copy_to(&ws[j].sc, 0, g, &b[j].1, i as u64 * bytes[j].1, bytes[j].1);
                    }
                })?;
                match bad {
                    Some(e) => Err(e),
                    None => Ok(Banks::Stored(b)),
                }
            }
        }
    }

    fn grouped<'b>(&'b self, banks: &'b Banks) -> GroupedBanks<'b> {
        match banks {
            Banks::F32([w1, w3, w2]) => (GroupedBank::F32(w1), Some(GroupedBank::F32(w3)), GroupedBank::F32(w2)),
            Banks::Stored([w1, w3, w2]) => {
                let ctx = self.ctx.as_ref().expect("a stored bank has its context");
                let b = |p: &'b (DeviceBuffer, DeviceBuffer)| GroupedBank::Stored(StoredExpertBank { w: &p.0, s: &p.1, format: StoredBank::Mxfp4, ctx });
                (b(w1), Some(b(w3)), b(w2))
            }
        }
    }

    /// `dx [rows, dim] = RMSNorm'(x; w)^T dy` (the gain frozen): `rmsnorm_dx`; with the stored arithmetic
    /// ([`TrainOptions::stored`]) its workgroup-per-row twin where the device selects it (`model::block::rms_variant`,
    /// the RMSNorm seam's rule; the twin agrees to rounding).
    #[allow(clippy::too_many_arguments)]
    fn rms_bwd(&self, run: &mut Run, x: &DeviceBuffer, w: &DeviceBuffer, dy: &DeviceBuffer, dx: &DeviceBuffer, rows: usize, dim: usize) {
        let g = self.m.g;
        let (kernel, grid) = if self.opts.stored_dx { model::block::rms_variant(g, self.k.rms_dx, None, rows as u32, dim as u32) } else { (self.k.rms_dx, gpu_core::Dispatch::Threads(rows as u32)) };
        run.push(g.dispatch(kernel, &[x, w, dy, dx], &[dim as u32, rows as u32, f(self.m.eps)], grid));
    }

    /// Frozen linear `name` of `lw` as its input gradient reads it: as stored through the op façade where
    /// [`TrainOptions::stored_dx`] asks and the weight is stored, else its f32 decode.
    fn base(&self, run: &mut Run, lw: &LayerWeights, name: &str) -> Base {
        if self.opts.stored_dx && self.m.ops().is_some() {
            if let Some(p) = lw.packed(name) {
                return Base::Stored(p.weight());
            }
        }
        Base::Dense(self.m.dense(run, lw, name))
    }

    /// The steps of `dx [m, k] (+)= dy [m, n] W` for frozen weight `w` (`[n, k]`).
    #[allow(clippy::too_many_arguments)]
    fn base_dx(&self, w: &Base, dy: &DeviceBuffer, dx: &DeviceBuffer, m: usize, k: usize, n: usize, acc: bool) -> Vec<Step> {
        match w {
            Base::Dense(w) => vec![self.m.g.step(self.k.dx, &[dy, w, dx], &[m as u32, k as u32, n as u32, acc as u32], (m * k) as u32)],
            Base::Stored(w) => {
                let mut s = Vec::new();
                self.m.ops().expect("Base::Stored only with the op façade").matmul_dx(&mut s, w, dy, m as u32, dx, acc);
                s
            }
        }
    }

    /// The backward of linear `name` (`y = x W^T`, `x [m, k]`, `y [m, n]`): the frozen base's input gradient into `dx`
    /// (written, or added with `acc`), and, where an adapter sits on it, the adapter's gradients and its share of `dx`.
    #[allow(clippy::too_many_arguments)]
    fn linear_bwd(&self, w: &Base, name: &str, dy: &DeviceBuffer, x: &DeviceBuffer, dx: &DeviceBuffer, m: usize, k: usize, n: usize, acc: bool) -> Vec<Step> {
        let mut s = Vec::new();
        let base_dx = |s: &mut Vec<Step>, dy: &DeviceBuffer| s.extend(self.base_dx(w, dy, dx, m, k, n, acc));
        if self.lora.names.contains(name) {
            self.lora.rt.backward(&self.lora.gemm, &mut s, &self.lora.ps, name, dy, x, dx, m as u32, k as u32, n as u32, &base_dx);
        } else {
            base_dx(&mut s, dy);
        }
        s
    }

    /// Layer `l`'s backward from the gradient of its output stream `dx_out` and of its FFN mixer's maps `dfmaps` (whose
    /// collapse part the consumer of those gains, the next layer or the final collapse, already wrote). Returns the
    /// gradient of its input stream (before Engram) and a map-gradient buffer whose collapse part holds the gradient of
    /// its own collapse gains `pre` (the previous layer's FFN mixer maps).
    #[allow(clippy::too_many_arguments)]
    fn layer_bwd(&self, run: &mut Run, lw: &LayerWeights, l: usize, keep: &Keep, moe: &MoeActs, pre: &Pre, dx_out: &DeviceBuffer, dfmaps: &DeviceBuffer, pass: &mut Pass, dckv: &mut HashMap<usize, DeviceBuffer>) -> Result<(DeviceBuffer, DeviceBuffer), String> {
        let m = self.m;
        let g = m.g;
        let s = pass.s;
        let (d, hc, mix) = (m.cfg.dim as usize, m.cfg.hc as usize, m.hc.mix() as usize);
        let width = hc * d;
        let p = |what: &str| format!("layers.{l}.{what}");
        let kp = |name: &str| keep.get(name).map(|v| v.0.clone()).ok_or_else(|| format!("train: layer {l}: the recompute kept no '{name}'"));
        let (x, y, u, u2, fo) = (kp(&p("in.x"))?, kp(&p("hc_post_attn"))?, kp(&p("hc_pre_attn"))?, kp(&p("hc_pre_ffn"))?, kp(&p("attn.out"))?);
        let (amaps, fmaps) = (kp(&p("hc_attn.maps"))?, kp(&p("hc_ffn.maps"))?);
        let (dz, gfn, gbase, gscale) = (g.storage((s * mix) as u64), g.storage((mix * width) as u64), g.storage(mix as u64), g.storage(3));
        let grads = MixerGrads { fn_: &gfn, base: &gbase, scale: &gscale };
        let mw = |which: &str| MixerWeights { fn_: lw.w(&p(&format!("hc_{which}_fn"))), base: lw.w(&p(&format!("hc_{which}_base"))), scale: lw.w(&p(&format!("hc_{which}_scale"))) };
        // FFN sublayer
        let (dy, dmo) = (g.storage((s * width) as u64), g.storage((s * d) as u64));
        run.extend(mhc::post_bwd_steps(g, &self.k.mhc, &m.hc, s as u32, dx_out, &moe.out, &y, &fmaps, &dmo, &dy, dfmaps, false, false));
        run.extend(mhc::mixer_bwd_steps(g, &self.k.mhc, &m.hc, s as u32, &y, &mw("ffn"), &kp(&p("hc_ffn.hc_mixes"))?, &kp(&p("hc_ffn.rs"))?, dfmaps, &dz, &grads, &dy, true, false));
        let da2 = g.storage((s * d) as u64);
        self.moe_bwd(run, lw, l, moe, &dmo, &da2);
        let du2 = g.storage((s * d) as u64);
        self.rms_bwd(run, &u2, lw.w(&p("ffn_norm.weight")), &da2, &du2, s, d);
        let damaps = g.storage((s * mix) as u64);
        run.push(mhc::pre_bwd_step(g, &self.k.mhc, &m.hc, s as u32, &du2, &y, PreGains::maps(&m.hc, &amaps), &dy, &damaps, true));
        // attention sublayer
        let (dx, dfo) = (g.storage((s * width) as u64), g.storage((s * d) as u64));
        run.extend(mhc::post_bwd_steps(g, &self.k.mhc, &m.hc, s as u32, &dy, &fo, &x, &amaps, &dfo, &dx, &damaps, false, false));
        run.extend(mhc::mixer_bwd_steps(g, &self.k.mhc, &m.hc, s as u32, &x, &mw("attn"), &kp(&p("hc_attn.hc_mixes"))?, &kp(&p("hc_attn.rs"))?, &damaps, &dz, &grads, &dx, true, false));
        let da = g.storage((s * d) as u64);
        self.attn_bwd(run, lw, l, keep, &dfo, &da, pass, dckv)?;
        let du = g.storage((s * d) as u64);
        self.rms_bwd(run, &u, lw.w(&p("attn_norm.weight")), &da, &du, s, d);
        let dpre = g.storage((s * mix) as u64);
        run.push(mhc::pre_bwd_step(g, &self.k.mhc, &m.hc, s as u32, &du, &x, pre.gains(&m.hc), &dx, &dpre, true));
        // Engram's gated write in front of the block
        if m.cfg.engram.iter().any(|e| e.layer as usize == l) {
            let (x_in, kv) = (kp(&p("engram.in.x"))?, kp(&p("engram.wkv.out"))?);
            let shape = EngramGateShape::new(s as u32, hc as u32, d as u32, m.eps, 1e-6);
            let mask = run.upload("mask", &vec![1.0f32; s]);
            let (coef, dx_in, dkv, dw) = (g.storage((s * hc * 3) as u64), g.storage((s * width) as u64), g.storage((s * (hc + 1) * d) as u64), g.storage(width as u64));
            run.extend(model::engram::engram_gate_bwd(g, &m.k.engram, &shape, &x_in, &kv, lw.w(&p("engram.gate_w")), &mask, &dx, &coef, &dx_in, &dkv, &dw));
            return Ok((dx_in, dpre));
        }
        Ok((dx, dpre))
    }

    /// The MoE sublayer's backward: the routed experts' input and routing gradients through their frozen bank, the
    /// shared expert's input gradient, and the router's (its rows of the selected experts) into `da` (written).
    fn moe_bwd(&self, run: &mut Run, lw: &LayerWeights, l: usize, a: &MoeActs, dmo: &DeviceBuffer, da: &DeviceBuffer) {
        let m = self.m;
        let g = m.g;
        let c = &m.cfg;
        let t = &c.raw.text_config;
        let (s, d, ff, n_sel) = (a.shape.rows as usize, c.dim as usize, c.moe_inter as usize, a.shape.n_experts as usize);
        let f = |what: &str| format!("layers.{l}.ffn.{what}");
        let spec = m.glu_spec();
        let bs = GroupedExpertBwdScratch::new_for(g, &a.shape, &spec);
        let dgate = g.storage((s * n_sel) as u64);
        run.extend(expert_bwd_grouped_banks(g, &self.k.gb, (&spec, &m.k.glu), &a.shape, &a.gate, dmo, self.grouped(&a.banks), &GroupedBankGrads::default(), &a.scratch, &bs, Some(&dgate), da, false));
        let [w1, w3, w2] = ["w1", "w3", "w2"].map(|p| self.base(run, lw, &f(&format!("shared_experts.{p}.weight"))));
        let (d_h, d_gp, d_up) = (g.storage((s * ff) as u64), g.storage((s * ff) as u64), g.storage((s * ff) as u64));
        let sbs = SharedExpertBwdScratch { d_h: &d_h, d_gate_pre: &d_gp, d_up: &d_up, d_mlp_out: None, d_gate_scalar: None, d_gate_logits: None };
        // under the quant numerics the forward fake-quantised the down projection's input through the gate projection's
        // buffer: the gate projection again, as the forward made it
        let gate_pre = match m.quant() {
            Some(_) => m.base_linear(run, lw, &f("shared_experts.w1.weight"), &a.xq, s, d, ff, true),
            None => a.shared[0].clone(),
        };
        let acts = SharedExpertActs { gate_pre: &gate_pre, up: &a.shared[1], h: &a.shared[2], mlp_out: None, gate_logits: None, gate_scalar: None };
        let mut dx = |proj: GluProj, dy: &DeviceBuffer, dx: &DeviceBuffer, k: u32, n: u32, acc: bool| {
            let w = match proj {
                GluProj::Gate | GluProj::GateUp => &w1,
                GluProj::Up => &w3,
                GluProj::Down => &w2,
            };
            self.base_dx(w, dy, dx, s, k as usize, n as usize, acc)
        };
        run.extend(shared_expert_bwd_glu_by(g, &m.k.glu, &spec, s as u32, d as u32, ff as u32, &acts, &sbs, dmo, da, true, &mut dx));
        let kind = RouterKind::SqrtSoftplusNoAuxTc { norm_topk_prob: t.norm_topk_prob, routed_scaling: t.routed_scaling_factor as f32 };
        let dlogits = g.storage((s * n_sel) as u64);
        run.extend(router_bwd(g, &self.k.router, kind, &a.shape, &a.logits, &a.gate, &dgate, &dlogits, None));
        run.push(g.step(self.k.dx, &[&dlogits, &a.wg, da], &[s as u32, d as u32, n_sel as u32, 1], (s * d) as u32));
    }

    /// The attention sublayer's backward from the gradient of its output `dfo` into the gradient of its input `da`
    /// (written): the output projection, the inverse RoPE, the sparse attention, the query and window-KV paths with
    /// their adapters, the compressed rows' gradient to their source, and a source's own compressor.
    #[allow(clippy::too_many_arguments)]
    fn attn_bwd(&self, run: &mut Run, lw: &LayerWeights, l: usize, keep: &Keep, dfo: &DeviceBuffer, da: &DeviceBuffer, pass: &mut Pass, dckv: &mut HashMap<usize, DeviceBuffer>) -> Result<(), String> {
        let m = self.m;
        let g = m.g;
        let c = &m.cfg;
        let s = pass.s;
        let (d, heads, hd, rd, ql) = (c.dim as usize, c.heads, c.head_dim as usize, c.rope_dim, c.q_lora as usize);
        let nq = heads as usize * hd;
        let p = |what: &str| format!("layers.{l}.attn.{what}");
        let kp = |name: &str| keep.get(name).cloned().ok_or_else(|| format!("train: layer {l}: the recompute kept no '{name}'"));
        let ropes = pass.ropes.clone();
        let rope = &ropes[m.rope_of[l]];
        let (qw, kw) = (PairWindow::tail(heads, hd as u32, rd), PairWindow::tail(1, hd as u32, rd));
        // the grouped output projection
        let oshape = OprojShape { groups: c.o_groups, group_in: heads * hd as u32 / c.o_groups, rank: c.o_lora, out_dim: c.dim };
        let wr = (c.o_groups * c.o_lora) as usize;
        let (dr, d_o) = (g.storage((s * wr) as u64), g.storage((s * nq) as u64));
        // every adapter's gradient at the input its forward multiplied: the fake-quant's under the quant numerics
        let r_in = run.maybe_fq(&kp(&p("wo_b.in"))?.0, s, wr, m.quant())?;
        let (wo_b, wob) = (p("wo_b.weight"), self.base(run, lw, &p("wo_b.weight")));
        let mut b_dx = |dy: &DeviceBuffer, drb: &DeviceBuffer| self.linear_bwd(&wob, &wo_b, dy, &r_in, drb, s, wr, d, false);
        // `wo_a` per group: as stored through the op façade's input gradient over its row window where whole tiles make
        // the window, else one `bmm` over its f32 decode
        let (groups, rank) = (oshape.groups as usize, oshape.rank as usize);
        let woa = match self.base(run, lw, &p("wo_a.weight")) {
            Base::Stored(w) if lw.packed(&p("wo_a.weight")).is_some_and(|pk| rank.is_multiple_of(pk.block)) => Base::Stored(w),
            _ => Base::Dense(m.dense(run, lw, &p("wo_a.weight"))),
        };
        let mut a_dx = |drg: &DeviceBuffer, rows: u32, dog: &DeviceBuffer| match &woa {
            Base::Dense(w) => vec![model::gdn::bmm_step(g, self.k.bmm, oshape.groups, rows, oshape.rank, oshape.group_in, false, false, 1.0, drg, 0, w, 0, dog, 0)],
            Base::Stored(w) => {
                let (ops, mr) = (m.ops().expect("Base::Stored only with the op façade"), rows as usize);
                let mut st = Vec::new();
                let gin = oshape.group_in;
                for grp in 0..groups {
                    // the group's rows of the incoming gradient as a dense `[rows, rank]` operand, its input gradient into
                    // a `[rows, group_in]` buffer of its own, copied into place (offsets as kernel parameters)
                    let (dyg, dxg) = (g.storage((mr * rank) as u64), g.storage(u64::from(rows * gin)));
                    st.push(g.step(m.k.copy_cols, &[drg, &dyg], &[rows, rank as u32, rank as u32, (grp * mr * rank) as u32, rank as u32, 0], rows * rank as u32));
                    ops.matmul_dx_rows(&mut st, w, ((grp * rank) as u32, rank as u32), &dyg, rows, &dxg, 0, false);
                    st.push(g.step(m.k.copy_cols, &[&dxg, dog], &[rows, gin, gin, 0, gin, grp as u32 * rows * gin], rows * gin));
                }
                st
            }
        };
        run.extend(grouped_oproj_bwd_steps_by(g, dfo, &dr, &d_o, s as u32, oshape, &mut b_dx, &mut a_dx)?);
        // the output was de-rotated with the query position: rotate its gradient
        run.push(rope_pairs_at_step(g, m.k.rope, &d_o, &pass.pos, rope, s as u32, qw, false));
        // the sparse attention
        let (q, (kvs, kvn), (idxb, idxn)) = (kp(&p("sparse_attn.q"))?.0, kp(&p("sparse_attn.kv"))?, kp(&p("sparse_attn.idx"))?);
        let (kv_rows, width) = (kvn / hd, idxn / s);
        let idx: Vec<i32> = run.read_at(&idxb, 0, idxn).iter().map(|v| v.to_bits() as i32).collect();
        let shape = SparseShape { rows: s as u32, heads, head_dim: hd as u32, topk: width as u32, kv_rows: kv_rows as u32 };
        let (off, ent) = inverse_lists(&idx, shape);
        let (ob, eb) = (run.positions(&off), run.positions(&ent));
        let (pds, dq, dsink, dkv) = (g.storage(bwd_scratch_words(shape).max(1)), g.storage((s * nq) as u64), g.storage((s * heads as usize) as u64), g.storage((kv_rows * hd).max(1) as u64));
        let b = SparseBwd { q: &q, kv: &kvs, sink: lw.w(&p("attn_sink")), idx: &idxb, dout: &d_o, inv_off: &ob, inv_ent: &eb, pds: &pds, dq: &dq, dsink: &dsink, dkv: &dkv };
        run.extend(sparse_attn_sink_bwd_steps(g, self.k.attn, &b, shape, (hd as f32).powf(-0.5), false)?);
        // the query: its RoPE, wq_b, q_norm, wq_a
        run.push(rope_pairs_at_step(g, m.k.rope, &dq, &pass.pos, rope, s as u32, qw, true));
        let (a_in, qr, qa) = (kp(&format!("layers.{l}.attn_norm.out"))?.0, kp(&p("q_norm.out"))?.0, kp(&p("wq_a.out"))?.0);
        let (a_in, qr) = (run.maybe_fq(&a_in, s, d, m.quant())?, run.maybe_fq(&qr, s, ql, m.quant())?);
        let dqr = g.storage((s * ql) as u64);
        let wqb = self.base(run, lw, &p("wq_b.weight"));
        run.extend(self.linear_bwd(&wqb, &p("wq_b.weight"), &dq, &qr, &dqr, s, ql, nq, false));
        let dqa = g.storage((s * ql) as u64);
        self.rms_bwd(run, &qa, lw.w(&p("q_norm.weight")), &dqr, &dqa, s, ql);
        let wqa = self.base(run, lw, &p("wq_a.weight"));
        run.extend(self.linear_bwd(&wqa, &p("wq_a.weight"), &dqa, &a_in, da, s, d, ql, false));
        // the window KV: this layer's own rows of the KV set
        let dkw = g.storage((s * hd) as u64);
        run.copy_rows(&dkv, 0, &dkw, 0, s, hd);
        run.push(rope_pairs_at_step(g, m.k.rope, &dkw, &pass.pos, rope, s as u32, kw, true));
        let dkv0 = g.storage((s * hd) as u64);
        self.rms_bwd(run, &kp(&p("wkv.out"))?.0, lw.w(&p("kv_norm.weight")), &dkw, &dkv0, s, hd);
        let wkv = self.base(run, lw, &p("wkv.weight"));
        run.extend(self.linear_bwd(&wkv, &p("wkv.weight"), &dkv0, &a_in, da, s, d, hd, true));
        // the compressed rows: their source's latents
        let role = *m.roles.layer(l);
        if kv_rows > s {
            let src = role.kv.layer(l).ok_or_else(|| format!("train: layer {l} attends compressed rows without a KV source"))?;
            let vis = kv_rows - s;
            let acc = dckv.entry(src).or_insert_with(|| g.storage((vis * hd) as u64)).clone();
            let tmp = g.storage((vis * hd) as u64);
            run.copy_rows(&dkv, s, &tmp, 0, vis, hd);
            run.push(g.step(self.k.axpy, &[&acc, &tmp], &[(vis * hd) as u32, f(1.0)], (vis * hd) as u32));
        }
        if role.kv == Producer::Own {
            self.compress_bwd(run, lw, l, keep, pass, dckv, da)?;
        }
        Ok(())
    }

    /// A KV source's compressor backward, from its latents' gradient (every layer that attended them has added its
    /// share) into `da` (added): the latents' RoPE at their positions, the norm, the gated pool, the two projections.
    #[allow(clippy::too_many_arguments)]
    fn compress_bwd(&self, run: &mut Run, lw: &LayerWeights, l: usize, keep: &Keep, pass: &mut Pass, dckv: &mut HashMap<usize, DeviceBuffer>, da: &DeviceBuffer) -> Result<(), String> {
        let m = self.m;
        let g = m.g;
        let c = &m.cfg;
        let s = pass.s;
        let (d, hd) = (c.dim as usize, c.head_dim as usize);
        let ratio = m.roles.layer(l).ratio as usize;
        let nc = compressed_len(s as u32, ratio as u32) as usize;
        let Some(dl) = dckv.remove(&l) else { return Ok(()) };
        if nc == 0 {
            return Ok(());
        }
        let p = |what: &str| format!("layers.{l}.attn.{what}");
        let kp = |name: &str| keep.get(name).map(|v| v.0.clone()).ok_or_else(|| format!("train: layer {l}: the recompute kept no '{name}'"));
        let cpos = run.positions(&compressed_positions(0, nc as u32, ratio as u32));
        let ropes = pass.ropes.clone();
        run.push(rope_pairs_at_step(g, m.k.rope, &dl, &cpos, &ropes[m.rope_of[l]], nc as u32, PairWindow::tail(1, hd as u32, c.rope_dim), true));
        let dpool = g.storage((nc * hd) as u64);
        self.rms_bwd(run, &kp(&p("compressor.pool.out"))?, lw.w(&p("compressor.norm.weight")), &dl, &dpool, nc, hd);
        let wkv = self.base(run, lw, &p("compressor.wkv.weight"));
        if ratio > 1 {
            let (kvp, gate) = (kp(&p("compressor.wkv.out"))?, kp(&p("compressor.wgate.out"))?);
            let (dk, dg) = (g.storage((s * hd) as u64), g.storage((s * hd) as u64));
            run.push(gated_pool_bwd_step(g, self.k.pool, &kvp, &gate, &dpool, &dk, &dg, nc as u32, ratio as u32, hd as u32));
            let wg = self.base(run, lw, &p("compressor.wgate.weight"));
            for (dy, w) in [(&dk, &wkv), (&dg, &wg)] {
                run.extend(self.base_dx(w, dy, da, s, d, hd, true));
            }
        } else {
            run.extend(self.base_dx(&wkv, &dpool, da, nc, d, hd, true));
        }
        Ok(())
    }
}

/// A sequence's key among the remembered selections.
fn tokens_key(tokens: &[u32]) -> u64 {
    let mut h = DefaultHasher::new();
    tokens.hash(&mut h);
    h.finish()
}

/// The sqrt-softplus router's weights over a held selection: per row, `s_e = sqrt(softplus(logit_e))` (softplus linear
/// past 20, as torch's threshold) for the selected experts, normalised over them (`+ 1e-20`) when `norm`, times `scale`;
/// 0 elsewhere. The router kernel's arithmetic (`router_gate_sigmoid.wgsl`, score 1) on the host.
fn held_gate(logits: &[f32], mask: &[bool], ne: usize, norm: bool, scale: f32) -> Vec<f32> {
    let score = |l: f32| if l > 20.0 { l.sqrt() } else { l.exp().ln_1p().sqrt() };
    let mut out = vec![0f32; logits.len()];
    for (r, row) in out.chunks_mut(ne).enumerate() {
        let sel = |e: usize| mask[r * ne + e];
        let z: f32 = (0..ne).filter(|&e| sel(e)).map(|e| score(logits[r * ne + e])).sum::<f32>() + 1e-20;
        for (e, w) in row.iter_mut().enumerate().filter(|(e, _)| sel(*e)) {
            let s = score(logits[r * ne + e]);
            *w = scale * if norm { s / z } else { s };
        }
    }
    out
}

impl Run<'_, '_> {
    fn extend(&mut self, steps: impl IntoIterator<Item = Step>) {
        self.steps.extend(steps);
    }
}
