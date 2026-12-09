// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The text forward of DeepSeek V4.1 Flash, assembled from the shared operations (every equation is a `model` op;
//! this file only wires them):
//!
//! embedding -> four hyper-connected copies (`model::mhc`, the one-sublayer lag) -> per layer: Engram on its layers
//! (`model::engram` hashing, row gather, the `engram_gate` op), attention (low-rank q, window KV in a ring, the KV
//! compressor `model::kv_compress` on KV sources, the lightning indexer and two-level candidates
//! `model::lightning_index` on index sources, cross-layer sharing `model::index_share`, partial interleaved RoPE
//! `model::rope_table`, sparse attention with sink `model::sparse_attn_sink`, inverse RoPE, grouped low-rank output
//! `model::grouped_oproj`), MoE (sqrt-softplus noaux router `model::moe::router_fwd_biased`, clamped SwiGLU experts
//! with the routing weight before `w2`, the shared expert) -> the final collapse, norm and head.
//!
//! [`Numerics::Quant`] applies every fake-quant the reference applies (`model::act_quant::FakeQuant`): the e4m3 1x32
//! activation quant in front of each fp8/fp4 GEMM, FQ8 of the window KV and of `o`, FQ4 of the indexer's queries and
//! keys and of the compressed KV, and the `w2` input of every expert after its routing weight (`q(w * h)`).
//!
//! Device-resident: the residual stream, every intermediate and the per-sequence state (window rings, compressor
//! carries, compressed KV, index keys) live on the given `Gpu` (which may be the CPU backend); a layer's steps are
//! recorded and submitted together. The host only prepares what depends on token ids alone (embedding rows, Engram
//! hashes and their table rows, window index lists, positions) and reads two things per layer and call: the router's
//! gate (which routed experts to decode and bind) and, at the end, the last row's logits. Stage taps, when asked for,
//! read their buffers (a debugging and parity path; without a tap nothing else is read).
//!
//! Weights stream: a layer's dense parameters are read while the layer before it runs (a prefetch thread) and uploaded
//! when the layer runs (fp8 tiles as stored; bf16/f32 ones decoded on the host, in parallel), then dropped unless
//! [`Model::set_resident_budget`] leaves room to keep them on the device, as stored. Routed experts are read when the
//! router selects them (in parallel, each handed on as its read finishes), uploaded as stored (MXFP4) and run in expert
//! order, and kept on the device across calls when [`Model::set_expert_cache`] gives them room (keyed by layer and
//! expert, evicted by [`ExpertEviction`]). The Engram rows a call needs are read at its start, on their own thread.
//!
//! Products: a stored weight over few rows is read as stored by the float-read GEMV of its tier
//! (`model::ops::stored_gemv_step`: `matmul_fp8_gemv`, `matmul_mxfp4_gemv`, or a native build of the same contract the
//! device's tuner measured faster), which decodes the weight exactly in registers and multiplies it with the f32
//! activations; how many rows it takes is measured on the device per product class against the product the call would
//! take instead (`Model::gemv_serves`, at most `model::ops::GEMV_MAX_ROWS`), and a routed expert's rows count per
//! expert (each expert runs over the rows that selected it, gathered, on one device as expert-parallel). Past that,
//! under [`Numerics::Quant`] a product whose activations are the e4m3 fake-quant's outputs (exact in bf16) runs through
//! the op façade (`model::ops::Ops::matmul_rows`, bf16 activations: the tuner's dequantising tensor-core GEMM
//! `matmul_fp8_dq_mma*` where it measured one faster, else the tile decode to bf16 and the library GEMM, else the f32
//! kernels); any other decodes the weight into f32 on the device (`weight_decode`, bit-equal to the host codec) for the
//! f32 GEMM. Every one is the f32-accumulated product of the exact operands, differing only in summation order. An f32
//! weight takes the f32 GEMV `model::block::gemv_tier` selects, or the f32 GEMM.
//!
//! Expert parallelism ([`Model::set_expert_parallel`], `crate::ep`): the routed experts split over the ranks of a job,
//! each rank computing only its own (kept in its expert cache, read when missing like any other). Per MoE layer the
//! selected (row, expert) pairs go to the ranks holding their experts with `all_to_all_v` on the device and the
//! weighted outputs come back the same way, summed per row in ascending expert order as on one device. A rank either
//! brings token rows ([`Model::forward`], its own sequence; the dense layers run where the rows are) or only serves its
//! experts ([`Model::serve_experts`]); the head is uploaded by the first call that brings rows.
//!
//! One prefill chunk from position 0, then single-token decode steps: the reference supports nothing else (its
//! compressor, indexer and window decode branches assume one token).

use std::cell::{Cell, OnceCell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::time::Instant;

use gpu_core::{f, markers, CollectiveDtype, DeviceBuffer, Gpu, Step};
use model::collective::{all_to_all_v_buffers, Payload};
use model::act_quant::{fake_quant_step, FakeQuant};
use model::engram::{engram_gate_fwd, EngramGateShape, EngramIds, NgramHashLayout, NgramHistory};
use model::fp8::Fp8Format;
use model::glu::{expert_fwd_glu_weight_first, expert_fwd_glu_weight_first_by, GatedAct, GluIds, GluLayout, GluProj, GluScratch, GluSpec, GluWeights};
use model::grouped_oproj::{grouped_oproj_steps, grouped_oproj_steps_by, OprojScratch, OprojShape};
use model::index_share::{CandidateRole, LayerRoles, Producer, SharedState, Slot};
use model::kv_compress::{compressed_len, gated_pool_step};
use model::lightning_index::{self as lix, CandidateBlocks, IndexIds, IndexerShape, Span};
use model::mhc::{self, MhcIds, MhcShape, MixerWeights, PreGains};
use model::ops::{stored_gemv_step, Act, Ops, Weight, GEMV_MAX_ROWS};
use model::moe::{expert_fwd_grouped_weighted, GroupedBank, GroupedExpertFwdIds, GroupedExpertScratch, RouteWeight, StoredBank, StoredBankCtx, StoredExpertBank};
use model::moe::{router_fwd_biased, shared_expert_fwd_glu, shared_expert_fwd_glu_by, MoeIds, MoeShape, RouterBias, RouterKind, SharedExpertIds, SharedExpertScratch};
use model::rope_table::{inv_freq_table, rope_pairs_at_step, DeviceRope, PairWindow};
use model::sparse_attn_sink::{sparse_attn_sink_step, window_indices, Numerics as AttnNumerics, SparseShape};

use crate::config::Deepseek41Config;
use crate::ep::{EpStats, ExpertParallel};
use crate::weights::{Bytes, Packed, Weights};

mod expert_cache;
use expert_cache::{ExpertCache, HostExperts, HostPacked};
pub use expert_cache::{ExpertCacheStats, ExpertEviction, ExpertPlan};

/// The device kernels the forward dispatches (register them on the `Gpu` it is given).
pub const KERNELS: &[(&str, &str)] = &[
    ("matmul", kernels::MATMUL),
    ("router_gate_sigmoid", kernels::ROUTER_GATE_SIGMOID),
    ("moe_linear_gated", kernels::MOE_LINEAR_GATED),
    ("glu_act", kernels::GLU_ACT),
    ("glu_act_bwd", kernels::GLU_ACT_BWD),
    ("silu_mul", kernels::SILU_MUL),
    ("scale_add", kernels::SCALE_ADD),
    ("add_inplace", kernels::ADD_INPLACE),
    ("sigmoid", kernels::SIGMOID),
    ("scale_row", kernels::SCALE_ROW),
    ("add2", kernels::ADD2),
    ("rows_gather_weighted", kernels::ROWS_GATHER_WEIGHTED),
    ("rows_gather_weighted_bwd", kernels::ROWS_GATHER_WEIGHTED_BWD),
    ("engram_gate", kernels::ENGRAM_GATE),
    ("engram_gate_bwd_rows", kernels::ENGRAM_GATE_BWD_ROWS),
    ("engram_gate_bwd_cols", kernels::ENGRAM_GATE_BWD_COLS),
    model::act_quant::KERNELS[0],
    ("rmsnorm", kernels::RMSNORM),
    ("copy_cols", kernels::COPY_COLS),
    ("axpy", kernels::AXPY),
    ("bmm", kernels::BMM),
    ("mhc_mixes", kernels::MHC_MIXES),
    ("mhc_maps", kernels::MHC_MAPS),
    ("mhc_pre", kernels::MHC_PRE),
    ("mhc_post", kernels::MHC_POST),
    ("rope_pairs_at", kernels::ROPE_PAIRS_AT),
    ("sparse_attn_sink", kernels::SPARSE_ATTN_SINK),
    ("gated_pool", kernels::GATED_POOL),
    ("lightning_index_scores", kernels::LIGHTNING_INDEX_SCORES),
    ("index_candidate_blocks", kernels::INDEX_CANDIDATE_BLOCKS),
    ("index_mask_fill", kernels::INDEX_MASK_FILL),
    ("index_topk_select", kernels::INDEX_TOPK_SELECT),
    ("index_topk_list", kernels::INDEX_TOPK_LIST),
    ("matmul_gemv", kernels::MATMUL_GEMV),
];

/// The grouped expert forward's routing, gather, GEMM and combine kernels (`model::moe::GroupedExpertFwdIds`).
const GROUPED_KERNELS: &[(&str, &str)] = &[
    ("router_topk_compact", kernels::ROUTER_TOPK_COMPACT),
    ("moe_group_counts", kernels::MOE_GROUP_COUNTS),
    ("moe_group_perm_emit", kernels::MOE_GROUP_PERM_EMIT),
    ("moe_group_combine", kernels::MOE_GROUP_COMBINE),
    ("scan_block", kernels::SCAN_BLOCK),
    ("scan_add", kernels::SCAN_ADD),
    ("embed", kernels::EMBED),
    ("matmul_reg3_grouped", kernels::MATMUL_REG3_GROUPED),
];

/// The `weight_decode` tiers the forward decodes stored weights with on the device: fp8 tiles and MXFP4.
fn decode_variants() -> [(&'static str, &'static str); 2] {
    let v = |fmt: kernels::template::DecodeFormat| kernels::template::interned("weight_decode", kernels::WEIGHT_DECODE, &[("FMT", fmt as u32)]).expect("weight_decode.wgsl has the FMT constant");
    [v(kernels::template::DecodeFormat::Fp8E4m3), v(kernels::template::DecodeFormat::Mxfp4)]
}

/// Every kernel the forward dispatches: [`KERNELS`], the two `weight_decode` tiers, the stored-format GEMVs of the two
/// tiers at every row capacity and the op façade's set (register this list on the `Gpu` the model is given).
pub fn kernels() -> &'static [(&'static str, &'static str)] {
    static LIST: std::sync::OnceLock<Vec<(&'static str, &'static str)>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        let gemvs = kernels::template::gemv_variants().into_iter().filter(|(name, _)| name.starts_with("matmul_fp8_gemv") || name.starts_with("matmul_mxfp4_gemv"));
        let mut list: Vec<(&'static str, &'static str)> = KERNELS.iter().copied().chain(decode_variants()).chain(gemvs).collect();
        // the op façade ([`Ops`]) the many-row products of stored weights take under [`Numerics::Quant`]
        model::ops::extend_kernel_list(&mut list, model::ops::kernel_list());
        // the grouped expert forward over stored banks (an expert-parallel rank's resident share, `Model::preload_experts`)
        model::ops::extend_kernel_list(&mut list, GROUPED_KERNELS);
        model::ops::extend_kernel_list(&mut list, model::moe::GROUPED_TC_KERNELS);
        model::ops::extend_kernel_list(&mut list, &model::moe::stored::kernels());
        model::ops::extend_kernel_list(&mut list, model::moe::ROUTE_WEIGHT_KERNELS);
        list
    })
}

/// Which numerics the forward reproduces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Numerics {
    /// fp32 activations, no activation quantizer (the weights are the stored fp8/fp4 values, decoded).
    Fp32,
    /// Every activation fake-quant of the reference (see the module doc).
    Quant,
}

/// A stage tap: `(name, values)`, named as the reference goldens (`layers.<l>.attn.wq_a.out`, `norm.out`, ...).
pub type Tap<'a> = &'a mut dyn FnMut(&str, &[f32]);

/// Kernel indices on the model's `Gpu`.
struct Kern {
    matmul: usize,
    /// `matmul_gemv`: the f32 decode-regime GEMV (one workgroup per output), where `model::block::gemv_tier` selects it.
    gemv: usize,
    add_inplace: usize,
    rmsnorm: usize,
    copy_cols: usize,
    /// `rows_gather_weighted`: the expert exchange's row gathers and its weighted combine.
    gather: usize,
    axpy: usize,
    rope: usize,
    attn: usize,
    pool: usize,
    /// `weight_decode` for fp8 tiles and for MXFP4.
    dec_fp8: usize,
    dec_fp4: usize,
    moe: MoeIds,
    glu: GluIds,
    shared: SharedExpertIds,
    engram: EngramIds,
    mhc: MhcIds,
    index: IndexIds,
}

/// One layer's dense weights on the device for one call: the stored form ([`ResidentLayer`]) and the f32 decodes of
/// stored weights made for this call (by a product that reads f32 weights: the many-row products of a prefill).
struct LayerWeights {
    rl: Rc<ResidentLayer>,
    decoded: RefCell<HashMap<String, DeviceBuffer>>,
}

/// A weight as stored (fp8 tiles or MXFP4) on the device: read as stored by the decode-regime GEMV
/// ([`model::ops::stored_gemv_step`]), or decoded into f32 by `weight_decode` for a product of many rows.
struct DevPacked {
    fp4: bool,
    n: usize,
    k: usize,
    block: usize,
    w: DeviceBuffer,
    sc: DeviceBuffer,
    bytes: u64,
    /// The weight's first row in `w` and the rows `w` holds: `0` and `n` for a buffer of its own; a slot of a layer's
    /// stored expert bank ([`LayerBank::view`]) is `n` rows at `row0` of the bank's `total`, read in place.
    row0: usize,
    total: usize,
}

/// One layer's dense weights on the device in the form they are kept between calls: fp8-tile ones as stored, the others
/// and the derived ones as f32.
struct ResidentLayer {
    packed: HashMap<String, DevPacked>,
    plain: HashMap<String, DeviceBuffer>,
    bytes: u64,
}

/// One layer's dense weights read on the host (by a prefetch thread): the packed ones as stored, the others decoded,
/// the derived ones computed.
struct HostLayer<'w> {
    packed: Vec<(String, Packed<'w>)>,
    plain: Vec<(String, Vec<f32>)>,
}

/// Layer `l`'s dense parameter names: everything but the routed experts and the Engram table.
fn dense_names(w: &Weights, l: usize) -> Vec<String> {
    let pre = format!("layers.{l}.");
    w.names().filter(|n| n.starts_with(&pre) && !n.contains(".ffn.experts.") && !n.contains(".engram.embed.")).cloned().collect()
}

/// Read layer `l`'s dense weights from storage on the host, on up to `threads` threads (no device work: a prefetch
/// thread runs it while the layer before computes).
fn fetch_layer<'w>(w: &'w Weights, cfg: &Deepseek41Config, l: usize, threads: usize) -> Result<HostLayer<'w>, String> {
    let (pk_names, host_names): (Vec<String>, Vec<String>) = dense_names(w, l).into_iter().partition(|n| w.is_packed(n));
    let mut slots: Vec<Option<Packed<'w>>> = (0..pk_names.len()).map(|_| None).collect();
    w.packed_each(&pk_names, threads, |i, p| {
        slots[i] = p;
        Ok(())
    })?;
    let packed = pk_names.into_iter().zip(slots).map(|(n, p)| p.map(|p| (n.clone(), p)).ok_or_else(|| format!("{n}: not stored packed"))).collect::<Result<Vec<_>, String>>()?;
    let mut plain: Vec<(String, Vec<f32>)> = host_names.iter().cloned().zip(w.take_many(&host_names, threads)?).collect();
    let get = |plain: &[(String, Vec<f32>)], name: &str| -> Result<Vec<f32>, String> {
        match plain.iter().find(|(n, _)| n == name) {
            Some((_, v)) => Ok(v.clone()),
            None => w.take(name),
        }
    };
    let f = |s: &str| format!("layers.{l}.ffn.{s}");
    let mut bias = get(&plain, &f("gate.bias"))?;
    bias.extend_from_slice(&get(&plain, &f("gate.bias_vl"))?);
    plain.push((f("gate.bias_sets"), bias));
    if cfg.engram_table(l as u32).is_some() {
        let e = |s: &str| format!("layers.{l}.engram.{s}");
        let gw: Vec<f32> = get(&plain, &e("q_weight"))?.iter().zip(&get(&plain, &e("k_weight"))?).map(|(a, b)| a * b).collect();
        plain.push((e("gate_w"), gw));
    }
    Ok(HostLayer { packed, plain })
}

impl LayerWeights {
    /// A weight held as f32 (not stored packed).
    fn w(&self, name: &str) -> &DeviceBuffer {
        self.rl.plain.get(name).unwrap_or_else(|| panic!("device weight {name} not uploaded as f32"))
    }

    /// A weight held as stored.
    fn packed(&self, name: &str) -> Option<&DevPacked> {
        self.rl.packed.get(name)
    }
}

impl DevPacked {
    /// The stored weight as the shared ops' [`Weight`] (fp8 E4M3 tiles with their f32 scales, or MXFP4).
    fn weight(&self) -> Weight {
        let (w, s, n, k) = (self.w.clone(), self.sc.clone(), self.total as u32, self.k as u32);
        if self.fp4 {
            Weight::from_stored_mxfp4(w, s, n, k)
        } else {
            Weight::from_stored_fp8(Fp8Format::E4M3, w, s, n, k, self.block as u32)
        }
    }
}

/// Per-sequence state, on the device: each layer's window ring, the compressors' carried partial groups, the
/// compressed KV and index keys of their source layers (with their row counts), and (on the host) the Engram n-gram
/// history. The RoPE tables are the model's, shared by every sequence ([`Model::forward_batch`] runs many).
pub struct Cache {
    pos: usize,
    capacity: usize,
    ring: Vec<DeviceBuffer>,
    carry: Vec<Option<(DeviceBuffer, DeviceBuffer)>>,
    ckv: Vec<Option<DeviceBuffer>>,
    ikeys: Vec<Option<DeviceBuffer>>,
    rows: Vec<usize>,
    ngram: NgramHistory,
}

/// One sequence of a [`Model::forward_batch`] call: its cache and the tokens it brings (its whole prompt at position
/// 0, or one token after it).
pub struct BatchSeq<'c> {
    pub cache: &'c mut Cache,
    pub tokens: &'c [u32],
}

/// Where one sequence's rows sit in a batched call: rows `r0 .. r0 + s` of every row-wise buffer, the first at
/// position `start` of its sequence.
#[derive(Clone, Copy, Debug)]
struct Lane {
    r0: usize,
    s: usize,
    start: usize,
}

impl Lane {
    /// Window rows this lane's attention reads: its own rows in a prefill, the whole ring in a decode step.
    fn wrows(&self, win: usize) -> usize {
        if self.start == 0 {
            self.s
        } else {
            win
        }
    }
}

/// What the attention sublayer of a batched call works over: each lane's cache and rows, the call's row positions
/// (`[s]`), the RoPE tables, and the index lists and candidate masks layers share within the call.
struct Attn<'a, 'c> {
    caches: &'a mut [&'c mut Cache],
    lanes: &'a [Lane],
    s: usize,
    pos: &'a DeviceBuffer,
    ropes: &'a [DeviceRope],
    topk: &'a mut SharedState<LaneLists>,
    cand: &'a mut SharedState<Vec<Option<DeviceBuffer>>>,
    /// Index lists given per layer in place of that layer's indexer (`train`'s gradient check holds the discrete
    /// choices of a recorded forward fixed).
    lists: Option<&'a HashMap<usize, LaneLists>>,
}

/// An index list per lane (`None` while nothing is compressed), its width, and the row of the call's concatenated KV
/// set each lane's rows start at (the list's entries are rows of that set, so a layer reading a published list must
/// lay its KV set out alike).
type LaneLists = (Vec<Option<DeviceBuffer>>, Vec<usize>, Vec<usize>);

impl Cache {
    /// Positions consumed so far.
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Positions the cache can hold.
    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

/// The assembled text model.
pub struct Model<'g> {
    pub cfg: Deepseek41Config,
    pub w: Weights,
    numerics: Cell<Numerics>,
    g: &'g Gpu,
    k: Kern,
    roles: LayerRoles,
    /// The distinct RoPE frequency sets, and which one each layer rotates with.
    invs: Vec<Vec<f32>>,
    rope_of: Vec<usize>,
    hc: MhcShape,
    eps: f32,
    layout: Option<NgramHashLayout>,
    token_class: Vec<u32>,
    cand: CandidateBlocks,
    image_token: u32,
    max_pos: usize,
    /// Blocks run: the first `layers` of the configuration.
    layers: usize,
    /// The head, uploaded by the first call that brings token rows (a rank that only serves experts never holds it).
    head: OnceCell<DeviceBuffer>,
    norm: DeviceBuffer,
    /// Layers whose dense weights stay on the device between calls, within `budget` bytes.
    resident: RefCell<HashMap<usize, Rc<ResidentLayer>>>,
    budget: Cell<u64>,
    /// Routed experts kept on the device between calls.
    experts: RefCell<ExpertCache>,
    /// Routed experts' stored bytes kept in host memory between calls.
    host_experts: RefCell<HostExperts>,
    threads: usize,
    /// Bound to the `weight_decode` bindings the two tiers do not read.
    unused: DeviceBuffer,
    /// The expert-parallel group this model's routed experts are split over, when set.
    ep: Option<ExpertParallel<'g>>,
    ep_stats: RefCell<EpStats>,
    /// The op façade on a share of `g` (built on first use; `None` where it cannot be built): the products of more
    /// rows than the stored GEMV serves, of a stored weight over e4m3-exact activations ([`Route::Ops`]).
    ops: OnceCell<Option<Ops>>,
    /// The measured stored-GEMV crossovers ([`Model::gemv_serves`]), per product class.
    crossover: RefCell<HashMap<CrossKey, Crossover>>,
    /// The RoPE tables (one per distinct frequency set) for positions `0 .. capacity`, shared by every sequence and
    /// grown to the largest cache a call brings.
    rope: RefCell<(usize, Rc<Vec<DeviceRope>>)>,
    /// The adapter whose corrections the dense linears add ([`Model::set_adapter`]).
    adapter: RefCell<Option<Rc<dyn LinearAdapter>>>,
    /// The grouped expert forward's kernels.
    grouped: GroupedExpertFwdIds,
    /// Layers whose routed experts this device holds as one stored bank per projection ([`Model::preload_experts`]).
    banks: RefCell<HashMap<usize, Rc<LayerBank>>>,
    /// The stored-bank products' context (their tuned candidates, measured once), built with the first bank.
    stored: OnceCell<StoredBankCtx>,
}

/// A layer's routed experts `first .. first + count` held as stored banks, `w1`, `w3`, `w2` each the experts' codes and
/// scales back to back in expert order (`model::moe::StoredBank::Mxfp4`).
struct LayerBank {
    first: usize,
    count: usize,
    proj: [(DeviceBuffer, DeviceBuffer); 3],
    /// Each projection's `[n, k]`.
    dims: [(usize, usize); 3],
}

impl LayerBank {
    /// Expert `e`'s three weights read in place in the bank, for the per-expert products (no copy).
    fn view(&self, e: usize) -> Option<[DevPacked; 3]> {
        let slot = e.checked_sub(self.first).filter(|&s| s < self.count)?;
        Some(std::array::from_fn(|t| {
            let (n, k) = self.dims[t];
            let (w, sc) = self.proj[t].clone();
            DevPacked { fp4: true, n, k, block: 32, w, sc, bytes: 0, row0: slot * n, total: self.count * n }
        }))
    }
}


/// A correction added to the output of a frozen linear: the adapter a training run (`train`) trains, applied by every
/// product of the layer weight it names.
pub trait LinearAdapter {
    /// The steps adding the correction of linear `name` (the checkpoint's weight name) to `y [m, n] = x [m, k] @ W^T`,
    /// none when it does not adapt that linear.
    fn forward(&self, name: &str, x: &DeviceBuffer, y: &DeviceBuffer, m: u32, k: u32, n: u32) -> Vec<Step>;
}

/// How a product of a stored weight over `m` activation rows runs ([`Model::route`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    /// The stored-format GEMV ([`stored_gemv_step`]): the weight's bytes read once, decoded in registers, f32
    /// activations.
    Gemv,
    /// The op façade's product ([`Ops::matmul_rows`] with bf16 activations): the device tuner's choice among the native
    /// dequantising tensor-core GEMMs (`matmul_fp8_dq_mma*`) and the portable tile decode to bf16 with the library GEMM.
    /// Taken only for activations that are exact in bf16 (the e4m3 fake-quant's outputs under [`Numerics::Quant`]), so
    /// the product is the f32 sum of the exact operands, as the f32 one, in another order.
    Ops,
    /// The weight decoded to f32 on the device (`weight_decode`) and the f32 product.
    F32,
}

/// The stored GEMV keeps a row count unless the alternative is faster by more than this factor: a near tie is noise,
/// and the GEMV needs no decoded copy and no activation cast.
const GEMV_TIE: f64 = 0.97;

/// A product class whose GEMV crossover is measured: the stored weight's tier (MXFP4 or fp8 tiles of `block`), its
/// `[n, k]`, and whether the alternative is [`Route::Ops`] (else [`Route::F32`]).
type CrossKey = (bool, usize, usize, usize, bool);

/// What is known of one class's crossover: the row counts measured (`1..=tested`), the largest at which the GEMV was
/// at least as fast as the alternative (every count up to it was), and whether a count lost (nothing past it is tried).
#[derive(Clone, Copy, Debug, Default)]
struct Crossover {
    tested: usize,
    best: usize,
    lost: bool,
}

/// Integer ids tapped exactly as two f32 halves, `<name>.hi` = `v >> 24` and `<name>.lo` = `v & 0xffffff` (the
/// release's Engram row ids are past f32's exact integers; the real-weight goldens store them so).
fn tap_split(run: &mut Run, name: &str, ids: &[i64]) {
    run.host(&format!("{name}.hi"), &ids.iter().map(|&v| (v >> 24) as f32).collect::<Vec<_>>());
    run.host(&format!("{name}.lo"), &ids.iter().map(|&v| (v & 0xff_ffff) as f32).collect::<Vec<_>>());
}

/// Tap the `[s, hc]` collapse gains `pre` (a mixer's maps hold them in the first `hc` of each `mix` row).
fn tap_pre(run: &mut Run, name: &str, pre: &Pre, s: usize, hc: usize, mix: usize) {
    match pre {
        Pre::Plain(b) => run.tap(name, b, s * hc),
        Pre::Maps(b) => run.tap_with(name, b, 0, s * mix, |v| (0..s).flat_map(|r| v[r * mix..r * mix + hc].to_vec()).collect()),
    }
}

/// `i32` values as the f32 words a device buffer holds them in.
fn i32_words(v: &[i32]) -> Vec<f32> {
    v.iter().map(|&x| f32::from_bits(x as u32)).collect()
}

/// One call's recorder: the steps not yet submitted and the tap, which (when present) flushes and reads.
struct Run<'a, 't> {
    g: &'a Gpu,
    k: &'a Kern,
    steps: Vec<Step>,
    tap: Option<Tap<'t>>,
    /// Every tapped buffer by its tap name and length, when a training recompute asks for the activations its backward
    /// reads (`train`): the taps name the same intermediates the reference's goldens do.
    keep: Option<HashMap<String, (DeviceBuffer, usize)>>,
}

impl Run<'_, '_> {
    fn push(&mut self, s: Step) {
        self.steps.push(s);
    }

    fn flush(&mut self) {
        if !self.steps.is_empty() {
            self.g.submit(&[], &self.steps);
            self.steps.clear();
        }
    }

    /// Words `off .. off + n` of `buf`, after everything recorded has run.
    fn read_at(&mut self, buf: &DeviceBuffer, off: usize, n: usize) -> Vec<f32> {
        self.flush();
        let mut v = vec![0f32; n];
        if n > 0 {
            self.g.read_into(buf, off as u64, &mut v);
        }
        v
    }

    fn host(&mut self, name: &str, v: &[f32]) {
        if let Some(t) = self.tap.as_mut() {
            t(name, v);
        }
    }

    /// Tap the first `n` words of `buf`.
    fn tap(&mut self, name: &str, buf: &DeviceBuffer, n: usize) {
        self.tap_with(name, buf, 0, n, |v| v);
    }

    /// Tap words `off .. off + n` of `buf`, transformed on the host.
    fn tap_with(&mut self, name: &str, buf: &DeviceBuffer, off: usize, n: usize, f: impl FnOnce(Vec<f32>) -> Vec<f32>) {
        if let Some(keep) = self.keep.as_mut() {
            if off == 0 {
                keep.insert(name.to_string(), (buf.clone(), n));
            }
        }
        if self.tap.is_some() {
            let v = f(self.read_at(buf, off, n));
            self.host(name, &v);
        }
    }

    /// Tap `n` i32 words of `buf` as their values.
    fn tap_i32(&mut self, name: &str, buf: &DeviceBuffer, n: usize) {
        self.tap_with(name, buf, 0, n, |v| v.iter().map(|x| x.to_bits() as i32 as f32).collect());
    }

    fn rms(&mut self, x: &DeviceBuffer, w: &DeviceBuffer, rows: usize, d: usize, eps: f32) -> DeviceBuffer {
        let out = self.g.storage((rows * d) as u64);
        let (kind, grid) = model::block::rms_variant(self.g, self.k.rmsnorm, None, rows as u32, d as u32);
        self.push(self.g.dispatch(kind, &[x, w, &out], &[d as u32, rows as u32, f(eps)], grid));
        out
    }

    fn fq(&mut self, x: &DeviceBuffer, rows: usize, k: usize, q: FakeQuant) -> Result<DeviceBuffer, String> {
        let out = self.g.storage((rows * k) as u64);
        self.push(fake_quant_step(self.g, q, x, &out, rows as u32, k as u32)?);
        Ok(out)
    }

    /// `fq(x)` when a quantizer is given, else `x` itself.
    fn maybe_fq(&mut self, x: &DeviceBuffer, rows: usize, k: usize, q: Option<FakeQuant>) -> Result<DeviceBuffer, String> {
        match q {
            Some(q) => self.fq(x, rows, k, q),
            None => Ok(x.clone()),
        }
    }

    /// Rows `src_row ..` of `src` into rows `dst_row ..` of `dst` (both `width` wide), `rows` of them.
    fn copy_rows(&mut self, src: &DeviceBuffer, src_row: usize, dst: &DeviceBuffer, dst_row: usize, rows: usize, width: usize) {
        if rows == 0 {
            return;
        }
        let w = width as u32;
        let p = [rows as u32, w, w, (src_row * width) as u32, w, (dst_row * width) as u32];
        self.push(self.g.step(self.k.copy_cols, &[src, dst], &p, (rows * width) as u32));
    }

    fn upload(&self, name: &str, v: &[f32]) -> DeviceBuffer {
        self.g.storage_init(name, v)
    }

    fn positions(&self, pos: &[u32]) -> DeviceBuffer {
        model::routing::upload_experts(self.g, pos)
    }
}

/// The `[rows, hc]` gains a collapse reads: the first block's identity, or the previous FFN mixer's maps.
#[derive(Clone)]
enum Pre {
    Plain(DeviceBuffer),
    Maps(DeviceBuffer),
}

impl Pre {
    fn gains<'b>(&'b self, sh: &MhcShape) -> PreGains<'b> {
        match self {
            Pre::Plain(b) => PreGains::plain(sh, b),
            Pre::Maps(b) => PreGains::maps(sh, b),
        }
    }
}

impl<'g> Model<'g> {
    /// Wire the model over a checkpoint. `token_class` is the Engram compressed vocabulary
    /// (`data::engram_vocab::compressed_vocab(tokenizer.json).map`). `layers` is how many blocks run: all of them
    /// (`cfg.n_layers`), or the first few, whose output then goes through the final collapse, norm and head (a
    /// truncated stack: the layers are exactly the release's, roles and sources by layer id). Only the final norm is
    /// uploaded here (the head by the first call that brings rows); each layer's weights are decoded and uploaded when it runs (module doc).
    pub fn new(g: &'g Gpu, cfg: Deepseek41Config, w: Weights, token_class: Vec<u32>, numerics: Numerics, layers: usize) -> Result<Model<'g>, String> {
        let t = &cfg.raw.text_config;
        if layers == 0 || layers > cfg.n_layers as usize {
            return Err(format!("forward: {layers} layers of {}", cfg.n_layers));
        }
        let n = layers;
        let below = |v: &[u32]| v.iter().map(|&x| x as usize).filter(|&x| x < n).collect::<Vec<_>>();
        let cand = Some(cfg.candidate_source as usize).filter(|&c| c < n);
        let roles = LayerRoles::resolve(&cfg.compress_ratios[..n], &below(&cfg.kv_sources), &below(&cfg.index_sources), cand)?;
        let rd = cfg.rope_dim;
        let yarn = model::yarn::YarnConfig {
            factor: t.rope_scaling.factor as f32,
            original_max_position_embeddings: t.rope_scaling.original_max_position_embeddings as u32,
            beta_fast: t.rope_scaling.beta_fast as f32,
            beta_slow: t.rope_scaling.beta_slow as f32,
            attention_factor: None,
        };
        let max_pos = t.max_position_embeddings as usize;
        let (mut invs, mut rope_of): (Vec<Vec<f32>>, Vec<usize>) = (Vec::new(), Vec::new());
        for &ratio in &cfg.compress_ratios[..n] {
            let inv = if ratio > 0 { model::yarn::scaled_inv_freq(rd, t.compress_rope_theta as f32, &yarn).0 } else { model::rope_scaling::base_inv_freq(rd, t.rope_theta as f32) };
            let i = invs.iter().position(|v| *v == inv).unwrap_or_else(|| {
                invs.push(inv);
                invs.len() - 1
            });
            rope_of.push(i);
        }
        let hc = MhcShape { hc: cfg.hc, d: cfg.dim, sinkhorn_iters: t.hc_sinkhorn_iters, hc_eps: t.hc_eps as f32, norm_eps: t.rms_norm_eps as f32 };
        let layout = if cfg.engram.is_empty() {
            None
        } else {
            let classes = u64::from(t.engram_compressed_vocab_size);
            if token_class.len() != cfg.vocab as usize || token_class.iter().any(|&c| u64::from(c) >= classes) {
                return Err(format!("engram: the compressed vocabulary has {} entries, the model {} tokens and {classes} classes", token_class.len(), cfg.vocab));
            }
            let mult: Vec<Vec<i64>> = cfg.engram.iter().map(|e| model::engram::hash_multipliers(u64::from(e.layer), classes, cfg.engram_max_ngram as usize)).collect();
            let primes: Vec<Vec<Vec<i64>>> = cfg.engram.iter().map(|e| e.primes.iter().map(|o| o.iter().map(|&p| p as i64).collect()).collect()).collect();
            let pad = i64::from(token_class[t.engram_pad_token_id as usize]);
            Some(NgramHashLayout::new(cfg.engram_max_ngram as usize, cfg.engram_heads as usize, pad, &mult, &primes)?)
        };
        let ki = |name: &str| g.kernel_index(name).ok_or_else(|| format!("kernel {name} not registered (deepseek41::forward::KERNELS)"));
        let none = usize::MAX; // backward pipelines: never dispatched here
        let k = Kern {
            matmul: ki("matmul")?,
            gemv: ki("matmul_gemv")?,
            add_inplace: ki("add_inplace")?,
            rmsnorm: ki("rmsnorm")?,
            copy_cols: ki("copy_cols")?,
            gather: ki("rows_gather_weighted")?,
            axpy: ki("axpy")?,
            rope: ki("rope_pairs_at")?,
            attn: ki("sparse_attn_sink")?,
            pool: ki("gated_pool")?,
            dec_fp8: ki(decode_variants()[0].0)?,
            dec_fp4: ki(decode_variants()[1].0)?,
            moe: MoeIds { router_gate: ki("router_gate_sigmoid")?, linear_gated: ki("moe_linear_gated")?, silu_mul: ki("silu_mul")?, scale_add: ki("scale_add")? },
            glu: GluIds { act: ki("glu_act")?, act_bwd: ki("glu_act_bwd")? },
            shared: SharedExpertIds { matmul: ki("matmul")?, silu_mul: ki("silu_mul")?, sigmoid: ki("sigmoid")?, scale_row: ki("scale_row")?, add2: ki("add2")? },
            engram: EngramIds::by_name(g)?,
            mhc: MhcIds {
                mixes: ki("mhc_mixes")?,
                maps: ki("mhc_maps")?,
                pre: ki("mhc_pre")?,
                post: ki("mhc_post")?,
                maps_bwd: none,
                param_grad: none,
                mixes_bwd_x: none,
                mixes_bwd_w: none,
                pre_bwd: none,
                post_bwd_x: none,
                post_bwd_maps: none,
            },
            index: IndexIds::resolve(g).ok_or("lightning index kernels not registered (deepseek41::forward::KERNELS)")?,
        };
        let norm = g.storage_init("norm.weight", &w.take("norm.weight")?);
        let cand = CandidateBlocks { block_size: t.candidate_block_size, topk_blocks: t.candidate_topk_blocks };
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16);
        Ok(Model {
            max_pos,
            eps: t.rms_norm_eps as f32,
            image_token: cfg.raw.image_token_id,
            cfg,
            w,
            numerics: Cell::new(numerics),
            g,
            k,
            roles,
            invs,
            rope_of,
            hc,
            layout,
            token_class,
            cand,
            layers,
            head: OnceCell::new(),
            norm,
            resident: RefCell::new(HashMap::new()),
            budget: Cell::new(0),
            experts: RefCell::new(ExpertCache::new()),
            host_experts: RefCell::new(HostExperts::new()),
            threads,
            unused: g.storage(1),
            ep: None,
            ep_stats: RefCell::new(EpStats::default()),
            ops: OnceCell::new(),
            crossover: RefCell::new(HashMap::new()),
            rope: RefCell::new((0, Rc::new(Vec::new()))),
            adapter: RefCell::new(None),
            grouped: GroupedExpertFwdIds {
                router_topk_compact: ki("router_topk_compact")?,
                group_counts: ki("moe_group_counts")?,
                scan_block: ki("scan_block")?,
                scan_add: ki("scan_add")?,
                perm_emit: ki("moe_group_perm_emit")?,
                gather: ki("embed")?,
                gemm_grouped: ki(model::moe::GroupedGemm::TensorCore.forward_slot())?,
                silu_mul: ki("silu_mul")?,
                combine: ki("moe_group_combine")?,
            },
            banks: RefCell::new(HashMap::new()),
            stored: OnceCell::new(),
        })
    }

    /// Add `adapter`'s corrections to the linears it names from now on (`None`: the frozen base alone).
    pub fn set_adapter(&self, adapter: Option<Rc<dyn LinearAdapter>>) {
        *self.adapter.borrow_mut() = adapter;
    }

    /// The device the model runs on.
    pub fn gpu(&self) -> &'g Gpu {
        self.g
    }

    /// The numerics the next call reproduces.
    pub fn numerics(&self) -> Numerics {
        self.numerics.get()
    }

    /// Reproduce `numerics` from the next call on (the caches a sequence holds are the caller's: start a new one).
    pub fn set_numerics(&self, numerics: Numerics) {
        self.numerics.set(numerics);
    }

    /// Split the routed experts over an expert-parallel group (`crate::ep`): from now on every call exchanges, per MoE
    /// layer, the selected (row, expert) pairs with the group, and this model computes only the experts
    /// `ep.placement` gives rank `ep.rank` (kept in the expert cache, [`Model::set_expert_cache`]). Every rank of the
    /// group makes the same sequence of calls: [`Model::forward`] where it brings token rows, [`Model::serve_experts`]
    /// where it only serves its experts.
    pub fn set_expert_parallel(&mut self, ep: ExpertParallel<'g>) -> Result<(), String> {
        let p = &ep.placement;
        if p.ranks() != ep.collective.world_size() || ep.rank >= p.ranks() {
            return Err(format!("expert parallelism: rank {} with a placement over {} ranks and a group of {}", ep.rank, p.ranks(), ep.collective.world_size()));
        }
        if p.layers() < self.layers || p.experts() != self.cfg.experts as usize {
            return Err(format!("expert parallelism: a placement of {} layers x {} experts for a model of {} x {}", p.layers(), p.experts(), self.layers, self.cfg.experts));
        }
        self.ep = Some(ep);
        Ok(())
    }

    /// The expert exchanges' counts since the last [`Model::reset_ep_stats`].
    pub fn ep_stats(&self) -> EpStats {
        *self.ep_stats.borrow()
    }

    pub fn reset_ep_stats(&self) {
        *self.ep_stats.borrow_mut() = EpStats::default();
    }

    /// Device bytes the head takes (uploaded as f32 by the first call that brings rows).
    pub fn head_bytes(&self) -> u64 {
        self.w.shape("head.weight").map_or(0, |s| s.iter().product::<u64>()) * 4
    }

    /// Keep layers' dense weights on the device between calls, up to `bytes` of them (first come, first kept; fp8
    /// tiles as stored, decoded on each use); 0 (the default) streams every layer on every call. Routed experts are
    /// [`Model::set_expert_cache`]'s.
    pub fn set_resident_budget(&self, bytes: u64) {
        self.budget.set(bytes);
        let mut r = self.resident.borrow_mut();
        let mut used = 0;
        r.retain(|_, lw| {
            used += lw.bytes;
            used <= bytes
        });
    }

    /// Bytes of layer weights currently kept on the device.
    pub fn resident_bytes(&self) -> u64 {
        self.resident.borrow().values().map(|l| l.bytes).sum()
    }

    /// Keep routed experts the router selected on the device between calls, as stored, up to `bytes` of them,
    /// evicting by `eviction` to make room; 0 (the default) reads every selected expert from storage on every call.
    pub fn set_expert_cache(&self, bytes: u64, eviction: ExpertEviction) {
        let mut c = self.experts.borrow_mut();
        c.budget = bytes;
        c.eviction = eviction;
        c.shrink();
    }

    /// Keep the stored bytes of routed experts read from storage in host memory too, up to `bytes` of them (the
    /// caller's host budget, from measured host memory), least recently used evicted; a device miss found there is a
    /// host-to-device copy instead of a storage read. 0 (the default) keeps none.
    pub fn set_expert_host_cache(&self, bytes: u64) {
        let mut h = self.host_experts.borrow_mut();
        h.budget = bytes;
        h.shrink();
    }

    /// Plan the coming calls' expert selections (`None`: no plan): the device cache then evicts by the plan
    /// ([`ExpertPlan`]: the entry whose next planned use is furthest, one no call wants first) instead of by its
    /// [`ExpertEviction`] alone. A training step plans its forward and recompute (`train::Trainer`).
    pub fn plan_experts(&self, plan: Option<ExpertPlan>) {
        self.experts.borrow_mut().plan = plan;
    }

    /// The routed-expert caches' counts since the last [`Model::reset_expert_cache_stats`], and what they hold now.
    pub fn expert_cache_stats(&self) -> ExpertCacheStats {
        let (c, h) = (self.experts.borrow(), self.host_experts.borrow());
        ExpertCacheStats { entries: c.map.len(), bytes: c.used, host_entries: h.len(), host_bytes: h.used, ..c.stats }
    }

    pub fn reset_expert_cache_stats(&self) {
        self.experts.borrow_mut().stats = ExpertCacheStats::default();
    }

    /// Device bytes every layer's dense weights take when kept ([`Model::set_resident_budget`]): fp8 tiles as stored,
    /// the rest as f32. A budget planner's figure; nothing is read.
    pub fn dense_resident_bytes(&self) -> u64 {
        let w = &self.w;
        (0..self.layers)
            .flat_map(|l| dense_names(w, l))
            .map(|n| if w.is_packed(&n) { w.stored_bytes(&n) } else { w.shape(&n).map_or(0, |s| s.iter().product::<u64>()) * 4 })
            .sum()
    }

    /// The Engram tables of the layers this model runs, with their stored bytes.
    fn engram_tables(&self) -> Vec<(String, u64)> {
        self.cfg
            .engram
            .iter()
            .filter(|e| (e.layer as usize) < self.layers)
            .map(|e| format!("layers.{}.engram.embed.weight", e.layer))
            .filter_map(|n| self.w.row_table_bytes(&n).map(|b| (n, b)))
            .collect()
    }

    /// Host bytes every Engram table of the layers this model runs takes when held ([`Model::hold_engram_tables`]). A
    /// budget planner's figure; nothing is read.
    pub fn engram_table_bytes(&self) -> u64 {
        self.engram_tables().iter().map(|t| t.1).sum()
    }

    /// Keep the Engram tables in host memory, whole tables in layer order as long as they fit `bytes` (the caller's host
    /// budget, from measured host memory), each read once from storage; a call's rows are then gathered there instead of
    /// read from storage. A table that does not fit keeps being read row by row as exact ranges. Returns the tables held
    /// and their bytes.
    pub fn hold_engram_tables(&self, bytes: u64) -> Result<(usize, u64), String> {
        let mut left = bytes.saturating_sub(self.w.held_bytes());
        for (name, size) in self.engram_tables() {
            if size <= left {
                self.w.hold_table(&name, self.threads)?;
                left -= size;
            }
        }
        let held = self.engram_tables().iter().filter(|(n, _)| self.w.holds_table(n)).count();
        Ok((held, self.w.held_bytes()))
    }

    /// Device bytes one routed expert takes as stored (an [`Model::set_expert_cache`] entry).
    pub fn expert_bytes(&self) -> u64 {
        ["w1", "w3", "w2"].iter().map(|p| self.w.stored_bytes(&format!("layers.0.ffn.experts.0.{p}.weight"))).sum()
    }

    /// Device bytes a sequence's cache of `capacity` positions takes ([`Model::cache`]: the window rings, the compressor
    /// carries, the compressed KV and index keys, all allocated with the cache). A budget planner's figure.
    pub fn cache_bytes(&self, capacity: usize) -> u64 {
        let c = &self.cfg;
        let (hd, ihd, win) = (c.head_dim as u64, c.index_head_dim as u64, c.window as u64);
        let capacity = capacity.clamp(1, self.max_pos) as u64;
        let mut words = self.layers as u64 * win * hd;
        for (l, &ratio) in c.compress_ratios[..self.layers].iter().enumerate() {
            let role = self.roles.layer(l);
            let ratio = u64::from(ratio);
            let own = role.kv == Producer::Own;
            let rows = capacity.checked_div(ratio).map_or(0, |v| v + 1);
            if own && ratio > 1 {
                words += 2 * ratio * hd;
            }
            if own {
                words += rows * hd;
            }
            if role.index_keys == Producer::Own {
                words += rows * ihd;
            }
        }
        words * 4
    }

    /// An empty sequence of at most `capacity` positions.
    pub fn cache(&self, capacity: usize) -> Cache {
        let g = self.g;
        let n = self.layers;
        let c = &self.cfg;
        let (hd, ihd, win) = (c.head_dim as usize, c.index_head_dim as usize, c.window as usize);
        let capacity = capacity.clamp(1, self.max_pos);
        let zeros = |words: usize| g.storage_init("cache", &vec![0f32; words.max(1)]);
        let mut cache = Cache {
            pos: 0,
            capacity,
            ring: (0..n).map(|_| zeros(win * hd)).collect(),
            carry: Vec::new(),
            ckv: Vec::new(),
            ikeys: Vec::new(),
            rows: vec![0; n],
            ngram: NgramHistory::new(),
        };
        for (l, &ratio) in c.compress_ratios[..n].iter().enumerate() {
            let role = self.roles.layer(l);
            let ratio = ratio as usize;
            let own = role.kv == Producer::Own;
            cache.carry.push((own && ratio > 1).then(|| (zeros(ratio * hd), zeros(ratio * hd))));
            let rows = capacity.checked_div(ratio).map_or(0, |v| v + 1);
            cache.ckv.push(own.then(|| zeros(rows * hd)));
            cache.ikeys.push((role.index_keys == Producer::Own).then(|| zeros(rows * ihd)));
        }
        cache
    }

    fn quant(&self) -> Option<FakeQuant> {
        (self.numerics.get() == Numerics::Quant).then_some(FakeQuant::DEEPSEEK_E4M3)
    }

    /// `bytes` on the device through handle `up`, as 32-bit words (the tail zero-padded).
    fn bytes_buf(up: &Gpu, bytes: &[u8]) -> DeviceBuffer {
        let buf = up.storage_uninit(bytes.len().div_ceil(4).max(1) as u64);
        if bytes.len().is_multiple_of(4) {
            up.write_bytes_at(&buf, 0, bytes);
        } else {
            let mut v = bytes.to_vec();
            v.resize(bytes.len().div_ceil(4) * 4, 0);
            up.write_bytes_at(&buf, 0, &v);
        }
        buf
    }

    /// A packed weight on the device as stored. Through the model's own handle: a missed expert's copy through a pinned
    /// staging ring on its own stream (`Gpu::upload_handle`) measured no faster on an A100 behind Lustre reads (the
    /// cached decode step came out slower, DS-38), so the pageable synchronous write stays.
    fn upload_packed(&self, pk: &Packed) -> DevPacked {
        let up = self.g;
        match pk {
            Packed::Fp8Tiles { n, k, block, payload, scales } => {
                DevPacked { fp4: false, n: *n, k: *k, block: *block, w: Self::bytes_buf(up, payload), sc: self.g.storage_init("scales", scales), bytes: payload.len() as u64 + scales.len() as u64 * 4, row0: 0, total: *n }
            }
            Packed::Mxfp4 { n, k, payload, scales } => DevPacked { fp4: true, n: *n, k: *k, block: 32, w: Self::bytes_buf(up, payload), sc: Self::bytes_buf(up, scales), bytes: (payload.len() + scales.len()) as u64, row0: 0, total: *n },
        }
    }

    /// The step decoding `p` into `dst` (`[n, k]` f32; `weight_decode`, bit-equal to the host codec).
    fn decode_step(&self, p: &DevPacked, dst: &DeviceBuffer) -> Step {
        let kernel = if p.fp4 { self.k.dec_fp4 } else { self.k.dec_fp8 };
        let params = [p.row0 as u32, p.n as u32, p.k as u32, p.block as u32, p.k.div_ceil(p.block) as u32, 0, 0, 0];
        self.g.step(kernel, &[&p.w, &p.sc, &self.unused, &self.unused, dst], &params, (p.n * p.k) as u32)
    }

    /// `p` decoded into a new f32 buffer, the decode recorded on `run`.
    fn decoded(&self, run: &mut Run, p: &DevPacked) -> DeviceBuffer {
        let dst = self.g.storage((p.n * p.k) as u64);
        run.push(self.decode_step(p, &dst));
        dst
    }

    /// Layer `l`'s dense weights on the device for this call: the kept copy, else `host` (read ahead) or read now,
    /// uploaded as stored (and kept when the budget has room).
    fn layer_weights(&self, l: usize, host: Option<HostLayer>) -> Result<LayerWeights, String> {
        let kept = self.resident.borrow().get(&l).cloned();
        let rl = match kept {
            Some(rl) => rl,
            None => {
                let host = match host {
                    Some(h) => h,
                    None => fetch_layer(&self.w, &self.cfg, l, self.threads)?,
                };
                let packed: HashMap<String, DevPacked> = host.packed.iter().map(|(n, p)| (n.clone(), self.upload_packed(p))).collect();
                let plain: HashMap<String, DeviceBuffer> = host.plain.iter().map(|(n, v)| (n.clone(), self.g.storage_init(n, v))).collect();
                let bytes = packed.values().map(|p| p.bytes).sum::<u64>() + host.plain.iter().map(|(_, v)| v.len() as u64 * 4).sum::<u64>();
                let rl = Rc::new(ResidentLayer { packed, plain, bytes });
                if self.resident_bytes() + rl.bytes <= self.budget.get() {
                    self.resident.borrow_mut().insert(l, rl.clone());
                }
                rl
            }
        };
        Ok(LayerWeights { rl, decoded: RefCell::new(HashMap::new()) })
    }

    /// Weight `name` of `lw` as an f32 `[n, k]` buffer: held so, or the stored weight decoded on `run` (once per call).
    fn dense(&self, run: &mut Run, lw: &LayerWeights, name: &str) -> DeviceBuffer {
        if let Some(b) = lw.rl.plain.get(name) {
            return b.clone();
        }
        if let Some(b) = lw.decoded.borrow().get(name) {
            return b.clone();
        }
        let p = lw.packed(name).unwrap_or_else(|| panic!("device weight {name} not uploaded"));
        let b = self.decoded(run, p);
        lw.decoded.borrow_mut().insert(name.to_string(), b.clone());
        b
    }

    /// The decode-regime product of stored weight `p`: `y[yoff..][m, count] = x[xr0..][m, k] @ W[first..first + count]^T`
    /// by the GEMV that reads the stored bytes ([`stored_gemv_step`]); `None` where it does not serve (many rows, a shape
    /// or device it does not take).
    #[allow(clippy::too_many_arguments)]
    fn stored_product(&self, p: &DevPacked, rows: (usize, usize), x: &DeviceBuffer, xr0: usize, m: usize, y: &DeviceBuffer, yoff: usize) -> Option<Step> {
        stored_gemv_step(self.g, &p.weight(), ((p.row0 + rows.0) as u32, rows.1 as u32), x, xr0 as u32, m as u32, y, yoff as u64)
    }

    /// `x [m, k] @ W^T` into a new `[m, n]` buffer for layer weight `name`: a stored weight by its decode-regime GEMV where
    /// that serves, else decoded to f32 ([`Model::dense`]); an f32 weight by the f32 GEMV where `model::block::gemv_tier`
    /// selects it for this device and row count, else `matmul`.
    ///
    /// `exact`: `x` is the e4m3 fake-quant's output (exact in bf16), so a stored weight's product past the GEMV may take
    /// the op façade ([`Model::route`]).
    #[allow(clippy::too_many_arguments)]
    fn linear(&self, run: &mut Run, lw: &LayerWeights, name: &str, x: &DeviceBuffer, m: usize, k: usize, n: usize, exact: bool) -> DeviceBuffer {
        let out = self.base_linear(run, lw, name, x, m, k, n, exact);
        if let Some(a) = self.adapter.borrow().as_ref() {
            for st in a.forward(name, x, &out, m as u32, k as u32, n as u32) {
                run.push(st);
            }
        }
        out
    }

    /// [`Model::linear`] without the adapter ([`Model::set_adapter`]): the frozen base's product.
    #[allow(clippy::too_many_arguments)]
    fn base_linear(&self, run: &mut Run, lw: &LayerWeights, name: &str, x: &DeviceBuffer, m: usize, k: usize, n: usize, exact: bool) -> DeviceBuffer {
        let out = self.g.storage((m * n) as u64);
        if let Some(p) = lw.packed(name) {
            match self.route(p, m, exact) {
                Route::Gemv => {
                    run.push(self.stored_product(p, (0, n), x, 0, m, &out, 0).expect("the GEMV's crossover implies it serves"));
                    return out;
                }
                Route::Ops => {
                    let act = self.ops().expect("Route::Ops").act_f32(x, 0, m as u32, k as u32);
                    for st in self.ops_product(p, (0, n), &act, &out, 0) {
                        run.push(st);
                    }
                    return out;
                }
                Route::F32 => {}
            }
        }
        let w = self.dense(run, lw, name);
        run.push(self.f32_product(&w, x, m, k, n, &out));
        out
    }

    /// `out [m, n] = x [m, k] @ w^T` for an f32 weight: the f32 GEMV where `model::block::gemv_tier` selects it, else
    /// `matmul`.
    fn f32_product(&self, w: &DeviceBuffer, x: &DeviceBuffer, m: usize, k: usize, n: usize, out: &DeviceBuffer) -> Step {
        let (kid, grid) = match model::block::gemv_tier(self.g, m as u32, n as u32) {
            Some(grid) => (self.k.gemv, grid),
            None => (self.k.matmul, gpu_core::Dispatch::Threads((m * n) as u32)),
        };
        self.g.dispatch(kid, &[x, w, out], &[m as u32, k as u32, n as u32], grid)
    }

    /// The op façade on a share of the model's device, built on first use; it declines the vendor library where the
    /// model's own handle does (`Gpu::set_declines_library`).
    fn ops(&self) -> Option<&Ops> {
        self.ops
            .get_or_init(|| {
                let h = self.g.share();
                h.set_declines_library(self.g.declines_library());
                Ops::new(h).ok()
            })
            .as_ref()
    }

    /// How the product of stored weight `p` over `m` rows runs: the stored GEMV up to the measured crossover
    /// ([`Model::gemv_serves`]); past it, the op façade when the activations are exact in bf16 (`exact`: the e4m3
    /// fake-quant's output under [`Numerics::Quant`]), else the f32 decode.
    fn route(&self, p: &DevPacked, m: usize, exact: bool) -> Route {
        let ops = exact && self.quant().is_some() && self.ops().is_some();
        if self.gemv_serves(p, m, ops) {
            Route::Gemv
        } else if ops {
            Route::Ops
        } else {
            Route::F32
        }
    }

    /// Whether the stored GEMV takes the product of `p` over `m` rows: it serves them and, timed on this device against
    /// the product the call would take instead (`ops`: [`Route::Ops`], else [`Route::F32`]), it is at least as fast at
    /// every row count up to `m`. Each class (tier, shape, alternative) is measured once, one row count at a time as
    /// calls first ask for it, and remembered.
    fn gemv_serves(&self, p: &DevPacked, m: usize, ops: bool) -> bool {
        let key = (p.fp4, p.n, p.k, p.block, ops);
        let mut c = self.crossover.borrow().get(&key).copied().unwrap_or_default();
        while !c.lost && c.tested < m.min(GEMV_MAX_ROWS as usize) {
            let rows = c.tested + 1;
            match self.time_crossover(p, rows, ops) {
                Some((gemv, other)) if gemv * GEMV_TIE <= other => c.best = rows,
                _ => c.lost = true,
            }
            c.tested = rows;
            self.crossover.borrow_mut().insert(key, c);
        }
        m >= 1 && m <= c.best
    }

    /// The stored GEMV's and the alternative's times for `p` over `rows` zero rows (median of a few submissions each,
    /// after a warm one, host-timed: launches included, as the forward pays them). `None` where the GEMV does not serve.
    fn time_crossover(&self, p: &DevPacked, rows: usize, ops: bool) -> Option<(f64, f64)> {
        let g = self.g;
        let x = g.storage((rows * p.k) as u64);
        let y = g.storage((rows * p.n) as u64);
        let gemv = vec![self.stored_product(p, (0, p.n), &x, 0, rows, &y, 0)?];
        let other = if ops {
            let ops = self.ops()?;
            self.ops_product(p, (0, p.n), &ops.act_f32(&x, 0, rows as u32, p.k as u32), &y, 0)
        } else {
            let dst = g.storage((p.n * p.k) as u64);
            vec![self.decode_step(p, &dst), self.f32_product(&dst, &x, rows, p.k, p.n, &y)]
        };
        let time = |steps: &[Step]| {
            g.submit(&[], steps);
            g.poll_wait();
            let mut t: Vec<f64> = (0..5)
                .map(|_| {
                    let t0 = Instant::now();
                    g.submit(&[], steps);
                    g.poll_wait();
                    t0.elapsed().as_secs_f64()
                })
                .collect();
            t.sort_by(f64::total_cmp);
            t[t.len() / 2]
        };
        Some((time(&gemv), time(&other)))
    }

    /// `y[yoff..][m, count] = act @ W[first..first + count]^T` of stored weight `p` through the op façade, bf16
    /// activations ([`Route::Ops`]).
    fn ops_product(&self, p: &DevPacked, cols: (usize, usize), act: &Act, y: &DeviceBuffer, yoff: usize) -> Vec<Step> {
        let ops = self.ops().expect("Route::Ops is taken only where the op façade exists");
        let mut steps = Vec::new();
        let window = ((p.row0 + cols.0) as u32, cols.1 as u32);
        // The op façade binds its output at `yoff`, which a device takes only on a 256-byte boundary; a product packed at
        // another word (a group of the grouped output projection, an expert's rows of the sorted output) lands in a
        // scratch of its own and is copied there.
        if (yoff as u64 * 4).is_multiple_of(gpu_core::STORAGE_BINDING_OFFSET_ALIGN_BYTES) {
            model::ops::fp8_bf16_activations(|| ops.matmul_rows(&mut steps, &p.weight(), window, act, y, yoff as u64));
            return steps;
        }
        let (m, n) = (act.rows(), cols.1 as u32);
        let tmp = self.g.storage(u64::from(m) * u64::from(n));
        model::ops::fp8_bf16_activations(|| ops.matmul_rows(&mut steps, &p.weight(), window, act, &tmp, 0));
        steps.push(self.g.step(self.k.copy_cols, &[&tmp, y], &[m, n, n, 0, n, yoff as u32], m * n));
        steps
    }

    /// The Engram table rows call `hash` needs, one list per Engram layer.
    fn engram_ids(&self, ei: usize, hash: &[i64], s: usize) -> Vec<i64> {
        let layout = self.layout.as_ref().expect("an Engram layer implies a hash layout");
        let (cols, layers) = (layout.columns(), layout.layers.len());
        (0..s).flat_map(|r| hash[(r * layers + ei) * cols..(r * layers + ei + 1) * cols].to_vec()).collect()
    }

    /// The RoPE tables for positions `0 .. capacity` (at least), built or grown on first need.
    fn ropes(&self, capacity: usize) -> Rc<Vec<DeviceRope>> {
        let mut r = self.rope.borrow_mut();
        if r.0 < capacity {
            *r = (capacity, Rc::new(self.invs.iter().map(|inv| DeviceRope::upload(self.g, &inv_freq_table(inv, capacity))).collect()));
        }
        r.1.clone()
    }

    /// Run `tokens` (the whole prompt at position 0, or one token after it) and return the last position's logits.
    /// Text only: no image spans (`token_types` all text). With a `tap`, every stage's output is read and handed to it
    /// (named as the reference's goldens); without one only the routing gates and the logits are read. A batch of one
    /// sequence ([`Model::forward_batch`]).
    pub fn forward(&self, cache: &mut Cache, tokens: &[u32], tap: Option<Tap>) -> Result<Vec<f32>, String> {
        let mut out = self.forward_batch(&mut [BatchSeq { cache, tokens }], tap)?;
        Ok(out.pop().expect("one sequence, one row of logits"))
    }

    /// Run many sequences in one call, each with its own cache at its own position: a prompt at position 0 or one
    /// token after it, in any mix (ragged positions). Every row-wise stage (mHC, norms, every product, the router,
    /// the routed and shared experts, Engram) runs once over the rows of all of them, so a stored weight is read once
    /// per call however many sequences it carries; what depends on a sequence's history (its window ring, its
    /// compressor carry, its indexer over its own compressed keys) runs per sequence, and the sparse attention runs
    /// once over a KV set that lays the sequences' window and compressed rows side by side. Returns each sequence's
    /// last-position logits, in order. Taps are a one-sequence (parity) feature: a tap with several sequences is
    /// refused.
    pub fn forward_batch(&self, seqs: &mut [BatchSeq], tap: Option<Tap>) -> Result<Vec<Vec<f32>>, String> {
        if seqs.is_empty() {
            return Err("forward: no sequences".into());
        }
        if tap.is_some() && seqs.len() > 1 {
            return Err(format!("forward: stage taps are read for one sequence, not {}", seqs.len()));
        }
        let mut lanes = Vec::with_capacity(seqs.len());
        let mut s = 0;
        for (i, q) in seqs.iter().enumerate() {
            let (n, start) = (q.tokens.len(), q.cache.pos);
            if n == 0 || (start > 0 && n != 1) {
                return Err(format!("forward: sequence {i}: {n} tokens at position {start}; the reference runs one prefill chunk from 0, then one token per step"));
            }
            if start + n > q.cache.capacity {
                return Err(format!("forward: sequence {i}: position {} is past the cache's {} positions", start + n, q.cache.capacity));
            }
            if let Some(&t) = q.tokens.iter().find(|&&t| t >= self.cfg.vocab || t == self.image_token) {
                return Err(format!("forward: token {t} is out of range or an image token (no vision input in the text forward)"));
            }
            lanes.push(Lane { r0: s, s: n, start });
            s += n;
        }
        let ropes = self.ropes(seqs.iter().map(|q| q.cache.capacity).max().expect("not empty"));
        let g = self.g;
        if let Some(ep) = &self.ep {
            self.ep_header(ep, s)?;
        }
        // a call allocates and drops the same scratch sizes layer after layer: hold freed blocks for reuse, since a
        // driver free waits for the device and would keep the host from running ahead of it
        g.hold_freed_blocks(true);
        let mut run = Run { g, k: &self.k, steps: Vec::new(), tap, keep: None };
        let (d, hc) = (self.cfg.dim as usize, self.cfg.hc as usize);
        let mix = self.hc.mix() as usize;
        let embed = self.w.get("embed.weight")?;
        let tokens: Vec<u32> = seqs.iter().flat_map(|q| q.tokens.iter().copied()).collect();
        let h: Vec<f32> = tokens.iter().flat_map(|&t| embed[t as usize * d..(t as usize + 1) * d].iter().copied()).collect();
        run.host("embed.out", &h);
        let hash = match &self.layout {
            Some(layout) => {
                let mut ids = Vec::new();
                for q in seqs.iter_mut() {
                    let cids: Vec<Option<i64>> = q.tokens.iter().map(|&t| Some(i64::from(self.token_class[t as usize]))).collect();
                    ids.extend(q.cache.ngram.hash(layout, &cids));
                }
                run.host("engram_hash.out", &ids.iter().map(|&v| v as f32).collect::<Vec<_>>());
                tap_split(&mut run, "engram_hash.out", &ids);
                ids
            }
            None => Vec::new(),
        };
        let x0: Vec<f32> = h.chunks(d).flat_map(|r| std::iter::repeat_n(r, hc).flatten().copied()).collect();
        let mut x = run.upload("x", &x0);
        let mut pre = Pre::Plain(run.upload("pre", &mhc::host::identity_pre(&self.hc, s)));
        let pos: Vec<u32> = lanes.iter().flat_map(|ln| (ln.start..ln.start + ln.s).map(|v| v as u32)).collect();
        let pos_buf = run.positions(&pos);
        let mut caches: Vec<&mut Cache> = seqs.iter_mut().map(|q| &mut *q.cache).collect();
        let mut shared_topk: SharedState<LaneLists> = SharedState::default();
        let mut shared_cand: SharedState<Vec<Option<DeviceBuffer>>> = SharedState::default();
        let (w, cfg, threads) = (&self.w, &self.cfg, self.threads);
        let kept = |l: usize| self.resident.borrow().contains_key(&l);
        std::thread::scope(|sc| -> Result<(), String> {
            // the Engram rows depend on the token ids alone: read them all now, beside the first layers
            let lookups: Vec<(String, Vec<i64>)> = self.cfg.engram.iter().enumerate().filter(|(_, e)| (e.layer as usize) < self.layers).map(|(ei, e)| (format!("layers.{}.engram.embed.weight", e.layer), self.engram_ids(ei, &hash, s))).collect();
            let mut engram_rows = Some(sc.spawn(move || lookups.iter().map(|(name, ids)| w.rows(name, ids)).collect::<Vec<_>>()));
            let mut rows: Vec<Result<Vec<f32>, String>> = Vec::new();
            // the next streamed layer's dense weights are read while this one runs
            let mut ahead = (!kept(0)).then(|| sc.spawn(move || fetch_layer(w, cfg, 0, threads)));
            for l in 0..self.layers {
                let _layer = markers::range(c"ds41.layer");
                let host = ahead.take().map(|h| h.join().expect("prefetch thread")).transpose()?;
                if l + 1 < self.layers && !kept(l + 1) {
                    ahead = Some(sc.spawn(move || fetch_layer(w, cfg, l + 1, threads)));
                }
                let lw = {
                    let _w = markers::range(c"ds41.weights");
                    self.layer_weights(l, host)?
                };
                let p = |what: &str| format!("layers.{l}.{what}");
                if let Some(ei) = self.cfg.engram.iter().position(|e| e.layer as usize == l) {
                    if let Some(h) = engram_rows.take() {
                        rows = h.join().expect("engram row thread");
                    }
                    let e = std::mem::replace(&mut rows[ei], Err(format!("engram layer {l}: rows already used")));
                    x = self.engram(&mut run, &lw, l, ei, &x, &hash, s, e.map_err(|e| format!("engram layer {l}: {e}"))?)?;
                }
                run.tap(&p("in.x"), &x, s * hc * d);
                tap_pre(&mut run, &p("in.pre_mix"), &pre, s, hc, mix);
                // attention sublayer
                let amaps = self.mixer(&mut run, &lw, l, "attn", &x, s);
                let u = g.storage((s * d) as u64);
                run.push(mhc::pre_step(g, &self.k.mhc, &self.hc, s as u32, &x, pre.gains(&self.hc), &u));
                run.tap(&p("hc_pre_attn"), &u, s * d);
                let a = run.rms(&u, lw.w(&p("attn_norm.weight")), s, d, self.eps);
                run.tap(&p("attn_norm.out"), &a, s * d);
                let fo = {
                    let _a = markers::range(c"ds41.attention");
                    let mut at = Attn { caches: &mut caches, lanes: &lanes, s, pos: &pos_buf, ropes: ropes.as_slice(), topk: &mut shared_topk, cand: &mut shared_cand, lists: None };
                    self.attention(&mut run, &lw, l, &mut at, &a)?
                };
                let y = g.storage((s * hc * d) as u64);
                run.push(mhc::post_step(g, &self.k.mhc, &self.hc, s as u32, &fo, &x, &amaps, &y));
                run.tap(&p("hc_post_attn"), &y, s * hc * d);
                // FFN sublayer: its collapse reads the attention mixer's gains (the lag)
                let fmaps = self.mixer(&mut run, &lw, l, "ffn", &y, s);
                let u = g.storage((s * d) as u64);
                run.push(mhc::pre_step(g, &self.k.mhc, &self.hc, s as u32, &y, PreGains::maps(&self.hc, &amaps), &u));
                run.tap(&p("hc_pre_ffn"), &u, s * d);
                let a = run.rms(&u, lw.w(&p("ffn_norm.weight")), s, d, self.eps);
                run.tap(&p("ffn_norm.out"), &a, s * d);
                let fo = self.moe(&mut run, &lw, l, &a, s)?;
                let xo = g.storage((s * hc * d) as u64);
                run.push(mhc::post_step(g, &self.k.mhc, &self.hc, s as u32, &fo, &y, &fmaps, &xo));
                x = xo;
                pre = Pre::Maps(fmaps);
                run.tap(&p("out.x"), &x, s * hc * d);
                tap_pre(&mut run, &p("out.pre_mix"), &pre, s, hc, mix);
                run.flush();
            }
            Ok(())
        })?;
        let _head = markers::range(c"ds41.head");
        let z = g.storage((s * d) as u64);
        run.push(mhc::pre_step(g, &self.k.mhc, &self.hc, s as u32, &x, pre.gains(&self.hc), &z));
        run.tap(&format!("layers.{}.final_hc_pre", self.layers - 1), &z, s * d);
        let zn = run.rms(&z, &self.norm, s, d, self.eps);
        run.tap("norm.out", &zn, s * d);
        run.tap("head.in", &zn, s * d);
        // each sequence's last row
        let b = lanes.len();
        let last = g.storage((b * d) as u64);
        for (i, ln) in lanes.iter().enumerate() {
            run.copy_rows(&zn, ln.r0 + ln.s - 1, &last, i, 1, d);
        }
        let vocab = self.cfg.vocab as usize;
        let lb = g.storage((b * vocab) as u64);
        run.push(self.f32_product(self.head_weight()?, &last, b, d, vocab, &lb));
        let logits = run.read_at(&lb, 0, b * vocab);
        run.host("logits", &logits[..vocab]);
        if let Some(ep) = &self.ep {
            self.ep_settle(ep)?;
        }
        drop(caches);
        for q in seqs.iter_mut() {
            q.cache.pos += q.tokens.len();
        }
        Ok(logits.chunks(vocab).map(<[f32]>::to_vec).collect())
    }

    /// The head on the device, uploaded on first use.
    fn head_weight(&self) -> Result<&DeviceBuffer, String> {
        if self.head.get().is_none() {
            let b = self.g.storage_init("head.weight", &self.w.take("head.weight")?);
            let _ = self.head.set(b);
        }
        Ok(self.head.get().expect("set above"))
    }

    /// Take part in the expert-parallel group's calls without bringing token rows: per call, run this rank's experts
    /// over the rows the other ranks send it, layer by layer, until a call in which no rank brings rows (every rank
    /// then returns from here; a rank that has finished its own calls joins in this way). Returns the calls served.
    /// The numerics follow the ranks that bring rows.
    pub fn serve_experts(&self) -> Result<u64, String> {
        let ep = self.ep.as_ref().ok_or("serve_experts: no expert-parallel group set")?;
        let g = self.g;
        g.hold_freed_blocks(true);
        let mut served = 0;
        while self.ep_header(ep, 0)? > 0 {
            let _call = markers::range(c"ds41.call");
            let mut run = Run { g, k: &self.k, steps: Vec::new(), tap: None, keep: None };
            for l in 0..self.layers {
                let _layer = markers::range(c"ds41.layer");
                self.routed_ep(&mut run, ep, l, None)?;
            }
            run.flush();
            self.ep_settle(ep)?;
            served += 1;
        }
        Ok(served)
    }

    /// The call header every rank of the group exchanges first: the rows each brings, and how many of those that
    /// bring rows run each numerics (they must agree; a serving rank adopts theirs). Returns the rows of the call.
    fn ep_header(&self, ep: &ExpertParallel, rows: usize) -> Result<usize, String> {
        let n = ep.placement.ranks();
        let mut v = vec![0f32; n + 2];
        if rows > 0 {
            v[ep.rank] = rows as f32;
            v[n] = 1.0;
            v[n + 1] = f32::from(u8::from(self.numerics.get() == Numerics::Quant));
        }
        let _h = markers::range(c"ds41.ep.header");
        let t0 = Instant::now();
        let got = pollster::block_on(ep.collective.all_reduce(ep.rank, Payload::f32(v))).map_err(|e| format!("expert parallelism: the call header: {e}"))?;
        self.ep_stats.borrow_mut().exchange += t0.elapsed();
        if got.data.len() != n + 2 {
            return Err(format!("expert parallelism: a call header of {} values from a group of {n}", got.data.len()));
        }
        let total = got.data[..n].iter().sum::<f32>() as usize;
        let (drivers, quant) = (got.data[n], got.data[n + 1]);
        if quant > 0.0 && quant < drivers {
            return Err("expert parallelism: the ranks bringing rows run different numerics".into());
        }
        if rows == 0 && drivers > 0.0 {
            self.numerics.set(if quant > 0.0 { Numerics::Quant } else { Numerics::Fp32 });
        }
        if total > 0 {
            self.ep_stats.borrow_mut().calls += 1;
        }
        Ok(total)
    }

    /// Wait for this rank's enqueued exchanges (a lost peer is an error here).
    fn ep_settle(&self, ep: &ExpertParallel) -> Result<(), String> {
        let _s = markers::range(c"ds41.ep.settle");
        let t0 = Instant::now();
        pollster::block_on(ep.collective.settle_device(ep.rank, self.g)).map_err(|e| format!("expert parallelism: {e}"))?;
        self.ep_stats.borrow_mut().exchange += t0.elapsed();
        Ok(())
    }

    /// One hyper-connection mixer: the packed `maps [s, mix]`, tapped as `hc_<which>.{hc_mixes,pre,post,comb}`.
    fn mixer(&self, run: &mut Run, lw: &LayerWeights, l: usize, which: &str, x: &DeviceBuffer, s: usize) -> DeviceBuffer {
        let g = self.g;
        let w = |part: &str| lw.w(&format!("layers.{l}.hc_{which}_{part}"));
        let (hc, mix) = (self.cfg.hc as usize, self.hc.mix() as usize);
        let (mixes, rs, maps) = (g.storage((s * mix) as u64), g.storage(s as u64), g.storage((s * mix) as u64));
        let mw = MixerWeights { fn_: w("fn"), base: w("base"), scale: w("scale") };
        for st in mhc::mixer_steps(g, &self.k.mhc, &self.hc, s as u32, x, &mw, &mixes, &rs, &maps) {
            run.push(st);
        }
        run.tap(&format!("layers.{l}.hc_{which}.hc_mixes"), &mixes, s * mix);
        if let Some(keep) = run.keep.as_mut() {
            keep.insert(format!("layers.{l}.hc_{which}.rs"), (rs.clone(), s));
            keep.insert(format!("layers.{l}.hc_{which}.maps"), (maps.clone(), s * mix));
        }
        for (part, lo, hi) in [("pre", 0, hc), ("post", hc, 2 * hc), ("comb", 2 * hc, mix)] {
            run.tap_with(&format!("layers.{l}.hc_{which}.{part}"), &maps, 0, s * mix, |v| (0..s).flat_map(|r| v[r * mix + lo..r * mix + hi].to_vec()).collect());
        }
        maps
    }

    /// Engram memory `ei` writing into the stream before block `l`.
    #[allow(clippy::too_many_arguments)]
    /// `e` are the table rows of the call's hash ids ([`Model::engram_ids`]), read ahead.
    fn engram(&self, run: &mut Run, lw: &LayerWeights, l: usize, ei: usize, x: &DeviceBuffer, hash: &[i64], s: usize, e: Vec<f32>) -> Result<DeviceBuffer, String> {
        let layout = self.layout.as_ref().expect("an Engram layer implies a hash layout");
        let (d, hc, hd) = (self.cfg.dim as usize, self.cfg.hc as usize, self.cfg.engram_head_dim as usize);
        let cols = layout.columns();
        let p = |what: &str| format!("layers.{l}.engram.{what}");
        run.tap(&p("in.x"), x, s * hc * d);
        let ids = self.engram_ids(ei, hash, s);
        run.host(&p("hash_ids"), &ids.iter().map(|&v| v as f32).collect::<Vec<_>>());
        tap_split(run, &p("hash_ids"), &ids);
        if e.len() != ids.len() * hd {
            return Err(format!("engram layer {l}: table rows are not {hd} wide"));
        }
        run.host(&p("embed.out"), &e);
        let eb = run.upload("engram rows", &e);
        let eq = run.maybe_fq(&eb, s, cols * hd, self.quant())?;
        let kv = self.linear(run, lw, &p("wkv.weight"), &eq, s, cols * hd, (hc + 1) * d, self.quant().is_some());
        run.tap(&p("wkv.out"), &kv, s * (hc + 1) * d);
        let g = self.g;
        let shape = EngramGateShape::new(s as u32, hc as u32, d as u32, self.eps, 1e-6);
        let mb = run.upload("mask", &vec![1.0f32; s]);
        let (y, stat) = (g.storage((s * hc * d) as u64), g.storage((s * hc * 2) as u64));
        run.push(engram_gate_fwd(g, &self.k.engram, &shape, x, &kv, lw.w(&p("gate_w")), &mb, &y, &stat));
        run.tap(&p("out"), &y, s * hc * d);
        Ok(y)
    }

    /// The attention sublayer over every lane of the call: the projections, RoPE, the output projection and the sparse
    /// attention itself run once over all rows; the window rings, the compressor and the indexer per lane.
    fn attention(&self, run: &mut Run, lw: &LayerWeights, l: usize, at: &mut Attn, a: &DeviceBuffer) -> Result<DeviceBuffer, String> {
        let g = self.g;
        let c = &self.cfg;
        let s = at.s;
        let b = at.lanes.len();
        let (d, heads, hd, rd) = (c.dim as usize, c.heads, c.head_dim as usize, c.rope_dim);
        let (qr_dim, win) = (c.q_lora as usize, c.window as usize);
        let p = |what: &str| format!("layers.{l}.attn.{what}");
        let ri = self.rope_of[l];
        let (qw, kw) = (PairWindow::tail(heads, hd as u32, rd), PairWindow::tail(1, hd as u32, rd));
        let nq = heads as usize * hd;
        // low-rank q
        let aq = run.maybe_fq(a, s, d, self.quant())?;
        let qa = self.linear(run, lw, &p("wq_a.weight"), &aq, s, d, qr_dim, self.quant().is_some());
        run.tap(&p("wq_a.out"), &qa, s * qr_dim);
        let qr = run.rms(&qa, lw.w(&p("q_norm.weight")), s, qr_dim, self.eps);
        run.tap(&p("q_norm.out"), &qr, s * qr_dim);
        let qrq = run.maybe_fq(&qr, s, qr_dim, self.quant())?;
        let q = self.linear(run, lw, &p("wq_b.weight"), &qrq, s, qr_dim, nq, self.quant().is_some());
        run.tap(&p("wq_b.out"), &q, s * nq);
        run.push(rope_pairs_at_step(g, self.k.rope, &q, at.pos, &at.ropes[ri], s as u32, qw, false));
        // window KV: this layer's own
        let kv0 = self.linear(run, lw, &p("wkv.weight"), &aq, s, d, hd, self.quant().is_some());
        run.tap(&p("wkv.out"), &kv0, s * hd);
        let kv = run.rms(&kv0, lw.w(&p("kv_norm.weight")), s, hd, self.eps);
        run.tap(&p("kv_norm.out"), &kv, s * hd);
        run.push(rope_pairs_at_step(g, self.k.rope, &kv, at.pos, &at.ropes[ri], s as u32, kw, false));
        run.tap(&p("fq8_3d.in"), &kv, s * hd);
        let kv = run.maybe_fq(&kv, s, hd, self.quant())?;
        // each lane's ring: the last `win` rows of its call, at slot `position % win`
        for (ln, cache) in at.lanes.iter().zip(at.caches.iter()) {
            let mut i = ln.s.saturating_sub(win);
            while i < ln.s {
                let slot = (ln.start + i) % win;
                let n = (ln.s - i).min(win - slot);
                run.copy_rows(&kv, ln.r0 + i, &cache.ring[l], slot, n, hd);
                i += n;
            }
        }
        let role = *self.roles.layer(l);
        // the call's KV set: per lane its window rows (its own rows in a prefill, its ring in a decode step), then its
        // visible latents; `base[i]` is where lane `i`'s part starts
        let visible: Vec<usize> = at.lanes.iter().map(|ln| if role.ratio > 0 { compressed_len((ln.start + ln.s) as u32, role.ratio) as usize } else { 0 }).collect();
        let mut base = Vec::with_capacity(b);
        let mut kv_rows = 0;
        for (ln, v) in at.lanes.iter().zip(&visible) {
            base.push(kv_rows);
            kv_rows += ln.wrows(win) + v;
        }
        let (mut lists, mut cws): (Vec<Option<DeviceBuffer>>, Vec<usize>) = (vec![None; b], vec![0; b]);
        let mut kv_src: Vec<Option<DeviceBuffer>> = vec![None; b];
        if role.ratio > 0 {
            let ish = IndexerShape { heads: c.index_heads, head_dim: c.index_head_dim, rope_dim: rd, topk: c.index_topk, ratio: role.ratio };
            if role.kv == Producer::Own {
                self.compress(run, lw, l, at, a, &ish)?;
            }
            let src = role.kv.layer(l).expect("a compressed layer has a KV source");
            for (slot, cache) in kv_src.iter_mut().zip(at.caches.iter()) {
                *slot = Some(cache.ckv[src].clone().ok_or_else(|| format!("layer {l}: KV source {src} holds no compressed KV"))?);
            }
            run.tap(&p("compress_kv"), kv_src[0].as_ref().expect("set above"), visible[0] * hd);
            if role.topk == Producer::Own {
                let li = match at.lists.and_then(|m| m.get(&l)) {
                    Some(li) => li.clone(),
                    None => self.indexer(run, lw, l, at, a, &qr, &ish, &role.candidates, &base)?,
                };
                at.topk.publish(&self.roles, l, Slot::TopK, li)?;
            }
            let (lb, lw_, lbase) = at.topk.read(&self.roles, l, Slot::TopK)?.clone();
            if lbase != base {
                return Err(format!("layer {l}: reads an index list laid out for another KV set ({lbase:?}, this layer {base:?})"));
            }
            match &lb[0] {
                Some(buf) => run.tap_i32(&p("compress_idx"), buf, at.lanes[0].s * lw_[0]),
                None => run.host(&p("compress_idx"), &[]),
            }
            (lists, cws) = (lb, lw_);
        }
        let kv_set = g.storage((kv_rows * hd).max(1) as u64);
        let mut widx = Vec::with_capacity(b);
        for (i, (ln, cache)) in at.lanes.iter().zip(at.caches.iter()).enumerate() {
            if ln.start == 0 {
                run.copy_rows(&kv, ln.r0, &kv_set, base[i], ln.s, hd);
            } else {
                run.copy_rows(&cache.ring[l], 0, &kv_set, base[i], win, hd);
            }
            widx.push(window_indices(win as u32, ln.s as u32, ln.start as u32));
        }
        run.tap(&p("window_kv"), &kv_set, at.lanes[0].wrows(win) * hd);
        run.host(&p("window_idx"), &widx[0].iter().map(|&v| v as f32).collect::<Vec<_>>());
        for (i, ln) in at.lanes.iter().enumerate() {
            if let Some(ckv) = &kv_src[i] {
                run.copy_rows(ckv, 0, &kv_set, base[i] + ln.wrows(win), visible[i], hd);
            }
        }
        // the index list: per row its lane's window slots, then its lane's compressed list, both as rows of the KV set,
        // `-1` past them
        let ww: Vec<usize> = at.lanes.iter().zip(&widx).map(|(ln, w)| w.len() / ln.s).collect();
        let width = (0..b).map(|i| ww[i] + cws[i]).max().unwrap_or(0).max(1);
        let mut host_idx = vec![-1i32; s * width];
        for (i, ln) in at.lanes.iter().enumerate() {
            for r in 0..ln.s {
                let row = &mut host_idx[(ln.r0 + r) * width..(ln.r0 + r) * width + ww[i]];
                for (dst, &v) in row.iter_mut().zip(&widx[i][r * ww[i]..(r + 1) * ww[i]]) {
                    *dst = if v < 0 { v } else { v + base[i] as i32 };
                }
            }
        }
        let idx = run.upload("idx", &i32_words(&host_idx));
        for (i, ln) in at.lanes.iter().enumerate() {
            if let Some(lb) = &lists[i] {
                let cw = cws[i];
                let p6 = [ln.s as u32, cw as u32, cw as u32, 0, width as u32, (ln.r0 * width + ww[i]) as u32];
                run.push(g.step(self.k.copy_cols, &[lb, &idx], &p6, (ln.s * cw) as u32));
            }
        }
        run.tap(&p("sparse_attn.q"), &q, s * nq);
        run.tap(&p("sparse_attn.kv"), &kv_set, kv_rows * hd);
        run.tap_i32(&p("sparse_attn.idx"), &idx, s * width);
        let shape = SparseShape { rows: s as u32, heads, head_dim: hd as u32, topk: width as u32, kv_rows: kv_rows as u32 };
        let o = g.storage((s * nq) as u64);
        run.push(sparse_attn_sink_step(g, self.k.attn, &q, &kv_set, lw.w(&p("attn_sink")), &idx, &o, shape, (hd as f32).powf(-0.5), AttnNumerics::Exact)?);
        run.tap(&p("sparse_attn.out"), &o, s * nq);
        run.push(rope_pairs_at_step(g, self.k.rope, &o, at.pos, &at.ropes[ri], s as u32, qw, true));
        run.tap(&p("fq8_4d.in"), &o, s * nq);
        let out = self.oproj(run, lw, l, &o, s)?;
        run.tap(&p("out"), &out, s * d);
        Ok(out)
    }

    /// The grouped low-rank output projection of `o [s, heads * head_dim]` into a new `[s, dim]` buffer.
    fn oproj(&self, run: &mut Run, lw: &LayerWeights, l: usize, o: &DeviceBuffer, s: usize) -> Result<DeviceBuffer, String> {
        let g = self.g;
        let c = &self.cfg;
        let (d, heads, hd) = (c.dim as usize, c.heads, c.head_dim as usize);
        let nq = heads as usize * hd;
        let p = |what: &str| format!("layers.{l}.attn.{what}");
        let oshape = OprojShape { groups: c.o_groups, group_in: heads * hd as u32 / c.o_groups, rank: c.o_lora, out_dim: c.dim };
        let width_r = (c.o_groups * c.o_lora) as usize;
        let (oq, r, rq) = (g.storage((s * nq) as u64), g.storage((s * width_r) as u64), g.storage((s * width_r) as u64));
        let out = g.storage((s * d) as u64);
        let scratch = OprojScratch { oq: &oq, r: &r, rq: &rq };
        let (wo_a, wo_b) = (p("wo_a.weight"), p("wo_b.weight"));
        let (groups, rank) = (c.o_groups as usize, c.o_lora as usize);
        // the stored weights read as stored where their products allow it, each by the route its rows take (`wo_a` once per
        // group over all rows: its GEMV, or past the crossover over the fake-quant's e4m3 rows the op façade; `wo_b` alike);
        // else both decoded to f32 for the shared op's own products
        let exact = self.quant().is_some();
        let gi = (heads * hd as u32 / c.o_groups) as usize;
        let stored = match (lw.packed(&wo_a), lw.packed(&wo_b)) {
            (Some(wa), Some(wb)) => match (self.route(wa, s, exact), self.route(wb, s, exact)) {
                (Route::F32, _) | (_, Route::F32) => None,
                (ra, rb) => Some((wa, wb, ra, rb)),
            },
            _ => None,
        };
        let steps = match stored {
            Some((wa, wb, ra, rb)) => {
                let mut a_product = |a: &DeviceBuffer, rows: u32, r: &DeviceBuffer| -> Vec<Step> {
                    let m = rows as usize;
                    (0..groups)
                        .flat_map(|grp| match ra {
                            Route::Gemv => vec![self.stored_product(wa, (grp * rank, rank), a, grp * m, m, r, grp * m * rank).expect("wo_a's GEMV serves these rows")],
                            _ => self.ops_product(wa, (grp * rank, rank), &self.ops().expect("Route::Ops").act_f32(a, (grp * m) as u32, rows, gi as u32), r, grp * m * rank),
                        })
                        .collect()
                };
                let mut b_product = |x: &DeviceBuffer, out: &DeviceBuffer| match rb {
                    Route::Gemv => vec![self.stored_product(wb, (0, d), x, 0, s, out, 0).expect("wo_b's GEMV serves these rows")],
                    _ => self.ops_product(wb, (0, d), &self.ops().expect("Route::Ops").act_f32(x, 0, s as u32, width_r as u32), out, 0),
                };
                grouped_oproj_steps_by(g, o, &scratch, &out, s as u32, oshape, self.quant(), &mut a_product, &mut b_product)?
            }
            None => {
                let (wa, wb) = (self.dense(run, lw, &wo_a), self.dense(run, lw, &wo_b));
                grouped_oproj_steps(g, o, &wa, &wb, &scratch, &out, s as u32, oshape, self.quant())?
            }
        };
        for st in steps {
            run.push(st);
        }
        if let Some(ad) = self.adapter.borrow().as_ref() {
            // `wo_b`'s input: `r`, or its fake-quant under [`Numerics::Quant`]
            let x = if self.quant().is_some() { &rq } else { &r };
            for st in ad.forward(&wo_b, x, &out, s as u32, width_r as u32, d as u32) {
                run.push(st);
            }
        }
        run.tap(&p("wo_b.in"), &r, s * width_r);
        run.tap(&p("wo_b.out"), &out, s * d);
        Ok(out)
    }

    /// `rows` rows of `src` from row `r0` (each `width` wide) as a buffer whose first rows they are: `src` itself when they
    /// start it (the consumer reads `rows` rows), else a copy.
    fn rows_of(&self, run: &mut Run, src: &DeviceBuffer, r0: usize, rows: usize, width: usize) -> DeviceBuffer {
        if r0 == 0 {
            return src.clone();
        }
        let out = self.g.storage((rows * width).max(1) as u64);
        run.copy_rows(src, r0, &out, 0, rows, width);
        out
    }

    /// A KV source's compressor over every lane: the projections over all rows, each lane's carried partial group and
    /// pooling, then the new latents of all lanes together (norm, index keys for an index-key owner, RoPE at `j * ratio`,
    /// FQ4), appended to each lane's compressed KV.
    fn compress(&self, run: &mut Run, lw: &LayerWeights, l: usize, at: &mut Attn, a: &DeviceBuffer, ish: &IndexerShape) -> Result<(), String> {
        let g = self.g;
        let c = &self.cfg;
        let s = at.s;
        let (d, hd, ihd) = (c.dim as usize, c.head_dim as usize, ish.head_dim as usize);
        let ratio = ish.ratio as usize;
        let p = |what: &str| format!("layers.{l}.attn.{what}");
        let kvp = self.linear(run, lw, &p("compressor.wkv.weight"), a, s, d, hd, false);
        run.tap(&p("compressor.wkv.out"), &kvp, s * hd);
        let carried = at.caches[0].carry[l].is_some();
        let gate = carried.then(|| self.linear(run, lw, &p("compressor.wgate.weight"), a, s, d, hd, false));
        if let Some(gate) = &gate {
            run.tap(&p("compressor.wgate.out"), gate, s * hd);
        }
        // (lane, pooled rows, count)
        let mut parts: Vec<(usize, DeviceBuffer, usize)> = Vec::new();
        for (i, ln) in at.lanes.iter().enumerate() {
            let cache = &at.caches[i];
            match (&cache.carry[l], &gate) {
                (Some((ck, cs)), Some(gate)) => {
                    if ln.start == 0 {
                        let groups = ln.s / ratio;
                        let rem = ln.s - groups * ratio;
                        run.copy_rows(&kvp, ln.r0 + groups * ratio, ck, 0, rem, hd);
                        run.copy_rows(gate, ln.r0 + groups * ratio, cs, 0, rem, hd);
                        if groups == 0 {
                            continue;
                        }
                        let (kx, gx) = (self.rows_of(run, &kvp, ln.r0, groups * ratio, hd), self.rows_of(run, gate, ln.r0, groups * ratio, hd));
                        let pooled = g.storage((groups * hd) as u64);
                        run.push(gated_pool_step(g, self.k.pool, &kx, &gx, &pooled, groups as u32, ratio as u32, hd as u32));
                        parts.push((i, pooled, groups));
                    } else {
                        let slot = ln.start % ratio;
                        run.copy_rows(&kvp, ln.r0, ck, slot, 1, hd);
                        run.copy_rows(gate, ln.r0, cs, slot, 1, hd);
                        if !(ln.start + 1).is_multiple_of(ratio) {
                            continue;
                        }
                        let pooled = g.storage(hd as u64);
                        run.push(gated_pool_step(g, self.k.pool, ck, cs, &pooled, 1, ratio as u32, hd as u32));
                        parts.push((i, pooled, 1));
                    }
                }
                _ => parts.push((i, self.rows_of(run, &kvp, ln.r0, ln.s, hd), ln.s)),
            }
        }
        let n: usize = parts.iter().map(|pt| pt.2).sum();
        if n == 0 {
            return Ok(());
        }
        // every lane's new latents in one buffer
        let pooled = if parts.len() == 1 {
            parts[0].1.clone()
        } else {
            let all = g.storage((n * hd) as u64);
            let mut at_row = 0;
            for (_, buf, k) in &parts {
                run.copy_rows(buf, 0, &all, at_row, *k, hd);
                at_row += k;
            }
            all
        };
        run.tap(&p("compressor.pool.out"), &pooled, n * hd);
        let latent = run.rms(&pooled, lw.w(&p("compressor.norm.weight")), n, hd, self.eps);
        run.tap(&p("compressor.out"), &latent, n * hd);
        let mut cpos = Vec::with_capacity(n);
        for &(i, _, k) in &parts {
            let first = at.caches[i].rows[l];
            if first + k > at.caches[i].capacity / ratio + 1 {
                return Err(format!("layer {l}: compressed KV past the cache's capacity"));
            }
            cpos.extend((first..first + k).map(|j| (j * ratio) as u32));
        }
        let cpos = run.positions(&cpos);
        let rope = &at.ropes[self.rope_of[l]];
        if self.roles.layer(l).index_keys == Producer::Own {
            let k0 = self.linear(run, lw, &p("indexer.wk.weight"), &latent, n, hd, ihd, false);
            let k1 = run.rms(&k0, lw.w(&p("indexer.k_norm.weight")), n, ihd, self.eps);
            run.push(rope_pairs_at_step(g, self.k.rope, &k1, &cpos, rope, n as u32, PairWindow::tail(1, ihd as u32, c.rope_dim), false));
            run.tap(&p("indexer.fq4_k.in"), &k1, n * ihd);
            let kq = run.maybe_fq(&k1, n, ihd, self.quant().map(|_| FakeQuant::E2m1Ue8m0x32))?;
            let mut at_row = 0;
            for &(i, _, k) in &parts {
                let keys = at.caches[i].ikeys[l].clone().expect("an index-key owner has its key buffer");
                run.copy_rows(&kq, at_row, &keys, at.caches[i].rows[l], k, ihd);
                at_row += k;
            }
        }
        run.push(rope_pairs_at_step(g, self.k.rope, &latent, &cpos, rope, n as u32, PairWindow::tail(1, hd as u32, c.rope_dim), false));
        run.tap(&p("fq4_e4m3_16.in"), &latent, n * hd);
        let cq = run.maybe_fq(&latent, n, hd, self.quant().map(|_| FakeQuant::E2m1E4m3x16))?;
        let mut at_row = 0;
        for &(i, _, k) in &parts {
            let cache = &mut at.caches[i];
            let ckv = cache.ckv[l].clone().expect("a KV source has its compressed KV buffer");
            run.copy_rows(&cq, at_row, &ckv, cache.rows[l], k, hd);
            cache.rows[l] += k;
            at_row += k;
        }
        Ok(())
    }

    /// An index source's indexer: per lane, the compressed positions each of its queries attends as rows of the call's
    /// KV set (`base[i]` plus its window rows plus the position; `-1` pads), an i32 `[s_i, width_i]` device list and its
    /// width (no buffer while nothing is compressed yet). The query and head-weight projections run over all rows.
    #[allow(clippy::too_many_arguments)]
    fn indexer(&self, run: &mut Run, lw: &LayerWeights, l: usize, at: &mut Attn, a: &DeviceBuffer, qr: &DeviceBuffer, ish: &IndexerShape, role: &CandidateRole, base: &[usize]) -> Result<LaneLists, String> {
        let g = self.g;
        let c = &self.cfg;
        let (s, b) = (at.s, at.lanes.len());
        let (d, win) = (c.dim as usize, c.window as usize);
        let p = |what: &str| format!("layers.{l}.attn.{what}");
        let (ih, ihd) = (ish.heads as usize, ish.head_dim as usize);
        let qrq = run.maybe_fq(qr, s, c.q_lora as usize, self.quant())?;
        let q = self.linear(run, lw, &p("indexer.wq_b.weight"), &qrq, s, c.q_lora as usize, ih * ihd, self.quant().is_some());
        run.push(rope_pairs_at_step(g, self.k.rope, &q, at.pos, &at.ropes[self.rope_of[l]], s as u32, PairWindow::tail(ish.heads, ish.head_dim, c.rope_dim), false));
        run.tap(&p("indexer.fq4_q.in"), &q, s * ih * ihd);
        let q = run.maybe_fq(&q, s, ihd * ih, self.quant().map(|_| FakeQuant::E2m1Ue8m0x32))?;
        let wp = self.linear(run, lw, &p("indexer.weights_proj.weight"), a, s, d, ih, false);
        run.tap(&p("indexer.weights_proj.out"), &wp, s * ih);
        let hw = run.upload("head weights", &vec![0f32; s * ih]);
        run.push(g.step(self.k.axpy, &[&hw, &wp], &[(s * ih) as u32, f(ish.weight_scale())], (s * ih) as u32));
        run.tap(&p("indexer.weights"), &hw, s * ih);
        let src = self.roles.layer(l).index_keys.layer(l).ok_or_else(|| format!("layer {l}: an indexer without index keys"))?;
        let cand_in = match role {
            CandidateRole::Consume(_) => Some(at.cand.read(&self.roles, l, Slot::Candidates)?.clone()),
            _ => None,
        };
        let mut produced = Vec::new();
        let (mut lists, mut widths) = (Vec::with_capacity(b), Vec::with_capacity(b));
        for (i, ln) in at.lanes.iter().enumerate() {
            let sp = Span::new(ish, ln.s as u32, ln.start as u32);
            let nc = sp.ncols as usize;
            let keys = at.caches[i].ikeys[src].clone().ok_or_else(|| format!("layer {l}: index-key source {src} holds no keys"))?;
            run.tap(&p("indexer.index_k"), &keys, nc * ihd);
            let width = ish.width(sp.ncols) as usize;
            let (qi, hwi) = (self.rows_of(run, &q, ln.r0, ln.s, ih * ihd), self.rows_of(run, &hw, ln.r0, ln.s, ih));
            let score = g.storage((ln.s * nc).max(1) as u64);
            if nc > 0 {
                run.push(lix::scores_step(g, &self.k.index, ish, sp, &qi, &keys, &hwi, &score));
            }
            match role {
                CandidateRole::Produce => {
                    run.tap(&p("indexer.candidate_logits"), &score, ln.s * nc);
                    let m = (nc > 0).then(|| {
                        let m = g.storage((ln.s * nc) as u64);
                        run.push(lix::candidate_step(g, &self.k.index, ish, &self.cand, sp, &score, &m));
                        m
                    });
                    match &m {
                        Some(buf) => run.tap(&p("indexer.candidates"), buf, ln.s * nc),
                        None => run.host(&p("indexer.candidates"), &[]),
                    }
                    produced.push(m);
                }
                CandidateRole::Consume(_) => match &cand_in.as_ref().expect("read above")[i] {
                    Some(buf) => {
                        run.tap(&p("indexer.candidates_in"), buf, ln.s * nc);
                        run.push(lix::mask_step(g, &self.k.index, sp, buf, &score));
                    }
                    None => run.host(&p("indexer.candidates_in"), &[]),
                },
                CandidateRole::None => {}
            }
            run.tap(&p("indexer.score"), &score, ln.s * nc);
            if nc == 0 || width == 0 {
                run.host(&p("indexer.topk_idx"), &[]);
                lists.push(None);
                widths.push(0);
                continue;
            }
            let (sel, idx) = (g.storage((ln.s * nc) as u64), g.storage((ln.s * width) as u64));
            for st in lix::topk_steps(g, &self.k.index, ish, sp, (base[i] + ln.wrows(win)) as u32, &score, &sel, &idx) {
                run.push(st);
            }
            run.tap_i32(&p("indexer.topk_idx"), &idx, ln.s * width);
            lists.push(Some(idx));
            widths.push(width);
        }
        if matches!(role, CandidateRole::Produce) {
            at.cand.publish(&self.roles, l, Slot::Candidates, produced)?;
        }
        Ok((lists, widths, base.to_vec()))
    }

    /// The MoE sublayer: router, routed experts (weight before `w2`), shared expert. The router's gate is read to
    /// decode and bind the selected experts only.
    fn moe(&self, run: &mut Run, lw: &LayerWeights, l: usize, x: &DeviceBuffer, s: usize) -> Result<DeviceBuffer, String> {
        let c = &self.cfg;
        let (d, ff, ne) = (c.dim as usize, c.moe_inter as usize, c.experts as usize);
        let t = &c.raw.text_config;
        let f = |what: &str| format!("layers.{l}.ffn.{what}");
        let g = self.g;
        let k = &self.k;
        let kind = RouterKind::SqrtSoftplusNoAuxTc { norm_topk_prob: t.norm_topk_prob, routed_scaling: t.routed_scaling_factor as f32 };
        let shape = MoeShape { rows: s as u32, d_model: d as u32, moe_ff: ff as u32, n_experts: ne as u32, top_k: c.top_k };
        run.tap(&f("gate.in"), x, s * d);
        let xq = run.maybe_fq(x, s, d, self.quant())?;
        let row_set = model::routing::upload_experts(g, &vec![0u32; s]);
        let logits = self.linear(run, lw, &f("gate.weight"), x, s, d, ne, false);
        let (gate, probs) = (g.storage((s * ne) as u64), g.storage((s * ne) as u64));
        run.push(router_fwd_biased(g, &k.moe, kind, &shape, &logits, RouterBias::PerRow { table: lw.w(&f("gate.bias_sets")), sets: 2, row_set: &row_set }, &gate, Some(&probs)));
        let gate_h = {
            let _r = markers::range(c"ds41.router_readback");
            run.read_at(&gate, 0, s * ne)
        };
        let _experts = markers::range(c"ds41.experts");
        run.tap(&f("gate.scores"), &probs, s * ne);
        let (mut ind, mut wts) = (Vec::new(), Vec::new());
        for r in 0..s {
            for e in 0..ne {
                if gate_h[r * ne + e] != 0.0 {
                    ind.push(e as f32);
                    wts.push(gate_h[r * ne + e]);
                }
            }
        }
        run.host(&f("gate.indices_sorted"), &ind);
        run.host(&f("gate.weights_sorted"), &wts);
        let acc = match &self.ep {
            Some(ep) => self.routed_ep(run, ep, l, Some((&xq, &gate_h, s)))?.expect("a call with rows combines them"),
            None => self.routed_local(run, l, &xq, &gate_h, s)?,
        };
        let tmp = g.storage((s * d) as u64);
        let (gu, up, h) = (g.storage((s * ff) as u64), g.storage((s * ff) as u64), g.storage((s * ff) as u64));
        drop(_experts);
        let _shared = markers::range(c"ds41.shared_expert");
        let (out, mlp_out, unused) = (g.storage((s * d) as u64), g.storage((s * d) as u64), g.storage(s as u64));
        let scratch = SharedExpertScratch { gate_pre: &gu, up: &up, h: &h, mlp_out: &mlp_out, gate_logits: &unused, gate_scalar: &unused, scaled: &tmp };
        let steps = self.shared_expert(run, lw, l, &xq, s, &scratch, &acc, &out);
        for st in steps {
            run.push(st);
        }
        run.tap(&f("shared_experts.out"), &mlp_out, s * d);
        run.tap(&f("out"), &out, s * d);
        Ok(out)
    }

    /// The shared expert of layer `l` over `xq [s, dim]` (the fake-quant's output under [`Numerics::Quant`]), its output
    /// (and the correction of an adapter on its down projection, [`Model::set_adapter`]) added to `acc` into `out`: its stored weights read as stored where their products allow it (the GEMV, or past its
    /// crossover over the fake-quant's e4m3 rows the op façade), else decoded to f32 for the shared op's own products.
    #[allow(clippy::too_many_arguments)]
    fn shared_expert(&self, run: &mut Run, lw: &LayerWeights, l: usize, xq: &DeviceBuffer, s: usize, scratch: &SharedExpertScratch, acc: &DeviceBuffer, out: &DeviceBuffer) -> Vec<Step> {
        let (g, k, c) = (self.g, &self.k, &self.cfg);
        let (d, ff) = (c.dim as usize, c.moe_inter as usize);
        let f = |what: &str| format!("layers.{l}.ffn.{what}");
        let spec = self.glu_spec();
        let names = [f("shared_experts.w1.weight"), f("shared_experts.w3.weight"), f("shared_experts.w2.weight")];
        // the stored weights read as stored where their products allow it (the GEMV, or past its crossover over the
        // fake-quant's e4m3 rows the op façade), else decoded to f32 for the shared op's own products
        let exact = self.quant().is_some();
        let stored = match (lw.packed(&names[0]), lw.packed(&names[1]), lw.packed(&names[2])) {
            (Some(w1), Some(w3), Some(w2)) => {
                let routes = [self.route(w1, s, exact), self.route(w3, s, exact), self.route(w2, s, exact)];
                (!routes.contains(&Route::F32)).then_some(([w1, w3, w2], routes))
            }
            _ => None,
        };
        let mut steps = match stored {
            Some((ws, routes)) => {
                let mut product = |proj: GluProj, xin: &DeviceBuffer, out: &DeviceBuffer, k: u32, n: u32| {
                    let i = match proj {
                        GluProj::Gate | GluProj::GateUp => 0,
                        GluProj::Up => 1,
                        GluProj::Down => 2,
                    };
                    match routes[i] {
                        Route::Gemv => vec![self.stored_product(ws[i], (0, n as usize), xin, 0, s, out, 0).expect("the shared expert's GEMV serves these rows")],
                        _ => self.ops_product(ws[i], (0, n as usize), &self.ops().expect("Route::Ops").act_f32(xin, 0, s as u32, k), out, 0),
                    }
                };
                shared_expert_fwd_glu_by(g, &k.shared, &k.glu, &spec, s as u32, d as u32, ff as u32, xq, scratch, acc, out, self.quant(), &mut product)
            }
            None => {
                let [w1, w3, w2] = names.each_ref().map(|n| self.dense(run, lw, n));
                shared_expert_fwd_glu(g, &k.shared, &k.glu, &spec, None, s as u32, d as u32, ff as u32, xq, &w1, &w3, &w2, None, scratch, acc, out, self.quant())
            }
        };
        // an adapter on the down projection (an edit's overlay) reads its input: `h`, or its fake-quant under quant (which
        // the shared op makes in the gate projection's buffer)
        if let Some(ad) = self.adapter.borrow().as_ref() {
            let down_in = if self.quant().is_some() { scratch.gate_pre } else { scratch.h };
            steps.extend(ad.forward(&names[2], down_in, out, s as u32, ff as u32, d as u32));
        }
        steps
    }

    /// The routed experts' clamped SwiGLU, separate gate and up projections.
    fn glu_spec(&self) -> GluSpec {
        GluSpec { act: GatedAct::Clamped { limit: self.cfg.raw.text_config.swiglu_limit as f32 }, layout: GluLayout::Separate }
    }

    /// The routed experts of layer `l` on this device, which holds every expert: each selected (row, expert) pair of the
    /// router's dense gate (`gate_h`, read on the host) gathered into rows grouped by expert, each expert run over its
    /// own rows only ([`Model::local_experts`]), and every row's weighted outputs summed into a new `[s, d]` buffer in
    /// ascending expert order from zero (the order the reference adds them in).
    fn routed_local(&self, run: &mut Run, l: usize, xq: &DeviceBuffer, gate_h: &[f32], s: usize) -> Result<DeviceBuffer, String> {
        let (d, ne) = (self.cfg.dim as usize, self.cfg.experts as usize);
        // (expert, row, weight), ordered by expert, then row
        let mut pairs: Vec<(usize, usize, f32)> = Vec::new();
        for r in 0..s {
            for e in 0..ne {
                let w = gate_h[r * ne + e];
                if w != 0.0 {
                    pairs.push((e, r, w));
                }
            }
        }
        pairs.sort_by_key(|&(e, r, _)| (e, r));
        let n = pairs.len();
        let x_sorted = self.g.storage((n * d).max(1) as u64);
        self.gather_rows(run, xq, &pairs.iter().map(|p| p.1 as u32).collect::<Vec<_>>(), &x_sorted, d);
        let w_sorted = run.upload("pair weights", &pairs.iter().map(|p| p.2).collect::<Vec<_>>());
        let y_sorted = self.local_experts(run, l, &x_sorted, &w_sorted, &pairs.iter().map(|p| p.0).collect::<Vec<_>>())?;
        let acc = self.g.storage((s * d) as u64);
        self.combine(run, &y_sorted, pairs.iter().enumerate().map(|(pos, p)| (p.1, p.0, pos)), s, &acc);
        Ok(acc)
    }

    /// `acc [s, d]`: each row the sum, in ascending expert order from zero, of the expert outputs `y` holds for it
    /// (`(row, expert, position in y)` per pair; a row with none is zero). The one-device order: the reference adds a
    /// row's experts so.
    fn combine(&self, run: &mut Run, y: &DeviceBuffer, pairs: impl Iterator<Item = (usize, usize, usize)>, s: usize, acc: &DeviceBuffer) {
        let d = self.cfg.dim as usize;
        let mut per_row: Vec<Vec<(usize, usize)>> = vec![Vec::new(); s];
        for (r, e, pos) in pairs {
            per_row[r].push((e, pos));
        }
        let taps = per_row.iter().map(Vec::len).max().unwrap_or(0).max(1);
        let (mut idx, mut w) = (vec![0u32; s * taps], vec![0f32; s * taps]);
        for (r, list) in per_row.iter_mut().enumerate() {
            list.sort_unstable();
            for (t, &(_, pos)) in list.iter().enumerate() {
                idx[r * taps + t] = pos as u32;
                w[r * taps + t] = 1.0;
            }
        }
        let (ib, wb) = (run.positions(&idx), run.upload("combine weights", &w));
        run.push(self.g.step(self.k.gather, &[&ib, &wb, y, acc], &[s as u32, taps as u32, d as u32], (s * d) as u32));
    }

    /// This device's routed experts of layer `l` over rows grouped by expert: `x [n, d]` the rows, `w [n]` each row's
    /// routing weight, `experts[i]` the expert row `i` goes to (ascending, each expert's rows contiguous). Returns `y [n,
    /// d]`, each row its expert's output with the routing weight applied before `w2`. Each expert's product runs as
    /// [`Model::route`] chooses for its own row count: the stored GEMV up to the measured crossover, then the op façade
    /// (e4m3-exact rows) or the f32 decode.
    fn local_experts(&self, run: &mut Run, l: usize, x_sorted: &DeviceBuffer, w_sorted: &DeviceBuffer, experts: &[usize]) -> Result<DeviceBuffer, String> {
        let g = self.g;
        let c = &self.cfg;
        let (d, ff) = (c.dim as usize, c.moe_inter as usize);
        let nr = experts.len();
        let y_sorted = g.storage((nr * d).max(1) as u64);
        if nr == 0 {
            return Ok(y_sorted);
        }
        // (expert, first row, rows) per expert, in ascending expert order
        let mut segs: Vec<(usize, usize, usize)> = Vec::new();
        for (pos, &e) in experts.iter().enumerate() {
            match segs.last_mut() {
                Some(sg) if sg.0 == e => sg.2 += 1,
                _ => segs.push((e, pos, 1)),
            }
        }
        let chosen: Vec<usize> = segs.iter().map(|sg| sg.0).collect();
        let widest = segs.iter().map(|sg| sg.2).max().unwrap_or(1);
        let (gu, up, h, hw) = (g.storage((widest * ff) as u64), g.storage((widest * ff) as u64), g.storage((widest * ff) as u64), g.storage((widest * ff) as u64));
        let spec = self.glu_spec();
        let k = &self.k;
        let exact = self.quant().is_some();
        let decoded = OnceCell::new();
        let mut run_segment = |run: &mut Run, i: usize, ws: &[DevPacked; 3]| {
            let (_, off, m) = segs[i];
            // the routing weights of the group's rows are `w_sorted[off ..]`: a one-expert gate read at `off`
            let shape = MoeShape { rows: m as u32, d_model: d as u32, moe_ff: ff as u32, n_experts: 1, top_k: c.top_k };
            let sc = GluScratch { gate_up: &gu, up: Some(&up), h: &h, expert_out: &self.unused };
            // every row of a group selected its expert, so a product over the group's rows alone is the gated product
            let routes = [self.route(&ws[0], m, exact), self.route(&ws[1], m, exact), self.route(&ws[2], m, exact)];
            let steps = if !routes.contains(&Route::F32) {
                let mut product = |proj: GluProj, xin: &DeviceBuffer, out: &DeviceBuffer, kk: u32, cols: u32| {
                    let (j, xr0, y, yoff) = match proj {
                        GluProj::Gate | GluProj::GateUp => (0, off, out, 0),
                        GluProj::Up => (1, off, out, 0),
                        GluProj::Down => (2, 0, &y_sorted, off * d),
                    };
                    match routes[j] {
                        Route::Gemv => vec![self.stored_product(&ws[j], (0, cols as usize), xin, xr0, m, y, yoff).expect("the expert's GEMV serves these rows")],
                        _ => self.ops_product(&ws[j], (0, cols as usize), &self.ops().expect("Route::Ops").act_f32(xin, xr0 as u32, m as u32, kk), y, yoff),
                    }
                };
                expert_fwd_glu_weight_first_by(g, &k.moe, k.add_inplace, &k.glu, &spec, &shape, x_sorted, w_sorted, &sc, &hw, &y_sorted, off as u32, false, self.quant(), &mut product)
            } else {
                let (d1, d3, d2, xe, ye) = decoded.get_or_init(|| (g.storage((ff * d) as u64), g.storage((ff * d) as u64), g.storage((d * ff) as u64), g.storage((widest * d) as u64), g.storage((widest * d) as u64)));
                for (p, dst) in ws.iter().zip([d1, d3, d2]) {
                    run.push(self.decode_step(p, dst));
                }
                run.copy_rows(x_sorted, off, xe, 0, m, d);
                let gw = GluWeights { gate_w: d1, up_w: Some(d3), down_w: d2, gate_off: 0, down_off: 0 };
                let mut steps = expert_fwd_glu_weight_first(g, &k.moe, k.add_inplace, &k.glu, &spec, &shape, xe, w_sorted, &gw, &sc, &hw, ye, off as u32, false, self.quant());
                let p = [m as u32, d as u32, d as u32, 0, d as u32, (off * d) as u32];
                steps.push(g.step(k.copy_cols, &[ye, &y_sorted], &p, (m * d) as u32));
                steps
            };
            for st in steps {
                run.push(st);
            }
            run.flush();
        };
        self.each_expert(run, l, &chosen, &mut run_segment)?;
        Ok(y_sorted)
    }

    /// Run `each(run, i, weights)` for every expert `chosen[i]` of layer `l`, in the order given: the ones in the expert
    /// cache at once, the others as their parallel reads from storage arrive (each uploaded as stored and offered to the
    /// cache).
    fn each_expert(&self, run: &mut Run, l: usize, chosen: &[usize], each: &mut dyn FnMut(&mut Run, usize, &[DevPacked; 3])) -> Result<(), String> {
        let f = |what: &str| format!("layers.{l}.ffn.{what}");
        let mut cache = self.experts.borrow_mut();
        let mut host = self.host_experts.borrow_mut();
        cache.begin_call(l, chosen);
        let mut ready: Vec<Option<Rc<[DevPacked; 3]>>> = chosen.iter().map(|&e| cache.get((l, e))).collect();
        // a banked layer's experts are read in place in its stored banks, never copied into the cache beside them
        if let Some(bank) = self.banks.borrow().get(&l) {
            for (slot, &e) in ready.iter_mut().zip(chosen) {
                if slot.is_none() {
                    *slot = bank.view(e).map(Rc::new);
                }
            }
        }
        let mut missing: Vec<usize> = (0..chosen.len()).filter(|&i| ready[i].is_none()).collect();
        cache.stats.hits += (chosen.len() - missing.len()) as u64;
        cache.stats.misses += missing.len() as u64;
        let mut next = 0;
        let mut advance = |run: &mut Run, ready: &mut Vec<Option<Rc<[DevPacked; 3]>>>| {
            while let Some(ws) = ready.get_mut(next).and_then(Option::take) {
                each(run, next, &ws);
                next += 1;
            }
        };
        advance(run, &mut ready);
        // the host tier's: copied to the device without a storage read
        missing.retain(|&i| {
            let Some(hp) = host.get((l, chosen[i])) else { return true };
            let ws: [DevPacked; 3] = std::array::from_fn(|t| {
                let p = &hp[t];
                self.upload_packed(&Packed::Mxfp4 { n: p.n, k: p.k, payload: Bytes::Mapped(&p.payload), scales: Bytes::Mapped(&p.scales) })
            });
            let ws = Rc::new(ws);
            cache.insert((l, chosen[i]), ws.clone());
            cache.stats.host_hits += 1;
            ready[i] = Some(ws);
            false
        });
        advance(run, &mut ready);
        let names: Vec<String> = missing.iter().flat_map(|&i| ["w1", "w3", "w2"].map(|p| f(&format!("experts.{}.{p}.weight", chosen[i])))).collect();
        let mut parts: Vec<Option<Packed>> = (0..names.len()).map(|_| None).collect();
        let keep_host = host.takes(self.expert_bytes());
        self.w.packed_each(&names, self.threads, |j, pk| {
            parts[j] = Some(pk.ok_or_else(|| format!("{}: a routed expert not stored as MXFP4", names[j]))?);
            // an expert is uploaded once its three weights have arrived, and runs once those before it have
            let m = j / 3;
            let i = missing[m];
            if parts[3 * m..3 * m + 3].iter().all(Option::is_some) {
                let ws: [DevPacked; 3] = std::array::from_fn(|t| self.upload_packed(parts[3 * m + t].as_ref().expect("present")));
                let read: Vec<Packed> = parts[3 * m..3 * m + 3].iter_mut().filter_map(Option::take).collect();
                // the host tier keeps the buffers the reads filled (no copy)
                if keep_host {
                    if let Some(hp) = HostPacked::expert(read) {
                        host.insert((l, chosen[i]), Rc::new(hp));
                    }
                }
                let ws = Rc::new(ws);
                cache.insert((l, chosen[i]), ws.clone());
                ready[i] = Some(ws);
                advance(run, &mut ready);
            }
            Ok(())
        })?;
        drop((cache, host));
        if next != chosen.len() {
            return Err(format!("layer {l}: {} of {} selected experts ran", next, chosen.len()));
        }
        Ok(())
    }

    /// `out[i] = src[idx[i]]` for rows of `width` words: a weighted gather with one tap of weight 1, an exact copy.
    fn gather_rows(&self, run: &mut Run, src: &DeviceBuffer, idx: &[u32], out: &DeviceBuffer, width: usize) {
        let n = idx.len();
        let (ib, wb) = (run.positions(idx), run.upload("ones", &vec![1f32; n]));
        run.push(self.g.step(self.k.gather, &[&ib, &wb, src, out], &[n as u32, 1, width as u32], (n * width) as u32));
    }

    /// The routed experts of layer `l` over the expert-parallel group (`crate::ep`). With `rows` (`xq [s, d]`, the
    /// router's dense gate read on the host, `s`) this rank's selected (row, expert) pairs go to the ranks holding their
    /// experts and the returned outputs are summed per row, in ascending expert order (the one-device order), into a
    /// new `[s, d]` buffer; without (a serving rank) only the exchange and this rank's experts run. Every rank of the
    /// group calls it for every layer of every call.
    fn routed_ep(&self, run: &mut Run, ep: &ExpertParallel, l: usize, rows: Option<(&DeviceBuffer, &[f32], usize)>) -> Result<Option<DeviceBuffer>, String> {
        let g = self.g;
        let c = &self.cfg;
        let (d, ne) = (c.dim as usize, c.experts as usize);
        let (n, me) = (ep.placement.ranks(), ep.rank);
        let fail = |what: &str, e: model::collective::CollectiveError| format!("layer {l}: expert exchange, {what}: {e}");
        // this rank's (destination, expert, row, weight) pairs, ordered by destination, then expert, then row
        let mut pairs: Vec<(usize, usize, usize, f32)> = Vec::new();
        if let Some((_, gate_h, s)) = rows {
            for r in 0..s {
                for e in 0..ne {
                    let w = gate_h[r * ne + e];
                    if w != 0.0 {
                        pairs.push((ep.placement.owner(l, e), e, r, w));
                    }
                }
            }
        }
        pairs.sort_by_key(|&(dst, e, r, _)| (dst, e, r));
        let mut sent = vec![0usize; n];
        for p in &pairs {
            sent[p.0] += 1;
        }
        // every rank's pair count to every rank: one small reduction, read on the host
        let mut counts = vec![0f32; n * n];
        for (j, &k) in sent.iter().enumerate() {
            counts[me * n + j] = k as f32;
        }
        let counts_range = markers::range(c"ds41.ep.counts");
        let t0 = Instant::now();
        let counts = pollster::block_on(ep.collective.all_reduce(me, Payload::f32(counts))).map_err(|e| fail("counts", e))?.data;
        let mut exchange = t0.elapsed();
        if counts.len() != n * n {
            return Err(format!("layer {l}: expert exchange, counts: {} values for a group of {n}", counts.len()));
        }
        let recv: Vec<usize> = (0..n).map(|i| counts[i * n + me] as usize).collect();
        let (ns, nr) = (pairs.len(), recv.iter().sum::<usize>());
        let splits = |counts: &[usize], width: usize| -> Vec<(u64, u64)> {
            let mut at = 0;
            counts
                .iter()
                .map(|&k| {
                    let sp = ((at * width) as u64, (k * width) as u64);
                    at += k;
                    sp
                })
                .collect()
        };
        // the pairs' token rows, and each pair's (expert, weight), to the ranks holding the experts
        drop(counts_range);
        let dispatch_range = markers::range(c"ds41.ep.dispatch");
        let send_x = g.storage((ns * d).max(1) as u64);
        let send_meta = g.storage((ns * 2).max(1) as u64);
        if let Some((xq, _, _)) = rows.filter(|_| ns > 0) {
            self.gather_rows(run, xq, &pairs.iter().map(|p| p.2 as u32).collect::<Vec<_>>(), &send_x, d);
            g.write_f32(&send_meta, &pairs.iter().flat_map(|p| [p.1 as f32, p.3]).collect::<Vec<_>>());
        }
        run.flush();
        let (recv_x, recv_meta) = (g.storage((nr * d).max(1) as u64), g.storage((nr * 2).max(1) as u64));
        let t1 = Instant::now();
        all_to_all_v_buffers(ep.collective, me, g, &send_x, &splits(&sent, d), &recv_x, &splits(&recv, d), CollectiveDtype::F32).map_err(|e| fail("token rows", e))?;
        all_to_all_v_buffers(ep.collective, me, g, &send_meta, &splits(&sent, 2), &recv_meta, &splits(&recv, 2), CollectiveDtype::F32).map_err(|e| fail("pair metadata", e))?;
        let meta = if nr > 0 {
            pollster::block_on(ep.collective.settle_device(me, g)).map_err(|e| fail("dispatch", e))?;
            run.read_at(&recv_meta, 0, 2 * nr)
        } else {
            Vec::new()
        };
        exchange += t1.elapsed();
        drop(dispatch_range);
        let local_range = markers::range(c"ds41.ep.local");
        // this rank's experts over the received rows, grouped by expert (each group's rows contiguous, its routing
        // weights beside them), back in received order
        let y_recv = g.storage((nr * d).max(1) as u64);
        if nr > 0 {
            let expert_of = |i: usize| meta[2 * i] as usize;
            if let Some(i) = (0..nr).find(|&i| expert_of(i) >= ne || ep.placement.owner(l, expert_of(i)) != me) {
                return Err(format!("layer {l}: rank {me} received a row for expert {}, which it does not hold", meta[2 * i]));
            }
            let bank = self.banks.borrow().get(&l).cloned().filter(|_| self.quant().is_some());
            if let Some(bank) = bank {
                self.banked_experts(run, &bank, &recv_x, &meta, nr, &y_recv)?;
            } else {
                let mut order: Vec<usize> = (0..nr).collect();
                order.sort_by_key(|&i| (expert_of(i), i));
                let x_sorted = g.storage((nr * d) as u64);
                self.gather_rows(run, &recv_x, &order.iter().map(|&i| i as u32).collect::<Vec<_>>(), &x_sorted, d);
                let w_sorted = run.upload("pair weights", &order.iter().map(|&i| meta[2 * i + 1]).collect::<Vec<_>>());
                let y_sorted = self.local_experts(run, l, &x_sorted, &w_sorted, &order.iter().map(|&i| expert_of(i)).collect::<Vec<_>>())?;
                let mut inv = vec![0u32; nr];
                for (pos, &i) in order.iter().enumerate() {
                    inv[i] = pos as u32;
                }
                self.gather_rows(run, &y_sorted, &inv, &y_recv, d);
            }
        }
        run.flush();
        drop(local_range);
        let _return_range = markers::range(c"ds41.ep.return");
        // the outputs back to the pairs' ranks, in the order they were sent
        let y_back = g.storage((ns * d).max(1) as u64);
        let t2 = Instant::now();
        all_to_all_v_buffers(ep.collective, me, g, &y_recv, &splits(&recv, d), &y_back, &splits(&sent, d), CollectiveDtype::F32).map_err(|e| fail("expert outputs", e))?;
        exchange += t2.elapsed();
        {
            let mut st = self.ep_stats.borrow_mut();
            st.sent_pairs += ns as u64;
            st.received_pairs += nr as u64;
            st.exchange += exchange;
        }
        let Some((_, _, s)) = rows else { return Ok(None) };
        // each row's outputs summed in ascending expert order, from zero: what the one-device forward adds up
        let acc = g.storage((s * d) as u64);
        self.combine(run, &y_back, pairs.iter().enumerate().map(|(pos, p)| (p.2, p.1, pos)), s, &acc);
        Ok(Some(acc))
    }

    /// Read the routed experts `wanted(layer, expert)` selects into the expert cache as stored, layer by layer in expert
    /// order, as many as its budget holds ([`Model::set_expert_cache`]): an expert-parallel rank's own share before it
    /// serves. With `keep_free` > 0 it also stops where the device itself would keep less than `keep_free` bytes free
    /// (the driver's free bytes, `Gpu::max_buffer_bytes`, plus the blocks this process's allocator holds released), the
    /// device bytes an expert really takes measured layer by layer (allocator granularity included), and then lowers the
    /// cache's budget to what it holds, so a later miss evicts instead of growing past the device. Returns the experts the
    /// cache then holds and their bytes.
    pub fn preload_experts(&self, wanted: &dyn Fn(usize, usize) -> bool, keep_free: u64) -> Result<(usize, u64), String> {
        let per = self.expert_bytes().max(1);
        let ne = self.cfg.experts as usize;
        let device_free = || self.g.max_buffer_bytes() + self.g.memory_usage().map_or(0, |u| u.reserved.saturating_sub(u.live));
        // device bytes one expert takes, as measured on the last layer read (its stored bytes until then)
        let mut taken = per;
        for l in 0..self.layers {
            let mut cache = self.experts.borrow_mut();
            let room = (cache.budget.saturating_sub(cache.used) / per) as usize;
            let free0 = if keep_free > 0 { device_free() } else { 0 };
            let device_room = if keep_free > 0 { (free0.saturating_sub(keep_free) / taken) as usize } else { usize::MAX };
            let mut list: Vec<usize> = (0..ne).filter(|&e| wanted(l, e) && !cache.map.contains_key(&(l, e))).collect();
            // the device, not the budget, is what stops this layer short
            let device_bound = list.len() > device_room && device_room < room;
            list.truncate(room.min(device_room));
            if list.is_empty() {
                if device_bound {
                    cache.budget = cache.used;
                }
                if room == 0 || device_room == 0 {
                    break;
                }
                continue;
            }
            let names: Vec<String> = list.iter().flat_map(|&e| ["w1", "w3", "w2"].map(|p| format!("layers.{l}.ffn.experts.{e}.{p}.weight"))).collect();
            // an expert-parallel rank holding its whole contiguous share of the layer keeps it as one stored bank per
            // projection, for the grouped expert pass, where the device binds a projection's bank whole (MXFP4 codes,
            // `ff * dim / 2` bytes an expert); else its experts are cached one by one like any other rank's
            let contiguous = list.windows(2).all(|w| w[1] == w[0] + 1);
            let bank_bytes = (list.len() * self.cfg.moe_inter as usize * self.cfg.dim as usize / 2) as u64;
            let binds = self.g.binds_whole("deepseek41 expert bank", bank_bytes).is_ok();
            if self.ep.is_some() && !device_bound && binds && contiguous && (0..ne).filter(|&e| wanted(l, e)).count() == list.len() {
                let bytes = self.bank_layer(l, &list, &names)?;
                cache.used += bytes;
                if keep_free > 0 {
                    self.g.poll_wait();
                    taken = taken.max((free0.saturating_sub(device_free()) / list.len() as u64).max(per));
                }
                continue;
            }
            let mut parts: Vec<Option<Packed>> = (0..names.len()).map(|_| None).collect();
            self.w.packed_each(&names, self.threads, |j, pk| {
                parts[j] = Some(pk.ok_or_else(|| format!("{}: a routed expert not stored as MXFP4", names[j]))?);
                let m = j / 3;
                if parts[3 * m..3 * m + 3].iter().all(Option::is_some) {
                    let ws: [DevPacked; 3] = std::array::from_fn(|t| self.upload_packed(parts[3 * m + t].as_ref().expect("present")));
                    for part in &mut parts[3 * m..3 * m + 3] {
                        *part = None;
                    }
                    cache.insert((l, list[m]), Rc::new(ws));
                }
                Ok(())
            })?;
            if keep_free > 0 {
                self.g.poll_wait();
                taken = taken.max((free0.saturating_sub(device_free()) / list.len() as u64).max(per));
                if device_bound {
                    cache.budget = cache.used;
                    break;
                }
            }
        }
        let c = self.experts.borrow();
        let banked: usize = self.banks.borrow().values().map(|b| b.count).sum();
        Ok((c.map.len() + banked, c.used))
    }

    /// Read layer `l`'s experts `list` (contiguous, ascending; `names` their `w1`, `w3`, `w2` in that order) into one
    /// stored bank per projection on the device, each expert at its slot as it arrives. Returns the banks' bytes.
    fn bank_layer(&self, l: usize, list: &[usize], names: &[String]) -> Result<u64, String> {
        let g = self.g;
        // the stored-bank products measure their candidates once, outside any recorded step
        self.stored.get_or_init(|| StoredBankCtx::new(g));
        let (d, ff) = (self.cfg.dim as usize, self.cfg.moe_inter as usize);
        let count = list.len();
        // per projection: (rows n, columns k); MXFP4 codes n k / 2 bytes, E8M0 scales n k / 32 bytes an expert
        let dims = [(ff, d), (ff, d), (d, ff)];
        let proj: [(DeviceBuffer, DeviceBuffer); 3] = std::array::from_fn(|t| {
            let (n, k) = dims[t];
            (g.storage_uninit((count * n * k / 8) as u64), g.storage_uninit((count * n * k / 128) as u64))
        });
        self.w.packed_each(names, self.threads, |j, pk| {
            let (slot, t) = (j / 3, j % 3);
            let (n, k) = dims[t];
            match pk {
                Some(Packed::Mxfp4 { n: pn, k: pk_, payload, scales }) if pn == n && pk_ == k && payload.len() == n * k / 2 && scales.len() == n * k / 32 => {
                    // offsets in 32-bit words
                    g.write_bytes_at(&proj[t].0, (slot * payload.len() / 4) as u64, &payload[..]);
                    g.write_bytes_at(&proj[t].1, (slot * scales.len() / 4) as u64, &scales[..]);
                    Ok(())
                }
                _ => Err(format!("{}: a routed expert not stored as MXFP4 of {n} x {k}", names[j])),
            }
        })?;
        let bytes = dims.iter().map(|&(n, k)| (count * (n * k / 2 + n * k / 32)) as u64).sum();
        self.banks.borrow_mut().insert(l, Rc::new(LayerBank { first: list[0], count, proj, dims }));
        Ok(bytes)
    }

    /// This rank's experts of a banked layer over the `nr` rows it received (`x [nr, d]`, `meta` each row's expert and
    /// routing weight): one grouped pass over the stored banks with the routing weight and the e4m3 fake-quant before
    /// `w2` (the per-expert path's arithmetic, `model::moe::RouteWeight::BeforeDown`), each row's output into `y` in
    /// received order.
    fn banked_experts(&self, run: &mut Run, bank: &LayerBank, x: &DeviceBuffer, meta: &[f32], nr: usize, y: &DeviceBuffer) -> Result<(), String> {
        let g = self.g;
        let (d, ff) = (self.cfg.dim, self.cfg.moe_inter);
        let mut gate = vec![0f32; nr * bank.count];
        let mut seen = vec![false; bank.count];
        for i in 0..nr {
            let e = (meta[2 * i] as usize).checked_sub(bank.first).filter(|&e| e < bank.count).ok_or_else(|| format!("a row for expert {} outside the bank's {} .. {}", meta[2 * i], bank.first, bank.first + bank.count))?;
            gate[i * bank.count + e] = meta[2 * i + 1];
            seen[e] = true;
        }
        self.experts.borrow_mut().stats.hits += seen.iter().filter(|&&v| v).count() as u64;
        let gb = run.upload("local gate", &gate);
        let shape = MoeShape { rows: nr as u32, d_model: d, moe_ff: ff, n_experts: bank.count as u32, top_k: 1 };
        let spec = self.glu_spec();
        let scratch = GroupedExpertScratch::new_for(g, &shape, &spec);
        let ctx = self.stored.get().expect("built with the first bank");
        let b = |t: usize| GroupedBank::Stored(StoredExpertBank { w: &bank.proj[t].0, s: &bank.proj[t].1, format: StoredBank::Mxfp4, ctx });
        let steps = expert_fwd_grouped_weighted(g, &self.grouped, (&spec, &self.k.glu), &shape, x, &gb, (b(0), Some(b(1)), b(2)), &scratch, RouteWeight::BeforeDown { quant: self.quant() }, y)?;
        for st in steps {
            run.push(st);
        }
        Ok(())
    }
}

pub mod train;

#[cfg(test)]
mod tests {
    #[test]
    fn the_kernel_list_carries_the_op_facade_set() {
        model::ops::assert_kernel_list_complete(super::kernels());
    }
}
