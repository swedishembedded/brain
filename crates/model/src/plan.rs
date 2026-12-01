// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Parallelism **planner** — pick the tensor-parallel degree from a cost model,
//! not from "as many GPUs as possible".
//!
//! Splitting one GEMM across `t` devices trades local compute for communication:
//!
//! ```text
//! T_total(t) = T_local(t) + T_comm(t) + T_sync(t)
//! ```
//!
//! Raising `t` shrinks `T_local` (each device does `1/t` of the FLOPs) but grows
//! `T_comm` (an all-reduce per layer) and can *hurt* per-device GEMM efficiency
//! once the local dimension drops below the kernel's efficient tile
//! (`gemm_min_dim`, 128 for brain's reg2). So the best `t` is usually the
//! **smallest** tightly-coupled group that (a) makes the model fit and (b)
//! minimises `T_total` — keeping local GEMMs large. This module encodes exactly
//! that, and is unit-tested against the qualitative regimes (fast vs slow link,
//! memory-forced, efficiency-limited).
//!
//! [`plan_moe`] extends the same cost-model approach to a whole cluster and a
//! mixture-of-experts model: every (tp, cp, pp, dp, ep) arrangement of the
//! cluster's devices ([`Grid`]), what its fullest rank holds and where a step's
//! time goes, with each group's traffic priced on the tier it actually
//! crosses (inside a node or between nodes).

use crate::grid::Grid;

/// Hardware the plan runs on. Bandwidth/latency describe the interconnect used by
/// the tensor-parallel collective (NVLink/NVSwitch → high bw, low latency; PCIe
/// via host → low bw, high latency; network → lower still).
#[derive(Clone, Copy, Debug)]
pub struct Hardware {
    pub n_gpus: usize,
    pub mem_bytes: u64,      // usable memory per GPU
    pub peak_flops: f64,     // per-GPU sustained FLOP/s for the GEMM kernel
    pub link_bytes_per_s: f64, // effective all-reduce bandwidth between TP peers
    pub link_latency_s: f64, // per-collective latency
    pub gemm_min_dim: usize, // local dim below which GEMM efficiency falls off (reg2 tile = 128)
}

/// The transformer shape being planned (one training step).
#[derive(Clone, Copy, Debug)]
pub struct ModelShape {
    pub tokens: usize, // m = batch * seq
    pub d_model: usize,
    pub d_ff: usize,
    pub n_layers: usize,
    /// Bytes of weights + optimiser state for the whole model (what TP shards by `t`).
    pub state_bytes: u64,
    /// Bytes of activations kept per GPU for a step (not sharded by plain TP).
    pub act_bytes: u64,
}

/// A recommended tensor-parallel degree and why.
#[derive(Clone, Debug, PartialEq)]
pub struct TpPlan {
    pub degree: usize,
    pub predicted_secs: f64,
    pub fits: bool,
    pub note: &'static str,
}

/// Local-GEMM efficiency in `(0,1]`: full until the smallest split dimension drops
/// below `gemm_min_dim`, then linear falloff (small GEMMs under-fill the tiles).
fn gemm_efficiency(gemm_min_dim: usize, local_dim: usize) -> f64 {
    if local_dim >= gemm_min_dim {
        1.0
    } else {
        (local_dim as f64 / gemm_min_dim as f64).max(1e-3)
    }
}

/// Predicted per-step time (forward+backward, all layers) at TP degree `t`.
pub fn tp_step_secs(hw: &Hardware, s: &ModelShape, t: usize) -> f64 {
    let (m, d, ff, l) = (s.tokens as f64, s.d_model as f64, s.d_ff as f64, s.n_layers as f64);
    // Per-layer forward GEMM FLOPs: MLP two GEMMs (2·m·d·ff each) + attention four
    // d×d projections (2·m·d·d each). Split by t.
    let layer_flops = 2.0 * (2.0 * m * d * ff) + 4.0 * (2.0 * m * d * d);
    // Smallest local dim after the split (MLP hidden ff/t vs attention d/t).
    let local_dim = (s.d_ff.min(s.d_model)) / t;
    let eff = gemm_efficiency(hw.gemm_min_dim, local_dim);
    let t_local = l * layer_flops / t as f64 / (hw.peak_flops * eff);
    // Communication: 2 all-reduces per layer (attn + MLP), each of a [m,d]
    // activation; ring all-reduce moves ~2·(t-1)/t of the message.
    let msg = m * d * 4.0;
    let t_comm = if t <= 1 {
        0.0
    } else {
        l * 2.0 * (2.0 * (t as f64 - 1.0) / t as f64 * msg / hw.link_bytes_per_s + hw.link_latency_s)
    };
    // The backward's GEMMs form the input and the weight gradient, twice the
    // forward's FLOPs; it all-reduces the input gradient once per sublayer, the
    // forward's communication again. A step is three forwards of compute and
    // two of communication.
    3.0 * t_local + 2.0 * t_comm
}

/// Does the model fit at TP degree `t`? TP shards weights+optimiser by `t`;
/// activations are not sharded by plain TP.
pub fn fits(hw: &Hardware, s: &ModelShape, t: usize) -> bool {
    s.state_bytes / t as u64 + s.act_bytes <= hw.mem_bytes
}

/// Candidate TP degrees: divisors of `n_gpus` (a TP group evenly splits its GEMMs).
fn candidate_degrees(n_gpus: usize) -> Vec<usize> {
    (1..=n_gpus).filter(|t| n_gpus.is_multiple_of(*t)).collect()
}

/// The smallest local (split) GEMM dimension at TP degree `t`.
fn local_gemm_dim(s: &ModelShape, t: usize) -> usize {
    s.d_ff.min(s.d_model) / t
}

/// Choose the tensor-parallel degree, **capacity-first** (Megatron practice): the
/// *smallest* degree that makes the model fit — TP has real communication cost, so
/// it is used to fit the model, not to chase throughput (data/pipeline parallelism
/// do that). Among fitting degrees we prefer the smallest that also keeps the local
/// GEMMs at/above the efficient tile (`gemm_min_dim`); if memory forces a degree
/// that shrinks GEMMs below the tile, that is reported. `predicted_secs` is the
/// cost model's `T_local + T_comm + T_sync` estimate for the chosen degree.
pub fn plan_tp(hw: &Hardware, s: &ModelShape) -> TpPlan {
    let degrees = candidate_degrees(hw.n_gpus);
    let secs = |t: usize| tp_step_secs(hw, s, t);
    let Some(smallest_fit) = degrees.iter().copied().find(|&t| fits(hw, s, t)) else {
        let t = *degrees.last().unwrap();
        return TpPlan { degree: t, predicted_secs: secs(t), fits: false, note: "model does not fit even at max TP" };
    };
    let note = if smallest_fit == 1 {
        "fits on one GPU; no tensor parallelism needed"
    } else if local_gemm_dim(s, smallest_fit) < hw.gemm_min_dim {
        "TP forced by memory, and it shrinks local GEMMs below the efficient tile"
    } else {
        "smallest TP that fits, keeping local GEMMs large"
    };
    TpPlan { degree: smallest_fit, predicted_secs: secs(smallest_fit), fits: true, note }
}

// ---- parallel arrangement of a mixture-of-experts model over a cluster ------

/// One interconnect tier: what a collective over it achieves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Link {
    /// Bus bandwidth a large collective reaches (bytes/s, the nccl-tests convention).
    pub bytes_per_s: f64,
    /// Time of a small collective (s).
    pub latency_s: f64,
}

/// A cluster as measured: identical nodes of identical devices, a fast tier
/// inside a node and a slower one between nodes. Every field is a measured
/// ceiling (a roofline probe, a collectives run), not a datasheet value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cluster {
    pub nodes: usize,
    pub gpus_per_node: usize,
    /// Memory a rank may plan for (bytes): the device's, less what the runtime keeps.
    pub mem_bytes: u64,
    /// Sustained dense GEMM rate per device (FLOP/s) in the compute precision.
    pub flops: f64,
    /// Sustained device-memory read bandwidth (bytes/s).
    pub hbm_bytes_per_s: f64,
    /// The local-dimension below which GEMM efficiency falls off (the kernel's tile).
    pub gemm_min_dim: usize,
    pub intra: Link,
    pub inter: Link,
}

impl Cluster {
    pub fn gpus(&self) -> usize {
        self.nodes * self.gpus_per_node
    }

    /// The link a group of ranks communicates over: the fast tier when every
    /// member is on one node (ranks fill nodes in order), the slow one otherwise.
    pub fn link(&self, group: &[usize]) -> Link {
        let node = |r: usize| r / self.gpus_per_node.max(1);
        if group.iter().all(|&r| node(r) == node(group[0])) { self.intra } else { self.inter }
    }
}

/// The parts of a mixture-of-experts transformer that decide its placement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoeShape {
    pub layers: usize,
    pub d_model: usize,
    /// Parameters every token uses and every replica holds: attention, shared
    /// experts, routers, norms, embeddings and head.
    pub dense_params: u64,
    /// Parameters of all routed experts of all layers together.
    pub expert_params: u64,
    /// Routed experts per layer, and how many a token selects.
    pub experts: usize,
    pub active_experts: usize,
    /// Parameters a token touches (dense plus its selected experts).
    pub active_params: u64,
    /// Parameters of lookup tables a token reads a few rows of (n-gram memory
    /// such as Engram): held row-sharded over every rank, never multiplied.
    pub table_params: u64,
    /// Bytes one table parameter occupies as stored.
    pub table_bytes: f64,
    /// Bytes one parameter occupies as stored for execution (packed codes and scales included).
    pub weight_bytes: f64,
    /// Bytes of an activation element on the wire (2 for bf16).
    pub act_elem_bytes: f64,
}

/// What the arrangement runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Workload {
    /// A training step over `tokens` tokens. `state_bytes` per trainable
    /// parameter: gradient plus optimizer state plus master weights (e.g. 16 for
    /// Adam with fp32 master and moments over bf16 gradients); `trainable` of
    /// the parameters are trained (all for full training, adapters only for
    /// LoRA); `zero` shards that state over the data(-parallel) replicas;
    /// `act_bytes_per_token_layer` is what the backward keeps per token and
    /// layer; `microbatches` feed the pipeline.
    Train { tokens: usize, trainable: f64, state_bytes: f64, zero: bool, act_bytes_per_token_layer: f64, microbatches: usize },
    /// A serving step: `tokens` tokens in flight and the cache of `sequences`
    /// sequences of `context` tokens at `kv_bytes_per_token` (all layers).
    Serve { tokens: usize, sequences: usize, context: usize, kv_bytes_per_token: f64 },
}

/// Where a step's time goes, in seconds, before any overlap.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepCost {
    pub compute: f64,
    pub tp_comm: f64,
    pub ep_comm: f64,
    pub cp_comm: f64,
    pub pp_comm: f64,
    pub pp_bubble: f64,
    pub dp_comm: f64,
}

impl StepCost {
    pub fn total(&self) -> f64 {
        self.compute + self.tp_comm + self.ep_comm + self.cp_comm + self.pp_comm + self.pp_bubble + self.dp_comm
    }
}

/// One arrangement and what it costs.
#[derive(Clone, Debug, PartialEq)]
pub struct Arrangement {
    pub grid: Grid,
    /// Bytes the fullest rank holds: weights, training state, activations or cache.
    pub rank_bytes: u64,
    pub fits: bool,
    pub cost: StepCost,
}

fn divisors(n: usize) -> impl Iterator<Item = usize> {
    (1..=n).filter(move |d| n.is_multiple_of(*d))
}

/// Bytes the fullest rank of `g` holds for `m` under `w`.
pub fn rank_bytes(g: &Grid, m: &MoeShape, w: &Workload) -> u64 {
    let slice = (g.tp * g.pp) as f64; // tensor and pipeline split every weight
    let dense = m.dense_params as f64 / slice;
    let expert = m.expert_params as f64 / slice / g.ep as f64;
    let tables = m.table_params as f64 / g.world_size() as f64;
    let weights = (dense + expert) * m.weight_bytes + tables * m.table_bytes;
    let extra = match *w {
        Workload::Train { tokens, trainable, state_bytes, zero, act_bytes_per_token_layer, microbatches } => {
            // Dense state replicates over dp*cp replicas, expert state over the expert replicas; ZeRO shards each over its replicas.
            let dense_share = if zero { (g.dp * g.cp) as f64 } else { 1.0 };
            let expert_share = if zero { (g.dp * g.cp / g.ep) as f64 } else { 1.0 };
            let state = trainable * state_bytes * (dense / dense_share + expert / expert_share + tables);
            // The tokens of one replica, split by context parallelism; a pipeline stage keeps
            // its layers' activations for as many microbatches as are in flight (at most pp).
            let per_replica = tokens as f64 / (g.dp * g.cp) as f64;
            let in_flight = (g.pp.min(microbatches.max(1))) as f64 / microbatches.max(1) as f64;
            let acts = per_replica * in_flight * (m.layers as f64 / g.pp as f64) * act_bytes_per_token_layer / g.tp as f64;
            state + acts
        }
        Workload::Serve { sequences, context, kv_bytes_per_token, .. } => {
            // The cache of a replica's sequences, split by context and pipeline (layers).
            sequences as f64 / g.dp as f64 * context as f64 * kv_bytes_per_token / (g.cp * g.pp) as f64
        }
    };
    (weights + extra).ceil() as u64
}

/// The cost model of one step of `w` arranged as `g` on `c`.
pub fn step_cost(c: &Cluster, g: &Grid, m: &MoeShape, w: &Workload) -> StepCost {
    let (tokens, train) = match *w {
        Workload::Train { tokens, .. } => (tokens, true),
        Workload::Serve { tokens, .. } => (tokens, false),
    };
    let passes = if train { 3.0 } else { 1.0 }; // a backward is two forwards of GEMM work
    let world = g.world_size() as f64;
    let local_dim = m.d_model / g.tp;
    let eff = gemm_efficiency(c.gemm_min_dim, local_dim);
    let flop_time = passes * 2.0 * m.active_params as f64 * tokens as f64 / (world * c.flops * eff);
    // A step reads every weight its tokens touch at least once per pass: the rank's dense slice and the
    // share of its experts that the tokens routed through its expert group select.
    let group_tokens = tokens as f64 / (g.dp * g.cp) as f64 * g.ep as f64;
    let touched = 1.0 - (1.0 - m.active_experts as f64 / m.experts as f64).powf(group_tokens);
    let slice = (g.tp * g.pp) as f64;
    let read = (m.dense_params as f64 / slice + m.expert_params as f64 / slice / g.ep as f64 * touched) * m.weight_bytes;
    let read_time = passes * read / c.hbm_bytes_per_s;
    let compute = flop_time.max(read_time);
    // Tokens one rank's slice of the model sees per step.
    let rank_tokens = tokens as f64 / (g.dp * g.cp) as f64;
    let layers = m.layers as f64 / g.pp as f64;
    let msg = rank_tokens * m.d_model as f64 * m.act_elem_bytes;
    let comm_passes = if train { 2.0 } else { 1.0 };
    let ring = |n: usize, bytes: f64, l: Link| if n <= 1 { 0.0 } else { 2.0 * (n as f64 - 1.0) / n as f64 * bytes / l.bytes_per_s + l.latency_s };
    let a2a = |n: usize, bytes: f64, l: Link| if n <= 1 { 0.0 } else { (n as f64 - 1.0) / n as f64 * bytes / l.bytes_per_s + l.latency_s };
    let groups = |f: &dyn Fn(usize) -> Vec<usize>| (0..g.world_size()).map(|r| c.link(&f(r))).fold(c.intra, |a, b| if b.bytes_per_s < a.bytes_per_s { b } else { a });
    // Tensor parallelism: two all-reduces of the slice's activations per layer and pass.
    let tp_link = groups(&|r| g.tp_group(r));
    let tp_comm = comm_passes * layers * 2.0 * ring(g.tp, msg, tp_link);
    // Expert parallelism: every MoE layer sends each token to its selected experts and back.
    let ep_link = groups(&|r| g.ep_group(r));
    let ep_comm = comm_passes * layers * 2.0 * a2a(g.ep, msg * m.active_experts as f64, ep_link);
    // Context parallelism: each layer gathers the other shards' keys and values (one all-gather of the slice).
    let cp_link = groups(&|r| g.cp_group(r));
    let cp_comm = comm_passes * layers * ring(g.cp, msg, cp_link) / 2.0;
    // Pipeline: each stage boundary passes the slice's activations on (and the gradients back).
    let pp_link = groups(&|r| g.pp_group(r));
    let pp_comm = if g.pp > 1 { comm_passes * (msg / pp_link.bytes_per_s + pp_link.latency_s) } else { 0.0 };
    // Pipeline: the bubble idles (pp-1) of (microbatches + pp - 1) slots.
    let pp_bubble = match *w {
        Workload::Train { microbatches, .. } if g.pp > 1 => (compute + tp_comm + ep_comm + cp_comm) * (g.pp - 1) as f64 / microbatches.max(1) as f64,
        _ => 0.0,
    };
    // Data parallelism: dense gradients reduce over dp*cp replicas, expert ones over the expert replicas.
    let dp_comm = match *w {
        Workload::Train { trainable, .. } => {
            let grad = |params: f64| trainable * params / (g.tp * g.pp) as f64 * m.act_elem_bytes;
            let dense_link = groups(&|r| g.dp_group(r));
            let edp_link = groups(&|r| g.edp_group(r));
            ring(g.dp * g.cp, grad(m.dense_params as f64), dense_link) + ring(g.dp * g.cp / g.ep, grad(m.expert_params as f64 / g.ep as f64), edp_link)
        }
        Workload::Serve { .. } => 0.0,
    };
    StepCost { compute, tp_comm, ep_comm, cp_comm, pp_comm, pp_bubble, dp_comm }
}

/// Every arrangement of the cluster's devices for `m` under `w`, fitting ones
/// first and each group by predicted step time. Tensor parallelism stays
/// within a node (it communicates every layer); context parallelism is
/// considered only for serving or for training with more tokens per replica
/// than one rank can hold. An empty `fits` prefix means no arrangement of
/// this cluster fits: the first entry is then the one that comes closest,
/// so a caller can refuse before allocating anything and say by how much.
pub fn plan_moe(c: &Cluster, m: &MoeShape, w: &Workload) -> Vec<Arrangement> {
    let world = c.gpus();
    let mut out = Vec::new();
    for tp in divisors(world).filter(|&t| t <= c.gpus_per_node && m.d_model.is_multiple_of(t)) {
        for cp in divisors(world / tp) {
            for pp in divisors(world / (tp * cp)).filter(|&p| m.layers.is_multiple_of(p) || p == 1) {
                let dp = world / (tp * cp * pp);
                for ep in divisors(dp * cp).filter(|&e| m.experts.is_multiple_of(e)) {
                    let g = Grid::new(tp, pp, dp).with_cp(cp).with_ep(ep);
                    let rank_bytes = rank_bytes(&g, m, w);
                    out.push(Arrangement { grid: g, rank_bytes, fits: rank_bytes <= c.mem_bytes, cost: step_cost(c, &g, m, w) });
                }
            }
        }
    }
    out.sort_by(|a, b| b.fits.cmp(&a.fits).then(if a.fits { a.cost.total().total_cmp(&b.cost.total()) } else { a.rank_bytes.cmp(&b.rank_bytes) }));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape() -> ModelShape {
        ModelShape { tokens: 4096, d_model: 4096, d_ff: 16384, n_layers: 32, state_bytes: 40 << 30, act_bytes: 4 << 30 }
    }

    // PCIe-like: low bandwidth, high latency (this box). Model fits at TP=1.
    fn pcie() -> Hardware {
        Hardware { n_gpus: 8, mem_bytes: 80 << 30, peak_flops: 1e13, link_bytes_per_s: 6e9, link_latency_s: 20e-6, gemm_min_dim: 128 }
    }
    // NVLink-like: high bandwidth, low latency.
    fn nvlink() -> Hardware {
        Hardware { n_gpus: 8, mem_bytes: 80 << 30, peak_flops: 1e14, link_bytes_per_s: 3e11, link_latency_s: 1e-6, gemm_min_dim: 128 }
    }

    // ---- selection: capacity-first (smallest TP that fits) ----

    #[test]
    fn fits_on_one_gpu_uses_no_tp() {
        // The shape fits at TP=1 on 80 GB cards -> TP=1, regardless of the link.
        assert!(fits(&pcie(), &shape(), 1));
        assert_eq!(plan_tp(&pcie(), &shape()).degree, 1);
        assert_eq!(plan_tp(&nvlink(), &shape()).degree, 1, "TP is capacity-first, not a throughput knob");
    }

    #[test]
    fn memory_pressure_forces_minimum_tp() {
        // State does not fit at TP=1 (42 GB) but fits at TP=2 (22 GB) on 24 GB cards.
        let mut hw = pcie();
        hw.mem_bytes = 24 << 30;
        let mut s = shape();
        s.state_bytes = 40 << 30;
        s.act_bytes = 2 << 30;
        assert!(!fits(&hw, &s, 1), "sanity: does not fit at TP=1");
        let p = plan_tp(&hw, &s);
        assert!(p.fits, "must find a fitting degree: {p:?}");
        assert_eq!(p.degree, 2, "smallest TP that fits: {p:?}");
    }

    #[test]
    fn reports_when_memory_forces_inefficient_gemms() {
        // Small dims + tight memory: the smallest fitting TP shrinks the GEMM
        // below the tile, and the plan says so.
        let mut hw = pcie();
        hw.mem_bytes = 8 << 30;
        hw.gemm_min_dim = 128;
        let mut s = shape();
        s.d_model = 256;
        s.d_ff = 256;
        s.state_bytes = 24 << 30; // fits only at t>=4 (6 GB) => local dim 256/4=64 < 128
        s.act_bytes = 1 << 30;
        let p = plan_tp(&hw, &s);
        assert!(p.fits && p.degree >= 4, "{p:?}");
        assert!(p.note.contains("shrinks local GEMMs"), "should flag inefficiency: {p:?}");
    }

    #[test]
    fn does_not_fit_reports_warning() {
        let mut hw = pcie();
        hw.mem_bytes = 1 << 30; // nothing fits
        let p = plan_tp(&hw, &shape());
        assert!(!p.fits);
        assert_eq!(p.degree, hw.n_gpus, "falls back to max TP");
    }

    // ---- cost model: the T_local ↓ / T_comm ↑ tradeoff the degree selection abstracts over ----

    /// Spec: a training step is a forward and a backward whose GEMMs form both
    /// the input and the weight gradient, twice the forward's FLOPs: three
    /// forwards of compute. At TP 1 there is no communication, so the step is
    /// exactly that.
    #[test]
    fn a_step_costs_a_forward_and_a_backward_of_twice_its_flops() {
        let s = shape();
        let hw = pcie();
        let (m, d, ff) = (s.tokens as f64, s.d_model as f64, s.d_ff as f64);
        let forward = s.n_layers as f64 * (2.0 * (2.0 * m * d * ff) + 4.0 * (2.0 * m * d * d)) / hw.peak_flops;
        let step = tp_step_secs(&hw, &s, 1);
        assert!((step / forward - 3.0).abs() < 1e-12, "step {step} s is {:.3} forwards, not 3", step / forward);
    }

    #[test]
    fn more_tp_cuts_compute_but_adds_communication() {
        // Isolate the two terms by comparing a zero-comm ideal to the real link.
        let s = shape();
        let free = Hardware { link_bytes_per_s: f64::INFINITY, link_latency_s: 0.0, ..pcie() };
        // With free communication, more TP is strictly faster (pure compute split).
        assert!(tp_step_secs(&free, &s, 2) < tp_step_secs(&free, &s, 1));
        assert!(tp_step_secs(&free, &s, 4) < tp_step_secs(&free, &s, 2));
        // A slow link adds a positive communication cost at every TP>1.
        assert!(tp_step_secs(&pcie(), &s, 2) > tp_step_secs(&free, &s, 2), "PCIe adds comm over the ideal");
    }

    #[test]
    fn slow_high_latency_link_can_make_tp_slower_than_single() {
        // A comm-heavy regime (tiny compute, high per-collective latency) where
        // splitting is a net loss — the cost model captures it even though the
        // capacity planner would still pick TP=1 here because it fits.
        let hw = Hardware { peak_flops: 1e14, link_bytes_per_s: 1e8, link_latency_s: 5e-3, ..pcie() };
        let small = ModelShape { tokens: 256, d_model: 512, d_ff: 1024, n_layers: 8, state_bytes: 1 << 30, act_bytes: 1 << 28 };
        assert!(tp_step_secs(&hw, &small, 2) > tp_step_secs(&hw, &small, 1), "comm should dominate here");
    }

    // ---- the mixture-of-experts arrangement ----

    /// Two A100 tiers as measured on the reference cluster (rounded): NVLink in a
    /// node, two HDR InfiniBand links between nodes.
    fn a100(nodes: usize) -> Cluster {
        Cluster {
            nodes,
            gpus_per_node: 4,
            mem_bytes: 72 << 30,
            flops: 2.8e14,
            hbm_bytes_per_s: 1.76e12,
            gemm_min_dim: 128,
            intra: Link { bytes_per_s: 2.1e11, latency_s: 17e-6 },
            inter: Link { bytes_per_s: 4.6e10, latency_s: 30e-6 },
        }
    }

    /// A model shaped like DeepSeek V4.1 Flash: 543.6B routed expert parameters,
    /// 8B dense, 384 experts of which 6 are active, stored as packed fp4 experts
    /// (about 0.53 bytes a parameter with scales), and 196.6B fp8 Engram table
    /// parameters.
    fn v41() -> MoeShape {
        MoeShape {
            layers: 40,
            d_model: 5120,
            dense_params: 8_000_000_000,
            expert_params: 543_581_798_400,
            experts: 384,
            active_experts: 6,
            active_params: 16_000_000_000,
            table_params: 196_613_849_600,
            table_bytes: 1.0,
            weight_bytes: 0.53,
            act_elem_bytes: 2.0,
        }
    }

    fn serve() -> Workload {
        Workload::Serve { tokens: 256, sequences: 64, context: 8192, kv_bytes_per_token: 890.0 }
    }

    #[test]
    fn a_group_on_one_node_uses_the_fast_tier() {
        let c = a100(2);
        assert_eq!(c.link(&[0, 1, 2, 3]), c.intra);
        assert_eq!(c.link(&[2, 3, 4, 5]), c.inter);
        assert_eq!(c.link(&[4]), c.intra);
    }

    #[test]
    fn a_model_too_large_for_the_cluster_is_refused_with_the_closest_arrangement() {
        // One node of four 72 GiB ranks holds 288 GiB; packed experts and dense weights are about 272 GiB and the
        // tables another 183 GiB, so nothing fits; the closest arrangement shards the most.
        let plans = plan_moe(&a100(1), &v41(), &serve());
        assert!(!plans.is_empty());
        assert!(!plans[0].fits, "{:?}", plans[0]);
        assert!(plans.iter().all(|p| p.rank_bytes >= plans[0].rank_bytes), "the first is the closest");
        assert_eq!(plans[0].grid.world_size(), 4);
    }

    #[test]
    fn the_expert_banks_are_partitioned_and_tensor_parallelism_stays_inside_a_node() {
        let c = a100(4);
        let plans = plan_moe(&c, &v41(), &serve());
        let best = &plans[0];
        assert!(best.fits, "{best:?}");
        // 288 GB of packed experts in at most 72 GiB less the table and dense shares: the bank must be split at
        // least 5 ways, so by 8 or 16 on 16 ranks, whether by expert, tensor or pipeline parallelism.
        assert!(best.grid.tp * best.grid.pp * best.grid.ep >= 8, "{best:?}");
        assert!(plans.iter().all(|p| p.grid.tp <= c.gpus_per_node), "tensor parallelism never leaves a node");
        assert!(plans.iter().filter(|p| p.fits).all(|p| p.grid.tp * p.grid.pp * p.grid.ep >= 8));
    }

    /// Decoding a few tokens is bound by reading weights, not by multiplying them: the step costs the
    /// weight read, so doubling a small batch costs almost nothing.
    #[test]
    fn a_small_decode_batch_costs_its_weight_read() {
        let c = a100(4);
        let g = Grid::new(1, 1, 16).with_ep(16);
        let at = |tokens| step_cost(&c, &g, &v41(), &Workload::Serve { tokens, sequences: tokens, context: 4096, kv_bytes_per_token: 890.0 }).compute;
        let (one, two) = (at(64), at(128));
        assert!(two < 1.5 * one, "{one} -> {two}");
    }

    #[test]
    fn a_slower_fabric_between_nodes_never_makes_a_plan_cheaper() {
        let mut slow = a100(4);
        slow.inter.bytes_per_s /= 10.0;
        let (fast_plans, slow_plans) = (plan_moe(&a100(4), &v41(), &serve()), plan_moe(&slow, &v41(), &serve()));
        assert!(slow_plans[0].cost.total() >= fast_plans[0].cost.total());
        // An arrangement whose expert groups stay inside nodes moves its tokens at the same cost on both fabrics.
        let g = Grid::new(1, 1, 16).with_ep(4);
        assert!(step_cost(&a100(4), &g, &v41(), &serve()).ep_comm > 0.0);
        assert_eq!(step_cost(&a100(4), &g, &v41(), &serve()).ep_comm, step_cost(&slow, &g, &v41(), &serve()).ep_comm);
    }

    #[test]
    fn zero_shards_training_state_over_the_replicas() {
        let w = |zero| Workload::Train { tokens: 65536, trainable: 1.0, state_bytes: 16.0, zero, act_bytes_per_token_layer: 0.0, microbatches: 8 };
        let g = Grid::new(1, 1, 8).with_ep(8);
        let (plain, sharded) = (rank_bytes(&g, &v41(), &w(false)), rank_bytes(&g, &v41(), &w(true)));
        assert!(sharded < plain);
        // Expert state is already split by ep = dp, so only the dense state shrinks, by dp.
        let dense_state = 16.0 * v41().dense_params as f64;
        assert!(((plain - sharded) as f64 - dense_state * 7.0 / 8.0).abs() / dense_state < 1e-6);
    }
}
