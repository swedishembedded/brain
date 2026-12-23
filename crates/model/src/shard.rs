// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Generic layer sharding across devices - the ONE home for "split a layered
//! model's layers into contiguous per-device stages", for every model crate.
//!
//! # Layering
//!
//! This is infrastructure, not a model. `crates/model` depends only on
//! `gpu-core`/`checkpoint`/`kernels`/`paramstore`/`optim`/`data` - no model
//! family - so `qwen3`, `omni` and anything added later depend DOWN onto this
//! and supply a small adapter each. Nothing here knows what a Qwen or an Omni
//! is, how many cards the box has, or whether they are the same size.
//!
//! The neighbouring pieces, and why they are not this:
//! * `residency` decides POLICY over devices and bytes - budgets, placement,
//!   eviction, multi-device claims. It deliberately has no model concepts at
//!   all (no layers, no weights), which is what keeps it unit-testable
//!   without a GPU. It is the consumer of a plan, not the maker of one.
//! * `paramstore::upload` moves the bytes once a plan exists (bounded
//!   disk→VRAM streaming).
//! * A model crate's own `shard.rs` (e.g. `qwen3`) is an ADAPTER - a
//!   [`Shardable`] impl or a per-layer byte cost - never a second copy of the
//!   partitioning logic.
//!
//! # Two planners, two questions
//!
//! * [`plan_balanced`] over [`ShardCost`] - "which split is most even?", in
//!   an abstract unit, for the training [`Pipeline`] below, where the cards
//!   are assumed interchangeable.
//! * [`plan_by_capacity`]/[`plan_fewest_devices`] over [`LayerBytes`] -
//!   "does this fit, and where?", in real bytes against each device's real
//!   capacity. This is what a resident model loading real weights needs, and
//!   it handles any device count, unequal VRAM, and honest infeasibility.
//!
//! # Two executors, resident and streamed
//!
//! [`Pipeline`] runs a [`Shardable`] model whose stages are BUILT and stay
//! resident. [`StreamPlan`] is placement alone, for a model whose layers are
//! visited one at a time because no card can hold a stage of it - it asks
//! nothing of the model but a layer count and a cost, and answers only "which
//! card runs which layers". Both cut with [`plan_balanced`]; both carry only
//! the residual across a cut, host-staged.
//!
//! # Pipeline-parallel training (the rest of this file)
//!
//! A model's decoder layers are split into contiguous ranges — one **stage** per
//! GPU — so a model whose weights exceed a single card fits across several. The
//! only tensor crossing a stage boundary is the residual stream (one
//! `[b·t·d_model]` slab): forward carries it host-staged from stage *i* to *i+1*,
//! backward carries its gradient back. This traffic is tiny and **the same size
//! at every possible cut** (the residual width is uniform), so where to cut is
//! purely a *load-balancing* choice, not a transfer-minimising one — [`plan_balanced`]
//! places the cuts to balance per-stage memory (the embed and head stages carry
//! the big embedding / lm_head, so they get fewer layers), which both maximises
//! the model size that fits and evens out the pipeline.
//!
//! The seam a model must expose is small ([`Shardable`]); the orchestration,
//! optimiser (fused host AdamW over the stages' disjoint params, plus summed
//! gradients for any replicated/tied weight), and placement are all generic here.

use std::cell::RefCell;
use std::collections::HashMap;

use gpu_core::select::Dtype;

use backend_cpu::par;

use crate::pipesched::PipelineSchedule;
use crate::training::TokenObjectives;
use crate::{Model, OffDeviceState};

/// One pipeline stage: a contiguous layer range `[start, end)` plus whether it
/// owns the token embedding (stage 0) and/or the final-norm+lm_head+loss (last
/// stage), and which physical GPU it runs on. [`Shard::whole`] is the entire
/// model on GPU 0 — the single-device path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shard {
    pub start: usize,
    pub end: usize,
    pub embed: bool,
    pub head: bool,
    pub gpu_index: usize,
}

impl Shard {
    /// Placement wildcard: "wherever the ambient device selection lands".
    /// [`Shard::whole`] uses it so single-device construction keeps following
    /// `--device` / scoped placement; an explicit index pins that canonical
    /// physical card (see `gpu_core::devices`).
    pub const ANY_GPU: usize = usize::MAX;

    pub fn whole(n_layers: usize) -> Shard {
        Shard { start: 0, end: n_layers, embed: true, head: true, gpu_index: Shard::ANY_GPU }
    }
    pub fn owns(&self, l: usize) -> bool {
        l >= self.start && l < self.end
    }
    pub fn is_whole(&self, n_layers: usize) -> bool {
        self.start == 0 && self.end == n_layers && self.embed && self.head
    }
}

/// A model's per-stage cost model, in a single arbitrary unit (parameter count
/// works well — sharding balances *memory* to maximise the model size that fits).
pub struct ShardCost {
    pub n_layers: usize,
    /// Cost of one decoder layer.
    pub per_layer: f64,
    /// Extra cost carried by the embed stage (token/positional embedding weights).
    pub embed: f64,
    /// Extra cost carried by the head stage (final norm + lm_head).
    pub head: f64,
    /// f32 words transferred across each cut (`b·t·d_model`).
    pub boundary_words: usize,
}

/// The shards of a training run laid out over `cards` devices, for any [`Shardable`] model: as few stages as the
/// machine's placement accepts (one stage when it holds the model), each stage cut by [`plan_balanced`] and homed
/// by `place`, which answers for the stages' sizes (`stage_bytes`: the device bytes a stage needs, weights, gradients,
/// optimizer state and activations) with a card each or the host as the last resort. `stages` asks for exactly that
/// many (on the ambient device when `place` says so) instead of searching. A layout that fits nowhere is refused with
/// every attempt's reason; the layout is the caller's to print, so an automatic split is never a silent one.
pub fn plan_stage_layout<M: Shardable>(
    name: &str,
    cfg: &M::Config,
    b: u32,
    t: u32,
    cards: usize,
    stages: u32,
    stage_bytes: impl Fn(&Shard) -> u64,
    place: impl Fn(&[gpu_core::devices::Need]) -> Result<Vec<gpu_core::devices::Home>, String>,
) -> Result<Vec<Shard>, String> {
    use gpu_core::devices::{Home, Need};
    let cost = M::shard_cost(cfg, b, t);
    let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
    if stages as usize > cost.n_layers {
        return Err(format!("{name}: {stages} stage(s) asked for, the model has {} layers", cost.n_layers));
    }
    let candidates: Vec<usize> = if stages > 0 { vec![stages as usize] } else { (1..=cards.max(1).min(cost.n_layers)).collect() };
    let mut refused = Vec::new();
    // The cards first: a host with RAM to spare could home the whole model on the CPU, where a step takes hours, so a
    // layout that fits the cards wins over any plan that homes a stage on the host; the host is the last resort.
    for cards_only in [true, false] {
        for &n in &candidates {
            let mut shards = plan_balanced(&cost, &vec![Shard::ANY_GPU; n]);
            let needs: Vec<Need> = shards.iter().enumerate().map(|(i, sh)| Need::sized(if n == 1 { name.to_string() } else { format!("{name} stage {i}") }, stage_bytes(sh), 0)).collect();
            let largest = needs.iter().map(|x| x.vram).max().unwrap_or(0);
            match place(&needs) {
                Ok(homes) if cards_only && stages == 0 && homes.iter().any(|h| matches!(h, Home::Cpu)) => {
                    refused.push(format!("{n} stage(s) of up to {:.1} GiB: no card holds a stage", gib(largest)));
                }
                Ok(homes) => {
                    for (sh, home) in shards.iter_mut().zip(homes) {
                        sh.gpu_index = match home {
                            Home::Gpu(card) => card as usize,
                            Home::Cpu => Shard::ANY_GPU,
                        };
                    }
                    return Ok(shards);
                }
                Err(why) => refused.push(format!("{n} stage(s) of up to {:.1} GiB: {why}", gib(largest))),
            }
        }
        if !cards_only || stages > 0 {
            break;
        }
        refused.clear();
    }
    Err(format!("{name} does not fit {} card(s): {}", cards.max(1), refused.join("; ")))
}

/// The seam a model exposes so the generic [`Pipeline`] can shard it. Everything
/// else (forward/backward orchestration, the optimiser, cut placement) is generic.
pub trait Shardable: Model + Send {
    /// Cost model for placing the cuts (see [`plan_balanced`]).
    fn shard_cost(cfg: &Self::Config, b: u32, t: u32) -> ShardCost;
    /// Build one stage: only `shard`'s layers (and endpoint weights) are allocated.
    fn new_shard(cfg: Self::Config, b: u32, t: u32, init: &HashMap<String, Vec<f32>>, shard: Shard) -> Self
    where
        Self: Sized;
    /// Build one stage from any tensor source, its frozen base linears held
    /// at storage tier `dt` (a LoRA build's base; everything else stays
    /// fp32). The default reads the stage's weights out of `init` into a host
    /// map and builds through [`Shardable::new_shard`], so it serves fp32
    /// only; a model that streams from the source and supports a reduced
    /// tier overrides it.
    fn new_shard_from(cfg: Self::Config, b: u32, t: u32, init: &dyn checkpoint::TensorSource, shard: Shard, dt: Dtype) -> Self
    where
        Self: Sized,
    {
        assert_eq!(dt, Dtype::F32, "{}: no {dt:?} weight tier", std::any::type_name::<Self>());
        let mut all = HashMap::new();
        for (name, _) in crate::ModelConfig::param_list(&cfg) {
            init.with_tensor(&name, &mut |data| {
                all.insert(name.clone(), data.to_vec());
            });
        }
        Self::new_shard(cfg, b, t, &all, shard)
    }
    /// Write the whole trained model, gathered from the stages in pipeline order, to `path` as the file
    /// [`Model::save`] writes for one device. A family that can reassemble its stages overrides this; the default
    /// refuses, since a pipeline holds one slice per stage.
    fn save_stages(_stages: &[Self], _path: &str) -> Result<(), String>
    where
        Self: Sized,
    {
        Err("a pipeline holds one slice per stage and this model cannot reassemble them: save the trained parameters (an adapter) instead of a whole checkpoint".to_string())
    }
    /// Weights replicated across stages (a tied embedding used by both the embed
    /// and head stages); their gradients are summed. Empty when nothing is tied.
    fn replicated_params(&self) -> Vec<String> {
        Vec::new()
    }
    /// Run this stage's forward graph; returns the loss on the head stage, `None`
    /// otherwise. The batch must already be set (via [`Model::set_batch`]).
    fn run_forward_stage(&self) -> Option<f32>;
    /// Run this stage's backward graph. Consumes `dres[end]` (set by the next
    /// stage via [`Shardable::write_out_dres`]) on non-head stages.
    fn run_backward_stage(&self);
    /// Read this stage's OUTPUT residual `res[end]` (input to the next stage).
    fn read_out_res(&self) -> Vec<f32>;
    /// Write this stage's INPUT residual `res[start]` (from the previous stage).
    fn write_in_res(&self, data: &[f32]);
    /// Read this stage's INPUT-side residual grad `dres[start]` (to the previous stage).
    fn read_in_dres(&self) -> Vec<f32>;
    /// Write this stage's OUTPUT-side residual grad `dres[end]` (from the next stage).
    fn write_out_dres(&self, data: &[f32]);
}

/// Partition `cost.n_layers` layers into `gpus.len()` contiguous stages so the
/// **maximum** per-stage cost is minimised (exact DP). The embed cost lands on
/// stage 0 and the head cost on the last stage, so those stages are given fewer
/// layers — balancing memory across cards. Returns one [`Shard`] per GPU.
pub fn plan_balanced(cost: &ShardCost, gpus: &[usize]) -> Vec<Shard> {
    let l = cost.n_layers;
    let k = gpus.len();
    assert!(k >= 1, "pipeline needs >=1 stage");
    let stage_cost = |a: usize, b: usize, s: usize| -> f64 {
        let mut c = cost.per_layer * (b - a) as f64;
        if s == 0 {
            c += cost.embed;
        }
        if s == k - 1 {
            c += cost.head;
        }
        c
    };
    if k == 1 {
        return vec![Shard { start: 0, end: l, embed: true, head: true, gpu_index: gpus[0] }];
    }
    // best[s][i] = min achievable max-stage-cost covering layers [0..i) with s+1
    // stages (stage s ends at i, not yet counting the head unless s==k-1).
    let inf = f64::INFINITY;
    let mut best = vec![vec![inf; l + 1]; k];
    let mut cut = vec![vec![0usize; l + 1]; k];
    for (i, b) in best[0].iter_mut().enumerate() {
        *b = stage_cost(0, i, 0);
    }
    for s in 1..k {
        for i in 0..=l {
            for j in 0..=i {
                let cand = best[s - 1][j].max(stage_cost(j, i, s));
                if cand < best[s][i] {
                    best[s][i] = cand;
                    cut[s][i] = j;
                }
            }
        }
    }
    let mut bounds = vec![0usize; k + 1];
    bounds[k] = l;
    let mut i = l;
    for s in (1..k).rev() {
        bounds[s] = cut[s][i];
        i = bounds[s];
    }
    (0..k)
        .map(|s| Shard { start: bounds[s], end: bounds[s + 1], embed: s == 0, head: s == k - 1, gpu_index: gpus[s] })
        .collect()
}

/// A **byte-exact** per-stage cost model, for placing a model across devices
/// of DIFFERING capacity - the residency-side counterpart to [`ShardCost`].
///
/// [`ShardCost`]/[`plan_balanced`] balance an abstract unit across cards
/// *assumed to be interchangeable*: the DP minimises the maximum stage cost,
/// which is the right objective only when every device has the same capacity.
/// That is fine for the training pipeline it was written for (one box, matched
/// cards), and wrong the moment the cards differ or the question is "does this
/// even fit?" rather than "which split is most even?". A resident model
/// deciding placement from real, queried VRAM needs actual bytes and a
/// per-device ceiling, which is what this type carries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerBytes {
    /// Device bytes for each layer, in layer order. Per-layer rather than one
    /// uniform figure because real checkpoints are not uniform (a quantized
    /// layer next to an unquantized one, a shared expert on some layers only),
    /// and because a cost derived from a checkpoint's declared shapes gets
    /// this for free.
    pub per_layer: Vec<u64>,
    /// Extra bytes carried by the FIRST stage (token embedding, if it is
    /// device-resident at all - pass 0 when it is held on the host).
    pub embed: u64,
    /// Extra bytes carried by the LAST stage (final norm + lm_head).
    pub head: u64,
}

impl LayerBytes {
    /// Bytes stage `s` of `k` would occupy holding layers `[a, b)`.
    pub fn stage_bytes(&self, a: usize, b: usize, s: usize, k: usize) -> u64 {
        let mut c: u64 = self.per_layer[a..b].iter().sum();
        if s == 0 {
            c += self.embed;
        }
        if s + 1 == k {
            c += self.head;
        }
        c
    }

    /// Total device bytes across every stage - what the model costs whatever
    /// the split (the per-layer sum plus both endpoint weights).
    pub fn total(&self) -> u64 {
        self.per_layer.iter().sum::<u64>() + self.embed + self.head
    }
}

/// One placed stage: which device, and the contiguous layer range plus
/// endpoint weights it holds, with the byte total it will actually occupy
/// there. Returned by [`plan_by_capacity`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    pub shard: Shard,
    /// Device bytes this stage occupies - exactly what a caller should
    /// reserve against that device's budget.
    pub bytes: u64,
}

/// Partition `cost`'s layers into contiguous stages across `devices`
/// (`(device index, USABLE bytes)`), such that **every stage fits its own
/// device**, minimising the worst per-device *utilisation fraction* (bytes
/// used / that device's capacity).
///
/// Two properties [`plan_balanced`] does not have, both required for placing a
/// model on real hardware rather than a matched training rig:
///
/// * **Capacity is respected per device.** A 24 GB card and an 8 GB card get
///   layer counts in roughly that ratio, instead of an even split that
///   overruns the smaller one. Uneven capacity is the normal case for a box
///   that grew a second GPU, and an even split there does not merely perform
///   badly - it OOMs.
/// * **Infeasibility is reported, not papered over.** `None` means the model
///   genuinely does not fit across these devices at this precision. The
///   caller can then say so, rather than allocating until the driver refuses
///   partway through a multi-minute load.
///
/// Ties break toward earlier cuts, so the result is deterministic. `devices`
/// order is respected (stage `i` goes to `devices[i]`); pass them in the
/// order weights should flow, since the residual stream is handed along that
/// chain. A single device is the ordinary un-sharded case and is handled
/// (it just has to fit).
pub fn plan_by_capacity(cost: &LayerBytes, devices: &[(usize, u64)]) -> Option<Vec<Placement>> {
    let l = cost.per_layer.len();
    let k = devices.len();
    if k == 0 {
        return None;
    }
    // Objective: minimise the maximum utilisation fraction. Compared in
    // rationals-as-f64 - the numbers are byte counts under 2^53, so the
    // division is exact enough that a tie never silently reorders (and ties
    // break deterministically toward the earlier cut below regardless).
    let util = |a: usize, b: usize, s: usize| -> Option<f64> {
        let need = cost.stage_bytes(a, b, s, k);
        let cap = devices[s].1;
        if need > cap {
            return None; // hard infeasible for this device
        }
        Some(if cap == 0 { 0.0 } else { need as f64 / cap as f64 })
    };

    // best[s][i]: min achievable worst-utilisation covering layers [0..i)
    // with stages 0..=s, stage s ending at i.
    let inf = f64::INFINITY;
    let mut best = vec![vec![inf; l + 1]; k];
    let mut cut = vec![vec![0usize; l + 1]; k];
    for (i, b) in best[0].iter_mut().enumerate() {
        // A one-stage model must also carry the head, so stage 0 is the last
        // stage exactly when k == 1 - `util`'s `s`/`k` handles that.
        if let Some(u) = util(0, i, 0) {
            *b = u;
        }
    }
    for s in 1..k {
        for i in 0..=l {
            for j in 0..=i {
                if best[s - 1][j].is_infinite() {
                    continue;
                }
                let Some(u) = util(j, i, s) else { continue };
                let cand = best[s - 1][j].max(u);
                if cand < best[s][i] {
                    best[s][i] = cand;
                    cut[s][i] = j;
                }
            }
        }
    }
    if best[k - 1][l].is_infinite() {
        return None; // does not fit across these devices, at all
    }

    let mut bounds = vec![0usize; k + 1];
    bounds[k] = l;
    let mut i = l;
    for s in (1..k).rev() {
        bounds[s] = cut[s][i];
        i = bounds[s];
    }
    Some(
        (0..k)
            .map(|s| Placement {
                shard: Shard { start: bounds[s], end: bounds[s + 1], embed: s == 0, head: s + 1 == k, gpu_index: devices[s].0 },
                bytes: cost.stage_bytes(bounds[s], bounds[s + 1], s, k),
            })
            .collect(),
    )
}

/// [`plan_by_capacity`] over the FEWEST leading devices that fit: try one
/// device, then two, and so on, returning the first plan that works.
///
/// This is what "shard automatically across however many GPUs are available"
/// should mean - a model that fits one card should not be spread over four
/// (every extra stage adds a cross-device residual hop and strands the other
/// cards' capacity for other models), and a model that fits none of the
/// prefixes genuinely does not fit the box. Returns `None` only when even
/// ALL the devices together cannot hold it.
pub fn plan_fewest_devices(cost: &LayerBytes, devices: &[(usize, u64)]) -> Option<Vec<Placement>> {
    (1..=devices.len()).find_map(|n| plan_by_capacity(cost, &devices[..n]))
}

/// Why [`plan_by_capacity`] finds no placement of `cost` over `devices`, in bytes a caller can act on: the total
/// against the cards' sum, the largest single layer (with the embedding or head its stage must also carry) against the
/// largest card, and otherwise the contiguity of the cut (the layers fit in sum but no contiguous split of them does).
/// Meant for the `None` of the planners; it does not re-check feasibility.
pub fn infeasibility(cost: &LayerBytes, devices: &[(usize, u64)]) -> String {
    const MIB: u64 = 1 << 20;
    let cards: Vec<String> = devices.iter().map(|&(i, c)| format!("gpu{i} {} MiB", c / MIB)).collect();
    let capacity: u64 = devices.iter().map(|&(_, c)| c).sum();
    let largest_card = devices.iter().map(|&(_, c)| c).max().unwrap_or(0);
    let whole = format!("the model needs {} MiB ({} MiB of layers, {} MiB embedding, {} MiB head)", cost.total() / MIB, (cost.total() - cost.embed - cost.head) / MIB, cost.embed / MIB, cost.head / MIB);
    if devices.is_empty() {
        return format!("{whole} and no card is offered");
    }
    if cost.total() > capacity {
        return format!("{whole}, more than the {} MiB the {} card(s) offer together ({})", capacity / MIB, devices.len(), cards.join(", "));
    }
    let (worst, layer) = cost.per_layer.iter().enumerate().map(|(l, &b)| (b, l)).max().unwrap_or((0, 0));
    if worst > largest_card {
        return format!("{whole}; layer {layer} alone needs {} MiB, more than the largest card ({} MiB)", worst / MIB, largest_card / MIB);
    }
    format!("{whole}; the cards ({}) hold that in sum but no contiguous split of the layers fits them, each stage also carrying the embedding (first) or the head (last)", cards.join(", "))
}

/// The residual `words` f32 words of `buf` on `from`, handed to `to` across a stage cut: read back to the host and
/// uploaded, as [`Pipeline`] and [`StreamPlan`] carry it. An f32 round trip is lossless, so a split computes the
/// numbers of the unsplit model. The read waits for `from`'s queue, so two stages run one after the other.
pub fn carry(from: &gpu_core::Gpu, buf: &gpu_core::DeviceBuffer, words: usize, to: &gpu_core::Gpu) -> gpu_core::DeviceBuffer {
    let host = from.read(buf, words);
    let out = to.storage(words as u64);
    to.write_f32(&out, &host);
    out
}

/// Which physical card each contiguous layer range of a **streamed** model
/// runs on.
///
/// [`Pipeline`] below is the RESIDENT form of pipeline parallelism: a stage is
/// a built [`Shardable`] model that holds its own layers' weights for as long
/// as it lives. A model too large to hold even one stage resident streams
/// instead - one layer's weights uploaded, run, overwritten by the next
/// (`crates/minimaxh3`'s 33B DiT: ~2.6 GB per block at fp32 x 50 blocks, so no
/// contiguous range of it is resident on any card at any time).
///
/// Streaming and sharding are ORTHOGONAL, not alternatives: each card streams
/// its OWN block range one block at a time. What that needs from this module
/// is only the placement - which layers, which card, where the residual
/// crosses - and none of what [`Pipeline`] needs (a `Model` impl, a weight
/// map, `set_batch`, a backward). Hence this type requires nothing of the
/// model at all: a layer count, a [`ShardCost`], and the same [`plan_balanced`]
/// DP every resident consumer already trusts. That is the whole difference,
/// and the reason the streaming crates could not use [`Pipeline`] (both
/// `ltxv::shard` and `minimaxmusic3::dit_shard` record in their own docs that
/// `Pipeline<TheirDiT>` type-checks but is not a usable entry point).
///
/// The contract for the model crate:
///
/// * Open ONE device per stage, inside [`StreamPlan::open_stage`], ONCE -
///   never per step. Every `Gpu` built under that scope binds the stage's card
///   (`gpu_core::devices::with_gpu` is thread-local and race-free).
/// * Carry only the residual across a cut, host-staged (read it back on stage
///   `i`, upload it on stage `i+1`) - the same single tensor and the same
///   host staging [`Pipeline::forward`] uses, for the same reason: it is the
///   only cross-stage value, and its size is identical at every possible cut.
///   An f32 host round trip is lossless, so a split plan computes bit-identical
///   numbers to the unsplit one; only the placement changes.
/// * Keep the streaming discipline WITHIN a stage. More cards must mean less
///   resident per card, never "there is room now, load everything".
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamPlan {
    stages: Vec<Shard>,
}

/// Opt out of streaming multi-GPU placement without changing any code path:
/// [`set_stream_shard`]`(false)` (the CLI's `--no-stream-shard`) forces [`StreamPlan::auto`] to resolve a single
/// stage. Deliberately an opt-OUT - a split plan is bit-identical to the
/// unsplit one (see [`StreamPlan`]'s contract), so using the cards the box has
/// is the right default, and the handle exists for bisecting a suspected
/// driver problem or for leaving a card free for another process.
pub fn stream_shard_enabled() -> bool {
    !NO_STREAM_SHARD.load(std::sync::atomic::Ordering::Relaxed)
}

static NO_STREAM_SHARD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a streaming checkpoint may split over the cards of the device set (`true`, the default) or keeps one stage.
/// Process-wide; takes effect for plans resolved after. Never read from the environment.
pub fn set_stream_shard(on: bool) {
    NO_STREAM_SHARD.store(!on, std::sync::atomic::Ordering::Relaxed);
}

impl StreamPlan {
    /// One stage covering every layer, on the ambient device selection - byte
    /// for byte the un-sharded path, and what every CPU-backend, single-card
    /// and explicitly-pinned run resolves to.
    pub fn single(n_layers: usize) -> StreamPlan {
        StreamPlan { stages: vec![Shard::whole(n_layers)] }
    }

    /// One stage per entry of `gpus`, cut by [`plan_balanced`].
    ///
    /// The stage count is clamped to the layer count: a device opened for a
    /// stage with no layers costs a real wgpu device and a real allocator pool
    /// and buys nothing, so more cards than layers uses only the leading ones.
    /// An empty `gpus` is [`Self::single`].
    pub fn balanced(cost: &ShardCost, gpus: &[usize]) -> StreamPlan {
        let k = gpus.len().min(cost.n_layers.max(1));
        if k <= 1 {
            let stages = match gpus.first() {
                Some(&g) => vec![Shard { start: 0, end: cost.n_layers, embed: true, head: true, gpu_index: g }],
                None => return StreamPlan::single(cost.n_layers),
            };
            return StreamPlan { stages };
        }
        StreamPlan { stages: plan_balanced(cost, &gpus[..k]) }
    }

    /// The plan for this machine as it is actually allowed to be used right
    /// now: every card in the `--device`/`BRAIN_DEVICE` schedulable set, cut
    /// by [`plan_balanced`].
    ///
    /// `device` is a model crate's own per-call device token (the
    /// `--device`-shaped string `gpu_core::Gpu::open` takes: `"cpu"`,
    /// `"gpu"`, `"gpu1"`, `"vulkan"`, ...), or `None` to inherit the ambient
    /// selection. It is RESOLVED through the same grammar `--device` itself
    /// uses rather than treated as an opaque "the caller named something, do
    /// not split": `"gpu1"` names one card and must not be spread over two,
    /// but `"gpu"` and `"vulkan"` name a backend and every card behind it, and
    /// collapsing those to a single card is exactly the bug this type exists
    /// to remove (a generation that asked for "the GPUs" running on card 0
    /// while card 1 sits at zero).
    ///
    /// Resolves [`Self::single`] on a CPU-backend run, with fewer than two
    /// schedulable cards, and under [`stream_shard_enabled`]'s opt-out.
    ///
    /// The first stage lands on whatever card is already selected on this
    /// thread (`current_gpu()`) when that card is in the set, so a run inside
    /// a residency executor's `with_gpu` lane keeps its assigned card as stage
    /// 0 and borrows the others rather than silently relocating - the same
    /// rule `ltxv::devplan`/`minimaxmusic3::devplan` already apply to their
    /// CFG split.
    pub fn auto(cost: &ShardCost, device: Option<&str>) -> StreamPlan {
        if !stream_shard_enabled() {
            return StreamPlan::single(cost.n_layers);
        }
        Self::auto_over(cost, &compute_set(device))
    }

    /// [`Self::auto`] over an already resolved selection (the shard opt-out aside).
    fn auto_over(cost: &ShardCost, set: &gpu_core::devices::ComputeSet) -> StreamPlan {
        let gpus = schedulable_gpus(set);
        if gpus.len() < 2 {
            return StreamPlan::single(cost.n_layers);
        }
        StreamPlan::balanced(cost, &gpus)
    }

    /// Resident placement: every layer HELD on a card for the plan's life,
    /// split over the fewest of `cards` (`(canonical index, usable bytes)`)
    /// that hold it ([`plan_fewest_devices`]). `None` when no combination of
    /// them does - the caller then streams, or refuses, rather than
    /// allocating until the driver says no.
    pub fn fit(cost: &LayerBytes, cards: &[(usize, u64)]) -> Option<StreamPlan> {
        plan_fewest_devices(cost, cards).map(|placed| StreamPlan { stages: placed.into_iter().map(|p| p.shard).collect() })
    }

    /// The cards `device` (the `--device` grammar, ambient when `None`) may
    /// schedule, each with what it has free right now less `reserve` - what
    /// [`Self::fit`] places over. Empty on a CPU-only selection.
    ///
    /// Free, not total: the driver keeps part of every card and another
    /// process may hold more, so a plan against a card's size overfills it
    /// (`gpu_core::capacity` is the one probe; [`gpu_core::capacity::headroom`]
    /// is already off its figure). A card whose free bytes cannot be measured
    /// is budgeted at the probe's conservative assumption instead.
    pub fn cards(device: Option<&str>, reserve: u64) -> Vec<(usize, u64)> {
        Self::cards_over(&compute_set(device), reserve)
    }

    /// [`Self::cards`] over an already resolved selection.
    fn cards_over(set: &gpu_core::devices::ComputeSet, reserve: u64) -> Vec<(usize, u64)> {
        use gpu_core::capacity;
        let assumed = || capacity::available_gpus();
        schedulable_gpus(set)
            .into_iter()
            .filter_map(|i| {
                let free = capacity::available_for(i as u32).or_else(|| assumed().into_iter().find(|&(g, _)| g as usize == i).map(|(_, b)| b.saturating_sub(capacity::headroom(b))))?;
                Some((i, free.saturating_sub(reserve)))
            })
            .filter(|&(_, usable)| usable > 0)
            .collect()
    }

    pub fn stages(&self) -> &[Shard] {
        &self.stages
    }
    pub fn n_stages(&self) -> usize {
        self.stages.len()
    }
    pub fn n_layers(&self) -> usize {
        self.stages.last().map(|s| s.end).unwrap_or(0)
    }
    /// True when the layers really are spread over more than one card - the
    /// predicate that decides whether a second device is opened at all.
    pub fn is_split(&self) -> bool {
        self.stages.len() > 1
    }
    /// Which stage owns `layer`.
    pub fn stage_of(&self, layer: usize) -> usize {
        self.stages.iter().position(|s| s.owns(layer)).unwrap_or_else(|| panic!("StreamPlan: no stage owns layer {layer} of {}", self.n_layers()))
    }
    /// One line, `gpu0:0..25 gpu1:25..50` - what a run prints, so an automatic
    /// placement decision is never a silent one.
    pub fn describe(&self) -> String {
        self.stages
            .iter()
            .map(|s| {
                let card = if s.gpu_index == Shard::ANY_GPU { "ambient".to_string() } else { format!("gpu{}", s.gpu_index) };
                format!("{card}:{}..{}", s.start, s.end)
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Build stage `s`'s device inside its own placement scope: every
    /// `gpu_core::Gpu` built under `f` binds that stage's card. An
    /// [`Shard::ANY_GPU`] stage runs `f` unscoped, keeping the ambient
    /// selection.
    ///
    /// Errors from `with_gpu` (a plan naming a card this machine does not
    /// have) propagate - never clamped, since running on a different card
    /// would hide the bug rather than fix it.
    pub fn open_stage<R>(&self, s: usize, f: impl FnOnce() -> R) -> Result<R, String> {
        let shard = self.stages.get(s).ok_or_else(|| format!("StreamPlan::open_stage: no stage {s} (plan has {})", self.stages.len()))?;
        match shard.gpu_index {
            Shard::ANY_GPU => Ok(f()),
            i => gpu_core::devices::with_gpu(i as u32, f),
        }
    }
}

/// The selection a per-call device token names on this machine, exactly as
/// `--device` would resolve it; the ambient selection when `None`.
fn compute_set(device: Option<&str>) -> gpu_core::devices::ComputeSet {
    use gpu_core::devices;
    match device {
        None => devices::ambient_compute_set().clone(),
        // A token that names nothing on this machine is refused, as
        // `Gpu::open` refuses it, never read as the ambient selection.
        Some(tok) => devices::DeviceSpec::parse(tok).and_then(|s| s.resolve_here()).unwrap_or_else(|e| panic!("device {tok:?}: {e}")),
    }
}

/// The cards a resolved selection may schedule on (none on a CPU-backend
/// selection), ordered so this thread's current selection comes first.
///
/// The set is [`compute_set`]'s resolution, never `gpus()`: the raw registry ignores a `--device gpu0` restriction, and a
/// plan built from it would place a stage on a card the operator excluded -
/// the failure mode `gpu_core::devices::schedulable_gpu_count`'s own doc
/// records.
fn schedulable_gpus(set: &gpu_core::devices::ComputeSet) -> Vec<usize> {
    use gpu_core::devices;
    if set.backend == devices::Backend::Cpu {
        return Vec::new();
    }
    let at = devices::current_gpu().and_then(|c| set.gpus.iter().position(|&g| g == c)).unwrap_or(0);
    set.gpus.iter().cycle().skip(at).take(set.gpus.len()).map(|&g| g as usize).collect()
}

/// Host-resident fused optimiser state (master weights + AdamW moments in RAM),
/// covering the union of all stages' parameters.
struct FusedAdam {
    state: Vec<AdamSlot>,
}

/// One parameter's host-resident optimiser state: `(name, master, m, v)`.
type AdamSlot = (String, Vec<f32>, Vec<f32>, Vec<f32>);

/// A pipeline of decoder stages across GPUs, for any [`Shardable`] model.
pub struct Pipeline<M: Shardable> {
    stages: Vec<M>,
    shards: Vec<Shard>,
    /// param name -> indices of the stages that hold it (>1 only for a replicated
    /// tied weight).
    holders: Vec<(String, Vec<usize>)>,
    fused: Option<FusedAdam>,
    /// The global gradient norm the latest clipped stage-local step measured.
    last_norm: std::cell::Cell<Option<f32>>,
    /// The order [`Self::pipelined_fwd_bwd_over`] runs each stage's micro-batches in.
    schedule: PipelineSchedule,
    /// What the latest [`Self::pipelined_fwd_bwd_over`] measured.
    last_step: Option<PipelineStepReport>,
}

/// One stage's share of a pipelined step ([`PipelineStepReport`]).
#[derive(Clone, Debug, PartialEq)]
pub struct StageStepReport {
    /// The stage's layers, `[start, end)`.
    pub layers: (usize, usize),
    /// Seconds the stage spent running its ops (uploading a micro-batch, its forward, its recomputed forward and its
    /// backward, and the read that hands the result on), measured on the host around each op.
    pub busy_seconds: f64,
    /// The step's wall time less the busy time: waiting for a neighbour, or for the step to end.
    pub idle_seconds: f64,
    pub forwards: u32,
    /// Forwards run again before a backward (activations are rematerialised, not kept).
    pub recomputes: u32,
    pub backwards: u32,
    /// Seconds of the forwards, and of each backward with its recomputed forward: the per-op costs the modelled
    /// timeline ([`PipelineStepReport::modelled`]) takes.
    pub forward_seconds: f64,
    pub backward_seconds: f64,
}

/// What one pipelined step of micro-batches measured: its schedule, its wall time and each stage's busy and idle
/// time.
#[derive(Clone, Debug, PartialEq)]
pub struct PipelineStepReport {
    pub schedule: PipelineSchedule,
    pub microbatches: usize,
    pub wall_seconds: f64,
    pub stages: Vec<StageStepReport>,
}

impl PipelineStepReport {
    /// The measured idle share of the step's stage-time.
    pub fn bubble_fraction(&self) -> f64 {
        let total = self.wall_seconds * self.stages.len() as f64;
        if total <= 0.0 {
            0.0
        } else {
            self.stages.iter().map(|s| s.idle_seconds).sum::<f64>() / total
        }
    }

    /// The schedule's timeline under the step's measured mean op costs ([`crate::pipesched::simulate`]): the idle time
    /// the schedule itself causes, without the host's own scheduling noise.
    pub fn modelled(&self) -> Result<crate::pipesched::Timeline, String> {
        let mean = |seconds: f64, n: u32| if n == 0 { 0.0 } else { seconds / f64::from(n) };
        let forward: Vec<f64> = self.stages.iter().map(|s| mean(s.forward_seconds, s.forwards)).collect();
        let backward: Vec<f64> = self.stages.iter().map(|s| mean(s.backward_seconds, s.backwards)).collect();
        crate::pipesched::simulate(&crate::pipesched::stage_ops(self.schedule, self.stages.len(), self.microbatches), &forward, &backward)
    }
}

impl<M: Shardable> Pipeline<M> {
    /// Build a pipeline over `gpus` (one stage per entry; repeats allowed). The
    /// cuts are placed automatically by [`plan_balanced`]; `init` is the full
    /// model's weights (held once in host RAM), each stage uploads only its slice.
    pub fn new(cfg: M::Config, b: u32, t: u32, init: &HashMap<String, Vec<f32>>, gpus: &[usize]) -> Pipeline<M> {
        let cost = M::shard_cost(&cfg, b, t);
        let shards = plan_balanced(&cost, gpus);
        Pipeline::with_shards(cfg, b, t, init, shards)
    }

    /// Build with explicit shards (bypasses [`plan_balanced`]).
    pub fn with_shards(cfg: M::Config, b: u32, t: u32, init: &HashMap<String, Vec<f32>>, shards: Vec<Shard>) -> Pipeline<M> {
        Pipeline::from_stages(cfg, shards, |cfg, sh| M::new_shard(cfg, b, t, init, sh))
    }

    /// [`Self::new`] over any tensor source, the frozen base held at `dt`
    /// (see [`Shardable::new_shard_from`]): nothing is held whole in host
    /// RAM, each stage pulls its own tensors one at a time.
    pub fn new_dt(cfg: M::Config, b: u32, t: u32, init: &dyn checkpoint::TensorSource, gpus: &[usize], dt: Dtype) -> Pipeline<M> {
        let cost = M::shard_cost(&cfg, b, t);
        let shards = plan_balanced(&cost, gpus);
        Pipeline::with_shards_dt(cfg, b, t, init, shards, dt)
    }

    /// [`Self::with_shards`] over any tensor source at tier `dt`.
    pub fn with_shards_dt(cfg: M::Config, b: u32, t: u32, init: &dyn checkpoint::TensorSource, shards: Vec<Shard>, dt: Dtype) -> Pipeline<M> {
        Pipeline::from_stages(cfg, shards, |cfg, sh| M::new_shard_from(cfg, b, t, init, sh, dt))
    }

    /// Build every stage with `make`, each on its shard's card.
    pub fn from_stages(cfg: M::Config, shards: Vec<Shard>, make: impl Fn(M::Config, Shard) -> M) -> Pipeline<M> {
        // Stages keep weight+grad on the GPU; the moments live in host RAM (the fused optimizer below), so no stage
        // keeps device moments (`release_device_moments` after the build).
        let mut stages: Vec<M> = crate::offload::with_adam_offloaded(true, || {
            shards
                .iter()
                .map(|sh| {
                    // Scoped (thread-local, race-free) placement on the shard's card;
                    // an ANY_GPU shard keeps the ambient selection.
                    if sh.gpu_index == Shard::ANY_GPU {
                        make(cfg.clone(), sh.clone())
                    } else {
                        gpu_core::devices::with_gpu(sh.gpu_index as u32, || make(cfg.clone(), sh.clone())).unwrap_or_else(|e| panic!("pipeline stage placement: {e}"))
                    }
                })
                .collect()
        });
        // Stages that own their optimizer (resident state) keep their device moments: only the host-fused path releases them.
        if !stages.iter().all(Model::stage_local_optimizer) {
            stages.iter_mut().for_each(crate::trainprec::release_device_moments);
        }
        // param name -> holder stage indices, in a stable (first-seen) order.
        let mut holders: Vec<(String, Vec<usize>)> = Vec::new();
        let mut idx: HashMap<String, usize> = HashMap::new();
        for (si, st) in stages.iter().enumerate() {
            for n in st.param_names() {
                match idx.get(&n) {
                    Some(&h) => holders[h].1.push(si),
                    None => {
                        idx.insert(n.clone(), holders.len());
                        holders.push((n, vec![si]));
                    }
                }
            }
        }
        Pipeline { stages, shards, holders, fused: None, last_norm: std::cell::Cell::new(None), schedule: PipelineSchedule::default(), last_step: None }
    }

    pub fn n_stages(&self) -> usize {
        self.stages.len()
    }
    pub fn shards(&self) -> &[Shard] {
        &self.shards
    }

    /// Run [`Self::pipelined_fwd_bwd_over`]'s micro-batches in `schedule`'s order (GPipe unless set).
    pub fn set_schedule(&mut self, schedule: PipelineSchedule) {
        self.schedule = schedule;
    }

    pub fn schedule(&self) -> PipelineSchedule {
        self.schedule
    }

    /// What the latest pipelined step measured, `None` before the first.
    pub fn last_step(&self) -> Option<&PipelineStepReport> {
        self.last_step.as_ref()
    }

    /// Stage `i`: the first holds the embedding (and takes a model's image
    /// splice), the last the head.
    pub fn stage(&self, i: usize) -> &M {
        &self.stages[i]
    }
    pub fn stage_mut(&mut self, i: usize) -> &mut M {
        &mut self.stages[i]
    }

    /// Forward through every stage but the last, leaving their output in the
    /// last stage's input: what a caller that drives the last stage itself (a
    /// head of its own, in place of the model's) needs before it does.
    pub fn forward_front(&self) {
        let last = self.stages.len() - 1;
        let mut carry: Option<Vec<f32>> = None;
        for st in &self.stages[..last] {
            if let Some(res) = &carry {
                st.write_in_res(res);
            }
            st.run_forward_stage();
            carry = Some(st.read_out_res());
        }
        if let Some(res) = &carry {
            self.stages[last].write_in_res(res);
        }
    }

    /// The backward of [`Self::forward_front`]'s stages, from the gradient the
    /// last stage's backward left at its input.
    pub fn backward_front(&self) {
        let last = self.stages.len() - 1;
        if last == 0 {
            return;
        }
        let mut carry = self.stages[last].read_in_dres();
        for i in (0..last).rev() {
            let st = &self.stages[i];
            st.write_out_dres(&carry);
            st.run_backward_stage();
            if i > 0 {
                carry = st.read_in_dres();
            }
        }
    }

    pub fn zero_grads(&self) {
        for st in &self.stages {
            st.zero_grads();
        }
    }

    /// Forward `batch` through every stage, returning the loss. The residual is
    /// carried host-staged from each stage to the next.
    pub fn forward(&self, batch: crate::Batch) -> f32 {
        self.set_batch(batch);
        self.forward_loaded()
    }

    /// Upload `batch` to every stage (each holds its own copy of the tokens).
    pub fn set_batch(&self, batch: crate::Batch) {
        for st in &self.stages {
            st.set_batch(clone_batch(&batch));
        }
    }

    /// [`Self::forward`] on the batch [`Self::set_batch`] last uploaded.
    pub fn forward_loaded(&self) -> f32 {
        let last = self.stages.len() - 1;
        let mut carry: Option<Vec<f32>> = None;
        for (i, st) in self.stages.iter().enumerate() {
            if let Some(res) = &carry {
                st.write_in_res(res);
            }
            let loss = st.run_forward_stage();
            if i == last {
                return loss.expect("head stage must return a loss");
            }
            carry = Some(st.read_out_res());
        }
        unreachable!("pipeline has at least one stage")
    }

    /// Backward through every stage (reverse order), carrying the residual grad
    /// back. Requires a preceding [`Self::forward`] on the same batch.
    pub fn backward(&self) {
        let mut carry: Option<Vec<f32>> = None;
        for i in (0..self.stages.len()).rev() {
            let st = &self.stages[i];
            if let Some(d) = &carry {
                st.write_out_dres(d);
            }
            st.run_backward_stage();
            if i > 0 {
                carry = Some(st.read_in_dres());
            }
        }
    }

    /// Fused optimiser step: gather each parameter's gradient from its owning
    /// stage(s) — summed for a replicated tied weight — to the host, one AdamW
    /// update with a global grad-norm clip, write the new weights back to the
    /// owning stage(s). Mirrors the single-device `adamw_step(.., 1/K)`.
    pub fn adamw_step(&mut self, t: u32, lr: f32, wd: f32, adam: crate::Adam, clip: Option<f32>, extra_scale: f32) {
        if self.stage_local() {
            self.stage_local_step(t, lr, wd, adam, clip, extra_scale);
            return;
        }
        // Gather grads (summed across holders for replicated params).
        let grads: Vec<Vec<f32>> = self
            .holders
            .iter()
            .map(|(name, hs)| {
                let mut g = self.stages[hs[0]].read_grad(name);
                for &si in &hs[1..] {
                    for (a, b) in g.iter_mut().zip(self.stages[si].read_grad(name)) {
                        *a += b;
                    }
                }
                g
            })
            .collect();

        self.ensure_fused();

        let scale = optim::grad_multiplier(if clip.is_some() { par::sum_sq_f64(&grads) } else { 0.0 }, clip, extra_scale);

        let fused = self.fused.as_mut().unwrap();
        par::zip_each(&mut fused.state, &grads, |(_, w, m, v), gi| adam.update_slice(t, lr, wd, scale, w, m, v, gi));

        // Scatter updated weights back to every holder stage.
        let Pipeline { stages, holders, fused, .. } = self;
        let fused = fused.as_ref().unwrap();
        for ((name, w, _, _), (_, hs)) in fused.state.iter().zip(holders.iter()) {
            for &si in hs {
                stages[si].write_weight(name, w);
            }
        }
        for st in stages.iter() {
            st.poll_wait();
        }
    }

    /// Whether every stage owns its optimizer ([`Model::stage_local_optimizer`]): the pipeline then exchanges only the
    /// gradient norm and the replicated tensors' gradients, and each stage updates its own resident state.
    pub fn stage_local(&self) -> bool {
        !self.stages.is_empty() && self.stages.iter().all(Model::stage_local_optimizer)
    }

    /// The stage-local optimizer step. A tensor several stages hold (the embedding, which the value residual reads in
    /// every stage) has the SUM of its holders' gradients written back to each holder, so each applies the same update
    /// to the same master and the replicas stay identical; the global gradient norm is the stages' own, with that
    /// tensor counted once. One multiplier (the accumulation scale and the clip) then reaches every stage.
    fn stage_local_step(&mut self, t: u32, lr: f32, wd: f32, adam: crate::Adam, clip: Option<f32>, extra_scale: f32) {
        let mut replicated_sq = 0.0f64;
        for (name, hs) in self.holders.iter().filter(|(_, hs)| hs.len() > 1) {
            let sum = self.reduced_grad(name);
            let sq: f64 = sum.iter().map(|&g| f64::from(g) * f64::from(g)).sum();
            for &si in hs {
                self.stages[si].write_grad(name, &sum).unwrap_or_else(|e| panic!("stage-local step: {e}"));
            }
            // Every holder's own sum of squares now includes the summed gradient once.
            replicated_sq += sq * (hs.len() - 1) as f64;
        }
        let sum_sq = if clip.is_some() {
            self.stages.iter().map(|s| s.local_grad_sum_sq().expect("a stage-local optimizer measures its gradients")).sum::<f64>() - replicated_sq
        } else {
            0.0
        };
        let multiplier = optim::grad_multiplier(sum_sq, clip, extra_scale);
        self.last_norm.set(clip.map(|_| (sum_sq.max(0.0).sqrt() * f64::from(extra_scale)) as f32));
        for stage in &self.stages {
            stage.local_step(t, lr, wd, adam, multiplier).unwrap_or_else(|e| panic!("stage-local step: {e}"));
        }
        for st in &self.stages {
            st.poll_wait();
        }
    }

    /// Run `microbatches` through the pipeline in the pipeline's schedule ([`Self::set_schedule`], GPipe by
    /// default; [`crate::pipesched::stage_ops`]): stages run **concurrently** (one thread per stage, connected by
    /// channels), so while stage *i* processes micro-batch *k* stage *i+1* processes *k-1*, overlapping the cards
    /// instead of the plain sequential (one-batch) path's 1/p duty cycle. Activations are **re-materialised** in the
    /// backward (each stage keeps only per-micro-batch *input residuals* and recomputes its forward before its
    /// backward, unless the backward directly follows the same micro-batch's forward), so a stage holds the inputs of
    /// the micro-batches it has in flight: all of them under GPipe, at most `p - i` under 1F1B. Gradients accumulate across micro-batches; returns the summed loss. Equal, up to float
    /// summation order, to running the micro-batches sequentially with grad-accum: the backwards visit them in
    /// another order, so accumulated gradients can differ in their last bits (`shard_microbatch.rs` holds them within
    /// 1e-3 relative). Each stage's busy and idle time is measured ([`Self::last_step`]).
    ///
    /// Call [`Self::zero_grads`] first and an optimiser step (e.g.
    /// [`Self::adamw_step`] with `extra_scale = 1/m`) after.
    pub fn pipelined_fwd_bwd(&mut self, microbatches: &[crate::Batch]) -> f32 {
        self.pipelined_fwd_bwd_over(microbatches, None)
    }

    /// [`Self::pipelined_fwd_bwd`] with every micro-batch's loss and gradient
    /// divided by `loss_denominator` instead of its own count of supervised
    /// positions (`TokenObjectives::set_loss_denominator` on the head stage,
    /// after each of its `set_batch` calls, the recomputing one included), so
    /// micro-batches of unequal length accumulate the step's per-token mean.
    /// `None` keeps each micro-batch's own count.
    pub fn pipelined_fwd_bwd_over(&mut self, microbatches: &[crate::Batch], loss_denominator: Option<f32>) -> f32 {
        use std::sync::mpsc::{channel, Receiver, Sender};
        use std::time::Instant;
        let p = self.stages.len();
        let m = microbatches.len();
        // One stage has nothing to overlap: each micro-batch's forward is followed by its backward, which then reuses
        // the forward's activations instead of recomputing them.
        let schedule = if p == 1 { PipelineSchedule::OneFOneB } else { self.schedule };
        let ops = crate::pipesched::stage_ops(schedule, p, m);
        let clock = Instant::now();
        // fwd[s]: stage s -> s+1 ; bwd[s]: stage s+1 -> s   (s in 0..p-1)
        let mut fwd_tx: Vec<Option<Sender<Vec<f32>>>> = Vec::new();
        let mut fwd_rx: Vec<Option<Receiver<Vec<f32>>>> = Vec::new();
        let mut bwd_tx: Vec<Option<Sender<Vec<f32>>>> = Vec::new();
        let mut bwd_rx: Vec<Option<Receiver<Vec<f32>>>> = Vec::new();
        for _ in 0..p.saturating_sub(1) {
            let (ft, fr) = channel();
            let (bt, br) = channel();
            fwd_tx.push(Some(ft));
            fwd_rx.push(Some(fr));
            bwd_tx.push(Some(bt));
            bwd_rx.push(Some(br));
        }
        let mbs = microbatches;
        let (total, mut stages): (f32, Vec<StageStepReport>) = std::thread::scope(|sc| {
            let mut handles = Vec::new();
            for ((s, stage), ops) in self.stages.iter_mut().enumerate().zip(&ops) {
                let fin = if s > 0 { fwd_rx[s - 1].take() } else { None };
                let fout = if s + 1 < p { fwd_tx[s].take() } else { None };
                let bin = if s + 1 < p { bwd_rx[s].take() } else { None };
                let bout = if s > 0 { bwd_tx[s - 1].take() } else { None };
                let layers = (self.shards[s].start, self.shards[s].end);
                handles.push(sc.spawn(move || {
                    // Per-microbatch input residual (None on the embed stage, which
                    // recomputes straight from the tokens), dropped after its backward.
                    let mut stash: Vec<Option<Vec<f32>>> = (0..m).map(|_| None).collect();
                    let mut total = 0.0f32;
                    let mut report = StageStepReport { layers, busy_seconds: 0.0, idle_seconds: 0.0, forwards: 0, recomputes: 0, backwards: 0, forward_seconds: 0.0, backward_seconds: 0.0 };
                    // Only the head stage computes the loss, so only it takes the denominator.
                    let denominator = if fout.is_none() { loss_denominator } else { None };
                    let mut previous = None;
                    for &op in ops {
                        match op {
                            crate::pipesched::StageOp::Forward(mb) => {
                                let input = fin.as_ref().map(|rx| {
                                    // A closed channel here means the NEIGHBOUR stage
                                    // died: a cascade, not the root cause. Say so,
                                    // instead of a bare RecvError unwrap that buries
                                    // the first stage's real panic among p-1 copies.
                                    rx.recv().unwrap_or_else(|_| panic!("stage {s}: upstream stage terminated mid-forward (cascade: see the first stage panic for the root cause)"))
                                });
                                let busy = Instant::now();
                                stage.set_batch(clone_batch(&mbs[mb]));
                                set_denominator(stage, denominator);
                                if let Some(input) = input {
                                    stage.write_in_res(&input);
                                    stash[mb] = Some(input);
                                }
                                let loss = stage.run_forward_stage();
                                let out = fout.as_ref().map(|_| stage.read_out_res());
                                let seconds = busy.elapsed().as_secs_f64();
                                report.forward_seconds += seconds;
                                report.busy_seconds += seconds;
                                report.forwards += 1;
                                match (&fout, out) {
                                    (Some(tx), Some(out)) => tx.send(out).unwrap_or_else(|_| panic!("stage {s}: downstream stage terminated mid-forward (cascade: see the first stage panic for the root cause)")),
                                    _ => total += loss.expect("head stage returns a loss"),
                                }
                            }
                            crate::pipesched::StageOp::Backward(mb) => {
                                let busy = Instant::now();
                                let input = stash[mb].take();
                                // Right after its own forward the stage still holds the micro-batch's activations.
                                if previous != Some(crate::pipesched::StageOp::Forward(mb)) {
                                    stage.set_batch(clone_batch(&mbs[mb]));
                                    set_denominator(stage, denominator);
                                    if let Some(inp) = input {
                                        stage.write_in_res(&inp);
                                    }
                                    stage.run_forward_stage(); // re-materialise activations
                                    report.recomputes += 1;
                                }
                                let mut seconds = busy.elapsed().as_secs_f64();
                                if let Some(rx) = &bin {
                                    let d = rx.recv().unwrap_or_else(|_| panic!("stage {s}: downstream stage terminated mid-backward (cascade: see the first stage panic for the root cause)"));
                                    let busy = Instant::now();
                                    stage.write_out_dres(&d);
                                    stage.run_backward_stage();
                                    seconds += busy.elapsed().as_secs_f64();
                                } else {
                                    let busy = Instant::now();
                                    stage.run_backward_stage();
                                    seconds += busy.elapsed().as_secs_f64();
                                }
                                if let Some(tx) = &bout {
                                    let busy = Instant::now();
                                    let d = stage.read_in_dres();
                                    seconds += busy.elapsed().as_secs_f64();
                                    tx.send(d).unwrap_or_else(|_| panic!("stage {s}: upstream stage terminated mid-backward (cascade: see the first stage panic for the root cause)"));
                                }
                                report.backward_seconds += seconds;
                                report.busy_seconds += seconds;
                                report.backwards += 1;
                            }
                        }
                        previous = Some(op);
                    }
                    if bout.is_none() {
                        // The first stage hands nothing on after its backwards: wait for them here, inside its busy time.
                        let busy = Instant::now();
                        stage.poll_wait();
                        report.busy_seconds += busy.elapsed().as_secs_f64();
                    }
                    (total, report)
                }));
            }
            // resume_unwind the FIRST failed stage's own payload (stage order)
            // rather than unwrap's opaque re-panic; the cascade messages above
            // mark every secondary failure as such.
            let results: Vec<_> = handles.into_iter().map(|h| h.join()).collect();
            let mut total = 0.0f32;
            let mut reports = Vec::with_capacity(p);
            for r in results {
                match r {
                    Ok((v, report)) => {
                        total += v;
                        reports.push(report);
                    }
                    Err(p) => std::panic::resume_unwind(p),
                }
            }
            (total, reports)
        });
        let wall_seconds = clock.elapsed().as_secs_f64();
        for stage in &mut stages {
            stage.idle_seconds = (wall_seconds - stage.busy_seconds).max(0.0);
        }
        self.last_step = Some(PipelineStepReport { schedule, microbatches: m, wall_seconds, stages });
        total
    }

    /// A full micro-batched training step: [`Self::pipelined_fwd_bwd`] then the
    /// fused optimiser (grads averaged by `1/m`). Returns the mean loss.
    pub fn train_step(&mut self, microbatches: &[crate::Batch], t: u32, lr: f32, wd: f32, adam: crate::Adam, clip: Option<f32>) -> f32 {
        self.zero_grads();
        let total = self.pipelined_fwd_bwd(microbatches);
        let m = microbatches.len().max(1);
        self.adamw_step(t, lr, wd, adam, clip, 1.0 / m as f32);
        total / m as f32
    }

    /// The fused optimiser's host state, built on first use from the stages'
    /// current weights with zero moments.
    fn ensure_fused(&mut self) {
        if self.fused.is_none() {
            let state = self
                .holders
                .iter()
                .map(|(name, hs)| {
                    let w = self.stages[hs[0]].read_weight(name);
                    let z = vec![0f32; w.len()];
                    (name.clone(), w, z.clone(), z)
                })
                .collect();
            self.fused = Some(FusedAdam { state });
        }
    }

    /// `name`'s AdamW `(m, v)` moments from the fused optimiser.
    pub fn read_moments(&mut self, name: &str) -> Option<(Vec<f32>, Vec<f32>)> {
        if self.stage_local() {
            return self.stages.iter().find(|s| s.optimized_params().is_some_and(|p| p.iter().any(|n| n == name))).and_then(|s| s.read_moments(name));
        }
        self.ensure_fused();
        self.fused.as_ref()?.state.iter().find(|(n, ..)| n == name).map(|(_, _, m, v)| (m.clone(), v.clone()))
    }

    /// Restore `name`'s moments, the master weight taken from the stages
    /// (write the weights first).
    pub fn write_moments(&mut self, name: &str, m: &[f32], v: &[f32]) -> Result<(), String> {
        if self.stage_local() {
            let stage = self.stages.iter().find(|s| s.optimized_params().is_some_and(|p| p.iter().any(|n| n == name))).ok_or_else(|| format!("no stage optimises {name} on the device"))?;
            return stage.write_moments(name, m, v);
        }
        self.ensure_fused();
        let slot = self.fused.as_mut().expect("built above").state.iter_mut().find(|(n, ..)| n == name).ok_or_else(|| format!("no stage holds {name}"))?;
        if m.len() != slot.2.len() || v.len() != slot.3.len() {
            return Err(format!("{name}: moments of {}/{} values for a parameter of {}", m.len(), v.len(), slot.2.len()));
        }
        slot.2.copy_from_slice(m);
        slot.3.copy_from_slice(v);
        Ok(())
    }

    /// Every parameter a stage optimises, once (a replicated weight is named
    /// once), in first-seen stage order.
    pub fn param_names(&self) -> Vec<String> {
        self.holders.iter().map(|(n, _)| n.clone()).collect()
    }

    /// `name`'s weight, read from its first holder (replicas agree: a step
    /// writes the same update to every holder).
    pub fn read_weight(&self, name: &str) -> Vec<f32> {
        let (_, hs) = self.holders.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("no stage holds {name}"));
        self.stages[hs[0]].read_weight(name)
    }

    /// Write `name`'s weight to every stage that holds it.
    pub fn write_weight(&mut self, name: &str, data: &[f32]) {
        let (_, hs) = self.holders.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("no stage holds {name}"));
        for &si in hs {
            self.stages[si].write_weight(name, data);
        }
        // The fused optimiser steps its own master copy.
        if let Some(slot) = self.fused.as_mut().and_then(|f| f.state.iter_mut().find(|(n, ..)| n == name)) {
            slot.1.copy_from_slice(data);
        }
    }

    /// The stage that owns the head and its loss: the last one.
    fn head_stage(&self) -> &M {
        &self.stages[self.stages.len() - 1]
    }

    fn head_stage_mut(&mut self) -> &mut M {
        let last = self.stages.len() - 1;
        &mut self.stages[last]
    }

    /// Block until every stage's submitted device work completes.
    pub fn poll_wait(&self) {
        for st in &self.stages {
            st.poll_wait();
        }
    }

    /// Replace `name`'s gradient, which [`Self::reduced_grad`] reads as the SUM
    /// over the stages that hold it. A parameter split across stages (a tied
    /// embedding) must therefore receive `data / holders` on each holder, so
    /// the sum the optimiser reads back is exactly `data`.
    pub fn write_grad(&mut self, name: &str, data: &[f32]) -> Result<(), String> {
        let (_, hs) = self.holders.iter().find(|(n, _)| n == name).ok_or_else(|| format!("no stage of this pipeline holds {name}"))?;
        let share: Vec<f32> = data.iter().map(|value| value / hs.len() as f32).collect();
        for &si in hs {
            self.stages[si].write_grad(name, &share)?;
        }
        Ok(())
    }

    /// The true gradient for `name` (summed across replicas / read from its owner).
    pub fn reduced_grad(&self, name: &str) -> Vec<f32> {
        let (_, hs) = self.holders.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("no stage holds {name}"));
        let mut g = self.stages[hs[0]].read_grad(name);
        for &si in &hs[1..] {
            for (a, b) in g.iter_mut().zip(self.stages[si].read_grad(name)) {
                *a += b;
            }
        }
        g
    }
}

/// A [`Pipeline`] as a [`Model`], so the generic fit loop trains a model
/// split across cards exactly as it trains one on a single card. The fit
/// loop's micro-steps run the stages one after another (forward, then
/// backward); the optimiser is the pipeline's fused host AdamW, so the
/// trainable set is gathered and scattered once a step.
///
/// What it does not offer: a whole-checkpoint `save` (a stage holds only its
/// slice, and a reduced-precision base lives outside the parameter stores -
/// save what was trained, e.g. an adapter, from [`Model::read_weight`]) The
/// weighted-loss hooks (DPO, GRPO,
/// distillation) act on the head stage.
pub struct PipelineModel<M: Shardable> {
    pipe: RefCell<Pipeline<M>>,
    cfg: M::Config,
    /// Steps whose micro-batches ran through the stages concurrently.
    overlapped: std::cell::Cell<u64>,
}

impl<M: Shardable> PipelineModel<M> {
    /// Wrap `pipe`, which was built from `cfg`.
    pub fn new(pipe: Pipeline<M>, cfg: M::Config) -> PipelineModel<M> {
        PipelineModel { pipe: RefCell::new(pipe), cfg, overlapped: std::cell::Cell::new(0) }
    }

    /// How many accumulation steps ran their micro-batches concurrently
    /// across the stages ([`Model::accumulate_overlapped`]).
    pub fn overlapped_steps(&self) -> u64 {
        self.overlapped.get()
    }

    /// The pipeline, for what the [`Model`] trait does not carry (a model's
    /// image splice on the first stage, a head of the caller's on the last).
    pub fn pipeline(&self) -> std::cell::Ref<'_, Pipeline<M>> {
        self.pipe.borrow()
    }
    pub fn pipeline_mut(&mut self) -> &mut Pipeline<M> {
        self.pipe.get_mut()
    }

    /// Run the overlapped micro-batches of an accumulation step in `schedule`'s order ([`Pipeline::set_schedule`]).
    pub fn set_schedule(&mut self, schedule: PipelineSchedule) {
        self.pipe.get_mut().set_schedule(schedule);
    }

    /// What the latest overlapped accumulation step measured ([`Pipeline::last_step`]).
    pub fn last_step(&self) -> Option<PipelineStepReport> {
        self.pipe.borrow().last_step().cloned()
    }
}

/// The per-token objectives act on the head stage, which owns the loss; the
/// other stages never see it. Offered only when the head stage offers them
/// ([`Model::token_objectives`]).
impl<M: Shardable> TokenObjectives for PipelineModel<M> {
    fn enable_weighted_loss(&mut self) {
        self.head_objectives_mut().enable_weighted_loss();
    }
    fn batch_token_logprobs(&self) -> Vec<f32> {
        self.pipe.borrow().head_stage().token_objectives().expect(HEAD_HAS_OBJECTIVES).batch_token_logprobs()
    }
    fn set_loss_weights(&self, weights: &[f32]) {
        self.pipe.borrow().head_stage().token_objectives().expect(HEAD_HAS_OBJECTIVES).set_loss_weights(weights);
    }
    fn set_loss_denominator(&self, tokens: f32) {
        self.pipe.borrow().head_stage().token_objectives().expect(HEAD_HAS_OBJECTIVES).set_loss_denominator(tokens);
    }
    fn set_logit_scale(&mut self, scale: f32) {
        self.head_objectives_mut().set_logit_scale(scale);
    }
    fn enable_sparse_targets(&mut self, k: u32) -> Result<(), String> {
        self.head_objectives_mut().enable_sparse_targets(k)
    }
    fn set_sparse_target_ids(&self, ids: &[u32]) -> Result<(), String> {
        self.pipe.borrow().head_stage().token_objectives().expect(HEAD_HAS_OBJECTIVES).set_sparse_target_ids(ids)
    }
    fn set_sparse_target_weights(&self, coefs: &[f32]) -> Result<(), String> {
        self.pipe.borrow().head_stage().token_objectives().expect(HEAD_HAS_OBJECTIVES).set_sparse_target_weights(coefs)
    }
    fn batch_sparse_target_logprobs(&self) -> Option<Vec<f32>> {
        self.pipe.borrow().head_stage().token_objectives().expect(HEAD_HAS_OBJECTIVES).batch_sparse_target_logprobs()
    }
}

/// `PipelineModel::token_objectives*` return `Some` only when this holds.
const HEAD_HAS_OBJECTIVES: &str = "PipelineModel offers TokenObjectives only when its head stage does";

impl<M: Shardable> PipelineModel<M> {
    fn head_objectives_mut(&mut self) -> &mut dyn TokenObjectives {
        self.pipe.get_mut().head_stage_mut().token_objectives_mut().expect(HEAD_HAS_OBJECTIVES)
    }
}

impl<M: Shardable> Model for PipelineModel<M> {
    type Config = M::Config;

    /// A one-stage pipeline on the ambient device.
    fn new(cfg: Self::Config, b: u32, t: u32, init: &HashMap<String, Vec<f32>>) -> Self {
        let pipe = Pipeline::<M>::new(cfg.clone(), b, t, init, &[Shard::ANY_GPU]);
        PipelineModel::new(pipe, cfg)
    }
    fn init_weights(cfg: &Self::Config, seed: u64) -> HashMap<String, Vec<f32>> {
        M::init_weights(cfg, seed)
    }
    /// Every stage takes the weight, so a pipelined build refuses exactly what one card's build refuses.
    fn set_exit_entropy(&mut self, beta: f32) -> Result<(), String> {
        let mut pipeline = self.pipe.borrow_mut();
        (0..pipeline.n_stages()).try_for_each(|i| pipeline.stage_mut(i).set_exit_entropy(beta))
    }

    /// Every stage takes the request: each reads only its own layers, and a stage with none of the global layers skips it.
    fn enable_native_sparse_attention(&mut self, sparse: crate::NativeSparse) -> Result<(), String> {
        let mut pipeline = self.pipe.borrow_mut();
        (0..pipeline.n_stages()).try_for_each(|i| pipeline.stage_mut(i).enable_native_sparse_attention(sparse))
    }
    /// Every stage takes the policy, so a pipelined build refuses exactly what one card's build refuses.
    fn set_saved_policy(&mut self, policy: crate::saved::SavedPolicy) -> Result<(), String> {
        let pipeline = self.pipeline_mut();
        (0..pipeline.n_stages()).try_for_each(|i| pipeline.stage_mut(i).set_saved_policy(policy))
    }
    fn config(&self) -> &Self::Config {
        &self.cfg
    }
    fn set_batch(&self, batch: crate::Batch) {
        self.pipe.borrow().set_batch(batch);
    }
    fn accumulate_overlapped(&self, batches: &[crate::Batch], loss_denominator: Option<f32>) -> Option<f32> {
        // Only plain language-model batches (the schedule recomputes each
        // stage's forward from its stored input, which a weighted loss on the
        // head would have to repeat), and only when there are stages to overlap.
        let plain = batches.iter().all(|b| matches!(b, crate::Batch::Lm { .. }));
        let mut pipe = self.pipe.borrow_mut();
        if !plain || pipe.n_stages() < 2 || batches.len() < 2 {
            return None;
        }
        self.overlapped.set(self.overlapped.get() + 1);
        Some(pipe.pipelined_fwd_bwd_over(batches, loss_denominator))
    }
    fn token_objectives(&self) -> Option<&dyn TokenObjectives> {
        self.pipe.borrow().head_stage().token_objectives().is_some().then_some(self)
    }
    fn token_objectives_mut(&mut self) -> Option<&mut dyn TokenObjectives> {
        if self.pipe.get_mut().head_stage_mut().token_objectives_mut().is_some() {
            Some(self)
        } else {
            None
        }
    }
    fn forward(&self) -> f32 {
        self.pipe.borrow().forward_loaded()
    }
    fn backward(&self) {
        self.pipe.borrow().backward();
    }
    fn zero_grads(&self) {
        self.pipe.borrow().zero_grads();
    }
    fn adamw_step(&self, t: u32, lr: f32, wd: f32, adam: crate::Adam, clip: Option<f32>, extra_scale: f32) {
        self.pipe.borrow_mut().adamw_step(t, lr, wd, adam, clip, extra_scale);
    }
    fn poll_wait(&self) {
        self.pipe.borrow().poll_wait();
    }
    fn param_names(&self) -> Vec<String> {
        self.pipe.borrow().param_names()
    }
    fn read_weight(&self, name: &str) -> Vec<f32> {
        self.pipe.borrow().read_weight(name)
    }
    fn write_weight(&self, name: &str, data: &[f32]) {
        self.pipe.borrow_mut().write_weight(name, data);
    }
    /// The parameters the pipeline's host optimizer owns, or, with stage-local optimizers, the ones the stages update on
    /// the device (the rest live in their off-device state, [`Model::off_device_state`]).
    fn optimized_params(&self) -> Option<Vec<String>> {
        let pipe = self.pipe.borrow();
        if !pipe.stage_local() {
            return Some(pipe.param_names());
        }
        let mut names: Vec<String> = Vec::new();
        for stage in &pipe.stages {
            for n in stage.optimized_params()? {
                if !names.contains(&n) {
                    names.push(n);
                }
            }
        }
        Some(names)
    }
    fn stage_local_optimizer(&self) -> bool {
        self.pipe.borrow().stage_local()
    }
    fn last_grad_norm(&self) -> Option<f32> {
        self.pipe.borrow().last_norm.get()
    }
    fn off_device_state(&self) -> Option<&dyn OffDeviceState> {
        (self.pipe.borrow().stage_local() && self.pipe.borrow().stages.iter().all(|s| s.off_device_state().is_some())).then_some(self as &dyn OffDeviceState)
    }
    fn read_moments(&self, name: &str) -> Option<(Vec<f32>, Vec<f32>)> {
        self.pipe.borrow_mut().read_moments(name)
    }
    fn write_moments(&self, name: &str, m: &[f32], v: &[f32]) -> Result<(), String> {
        self.pipe.borrow_mut().write_moments(name, m, v)
    }
    fn read_grad(&self, name: &str) -> Vec<f32> {
        self.pipe.borrow().reduced_grad(name)
    }
    /// Write the reduced gradient back to every stage that holds the parameter,
    /// so the pipeline's fused optimiser applies the group's mean.
    fn write_grad(&self, name: &str, data: &[f32]) -> Result<(), String> {
        self.pipe.borrow_mut().write_grad(name, data)
    }
    fn logits_all(&self, _tokens: &[u32]) -> Option<Vec<f32>> {
        None
    }
    fn save(&self, path: &str) {
        let pipe = self.pipe.borrow();
        M::save_stages(&pipe.stages, path).unwrap_or_else(|why| panic!("{why}"));
    }
    fn config_json(&self) -> serde_json::Value {
        crate::ModelConfig::to_json(&self.cfg)
    }
}

/// Each stage commits its off-device state under `stage-<i>` of the directory and restores it from there, so a resumed
/// pipeline of stage-local optimizers continues exactly.
impl<M: Shardable> OffDeviceState for PipelineModel<M> {
    fn commit(&self, dir: &std::path::Path, step: u32) -> std::io::Result<()> {
        for (i, stage) in self.pipe.borrow().stages.iter().enumerate() {
            let sub = dir.join(format!("stage-{i}"));
            std::fs::create_dir_all(&sub)?;
            stage.off_device_state().ok_or_else(|| std::io::Error::other(format!("stage {i} has no off-device state to commit")))?.commit(&sub, step)?;
        }
        Ok(())
    }

    fn restore(&self, dir: &std::path::Path, step: u32) -> std::io::Result<()> {
        for (i, stage) in self.pipe.borrow().stages.iter().enumerate() {
            stage.off_device_state().ok_or_else(|| std::io::Error::other(format!("stage {i} has no off-device state to restore")))?.restore(&dir.join(format!("stage-{i}")), step)?;
        }
        Ok(())
    }
}

/// Divide the batch `stage` was just given by `tokens` (see
/// [`Pipeline::pipelined_fwd_bwd_over`]); a stage without per-token
/// objectives computes no loss and takes none.
fn set_denominator<M: Model>(stage: &M, tokens: Option<f32>) {
    if let (Some(tokens), Some(objectives)) = (tokens, stage.token_objectives()) {
        objectives.set_loss_denominator(tokens);
    }
}

fn clone_batch<'a>(b: &crate::Batch<'a>) -> crate::Batch<'a> {
    use crate::Batch::*;
    match *b {
        Lm { tokens, targets } => Lm { tokens, targets },
        Seq2Seq { src, tgt, labels } => Seq2Seq { src, tgt, labels },
        Tensor { tokens, inputs, targets } => Tensor { tokens, inputs, targets },
        Multimodal { tokens, targets, image_embeds, image_rows } => {
            Multimodal { tokens, targets, image_embeds, image_rows }
        }
        LmWeighted { tokens, targets, weights } => LmWeighted { tokens, targets, weights },
        LmExamples { split, tokens, targets, examples } => LmExamples { split, tokens, targets, examples },
        LmPacked { tokens, targets, segments } => LmPacked { tokens, targets, segments },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer_counts(shards: &[Shard]) -> Vec<usize> {
        shards.iter().map(|s| s.end - s.start).collect()
    }

    /// A resident plan holds each card to its own capacity, uses one card when
    /// one is enough, and says so when nothing fits.
    #[test]
    fn a_resident_plan_fits_each_card_or_refuses() {
        let cost = LayerBytes { per_layer: vec![10; 8], embed: 5, head: 3 };
        let one = StreamPlan::fit(&cost, &[(1, 200), (0, 200)]).expect("fits one card");
        assert_eq!(one.n_stages(), 1);
        assert_eq!(one.stages()[0].gpu_index, 1, "the first card offered takes it");

        let two = StreamPlan::fit(&cost, &[(0, 60), (1, 60)]).expect("fits two cards");
        assert_eq!(two.n_stages(), 2);
        assert_eq!(two.n_layers(), 8);
        assert!(two.stages()[0].embed && two.stages()[1].head);
        for (i, shard) in two.stages().iter().enumerate() {
            assert!(cost.stage_bytes(shard.start, shard.end, i, 2) <= 60, "stage {i} over its card: {shard:?}");
        }

        assert!(StreamPlan::fit(&cost, &[(0, 40), (1, 40)]).is_none(), "88 bytes cannot fit 80");
        assert!(StreamPlan::fit(&cost, &[]).is_none(), "no card holds nothing resident");
    }

    #[test]
    fn balanced_gives_endpoint_stages_fewer_layers() {
        // Big embedding/head relative to a layer: the embed (stage 0) and head
        // (last) stages should get FEWER layers so no stage is the bottleneck.
        let cost = ShardCost { n_layers: 12, per_layer: 1.0, embed: 4.0, head: 4.0, boundary_words: 1 };
        let shards = plan_balanced(&cost, &[0, 1, 2]);
        let cnts = layer_counts(&shards);
        assert_eq!(cnts.iter().sum::<usize>(), 12, "covers all layers");
        assert!(shards[0].embed && shards[2].head, "endpoints carry embed/head");
        // middle stage (no endpoint weight) takes on the most layers
        assert!(cnts[1] > cnts[0] && cnts[1] > cnts[2], "middle stage balances by taking more: {cnts:?}");
        // the resulting max stage cost is optimal (7): 4+2 | 8? no -> DP finds <=7
        let sc = |a: usize, b: usize, s: usize| {
            cost.per_layer * (b - a) as f64 + if s == 0 { cost.embed } else { 0.0 } + if s == 2 { cost.head } else { 0.0 }
        };
        let worst = shards.iter().enumerate().map(|(s, sh)| sc(sh.start, sh.end, s)).fold(0.0, f64::max);
        assert!(worst <= 7.0 + 1e-9, "bottleneck stage cost not minimal: {worst}");
    }

    #[test]
    fn even_split_when_no_endpoint_weight() {
        let cost = ShardCost { n_layers: 8, per_layer: 1.0, embed: 0.0, head: 0.0, boundary_words: 1 };
        let shards = plan_balanced(&cost, &[0, 1]);
        assert_eq!(layer_counts(&shards), vec![4, 4]);
    }

    #[test]
    fn single_stage_is_whole() {
        let cost = ShardCost { n_layers: 6, per_layer: 1.0, embed: 2.0, head: 2.0, boundary_words: 1 };
        let shards = plan_balanced(&cost, &[0]);
        assert_eq!(shards.len(), 1);
        assert!(shards[0].is_whole(6));
    }

    // ---- capacity-aware placement (plan_by_capacity / plan_fewest_devices) ----

    const GB: u64 = 1 << 30;

    fn uniform(n_layers: usize, per_layer: u64, embed: u64, head: u64) -> LayerBytes {
        LayerBytes { per_layer: vec![per_layer; n_layers], embed, head }
    }

    fn counts(p: &[Placement]) -> Vec<usize> {
        p.iter().map(|x| x.shard.end - x.shard.start).collect()
    }

    /// Every stage must fit its OWN device - never "the total fits the sum".
    fn assert_fits(p: &[Placement], devices: &[(usize, u64)]) {
        for (pl, &(idx, cap)) in p.iter().zip(devices) {
            assert_eq!(pl.shard.gpu_index, idx, "stage placed on the wrong device");
            assert!(pl.bytes <= cap, "stage of {} bytes exceeds device {idx}'s {cap}", pl.bytes);
        }
    }

    /// Contiguous, complete, endpoints marked exactly once.
    fn assert_well_formed(p: &[Placement], n_layers: usize) {
        assert_eq!(p[0].shard.start, 0);
        assert_eq!(p[p.len() - 1].shard.end, n_layers);
        for w in p.windows(2) {
            assert_eq!(w[0].shard.end, w[1].shard.start, "layer ranges must be contiguous with no gap or overlap");
        }
        assert_eq!(p.iter().filter(|x| x.shard.embed).count(), 1);
        assert_eq!(p.iter().filter(|x| x.shard.head).count(), 1);
    }

    #[test]
    fn equal_capacity_two_gpus_splits_evenly() {
        let cost = uniform(48, GB, 0, 0);
        let devices = [(0usize, 32 * GB), (1usize, 32 * GB)];
        let p = plan_by_capacity(&cost, &devices).expect("48 GB across 2x32 GB fits");
        assert_well_formed(&p, 48);
        assert_fits(&p, &devices);
        assert_eq!(counts(&p), vec![24, 24]);
    }

    /// The property `plan_balanced` cannot express: a 3:1 capacity ratio must
    /// produce a ~3:1 layer split, not an even one that overruns the small card.
    #[test]
    fn uneven_capacity_splits_in_proportion_not_evenly() {
        let cost = uniform(40, GB, 0, 0);
        let devices = [(0usize, 30 * GB), (1usize, 10 * GB)];
        let p = plan_by_capacity(&cost, &devices).expect("40 GB across 30+10 GB fits exactly");
        assert_well_formed(&p, 40);
        assert_fits(&p, &devices);
        assert_eq!(counts(&p), vec![30, 10], "layers must follow capacity, not card count");
        // An even split would have put 20 GB on the 10 GB card.
        assert!(counts(&p) != vec![20, 20]);
    }

    /// Genericity over device COUNT: three cards, three different capacities.
    #[test]
    fn three_gpus_with_three_different_capacities() {
        let cost = uniform(36, GB, 0, 0);
        let devices = [(0usize, 8 * GB), (1usize, 16 * GB), (2usize, 24 * GB)];
        let p = plan_by_capacity(&cost, &devices).expect("36 GB across 8+16+24 fits");
        assert_eq!(p.len(), 3);
        assert_well_formed(&p, 36);
        assert_fits(&p, &devices);
        let c = counts(&p);
        assert!(c[0] < c[1] && c[1] < c[2], "layer counts must increase with capacity: {c:?}");
        assert_eq!(c.iter().sum::<usize>(), 36);
    }

    /// Four cards, and endpoint weights that make the two END stages heavier
    /// per layer - the endpoint stages must give up layers for them.
    #[test]
    fn four_gpus_account_for_the_endpoint_weights() {
        let cost = uniform(32, GB, 6 * GB, 6 * GB);
        let devices = [(0usize, 16 * GB), (1usize, 16 * GB), (2usize, 16 * GB), (3usize, 16 * GB)];
        let p = plan_by_capacity(&cost, &devices).expect("44 GB across 4x16 GB fits");
        assert_well_formed(&p, 32);
        assert_fits(&p, &devices);
        let c = counts(&p);
        assert!(c[0] < c[1] && c[3] < c[2], "the embed/head stages must carry fewer layers: {c:?}");
        // The embed stage really is charged the embedding.
        assert_eq!(p[0].bytes, c[0] as u64 * GB + 6 * GB);
        assert_eq!(p[3].bytes, c[3] as u64 * GB + 6 * GB);
    }

    /// Non-uniform layers (a real checkpoint: some layers quantized, some not)
    /// are placed by their ACTUAL bytes, not by layer count.
    #[test]
    fn non_uniform_layers_are_placed_by_real_bytes() {
        // Four fat layers then eight thin ones: an even 6/6 count split would
        // put 4 fat + 2 thin (18 GB) on card 0, which does not fit 12 GB.
        let mut per_layer = vec![4 * GB; 4];
        per_layer.extend(vec![GB; 8]);
        let cost = LayerBytes { per_layer, embed: 0, head: 0 };
        let devices = [(0usize, 12 * GB), (1usize, 12 * GB)];
        let p = plan_by_capacity(&cost, &devices).expect("24 GB across 2x12 GB fits");
        assert_well_formed(&p, 12);
        assert_fits(&p, &devices);
        assert_ne!(counts(&p), vec![6, 6], "an even COUNT split would overrun card 0");
        assert_eq!(p[0].bytes + p[1].bytes, cost.total());
    }

    /// Infeasible is `None`, never a plan that overruns a card. This is the
    /// difference between "we told you it does not fit" and an OOM ten
    /// minutes into a load.
    #[test]
    fn a_model_that_does_not_fit_reports_none() {
        let cost = uniform(10, 4 * GB, 0, 0); // 40 GB
        assert!(plan_by_capacity(&cost, &[(0, 8 * GB), (1, 8 * GB)]).is_none(), "40 GB must not 'fit' 16 GB");
        assert!(plan_fewest_devices(&cost, &[(0, 8 * GB), (1, 8 * GB)]).is_none());
        // One indivisible layer bigger than any single card is also infeasible
        // however many cards there are - layer-range sharding cannot split a layer.
        let big = LayerBytes { per_layer: vec![20 * GB, GB], embed: 0, head: 0 };
        assert!(plan_by_capacity(&big, &[(0, 8 * GB), (1, 8 * GB), (2, 8 * GB)]).is_none());
    }

    /// A stage may legitimately end up EMPTY when capacity is lopsided enough;
    /// the plan must stay well-formed rather than silently dropping a device.
    #[test]
    fn a_tiny_card_may_take_zero_layers_and_the_plan_stays_wellformed() {
        let cost = uniform(8, GB, 0, 0);
        let devices = [(0usize, 64 * GB), (1usize, GB)];
        let p = plan_by_capacity(&cost, &devices).expect("fits on card 0 alone");
        assert_eq!(p.len(), 2, "every named device still gets a stage");
        assert_well_formed(&p, 8);
        assert_fits(&p, &devices);
    }

    #[test]
    fn fewest_devices_prefers_one_card_when_the_model_fits_it() {
        let cost = uniform(24, GB, 0, 0);
        let devices = [(0usize, 32 * GB), (1usize, 32 * GB), (2usize, 32 * GB)];
        let p = plan_fewest_devices(&cost, &devices).expect("24 GB fits one 32 GB card");
        assert_eq!(p.len(), 1, "a model that fits one card must not be spread across three");
        assert!(p[0].shard.is_whole(24));
        assert_eq!(p[0].bytes, 24 * GB);
    }

    #[test]
    fn fewest_devices_grows_only_as_far_as_needed() {
        let cost = uniform(24, GB, 0, 0);
        // 24 GB needs two 16 GB cards, not all four.
        let devices = [(0usize, 16 * GB), (1usize, 16 * GB), (2usize, 16 * GB), (3usize, 16 * GB)];
        let p = plan_fewest_devices(&cost, &devices).expect("fits two cards");
        assert_eq!(p.len(), 2);
        assert_fits(&p, &devices[..2]);
    }

    /// Deterministic: the same inputs must always give the same plan (a
    /// placement that varied run to run would make a resident's `estimate`
    /// and its `activate` disagree about which device holds what).
    #[test]
    fn placement_is_deterministic() {
        let cost = uniform(31, GB, 3 * GB, 5 * GB);
        let devices = [(0usize, 20 * GB), (1usize, 13 * GB), (2usize, 17 * GB)];
        let first = plan_by_capacity(&cost, &devices).expect("fits");
        for _ in 0..8 {
            assert_eq!(plan_by_capacity(&cost, &devices).expect("fits"), first);
        }
    }

    #[test]
    fn zero_devices_is_not_placeable() {
        let cost = uniform(4, GB, 0, 0);
        assert!(plan_by_capacity(&cost, &[]).is_none());
        assert!(plan_fewest_devices(&cost, &[]).is_none());
    }

    // ---- streamed placement (StreamPlan) ----

    /// Contiguous, complete, endpoints marked exactly once, no empty stage -
    /// the invariant a streaming loop depends on: every layer runs exactly
    /// once, in order, and every opened device has work to do.
    fn assert_plan_well_formed(p: &StreamPlan, n_layers: usize) {
        let st = p.stages();
        assert_eq!(st[0].start, 0, "the first stage must start at layer 0");
        assert_eq!(st[st.len() - 1].end, n_layers, "the last stage must end at n_layers");
        for w in st.windows(2) {
            assert_eq!(w[0].end, w[1].start, "stage ranges must be contiguous with no gap or overlap");
        }
        assert_eq!(st.iter().filter(|s| s.embed).count(), 1, "exactly one embed stage");
        assert_eq!(st.iter().filter(|s| s.head).count(), 1, "exactly one head stage");
        assert_eq!(p.n_layers(), n_layers);
        for l in 0..n_layers {
            let s = p.stage_of(l);
            assert!(st[s].owns(l), "stage_of({l}) = {s} does not own it");
        }
    }

    /// A resident plan budgets each card from what is free on it right now
    /// (`gpu_core::capacity`), never from its size: a card whose total was
    /// planned against, with the driver's own share and another process's
    /// allocations ignored, is a card the plan overfills.
    #[test]
    fn cards_offer_their_available_bytes_less_the_reserve_not_their_size() {
        const GIB: u64 = 1 << 30;
        let gpus = two_card_selection("gpu");
        let cards = gpu_core::capacity::with_available(Some(10 * GIB), || StreamPlan::cards_over(&gpus, 3 * GIB));
        assert_eq!(cards.len(), 2, "{cards:?}");
        assert!(cards.iter().all(|&(_, usable)| usable == 7 * GIB), "{cards:?}");
        let full = gpu_core::capacity::with_available(Some(2 * GIB), || StreamPlan::cards_over(&gpus, 3 * GIB));
        assert!(full.is_empty(), "a card with less free than the reserve offers nothing: {full:?}");
    }

    /// The concrete case this exists for: MiniMax-H3's 50 blocks over two
    /// cards must actually be split across both, balanced, not left on one.
    #[test]
    fn fifty_blocks_over_two_cards_are_split_across_both() {
        let cost = ShardCost { n_layers: 50, per_layer: 606e6, embed: 700e6, head: 30e6, boundary_words: 1 };
        let p = StreamPlan::balanced(&cost, &[0, 1]);
        assert_eq!(p.n_stages(), 2);
        assert!(p.is_split());
        assert_plan_well_formed(&p, 50);
        assert_eq!(p.stages()[0].gpu_index, 0);
        assert_eq!(p.stages()[1].gpu_index, 1);
        let counts: Vec<usize> = p.stages().iter().map(|s| s.end - s.start).collect();
        assert_eq!(counts.iter().sum::<usize>(), 50);
        // Neither card is left idle, and the split is genuinely balanced
        // rather than a token block handed to the second card.
        assert!(counts.iter().all(|&c| c >= 20), "both cards must carry a real share of the stack: {counts:?}");
        // The token refiner rides on the embed stage, so that stage gives up
        // layers for it - the balance is cost-modelled, never a 50/50 rule.
        assert!(counts[0] < counts[1], "the endpoint-weight-carrying stage must take fewer blocks: {counts:?}");
        assert_eq!(p.stage_of(0), 0);
        assert_eq!(p.stage_of(49), 1);
    }

    /// An odd block count and three cards still cover every block exactly
    /// once - the genericity the machine shape decides, not a hardcoded halve.
    #[test]
    fn an_odd_block_count_over_three_cards_still_covers_every_block() {
        let cost = ShardCost { n_layers: 37, per_layer: 1.0, embed: 2.0, head: 1.0, boundary_words: 1 };
        let p = StreamPlan::balanced(&cost, &[0, 1, 2]);
        assert_eq!(p.n_stages(), 3);
        assert_plan_well_formed(&p, 37);
    }

    /// One card, no cards named, and the opt-out all resolve to the single
    /// ambient stage - byte for byte the un-sharded path.
    #[test]
    fn one_card_or_none_resolves_to_a_single_ambient_stage() {
        let cost = ShardCost { n_layers: 12, per_layer: 1.0, embed: 1.0, head: 1.0, boundary_words: 1 };
        for p in [StreamPlan::balanced(&cost, &[]), StreamPlan::single(12)] {
            assert_eq!(p.n_stages(), 1);
            assert!(!p.is_split());
            assert!(p.stages()[0].is_whole(12));
            assert_eq!(p.stages()[0].gpu_index, Shard::ANY_GPU);
            assert_plan_well_formed(&p, 12);
        }
        // One named card is still one stage, pinned to that card.
        let one = StreamPlan::balanced(&cost, &[1]);
        assert_eq!(one.n_stages(), 1);
        assert_eq!(one.stages()[0].gpu_index, 1);
        assert!(one.stages()[0].is_whole(12));
    }

    /// More cards than layers must not open a device for an empty stage:
    /// a stage with no blocks costs a real device and a real allocator pool
    /// and runs nothing.
    #[test]
    fn more_cards_than_layers_uses_only_as_many_as_there_are_layers() {
        let cost = ShardCost { n_layers: 2, per_layer: 1.0, embed: 0.0, head: 0.0, boundary_words: 1 };
        let p = StreamPlan::balanced(&cost, &[0, 1, 2, 3]);
        assert_eq!(p.n_stages(), 2, "four cards, two layers: only two stages");
        assert_plan_well_formed(&p, 2);
        for s in p.stages() {
            assert!(s.end > s.start, "no stage may be empty: {:?}", p.stages());
        }
    }

    /// `auto` must never name a card outside what this process may schedule
    /// on, and must degrade to a single stage rather than a half-formed split.
    /// Machine-shape-independent: it asserts the INVARIANT against whatever
    /// this box really has, so it is meaningful on a two-card box, a one-card
    /// box and a GPU-less runner alike.
    #[test]
    fn auto_stays_inside_the_schedulable_set() {
        let cost = ShardCost { n_layers: 8, per_layer: 1.0, embed: 1.0, head: 1.0, boundary_words: 1 };
        let p = StreamPlan::auto(&cost, None);
        assert_plan_well_formed(&p, 8);
        let set = gpu_core::devices::ambient_compute_set();
        if !stream_shard_enabled() || set.backend == gpu_core::devices::Backend::Cpu || set.gpus.len() < 2 {
            assert!(!p.is_split(), "fewer than two schedulable cards must resolve a single stage");
            return;
        }
        assert!(p.is_split(), "two schedulable cards must produce a genuinely split plan");
        for s in p.stages() {
            assert!(set.gpus.contains(&(s.gpu_index as u32)), "auto named gpu{} outside the schedulable set {:?}", s.gpu_index, set.gpus);
        }
    }

    /// A device token that names ONE card is an instruction and must not be
    /// spread; a token that names a backend ("gpu", "vulkan") names every card
    /// behind it and must be. Collapsing the latter to one card is exactly the
    /// "asked for the GPUs, ran on gpu0 while gpu1 idled" bug.
    #[test]
    fn a_named_card_never_splits_but_a_named_backend_may() {
        let cost = ShardCost { n_layers: 8, per_layer: 1.0, embed: 1.0, head: 1.0, boundary_words: 1 };
        assert!(!StreamPlan::auto_over(&cost, &two_card_selection("gpu0")).is_split(), "an explicitly named card must stay one stage");
        assert!(!StreamPlan::auto_over(&cost, &two_card_selection("cpu")).is_split(), "a CPU-backend run has no cards to split across");
        assert!(StreamPlan::auto_over(&cost, &two_card_selection("gpu")).is_split(), "\"gpu\" names every card, not card 0");
    }

    /// `token` resolved against a two-card machine, whatever this one has: the planner's rules are about the
    /// selection, so a GPU-less runner (or one with its cards hidden) checks them as well as a two-card box.
    fn two_card_selection(token: &str) -> gpu_core::devices::ComputeSet {
        use gpu_core::devices::{Backend, DeviceSpec, Inventory};
        let machine = Inventory { gpus: 2, cpu_cores: 4, npus: 0, gpu_backend: Backend::Wgpu, cuda_cards: 0, cuda_hidden: 0 };
        DeviceSpec::parse(token).and_then(|s| s.resolve(&machine)).unwrap_or_else(|e| panic!("{token}: {e}"))
    }

    /// `open_stage` on an ambient (un-pinned) stage is a plain call - the
    /// single-device path must not depend on a GPU existing at all.
    #[test]
    fn open_stage_on_an_ambient_plan_is_a_straight_call() {
        let p = StreamPlan::single(4);
        assert_eq!(p.open_stage(0, || 41 + 1), Ok(42));
        assert!(p.open_stage(1, || ()).is_err(), "a stage index the plan does not have must be an error");
    }

    #[test]
    fn describe_names_every_stage_and_its_card() {
        let cost = ShardCost { n_layers: 10, per_layer: 1.0, embed: 0.0, head: 0.0, boundary_words: 1 };
        assert_eq!(StreamPlan::balanced(&cost, &[0, 1]).describe(), "gpu0:0..5 gpu1:5..10");
        assert_eq!(StreamPlan::single(10).describe(), "ambient:0..10");
    }
}
