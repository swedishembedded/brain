// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements memory-bounded training and serving of large models for its clients. If your
// team needs expertise in fitting a model, its optimizer, activations and KV cache into a fixed GPU then you can
// procure our services by sending an email to info@swedishembedded.com.

//! The global memory planner: weights, gradients, optimizer state, activations, KV cache, staging and
//! transfer buffers are separate [`Category`]s, each with an ordered list of [`Variant`]s (ways to hold it,
//! largest first), and [`plan`] picks the variants that fit a [`Capacity`] BEFORE anything is loaded.
//!
//! # Decision order
//!
//! Levers are applied in a fixed order, each only while the total still does not fit and only if the caller
//! authorized it ([`Authorized`]):
//!
//! 1. preserve quantized storage - not a lever but a rule: a category's first variant is what is stored on disk,
//!    and no variant may be larger than the one before it, so the planner can never expand weights;
//! 2. [`Lever::OptimizerState`] (narrower moment formats), 3. [`Lever::Recompute`], 4. [`Lever::ActivationPrecision`]
//!    (only variants marked `validated`), 5. [`Lever::Offload`] (device bytes move to host bytes, which must fit),
//!    6. [`Lever::ConvertWeights`] (an explicit, recorded Convert of the frozen base to a narrower format: only for a
//!    caller that authorized it), 7. [`Lever::CompactKv`] (a smaller [`crate::kv_tier::KvTier`], for rollouts),
//!    8. [`Lever::Microbatch`].
//!
//! Every choice the planner makes is recorded in the [`PlanReport`] (there is no silent precision change), and
//! when nothing authorized fits it refuses with the arithmetic ([`PlanError::DoesNotFit`]).
//!
//! Staging and transfer demands come from the checkpoint crate's [`checkpoint::packed::MemoryBudget`]
//! ([`staging_variant`]): the planner charges the configured cap, which is the contract's bound.

use std::collections::BTreeSet;
use std::fmt;

use checkpoint::packed::{MemoryBudget, Pool};
pub use paramstore::precision::ParamPrecision;

use crate::kv_tier::KvTier;
use crate::saved::{SavedFormat, SavedLayout, SavedPolicy};

/// What a block of memory is for. Reported separately, never merged.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Category {
    Weights,
    Grads,
    /// Recurrent / decode state that is neither KV nor activations (a hybrid decoder's GDN state).
    DecodeState,
    OptimizerState,
    Activations,
    Kv,
    Staging,
    Transfers,
}

/// The ways the planner may shrink the device footprint, in the order it tries them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Lever {
    /// The category's stored form; never a decision.
    Base,
    OptimizerState,
    Recompute,
    ActivationPrecision,
    Offload,
    /// Convert the frozen base to a narrower storage format (bf16 -> NF4 / int8). Never implicit.
    ConvertWeights,
    CompactKv,
    Microbatch,
}

/// One way to hold a category: bytes on the device and bytes on the host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Variant {
    pub lever: Lever,
    pub label: String,
    pub device_bytes: u64,
    pub host_bytes: u64,
    /// Whether accuracy was measured for this variant (required of [`Lever::ActivationPrecision`]).
    pub validated: bool,
}

impl Variant {
    pub fn new(lever: Lever, label: impl Into<String>, device_bytes: u64, host_bytes: u64) -> Variant {
        Variant { lever, label: label.into(), device_bytes, host_bytes, validated: true }
    }

    /// Mark a variant whose accuracy has not been measured; the planner will not pick it.
    pub fn unvalidated(mut self) -> Variant {
        self.validated = false;
        self
    }
}

/// A category and its variants, the first being the preferred (stored / highest precision) one.
#[derive(Clone, Debug)]
pub struct Demand {
    pub category: Category,
    pub variants: Vec<Variant>,
}

impl Demand {
    /// A demand with one fixed variant (weights as stored, gradients, ...).
    pub fn fixed(category: Category, label: impl Into<String>, device_bytes: u64) -> Demand {
        Demand { category, variants: vec![Variant::new(Lever::Base, label, device_bytes, 0)] }
    }

    /// A demand with alternatives. The first must be [`Lever::Base`] and device bytes must not grow along
    /// the list, so applying a lever can only shrink the footprint.
    pub fn with_variants(category: Category, variants: Vec<Variant>) -> Result<Demand, PlanError> {
        let bad = |why: String| PlanError::InvalidDemand { category, why };
        let Some(first) = variants.first() else { return Err(bad("no variants".into())) };
        if first.lever != Lever::Base {
            return Err(bad(format!("the first variant {:?} must be the stored form (Lever::Base)", first.label)));
        }
        if let Some(w) = variants.windows(2).find(|w| w[1].device_bytes > w[0].device_bytes) {
            return Err(bad(format!("variant {:?} ({} B) is larger than {:?} ({} B) before it", w[1].label, w[1].device_bytes, w[0].label, w[0].device_bytes)));
        }
        Ok(Demand { category, variants })
    }
}

/// The KV cache as variants over `tiers`: `bytes(tier)` is that tier's whole-cache device bytes
/// (the caller knows its layout: windows per slot, a paged pool, a layer subset). The first tier
/// is the requested one and the [`Lever::Base`]; only tiers strictly smaller than it follow, largest
/// first, each a [`Lever::CompactKv`] step - the planner never proposes a bigger cache.
pub fn kv_demand_with(requested: KvTier, tiers: &[KvTier], bytes: impl Fn(KvTier) -> u64) -> Result<Demand, PlanError> {
    let base = bytes(requested);
    let mut smaller: Vec<KvTier> = tiers.iter().copied().filter(|&t| bytes(t) < base).collect();
    smaller.sort_by_key(|&t| std::cmp::Reverse(bytes(t)));
    smaller.dedup_by_key(|t| bytes(*t));
    let mut variants = vec![Variant::new(Lever::Base, requested.as_str(), base, 0)];
    variants.extend(smaller.iter().map(|t| Variant::new(Lever::CompactKv, t.as_str(), bytes(*t), 0)));
    Demand::with_variants(Category::Kv, variants)
}

/// The KV cache of `n_layers` full-attention layers holding `rows` token rows, starting from the
/// largest of `tiers` and offering each smaller one.
pub fn kv_demand(n_layers: u64, rows: u64, kv_stride: u64, head_dim: u64, tiers: &[KvTier]) -> Result<Demand, PlanError> {
    let bytes = |t: KvTier| n_layers * 2 * t.plane_bytes(rows, kv_stride, head_dim);
    let Some(&largest) = tiers.iter().max_by_key(|&&t| bytes(t)) else { return Err(PlanError::InvalidDemand { category: Category::Kv, why: "no tiers".into() }) };
    kv_demand_with(largest, tiers, bytes)
}

/// The staging demand of loads sharing `budget`: its configured host cap and pinned cap, charged in full
/// (host bytes are not device bytes, so they count against the host capacity).
pub fn staging_variant(budget: &MemoryBudget) -> Demand {
    let host = budget.stats(Pool::HostStaging).capacity;
    let pinned = budget.stats(Pool::Pinned).capacity;
    Demand { category: Category::Staging, variants: vec![Variant::new(Lever::Base, "bounded staging", 0, host + pinned)] }
}

/// Activation bytes per token per unit of `layers * width`, calibrated on the 27B (64 layers, width 5120): 78 GiB at 16K
/// tokens against 67 GiB at 8K for the bf16 base is 1.4 MiB per token. An estimate for planning a step before a model is
/// loaded, not a measurement of any one trainer.
const ACTIVATION_BYTES_PER_TOKEN_PER_LAYER_WIDTH: f64 = 1.4 * 1048576.0 / (64.0 * 5120.0);

/// The share a training reservation adds to the bytes its step's buffers come to ([`train_reservation`]), for the
/// allocator's rounding and the buffers an estimate does not itemise.
pub const TRAIN_MARGIN_PERCENT: u64 = 10;

/// The device context and the libraries' workspace (kernels, a GEMM library's scratch) a training run holds on a
/// card beside its buffers ([`train_reservation`]).
pub const TRAIN_DEVICE_CONTEXT_BYTES: u64 = 2 << 30;

/// What a training run reserves for a step whose buffers come to `modelled` bytes: those plus
/// [`TRAIN_MARGIN_PERCENT`], the device context ([`TRAIN_DEVICE_CONTEXT_BYTES`]) and, on a card of `card_bytes`, the
/// freed blocks its backend keeps for reuse ([`gpu_core::runtime::block_cache_cap`], `--block-cache-mb`). The one
/// rule every training footprint adds to its own buffers, and what a card's measured peak is held to.
pub fn train_reservation(modelled: u64, card_bytes: Option<u64>) -> u64 {
    modelled + modelled * TRAIN_MARGIN_PERCENT / 100 + TRAIN_DEVICE_CONTEXT_BYTES + card_bytes.map_or(0, gpu_core::runtime::block_cache_cap)
}

/// The most a step's buffers may come to for the run's [`train_reservation`] to fit a card of `card_bytes`: the
/// capacity a trainer that plans its own placement plans in, so the plan it makes is one the scheduler admits.
pub fn train_room(card_bytes: u64) -> u64 {
    let fixed = TRAIN_DEVICE_CONTEXT_BYTES + gpu_core::runtime::block_cache_cap(card_bytes);
    card_bytes.saturating_sub(fixed) * 100 / (100 + TRAIN_MARGIN_PERCENT)
}

/// Estimated activation bytes of one step over `tokens` tokens of a `layers`-deep, `width`-wide decoder.
pub fn calibrated_activation_bytes(tokens: u32, layers: u64, width: u64) -> u64 {
    (ACTIVATION_BYTES_PER_TOKEN_PER_LAYER_WIDTH * tokens as f64 * layers as f64 * width as f64) as u64
}

/// The largest `n` in `[lo, hi]` for which `fits(n)`, for a cost that grows with `n` (a context, a KV pool, a batch);
/// `None` when not even `lo` fits. The one search every sizing that shrinks a plan to a device uses: a bisection, so
/// the answer is the largest that fits rather than the last of a series of halvings.
pub fn largest_fitting(lo: u32, hi: u32, fits: impl Fn(u32) -> bool) -> Option<u32> {
    if !fits(lo) {
        return None;
    }
    let (mut lo, mut hi) = (lo, hi.max(lo));
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    Some(lo)
}

/// The device bytes of every demand at its preferred (stored) variant: what a sizing costs before
/// any lever is pulled.
pub fn device_total(demands: &[Demand]) -> u64 {
    demands.iter().map(|d| d.variants[0].device_bytes).sum()
}

/// One line per category, for a log: `weights 12.00 GiB + kv 2.50 GiB + ... = 15.2 GiB`.
pub fn summary(demands: &[Demand]) -> String {
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let parts: Vec<String> = demands.iter().map(|d| format!("{:?} {:.2} GiB ({})", d.category, gib(d.variants[0].device_bytes), d.variants[0].label)).collect();
    format!("{} = {:.2} GiB", parts.join(" + "), gib(device_total(demands)))
}

/// The device bytes of every demand of `category` at its preferred variant.
pub fn category_total(demands: &[Demand], category: Category) -> u64 {
    demands.iter().filter(|d| d.category == category).map(|d| d.variants[0].device_bytes).sum()
}

/// Decode rows the base per-card reserve of a server covers: up to this many,
/// a recorded decode step's launch workspace was measured to fit beside the
/// planned bytes in the reserve every card keeps anyway.
pub const RESERVE_COVERED_ROWS: u32 = 16;

/// Launch workspace a recorded decode step needs per row past
/// [`RESERVE_COVERED_ROWS`], per unit of `layers * d_model`, as the ratio
/// `bytes / (layers * d_model)`. Calibrated on
/// Qwen3.8-27B-FP8 (64 layers, width 5120) on one 96 GB card at 64 rows: 12
/// GiB beyond the base reserve served 64 concurrent requests without a device
/// out-of-memory failure, 4 GiB did not (1 GiB per 4 rows above 16). Scaled to
/// another model by its own depth and width: an estimate, not a measurement of
/// that model.
const STEP_WORKSPACE_PER_ROW: (u128, u128) = ((1 << 30) / 4, 64 * 5120);

/// The widths of a served decoder that set its activation peak, read from the
/// model's own configuration ([`Self::serve_peak_bytes`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecoderWidths {
    pub layers: u64,
    pub d_model: u64,
    /// The query projection's width (heads times head dimension).
    pub q_width: u64,
    /// The key projection's width; the value projection has the same.
    pub kv_width: u64,
    /// The widest feed-forward one row passes through: the MLP's intermediate
    /// width, or for a mixture of experts its active experts' and shared
    /// expert's together.
    pub ffn_width: u64,
    pub vocab: u64,
}

impl DecoderWidths {
    /// The fp32 bytes live at the peak of one forward over `rows` rows that
    /// computes logits for `logit_rows` of them: the residual stream, its
    /// normed copy and the attention output; the query, key and value
    /// projections; the feed-forward's gate, up and product; the logits.
    pub fn forward_bytes(&self, rows: u32, logit_rows: u32) -> u64 {
        let per_row = 3 * self.d_model + self.q_width + 2 * self.kv_width + 3 * self.ffn_width;
        4 * (u64::from(rows) * per_row + u64::from(logit_rows) * self.vocab)
    }

    /// The launch workspace of a recorded decode step over `rows` rows beyond
    /// what the base reserve covers (`STEP_WORKSPACE_PER_ROW`).
    pub fn step_workspace_bytes(&self, rows: u32) -> u64 {
        let (bytes, per) = STEP_WORKSPACE_PER_ROW;
        let past = u128::from(rows.saturating_sub(RESERVE_COVERED_ROWS));
        u64::try_from(past * u128::from(self.layers) * u128::from(self.d_model) * bytes / per).unwrap_or(u64::MAX)
    }

    /// The peak activation bytes a served decoder allocates beyond its
    /// weights, KV and state: the wider of a decode step over `decode_rows`
    /// (logits for every row) and a prefill chunk of `prefill_rows` (logits
    /// for one), plus the decode batch's launch workspace. What a resident
    /// declares as `MemCost::activation`.
    pub fn serve_peak_bytes(&self, decode_rows: u32, prefill_rows: u32) -> u64 {
        self.forward_bytes(decode_rows, decode_rows).max(self.forward_bytes(prefill_rows, 1)) + self.step_workspace_bytes(decode_rows)
    }
}

/// What the machine offers.
#[derive(Clone, Copy, Debug)]
pub struct Capacity {
    pub device_bytes: u64,
    pub host_bytes: u64,
}

impl Capacity {
    /// What the device a model built on the process's compute set lands on, and the host, can give right now: the
    /// selected card's free bytes, or the host's for a process that runs on the CPU (which probes no card), and the
    /// kernel's `MemAvailable`. A quantity the platform does not report is unbounded here (the planner then cannot
    /// refuse on it), never invented. A caller holding the model's handle measures it with [`Self::measured_for`].
    pub fn measured() -> Capacity {
        let host = host_available_bytes();
        let set = gpu_core::devices::ambient_compute_set();
        let device = if set.gpus.is_empty() && !set.software { host } else { gpu_core::capacity::available_here() };
        Capacity { device_bytes: device.unwrap_or(u64::MAX), host_bytes: host.unwrap_or(u64::MAX) }
    }

    /// What `gpu`'s own memory and the host can give right now: the free bytes of the card the handle lives on, or
    /// for a handle whose memory is the host's, the host's. Never the process's selected card: a model built on the
    /// CPU plans against the host and probes no card.
    pub fn measured_for(gpu: &gpu_core::Gpu) -> Capacity {
        let host = host_available_bytes();
        let device = match gpu.card() {
            Some(card) => gpu_core::capacity::available_for(card),
            None => host,
        };
        Capacity { device_bytes: device.unwrap_or(u64::MAX), host_bytes: host.unwrap_or(u64::MAX) }
    }
}

/// `MemAvailable` from `/proc/meminfo` in bytes; `None` off Linux or when it cannot be read.
pub fn host_available_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib: u64 = text.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?.split_whitespace().next()?.parse().ok()?;
    Some(kib * 1024)
}

/// The levers the caller allows the planner to pull.
#[derive(Clone, Debug)]
pub struct Authorized(BTreeSet<Lever>);

impl Authorized {
    pub fn none() -> Authorized {
        Authorized(BTreeSet::new())
    }

    pub fn only(levers: &[Lever]) -> Authorized {
        Authorized(levers.iter().copied().collect())
    }

    pub fn all() -> Authorized {
        Authorized::only(&[Lever::OptimizerState, Lever::Recompute, Lever::ActivationPrecision, Lever::Offload, Lever::ConvertWeights, Lever::CompactKv, Lever::Microbatch])
    }

    fn allows(&self, lever: Lever) -> bool {
        self.0.contains(&lever)
    }
}

/// One choice the planner made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decision {
    pub category: Category,
    pub lever: Lever,
    pub from: String,
    pub to: String,
    pub device_bytes_saved: u64,
}

/// What a plan holds, per category, and every decision that led there.
#[derive(Clone, Debug)]
pub struct PlanReport {
    pub chosen: Vec<(Category, Variant)>,
    pub decisions: Vec<Decision>,
    pub device_bytes: u64,
    pub host_bytes: u64,
}

impl PlanReport {
    pub fn variant(&self, category: Category) -> Option<&Variant> {
        self.chosen.iter().find(|(c, _)| *c == category).map(|(_, v)| v)
    }
}

impl fmt::Display for PlanReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (c, v) in &self.chosen {
            writeln!(f, "  {c:?}: {} ({} B device, {} B host)", v.label, v.device_bytes, v.host_bytes)?;
        }
        for d in &self.decisions {
            writeln!(f, "  decision: {:?} {:?} {} -> {} (saves {} B)", d.lever, d.category, d.from, d.to, d.device_bytes_saved)?;
        }
        write!(f, "  total: {} B device, {} B host", self.device_bytes, self.host_bytes)
    }
}

#[derive(Clone, Debug)]
pub enum PlanError {
    InvalidDemand { category: Category, why: String },
    /// Nothing authorized fits: the plan with every authorized lever applied, for the message.
    DoesNotFit { capacity: Capacity, best: PlanReport },
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlanError::InvalidDemand { category, why } => write!(f, "invalid {category:?} demand: {why}"),
            PlanError::DoesNotFit { capacity, best } => write!(
                f,
                "does not fit: the smallest plan the authorized levers reach needs {} B device and {} B host, the machine has {} B and {} B\n{best}",
                best.device_bytes, best.host_bytes, capacity.device_bytes, capacity.host_bytes
            ),
        }
    }
}

impl std::error::Error for PlanError {}

fn totals(chosen: &[usize], demands: &[Demand]) -> (u64, u64) {
    demands.iter().zip(chosen).fold((0, 0), |(d, h), (demand, &i)| (d + demand.variants[i].device_bytes, h + demand.variants[i].host_bytes))
}

/// Choose one variant per demand so the total fits `capacity`, pulling only authorized levers, in the
/// module's order and no further than needed; refuse with the arithmetic when nothing authorized fits.
pub fn plan(demands: &[Demand], capacity: Capacity, authorized: &Authorized) -> Result<PlanReport, PlanError> {
    let mut chosen = vec![0usize; demands.len()];
    let mut decisions = Vec::new();
    let fits = |chosen: &[usize]| {
        let (d, h) = totals(chosen, demands);
        d <= capacity.device_bytes && h <= capacity.host_bytes
    };
    const ORDER: [Lever; 7] = [Lever::OptimizerState, Lever::Recompute, Lever::ActivationPrecision, Lever::Offload, Lever::ConvertWeights, Lever::CompactKv, Lever::Microbatch];
    'levers: for lever in ORDER {
        if !authorized.allows(lever) {
            continue;
        }
        for (ci, demand) in demands.iter().enumerate() {
            loop {
                if fits(&chosen) {
                    break 'levers;
                }
                // The next variant of THIS lever after the current choice; variants of other levers between them
                // (an unauthorized rung) are skipped, which cannot grow the device bytes.
                let Some(next) = (chosen[ci] + 1..demand.variants.len()).find(|&i| demand.variants[i].lever == lever) else { break };
                let v = &demand.variants[next];
                if lever == Lever::ActivationPrecision && !v.validated {
                    break;
                }
                let mut trial = chosen.clone();
                trial[ci] = next;
                // A step that overflows the host (offload) is not taken.
                if totals(&trial, demands).1 > capacity.host_bytes {
                    break;
                }
                let from = &demand.variants[chosen[ci]];
                decisions.push(Decision { category: demand.category, lever, from: from.label.clone(), to: v.label.clone(), device_bytes_saved: from.device_bytes - v.device_bytes });
                chosen = trial;
            }
        }
    }
    let (device_bytes, host_bytes) = totals(&chosen, demands);
    let report = PlanReport { chosen: demands.iter().zip(&chosen).map(|(d, &i)| (d.category, d.variants[i].clone())).collect(), decisions, device_bytes, host_bytes };
    if fits(&chosen) {
        Ok(report)
    } else {
        Err(PlanError::DoesNotFit { capacity, best: report })
    }
}

/// What a training run holds, described the way the trainers know it: the frozen base as placed, the trainable
/// manifest with its [`paramstore::precision::ParamPrecision`] (value, gradient, master copy, optimizer-state
/// format - the physical byte accounting of `paramstore`), and the activations of one step.
#[derive(Clone, Debug)]
pub struct TrainingFootprint {
    /// Physical device bytes of the frozen base (`paramstore::dtype::Destination` accounting), 0 for a full fine-tune.
    pub frozen_weight_bytes: u64,
    /// `(name, elements)` of every trainable parameter.
    pub trainable: Vec<(String, usize)>,
    pub precision: ParamPrecision,
    /// Optimizer state slots per parameter (2 for AdamW, 1 for Lion / SGD momentum).
    pub moment_slots: usize,
    /// Block size of the 8-bit state format offered as the narrowest rung.
    pub int8_block: u32,
    /// The optimizer state already lives in host memory (the full fine-tune's layout); it then costs host bytes only.
    pub optimizer_state_on_host: bool,
    /// Activation bytes of one step when every layer's are kept, and when each layer is rebuilt in the backward
    /// (`None`: this trainer cannot recompute).
    pub activation_bytes: u64,
    pub recompute_activation_bytes: Option<u64>,
    /// The layer-boundary residual stream inside `recompute_activation_bytes` (full precision there). When the
    /// trainer can hold it narrower ([`SavedPolicy::Quantized`]), the planner also offers those rungs.
    pub saved_boundaries: Option<SavedLayout>,
}

/// The planner categories of a training run. Optimizer state is offered as the `optimizer_state_ladder` from the
/// requested format down to 8-bit blocks (every rung counts its scales) and, if it is on the device, as an
/// offload to host memory; activations as keep, then recompute when the trainer can.
pub fn training_demands(f: &TrainingFootprint) -> Result<Vec<Demand>, PlanError> {
    use paramstore::precision::StateFormat;
    let numel: usize = f.trainable.iter().map(|(_, n)| *n).sum();
    let bytes = f.precision.bytes(numel, f.moment_slots);
    let mut demands = vec![Demand::fixed(Category::Weights, "frozen base", f.frozen_weight_bytes), Demand::fixed(Category::Weights, "trainable values", bytes.value), Demand::fixed(Category::Grads, "gradients", bytes.grad)];
    if bytes.master > 0 {
        demands.push(Demand::fixed(Category::Weights, "master copy", bytes.master));
    }
    let ladder = paramstore::precision::optimizer_state_ladder(&f.trainable, f.moment_slots, f.int8_block);
    let requested = ladder.iter().position(|(fmt, _)| *fmt == f.precision.state).unwrap_or(0);
    let label = |fmt: &StateFormat| format!("{fmt:?}");
    let state = if f.optimizer_state_on_host {
        let b = ladder[requested].1;
        Demand { category: Category::OptimizerState, variants: vec![Variant::new(Lever::Base, format!("{} on the host", label(&ladder[requested].0)), 0, b)] }
    } else {
        let mut variants = vec![Variant::new(Lever::Base, label(&ladder[requested].0), ladder[requested].1, 0)];
        variants.extend(ladder[requested + 1..].iter().map(|(fmt, b)| Variant::new(Lever::OptimizerState, label(fmt), *b, 0)));
        // Offloading keeps the REQUESTED format on the host (a narrower rung taken before it is not carried over:
        // host memory is the roomier side, and the report shows the change).
        variants.push(Variant::new(Lever::Offload, format!("{} on the host", label(&ladder[requested].0)), 0, ladder[requested].1));
        Demand::with_variants(Category::OptimizerState, variants)?
    };
    demands.push(state);
    demands.push(activation_demand(f)?);
    Ok(demands)
}

/// The activation rungs a [`SavedPolicy`] ladder prices, labelled with [`SavedPolicy::label`] so
/// [`saved_policy`] reads the planner's choice back. A rung that would not be strictly smaller than the one
/// before it (a few boundaries cannot repay the two full-precision working buffers of a quantized stream) is
/// not offered: the planner never proposes growth.
fn activation_demand(f: &TrainingFootprint) -> Result<Demand, PlanError> {
    let mut act = vec![Variant::new(Lever::Base, SavedPolicy::Keep.label(), f.activation_bytes, 0)];
    if let Some(r) = f.recompute_activation_bytes {
        act.push(Variant::new(Lever::Recompute, SavedPolicy::Recompute.label(), r, 0));
        if let Some(layout) = f.saved_boundaries {
            for format in [SavedFormat::Bf16, SavedFormat::Fp8] {
                // Full-precision boundaries out, the narrow stream and the two decode buffers in.
                let bytes = (r + layout.stream_bytes(format) + layout.working_bytes()).saturating_sub(layout.stream_bytes(SavedFormat::F32));
                if act.last().is_some_and(|prev| bytes < prev.device_bytes) {
                    let rung = Variant::new(Lever::ActivationPrecision, SavedPolicy::Quantized(format).label(), bytes, 0);
                    act.push(if format.validated() { rung } else { rung.unvalidated() });
                }
            }
        }
    }
    Demand::with_variants(Category::Activations, act)
}

/// The saved-activation policy a plan chose for the [`Category::Activations`] demand of [`training_demands`],
/// or `None` when the plan has no activation demand or labels it otherwise.
pub fn saved_policy(report: &PlanReport) -> Option<SavedPolicy> {
    SavedPolicy::parse(&report.variant(Category::Activations)?.label)
}

#[cfg(test)]
mod serve_activation_tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    /// Qwen3.8-27B's widths (64 layers, 5120 wide, 24 query and 4 key heads of 256, a 17408-wide MLP).
    fn qwen38_27b() -> DecoderWidths {
        DecoderWidths { layers: 64, d_model: 5120, q_width: 24 * 256, kv_width: 4 * 256, ffn_width: 17408, vocab: 248320 }
    }

    #[test]
    fn the_launch_workspace_reproduces_its_calibration_and_scales_with_the_model() {
        let big = qwen38_27b();
        assert_eq!(big.step_workspace_bytes(RESERVE_COVERED_ROWS), 0, "the base reserve covers a narrow batch");
        assert_eq!(big.step_workspace_bytes(64), 12 * GIB, "the measured point: 12 GiB beyond the base reserve at 64 rows");
        let small = DecoderWidths { layers: 28, d_model: 1024, q_width: 2048, kv_width: 1024, ffn_width: 3072, vocab: 151936 };
        assert!(small.step_workspace_bytes(64) * 10 < big.step_workspace_bytes(64), "a 0.6B model is charged for its own depth and width: {}", small.step_workspace_bytes(64));
    }

    #[test]
    fn the_peak_is_the_wider_of_a_decode_step_and_a_prefill_chunk() {
        let w = qwen38_27b();
        // A 512-row prefill chunk outweighs a 16-row decode step, logits and all.
        assert_eq!(w.serve_peak_bytes(16, 512), w.forward_bytes(512, 1));
        // A wide decode batch computes logits for every row and adds its launch workspace.
        assert_eq!(w.serve_peak_bytes(64, 1), w.forward_bytes(64, 64) + 12 * GIB);
        assert!(w.serve_peak_bytes(32, 256) < w.serve_peak_bytes(64, 256), "more rows never cost less");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    /// A step that fills the room a card leaves is reserved within the card, and one a little larger is not.
    #[test]
    fn a_step_filling_a_cards_training_room_is_reserved_within_the_card() {
        for card in [4 * GIB, 22 * GIB, 24 * GIB, 80 * GIB] {
            let room = train_room(card);
            assert!(train_reservation(room, Some(card)) <= card, "{card}: the room's reservation fits the card");
            assert!(train_reservation(room + GIB / 8, Some(card)) > card, "{card}: the room is the most that fits");
        }
        assert_eq!(train_room(TRAIN_DEVICE_CONTEXT_BYTES / 2), 0, "a card smaller than the context leaves no room");
    }

    fn variants(category: Category, steps: &[(Lever, &str, u64, u64)]) -> Demand {
        Demand::with_variants(category, steps.iter().map(|&(l, n, d, h)| Variant::new(l, n, d, h)).collect()).unwrap()
    }

    /// A training-shaped problem: 10 GiB weights and 10 GiB gradients (fixed), optimizer state in f32/bf16/int8,
    /// activations keep/recompute/offload, KV f32/int8.
    fn problem() -> Vec<Demand> {
        vec![
            Demand::fixed(Category::Weights, "int8 as stored", 10 * GIB),
            Demand::fixed(Category::Grads, "bf16", 10 * GIB),
            variants(Category::OptimizerState, &[(Lever::Base, "f32", 40 * GIB, 0), (Lever::OptimizerState, "bf16", 20 * GIB, 0), (Lever::OptimizerState, "int8", 10 * GIB, 0)]),
            variants(Category::Activations, &[(Lever::Base, "keep", 30 * GIB, 0), (Lever::Recompute, "recompute", 8 * GIB, 0), (Lever::Offload, "offload", 2 * GIB, 8 * GIB)]),
            variants(Category::Kv, &[(Lever::Base, "f32", 8 * GIB, 0), (Lever::CompactKv, "int8", 2 * GIB, 0)]),
        ]
    }

    fn cap(device_gib: u64) -> Capacity {
        Capacity { device_bytes: device_gib * GIB, host_bytes: 64 * GIB }
    }

    #[test]
    fn largest_fitting_finds_the_largest_that_fits_or_none() {
        assert_eq!(largest_fitting(1, 1000, |n| n <= 437), Some(437));
        assert_eq!(largest_fitting(10, 1000, |n| n <= 2000), Some(1000), "the whole range fits");
        assert_eq!(largest_fitting(10, 1000, |n| n < 10), None, "not even the least");
        assert_eq!(largest_fitting(10, 5, |_| true), Some(10), "an empty range is its lower end");
    }

    #[test]
    fn a_problem_that_fits_makes_no_decisions() {
        let r = plan(&problem(), cap(200), &Authorized::all()).unwrap();
        assert!(r.decisions.is_empty());
        assert_eq!(r.device_bytes, 98 * GIB);
    }

    /// The optimizer state is narrowed before activations are recomputed, and the planner stops the moment the
    /// total fits: needing 10 GiB back must not touch the activations.
    #[test]
    fn levers_are_pulled_in_order_and_no_further_than_needed() {
        let r = plan(&problem(), cap(90), &Authorized::all()).unwrap();
        assert_eq!(r.decisions.len(), 1);
        assert_eq!((r.decisions[0].lever, r.decisions[0].to.as_str()), (Lever::OptimizerState, "bf16"));
        assert_eq!(r.variant(Category::Activations).unwrap().label, "keep");

        let r = plan(&problem(), cap(38), &Authorized::all()).unwrap();
        let order: Vec<Lever> = r.decisions.iter().map(|d| d.lever).collect();
        assert_eq!(order, vec![Lever::OptimizerState, Lever::OptimizerState, Lever::Recompute, Lever::Offload, Lever::CompactKv]);
        assert!(r.device_bytes <= 38 * GIB);
        let r = plan(&problem(), cap(60), &Authorized::all()).unwrap();
        assert_eq!(r.decisions.last().unwrap().lever, Lever::Recompute, "stops as soon as the total fits");
    }

    #[test]
    fn an_unauthorized_lever_is_never_pulled_and_the_refusal_shows_the_arithmetic() {
        let err = plan(&problem(), cap(60), &Authorized::only(&[Lever::Recompute])).unwrap_err();
        let PlanError::DoesNotFit { best, .. } = &err else { panic!("{err}") };
        assert!(best.decisions.iter().all(|d| d.lever == Lever::Recompute), "only the authorized lever may be pulled");
        let text = err.to_string();
        assert!(text.contains("does not fit") && text.contains("OptimizerState: f32") && text.contains("device"), "{text}");
        assert!(plan(&problem(), cap(60), &Authorized::none()).is_err());
    }

    #[test]
    fn an_unvalidated_activation_precision_is_never_chosen() {
        let d = Demand::with_variants(Category::Activations, vec![Variant::new(Lever::Base, "bf16", 20 * GIB, 0), Variant::new(Lever::ActivationPrecision, "fp8", 10 * GIB, 0).unvalidated()]).unwrap();
        let err = plan(std::slice::from_ref(&d), cap(15), &Authorized::all()).unwrap_err();
        assert!(matches!(err, PlanError::DoesNotFit { .. }));
        let mut ok = d;
        ok.variants[1].validated = true;
        assert_eq!(plan(&[ok], cap(15), &Authorized::all()).unwrap().decisions.len(), 1);
    }

    /// Offload trades device bytes for host bytes; it is not taken when the host cannot hold them.
    #[test]
    fn offload_respects_the_host_capacity() {
        let tight = Capacity { device_bytes: 35 * GIB, host_bytes: 4 * GIB };
        let err = plan(&problem(), tight, &Authorized::all()).unwrap_err();
        let PlanError::DoesNotFit { best, .. } = err else { unreachable!() };
        assert!(best.decisions.iter().all(|d| d.lever != Lever::Offload));
        assert!(best.host_bytes <= 4 * GIB);
        assert!(plan(&problem(), cap(35), &Authorized::all()).unwrap().decisions.iter().any(|d| d.lever == Lever::Offload));
    }

    #[test]
    fn a_demand_that_grows_or_starts_off_base_is_refused() {
        let grows = Demand::with_variants(Category::Kv, vec![Variant::new(Lever::Base, "int8", GIB, 0), Variant::new(Lever::CompactKv, "f32", 4 * GIB, 0)]);
        assert!(matches!(grows, Err(PlanError::InvalidDemand { .. })), "no lever may expand a category");
        let off_base = Demand::with_variants(Category::Kv, vec![Variant::new(Lever::CompactKv, "int8", GIB, 0)]);
        assert!(matches!(off_base, Err(PlanError::InvalidDemand { .. })));
    }

    /// The KV demand is the KvTier descriptor's own byte count: fp8 costs int8's bytes, bf16 half of f32, and
    /// a planner that needs room for 128k-token rollouts walks f32 -> bf16 -> int8/fp8.
    #[test]
    fn kv_demand_is_sized_by_the_tier_descriptor() {
        let d = kv_demand(16, 131_072, 1024, 256, &KvTier::ALL).unwrap();
        let bytes: Vec<(String, u64)> = d.variants.iter().map(|v| (v.label.clone(), v.device_bytes)).collect();
        assert_eq!(bytes[0].0, "f32");
        assert_eq!(bytes[1].1 * 2, bytes[0].1, "bf16 is half of f32");
        assert_eq!(bytes.len(), 3, "int8 and fp8 have one footprint, so only one is offered");
        assert_eq!(bytes[2].1, 16 * 2 * KvTier::FP8.plane_bytes(131_072, 1024, 256));
        let r = plan(&[Demand::fixed(Category::Weights, "int8", 27 * GIB), d], Capacity { device_bytes: 80 * GIB, host_bytes: 0 }, &Authorized::only(&[Lever::CompactKv])).unwrap();
        assert!(r.decisions.iter().all(|d| d.lever == Lever::CompactKv));
        assert!(r.device_bytes <= 80 * GIB);
    }

    fn training(trainable: usize, on_host: bool) -> TrainingFootprint {
        TrainingFootprint {
            frozen_weight_bytes: 0,
            trainable: vec![("w".into(), trainable)],
            precision: paramstore::precision::ParamPrecision::FP32,
            moment_slots: 2,
            int8_block: 256,
            optimizer_state_on_host: on_host,
            activation_bytes: 8 * GIB,
            recompute_activation_bytes: Some(GIB),
            saved_boundaries: None,
        }
    }

    /// A 2B-parameter full fine-tune at fp32 (the paramstore byte accounting): values 4n, grads 4n, AdamW state 8n. The
    /// planner narrows the state first, offloads it only when authorized, and recomputes only after narrowing.
    #[test]
    fn a_full_finetune_is_planned_from_the_paramstore_byte_accounting() {
        let n = 2_000_000_000usize; // 8 GB of values at fp32
        let demands = training_demands(&training(n, false)).unwrap();
        let total = device_total(&demands);
        assert_eq!(total, 4 * n as u64 + 4 * n as u64 + 8 * n as u64 + 8 * GIB, "values + grads + AdamW f32 moments + activations");
        let ladder = paramstore::precision::optimizer_state_ladder(&[("w".into(), n)], 2, 256);
        let int8 = ladder[2].1;
        // Needs the state narrowed to int8 blocks: 8n -> ~2n.
        let room = total - (8 * n as u64 - int8) + 1;
        let r = plan(&demands, Capacity { device_bytes: room, host_bytes: 0 }, &Authorized::only(&[Lever::OptimizerState])).unwrap();
        assert_eq!(r.variant(Category::OptimizerState).unwrap().label, "Int8Block { block: 256 }");
        assert_eq!(r.variant(Category::Activations).unwrap().label, "keep");
        // Not authorized to narrow, but the host has room: the state moves there at the requested format.
        let r = plan(&demands, Capacity { device_bytes: room, host_bytes: 16 * GIB * 4 }, &Authorized::only(&[Lever::Offload])).unwrap();
        assert_eq!(r.variant(Category::OptimizerState).unwrap().label, "F32 on the host");
        assert!(r.decisions.iter().all(|d| d.lever == Lever::Offload));
        // Nothing authorized and nothing fits: the refusal carries the per-category arithmetic.
        let err = plan(&demands, Capacity { device_bytes: GIB, host_bytes: 0 }, &Authorized::none()).unwrap_err().to_string();
        assert!(err.contains("OptimizerState: F32") && err.contains("Grads: gradients"), "{err}");
    }

    /// The full fine-tune's layout: the optimizer state already lives on the host, so it costs host bytes only,
    /// and the device holds values and gradients.
    #[test]
    fn state_already_on_the_host_is_charged_to_the_host() {
        let n = 1_000_000_000usize;
        let demands = training_demands(&training(n, true)).unwrap();
        let r = plan(&demands, Capacity { device_bytes: 8 * n as u64 + 8 * GIB, host_bytes: 8 * n as u64 }, &Authorized::none()).unwrap();
        assert_eq!((r.device_bytes, r.host_bytes), (8 * n as u64 + 8 * GIB, 8 * n as u64));
        assert!(plan(&demands, Capacity { device_bytes: 8 * n as u64 + 8 * GIB, host_bytes: 4 * n as u64 }, &Authorized::none()).is_err(), "the host must hold the state too");
    }

    /// Converting the frozen base is a lever of its own, tried after offload and only when authorized.
    #[test]
    fn converting_the_base_is_a_recorded_authorized_lever() {
        let weights = Demand::with_variants(Category::Weights, vec![Variant::new(Lever::Base, "bf16", 54 * GIB, 0), Variant::new(Lever::ConvertWeights, "nf4", 17 * GIB, 0)]).unwrap();
        let acts = Demand::fixed(Category::Activations, "keep", 20 * GIB);
        let room = Capacity { device_bytes: 60 * GIB, host_bytes: 0 };
        let r = plan(&[weights.clone(), acts.clone()], room, &Authorized::only(&[Lever::ConvertWeights])).unwrap();
        assert_eq!(r.decisions.len(), 1);
        assert_eq!(r.decisions[0].lever, Lever::ConvertWeights);
        assert!(plan(&[weights, acts], room, &Authorized::none()).is_err());
    }

    /// A 64-layer, 16k-token, 5120-wide pass: the planner walks keep -> recompute -> bf16 boundaries as the card
    /// shrinks, each rung strictly smaller, the choice reads back as a [`SavedPolicy`], and FP8 boundaries
    /// (not yet validated) are priced but never chosen unasked.
    #[test]
    fn the_saved_activation_ladder_trades_recompute_and_precision_for_bytes() {
        let layout = SavedLayout { boundaries: 65, rows: 16_384, width: 5_120 };
        let recompute = layout.stream_bytes(SavedFormat::F32) + 3 * GIB;
        let footprint = TrainingFootprint { activation_bytes: 80 * GIB, recompute_activation_bytes: Some(recompute), saved_boundaries: Some(layout), ..training(1000, false) };
        let acts = activation_demand(&footprint).unwrap();
        let rungs: Vec<(&str, u64)> = acts.variants.iter().map(|v| (v.label.as_str(), v.device_bytes)).collect();
        assert_eq!(rungs.iter().map(|r| r.0).collect::<Vec<_>>(), ["keep", "recompute", "recompute+bf16", "recompute+fp8"]);
        assert!(rungs.windows(2).all(|w| w[1].1 < w[0].1), "{rungs:?}");
        assert!(!acts.variants[3].validated && acts.variants[2].validated, "only bf16 is validated");
        let fixed = |d: &Demand| plan(std::slice::from_ref(d), Capacity { device_bytes: rungs[1].1 - 1, host_bytes: 0 }, &Authorized::only(&[Lever::Recompute, Lever::ActivationPrecision]));
        let chosen = fixed(&acts).unwrap();
        assert_eq!(saved_policy(&chosen), Some(SavedPolicy::Quantized(SavedFormat::Bf16)));
        // Below the bf16 rung only the unvalidated fp8 one would fit: refused, not silently taken.
        let tight = plan(std::slice::from_ref(&acts), Capacity { device_bytes: rungs[2].1 - 1, host_bytes: 0 }, &Authorized::only(&[Lever::Recompute, Lever::ActivationPrecision]));
        assert!(matches!(tight, Err(PlanError::DoesNotFit { .. })));
    }

    /// Few boundaries cannot repay the two full-precision working buffers of a quantized stream: no such rung.
    #[test]
    fn a_quantized_rung_that_would_not_shrink_the_footprint_is_not_offered() {
        let layout = SavedLayout { boundaries: 2, rows: 1024, width: 64 };
        let footprint = TrainingFootprint { activation_bytes: 10 * GIB, recompute_activation_bytes: Some(GIB), saved_boundaries: Some(layout), ..training(1000, false) };
        let labels: Vec<String> = activation_demand(&footprint).unwrap().variants.into_iter().map(|v| v.label).collect();
        assert_eq!(labels, ["keep", "recompute"]);
    }

    #[test]
    fn staging_is_charged_at_the_loaders_configured_cap() {
        let budget = MemoryBudget::new(3 * GIB, GIB);
        let d = staging_variant(&budget);
        assert_eq!((d.variants[0].device_bytes, d.variants[0].host_bytes), (0, 4 * GIB));
        assert!(plan(std::slice::from_ref(&d), Capacity { device_bytes: GIB, host_bytes: 4 * GIB }, &Authorized::none()).is_ok());
        assert!(plan(&[d], Capacity { device_bytes: GIB, host_bytes: 3 * GIB }, &Authorized::none()).is_err());
    }
}
