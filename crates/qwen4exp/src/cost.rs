// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for predicting what a large sparse model costs before it is loaded for its
// clients. If your team needs expertise in cost accounting for mixture-of-experts inference then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The device forward's cost at a configuration without building the model at that configuration.
//!
//! A dry recorded pass (`gpu_core::cost::Recording::dry`) of [`crate::device::Qwen4Device`] at the release's shape
//! would hold every weight on the device it is built on (256 experts of three projections a layer, a 248k-row
//! embedding and head). The pass is instead priced from small builds whose costs add up to it, each recorded dry over
//! zero weights through the shared per-kernel formulas (`gpu_core::cost`):
//!
//! - the forward is the embedding and head (`base`) plus one term per decoder layer, and a layer's term depends only
//!   on its kind (Gated DeltaNet or QSA, with or without a PLE branch), since every layer sees the same tokens from
//!   the same empty state;
//! - the base is affine in the vocabulary (the head is one `[rows, vocab]` product, the embedding a gather), and a
//!   layer's term is affine in the routed-expert count (the router's product and the routing and grouped kernels'
//!   per-expert work).
//!
//! So the base is recorded at three small vocabularies and each layer kind's term (a one-layer build less the base) at
//! three small expert counts, every other width the configuration's own; the third point of each checks the affine
//! fit, and a pass that is not affine is refused, never extrapolated. The largest build holds one decoder layer at the
//! release's width with a handful of experts. `forward_cost_measured` records the whole pass directly, for a
//! configuration small enough to build, and agrees with [`forward_cost`] on it.
//!
//! The MTP head ([`mtp_step_cost`]) is priced the same way: the head over [`PRICED_TOKENS`] rows with its logits (a
//! catch-up chunk reads none; a draft step reads one row per sequence) is affine in the vocabulary (its share of the
//! target's head) and in the routed-expert count (its block's MoE), so it is recorded over zero weights on a build with
//! no decoder layers at three small vocabularies and three small expert counts.

use gpu_core::cost::{CostReport, Recording};
use gpu_core::Gpu;

use crate::config::{LayerType, TextConfig};
use crate::device::Qwen4Device;
use crate::manifest::{Layout, Manifest, Site, Trainability};
use crate::weights::Weights;
use crate::Qwen4Config;

/// Prompt tokens of the priced pass: one prefill chunk of this many tokens from an empty state.
pub const PRICED_TOKENS: usize = 16;

/// Zero weights at a configuration's canonical shapes: every read is zeros, nothing is held.
struct ZeroWeights {
    numel: std::collections::HashMap<String, u64>,
    ple_row_len: usize,
}

impl ZeroWeights {
    fn new(cfg: &Qwen4Config) -> Result<ZeroWeights, String> {
        let manifest = Manifest::from_config(cfg, Layout::Bf16)?;
        let numel = manifest.entries().iter().filter(|e| !matches!(e.site, Site::Vision) && !matches!(e.trainability, Trainability::Buffer | Trainability::Table)).map(|e| (e.canonical.clone(), e.numel())).collect();
        let p = &cfg.text.ple;
        Ok(ZeroWeights { numel, ple_row_len: p.embed_dim / ((p.ngram_size - 1) * p.heads_per_ngram) })
    }
}

impl Weights for ZeroWeights {
    fn numel(&self, name: &str) -> Result<u64, String> {
        self.numel.get(name).copied().ok_or_else(|| format!("{name} is not a parameter"))
    }
    fn read(&self, name: &str, start: u64, len: u64) -> Result<Vec<f32>, String> {
        let n = self.numel(name)?;
        if start + len > n {
            return Err(format!("{name}: {start}..{} of {n}", start + len));
        }
        Ok(vec![0.0; len as usize])
    }
    fn ple_rows(&self, _layer: usize, rows: &[u64]) -> Result<Vec<f32>, String> {
        Ok(vec![0.0; rows.len() * self.ple_row_len])
    }
}

/// The prompt of the priced pass, inside any vocabulary of at least two tokens.
fn tokens(vocab: usize) -> Vec<u32> {
    (0..PRICED_TOKENS).map(|i| (i % vocab.max(2)) as u32).collect()
}

/// One dry recorded prefill of [`PRICED_TOKENS`] tokens through the device forward at `cfg`, over zero weights on
/// `gpu`: the whole configuration built, so only for one small enough to hold.
pub fn forward_cost_measured(gpu: &Gpu, cfg: &Qwen4Config) -> Result<CostReport, String> {
    let model = Qwen4Device::new(gpu.share(), cfg.text.clone(), ZeroWeights::new(cfg)?)?;
    let mut state = model.fresh_state();
    let prompt = tokens(cfg.text.vocab_size);
    let rec = Recording::dry();
    model.forward_last(&mut state, &prompt)?;
    Ok(rec.take())
}

/// What a decoder layer's cost depends on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Kind {
    mixer: LayerType,
    ple: bool,
}

/// `cfg` cut to the decoder layers of `kinds` (none for the base), at `vocab` tokens and `experts` routed experts.
fn probe_config(cfg: &Qwen4Config, kinds: &[Kind], vocab: usize, experts: usize) -> Qwen4Config {
    let mut probe = cfg.clone();
    probe.vision = None;
    let t = &mut probe.text;
    t.num_hidden_layers = kinds.len();
    t.layer_types = kinds.iter().map(|k| k.mixer).collect();
    t.ple.layers = kinds.iter().enumerate().filter(|(_, k)| k.ple).map(|(l, _)| l).collect();
    t.vocab_size = vocab;
    t.moe.num_experts = experts;
    probe
}

/// `f(target)` from `f` at `x0`, `x0 + 1` and `x0 + 2`, the third checking that `f` is affine; `what` names the pass.
fn affine(what: &str, x0: u64, ys: [CostReport; 3], target: u64) -> Result<CostReport, String> {
    let [a, b, c] = ys;
    let step = b.checked_sub(&a).ok_or_else(|| format!("{what}: the cost does not grow from {x0} to {}", x0 + 1))?;
    let mut predicted = a.clone();
    predicted.merge(&step.scaled(2));
    if predicted.total != c.total || predicted.steps != c.steps {
        return Err(format!("{what}: not affine (at {} predicted {:?} over {} steps, recorded {:?} over {})", x0 + 2, predicted.total, predicted.steps, c.total, c.steps));
    }
    let mut at = a;
    at.merge(&step.scaled(target.checked_sub(x0).ok_or_else(|| format!("{what}: {target} is below the probes"))?));
    Ok(at)
}

/// The device forward's cost at `cfg` for one prefill of [`PRICED_TOKENS`] tokens from an empty state, from small
/// builds on `gpu` (module documentation).
pub fn forward_cost(gpu: &Gpu, cfg: &Qwen4Config) -> Result<CostReport, String> {
    let t: &TextConfig = &cfg.text;
    let top_k = t.moe.num_experts_per_tok;
    let (v0, e0) = (PRICED_TOKENS as u64, top_k as u64 + 1);
    let (vocabs, experts) = ([v0, v0 + 1, v0 + 2], [e0, e0 + 1, e0 + 2]);
    let price = |kinds: &[Kind], vocab: u64, e: u64| forward_cost_measured(gpu, &probe_config(cfg, kinds, vocab as usize, e as usize));
    let bases = [price(&[], vocabs[0], experts[0])?, price(&[], vocabs[1], experts[0])?, price(&[], vocabs[2], experts[0])?];
    let base_small = bases[0].clone();
    let mut total = affine("qwen4exp base over the vocabulary", v0, bases, t.vocab_size as u64)?;
    let kinds: Vec<Kind> = (0..t.num_hidden_layers).map(|l| Kind { mixer: t.layer_types[l], ple: t.ple.layers.contains(&l) }).collect();
    let mut seen: Vec<(Kind, CostReport)> = Vec::new();
    for kind in &kinds {
        if let Some((_, cost)) = seen.iter().find(|(k, _)| k == kind) {
            total.merge(cost);
            continue;
        }
        let term = |e: u64| -> Result<CostReport, String> {
            let one = price(&[*kind], vocabs[0], e)?;
            one.checked_sub(&base_small).ok_or_else(|| format!("qwen4exp: a {kind:?} layer does not add to the base"))
        };
        let cost = affine(&format!("qwen4exp {kind:?} layer over the expert count"), e0, [term(experts[0])?, term(experts[1])?, term(experts[2])?], t.moe.num_experts as u64)?;
        total.merge(&cost);
        seen.push((*kind, cost));
    }
    Ok(total)
}

/// One dry recorded call of the MTP head over [`PRICED_TOKENS`] rows with its logits at `cfg`, over zero weights on
/// `gpu`: the whole configuration built, so only for one small enough to hold.
pub fn mtp_step_cost_measured(gpu: &Gpu, cfg: &Qwen4Config) -> Result<CostReport, String> {
    let weights = ZeroWeights::new(cfg)?;
    let mut model = Qwen4Device::new(gpu.share(), cfg.text.clone(), ZeroWeights::new(cfg)?)?;
    model.attach_mtp(&weights)?;
    let mut state = model.mtp_fresh_state();
    let prompt = tokens(cfg.text.vocab_size);
    let hidden = model.head_gpu().storage_init("mtp_cost_hidden", &vec![0.0; PRICED_TOKENS * cfg.text.hc.count * cfg.text.hidden_size]);
    let rec = Recording::dry();
    model.mtp_forward(&mut [&mut state], &[&prompt], &hidden, true, None)?;
    Ok(rec.take())
}

/// The MTP head's cost at `cfg` for [`PRICED_TOKENS`] rows with their logits, from small builds on `gpu` (module
/// documentation): what one more head pass adds beside the target's [`forward_cost`].
pub fn mtp_step_cost(gpu: &Gpu, cfg: &Qwen4Config) -> Result<CostReport, String> {
    let t: &TextConfig = &cfg.text;
    let (v0, e0) = (PRICED_TOKENS as u64, t.moe.num_experts_per_tok as u64 + 1);
    let price = |vocab: u64, e: u64| mtp_step_cost_measured(gpu, &probe_config(cfg, &[], vocab as usize, e as usize));
    let at_vocab = affine("qwen4exp MTP head over the vocabulary", v0, [price(v0, e0)?, price(v0 + 1, e0)?, price(v0 + 2, e0)?], t.vocab_size as u64)?;
    let small = price(v0, e0)?;
    let at_experts = affine("qwen4exp MTP head over the expert count", e0, [small.clone(), price(v0, e0 + 1)?, price(v0, e0 + 2)?], t.moe.num_experts as u64)?;
    let mut total = at_vocab;
    total.merge(&at_experts.checked_sub(&small).ok_or("qwen4exp: the MTP head's experts do not add to its cost")?);
    Ok(total)
}
