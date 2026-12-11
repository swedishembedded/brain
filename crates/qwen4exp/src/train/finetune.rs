// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for fine-tuning and editing a new model architecture through the same
// served training stack as every other family, for its clients. If your team needs expertise in wiring a sparse hybrid
// decoder into supervised, adapter and direct-edit pipelines then you can procure our services by sending an email to
// info@swedishembedded.com.

//! Qwen4 as a [`model::Model`] ([`Qwen4Train`]) and a [`model::finetune::ChatTrainer`] ([`Qwen4Trainer`]): the generic
//! full-parameter and LoRA fine-tuners, the served training jobs and the direct edit run on it.
//!
//! The model is the host trainer ([`super::Net`]): every tensor it holds in f32 on the host, the forward and backward
//! of the f64-gradchecked implementation, AdamW from `adamw::NamedMoments`. A full fine-tune trains what
//! [`super::full_trainable`] names (the QSA indexer and the PLE projections stay frozen); LoRA trains the factors of
//! [`super::Adapter`] over a frozen base, each site's effective weight `W + scale B A`. A batch is the generic
//! causal-LM batch: `rows` sequences of `block` tokens whose targets are [`model::IGNORE`] where the loss mask says so
//! (the prompt of a chat record), optionally weighted per position ([`model::training::TokenObjectives`]); each row
//! runs through its last scored position only.
//!
//! A checkpoint is the release's directory ([`crate::import::open_dir`], BF16 or FP8). What a full fine-tune saves is
//! the text tensors it holds under the release's stored names in f32 ([`Model::save`]); the export
//! ([`ChatTrainer::export_checkpoint`]) writes them in the release's own encoding beside the base's frozen tensors (the
//! N-gram tables, the derived buffers, the MTP head and the vision tower, as stored), so the result opens as a base
//! again. An adapter is written by `model::adapter::file` under canonical site names; the export folds one into the
//! text weights.

use std::cell::{Cell, Ref, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use adamw::{grad_multiplier, Adam, NamedMoments};
use model::adapter::device::LoraCfg;
use model::adapter::file::AdapterFamily;
use model::adapter::LinearSite;
use model::finetune::{AdapterLineage, ChatTrainer, LoraRequest, ModelFit, OptimizerState};
use model::lora::HostLoraCfg;
use model::saved::SavedPolicy;
use model::training::TokenObjectives;
use model::{Batch, FitOpts, FitReport, IGNORE};

use super::lora::{sites, Adapter, LoraTargets};
use super::net::{Net, Probe, Replace, Tape};
use super::params::{full_trainable, held_params, load, FullTargets, Params};
use crate::config::Qwen4Config;
use crate::import::{open_dir, ImportScope};
use crate::manifest::{Layout, Manifest, Origin, StoredDtype};
use crate::weights::Weights;

/// The model-card family of a Qwen4 adapter or checkpoint.
pub const FAMILY: &str = "qwen4exp";

/// Named f32 tensors with their shapes (dimensions of type `D`), as a safetensors writer takes them.
pub type ShapedTensors<D> = Vec<(String, Vec<D>, Vec<f32>)>;

/// What a [`Qwen4Train`] is built for: the release's configuration (and its `config.json` as read), the adapter of a
/// LoRA build and the longest row a batch holds.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainConfig {
    pub model: Qwen4Config,
    pub json: serde_json::Value,
    pub lora: Option<LoraCfg>,
    pub block: u32,
}

impl TrainConfig {
    /// `json` (a release's `config.json`), for rows of up to `block` tokens.
    pub fn from_value(json: serde_json::Value, block: u32) -> Result<TrainConfig, String> {
        let model = Qwen4Config::from_json_checked(&json.to_string()).map_err(|e| e.to_string())?;
        Ok(TrainConfig { model, json, lora: None, block })
    }

    /// The adapter targets a LoRA configuration names: the default sites, plus the routed experts and the head when
    /// its targets list them.
    fn lora_targets(&self) -> LoraTargets {
        let names = |leaf: &str| self.lora.as_ref().is_some_and(|l| l.targets.iter().any(|t| t == leaf));
        LoraTargets { experts: names("expert_gate") || names("expert_up") || names("expert_down"), head: names("lm_head") }
    }
}

impl model::ModelConfig for TrainConfig {
    fn param_list(&self) -> Vec<(String, usize)> {
        held_params(&self.model).unwrap_or_else(|e| panic!("qwen4exp: {e}")).into_iter().map(|(n, shape, _)| (n, shape.iter().product())).collect()
    }

    fn to_json(&self) -> serde_json::Value {
        self.json.clone()
    }

    fn from_json(v: &serde_json::Value) -> Self {
        TrainConfig::from_value(v.clone(), 0).unwrap_or_else(|e| panic!("qwen4exp config: {e}"))
    }

    fn vocab(&self) -> u32 {
        self.model.text.vocab_size as u32
    }

    fn block_size(&self) -> u32 {
        self.block
    }

    /// The vocabulary is the release's; only the row length follows the dataset.
    fn finalize_for_dataset(mut self, vocab: u32, block_size: u32) -> Self {
        assert!(vocab as usize <= self.model.text.vocab_size, "qwen4exp: a dataset of {vocab} token ids for a {}-token vocabulary", self.model.text.vocab_size);
        self.block = block_size;
        self
    }
}

impl AdapterFamily for TrainConfig {
    const FAMILY: &'static str = FAMILY;

    fn adapter(&self) -> Option<&LoraCfg> {
        self.lora.as_ref()
    }
}

/// What a build trains.
enum Tuning {
    /// Every tensor named, in place.
    Full { trainable: BTreeSet<String> },
    /// The adapter's factors over a frozen base.
    Lora { adapter: Adapter },
}

/// The residual override of an edit: rows replaced at one boundary, and their gradient from the latest backward.
pub(crate) struct Override {
    pub(crate) boundary: usize,
    pub(crate) rows: usize,
    pub(crate) positions: Vec<model::editing::Position>,
    pub(crate) values: Vec<f32>,
    pub(crate) grad: RefCell<Vec<f32>>,
}

/// One row's forward, kept for its backward.
struct Saved {
    row: usize,
    tokens: Vec<u32>,
    tape: Tape<f32>,
    dlogits: Vec<f32>,
}

/// The Qwen4 text decoder as a trainable [`model::Model`] (module doc) over a table of N-gram rows borrowed for `'t`
/// (`'static` when it owns the release it reads).
pub struct Qwen4Train<'t> {
    cfg: TrainConfig,
    /// The base in the stored convention; a full fine-tune's trained values.
    pub(crate) params: RefCell<Params<f32>>,
    pub(crate) table: Rc<dyn Weights + 't>,
    tuning: RefCell<Tuning>,
    /// A LoRA build's effective weights of every site, rebuilt after the factors or a site's base change.
    effective: RefCell<Option<Params<f32>>>,
    /// The accumulated gradient of every optimised parameter ([`model::Model::param_names`]).
    grads: RefCell<Params<f32>>,
    moments: RefCell<NamedMoments>,
    pub(crate) rows: usize,
    pub(crate) block: usize,
    pub(crate) batch: RefCell<(Vec<u32>, Vec<u32>)>,
    logprobs: RefCell<Vec<f32>>,
    weights: RefCell<Option<Vec<f32>>>,
    denominator: Cell<Option<f32>>,
    policy: Cell<SavedPolicy>,
    pub(crate) ovr: RefCell<Option<Override>>,
    saved: RefCell<Vec<Saved>>,
    last_norm: Cell<Option<f32>>,
}

impl<'t> Qwen4Train<'t> {
    /// A full fine-tune of `params` (every tensor [`held_params`] names, the stored convention) training what
    /// `targets` names, the N-gram rows read from `table`, for batches of `rows` sequences of `cfg.block` tokens.
    pub fn full(cfg: TrainConfig, params: Params<f32>, table: Rc<dyn Weights + 't>, rows: usize, targets: FullTargets) -> Result<Self, String> {
        let trainable = full_trainable(&cfg.model, targets)?;
        Self::build(cfg, params, table, rows, Tuning::Full { trainable })
    }

    /// LoRA over the frozen `params` with `adapter` (its sites [`TrainConfig::lora`]'s targets), the rest as
    /// [`Self::full`].
    pub fn lora(cfg: TrainConfig, params: Params<f32>, table: Rc<dyn Weights + 't>, rows: usize, adapter: Adapter) -> Result<Self, String> {
        if cfg.lora.is_none() {
            return Err("qwen4exp: a LoRA build needs the adapter's configuration".into());
        }
        Self::build(cfg, params, table, rows, Tuning::Lora { adapter })
    }

    fn build(cfg: TrainConfig, params: Params<f32>, table: Rc<dyn Weights + 't>, rows: usize, tuning: Tuning) -> Result<Self, String> {
        let block = cfg.block as usize;
        if rows == 0 || block == 0 {
            return Err(format!("qwen4exp: a batch of {rows} rows of {block} tokens"));
        }
        if let Some((name, _, _)) = held_params(&cfg.model)?.into_iter().find(|(n, _, _)| !params.contains(n)) {
            return Err(format!("qwen4exp: the parameters hold no {name}"));
        }
        let model = Qwen4Train {
            cfg,
            params: RefCell::new(params),
            table,
            tuning: RefCell::new(tuning),
            effective: RefCell::new(None),
            grads: RefCell::new(Params::new(BTreeMap::new())),
            moments: RefCell::new(NamedMoments::new(Adam::default())),
            rows,
            block,
            batch: RefCell::new((vec![0; rows * block], vec![IGNORE; rows * block])),
            logprobs: RefCell::new(Vec::new()),
            weights: RefCell::new(None),
            denominator: Cell::new(None),
            policy: Cell::new(SavedPolicy::Keep),
            ovr: RefCell::new(None),
            saved: RefCell::new(Vec::new()),
            last_norm: Cell::new(None),
        };
        model.reset_grads()?;
        Ok(model)
    }

    pub fn train_config(&self) -> &TrainConfig {
        &self.cfg
    }

    pub(crate) fn text(&self) -> &crate::config::TextConfig {
        &self.cfg.model.text
    }

    /// The base (a full fine-tune: the trained values), in the stored convention.
    pub fn params(&self) -> Ref<'_, Params<f32>> {
        self.params.borrow()
    }

    /// The adapter's tensors of a LoRA build ([`Adapter::to_tensors`]); `None` for a full fine-tune.
    pub fn adapter_tensors(&self) -> Option<ShapedTensors<usize>> {
        match &*self.tuning.borrow() {
            Tuning::Lora { adapter } => Some(adapter.to_tensors()),
            Tuning::Full { .. } => None,
        }
    }

    /// The parameter set the forward runs: the base, with a LoRA build's effective site weights.
    pub fn served_params(&self) -> Result<Params<f32>, String> {
        match &*self.tuning.borrow() {
            Tuning::Lora { adapter } => adapter.fold(&self.params.borrow(), 1.0),
            Tuning::Full { .. } => Ok(self.params.borrow().clone()),
        }
    }

    /// Run `f` on the network over the current weights (a LoRA build's sites at their effective weights).
    pub(crate) fn with_net<R>(&self, f: impl FnOnce(&Net<'_, f32>) -> Result<R, String>) -> Result<R, String> {
        if let Tuning::Lora { adapter } = &*self.tuning.borrow() {
            if self.effective.borrow().is_none() {
                *self.effective.borrow_mut() = Some(adapter.effective(&self.params.borrow())?);
            }
        }
        let params = self.params.borrow();
        let effective = self.effective.borrow();
        f(&Net::new(self.text(), &params, effective.as_ref(), &*self.table))
    }

    /// The names the backward differentiates: the trained tensors, or a LoRA build's sites (projected onto the
    /// factors afterwards).
    fn differentiated(&self) -> BTreeSet<String> {
        match &*self.tuning.borrow() {
            Tuning::Full { trainable } => trainable.clone(),
            Tuning::Lora { adapter } => adapter.site_names(),
        }
    }

    fn reset_grads(&self) -> Result<(), String> {
        let zeros: BTreeMap<String, Vec<f32>> = self.optimised().into_iter().map(|n| (n.clone(), vec![0.0; self.value_len(&n)])).collect();
        *self.grads.borrow_mut() = Params::new(zeros);
        Ok(())
    }

    /// The optimised parameters: the trained tensors, or a LoRA build's factors.
    fn optimised(&self) -> Vec<String> {
        match &*self.tuning.borrow() {
            Tuning::Full { trainable } => trainable.iter().cloned().collect(),
            Tuning::Lora { adapter } => adapter.factor_names(),
        }
    }

    fn value_len(&self, name: &str) -> usize {
        match &*self.tuning.borrow() {
            Tuning::Lora { adapter } => adapter.factor(name).map_or(0, <[f32]>::len),
            Tuning::Full { .. } => self.params.borrow().get(name).map_or(0, <[f32]>::len),
        }
    }

    /// Row `r` of the batch: its tokens, its targets, and how many positions a forward must run (through the last
    /// scored one; 0 when nothing is scored).
    pub(crate) fn row(&self, r: usize) -> Result<(Vec<u32>, Vec<u32>, usize), String> {
        let b = self.batch.borrow();
        let span = r * self.block..(r + 1) * self.block;
        let (tokens, targets) = (&b.0[span.clone()], &b.1[span]);
        let vocab = self.text().vocab_size;
        if let Some(t) = tokens.iter().chain(targets.iter().filter(|&&t| t != IGNORE)).find(|&&t| t as usize >= vocab) {
            return Err(format!("qwen4exp: token id {t} is outside the {vocab}-token vocabulary"));
        }
        let len = targets.iter().rposition(|&t| t != IGNORE).map_or(0, |p| p + 1);
        Ok((tokens.to_vec(), targets.to_vec(), len))
    }

    pub(crate) fn width(&self) -> usize {
        self.text().hc.count * self.text().hidden_size
    }

    /// The loss denominator of the batch set: the caller's, else its scored tokens.
    fn denom(&self) -> f32 {
        self.denominator.get().unwrap_or_else(|| self.batch.borrow().1.iter().filter(|&&t| t != IGNORE).count().max(1) as f32)
    }

    fn forward_impl(&self) -> Result<f32, String> {
        let (width, vocab) = (self.width(), self.text().vocab_size);
        let denom = f64::from(self.denom());
        let ovr = self.ovr.borrow();
        // with an override set, only the override's gradient is read, from every layer's activations
        let policy = if ovr.is_some() { SavedPolicy::Keep } else { self.policy.get() };
        let loss_weights = self.weights.borrow();
        let mut saved = Vec::new();
        let mut logprobs = vec![0.0f32; self.rows * self.block];
        let mut loss = 0.0f64;
        self.with_net(|net| {
            for r in 0..self.rows {
                let (tokens, targets, len) = self.row(r)?;
                if len == 0 {
                    continue;
                }
                let replace = ovr.as_ref().map(|o| Replace { boundary: o.boundary, rows: o.positions.iter().enumerate().filter(|(_, p)| p.0 as usize == r).map(|(i, p)| (p.1 as usize, &o.values[i * width..(i + 1) * width])).collect() });
                let tape = net.forward(&tokens[..len], None, policy, &mut Probe { replace, boundary: None, mlp: None })?;
                let wanted: Vec<Option<u32>> = targets[..len].iter().map(|&t| (t != IGNORE).then_some(t)).collect();
                let weights: Vec<f64> = (0..len).map(|p| loss_weights.as_ref().map_or(1.0, |w| f64::from(w[r * self.block + p]))).collect();
                let (sum, dlogits) = net.weighted_ce(tape.logits(), &wanted, &weights, denom);
                loss += sum / denom;
                for (p, target) in wanted.iter().enumerate() {
                    if let Some(target) = target {
                        let row = &tape.logits()[p * vocab..(p + 1) * vocab];
                        let mx = row.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
                        let lse = mx + row.iter().map(|&x| (x - mx).exp()).sum::<f32>().ln();
                        logprobs[r * self.block + p] = row[*target as usize] - lse;
                    }
                }
                saved.push(Saved { row: r, tokens: tokens[..len].to_vec(), tape, dlogits });
            }
            Ok(())
        })?;
        *self.saved.borrow_mut() = saved;
        *self.logprobs.borrow_mut() = logprobs;
        Ok(loss as f32)
    }

    fn backward_impl(&self) -> Result<(), String> {
        let saved = std::mem::take(&mut *self.saved.borrow_mut());
        if let Some(o) = self.ovr.borrow().as_ref() {
            return self.override_backward(o, &saved);
        }
        let wanted = self.differentiated();
        let mut g = Params::new(wanted.iter().map(|n| (n.clone(), Vec::new())).collect());
        self.with_net(|net| {
            for n in &wanted {
                *g.get_mut(n)? = vec![0.0; net_len(net, n)?];
            }
            for sv in &saved {
                net.backward(&sv.tokens, &sv.tape, &sv.dlogits, &mut g, 0)?;
            }
            Ok(())
        })?;
        let named: Vec<(String, Vec<f32>)> = match &*self.tuning.borrow() {
            Tuning::Lora { adapter } => adapter.factor_grads(&g)?,
            Tuning::Full { .. } => g.iter().map(|(n, v)| (n.to_string(), v.to_vec())).collect(),
        };
        let mut grads = self.grads.borrow_mut();
        for (name, v) in named {
            super::math::add_into(grads.get_mut(&name)?, &v);
        }
        Ok(())
    }

    /// The gradient of the override's rows: a backward that stops at the boundary (the layers below do not depend on
    /// the replaced rows), no weight gradient computed.
    fn override_backward(&self, o: &Override, saved: &[Saved]) -> Result<(), String> {
        let width = self.width();
        let mut grad = vec![0.0f32; o.rows * width];
        self.with_net(|net| {
            for sv in saved {
                let mine: Vec<(usize, usize)> = o.positions.iter().enumerate().filter(|(_, p)| p.0 as usize == sv.row && (p.1 as usize) < sv.tokens.len()).map(|(i, p)| (i, p.1 as usize)).collect();
                if mine.is_empty() {
                    continue;
                }
                let dx = net.backward(&sv.tokens, &sv.tape, &sv.dlogits, &mut Params::new(BTreeMap::new()), o.boundary)?;
                for (i, p) in mine {
                    grad[i * width..(i + 1) * width].copy_from_slice(&dx[p * width..(p + 1) * width]);
                }
            }
            Ok(())
        })?;
        *o.grad.borrow_mut() = grad;
        Ok(())
    }

    fn adamw_impl(&self, t: u32, lr: f32, wd: f32, adam: Adam, clip: Option<f32>, extra_scale: f32) -> Result<(), String> {
        let grads = self.grads.borrow();
        let sum_sq: f64 = grads.iter().map(|(_, g)| g.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>()).sum();
        if !sum_sq.is_finite() {
            return Err(format!("qwen4exp: a non-finite gradient at step {t}"));
        }
        self.last_norm.set(clip.map(|_| (sum_sq.sqrt() * f64::from(extra_scale)) as f32));
        let scale = grad_multiplier(sum_sq, clip, extra_scale);
        let mut moments = self.moments.borrow_mut();
        moments.set_adam(adam);
        let mut tuning = self.tuning.borrow_mut();
        let mut params = self.params.borrow_mut();
        for (name, g) in grads.iter() {
            let w = match &mut *tuning {
                Tuning::Lora { adapter } => adapter.factor_mut(name).ok_or_else(|| format!("qwen4exp: no factor {name}"))?,
                Tuning::Full { .. } => params.get_mut(name)?,
            };
            moments.step(t, lr, wd, scale, name, w, g)?;
        }
        *self.effective.borrow_mut() = None;
        Ok(())
    }

    /// The trained text tensors under the release's stored names (the BF16 layout's), f32, with the configuration as
    /// the file's config: what [`Qwen4Trainer::export_checkpoint`] writes in the release's encoding. A stored tensor
    /// several canonical tensors slice is assembled whole; one the trainer holds only part of is refused.
    pub fn save_stored(&self, path: &Path) -> Result<(), String> {
        let params = self.served_params()?;
        let tensors = stored_tensors(&self.cfg.model, &params)?;
        let name = path.to_str().ok_or_else(|| format!("{}: not a UTF-8 path", path.display()))?;
        let card = checkpoint::st::ModelCard::new("brain/qwen4exp", FAMILY);
        checkpoint::st::save_safetensors(name, &tensors, &self.cfg.json, Some(&card)).map_err(|e| format!("{}: {e}", path.display()))
    }
}

/// The length of tensor `name` as `net` reads it.
fn net_len(net: &Net<'_, f32>, name: &str) -> Result<usize, String> {
    net.tensor(name).map(<[f32]>::len)
}

/// The text tensors of `params` under the release's stored names (BF16 layout), each stored tensor whole.
pub(crate) fn stored_tensors(cfg: &Qwen4Config, params: &Params<f32>) -> Result<ShapedTensors<u64>, String> {
    let manifest = Manifest::from_config(cfg, Layout::Bf16)?;
    let mut assembled: BTreeMap<String, (Vec<f32>, u64)> = BTreeMap::new();
    for e in manifest.entries().iter().filter(|e| params.contains(&e.canonical)) {
        let v = params.get(&e.canonical)?;
        match &e.origin {
            Origin::Stored(s) => {
                assembled.insert(s.clone(), (v.to_vec(), v.len() as u64));
            }
            Origin::Slice { stored, elems } => {
                let total = manifest.stored().iter().find(|t| &t.name == stored).map(|t| t.shape.iter().product::<u64>()).ok_or_else(|| format!("qwen4exp: no stored tensor {stored}"))?;
                let slot = assembled.entry(stored.clone()).or_insert_with(|| (vec![0.0; total as usize], 0));
                slot.0[elems.start as usize..elems.end as usize].copy_from_slice(v);
                slot.1 += elems.end - elems.start;
            }
            Origin::Buffer { .. } => {}
        }
    }
    let mut out = Vec::with_capacity(assembled.len());
    for (name, (values, covered)) in assembled {
        if covered != values.len() as u64 {
            return Err(format!("qwen4exp: the trainer holds {covered} of the {} values of {name}", values.len()));
        }
        let shape = manifest.stored().iter().find(|t| t.name == name).map(|t| t.shape.clone()).unwrap_or_else(|| vec![values.len() as u64]);
        out.push((name, shape, values));
    }
    Ok(out)
}

impl<'t> model::Model for Qwen4Train<'t> {
    type Config = TrainConfig;

    /// A full fine-tune of the tensors in `init` (the release's PLE tables are not part of an init map: the rows come
    /// from the seeded synthetic table, [`super::synthetic::Table`]); a LoRA build when `cfg` carries an adapter (its
    /// `A` drawn from a random seed, `B` zero).
    fn new(cfg: TrainConfig, b: u32, _t: u32, init: &HashMap<String, Vec<f32>>) -> Self {
        let params = Params::new(held_params(&cfg.model).unwrap_or_else(|e| panic!("qwen4exp: {e}")).into_iter().map(|(n, _, _)| { let v = init.get(&n).unwrap_or_else(|| panic!("qwen4exp: the init map holds no {n}")).clone(); (n, v) }).collect());
        let table: Rc<dyn Weights + 't> = Rc::new(super::synthetic::Table::of(&cfg.model));
        let built = match cfg.lora.clone() {
            Some(lora) => {
                let targets = cfg.lora_targets();
                let seed = data::rng::Lcg::random().next_u32() as u64;
                let adapter = Adapter::new(&cfg.model.text, targets, HostLoraCfg { rank: lora.rank as usize, alpha: lora.alpha, seed });
                Qwen4Train::lora(cfg, params, table, b as usize, adapter)
            }
            None => Qwen4Train::full(cfg, params, table, b as usize, FullTargets::default()),
        };
        built.unwrap_or_else(|e| panic!("{e}"))
    }

    fn init_weights(cfg: &TrainConfig, seed: u64) -> HashMap<String, Vec<f32>> {
        super::synthetic::params(&cfg.model, seed).iter().map(|(n, v)| (n.to_string(), v.to_vec())).collect()
    }

    fn config(&self) -> &TrainConfig {
        &self.cfg
    }

    fn config_json(&self) -> serde_json::Value {
        self.cfg.json.clone()
    }

    fn set_batch(&self, batch: Batch) {
        let (tokens, targets, weights) = match batch {
            Batch::Lm { tokens, targets } => (tokens, targets, None),
            Batch::LmWeighted { tokens, targets, weights } => (tokens, targets, Some(weights.to_vec())),
            _ => panic!("qwen4exp: only a causal-LM batch (plain or weighted) trains this model"),
        };
        assert!(tokens.len() == self.rows * self.block && targets.len() == tokens.len(), "qwen4exp: a batch of {} tokens for {} rows of {}", tokens.len(), self.rows, self.block);
        *self.batch.borrow_mut() = (tokens.to_vec(), targets.to_vec());
        *self.weights.borrow_mut() = weights;
        self.denominator.set(None);
        self.saved.borrow_mut().clear();
    }

    fn computed_tokens(&self) -> Option<u64> {
        Some((0..self.rows).map(|r| self.row(r).map_or(0, |(_, _, len)| len as u64)).sum())
    }

    fn token_objectives(&self) -> Option<&dyn TokenObjectives> {
        Some(self)
    }

    fn token_objectives_mut(&mut self) -> Option<&mut dyn TokenObjectives> {
        Some(self)
    }

    fn edit_seams(&self) -> Option<&dyn model::editing::EditSeams> {
        Some(self)
    }

    fn edit_seams_mut(&mut self) -> Option<&mut dyn model::editing::EditSeams> {
        Some(self)
    }

    fn set_saved_policy(&mut self, policy: SavedPolicy) -> Result<(), String> {
        self.policy.set(policy);
        Ok(())
    }

    fn forward(&self) -> f32 {
        self.forward_impl().unwrap_or_else(|e| panic!("{e}"))
    }

    fn backward(&self) {
        self.backward_impl().unwrap_or_else(|e| panic!("{e}"))
    }

    fn zero_grads(&self) {
        self.grads.borrow_mut().values_mut().for_each(|g| g.fill(0.0));
        if let Some(o) = self.ovr.borrow().as_ref() {
            o.grad.borrow_mut().fill(0.0);
        }
    }

    fn adamw_step(&self, t: u32, lr: f32, wd: f32, adam: Adam, clip: Option<f32>, extra_scale: f32) {
        self.adamw_impl(t, lr, wd, adam, clip, extra_scale).unwrap_or_else(|e| panic!("{e}"))
    }

    fn last_grad_norm(&self) -> Option<f32> {
        self.last_norm.get()
    }

    fn poll_wait(&self) {}

    fn optimized_params(&self) -> Option<Vec<String>> {
        Some(self.param_names())
    }

    fn read_moments(&self, name: &str) -> Option<(Vec<f32>, Vec<f32>)> {
        let moments = self.moments.borrow();
        match moments.moments(name) {
            Some((m, v)) => Some((m.to_vec(), v.to_vec())),
            // not stepped yet: the zero moments a first step starts from
            None => self.param_names().contains(&name.to_string()).then(|| (vec![0.0; self.value_len(name)], vec![0.0; self.value_len(name)])),
        }
    }

    fn write_moments(&self, name: &str, m: &[f32], v: &[f32]) -> Result<(), String> {
        if m.len() != self.value_len(name) {
            return Err(format!("qwen4exp: {} moments for {name} of {} values", m.len(), self.value_len(name)));
        }
        self.moments.borrow_mut().restore(name, m.to_vec(), v.to_vec())
    }

    fn param_names(&self) -> Vec<String> {
        self.optimised()
    }

    fn adapter_sites(&self) -> Vec<LinearSite> {
        sites(self.text(), self.cfg.lora_targets())
    }

    /// Every linear the decoder stores: the default adapter sites, every routed expert's and the head.
    fn linear_sites(&self) -> Vec<LinearSite> {
        sites(self.text(), LoraTargets { experts: true, head: true })
    }

    /// A factor of a LoRA build, else a base tensor as the forward multiplies it (a site at its effective weight).
    fn read_weight(&self, name: &str) -> Vec<f32> {
        if let Tuning::Lora { adapter } = &*self.tuning.borrow() {
            if let Some(f) = adapter.factor(name) {
                return f.to_vec();
            }
        }
        self.with_net(|net| net.tensor(name).map(<[f32]>::to_vec)).unwrap_or_else(|e| panic!("{e}"))
    }

    /// A factor of a LoRA build, else the base tensor (an edit's write; a LoRA build's site keeps its adapter on top).
    fn write_weight(&self, name: &str, data: &[f32]) {
        let mut tuning = self.tuning.borrow_mut();
        let slot = match &mut *tuning {
            Tuning::Lora { adapter } if adapter.factor(name).is_some() => adapter.factor_mut(name).expect("checked"),
            _ => {
                drop(tuning);
                let mut params = self.params.borrow_mut();
                let w = params.get_mut(name).unwrap_or_else(|e| panic!("{e}"));
                assert_eq!(w.len(), data.len(), "qwen4exp: {name} holds {} values, not {}", w.len(), data.len());
                w.copy_from_slice(data);
                *self.effective.borrow_mut() = None;
                return;
            }
        };
        assert_eq!(slot.len(), data.len(), "qwen4exp: {name} holds {} values, not {}", slot.len(), data.len());
        slot.copy_from_slice(data);
        *self.effective.borrow_mut() = None;
    }

    fn read_grad(&self, name: &str) -> Vec<f32> {
        self.grads.borrow().get(name).unwrap_or_else(|e| panic!("{e}")).to_vec()
    }

    fn write_grad(&self, name: &str, data: &[f32]) -> Result<(), String> {
        let mut grads = self.grads.borrow_mut();
        let g = grads.get_mut(name)?;
        if g.len() != data.len() {
            return Err(format!("qwen4exp: {} gradient values for {name} of {}", data.len(), g.len()));
        }
        g.copy_from_slice(data);
        Ok(())
    }

    fn logits_all(&self, tokens: &[u32]) -> Option<Vec<f32>> {
        Some(self.with_net(|net| net.logits(tokens)).unwrap_or_else(|e| panic!("{e}")))
    }

    fn save(&self, path: &str) {
        self.save_stored(Path::new(path)).unwrap_or_else(|e| panic!("{e}"));
    }
}

impl TokenObjectives for Qwen4Train<'_> {
    fn enable_weighted_loss(&mut self) {}

    fn batch_token_logprobs(&self) -> Vec<f32> {
        self.logprobs.borrow().clone()
    }

    fn set_loss_weights(&self, weights: &[f32]) {
        assert_eq!(weights.len(), self.rows * self.block, "qwen4exp: one loss weight per position of the batch");
        *self.weights.borrow_mut() = Some(weights.to_vec());
    }

    fn set_loss_denominator(&self, tokens: f32) {
        self.denominator.set(Some(tokens));
    }

    fn set_logit_scale(&mut self, scale: f32) {
        assert!(scale == 1.0, "qwen4exp: the head's logits are not scaled (asked {scale})");
    }
}

/// The generic trainers' entry for Qwen4.
pub struct Qwen4Trainer;

fn invalid(path: &Path, why: impl std::fmt::Display) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("{}: {why}", path.display()))
}

/// The release directory of a base named by its directory or by a file in it.
fn release_dir(path: &Path) -> &Path {
    if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or(path)
    }
}

/// The release at `path` (its directory or a file in it), opened for training: its configuration for rows of `block`
/// tokens, the text tensors in f32 (the stored convention) and the release itself for the N-gram rows. Refused before
/// anything is decoded when the f32 parameters, their gradients and AdamW's two moments do not fit host memory.
pub fn open_base(path: &Path, block: u32) -> std::io::Result<(TrainConfig, Params<f32>, Rc<dyn Weights>)> {
    let dir = release_dir(path);
    let text = std::fs::read_to_string(dir.join("config.json")).map_err(|e| invalid(dir, format!("config.json: {e}")))?;
    let json: serde_json::Value = serde_json::from_str(&text).map_err(|e| invalid(dir, format!("config.json: {e}")))?;
    let cfg = TrainConfig::from_value(json, block).map_err(|e| invalid(dir, e))?;
    if block as usize > cfg.model.text.max_position_embeddings {
        return Err(invalid(dir, format!("training rows of {block} tokens are longer than the model's {} positions", cfg.model.text.max_position_embeddings)));
    }
    let held: u64 = held_params(&cfg.model).map_err(|e| invalid(dir, e))?.iter().map(|(_, s, _)| s.iter().product::<usize>() as u64).sum();
    // values, gradients and two moments, in f32
    let need = held * 4 * 4;
    if let Some(free) = model::memplan::host_available_bytes().filter(|&free| need > free) {
        return Err(std::io::Error::new(std::io::ErrorKind::OutOfMemory, format!("qwen4exp trains on the host in f32: {held} parameters need {need} bytes of host memory, {free} are available")));
    }
    let source = open_dir(dir, &cfg.model, ImportScope::default()).map_err(|e| invalid(dir, e))?;
    let params = load(&cfg.model, &source).map_err(|e| invalid(dir, e))?;
    Ok((cfg, params, Rc::new(source)))
}

/// The leaves of `targets`' sites: what an adapter card lists.
fn target_leaves(text: &crate::config::TextConfig, targets: LoraTargets) -> Vec<String> {
    sites(text, targets).into_iter().map(|s| s.leaf.to_string()).collect::<BTreeSet<_>>().into_iter().collect()
}

/// The adapter file at `path` read back over `text`'s sites (`lora`: its rank and alpha; the seed draws nothing, every
/// factor is the file's): the routed experts and the head are covered when the file carries pairs for them.
pub fn read_adapter(text: &crate::config::TextConfig, path: &Path, lora: HostLoraCfg) -> Result<(Adapter, LoraTargets), String> {
    let name = path.to_str().ok_or_else(|| format!("{}: not a UTF-8 path", path.display()))?;
    let tensors: HashMap<String, (Vec<usize>, Vec<f32>)> = checkpoint::safetensors::read(name)?.into_iter().map(|t| (t.name, (t.shape, t.data))).collect();
    let targets = LoraTargets { experts: tensors.keys().any(|n| n.contains(".mlp.experts.")), head: tensors.keys().any(|n| n.starts_with("lm_head.") || n.starts_with("tok.")) };
    let adapter = Adapter::from_tensors(text, targets, lora, &tensors).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok((adapter, targets))
}

impl ChatTrainer for Qwen4Trainer {
    type Trained = Qwen4Train<'static>;
    /// The base is decoded to f32 on the host.
    const LORA_BASES: model::policy::TrainBases = model::policy::TrainBases { model: FAMILY, bases: &[gpu_core::select::Dtype::F32] };
    /// f32 values and f32 moments on the host.
    const TRAIN_PRECISION: model::TrainPrecisionSupport = model::TrainPrecisionSupport { model: FAMILY, state: model::StateSupport::Fp32, resident: false, layer_streamed: false, f32_streamed: false, projected_gradients: false };

    fn checkpoint_path(_weights: &Path, model_dir: &Path) -> PathBuf {
        model_dir.to_path_buf()
    }

    fn vocab(open: &Path) -> Result<usize, String> {
        let dir = release_dir(open);
        let text = std::fs::read_to_string(dir.join("config.json")).map_err(|e| format!("{}: {e}", dir.display()))?;
        Ok(Qwen4Config::from_json_checked(&text).map_err(|e| format!("{}: {e}", dir.display()))?.text.vocab_size)
    }

    fn train_full(base: &Path, opts: &FitOpts, state: OptimizerState, fit: &mut impl ModelFit) -> std::io::Result<(FitReport, Qwen4Train<'static>)> {
        Self::TRAIN_PRECISION.check(&opts.precision).map_err(|why| std::io::Error::new(std::io::ErrorKind::Unsupported, why))?;
        // the values and the moments live on the host whatever `state` asks for
        let _ = state;
        let (cfg, params, table) = open_base(base, opts.block_size)?;
        let m = Qwen4Train::full(cfg, params, table, opts.batch_size as usize, FullTargets::default()).map_err(std::io::Error::other)?;
        fit.fit(m)
    }

    fn train_lora(base: &Path, lora: &LoraRequest<'_>, opts: &FitOpts, fit: &mut impl ModelFit) -> std::io::Result<(FitReport, Qwen4Train<'static>)> {
        lora.checked_uniform::<Self>()?;
        if !lora.modules_to_save.is_empty() {
            return Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "qwen4exp: no base tensors train beside the factors (modules_to_save)"));
        }
        let (mut cfg, params, table) = open_base(base, opts.block_size)?;
        let host = HostLoraCfg { rank: lora.rank as usize, alpha: lora.alpha, seed: opts.seed };
        let (adapter, targets) = match lora.continue_from {
            Some(path) => read_adapter(&cfg.model.text, path, host).map_err(|e| invalid(path, e))?,
            None => (Adapter::new(&cfg.model.text, LoraTargets::default(), host), LoraTargets::default()),
        };
        cfg.lora = Some(LoraCfg::new(lora.rank, lora.alpha, target_leaves(&cfg.model.text, targets)));
        let m = Qwen4Train::lora(cfg, params, table, opts.batch_size as usize, adapter).map_err(std::io::Error::other)?;
        fit.fit(m)
    }

    fn save_adapter(trained: &Qwen4Train<'static>, path: &Path, lineage: &AdapterLineage<'_>) -> std::io::Result<()> {
        let name = path.to_str().ok_or_else(|| invalid(path, "not a UTF-8 path"))?;
        model::adapter::file::save_model_adapter(name, trained, lineage.card_id, lineage.base_id, lineage.dataset_id, lineage.provenance.clone())
    }

    /// The release directory at `out`: the text tensors of `trained` (a file [`Qwen4Train::save_stored`] wrote, or a
    /// release directory) with `adapter` folded in when given, in the release's own encoding, beside the frozen
    /// tensors of the base in `tokenizer_dir` (its release directory) as they are stored, the base's configuration and
    /// tokenizer files.
    fn export_checkpoint(trained: &Path, tokenizer_dir: &Path, out: &Path, adapter: Option<&Path>, keep_going: &mut dyn FnMut() -> bool) -> Result<(), String> {
        super::export::export(trained, tokenizer_dir, out, adapter, keep_going)
    }
}

/// A release's stored dtype in the BF16 layout for `name`, `None` when the layout has no such tensor.
pub(crate) fn stored_dtype(manifest: &Manifest, name: &str) -> Option<StoredDtype> {
    manifest.stored().iter().find(|t| t.name == name).map(|t| t.dtype)
}
