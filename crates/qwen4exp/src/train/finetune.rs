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
//! of the f64-gradchecked implementation, AdamW from `adamw::NamedMoments`. [`Qwen4Train::on_device`] moves the
//! training onto a device ([`crate::train::device::DeviceTrainer`], the same math as kernels): the forward keeps its
//! pass under the saved-activation policy, the backward adds into the device's gradients, and AdamW and its moments
//! live there; the host keeps the base and copies the trained tensors back when it reads them (a saved adapter, an
//! export). An edit's seams run where the build runs: on the device they read and override the device's forward and
//! write an edit beside the stored linear (`crate::edit_seams`). [`Qwen4Trainer`] trains on the device when one with the
//! trainer's kernels is selected and the run fits it ([`training_device`]), on the host otherwise. A full fine-tune trains what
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

use gpu_core::Gpu;

use super::lora::{sites, Adapter, LoraTargets};
use super::net::{Net, Probe, Replace, Tape};
use super::params::{full_trainable, held_params, load, FullTargets, Params};
use crate::config::Qwen4Config;
use crate::train::device::{BaseResidency, DeviceTrainer, Row};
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
    Full { trainable: BTreeSet<String>, targets: FullTargets },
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
    /// Whether `params` holds the base; a build over a stored base on the device decodes it on first read.
    base_on_host: Cell<bool>,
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
    /// The device the build trains on, `None` on the host.
    device: Option<OnDevice<'t>>,
}

/// A build training on a device: the trained tensors, their gradients and AdamW state are the device's; the host
/// copies of the trained tensors are refreshed from it before the host reads them.
struct OnDevice<'t> {
    trainer: RefCell<DeviceTrainer<'t>>,
    /// Whether the host copies of the trained tensors equal the device's.
    synced: Cell<bool>,
    /// Whether the latest forward ran on the device, so its backward does too.
    forwarded: Cell<bool>,
    /// The batch row of each sequence the latest device forward ran (rows with nothing scored are not run).
    ran: RefCell<Vec<usize>>,
}

impl<'t> Qwen4Train<'t> {
    /// A full fine-tune of `params` (every tensor [`held_params`] names, the stored convention) training what
    /// `targets` names, the N-gram rows read from `table`, for batches of `rows` sequences of `cfg.block` tokens.
    pub fn full(cfg: TrainConfig, params: Params<f32>, table: Rc<dyn Weights + 't>, rows: usize, targets: FullTargets) -> Result<Self, String> {
        let trainable = full_trainable(&cfg.model, targets)?;
        Self::build(cfg, Some(params), table, rows, Tuning::Full { trainable, targets })
    }

    /// LoRA over the frozen `params` with `adapter` (its sites [`TrainConfig::lora`]'s targets), the rest as
    /// [`Self::full`].
    pub fn lora(cfg: TrainConfig, params: Params<f32>, table: Rc<dyn Weights + 't>, rows: usize, adapter: Adapter) -> Result<Self, String> {
        if cfg.lora.is_none() {
            return Err("qwen4exp: a LoRA build needs the adapter's configuration".into());
        }
        Self::build(cfg, Some(params), table, rows, Tuning::Lora { adapter })
    }

    /// LoRA with `adapter` on `gpu` over the release `table` held as it is stored
    /// ([`DeviceTrainer::lora_stored`], every layer on the device or one at a time as `residency` says). The host holds
    /// no copy of the base: it decodes one from `table` only when something reads the base there (an edit's seams, a
    /// fold of the adapter into a saved model), refused then when it does not fit host memory.
    pub fn lora_stored(cfg: TrainConfig, table: Rc<dyn Weights + 't>, rows: usize, adapter: Adapter, gpu: Gpu, residency: crate::train::device::BaseResidency) -> Result<Self, String> {
        let lora = cfg.lora.as_ref().ok_or("qwen4exp: a LoRA build needs the adapter's configuration")?;
        let scale = model::adapter::TargetHp::new(lora.rank as usize, lora.alpha).scale();
        let trainer = DeviceTrainer::lora_stored(gpu, &cfg.model, Rc::clone(&table), &adapter.to_tensors(), scale, 0.0, residency)?;
        let mut m = Self::build(cfg, None, table, rows, Tuning::Lora { adapter })?;
        m.device = Some(OnDevice { trainer: RefCell::new(trainer), synced: Cell::new(true), forwarded: Cell::new(false), ran: RefCell::new(Vec::new()) });
        Ok(m)
    }

    /// A build over `params`, or with `None` over a base the host decodes from `table` when first read
    /// ([`Self::ensure_base`]).
    fn build(cfg: TrainConfig, params: Option<Params<f32>>, table: Rc<dyn Weights + 't>, rows: usize, tuning: Tuning) -> Result<Self, String> {
        let block = cfg.block as usize;
        if rows == 0 || block == 0 {
            return Err(format!("qwen4exp: a batch of {rows} rows of {block} tokens"));
        }
        if let Some(params) = &params {
            if let Some((name, _, _)) = held_params(&cfg.model)?.into_iter().find(|(n, _, _)| !params.contains(n)) {
                return Err(format!("qwen4exp: the parameters hold no {name}"));
            }
        }
        let base_on_host = Cell::new(params.is_some());
        let model = Qwen4Train {
            cfg,
            base_on_host,
            params: RefCell::new(params.unwrap_or_else(|| Params::new(BTreeMap::new()))),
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
            device: None,
        };
        model.reset_grads()?;
        Ok(model)
    }

    pub fn train_config(&self) -> &TrainConfig {
        &self.cfg
    }

    /// This build training on `gpu` (holding [`crate::train::device::pipelines`]) from now on: the trained tensors,
    /// their gradients and moments move to the device (moments restart at zero, as before a first step), the base
    /// is uploaded beside them. The host keeps the base for what runs there (an edit's seams, a save).
    pub fn on_device(mut self, gpu: Gpu) -> Result<Self, String> {
        let trainer = {
            let params = self.params.borrow();
            let table = Rc::clone(&self.table);
            match &*self.tuning.borrow() {
                Tuning::Full { targets, .. } => DeviceTrainer::full(gpu, &self.cfg.model, &params, table, super::FullConfig { targets: *targets, saved: self.policy.get(), ..super::FullConfig::new(0.0) })?,
                Tuning::Lora { adapter } => {
                    let lora = self.cfg.lora.as_ref().ok_or("qwen4exp: a LoRA build needs the adapter's configuration")?;
                    let scale = model::adapter::TargetHp::new(lora.rank as usize, lora.alpha).scale();
                    let mut t = DeviceTrainer::lora(gpu, &self.cfg.model, &params, table, &adapter.to_tensors(), scale, 0.0)?;
                    t.set_saved_policy(self.policy.get());
                    t
                }
            }
        };
        self.device = Some(OnDevice { trainer: RefCell::new(trainer), synced: Cell::new(true), forwarded: Cell::new(false), ran: RefCell::new(Vec::new()) });
        Ok(self)
    }

    /// A capture of the edit seams on the device ([`DeviceTrainer::capture`]) when the build runs there, else `None`.
    pub(crate) fn device_capture(&self, tokens: &[Vec<u32>], depth: usize, boundaries: &BTreeSet<usize>, layers: &BTreeSet<usize>) -> Option<Result<crate::train::device::Captured, String>> {
        self.device.as_ref().map(|dev| dev.trainer.borrow_mut().capture(tokens, depth, boundaries, layers))
    }

    /// Whether the build trains on a device.
    pub fn is_on_device(&self) -> bool {
        self.device.is_some()
    }

    /// Whether the host holds a decoded copy of the base: always for a host build, for a build over a stored base only
    /// once something read the base on the host ([`Self::lora_stored`]).
    pub fn base_decoded_on_host(&self) -> bool {
        self.base_on_host.get()
    }

    /// The host's base, decoded from the release the first time it is read when the build holds it only on the device
    /// ([`Self::lora_stored`]); refused when the decoded base does not fit host memory.
    fn ensure_base(&self) -> Result<(), String> {
        if self.base_on_host.get() {
            return Ok(());
        }
        let held: u64 = held_params(&self.cfg.model)?.iter().map(|(_, s, _)| s.iter().product::<usize>() as u64).sum();
        if let Some(free) = model::memplan::host_available_bytes().filter(|&free| held * 4 > free) {
            return Err(format!("qwen4exp: the base is held in its stored encoding on the device; reading it on the host (an edit's seams, a fold) decodes {held} parameters to {} bytes, {free} are available", held * 4));
        }
        *self.params.borrow_mut() = super::load(&self.cfg.model, &*self.table)?;
        *self.effective.borrow_mut() = None;
        self.base_on_host.set(true);
        Ok(())
    }

    /// The host's base and trained tensors current: [`Self::ensure_base`], then [`Self::pull`].
    fn host_view(&self) -> Result<(), String> {
        self.ensure_base()?;
        self.pull()
    }

    /// Copy the device's trained tensors to the host copies when they moved since the last copy.
    fn pull(&self) -> Result<(), String> {
        let Some(dev) = &self.device else { return Ok(()) };
        if dev.synced.get() {
            return Ok(());
        }
        let trainer = dev.trainer.borrow();
        let mut tuning = self.tuning.borrow_mut();
        let mut params = self.params.borrow_mut();
        for name in trainer.trainable() {
            let v = trainer.read_weight(name)?;
            let slot = match &mut *tuning {
                Tuning::Lora { adapter } => adapter.factor_mut(name).ok_or_else(|| format!("qwen4exp: no factor {name}"))?,
                Tuning::Full { .. } => params.get_mut(name)?,
            };
            slot.copy_from_slice(&v);
        }
        *self.effective.borrow_mut() = None;
        dev.synced.set(true);
        Ok(())
    }

    pub(crate) fn text(&self) -> &crate::config::TextConfig {
        &self.cfg.model.text
    }

    /// The base (a full fine-tune: the trained values), in the stored convention.
    pub fn params(&self) -> Ref<'_, Params<f32>> {
        self.host_view().unwrap_or_else(|e| panic!("{e}"));
        self.params.borrow()
    }

    /// The adapter's tensors of a LoRA build ([`Adapter::to_tensors`]); `None` for a full fine-tune.
    pub fn adapter_tensors(&self) -> Option<ShapedTensors<usize>> {
        self.pull().unwrap_or_else(|e| panic!("{e}"));
        match &*self.tuning.borrow() {
            Tuning::Lora { adapter } => Some(adapter.to_tensors()),
            Tuning::Full { .. } => None,
        }
    }

    /// The parameter set the forward runs: the base, with a LoRA build's effective site weights.
    pub fn served_params(&self) -> Result<Params<f32>, String> {
        self.host_view()?;
        match &*self.tuning.borrow() {
            Tuning::Lora { adapter } => adapter.fold(&self.params.borrow(), 1.0),
            Tuning::Full { .. } => Ok(self.params.borrow().clone()),
        }
    }

    /// Run `f` on the network over the current weights (a LoRA build's sites at their effective weights).
    pub(crate) fn with_net<R>(&self, f: impl FnOnce(&Net<'_, f32>) -> Result<R, String>) -> Result<R, String> {
        self.host_view()?;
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
            Tuning::Full { trainable, .. } => trainable.clone(),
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
            Tuning::Full { trainable, .. } => trainable.iter().cloned().collect(),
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
        if let Some(dev) = &self.device {
            return self.device_forward(dev);
        }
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

    /// [`Self::forward_impl`] on the device: each row through its last scored position (an edit's override in place),
    /// the pass held there.
    fn device_forward(&self, dev: &OnDevice<'t>) -> Result<f32, String> {
        let loss_weights = self.weights.borrow();
        let mut rows = Vec::with_capacity(self.rows);
        let mut at = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let (tokens, targets, len) = self.row(r)?;
            if len == 0 {
                continue;
            }
            let weights = (0..len).map(|p| loss_weights.as_ref().map_or(1.0, |w| w[r * self.block + p])).collect();
            rows.push(Row { tokens: tokens[..len].to_vec(), targets: targets[..len].to_vec(), weights });
            at.push(r);
        }
        self.saved.borrow_mut().clear();
        let replacement = self.ovr.borrow().as_ref().map(|o| {
            let width = self.width();
            let mut placed = Vec::with_capacity(o.positions.len());
            for (i, &(r, p)) in o.positions.iter().enumerate() {
                let Some(seq) = at.iter().position(|&a| a == r as usize) else { continue };
                if (p as usize) < rows[seq].tokens.len() {
                    placed.push((seq, p as usize, o.values[i * width..(i + 1) * width].to_vec()));
                }
            }
            crate::train::device::RowReplacement { boundary: o.boundary, rows: placed }
        });
        dev.forwarded.set(false);
        let mut trainer = dev.trainer.borrow_mut();
        let (loss, row_logprobs) = match &replacement {
            Some(r) => trainer.forward_rows_replacing(rows, f64::from(self.denom()), r)?,
            None => trainer.forward_rows(rows, f64::from(self.denom()))?,
        };
        drop(trainer);
        let mut logprobs = vec![0.0f32; self.rows * self.block];
        for (&r, lp) in at.iter().zip(row_logprobs) {
            logprobs[r * self.block..r * self.block + lp.len()].copy_from_slice(&lp);
        }
        *self.logprobs.borrow_mut() = logprobs;
        *dev.ran.borrow_mut() = at;
        dev.forwarded.set(true);
        Ok(loss as f32)
    }

    fn backward_impl(&self) -> Result<(), String> {
        if let Some(dev) = &self.device {
            if !dev.forwarded.replace(false) {
                return Err("qwen4exp: a backward on the device without a device forward before it".into());
            }
            let Some(o) = self.ovr.borrow().as_ref().map(|o| (o.positions.clone(), o.rows)) else {
                return dev.trainer.borrow_mut().backward();
            };
            return self.device_override_backward(dev, &o.0, o.1);
        }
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

    /// The gradient of the override's rows (`positions`, `rows` of them) from the device's backward that stops at the
    /// boundary.
    fn device_override_backward(&self, dev: &OnDevice<'t>, positions: &[model::editing::Position], rows: usize) -> Result<(), String> {
        let width = self.width();
        let per_seq = dev.trainer.borrow_mut().replaced_rows_grad()?;
        let ran = dev.ran.borrow();
        let mut grad = vec![0.0f32; rows * width];
        for (i, &(r, p)) in positions.iter().enumerate() {
            let Some(seq) = ran.iter().position(|&a| a == r as usize) else { continue };
            let p = p as usize;
            if let Some(row) = per_seq[seq].get(p * width..(p + 1) * width) {
                grad[i * width..(i + 1) * width].copy_from_slice(row);
            }
        }
        let ovr = self.ovr.borrow();
        *ovr.as_ref().expect("an override is set").grad.borrow_mut() = grad;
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
        if let Some(dev) = &self.device {
            dev.trainer.borrow_mut().adamw_step(t, lr, wd, adam, clip, extra_scale)?;
            dev.synced.set(false);
            return Ok(());
        }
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
        if let Some(dev) = &self.device {
            dev.trainer.borrow_mut().set_saved_policy(policy);
        }
        Ok(())
    }

    fn forward(&self) -> f32 {
        self.forward_impl().unwrap_or_else(|e| panic!("{e}"))
    }

    fn backward(&self) {
        self.backward_impl().unwrap_or_else(|e| panic!("{e}"))
    }

    fn zero_grads(&self) {
        if let Some(dev) = &self.device {
            dev.trainer.borrow().zero_grads();
        }
        self.grads.borrow_mut().values_mut().for_each(|g| g.fill(0.0));
        if let Some(o) = self.ovr.borrow().as_ref() {
            o.grad.borrow_mut().fill(0.0);
        }
    }

    fn adamw_step(&self, t: u32, lr: f32, wd: f32, adam: Adam, clip: Option<f32>, extra_scale: f32) {
        self.adamw_impl(t, lr, wd, adam, clip, extra_scale).unwrap_or_else(|e| panic!("{e}"))
    }

    fn last_grad_norm(&self) -> Option<f32> {
        match &self.device {
            Some(dev) => dev.trainer.borrow().last_grad_norm(),
            None => self.last_norm.get(),
        }
    }

    fn poll_wait(&self) {}

    fn optimized_params(&self) -> Option<Vec<String>> {
        Some(self.param_names())
    }

    fn read_moments(&self, name: &str) -> Option<(Vec<f32>, Vec<f32>)> {
        if let Some(dev) = &self.device {
            return dev.trainer.borrow().read_moments(name);
        }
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
        if let Some(dev) = &self.device {
            return dev.trainer.borrow().write_moments(name, m, v);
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

    /// A factor of a LoRA build (read without the base: saving an adapter decodes nothing), else a base tensor: on a
    /// device the trainer's (a linear held as stored decoded alone, with any edit written into it, so an edit's read
    /// decodes one linear, not the base), on the host as the forward multiplies it (a site at its effective weight).
    fn read_weight(&self, name: &str) -> Vec<f32> {
        self.pull().unwrap_or_else(|e| panic!("{e}"));
        if let Tuning::Lora { adapter } = &*self.tuning.borrow() {
            if let Some(f) = adapter.factor(name) {
                return f.to_vec();
            }
        }
        if let Some(dev) = &self.device {
            return dev.trainer.borrow().read_weight(name).unwrap_or_else(|e| panic!("{e}"));
        }
        self.host_view().unwrap_or_else(|e| panic!("{e}"));
        self.with_net(|net| net.tensor(name).map(<[f32]>::to_vec)).unwrap_or_else(|e| panic!("{e}"))
    }

    /// A factor of a LoRA build (written without the base: restoring a saved state decodes nothing), else the base
    /// tensor (an edit's write; a LoRA build's site keeps its adapter on top): on a device the trainer's (a linear held
    /// as stored keeps its stored value and adds the difference), and the host's copy too when the host holds the base.
    fn write_weight(&self, name: &str, data: &[f32]) {
        let factor = matches!(&*self.tuning.borrow(), Tuning::Lora { adapter } if adapter.factor(name).is_some());
        if factor {
            self.pull().unwrap_or_else(|e| panic!("{e}"));
        } else if self.device.is_none() {
            self.host_view().unwrap_or_else(|e| panic!("{e}"));
        }
        if let Some(dev) = &self.device {
            dev.trainer.borrow_mut().write_weight(name, data).unwrap_or_else(|e| panic!("{e}"));
            if !factor && !self.base_on_host.get() {
                return;
            }
        }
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
        if let Some(dev) = &self.device {
            return dev.trainer.borrow().read_grad(name).unwrap_or_else(|e| panic!("{e}"));
        }
        self.grads.borrow().get(name).unwrap_or_else(|e| panic!("{e}")).to_vec()
    }

    fn write_grad(&self, name: &str, data: &[f32]) -> Result<(), String> {
        if let Some(dev) = &self.device {
            return dev.trainer.borrow().write_grad(name, data);
        }
        let mut grads = self.grads.borrow_mut();
        let g = grads.get_mut(name)?;
        if g.len() != data.len() {
            return Err(format!("qwen4exp: {} gradient values for {name} of {}", data.len(), g.len()));
        }
        g.copy_from_slice(data);
        Ok(())
    }

    fn logits_all(&self, tokens: &[u32]) -> Option<Vec<f32>> {
        if let Some(dev) = &self.device {
            return Some(dev.trainer.borrow_mut().logits(tokens).unwrap_or_else(|e| panic!("{e}")));
        }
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
/// anything is decoded when the f32 parameters do not fit host memory.
pub fn open_base(path: &Path, block: u32) -> std::io::Result<(TrainConfig, Params<f32>, Rc<dyn Weights>)> {
    let (cfg, source) = open_release(path, block)?;
    let dir = release_dir(path);
    let held: u64 = held_params(&cfg.model).map_err(|e| invalid(dir, e))?.iter().map(|(_, s, _)| s.iter().product::<usize>() as u64).sum();
    let need = held * 4;
    if let Some(free) = model::memplan::host_available_bytes().filter(|&free| need > free) {
        return Err(std::io::Error::new(std::io::ErrorKind::OutOfMemory, format!("qwen4exp holds its base in f32 on the host: {held} parameters need {need} bytes of host memory, {free} are available")));
    }
    let params = load(&cfg.model, &*source).map_err(|e| invalid(dir, e))?;
    Ok((cfg, params, source))
}

/// The release at `path` opened as it is stored, nothing decoded: its configuration for rows of `block` tokens and the
/// release itself. `path` is a safetensors release (its directory or a file in it), or a GGUF text model (the file,
/// any part of a split one, or a directory holding it with no `config.json`, as the model store keeps a pulled GGUF).
pub fn open_release(path: &Path, block: u32) -> std::io::Result<(TrainConfig, Rc<dyn Weights>)> {
    let dir = release_dir(path);
    let (json, source): (serde_json::Value, Rc<dyn Weights>) = match gguf_release(path)? {
        Some(file) => {
            let source = crate::gguf::GgufSource::open(&file.to_string_lossy()).map_err(|e| invalid(&file, e))?;
            (source.config_json().map_err(|e| invalid(&file, e))?, Rc::new(source))
        }
        None => {
            let text = std::fs::read_to_string(dir.join("config.json")).map_err(|e| invalid(dir, format!("config.json: {e}")))?;
            let json: serde_json::Value = serde_json::from_str(&text).map_err(|e| invalid(dir, format!("config.json: {e}")))?;
            let cfg = Qwen4Config::from_json_checked(&json.to_string()).map_err(|e| invalid(dir, e))?;
            (json, Rc::new(open_dir(dir, &cfg, ImportScope::default()).map_err(|e| invalid(dir, e))?))
        }
    };
    let cfg = TrainConfig::from_value(json, block).map_err(|e| invalid(dir, e))?;
    if block as usize > cfg.model.text.max_position_embeddings {
        return Err(invalid(dir, format!("training rows of {block} tokens are longer than the model's {} positions", cfg.model.text.max_position_embeddings)));
    }
    Ok((cfg, source))
}

/// The GGUF text model `path` names ([`crate::gguf::text_model_in`]), when it names one and is not a safetensors
/// release (a directory with a `config.json`).
fn gguf_release(path: &Path) -> std::io::Result<Option<PathBuf>> {
    if path.is_dir() && path.join("config.json").is_file() {
        return Ok(None);
    }
    crate::gguf::text_model_in(path).map_err(|e| invalid(path, e))
}

/// The memory a build of `m` holds where it trains, as the planner prices a run ([`model::memplan`]): the frozen base
/// and the trained tensors in f32, a gradient and two AdamW moments per trained value, and one step's activations over
/// `m`'s batch (every layer's kept, or each rebuilt in its backward).
pub fn training_footprint(m: &Qwen4Train<'_>) -> model::memplan::TrainingFootprint {
    let names = m.optimised();
    let trained: Vec<(String, usize)> = names.iter().map(|n| (n.clone(), m.value_len(n))).collect();
    let held: u64 = m.params.borrow().iter().map(|(_, v)| v.len() as u64).sum();
    let frozen = match &*m.tuning.borrow() {
        Tuning::Full { .. } => held - trained.iter().map(|(_, n)| *n as u64).sum::<u64>(),
        Tuning::Lora { .. } => held,
    };
    footprint(m.text(), frozen * 4, trained, m.rows * m.block)
}

/// The memory a full fine-tune of `cfg`'s text model holds on a device (the device trainer's: every held tensor in
/// f32, a gradient and two AdamW moments per trained value) for steps of `tokens` tokens, from the configuration
/// alone: what a plan for a release too large to load is made from.
pub fn full_footprint(cfg: &Qwen4Config, targets: FullTargets, tokens: usize) -> Result<model::memplan::TrainingFootprint, String> {
    let trainable = full_trainable(cfg, targets)?;
    let (mut frozen, mut trained) = (0u64, Vec::new());
    for (name, shape, _) in held_params(cfg)? {
        let n: usize = shape.iter().product();
        if trainable.contains(&name) {
            trained.push((name, n));
        } else {
            frozen += n as u64;
        }
    }
    Ok(footprint(&cfg.text, frozen * 4, trained, tokens))
}

/// A device run's footprint: `frozen` bytes of base, `trained` f32 values with a gradient and two AdamW moments each,
/// and one step's activations over `tokens` tokens of `text` (every layer's kept, or each rebuilt in its backward
/// from the layer-boundary streams).
fn footprint(text: &crate::config::TextConfig, frozen: u64, trained: Vec<(String, usize)>, tokens: usize) -> model::memplan::TrainingFootprint {
    let tokens = tokens as u32;
    let width = (text.hc.count * text.hidden_size) as u64;
    // the logits, their gradient and the cross-entropy's scratch of every row, beside the layers' activations
    let head = 3 * u64::from(tokens) * text.vocab_size as u64 * 4;
    let layers = text.num_hidden_layers as u64;
    let keep = model::memplan::calibrated_activation_bytes(tokens, layers, width) + head;
    let recompute = model::memplan::calibrated_activation_bytes(tokens, 1, width) + u64::from(tokens) * width * 4 * layers + head;
    model::memplan::TrainingFootprint {
        frozen_weight_bytes: frozen,
        trainable: trained,
        precision: model::memplan::ParamPrecision::FP32,
        moment_slots: 2,
        int8_block: paramstore::DEVICE_INT8_BLOCK,
        optimizer_state_on_host: false,
        activation_bytes: keep,
        // a model this shallow keeps its layers for less than their boundaries and one rebuilt layer
        recompute_activation_bytes: (recompute < keep).then_some(recompute),
        saved_boundaries: None,
    }
}

/// The memory of LoRA with `adapter` over the release `text` describes, held on a device as it is stored
/// ([`Qwen4Train::lora_stored`]), for steps of `tokens` tokens: each tensor at the tier `tier_of` names (a release's
/// `Weights::stored_tier`, or a header's encodings for a plan made without the file), every layer's frozen linears
/// on the device ([`BaseResidency::Resident`]) or the largest layer's alone ([`BaseResidency::Streamed`]) beside the
/// embedding, the head and the model-level read.
pub fn stored_lora_footprint(cfg: &Qwen4Config, tier_of: &dyn Fn(&str) -> Result<gpu_core::select::Dtype, String>, adapter: &Adapter, tokens: usize, residency: BaseResidency) -> Result<model::memplan::TrainingFootprint, String> {
    let manifest = Manifest::from_config(cfg, Layout::Bf16)?;
    let shape = crate::placement::StateShape { max_seq_len: 0, sequences: 0, mtp: false };
    let bytes = crate::placement::layer_bytes(&cfg.text, &manifest, tier_of, shape)?;
    let layers = match residency {
        BaseResidency::Resident => bytes.per_layer.iter().sum::<u64>(),
        BaseResidency::Streamed => bytes.per_layer.iter().copied().max().unwrap_or(0),
    };
    let trained = adapter.to_tensors().into_iter().map(|(n, _, v)| (n, v.len())).collect();
    Ok(footprint(&cfg.text, layers + bytes.embed + bytes.head, trained, tokens))
}

/// A device that runs the trainer's kernels (QSA's sparse attention needs workgroup reductions, which the CPU backend
/// has not), or why not.
fn trainer_gpu() -> Result<Gpu, String> {
    let gpu = Gpu::new(&crate::train::device::pipelines());
    if !gpu.caps().workgroup_reductions {
        return Err(format!("the {} backend runs no workgroup reductions, which the device trainer's sparse attention needs", gpu.kind()));
    }
    Ok(gpu)
}

/// How LoRA with `adapter` over a release held as stored (each tensor at the tier `tier_of` names) trains in
/// `capacity`, for steps of `tokens` tokens: with every layer resident when the planner fits that, else streamed one
/// layer at a time; each layer rebuilt in its backward either way; with the plan's demands; else why neither fits.
///
/// The activations are rebuilt layer by layer because a stored base's routed experts run one by one (their weights are
/// stored, not f32): keeping every layer would hold each routed expert's rows and products for every sequence and
/// layer, many small buffers the calibrated rate does not price (a keep pass over the 40 layers of the Q4_K release
/// with six 70-token rows passed 22 GiB on a 24 GB card while the plan priced 3 GiB).
pub fn stored_lora_plan(cfg: &Qwen4Config, tier_of: &dyn Fn(&str) -> Result<gpu_core::select::Dtype, String>, adapter: &Adapter, tokens: usize, capacity: model::memplan::Capacity) -> Result<(BaseResidency, SavedPolicy, Vec<model::memplan::Demand>), String> {
    use model::memplan::{Authorized, Category, Demand};
    let mut why = Vec::new();
    for residency in [BaseResidency::Resident, BaseResidency::Streamed] {
        let footprint = stored_lora_footprint(cfg, tier_of, adapter, tokens, residency)?;
        let rebuilt = footprint.recompute_activation_bytes.unwrap_or(footprint.activation_bytes);
        let mut demands = model::memplan::training_demands(&footprint).map_err(|e| e.to_string())?;
        for d in demands.iter_mut().filter(|d| d.category == Category::Activations) {
            *d = Demand::fixed(Category::Activations, SavedPolicy::Recompute.label(), rebuilt);
        }
        match model::memplan::plan(&demands, capacity, &Authorized::none()) {
            Ok(_) => return Ok((residency, SavedPolicy::Recompute, demands)),
            Err(e) => why.push(format!("{residency:?}: {e}")),
        }
    }
    Err(why.join("; "))
}

/// Where LoRA with `adapter` over the release `table` trains on the device ([`stored_lora_plan`] in the selected
/// device's capacity), else why it does not fit.
pub fn stored_lora_placement(cfg: &Qwen4Config, table: &dyn Weights, adapter: &Adapter, tokens: usize) -> Result<(Gpu, BaseResidency, SavedPolicy), String> {
    let gpu = trainer_gpu()?;
    let measured = model::memplan::Capacity::measured_for(&gpu);
    let capacity = model::memplan::Capacity { device_bytes: model::memplan::train_room(measured.device_bytes), ..measured };
    match stored_lora_plan(cfg, &|n| table.stored_tier(n), adapter, tokens, capacity) {
        Ok((residency, policy, _)) => Ok((gpu, residency, policy)),
        Err(why) => Err(format!("the run does not fit the {} device ({why})", gpu.kind())),
    }
}

/// The device `m` trains on: the selected one when it runs the trainer's kernels (QSA's sparse attention needs
/// workgroup reductions, which the CPU backend has not) and the planner fits the run there with the activation policy
/// it asked for; else why not, and the host trains it.
pub fn training_device(m: &Qwen4Train<'_>) -> Result<Gpu, String> {
    let gpu = trainer_gpu()?;
    let mut footprint = training_footprint(m);
    if m.policy.get() == SavedPolicy::Recompute {
        footprint.activation_bytes = footprint.recompute_activation_bytes.unwrap_or(footprint.activation_bytes);
    }
    let demands = model::memplan::training_demands(&footprint).map_err(|e| e.to_string())?;
    model::memplan::plan(&demands, model::memplan::Capacity::measured_for(&gpu), &model::memplan::Authorized::none()).map_err(|e| format!("the run does not fit the {} device: {e}", gpu.kind()))?;
    Ok(gpu)
}

/// `m` on [`training_device`]'s device, else on the host when its training state (a gradient and two moments per
/// trained value beside the base) fits host memory. Where it trains is said once on standard error.
fn placed(m: Qwen4Train<'static>) -> std::io::Result<Qwen4Train<'static>> {
    match training_device(&m) {
        Ok(gpu) => {
            eprintln!("qwen4exp: training on the {} device", gpu.kind());
            m.on_device(gpu).map_err(std::io::Error::other)
        }
        Err(why) => {
            let trained: u64 = m.optimised().iter().map(|n| m.value_len(n) as u64).sum();
            let need = trained * 4 * 3;
            if let Some(free) = model::memplan::host_available_bytes().filter(|&free| need > free) {
                return Err(std::io::Error::new(std::io::ErrorKind::OutOfMemory, format!("qwen4exp: no device takes the run ({why}), and on the host its {trained} trained values need {need} bytes for their gradients and moments, {free} are available")));
            }
            eprintln!("qwen4exp: training on the host: {why}");
            Ok(m)
        }
    }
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
    const POLICY_GRADIENT: bool = true;
    /// The base is decoded to f32 on the host.
    const LORA_BASES: model::policy::TrainBases = model::policy::TrainBases { model: FAMILY, bases: &[gpu_core::select::Dtype::F32] };
    /// f32 values and f32 moments on the host.
    const TRAIN_PRECISION: model::TrainPrecisionSupport = model::TrainPrecisionSupport { model: FAMILY, state: model::StateSupport::Fp32, resident: false, layer_streamed: false, f32_streamed: false, projected_gradients: false, emulated_gemm: false };

    fn checkpoint_path(_weights: &Path, model_dir: &Path) -> PathBuf {
        model_dir.to_path_buf()
    }

    fn vocab(open: &Path) -> Result<usize, String> {
        if let Some(file) = gguf_release(open).map_err(|e| e.to_string())? {
            let mg = checkpoint::gguf::MmapGguf::open(&file.to_string_lossy()).map_err(|e| format!("{}: {e}", file.display()))?;
            return Ok(crate::gguf::config_from_gguf(&mg).map_err(|e| format!("{}: {e}", file.display()))?.text.vocab_size);
        }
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
        fit.fit(placed(m)?)
    }

    fn train_lora(base: &Path, lora: &LoraRequest<'_>, opts: &FitOpts, fit: &mut impl ModelFit) -> std::io::Result<(FitReport, Qwen4Train<'static>)> {
        lora.checked_uniform::<Self>()?;
        if !lora.modules_to_save.is_empty() {
            return Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "qwen4exp: no base tensors train beside the factors (modules_to_save)"));
        }
        let (mut cfg, table) = open_release(base, opts.block_size)?;
        let host = HostLoraCfg { rank: lora.rank as usize, alpha: lora.alpha, seed: opts.seed };
        let (adapter, targets) = match lora.continue_from {
            Some(path) => read_adapter(&cfg.model.text, path, host).map_err(|e| invalid(path, e))?,
            None => (Adapter::new(&cfg.model.text, LoraTargets::default(), host), LoraTargets::default()),
        };
        cfg.lora = Some(LoraCfg::new(lora.rank, lora.alpha, target_leaves(&cfg.model.text, targets)));
        let rows = opts.batch_size as usize;
        // On a device the base stays in the release's encoding; on the host it is decoded to f32.
        match stored_lora_placement(&cfg.model, &*table, &adapter, rows * opts.block_size as usize) {
            Ok((gpu, residency, policy)) => {
                eprintln!("qwen4exp: training on the {} device, the base held as stored ({residency:?}, activations {})", gpu.kind(), policy.label());
                let mut m = Qwen4Train::lora_stored(cfg, table, rows, adapter, gpu, residency).map_err(std::io::Error::other)?;
                model::Model::set_saved_policy(&mut m, policy).map_err(std::io::Error::other)?;
                fit.fit(m)
            }
            Err(why) => {
                let (cfg_f32, params, table) = open_base(base, opts.block_size)?;
                let cfg = TrainConfig { lora: cfg.lora, ..cfg_f32 };
                eprintln!("qwen4exp: training on the host: {why}");
                fit.fit(Qwen4Train::lora(cfg, params, table, rows, adapter).map_err(std::io::Error::other)?)
            }
        }
    }

    /// The plan [`Self::train_lora`] trains a release held as stored by ([`stored_lora_plan`]), on a card of
    /// `card_bytes`; `None` for a release the device trainer does not take as stored (none yet: every release opens).
    fn lora_demands(open: &Path, rank: u32, tokens: u32, card_bytes: u64) -> Result<Option<(Vec<model::memplan::Demand>, String)>, String> {
        let (cfg, table) = open_release(open, tokens).map_err(|e| e.to_string())?;
        // The factors are drawn only to be sized.
        let adapter = Adapter::new(&cfg.model.text, LoraTargets::default(), HostLoraCfg { rank: rank as usize, alpha: rank as f32, seed: data::rng::Lcg::random().next_u32() as u64 });
        let capacity = model::memplan::Capacity { device_bytes: model::memplan::train_room(card_bytes), host_bytes: u64::MAX };
        let (residency, policy, demands) = stored_lora_plan(&cfg.model, &|n| table.stored_tier(n), &adapter, tokens as usize, capacity).map_err(|why| format!("qwen4exp: a LoRA run of rank {rank} over rows of {tokens} tokens does not fit a card of {card_bytes} bytes ({why})"))?;
        Ok(Some((demands, format!("the base held as the release stores it ({residency:?}), activations {}", policy.label()))))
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
