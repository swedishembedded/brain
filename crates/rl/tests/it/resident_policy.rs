// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training a language model's own weights on a card too small to hold
// their dense gradients, for its clients. If your team needs expertise in memory-bounded full-weight training then you
// can procure our services by sending an email to info@swedishembedded.com.

//! A bigram policy whose one linear is a resident full fine-tune tensor ([`model::resident_ft::ResidentFullFt`]),
//! dense or with its weight gradient formed in a low-rank basis ([`ResidentSpec::projected`]).
//!
//! The model is the smallest [`Model`] with token objectives that trains a base's own weights through the resident
//! state the families use: `logits = scale * W E[token]` over a frozen embedding `E`, the loss a weighted
//! cross-entropy, the weight gradient the resident state's own (`ResidentFullFt::weight_grad`), the update its
//! optimizer's (AdamW, in the basis for a projected tensor), and the resume state its commit and restore. What the
//! policy-gradient objective and its feed do with it is what they do with a family's model.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use data::rng::Lcg;
use gpu_core::provider::library::GemmPrecision;
use model::memplan::{Authorized, Capacity};
use model::ops::{training_kernel_list, GradDtype, Ops};
use model::projgrad::{Basis, BasisFit};
use model::resident_ft::{ClipPass, ResidentBudget, ResidentFtConfig, ResidentFullFt, ResidentSpec, ResidentValue};
use model::training::TokenObjectives;
use model::{Batch, Model, ModelConfig, IGNORE};
use optim::rule::Rule;
use optim::Adam;
use paramstore::precision::{MasterPolicy, StateFormat};

/// The one trained tensor: the output projection, `[vocab, width]`.
const WEIGHT: &str = "w";
/// The largest calibration noise: what keeps a basis fitted to activations of a lower dimension well posed.
const CALIBRATION_NOISE: f32 = 1e-4;

#[derive(Clone, Debug, PartialEq)]
pub struct PolicyConfig {
    pub vocab: u32,
    /// The width of a token's feature vector (the contraction width of the linear).
    pub width: u32,
    /// The dimension of the subspace the features live in: a basis of this rank holds every gradient exactly.
    pub feature_dim: u32,
    /// The rank of the basis the weight gradient is formed in; `None`: the dense gradient.
    pub projection_rank: Option<u32>,
    pub block: u32,
    /// Draws the frozen embedding.
    pub embedding_seed: u64,
}

impl ModelConfig for PolicyConfig {
    fn param_list(&self) -> Vec<(String, usize)> {
        vec![(WEIGHT.to_string(), (self.vocab * self.width) as usize)]
    }
    fn to_json(&self) -> serde_json::Value {
        serde_json::json!({"vocab": self.vocab, "width": self.width, "feature_dim": self.feature_dim, "projection_rank": self.projection_rank, "block": self.block, "embedding_seed": self.embedding_seed})
    }
    fn from_json(v: &serde_json::Value) -> Self {
        let n = |k: &str| v[k].as_u64().unwrap_or_else(|| panic!("no {k} in the policy config"));
        PolicyConfig { vocab: n("vocab") as u32, width: n("width") as u32, feature_dim: n("feature_dim") as u32, projection_rank: v["projection_rank"].as_u64().map(|r| r as u32), block: n("block") as u32, embedding_seed: n("embedding_seed") }
    }
    fn vocab(&self) -> u32 {
        self.vocab
    }
    fn block_size(&self) -> u32 {
        self.block
    }
    fn finalize_for_dataset(self, vocab: u32, block_size: u32) -> Self {
        PolicyConfig { vocab, block: block_size, ..self }
    }
}

/// The frozen embedding `[vocab, width]`: every row a combination of `feature_dim` directions.
fn embedding(cfg: &PolicyConfig) -> Vec<f32> {
    let (v, k, d) = (cfg.vocab as usize, cfg.width as usize, cfg.feature_dim as usize);
    let mut rng = Lcg::new(cfg.embedding_seed);
    let directions = rng.vec_scaled(d * k, 1.0);
    let mut table = vec![0f32; v * k];
    for token in 0..v {
        for (j, coefficient) in rng.vec_scaled(d, 1.0).into_iter().enumerate() {
            for i in 0..k {
                table[token * k + i] += coefficient * directions[j * k + i];
            }
        }
    }
    table
}

fn resident_config(tile_elems: usize) -> ResidentFtConfig {
    ResidentFtConfig {
        shard: None,
        value: ResidentValue::F32,
        master: MasterPolicy::None,
        state: StateFormat::F32,
        rule: Rule::AdamW { adam: Adam { beta1: 0.9, beta2: 0.999, eps: 1e-8 }, wd: 0.0 },
        grad: GradDtype::F32,
        stochastic_state: false,
        seed: None,
        tile_elems,
        state_dir: None,
        defer_publication: false,
        window: None,
        clip_pass: ClipPass::TwoPass,
    }
}

pub struct ResidentPolicy {
    cfg: PolicyConfig,
    gpu: gpu_core::Gpu,
    ops: Ops,
    ft: RefCell<ResidentFullFt>,
    embedding: Vec<f32>,
    scale: Cell<f32>,
    weighted: Cell<bool>,
    batch: RefCell<Option<(Vec<u32>, Vec<u32>)>>,
    weights: RefCell<Option<Vec<f32>>>,
    denominator: Cell<Option<f32>>,
    /// The softmax of every position of the last forward, `[positions, vocab]`.
    probabilities: RefCell<Vec<f32>>,
    logprobs: RefCell<Vec<f32>>,
}

impl ResidentPolicy {
    /// The basis tensor `w`'s gradient is formed in; `None` for the dense build.
    pub fn basis(&self) -> Option<Basis> {
        self.ft.borrow().basis(0).cloned()
    }

    fn features(&self, tokens: &[u32]) -> Vec<f32> {
        let k = self.cfg.width as usize;
        tokens.iter().flat_map(|&t| self.embedding[t as usize * k..(t as usize + 1) * k].iter().copied()).collect()
    }

    /// `scale * W E[token]` for every token.
    fn logits(&self, tokens: &[u32]) -> Vec<f32> {
        let (v, k) = (self.cfg.vocab as usize, self.cfg.width as usize);
        let w = self.ft.borrow_mut().read_master(&self.ops, 0).expect("the master weights");
        let x = self.features(tokens);
        let scale = self.scale.get();
        (0..tokens.len() * v).map(|p| scale * (0..k).map(|i| w[(p % v) * k + i] * x[(p / v) * k + i]).sum::<f32>()).collect()
    }
}

impl Model for ResidentPolicy {
    type Config = PolicyConfig;

    fn new(cfg: PolicyConfig, _b: u32, _t: u32, init: &HashMap<String, Vec<f32>>) -> Self {
        let gpu = gpu_core::testgpu::dev(training_kernel_list());
        let mut ops = Ops::new(gpu.share()).expect("Ops::new");
        ops.set_gemm_precision(GemmPrecision::Fp32Reference);
        let (v, k) = (cfg.vocab as usize, cfg.width as usize);
        let spec = ResidentSpec::linear(WEIGHT, cfg.vocab, cfg.width, 0);
        let spec = match cfg.projection_rank {
            Some(rank) => spec.projected(rank),
            None => spec,
        };
        let budget = ResidentBudget { capacity: Capacity { device_bytes: 1 << 30, host_bytes: 1 << 30 }, others: &[], authorized: Authorized::none() };
        // 100 elements a tile: tiles straddle rows, so the update is exercised across row boundaries.
        let mut ft = ResidentFullFt::new(&ops, resident_config(100), vec![spec], init, &budget).unwrap_or_else(|e| panic!("resident policy: {e}"));
        let embedding = embedding(&cfg);
        if let Some(rank) = cfg.projection_rank {
            // The activations the linear reads are the embedding's rows: the basis is fitted to them (with a little noise
            // where they live in fewer dimensions than the sketch has columns), the way a family fits it to its own.
            let mut rng = Lcg::new(cfg.embedding_seed ^ 0x9e37_79b9);
            let samples = 4 * v.max(2 * rank as usize);
            let rows: Vec<f32> = (0..samples).flat_map(|s| embedding[(s % v) * k..(s % v + 1) * k].iter().map(|&x| x + CALIBRATION_NOISE * rng.signed()).collect::<Vec<_>>()).collect();
            let fit = BasisFit { rank: rank as usize, oversample: (k - rank as usize).min(4), seed: cfg.embedding_seed };
            ft.set_basis(0, &Basis::fit(&rows, samples, k, &fit).unwrap_or_else(|e| panic!("resident policy: {e:?}"))).unwrap_or_else(|e| panic!("resident policy: {e}"));
        }
        ResidentPolicy {
            cfg,
            gpu,
            ops,
            ft: RefCell::new(ft),
            embedding,
            scale: Cell::new(1.0),
            weighted: Cell::new(false),
            batch: RefCell::new(None),
            weights: RefCell::new(None),
            denominator: Cell::new(None),
            probabilities: RefCell::new(Vec::new()),
            logprobs: RefCell::new(Vec::new()),
        }
    }

    fn init_weights(cfg: &PolicyConfig, seed: u64) -> HashMap<String, Vec<f32>> {
        HashMap::from([(WEIGHT.to_string(), Lcg::new(seed).vec_scaled((cfg.vocab * cfg.width) as usize, 0.05))])
    }

    fn config(&self) -> &PolicyConfig {
        &self.cfg
    }

    fn token_objectives(&self) -> Option<&dyn TokenObjectives> {
        Some(self)
    }

    fn token_objectives_mut(&mut self) -> Option<&mut dyn TokenObjectives> {
        Some(self)
    }

    fn set_batch(&self, batch: Batch) {
        let (tokens, targets, weights) = match batch {
            Batch::Lm { tokens, targets } => (tokens, targets, None),
            Batch::LmWeighted { tokens, targets, weights } => (tokens, targets, Some(weights.to_vec())),
            _ => panic!("the resident policy reads language-model batches"),
        };
        *self.batch.borrow_mut() = Some((tokens.to_vec(), targets.to_vec()));
        *self.weights.borrow_mut() = weights;
        self.denominator.set(None);
    }

    fn forward(&self) -> f32 {
        let (tokens, targets) = self.batch.borrow().clone().expect("a batch is set");
        let v = self.cfg.vocab as usize;
        let logits = self.logits(&tokens);
        let weights = self.weights.borrow();
        let supervised = targets.iter().filter(|&&t| t != IGNORE).count();
        let denominator = self.denominator.get().unwrap_or(supervised.max(1) as f32);
        let (mut probabilities, mut logprobs, mut loss) = (Vec::with_capacity(logits.len()), vec![0.0; tokens.len()], 0.0f64);
        for (i, row) in logits.chunks(v).enumerate() {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = row.iter().map(|z| (z - max).exp()).sum();
            probabilities.extend(row.iter().map(|z| (z - max).exp() / sum));
            if targets[i] != IGNORE {
                logprobs[i] = row[targets[i] as usize] - max - sum.ln();
                loss -= f64::from(weights.as_ref().map_or(1.0, |w| w[i]) * logprobs[i]);
            }
        }
        *self.probabilities.borrow_mut() = probabilities;
        *self.logprobs.borrow_mut() = logprobs;
        (loss / f64::from(denominator)) as f32
    }

    fn backward(&self) {
        let (tokens, targets) = self.batch.borrow().clone().expect("a batch is set");
        let (v, k) = (self.cfg.vocab as usize, self.cfg.width as usize);
        let supervised = targets.iter().filter(|&&t| t != IGNORE).count();
        let denominator = self.denominator.get().unwrap_or(supervised.max(1) as f32);
        let (weights, probabilities, scale) = (self.weights.borrow(), self.probabilities.borrow(), self.scale.get());
        let mut dz = vec![0f32; tokens.len() * v];
        for (i, &target) in targets.iter().enumerate().filter(|(_, &t)| t != IGNORE) {
            let w = weights.as_ref().map_or(1.0, |w| w[i]);
            for j in 0..v {
                dz[i * v + j] = scale * w * (probabilities[i * v + j] - f32::from(u8::from(j == target as usize))) / denominator;
            }
        }
        let (x, dy) = (self.gpu.storage((tokens.len() * k) as u64), self.gpu.storage((tokens.len() * v) as u64));
        self.gpu.write_f32(&x, &self.features(&tokens));
        self.gpu.write_f32(&dy, &dz);
        let mut steps = Vec::new();
        self.ft.borrow().weight_grad(&self.ops, &mut steps, 0, &x, &dy, tokens.len() as u32);
        self.gpu.submit(&[], &steps);
    }

    fn zero_grads(&self) {
        self.ft.borrow().zero_grads(&self.ops);
    }

    fn adamw_step(&self, t: u32, lr: f32, wd: f32, adam: Adam, clip: Option<f32>, extra_scale: f32) {
        let mut ft = self.ft.borrow_mut();
        debug_assert_eq!(ft.step_count() + 1, t, "the resident state and the run agree on the step index");
        ft.set_rule(Rule::AdamW { adam, wd });
        ft.step(&self.ops, lr, clip, extra_scale).unwrap_or_else(|e| panic!("resident policy: the update: {e}"));
    }

    fn poll_wait(&self) {
        self.gpu.poll_wait();
    }

    /// All state is off the device, in the resident full fine-tune: nothing is the device optimizer's.
    fn optimized_params(&self) -> Option<Vec<String>> {
        Some(Vec::new())
    }

    fn off_device_state(&self) -> Option<&dyn model::OffDeviceState> {
        Some(self)
    }

    fn param_names(&self) -> Vec<String> {
        vec![WEIGHT.to_string()]
    }

    fn read_weight(&self, name: &str) -> Vec<f32> {
        assert_eq!(name, WEIGHT, "the resident policy trains one tensor");
        self.ft.borrow_mut().read_master(&self.ops, 0).expect("the master weights")
    }

    fn write_weight(&self, name: &str, data: &[f32]) {
        assert_eq!(name, WEIGHT, "the resident policy trains one tensor");
        self.ft.borrow_mut().write_master(&self.ops, 0, data).expect("the master weights");
    }

    /// The gradient the backward left: the dense `[vocab, width]`, or `S` `[vocab, rank]` for a projected tensor.
    fn read_grad(&self, name: &str) -> Vec<f32> {
        assert_eq!(name, WEIGHT, "the resident policy trains one tensor");
        self.gpu.flush();
        self.ft.borrow().read_grad(&self.gpu, 0)
    }

    fn logits_all(&self, tokens: &[u32]) -> Option<Vec<f32>> {
        Some(self.logits(tokens))
    }

    fn save(&self, path: &str) {
        let w = self.read_weight(WEIGHT);
        checkpoint::st::save_safetensors(path, &[(WEIGHT.to_string(), vec![w.len() as u64], w)], &self.cfg.to_json(), None).expect("saving the resident policy");
    }

    fn config_json(&self) -> serde_json::Value {
        self.cfg.to_json()
    }
}

impl model::OffDeviceState for ResidentPolicy {
    fn commit(&self, dir: &std::path::Path, step: u32) -> std::io::Result<()> {
        let ckpt = optim::checkpoint::CheckpointDir::new(dir)?;
        self.gpu.flush();
        let mut ft = self.ft.borrow_mut();
        let run = ft.run_state(0, Vec::new());
        if run.step != step {
            return Err(std::io::Error::other(format!("the run has absorbed {step} updates, the resident state {}", run.step)));
        }
        ft.commit(&self.ops, &ckpt, &run).map(drop)
    }

    fn restore(&self, dir: &std::path::Path, step: u32) -> std::io::Result<()> {
        let ckpt = optim::checkpoint::CheckpointDir::new(dir)?;
        self.gpu.flush();
        match self.ft.borrow_mut().restore_at(&self.ops, &ckpt, step)? {
            Some(_) => Ok(()),
            None => Err(std::io::Error::other(format!("{}: no training state was committed at update {step}", dir.display()))),
        }
    }
}

impl TokenObjectives for ResidentPolicy {
    fn enable_weighted_loss(&mut self) {
        self.weighted.set(true);
    }

    fn batch_token_logprobs(&self) -> Vec<f32> {
        self.logprobs.borrow().clone()
    }

    fn set_loss_weights(&self, weights: &[f32]) {
        assert!(self.weighted.get(), "weighted loss was not enabled");
        *self.weights.borrow_mut() = Some(weights.to_vec());
    }

    fn set_loss_denominator(&self, tokens: f32) {
        self.denominator.set(Some(tokens));
    }

    fn set_logit_scale(&mut self, scale: f32) {
        self.scale.set(scale);
    }
}
