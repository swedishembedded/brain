// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training a model on new work without losing what its released
// version already does, for its clients. If your team needs expertise in continual fine-tuning and regression-safe
// model updates then you can procure our services by sending an email to info@swedishembedded.com.

//! `check_champion_kl_*` - the KL-to-champion term ([`model::kl`]) through the shared weighted cross-entropy
//! backward, gradient-checked on the whole objective a step with rehearsal tokens trains: weighted cross-entropy on
//! the ordinary supervised positions plus `beta * (e^u - u - 1)` on the rehearsal positions, `u` the policy's
//! log-probability less the champion's, both over one denominator.
//!
//! The harness drives the model exactly as a trainer does: the forward with [`model::kl::forward_weights`] (the
//! rehearsal positions out of the cross-entropy), then [`model::kl::apply_champion_kl`] (the term's weights set for
//! the backward, its loss returned). `loss()` is that sum, so the central difference measures the real objective and
//! the analytic side is the one backward the trainer runs. The champion's log-probabilities are set from the model's
//! own at the base point, offset both ways (the policy above and below the champion) and once past
//! [`model::kl::MAX_LOG_RATIO`], so every branch of the term is in the check. Every parameter is checked: the term
//! reaches the head and, through it, every layer.

use std::cell::Cell;

use model::{Batch, Model, IGNORE};

use crate::{directional_check, CheckModel, Report};

/// The term's weight in the checked objective.
const BETA: f32 = 0.6;

/// A model with a fixed batch whose positions are ordinary supervised ones (weighted), rehearsal ones (with a
/// champion log-probability) and unsupervised ones.
struct Harness<M: Model> {
    m: M,
    tokens: Vec<u32>,
    targets: Vec<u32>,
    weights: Vec<f32>,
    champion: Vec<f32>,
    forwarded: Cell<bool>,
}

impl<M: Model> Harness<M> {
    /// `rows` rows of `t` positions: the last position of each row unsupervised, the rest alternating between ordinary
    /// (weights 0.5 to 2) and rehearsal positions whose champion sits at the given offsets from the model's own
    /// log-probability at the base point.
    fn new(m: M, rows: usize, t: usize, vocab: u32) -> Harness<M> {
        let n = rows * t;
        let tokens: Vec<u32> = (0..n as u32).map(|i| (i * 5 + 1) % vocab).collect();
        let targets: Vec<u32> = (0..n).map(|i| if i % t == t - 1 { IGNORE } else { (i as u32 * 7 + 3) % vocab }).collect();
        let weights: Vec<f32> = (0..n).map(|i| 0.5 + 0.25 * (i % 7) as f32).collect();
        let harness = Harness { m, tokens, targets, weights, champion: vec![f32::NAN; n], forwarded: Cell::new(false) };
        harness.m.set_batch(Batch::LmWeighted { tokens: &harness.tokens, targets: &harness.targets, weights: &harness.weights });
        let _ = harness.m.forward();
        let own = harness.m.token_objectives().expect("a model with token objectives").batch_token_logprobs();
        // The policy below the champion, above it, far above it (past the exponential's cap), and level with it.
        let offsets = [0.8f32, -0.6, -1.5, 0.3, -(model::kl::MAX_LOG_RATIO + 2.0), 0.0];
        let mut k = 0;
        let champion = (0..n)
            .map(|i| {
                if harness.targets[i] == IGNORE || i % 2 == 0 {
                    return f32::NAN;
                }
                k += 1;
                own[i] - offsets[(k - 1) % offsets.len()]
            })
            .collect();
        Harness { champion, ..harness }
    }

    fn objectives(&self) -> &dyn model::training::TokenObjectives {
        self.m.token_objectives().expect("a model with token objectives")
    }
}

impl<M: Model> CheckModel for Harness<M> {
    fn param_names(&self) -> Vec<String> {
        self.m.param_names()
    }
    fn read_weight(&self, name: &str) -> Vec<f32> {
        self.m.read_weight(name)
    }
    fn write_weight(&self, name: &str, data: &[f32]) {
        self.m.write_weight(name, data);
    }
    fn read_grad(&self, name: &str) -> Vec<f32> {
        self.m.read_grad(name)
    }
    fn loss(&self) -> f32 {
        let forward = model::kl::forward_weights(&self.weights, &self.champion);
        self.m.set_batch(Batch::LmWeighted { tokens: &self.tokens, targets: &self.targets, weights: &forward });
        let supervised = self.targets.iter().filter(|&&t| t != IGNORE).count() as f32;
        self.objectives().set_loss_denominator(supervised);
        let cross_entropy = self.m.forward();
        let term = model::kl::apply_champion_kl(self.objectives(), &self.weights, &self.champion, BETA, supervised);
        self.forwarded.set(true);
        (f64::from(cross_entropy) + term) as f32
    }
    fn zero_grads(&self) {
        self.m.zero_grads();
    }
    fn backward(&self) {
        if !self.forwarded.get() {
            let _ = self.loss();
        }
        self.m.backward();
    }
}

/// The objective's directional check on a tiny random `qwen3::Qwen`.
pub fn check_champion_kl_qwen3(seed: u64) -> Report {
    use qwen3::{Qwen, QwenConfig};
    let cfg = QwenConfig::tiny();
    let vocab = cfg.vocab;
    let mut m = Qwen::new(cfg.clone(), 2, 6, &qwen3::init_weights(&cfg, seed));
    m.enable_weighted_loss();
    directional_check(&Harness::new(m, 2, 6, vocab), 5e-3, 4, seed ^ 0xc4a1)
}

/// The same check on a tiny random `gpt2::Gpt`: the term needs nothing of a model beyond its token objectives.
pub fn check_champion_kl_gpt2(seed: u64) -> Report {
    use gpt2::{Gpt, GptConfig};
    let cfg = GptConfig { vocab: 23, block_size: 12, n_layers: 2, d_model: 16, n_heads: 2, d_ff: 32 };
    let mut m = Gpt::new(cfg.clone(), 2, 6, &gpt2::init_weights(&cfg, seed));
    m.enable_weighted_loss();
    directional_check(&Harness::new(m, 2, 6, cfg.vocab), 5e-3, 4, seed ^ 0xc4a2)
}
