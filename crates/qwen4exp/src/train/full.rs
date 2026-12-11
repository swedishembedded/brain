// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for full-parameter fine-tuning of new architectures for its clients. If
// your team needs expertise in optimizer state and training numerics then you can procure our services by sending an
// email to info@swedishembedded.com.

//! Full fine-tuning of the Qwen4 text decoder: every tensor [`super::full_trainable`] names, stepped by the shared
//! host AdamW (`adamw::NamedMoments`, `torch.optim.AdamW` element for element), the gradient optionally clipped by its
//! global norm (`adamw::grad_multiplier`). The PLE tables and the indexer stay frozen; the result is a parameter set in
//! the stored convention, served as it is ([`super::ServedWeights`]).

use std::collections::BTreeSet;

use adamw::{grad_multiplier, Adam, NamedMoments};
use model::saved::SavedPolicy;

use super::net::{Example, Net};
use super::params::{full_trainable, FullTargets, Params};
use crate::config::{Qwen4Config, TextConfig};
use crate::weights::Weights;

/// A full fine-tune's hyper-parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FullConfig {
    pub lr: f32,
    pub weight_decay: f32,
    /// The global gradient-norm clip, `None` for none.
    pub clip: Option<f32>,
    pub adam: Adam,
    pub targets: FullTargets,
    pub saved: SavedPolicy,
}

impl FullConfig {
    pub fn new(lr: f32) -> FullConfig {
        FullConfig { lr, weight_decay: 0.0, clip: None, adam: Adam::default(), targets: FullTargets::default(), saved: SavedPolicy::Keep }
    }
}

/// A full fine-tune in progress: the parameters it trains, their moments and the step count.
pub struct FullTrainer<'a> {
    text: &'a TextConfig,
    table: &'a dyn Weights,
    pub params: Params<f32>,
    trainable: BTreeSet<String>,
    moments: NamedMoments,
    t: u32,
    cfg: FullConfig,
}

impl<'a> FullTrainer<'a> {
    pub fn new(model: &'a Qwen4Config, params: Params<f32>, table: &'a dyn Weights, cfg: FullConfig) -> Result<FullTrainer<'a>, String> {
        let trainable = full_trainable(model, cfg.targets)?;
        if let Some(missing) = trainable.iter().find(|n| !params.contains(n)) {
            return Err(format!("qwen4exp full fine-tune: the parameters lack {missing}"));
        }
        Ok(FullTrainer { text: &model.text, table, params, trainable, moments: NamedMoments::new(cfg.adam), t: 0, cfg })
    }

    /// The tensors the run trains.
    pub fn trainable(&self) -> &BTreeSet<String> {
        &self.trainable
    }

    /// One AdamW step on `batch`; returns the loss before the step.
    pub fn step(&mut self, batch: &[Example]) -> Result<f64, String> {
        let r = Net::new(self.text, &self.params, None, self.table).step(batch, &self.trainable, None, self.cfg.saved)?;
        let sum_sq: f64 = r.grads.iter().map(|(_, g)| g.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>()).sum();
        if !sum_sq.is_finite() {
            return Err(format!("qwen4exp full fine-tune: a non-finite gradient at step {}", self.t + 1));
        }
        let scale = grad_multiplier(sum_sq, self.cfg.clip, 1.0);
        self.t += 1;
        for (name, g) in r.grads.iter() {
            let w = self.params.get_mut(name)?;
            self.moments.step(self.t, self.cfg.lr, self.cfg.weight_decay, scale, name, w, g)?;
        }
        Ok(r.loss)
    }

    /// The batch's loss under the current parameters.
    pub fn loss(&self, batch: &[Example]) -> Result<f64, String> {
        Net::new(self.text, &self.params, None, self.table).loss(batch, None)
    }
}
