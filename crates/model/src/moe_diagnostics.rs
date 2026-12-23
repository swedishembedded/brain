// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for seeing inside mixture-of-experts
// training (router collapse, idle experts, dropped tokens) for its clients. If
// your team needs expertise in diagnosing and stabilising sparse model
// training then you can procure our services by sending an email to
// info@swedishembedded.com.

//! Mixture-of-experts diagnostics for a training run: per MoE layer, the router's entropy, the expert load
//! histogram, each expert's gradient norm, the experts no token reached and the tokens an expert's capacity
//! dropped.
//!
//! A model offers them through [`MoeProbe`] ([`crate::Model::moe_probe`]): while recording it accumulates, at every
//! training forward, the router logits and the dense `[tokens, experts]` gate the routing kernel wrote (a nonzero
//! gate is a routed token-expert pair, so the load is what the kernel did, not a host re-derivation of its top-k).
//! [`MoeDiagnostics`] wraps any objective: it switches recording on in [`Objective::prepare`], and after each step's
//! micro-steps (gradients accumulated, before the update) folds the recorded routing and the experts' gradients into
//! a [`StepDiagnostics`], reported through [`Objective::metrics`] as scalars and through [`MoeDiagnostics::last`] in
//! full.

use data::rng::Rng;

use crate::objective::Objective;
use crate::Model;

/// What one training forward routed in one MoE layer.
#[derive(Clone, Debug, PartialEq)]
pub struct RoutedBatch {
    pub layer: usize,
    pub experts: usize,
    /// `[tokens, experts]` router logits, row major.
    pub logits: Vec<f32>,
    /// `[tokens, experts]` combine weights the routing wrote: nonzero exactly where a token was routed.
    pub gate: Vec<f32>,
}

/// A model whose MoE routing can be observed during training.
pub trait MoeProbe {
    /// Start (or stop) recording every training forward's routing; stopping discards what was recorded.
    fn record_routing(&self, on: bool);
    /// Everything recorded since the last call, in forward order.
    fn take_routing(&self) -> Vec<RoutedBatch>;
    /// The tensors of expert `expert` of MoE layer `layer`, whose gradients make its gradient norm.
    fn expert_tensors(&self, layer: usize, expert: usize) -> Vec<String>;
    /// The MoE layers and their expert counts, in layer order.
    fn moe_layers(&self) -> Vec<(usize, usize)>;
    /// The most tokens one expert takes per forward, `None` when routing drops nothing (no capacity limit).
    fn expert_capacity(&self) -> Option<usize>;
}

/// One MoE layer over one optimizer step's micro-steps.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerDiagnostics {
    pub layer: usize,
    /// Tokens routed (summed over the step's forwards).
    pub tokens: u64,
    /// Mean over tokens of the entropy of the router's softmax, in nats; `ln(experts)` is uniform routing.
    pub router_entropy: f64,
    /// Token-expert assignments per expert.
    pub load: Vec<u64>,
    /// The experts no token reached.
    pub inactive: Vec<usize>,
    /// Each expert's gradient L2 norm over its tensors, after the step's micro-steps.
    pub grad_norm: Vec<f64>,
    /// Assignments past an expert's capacity in some forward (0 when the routing has no capacity limit).
    pub dropped_tokens: u64,
}

/// Every MoE layer of one optimizer step.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StepDiagnostics {
    pub layers: Vec<LayerDiagnostics>,
}

/// The entropy (nats) of the softmax of `logits`, computed in f64 with the maximum subtracted.
pub fn softmax_entropy(logits: &[f32]) -> f64 {
    let max = logits.iter().fold(f64::NEG_INFINITY, |m, &x| m.max(x as f64));
    let z: f64 = logits.iter().map(|&x| (x as f64 - max).exp()).sum();
    // H = log Z - sum p (x - max), with p = exp(x - max) / Z.
    z.ln() - logits.iter().map(|&x| (x as f64 - max) * (x as f64 - max).exp() / z).sum::<f64>()
}

/// Fold the forwards `batches` of one layer (all with `experts` experts) and its experts' gradient norms into its
/// diagnostics; `capacity` is the most tokens one expert takes per forward.
pub fn layer_diagnostics(layer: usize, experts: usize, batches: &[&RoutedBatch], grad_norm: Vec<f64>, capacity: Option<usize>) -> Result<LayerDiagnostics, String> {
    let (mut tokens, mut entropy, mut load, mut dropped) = (0u64, 0f64, vec![0u64; experts], 0u64);
    for b in batches {
        if b.experts != experts || b.logits.len() != b.gate.len() || b.logits.len() % experts != 0 {
            return Err(format!("moe diagnostics: layer {layer}: a routed batch of {} logits and {} gates is not [tokens, {experts}]", b.logits.len(), b.gate.len()));
        }
        let mut forward_load = vec![0u64; experts];
        for (row, gate) in b.logits.chunks(experts).zip(b.gate.chunks(experts)) {
            entropy += softmax_entropy(row);
            tokens += 1;
            for (e, _) in gate.iter().enumerate().filter(|(_, g)| **g != 0.0) {
                forward_load[e] += 1;
            }
        }
        for (e, n) in forward_load.into_iter().enumerate() {
            load[e] += n;
            if let Some(c) = capacity {
                dropped += n.saturating_sub(c as u64);
            }
        }
    }
    if grad_norm.len() != experts {
        return Err(format!("moe diagnostics: layer {layer}: {} gradient norms for {experts} experts", grad_norm.len()));
    }
    let inactive = (0..experts).filter(|&e| load[e] == 0).collect();
    Ok(LayerDiagnostics { layer, tokens, router_entropy: if tokens == 0 { 0.0 } else { entropy / tokens as f64 }, load, inactive, grad_norm, dropped_tokens: dropped })
}

/// An objective with the MoE diagnostics of every step. See the module doc.
pub struct MoeDiagnostics<O> {
    inner: O,
    last: Option<StepDiagnostics>,
}

impl<O> MoeDiagnostics<O> {
    pub fn new(inner: O) -> MoeDiagnostics<O> {
        MoeDiagnostics { inner, last: None }
    }

    /// The diagnostics of the last step taken.
    pub fn last(&self) -> Option<&StepDiagnostics> {
        self.last.as_ref()
    }

    pub fn into_inner(self) -> O {
        self.inner
    }

    fn collect<M: Model>(model: &M) -> Result<StepDiagnostics, String> {
        let probe = model.moe_probe().ok_or("moe diagnostics: the model has no MoE probe")?;
        let routed = probe.take_routing();
        let capacity = probe.expert_capacity();
        let mut layers = Vec::new();
        for (layer, experts) in probe.moe_layers() {
            let batches: Vec<&RoutedBatch> = routed.iter().filter(|b| b.layer == layer).collect();
            let norms = (0..experts)
                .map(|e| probe.expert_tensors(layer, e).iter().map(|t| model.read_grad(t).iter().map(|&g| g as f64 * g as f64).sum::<f64>()).sum::<f64>().sqrt())
                .collect();
            layers.push(layer_diagnostics(layer, experts, &batches, norms, capacity)?);
        }
        Ok(StepDiagnostics { layers })
    }
}

impl<M: Model, O: Objective<M>> Objective<M> for MoeDiagnostics<O> {
    fn regime(&self) -> &'static str {
        self.inner.regime()
    }

    fn prepare(&mut self, model: &mut M) -> Result<(), crate::training::Unsupported> {
        self.inner.prepare(model)?;
        let probe = model.moe_probe().ok_or_else(|| crate::training::Unsupported::of::<M>(crate::training::Capability::MoeDiagnostics))?;
        probe.record_routing(true);
        Ok(())
    }

    fn micro_step(&mut self, model: &M, rng: &mut Rng) -> f32 {
        self.inner.micro_step(model, rng)
    }

    /// The inner micro-steps, then the step's diagnostics from what they routed and the gradients they accumulated.
    fn micro_steps(&mut self, model: &M, rng: &mut Rng, k: u32) -> f32 {
        let loss = self.inner.micro_steps(model, rng, k);
        self.last = Some(Self::collect(model).unwrap_or_else(|e| panic!("{e}")));
        loss
    }

    fn metrics(&self) -> Vec<(&'static str, f32)> {
        let mut out = self.inner.metrics();
        let Some(d) = &self.last else { return out };
        let layers = d.layers.len().max(1) as f64;
        let norms = || d.layers.iter().flat_map(|l| l.grad_norm.iter().copied());
        out.extend([
            ("moe_router_entropy", (d.layers.iter().map(|l| l.router_entropy).sum::<f64>() / layers) as f32),
            ("moe_inactive_experts", d.layers.iter().map(|l| l.inactive.len()).sum::<usize>() as f32),
            ("moe_dropped_tokens", d.layers.iter().map(|l| l.dropped_tokens).sum::<u64>() as f32),
            ("moe_load_max_share", d.layers.iter().map(|l| *l.load.iter().max().unwrap_or(&0) as f64 / l.load.iter().sum::<u64>().max(1) as f64).fold(0.0, f64::max) as f32),
            ("moe_expert_grad_norm_min", norms().fold(f64::INFINITY, f64::min) as f32),
            ("moe_expert_grad_norm_max", norms().fold(0.0, f64::max) as f32),
        ]);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_entropy_of_known_routers() {
        assert!((softmax_entropy(&[0.0; 8]) - 8f64.ln()).abs() < 1e-12, "uniform: ln E");
        assert!(softmax_entropy(&[0.0, 0.0, 200.0, 0.0]).abs() < 1e-12, "one-hot: 0");
        // Two equal logits far above the rest: ln 2.
        assert!((softmax_entropy(&[50.0, 50.0, -50.0]) - 2f64.ln()).abs() < 1e-12);
    }

    /// Load counts nonzero gates, inactive experts are the unloaded ones, and with a capacity of one token per expert
    /// per forward every further assignment is dropped.
    #[test]
    fn load_inactive_and_dropped_tokens() {
        let b = RoutedBatch { layer: 2, experts: 3, logits: vec![0.0; 9], gate: vec![0.5, 0.5, 0.0, 0.7, 0.3, 0.0, 1.0, 0.0, 0.0] };
        let d = layer_diagnostics(2, 3, &[&b, &b], vec![1.0, 2.0, 0.0], Some(1)).unwrap();
        assert_eq!((d.tokens, d.load.clone(), d.inactive.clone()), (6, vec![6, 4, 0], vec![2]));
        assert_eq!(d.dropped_tokens, 2 * ((3 - 1) + (2 - 1)));
        assert!((d.router_entropy - 3f64.ln()).abs() < 1e-12);
        assert_eq!(layer_diagnostics(2, 3, &[&b], vec![0.0; 3], None).unwrap().dropped_tokens, 0);
        assert!(layer_diagnostics(2, 4, &[&b], vec![0.0; 4], None).is_err(), "a batch of another width is refused");
    }
}
