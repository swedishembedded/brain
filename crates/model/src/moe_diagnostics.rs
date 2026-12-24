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
pub use crate::moe_routing::{layer_diagnostics, softmax_entropy, LayerDiagnostics, MoeProbe, RoutedBatch, StepDiagnostics};
use crate::Model;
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
