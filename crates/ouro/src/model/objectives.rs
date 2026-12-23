// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pretraining looped language models with auxiliary objectives for its
// clients. If your team needs expertise in adaptive-depth decoders and their training objectives then you can procure
// our services by sending an email to info@swedishembedded.com.

//! Ouro's seams for the composable auxiliary objectives of `model::objectives`, as the owner decided (2026-12-23,
//! recorded in the pretraining ledger, overridable): a head term (`z_loss`, `label_smoothing`, `multi_token`) is
//! taken over the same exit-weighted mixture Ouro's own loss is, the expectation over each position's exit
//! distribution of the term on each pass's logits, so its gradient reaches every pass's hidden state weighted by that
//! pass's exit probability and reaches the exit gates through the per-pass cost; a residual term (`intermediate_head`)
//! reads the final pass. Teacher terms (`distill`, `hidden_align`) are not offered yet: they need a teacher build of
//! the looped model.
//!
//! The terms' gradients enter the one backward: each pass's hidden-state gradient and the LM head's are added on the
//! device after the head phase, the final pass's residual gradients where that pass's layers produce them, and the
//! per-pass costs join each pass's cross-entropy in the host gate gradient.

use std::cell::RefCell;

use model::objectives::{ModelShape, ObjectiveSpec, ObjectiveSupport, ObjectiveTerms, TermInputs, TermReport, TermScope};

use super::*;

/// A run's auxiliary terms on an Ouro training build ([`Ouro::set_objectives_with`]).
pub(super) struct ObjectiveRun {
    pub(super) terms: ObjectiveTerms,
    /// Per pass, the gradient of its final-normed hidden state the head terms add (`[n, d]`).
    pub(super) d_hidden: Vec<DeviceBuffer>,
    /// The LM head's gradient the terms add (`[v, d]`).
    pub(super) d_head: DeviceBuffer,
    /// The final pass's residual-stream gradients by layer (`[n, d]` each).
    pub(super) d_residual: Vec<(usize, DeviceBuffer)>,
    targets: Vec<u32>,
    last_loss: f64,
}

impl Ouro {
    /// Head terms on a training build that keeps every layer on the device and holds an untied head; residual terms
    /// where the boundary residuals are f32; no teacher.
    pub(super) fn objective_support_of(&self) -> ObjectiveSupport {
        let trains = self.train && self.streamed.is_none();
        ObjectiveSupport { head_terms: trains && !self.cfg.tie_embeddings, residual_terms: trains && !self.cfg.tie_embeddings && self.res.format() == SavedFormat::F32, teacher: false }
    }

    /// Train `spec`'s terms beside the exit-weighted next-token loss. Checks the spec against this build and records
    /// the backward again with the gradient seams.
    pub fn set_objectives_with(&mut self, spec: &ObjectiveSpec) -> Result<(), String> {
        let shape = ModelShape { n_layers: self.cfg.n_layers, d_model: self.cfg.d_model, vocab: self.cfg.vocab, block: self.t };
        spec.check("ouro", shape, self.objective_support_of(), None)?;
        let (n, d, v) = (u64::from(self.rows()), u64::from(self.cfg.d_model), u64::from(self.cfg.vocab));
        let passes = self.passes() as usize;
        let d_hidden = (0..passes).map(|_| self.gpu.storage(n * d)).collect();
        let d_residual = spec.residual_layers().into_iter().map(|l| (l, self.gpu.storage(n * d))).collect();
        let terms = ObjectiveTerms::new(spec, shape, None, f64::from(self.cfg.norm_eps), 0x0b1e_c71e);
        self.objectives = Some(RefCell::new(ObjectiveRun { terms, d_hidden, d_head: self.gpu.storage(v * d), d_residual, targets: Vec::new(), last_loss: 0.0 }));
        self.bwd_steps = self.training_backward_steps();
        Ok(())
    }

    /// Keep the batch's labels for the terms.
    pub(super) fn objective_batch(&self, targets: &[u32]) {
        if let Some(run) = &self.objectives {
            run.borrow_mut().targets = targets.to_vec();
        }
    }

    /// After the forward: each pass's head terms weighted by that pass's exit probabilities and the final pass's
    /// residual terms, their gradients written where the backward adds them (zeros where none), and each pass's cost
    /// per row (the terms' losses before the exit weight, scaled to the cross-entropy's denominator) added to
    /// `pass_costs` for the gate gradient. Returns the terms' weighted loss.
    pub(super) fn objective_forward(&self, probs: &[Vec<f32>], pass_costs: &mut [Vec<f32>]) -> f64 {
        let Some(run) = &self.objectives else { return 0.0 };
        let mut run = run.borrow_mut();
        let (n, d, v) = (self.rows() as usize, self.cfg.d_model as usize, self.cfg.vocab as usize);
        let passes = self.passes() as usize;
        let widen = |x: Vec<f32>| x.into_iter().map(f64::from).collect::<Vec<f64>>();
        let narrow = |x: &[f64]| x.iter().map(|&g| g as f32).collect::<Vec<f32>>();
        run.terms.clear_pending();
        let mut loss = 0.0;
        let mut d_head = vec![0.0f64; v * d];
        let (want_head, layers, _, _) = run.terms.needs();
        let targets = std::mem::take(&mut run.targets);
        let head = if want_head { widen(model::Model::read_weight(self, "lm_head.weight")) } else { Vec::new() };
        let count = f64::from(self.count.get());
        for p in 0..passes {
            let hidden = widen(self.read_hidden(p));
            let weight: Vec<f64> = probs[p].iter().map(|&x| f64::from(x)).collect();
            let inputs = TermInputs { rows: self.b as usize, t: self.t as usize, targets: &targets, final_hidden: &hidden, head: &head, residuals: &[], teacher: None };
            let grads = run.terms.forward_part(&inputs, TermScope::Head, Some(&weight));
            loss += grads.loss;
            self.gpu.write_f32(&run.d_hidden[p], &grads.final_hidden.as_deref().map_or_else(|| vec![0.0; n * d], narrow));
            if let Some(g) = &grads.head {
                d_head.iter_mut().zip(g).for_each(|(a, b)| *a += b);
            }
            // The gate gradient divides each pass's cost by the cross-entropy's supervised count.
            for (c, extra) in pass_costs[p].iter_mut().zip(&grads.position_cost) {
                *c += (extra * count) as f32;
            }
        }
        let last = passes - 1;
        let residuals: Vec<(usize, Vec<f64>)> = layers.iter().map(|&l| (l, widen(self.read_res(last, l)))).collect();
        let hidden = widen(self.read_hidden(last));
        let inputs = TermInputs { rows: self.b as usize, t: self.t as usize, targets: &targets, final_hidden: &hidden, head: &head, residuals: &residuals, teacher: None };
        let grads = run.terms.forward_part(&inputs, TermScope::Residual, None);
        loss += grads.loss;
        if let Some(g) = &grads.head {
            d_head.iter_mut().zip(g).for_each(|(a, b)| *a += b);
        }
        for (layer, buf) in &run.d_residual {
            let g = grads.residuals.iter().find(|(l, _)| l == layer).map_or_else(|| vec![0.0; n * d], |(_, g)| narrow(g));
            self.gpu.write_f32(buf, &g);
        }
        self.gpu.write_f32(&run.d_head, &narrow(&d_head));
        run.targets = targets;
        run.last_loss = loss;
        loss
    }

    /// The steps adding pass `p`'s hidden-state gradient from the terms into the head phase's `dhs[p]`.
    pub(super) fn objective_hidden_steps(&self, steps: &mut Vec<Step>, p: usize, dhs: &DeviceBuffer) {
        if let Some(run) = &self.objectives {
            let n = self.rows() * self.cfg.d_model;
            steps.push(self.gpu.step(AXPY, &[dhs, &run.borrow().d_hidden[p]], &[n, gpu_core::f(1.0)], n));
        }
    }

    /// The step adding the terms' LM-head gradient into the head's.
    pub(super) fn objective_head_steps(&self, steps: &mut Vec<Step>) {
        if let Some(run) = &self.objectives {
            let n = self.cfg.vocab * self.cfg.d_model;
            steps.push(self.gpu.step(AXPY, &[self.ps.g("lm_head.weight"), &run.borrow().d_head], &[n, gpu_core::f(1.0)], n));
        }
    }

    /// The step adding the terms' gradient of the final pass's residual entering `layer` into `dres` (that boundary's
    /// gradient, just produced).
    pub(super) fn objective_residual_steps(&self, steps: &mut Vec<Step>, layer: usize, dres: &DeviceBuffer) {
        if let Some(run) = &self.objectives {
            let run = run.borrow();
            if let Some((_, buf)) = run.d_residual.iter().find(|(l, _)| *l == layer) {
                let n = self.rows() * self.cfg.d_model;
                steps.push(self.gpu.step(AXPY, &[dres, buf], &[n, gpu_core::f(1.0)], n));
            }
        }
    }

    /// The weighted sum of the active terms' losses at the latest forward (for a gradient check of the whole
    /// objective; [`model::Model::forward`] returns the next-token loss alone).
    pub fn objective_loss(&self) -> f64 {
        self.objectives.as_ref().map_or(0.0, |run| run.borrow().last_loss)
    }

    /// Run `f` on the terms (a gradient check reads and writes the auxiliary heads through it).
    pub fn with_objective_terms<R>(&self, f: impl FnOnce(&mut ObjectiveTerms) -> R) -> Option<R> {
        self.objectives.as_ref().map(|run| f(&mut run.borrow_mut().terms))
    }

    pub(super) fn objective_reports_of(&self) -> Vec<TermReport> {
        self.objectives.as_ref().map(|run| run.borrow().terms.reports()).unwrap_or_default()
    }
}
