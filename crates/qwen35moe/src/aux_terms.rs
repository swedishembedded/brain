// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for steering what the layers of a mixture-of-experts language model learn
// during pretraining for its clients. If your team needs expertise in auxiliary objectives and layer-wise supervision
// of sparse expert decoders then you can procure our services by sending an email to info@swedishembedded.com.

//! qwen35moe's seams for the composable auxiliary objectives of `model::objectives` (PT-B14), opened for the
//! residual terms: LLAL (layer-wise auxiliary losses on an MoE layer, PT-B19) is the `intermediate_head` term, a
//! temporary intermediate LM head on the residual stream entering a layer, scheduled and removed by its interval.
//!
//! After the forward the terms read the residual stream at the layers they name and the LM head; their gradient of
//! each residual point is added to the backward's stream gradient at that boundary, where the reverse sweep reaches
//! it (so it flows through every router and expert below the layer), and their LM-head gradient is added after the
//! backward. Head terms (`z_loss`, `label_smoothing`, `multi_token`) and teacher terms are not offered: the chunked
//! head keeps no final hidden-state gradient seam here, and the family has no teacher build. A layer-streamed, LoRA,
//! pipeline-stage or narrow-boundary build offers no terms.

use std::cell::RefCell;

use gpu_core::DeviceBuffer;
use model::objectives::{ModelShape, ObjectiveSpec, ObjectiveSupport, ObjectiveTerms, TermGradients, TermInputs, TermReport};

use super::{Qwen35, AXPY};

/// A run's auxiliary terms on a qwen35moe training build ([`Qwen35::set_aux_terms`]).
pub(crate) struct AuxRun {
    terms: ObjectiveTerms,
    /// Per residual layer the term gradient the backward adds at that boundary (`[n, d]`).
    residual_grads: Vec<(usize, DeviceBuffer)>,
    /// The LM head's gradient from the latest forward's terms (`[v, d]`), added after the backward.
    head_grad: DeviceBuffer,
    head_grad_live: bool,
    /// The batch's labels, kept on the host for the terms.
    targets: Vec<u32>,
    /// The weighted sum of the terms' losses at the latest forward.
    last_loss: f64,
}

impl Qwen35 {
    /// Residual terms on a whole-model f32 training build that keeps every layer on the device; nothing else.
    pub(crate) fn aux_support(&self) -> ObjectiveSupport {
        let whole = self.shard.is_whole(self.cfg.n_layers as usize);
        let residual_terms = self.is_train && self.streamed.is_none() && self.cfg.lora.is_none() && whole && self.res.format() == model::saved::SavedFormat::F32;
        ObjectiveSupport { head_terms: false, residual_terms, teacher: false }
    }

    /// Train `spec`'s terms beside the next-token loss. Checks the spec against this build.
    pub(crate) fn set_aux_terms(&mut self, spec: &ObjectiveSpec, teacher: Option<&std::path::Path>) -> Result<(), String> {
        if teacher.is_some() {
            return Err("qwen35moe: no objective term reads a teacher on this family".into());
        }
        let c = &self.cfg;
        let shape = ModelShape { n_layers: c.n_layers, d_model: c.d_model, vocab: c.vocab, block: self.t };
        spec.check("qwen35moe", shape, self.aux_support(), None)?;
        let (n, d, v) = (u64::from(self.b * self.t), u64::from(c.d_model), u64::from(c.vocab));
        let rms_eps = f64::from(c.rms_eps);
        let residual_grads = spec.residual_layers().into_iter().map(|l| (l, self.gpu.storage(n * d))).collect();
        let terms = ObjectiveTerms::new(spec, shape, None, rms_eps, 0x0b1e_c71e);
        let head_grad = self.gpu.storage(v * d);
        *self.aux.borrow_mut() = Some(AuxRun { terms, residual_grads, head_grad, head_grad_live: false, targets: Vec::new(), last_loss: 0.0 });
        Ok(())
    }

    /// Keep the batch's labels for the terms.
    pub(crate) fn aux_batch(&self, targets: &[u32]) {
        if let Some(run) = self.aux.borrow_mut().as_mut() {
            run.targets = targets.to_vec();
        }
    }

    /// After the forward: every active term's loss and gradients, the residual gradients written where the backward
    /// adds them (zeros where no term wrote, so an inactive interval leaves nothing behind for the next backward).
    pub(crate) fn aux_forward(&self) {
        let mut cell = self.aux.borrow_mut();
        let Some(run) = cell.as_mut() else { return };
        let c = &self.cfg;
        let (n, d) = ((self.b * self.t) as usize, c.d_model as usize);
        let widen = |v: Vec<f32>| v.into_iter().map(f64::from).collect::<Vec<f64>>();
        let (want_head, layers, _, _) = run.terms.needs();
        let grads = if run.terms.any_active() {
            let head = if want_head { widen(self.read_weight(c.head_weight())) } else { Vec::new() };
            let residuals: Vec<(usize, Vec<f64>)> = layers.iter().map(|&l| (l, widen(self.read_residual(l)))).collect();
            let targets = std::mem::take(&mut run.targets);
            let inputs = TermInputs { rows: self.b as usize, t: self.t as usize, targets: &targets, final_hidden: &[], head: &head, residuals: &residuals, teacher: None };
            let grads = run.terms.forward(&inputs);
            run.targets = targets;
            grads
        } else {
            run.terms.clear_pending();
            TermGradients::default()
        };
        let narrow = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<f32>>();
        for (layer, buf) in &run.residual_grads {
            let g = grads.residuals.iter().find(|(l, _)| l == layer).map_or_else(|| vec![0.0; n * d], |(_, g)| narrow(g));
            self.gpu.write_f32(buf, &g);
        }
        run.head_grad_live = grads.head.is_some();
        if let Some(g) = &grads.head {
            self.gpu.write_f32(&run.head_grad, &narrow(g));
        }
        run.last_loss = grads.loss;
    }

    /// The term gradient of the residual stream at `boundary` (the stream entering layer `boundary`), when a term
    /// reads it: what the backward adds to that boundary's gradient once the layers above have produced it.
    pub(crate) fn aux_residual_grad(&self, boundary: usize) -> Option<DeviceBuffer> {
        self.aux.borrow().as_ref().and_then(|run| run.residual_grads.iter().find(|(l, _)| *l == boundary).map(|(_, b)| b.clone()))
    }

    /// After the backward: the LM head's gradient from the terms (a frozen head takes none), and the terms' pending
    /// gradients and losses committed to the step.
    pub(crate) fn aux_backward(&self) {
        let mut cell = self.aux.borrow_mut();
        let Some(run) = cell.as_mut() else { return };
        if run.head_grad_live {
            let head = self.cfg.head_weight();
            if self.trainable(head) {
                let n = self.cfg.vocab * self.cfg.d_model;
                self.gpu.submit(&[], &[self.gpu.step(AXPY, &[self.g(head), &run.head_grad], &[n, gpu_core::f(1.0)], n)]);
            }
        }
        run.terms.commit_backward();
    }

    pub(crate) fn aux_zero_grads(&self) {
        if let Some(run) = self.aux.borrow_mut().as_mut() {
            run.terms.zero_grads();
        }
    }

    pub(crate) fn aux_adamw_step(&self, t: u32, lr: f32, wd: f32, adam: model::Adam, clip: Option<f32>, extra_scale: f32) {
        if let Some(run) = self.aux.borrow_mut().as_mut() {
            run.terms.adamw_step(t, lr, wd, adam, clip, extra_scale);
        }
    }

    pub(crate) fn aux_begin_update(&self, t: u32) {
        if let Some(run) = self.aux.borrow_mut().as_mut() {
            run.terms.begin_update(t);
        }
    }

    pub(crate) fn aux_reports(&self) -> Vec<TermReport> {
        self.aux.borrow().as_ref().map(|run| run.terms.reports()).unwrap_or_default()
    }

    /// The weighted sum of the active terms' losses at the latest forward: what the backward differentiates beyond
    /// the next-token loss (for a gradient check of the whole objective).
    pub fn objective_loss(&self) -> f64 {
        self.aux.borrow().as_ref().map_or(0.0, |run| run.last_loss)
    }

    /// Run `f` on the terms (a gradient check or a resume reads and writes the auxiliary heads through it).
    pub fn with_objective_terms<R>(&self, f: impl FnOnce(&mut ObjectiveTerms) -> R) -> Option<R> {
        self.aux.borrow_mut().as_mut().map(|run| f(&mut run.terms))
    }
}

/// The cell a build keeps its terms in (`None` until [`Qwen35::set_aux_terms`]).
pub(crate) type AuxCell = RefCell<Option<AuxRun>>;
