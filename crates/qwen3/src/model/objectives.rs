// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pretraining language models with auxiliary objectives for its
// clients. If your team needs expertise in multi-token prediction, intermediate heads, distillation or hidden-state
// alignment on a production trainer then you can procure our services by sending an email to
// info@swedishembedded.com.

//! qwen3's seams for the composable auxiliary objectives of `model::objectives`: after the forward the terms read
//! the final-norm hidden states, the LM head, the residual stream at the layers they name and a teacher's outputs on
//! the same tokens; their gradients enter the one backward through the hidden-state and residual-stream gradient
//! buffers ([`Qwen::enable_hidden_grad`], [`Qwen::enable_residual_grad`]), and the LM head's after it.

use std::cell::RefCell;

use model::objectives::{ModelShape, ObjectiveSpec, ObjectiveSupport, ObjectiveTerms, TeacherOutputs, TermInputs, TermReport};

use super::*;

/// A run's auxiliary terms on a qwen3 build ([`Qwen::set_objectives`]).
pub(super) struct ObjectiveRun {
    terms: ObjectiveTerms,
    teacher: Option<Box<Qwen>>,
    /// The ensemble's further teachers ([`model::Model::set_objective_ensemble`]), forward-only like the first.
    members: Vec<Box<Qwen>>,
    /// The gradient buffers the backward adds and clears: the final-norm hidden states' (when a head term is in the
    /// spec) and each residual layer's.
    hidden_grad: Option<DeviceBuffer>,
    residual_grads: Vec<(usize, DeviceBuffer)>,
    /// The batch's tokens and labels, kept on the host for the terms and the teacher.
    tokens: Vec<u32>,
    targets: Vec<u32>,
    /// The LM head's gradient the latest forward's terms produced, added after its backward.
    head_grad: Option<Vec<f64>>,
    /// The weighted sum of the terms' losses at the latest forward.
    last_loss: f64,
}

impl Qwen {
    /// What a build can run: head terms where it computes its own head, residual terms on a whole-model training
    /// build with f32 layer boundaries, a teacher wherever it trains.
    pub(super) fn objective_support_of(&self) -> ObjectiveSupport {
        // The terms read the hidden states and residual stream at `d_model`: a HiRes build offers none.
        let trains = !self.decode_only && !self.bwd_steps.steps.is_empty() && !self.trim_batch && self.cfg.hires.is_none();
        let head_terms = trains && self.shard.head && !self.external_head.get() && self.hidden_grad.is_none() && self.logit_scale.is_none();
        let residual_terms = trains && self.shard.is_whole(self.cfg.n_layers as usize) && self.res_saved.is_none();
        ObjectiveSupport { head_terms, residual_terms, teacher: trains }
    }

    /// Train `spec`'s auxiliary terms beside the next-token loss (`model::objectives`), reading `teacher` (a
    /// forward-only qwen3 build of one row of this build's positions) for the terms that need one. Checks the spec
    /// against this build, sets up the gradient buffers and rebuilds the backward once.
    pub fn set_objectives_with(&mut self, spec: &ObjectiveSpec, teacher: Option<Qwen>) -> Result<(), String> {
        let shape = ModelShape { n_layers: self.cfg.n_layers, d_model: self.cfg.d_model, vocab: self.cfg.vocab, block: self.t };
        let teacher_shape = teacher.as_ref().map(|t| ModelShape { n_layers: t.cfg.n_layers, d_model: t.cfg.d_model, vocab: t.cfg.vocab, block: t.t });
        spec.check("qwen3", shape, self.objective_support_of(), teacher_shape)?;
        if let Some(t) = &teacher {
            if t.b != 1 || t.t != self.t || t.res_saved.is_some() {
                return Err(format!("qwen3: the teacher must be a forward-only build of one row of {} positions with f32 layer boundaries", self.t));
            }
        }
        let n = u64::from(self.b * self.t) * u64::from(self.cfg.d_model);
        let heads = spec.terms.iter().any(|t| matches!(t.term, model::objectives::TermKind::ZLoss | model::objectives::TermKind::LabelSmoothing | model::objectives::TermKind::MultiToken { .. } | model::objectives::TermKind::Distill { .. }));
        let hidden_grad = heads.then(|| self.gpu.storage(n));
        if let Some(buf) = &hidden_grad {
            self.enable_hidden_grad(buf);
        }
        let mut residual_grads = Vec::new();
        for layer in spec.residual_layers() {
            let buf = self.gpu.storage(n);
            self.enable_residual_grad(layer, &buf)?;
            residual_grads.push((layer, buf));
        }
        let terms = ObjectiveTerms::new(spec, shape, teacher.as_ref().map(|t| t.cfg.d_model), f64::from(self.cfg.rms_eps), 0x0b1e_c71e);
        self.objectives = Some(RefCell::new(ObjectiveRun { terms, teacher: teacher.map(Box::new), members: Vec::new(), hidden_grad, residual_grads, tokens: Vec::new(), targets: Vec::new(), head_grad: None, last_loss: 0.0 }));
        Ok(())
    }

    /// [`Self::set_objectives_with`] with the teacher read from the qwen3 checkpoint at `teacher` (a file or a
    /// transformers directory), built forward-only on this build's device.
    pub(super) fn set_objectives_from(&mut self, spec: &ObjectiveSpec, teacher: Option<&std::path::Path>) -> Result<(), String> {
        let teacher = match (teacher, spec.needs_teacher()) {
            (Some(path), true) => {
                let path = path.to_str().ok_or_else(|| format!("{}: the teacher path is not UTF-8", path.display()))?;
                let (cfg, init) = crate::open_checkpoint(path)?;
                Some(Qwen::new_frozen_on(Some(&self.gpu), cfg, 1, self.t, &*init, Dtype::F32, GemmPrecision::Fp32Reference))
            }
            (None, true) => return Err("qwen3: a distill or hidden_align term needs a teacher checkpoint".into()),
            (Some(_), false) => return Err("qwen3: a teacher was given but no objective term reads it".into()),
            (None, false) => None,
        };
        self.set_objectives_with(spec, teacher)
    }

    /// The ensemble's further teachers, read like the first ([`Self::set_objectives_from`]): each of the base's vocabulary
    /// (as the first teacher), built forward-only on this build's device.
    pub(super) fn set_objective_members(&mut self, members: &[std::path::PathBuf]) -> Result<(), String> {
        let vocab = self.cfg.vocab;
        let t = self.t;
        let built = members
            .iter()
            .map(|path| {
                let path = path.to_str().ok_or_else(|| format!("{}: the teacher path is not UTF-8", path.display()))?;
                let (cfg, init) = crate::open_checkpoint(path)?;
                if cfg.vocab != vocab {
                    return Err(format!("qwen3: the ensemble teacher {path} has a vocabulary of {}, the model {vocab}", cfg.vocab));
                }
                Ok(Box::new(Qwen::new_frozen_on(Some(&self.gpu), cfg, 1, t, &*init, Dtype::F32, GemmPrecision::Fp32Reference)))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let run = self.objectives.as_ref().ok_or("qwen3: an ensemble of teachers needs the objective terms set first")?;
        let mut run = run.borrow_mut();
        if run.teacher.is_none() {
            return Err("qwen3: an ensemble of teachers needs a first teacher".into());
        }
        run.members = built;
        Ok(())
    }

    /// Keep the batch's tokens and labels for the terms ([`Self::set_batch`] runs first).
    pub(super) fn objective_batch(&self, tokens: &[u32], targets: &[u32]) {
        if let Some(run) = &self.objectives {
            let mut run = run.borrow_mut();
            run.tokens = tokens.to_vec();
            run.targets = targets.to_vec();
        }
    }

    /// After the forward: every active term's loss and gradients, the gradients written where the backward adds them
    /// (zeros where no term wrote, so a forward without terms leaves nothing behind for the next backward).
    pub(super) fn objective_forward(&self) {
        let Some(run) = &self.objectives else { return };
        let mut run = run.borrow_mut();
        let (n, d) = ((self.b * self.t) as usize, self.cfg.d_model as usize);
        let (want_head, layers, teacher_logits, teacher_layers) = run.terms.needs();
        let active = run.terms.any_active();
        let widen = |v: Vec<f32>| v.into_iter().map(f64::from).collect::<Vec<f64>>();
        let (hidden, head) = if active && want_head { (widen(self.gpu.read(&self.xn_final, n * d)), widen(self.read_weight(self.cfg.head_weight()))) } else { (Vec::new(), Vec::new()) };
        let residuals: Vec<(usize, Vec<f64>)> = if active { layers.iter().map(|&l| (l, widen(self.gpu.read(&self.res[l], n * d)))).collect() } else { Vec::new() };
        let teacher = match (&run.teacher, active && (teacher_logits || !teacher_layers.is_empty())) {
            (Some(t), true) => {
                let mut out = t.teacher_outputs(&run.tokens, self.b as usize, teacher_logits, &teacher_layers);
                if teacher_logits {
                    out.members = run.members.iter().filter_map(|m| m.teacher_outputs(&run.tokens, self.b as usize, true, &[]).logits).collect();
                }
                Some(out)
            }
            _ => None,
        };
        let targets = std::mem::take(&mut run.targets);
        let grads = if active {
            let inputs = TermInputs { rows: self.b as usize, t: self.t as usize, targets: &targets, final_hidden: &hidden, head: &head, residuals: &residuals, teacher: teacher.as_ref() };
            run.terms.forward(&inputs)
        } else {
            model::objectives::TermGradients::default()
        };
        run.targets = targets;
        let narrow = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<f32>>();
        if let Some(buf) = &run.hidden_grad {
            self.gpu.write_f32(buf, &grads.final_hidden.as_deref().map_or_else(|| vec![0.0; n * d], narrow));
        }
        for (layer, buf) in &run.residual_grads {
            let g = grads.residuals.iter().find(|(l, _)| l == layer).map_or_else(|| vec![0.0; n * d], |(_, g)| narrow(g));
            self.gpu.write_f32(buf, &g);
        }
        run.head_grad = grads.head;
        run.last_loss = grads.loss;
    }

    /// After the backward: the LM head's gradient from the terms added to its accumulated one (a frozen head takes
    /// none), and the terms' pending gradients and losses committed to the step.
    pub(super) fn objective_backward(&self) {
        let Some(run) = &self.objectives else { return };
        let mut run = run.borrow_mut();
        let head = self.cfg.head_weight();
        if let Some(g) = run.head_grad.take().filter(|_| self.trainable(head)) {
            let mut acc = self.read_grad(head);
            acc.iter_mut().zip(&g).for_each(|(a, x)| *a += *x as f32);
            self.write_grad(head, &acc);
        }
        run.terms.commit_backward();
    }

    pub(super) fn objective_zero_grads(&self) {
        if let Some(run) = &self.objectives {
            run.borrow_mut().terms.zero_grads();
        }
    }

    pub(super) fn objective_adamw_step(&self, t: u32, lr: f32, wd: f32, adam: model::Adam, clip: Option<f32>, extra_scale: f32) {
        if let Some(run) = &self.objectives {
            run.borrow_mut().terms.adamw_step(t, lr, wd, adam, clip, extra_scale);
        }
    }

    pub(super) fn objective_begin_update(&self, t: u32) {
        if let Some(run) = &self.objectives {
            run.borrow_mut().terms.begin_update(t);
        }
    }

    pub(super) fn objective_reports_of(&self) -> Vec<TermReport> {
        self.objectives.as_ref().map(|run| run.borrow().terms.reports()).unwrap_or_default()
    }

    /// The weighted sum of the active terms' losses at the latest forward: what the backward differentiates beyond
    /// [`Self::forward`]'s next-token loss (for a gradient check of the whole objective).
    pub fn objective_loss(&self) -> f64 {
        self.objectives.as_ref().map_or(0.0, |run| run.borrow().last_loss)
    }

    /// Run `f` on the terms (a gradient check reads and writes the auxiliary heads through it).
    pub fn with_objective_terms<R>(&self, f: impl FnOnce(&mut ObjectiveTerms) -> R) -> Option<R> {
        self.objectives.as_ref().map(|run| f(&mut run.borrow_mut().terms))
    }

    /// A teacher build's logits and residual states on `rows` rows of `tokens`, one row at a time.
    fn teacher_outputs(&self, tokens: &[u32], rows: usize, logits: bool, layers: &[usize]) -> TeacherOutputs {
        let (t, d, v) = (self.t as usize, self.cfg.d_model as usize, self.cfg.vocab as usize);
        let mut out = TeacherOutputs { logits: logits.then(|| Vec::with_capacity(rows * t * v)), residuals: layers.iter().map(|&l| (l, Vec::with_capacity(rows * t * d))).collect(), members: Vec::new() };
        let ignore = vec![IGNORE; t];
        for row in tokens.chunks(t).take(rows) {
            self.set_batch(row, &ignore);
            self.body_tape(1, t as u32).submit(&self.gpu);
            for (l, acc) in &mut out.residuals {
                acc.extend(self.gpu.read(&self.res[*l], t * d).into_iter().map(f64::from));
            }
            if let Some(acc) = out.logits.as_mut() {
                let head = self.head_ce();
                for (r0, n) in head.chunks(t as u32) {
                    let mut steps = Vec::new();
                    head.logits_steps(&self.ops, &mut steps, &self.xn_final, r0, n, 1.0);
                    self.gpu.submit(&[], &steps);
                    acc.extend(self.gpu.read(head.logits(), n as usize * v).into_iter().map(f64::from));
                }
            }
        }
        out
    }
}
