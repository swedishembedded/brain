// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pretraining with auxiliary objectives that are scheduled, reported
// and differentiated exactly for its clients. If your team needs expertise in multi-token prediction, intermediate
// heads, distillation or representation alignment for foundation-model pretraining then you can procure our services
// by sending an email to info@swedishembedded.com.

//! Composable auxiliary objectives for language-model training (PT-B14): weighted terms added to the trainer's own
//! next-token cross-entropy, each active over an interval of optimizer updates and each reporting its unweighted
//! loss, weight, contribution and valid token count.
//!
//! | term | loss at a valid position | needs |
//! |---|---|---|
//! | `z_loss` | `lse(z)^2` of the final logits | the head |
//! | `label_smoothing` | `U - CE`: weight `e` turns the label CE into `(1 - e) CE + e U` | the head |
//! | `multi_token {offset}` | CE of token `t + offset` from `W P h_t` (`P` its own `[d, d]` head) | the head |
//! | `intermediate_head {layer}` | CE of the next token from `W P rms(r_layer)` | a residual |
//! | `distill {temperature, top_k, tail}` | `tau^2 KL(teacher || student)`, full or over the teacher's top K | a teacher, or an ensemble (the mean of their distributions) |
//! | `hidden_align {layer, teacher_layer, loss}` | MSE or `1 - cos` of `P r_layer` against the teacher's state | a teacher |
//!
//! `z` is a row of the final logits `h W^T` (`h` the final-norm hidden state, `W` the LM head), `r_layer` the
//! residual stream entering `layer` (`n_layers`: leaving the last layer, before the final norm), `rms` an RMS norm
//! without a gain. A valid position is a supervised one (its label is not [`crate::IGNORE`]); for `multi_token` the
//! position whose token `offset` ahead is in the row and supervised. Each term averages over its valid positions of
//! the micro-batch; the trainer adds `weight * loss` to what its backward differentiates.
//!
//! The auxiliary heads (`P` of `multi_token`, `intermediate_head` and `hidden_align`) are this module's parameters,
//! not the model's: initialized to the identity (a random `[d_t, d_s]` map scaled by `1/sqrt(d_s)` where the teacher's
//! width differs), updated by the run's AdamW at the run's rate after the model's own update (their gradient clipped on
//! its own norm), never written to the checkpoint, and dropped once their term's interval is over: a head is a
//! training aid that is removable by construction.
//!
//! The math of every term is [`crate::hostmath::objective`]; this module composes it, schedules it and turns the
//! terms' gradients into the three things a trainer adds to its backward ([`TermGradients`]): a gradient of the
//! final-norm hidden states, gradients of residual-stream points, and a gradient of the LM head. It runs on the host
//! over the logits it forms there (`O(rows * vocab * d)` per logit term), which is what a reference is for; a device
//! form for large vocabularies is open work in the pretraining ledger.

use serde::{Deserialize, Serialize};

use crate::hostmath::objective as math;
pub use crate::hostmath::objective::{AlignLoss, TailMass};

/// One auxiliary objective term and the interval it is active over.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TermSpec {
    pub term: TermKind,
    /// The term's weight in the objective (positive and finite).
    pub weight: f64,
    /// The first optimizer update (1-based, AdamW's step index) the term is active for (default 1).
    #[serde(default = "first_update")]
    pub from: u32,
    /// The first update it is no longer active for (default: never ends). A term with an auxiliary head drops the
    /// head here.
    #[serde(default)]
    pub until: Option<u32>,
}

fn first_update() -> u32 {
    1
}

/// What a term computes ([`crate::objectives`] module table).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum TermKind {
    ZLoss,
    LabelSmoothing,
    MultiToken {
        /// How far ahead the head predicts: 2 for the token after next.
        offset: u32,
    },
    IntermediateHead {
        /// The residual stream entering this layer (1 to `n_layers - 1`).
        layer: u32,
    },
    Distill {
        #[serde(default = "unit_temperature")]
        temperature: f64,
        /// Distil only the teacher's `top_k` most probable tokens per position, the rest treated as `tail` says;
        /// `None` (the default) matches the full distribution.
        #[serde(default)]
        top_k: Option<u32>,
        #[serde(default = "bucket")]
        tail: TailMass,
    },
    HiddenAlign {
        /// The student's residual stream entering this layer (1 to `n_layers`).
        layer: u32,
        /// The teacher's residual stream entering this layer (1 to the teacher's `n_layers`).
        teacher_layer: u32,
        #[serde(default = "mse")]
        loss: AlignLoss,
    },
}

fn unit_temperature() -> f64 {
    1.0
}
fn bucket() -> TailMass {
    TailMass::Bucket
}
fn mse() -> AlignLoss {
    AlignLoss::Mse
}

impl TermKind {
    /// The term's stable name in reports: the kind, and the layer or offset that tells two of a kind apart.
    pub fn name(&self) -> String {
        match self {
            TermKind::ZLoss => "z_loss".into(),
            TermKind::LabelSmoothing => "label_smoothing".into(),
            TermKind::MultiToken { offset } => format!("multi_token@{offset}"),
            TermKind::IntermediateHead { layer } => format!("intermediate_head@{layer}"),
            TermKind::Distill { .. } => "distill".into(),
            TermKind::HiddenAlign { layer, teacher_layer, .. } => format!("hidden_align@{layer}:{teacher_layer}"),
        }
    }

    fn needs_teacher(&self) -> bool {
        matches!(self, TermKind::Distill { .. } | TermKind::HiddenAlign { .. })
    }
}

/// The auxiliary terms of a run, in order (JSON: an array of [`TermSpec`]).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ObjectiveSpec {
    pub terms: Vec<TermSpec>,
}

/// The shape of a model as the terms see it, for validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelShape {
    pub n_layers: u32,
    pub d_model: u32,
    pub vocab: u32,
    /// Positions per row.
    pub block: u32,
}

/// Which terms a trainer can run ([`crate::Model::objective_support`]); a term it cannot is refused by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ObjectiveSupport {
    /// `z_loss`, `label_smoothing`, `multi_token` (the final hidden states and the LM head).
    pub head_terms: bool,
    /// `intermediate_head`, `hidden_align` (residual-stream gradients).
    pub residual_terms: bool,
    /// `distill`, `hidden_align` (a teacher of the same family).
    pub teacher: bool,
}

impl ObjectiveSpec {
    /// Parse the JSON form (an array of terms), refusing unknown fields.
    pub fn parse(json: &str) -> Result<ObjectiveSpec, String> {
        serde_json::from_str(json).map_err(|e| format!("objectives: {e}"))
    }

    /// Whether any term needs a teacher.
    pub fn needs_teacher(&self) -> bool {
        self.terms.iter().any(|t| t.term.needs_teacher())
    }

    /// Whether any term trains an auxiliary head (`multi_token`, `intermediate_head`, `hidden_align`).
    pub fn has_heads(&self) -> bool {
        self.terms.iter().any(|t| matches!(t.term, TermKind::MultiToken { .. } | TermKind::IntermediateHead { .. } | TermKind::HiddenAlign { .. }))
    }

    /// Whether the terms can distil from an ensemble of `members` further teachers beside the first: only `distill`
    /// reads an ensemble (the mean of the teachers' distributions); a `hidden_align` term aligns with one teacher's
    /// residual stream, which an ensemble has no single one of.
    ///
    /// # Errors
    /// Further teachers without a `distill` term, or beside a `hidden_align` term, or more than [`MAX_ENSEMBLE`].
    pub fn check_ensemble(&self, members: usize) -> Result<(), String> {
        if members == 0 {
            return Ok(());
        }
        if members + 1 > MAX_ENSEMBLE {
            return Err(format!("an ensemble distils from at most {MAX_ENSEMBLE} teachers, not {}", members + 1));
        }
        if !self.terms.iter().any(|t| matches!(t.term, TermKind::Distill { .. })) {
            return Err("an ensemble of teachers is read by a distill term, and none is given".into());
        }
        if self.terms.iter().any(|t| matches!(t.term, TermKind::HiddenAlign { .. })) {
            return Err("hidden_align aligns with one teacher's residual stream, and an ensemble has none".into());
        }
        Ok(())
    }

    /// The teacher's residual layers the terms read.
    pub fn teacher_layers(&self) -> Vec<usize> {
        let mut layers: Vec<usize> = self.terms.iter().filter_map(|t| if let TermKind::HiddenAlign { teacher_layer, .. } = t.term { Some(teacher_layer as usize) } else { None }).collect();
        layers.sort_unstable();
        layers.dedup();
        layers
    }

    /// The student's residual layers whose gradient a term adds to.
    pub fn residual_layers(&self) -> Vec<usize> {
        let mut layers: Vec<usize> = self
            .terms
            .iter()
            .filter_map(|t| match t.term {
                TermKind::IntermediateHead { layer } | TermKind::HiddenAlign { layer, .. } => Some(layer as usize),
                _ => None,
            })
            .collect();
        layers.sort_unstable();
        layers.dedup();
        layers
    }

    /// Refuse a spec `model` (named `name`) cannot run: a term its trainer does not support, a weight that is not
    /// positive and finite, an empty interval, a layer, offset, temperature or top-K out of range, a teacher term
    /// without a teacher or a teacher whose vocabulary differs from the student's, a term given twice.
    pub fn check(&self, name: &str, model: ModelShape, support: ObjectiveSupport, teacher: Option<ModelShape>) -> Result<(), String> {
        let mut seen = std::collections::HashSet::new();
        for t in &self.terms {
            let what = t.term.name();
            let refuse = |why: String| Err(format!("{name}: objective term {what}: {why}"));
            if !seen.insert(what.clone()) {
                return refuse("given twice".into());
            }
            if !(t.weight.is_finite() && t.weight > 0.0 && t.weight <= 1e3) {
                return refuse(format!("weight {} must be positive, finite and at most 1000", t.weight));
            }
            if t.from == 0 || t.until.is_some_and(|u| u <= t.from) {
                return refuse(format!("the interval [{}, {:?}) of updates is empty (updates count from 1)", t.from, t.until));
            }
            let (needs_head, needs_residual) = match t.term {
                TermKind::ZLoss | TermKind::MultiToken { .. } | TermKind::Distill { .. } => (true, false),
                TermKind::LabelSmoothing => (true, false),
                TermKind::IntermediateHead { .. } | TermKind::HiddenAlign { .. } => (false, true),
            };
            if (needs_head && !support.head_terms) || (needs_residual && !support.residual_terms) || (t.term.needs_teacher() && !support.teacher) {
                return refuse("this model's trainer does not provide it".into());
            }
            match &t.term {
                TermKind::ZLoss => {}
                TermKind::LabelSmoothing if t.weight >= 1.0 => return refuse(format!("the smoothing weight {} must be below 1", t.weight)),
                TermKind::LabelSmoothing => {}
                TermKind::MultiToken { offset } if *offset < 2 || *offset >= model.block => return refuse(format!("offset {offset} must be at least 2 and below the {} positions of a row", model.block)),
                TermKind::MultiToken { .. } => {}
                TermKind::IntermediateHead { layer } if *layer == 0 || *layer >= model.n_layers => return refuse(format!("layer {layer} must be inside the model (1 to {})", model.n_layers.saturating_sub(1))),
                TermKind::IntermediateHead { .. } => {}
                TermKind::Distill { temperature, top_k, .. } => {
                    let Some(teacher) = teacher else { return refuse("needs a teacher".into()) };
                    if teacher.vocab != model.vocab {
                        return refuse(format!("the teacher's vocabulary of {} differs from the model's {}", teacher.vocab, model.vocab));
                    }
                    if !(temperature.is_finite() && *temperature > 0.0) {
                        return refuse(format!("temperature {temperature} must be positive and finite"));
                    }
                    if top_k.is_some_and(|k| k == 0 || k >= model.vocab) {
                        return refuse(format!("top_k {top_k:?} must be at least 1 and below the vocabulary of {}", model.vocab));
                    }
                }
                TermKind::HiddenAlign { layer, teacher_layer, .. } => {
                    let Some(teacher) = teacher else { return refuse("needs a teacher".into()) };
                    if *layer == 0 || *layer > model.n_layers {
                        return refuse(format!("layer {layer} must be 1 to {}", model.n_layers));
                    }
                    if *teacher_layer == 0 || *teacher_layer > teacher.n_layers {
                        return refuse(format!("teacher_layer {teacher_layer} must be 1 to the teacher's {}", teacher.n_layers));
                    }
                }
            }
        }
        if teacher.is_some() && !self.needs_teacher() {
            return Err(format!("{name}: a teacher was given but no objective term reads it"));
        }
        Ok(())
    }
}

/// What one term did over the micro-steps of the latest optimizer step.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TermReport {
    /// [`TermKind::name`].
    pub name: String,
    pub weight: f64,
    /// The term's mean loss over its valid positions, unweighted (0 when inactive or without a valid position).
    pub loss: f64,
    /// `weight * loss`: what it added to the objective.
    pub contribution: f64,
    /// Valid positions it averaged over.
    pub tokens: u64,
    /// Whether it was active for the step.
    pub active: bool,
    pub from: u32,
    pub until: Option<u32>,
}

/// The values a micro-step's terms read, gathered by the trainer after its forward. Rows are `rows * t` positions,
/// row-major; every matrix row-major f64.
pub struct TermInputs<'a> {
    pub rows: usize,
    pub t: usize,
    /// The labels of the batch (`targets[i]` is the token after position `i`), [`crate::IGNORE`] where unsupervised.
    pub targets: &'a [u32],
    /// The final-norm hidden states, `[rows * t, d]` (needed by the head terms).
    pub final_hidden: &'a [f64],
    /// The LM head, `[vocab, d]`.
    pub head: &'a [f64],
    /// The residual stream entering each layer of [`ObjectiveSpec::residual_layers`], `[rows * t, d]` each.
    pub residuals: &'a [(usize, Vec<f64>)],
    /// The teacher's logits `[rows * t, vocab]` (for `distill`) and residual states at
    /// [`ObjectiveSpec::teacher_layers`] (`[rows * t, d_teacher]` each), when a term needs a teacher.
    pub teacher: Option<&'a TeacherOutputs>,
}

/// The most teachers a distillation ensemble holds (each is a forward-only model beside the student).
pub const MAX_ENSEMBLE: usize = 8;

/// What a teacher computed on the micro-batch's tokens.
#[derive(Clone, Debug, Default)]
pub struct TeacherOutputs {
    /// `[rows * t, vocab]`, when a `distill` term is active.
    pub logits: Option<Vec<f64>>,
    pub residuals: Vec<(usize, Vec<f64>)>,
    /// The logits of the ensemble's further teachers (`[rows * t, vocab]` each, beside [`Self::logits`]): a `distill`
    /// term distils the mean of every teacher's distribution at its temperature
    /// ([`crate::hostmath::objective::ensemble_logits`]). Empty for one teacher.
    pub members: Vec<Vec<f64>>,
}

/// The gradients the active terms add to the trainer's backward, already weighted.
#[derive(Clone, Debug, Default)]
pub struct TermGradients {
    /// `[rows * t, d]`, `None` when no head term is active.
    pub final_hidden: Option<Vec<f64>>,
    /// `[rows * t, d]` per residual layer.
    pub residuals: Vec<(usize, Vec<f64>)>,
    /// `[vocab, d]`, `None` when no head term is active.
    pub head: Option<Vec<f64>>,
    /// The weighted sum of the active terms' losses.
    pub loss: f64,
    /// `[rows * t]`: each position's weighted sum of the terms' losses (each divided by its valid count), before any
    /// row weight ([`ObjectiveTerms::forward_part`]).
    pub position_cost: Vec<f64>,
}

/// Which terms a [`ObjectiveTerms::forward_part`] call computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TermScope {
    All,
    /// The terms of the final logits and of the heads before the LM head (`z_loss`, `label_smoothing`,
    /// `multi_token`, `distill`).
    Head,
    /// The terms of the residual stream (`intermediate_head`, `hidden_align`).
    Residual,
}

/// An auxiliary head: a `[rows, cols]` map, its gradient and the gradient a forward computed for it but no backward
/// has taken yet.
#[derive(Clone, Debug)]
struct AuxHead {
    rows: usize,
    cols: usize,
    weight: Vec<f64>,
    grad: Vec<f64>,
    pending: Vec<f64>,
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AuxHead {
    fn new(rows: usize, cols: usize, seed: u64) -> AuxHead {
        let weight = if rows == cols {
            (0..rows * cols).map(|i| if i / cols == i % cols { 1.0 } else { 0.0 }).collect()
        } else {
            let mut rng = data::rng::Lcg::new(seed);
            let scale = 1.0 / (cols as f64).sqrt();
            // f32-representable from the start, as every update leaves them, so the saved state holds them exactly.
            (0..rows * cols).map(|_| f64::from((f64::from(rng.signed()) * scale) as f32)).collect()
        };
        AuxHead { rows, cols, weight, grad: vec![0.0; rows * cols], pending: vec![0.0; rows * cols], m: vec![0.0; rows * cols], v: vec![0.0; rows * cols] }
    }
}

/// One term at run time: its spec, its head, and what the latest forward and step measured.
#[derive(Clone, Debug)]
struct Term {
    spec: TermSpec,
    head: Option<AuxHead>,
    /// `(sum of losses, valid positions)` of the forward awaiting its backward, and of the step so far.
    pending: (f64, u64),
    step: (f64, u64),
}

/// The run's auxiliary terms, owned by the trainer that runs them ([`crate::Model::set_objectives`]).
#[derive(Clone, Debug)]
pub struct ObjectiveTerms {
    terms: Vec<Term>,
    shape: ModelShape,
    /// The update the coming micro-steps feed (1-based).
    update: u32,
    rms_eps: f64,
}

impl ObjectiveTerms {
    /// The run-time terms of a spec already [`ObjectiveSpec::check`]ed against `shape`; `teacher_width` is the
    /// teacher's model width (for a `hidden_align` head), `seed` draws a head whose widths differ.
    pub fn new(spec: &ObjectiveSpec, shape: ModelShape, teacher_width: Option<u32>, rms_eps: f64, seed: u64) -> ObjectiveTerms {
        let d = shape.d_model as usize;
        let terms = spec
            .terms
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let head = match t.term {
                    TermKind::MultiToken { .. } | TermKind::IntermediateHead { .. } => Some(AuxHead::new(d, d, seed ^ i as u64)),
                    TermKind::HiddenAlign { .. } => Some(AuxHead::new(teacher_width.unwrap_or(shape.d_model) as usize, d, seed ^ (i as u64).rotate_left(32))),
                    _ => None,
                };
                Term { spec: t.clone(), head, pending: (0.0, 0), step: (0.0, 0) }
            })
            .collect();
        ObjectiveTerms { terms, shape, update: 1, rms_eps }
    }

    fn active(spec: &TermSpec, update: u32) -> bool {
        update >= spec.from && spec.until.is_none_or(|u| update < u)
    }

    /// The coming micro-steps feed update `t`: the step's reports start afresh, and a head whose term is over is
    /// dropped.
    pub fn begin_update(&mut self, t: u32) {
        self.update = t;
        for term in &mut self.terms {
            term.step = (0.0, 0);
            if term.spec.until.is_some_and(|u| t >= u) {
                term.head = None;
            }
        }
    }

    /// What the coming forward must gather: (the final hidden states and the head, the residual layers, the teacher
    /// logits, the teacher's residual layers).
    pub fn needs(&self) -> (bool, Vec<usize>, bool, Vec<usize>) {
        let mut head = false;
        let (mut residual, mut teacher_logits, mut teacher_layers) = (Vec::new(), false, Vec::new());
        for t in self.terms.iter().filter(|t| Self::active(&t.spec, self.update)) {
            match t.spec.term {
                TermKind::ZLoss | TermKind::LabelSmoothing | TermKind::MultiToken { .. } => head = true,
                TermKind::Distill { .. } => (head, teacher_logits) = (true, true),
                TermKind::IntermediateHead { layer } => {
                    head = true;
                    residual.push(layer as usize);
                }
                TermKind::HiddenAlign { layer, teacher_layer, .. } => {
                    residual.push(layer as usize);
                    teacher_layers.push(teacher_layer as usize);
                }
            }
        }
        residual.sort_unstable();
        residual.dedup();
        teacher_layers.sort_unstable();
        teacher_layers.dedup();
        (head, residual, teacher_logits, teacher_layers)
    }

    /// Whether any term is active for the coming update.
    pub fn any_active(&self) -> bool {
        self.terms.iter().any(|t| Self::active(&t.spec, self.update))
    }

    /// Every active term's loss and gradients on a micro-batch the trainer has just forwarded. The heads' gradients
    /// and the reports wait as pending until [`Self::commit_backward`]: a forward without a backward (an evaluation)
    /// leaves no trace.
    pub fn forward(&mut self, x: &TermInputs<'_>) -> TermGradients {
        self.clear_pending();
        self.forward_part(x, TermScope::All, None)
    }

    /// Forget what the latest forward left pending (its heads' gradients and its losses).
    pub fn clear_pending(&mut self) {
        for term in &mut self.terms {
            term.pending = (0.0, 0);
            if let Some(h) = term.head.as_mut() {
                h.pending.iter_mut().for_each(|g| *g = 0.0);
            }
        }
    }

    /// [`Self::forward`] for the terms of `scope` only, every position's contribution (loss and gradient) multiplied by
    /// `row_weight[i]` when given, adding to what is pending rather than replacing it: how a trainer whose loss is a
    /// mixture over several outputs (a looped decoder's passes weighted by its exit distribution) takes the
    /// expectation of each term over that mixture. [`TermGradients::position_cost`] is each position's weighted sum
    /// of the terms' losses before the row weight: what the derivative of the mixture with respect to that weight is.
    pub fn forward_part(&mut self, x: &TermInputs<'_>, scope: TermScope, row_weight: Option<&[f64]>) -> TermGradients {
        let (d, v) = (self.shape.d_model as usize, self.shape.vocab as usize);
        let n = x.rows * x.t;
        let rw = |i: usize| row_weight.map_or(1.0, |w| w[i]);
        let mut cost = vec![0.0; n];
        let in_scope = |t: &TermKind| match scope {
            TermScope::All => true,
            TermScope::Head => !matches!(t, TermKind::IntermediateHead { .. } | TermKind::HiddenAlign { .. }),
            TermScope::Residual => matches!(t, TermKind::IntermediateHead { .. } | TermKind::HiddenAlign { .. }),
        };
        let want_head = self.terms.iter().any(|t| Self::active(&t.spec, self.update) && in_scope(&t.spec.term) && !matches!(t.spec.term, TermKind::HiddenAlign { .. }));
        let mut out = TermGradients::default();
        let mut d_hidden = want_head.then(|| vec![0.0; n * d]);
        let mut d_head = want_head.then(|| vec![0.0; v * d]);
        // The final logits, formed once for every term that reads them.
        let logits: Option<Vec<f64>> = self.terms.iter().any(|t| Self::active(&t.spec, self.update) && in_scope(&t.spec.term) && matches!(t.spec.term, TermKind::ZLoss | TermKind::LabelSmoothing | TermKind::Distill { .. })).then(|| logits_of(x.final_hidden, x.head, n, d, v));
        let supervised: Vec<usize> = (0..n).filter(|&i| x.targets[i] != crate::IGNORE).collect();
        let update = self.update;
        let rms_eps = self.rms_eps;
        for term in &mut self.terms {
            if !Self::active(&term.spec, update) || !in_scope(&term.spec.term) {
                continue;
            }
            let w = term.spec.weight;
            // Per-position (loss, dlogits) of a logit term over the supervised positions, folded into the hidden and
            // head gradients with weight `w / count`.
            let logit_term = |f: PositionTerm<'_>, dh: &mut [f64], dw: &mut [f64], cost: &mut [f64]| -> (f64, u64) {
                let logits = logits.as_ref().expect("formed for every logit term");
                let scale = w / supervised.len().max(1) as f64;
                let mut sum = 0.0;
                for &i in &supervised {
                    let (l, g) = f(i, &logits[i * v..(i + 1) * v]);
                    sum += rw(i) * l;
                    cost[i] += scale * l;
                    fold_logit_grad(&g, scale * rw(i), &x.final_hidden[i * d..(i + 1) * d], x.head, &mut dh[i * d..(i + 1) * d], dw, d);
                }
                (sum, supervised.len() as u64)
            };
            let (dh, dw) = (d_hidden.as_mut(), d_head.as_mut());
            let part = match &term.spec.term {
                TermKind::ZLoss => logit_term(&|_, z| math::z_loss(z), dh.expect("head term"), dw.expect("head term"), &mut cost),
                TermKind::LabelSmoothing => logit_term(&|i, z| math::label_smoothing(z, x.targets[i] as usize), dh.expect("head term"), dw.expect("head term"), &mut cost),
                TermKind::Distill { temperature, top_k, tail } => {
                    let teacher = x.teacher.and_then(|t| t.logits.as_ref()).expect("the trainer gathers the teacher's logits for an active distill term");
                    let members = x.teacher.map_or(&[][..], |t| t.members.as_slice());
                    let (tau, top_k, tail) = (*temperature, *top_k, *tail);
                    logit_term(
                        &|i, z| {
                            let row = |l: &[f64]| l[i * v..(i + 1) * v].to_vec();
                            let ensemble;
                            let t: &[f64] = if members.is_empty() {
                                &teacher[i * v..(i + 1) * v]
                            } else {
                                let rows: Vec<Vec<f64>> = std::iter::once(row(teacher)).chain(members.iter().map(|m| row(m))).collect();
                                ensemble = math::ensemble_logits(&rows.iter().map(Vec::as_slice).collect::<Vec<_>>(), tau);
                                &ensemble
                            };
                            match top_k {
                                None => math::kl_full(z, t, tau),
                                Some(k) => math::kl_top_k(z, t, &math::top_k(t, k as usize), tau, tail),
                            }
                        },
                        dh.expect("head term"),
                        dw.expect("head term"),
                        &mut cost,
                    )
                }
                TermKind::MultiToken { offset } => {
                    let k = *offset as usize;
                    let valid: Vec<(usize, usize)> = (0..n).filter_map(|i| (i % x.t + k <= x.t).then(|| x.targets[i + k - 1]).filter(|&y| y != crate::IGNORE).map(|y| (i, y as usize))).collect();
                    let head = term.head.as_mut().expect("a multi-token term has a head");
                    let (dh, dw) = (dh.expect("head term"), dw.expect("head term"));
                    let scale = w / valid.len().max(1) as f64;
                    let mut sum = 0.0;
                    for &(i, y) in &valid {
                        let h = &x.final_hidden[i * d..(i + 1) * d];
                        let z = math::matvec(&head.weight, h, d);
                        let (l, g) = math::label_ce(&logits_row(&z, x.head, v), y);
                        sum += rw(i) * l;
                        cost[i] += scale * l;
                        let dz = fold_head_grad(&g, scale * rw(i), &z, x.head, dw, d);
                        math::outer_add(&mut head.pending, &dz, h);
                        add(&mut dh[i * d..(i + 1) * d], &math::matvec_t(&head.weight, &dz, d));
                    }
                    (sum, valid.len() as u64)
                }
                TermKind::IntermediateHead { layer } => {
                    let r = &x.residuals.iter().find(|(l, _)| *l == *layer as usize).expect("the trainer gathers every residual layer a term needs").1;
                    let head = term.head.as_mut().expect("an intermediate head has a head");
                    let dw = dw.expect("head term");
                    let mut dr = vec![0.0; n * d];
                    let scale = w / supervised.len().max(1) as f64;
                    let mut sum = 0.0;
                    for &i in &supervised {
                        let (u, inv) = math::rms_normalize(&r[i * d..(i + 1) * d], rms_eps);
                        let z = math::matvec(&head.weight, &u, d);
                        let (l, g) = math::label_ce(&logits_row(&z, x.head, v), x.targets[i] as usize);
                        sum += rw(i) * l;
                        cost[i] += scale * l;
                        let dz = fold_head_grad(&g, scale * rw(i), &z, x.head, dw, d);
                        math::outer_add(&mut head.pending, &dz, &u);
                        let du = math::matvec_t(&head.weight, &dz, d);
                        add(&mut dr[i * d..(i + 1) * d], &math::rms_normalize_backward(&u, inv, &du));
                    }
                    push_residual(&mut out.residuals, *layer as usize, dr);
                    (sum, supervised.len() as u64)
                }
                TermKind::HiddenAlign { layer, teacher_layer, loss } => {
                    let r = &x.residuals.iter().find(|(l, _)| *l == *layer as usize).expect("the trainer gathers every residual layer a term needs").1;
                    let t = &x.teacher.and_then(|t| t.residuals.iter().find(|(l, _)| *l == *teacher_layer as usize)).expect("the trainer gathers every teacher layer a term needs").1;
                    let head = term.head.as_mut().expect("an alignment term has a projection");
                    let dt = head.rows;
                    let mut dr = vec![0.0; n * d];
                    let scale = w / supervised.len().max(1) as f64;
                    let mut sum = 0.0;
                    for &i in &supervised {
                        let s = &r[i * d..(i + 1) * d];
                        let a = math::matvec(&head.weight, s, dt);
                        let (l, da) = math::align(&a, &t[i * dt..(i + 1) * dt], *loss);
                        sum += rw(i) * l;
                        cost[i] += scale * l;
                        let da: Vec<f64> = da.iter().map(|g| g * scale * rw(i)).collect();
                        math::outer_add(&mut head.pending, &da, s);
                        add(&mut dr[i * d..(i + 1) * d], &math::matvec_t(&head.weight, &da, d));
                    }
                    push_residual(&mut out.residuals, *layer as usize, dr);
                    (sum, supervised.len() as u64)
                }
            };
            // The losses add up over the parts of a mixture; the valid positions are the same in each.
            term.pending = (term.pending.0 + part.0, part.1);
            out.loss += w * part.0 / part.1.max(1) as f64;
        }
        out.final_hidden = d_hidden;
        out.head = d_head;
        out.position_cost = cost;
        out
    }

    /// The backward of the latest forward was taken: its heads' gradients and its losses count for the step.
    pub fn commit_backward(&mut self) {
        for term in &mut self.terms {
            term.step.0 += term.pending.0;
            term.step.1 += term.pending.1;
            term.pending = (0.0, 0);
            if let Some(h) = term.head.as_mut() {
                add(&mut h.grad, &h.pending);
                h.pending.iter_mut().for_each(|g| *g = 0.0);
            }
        }
    }

    /// Clear the heads' accumulated gradients (with the model's).
    pub fn zero_grads(&mut self) {
        for h in self.terms.iter_mut().filter_map(|t| t.head.as_mut()) {
            h.grad.iter_mut().for_each(|g| *g = 0.0);
        }
    }

    /// One AdamW update `t` of every live head with the run's rate, decay and accumulation scale, the gradient clipped
    /// on the heads' own norm when the run clips ([`crate::grad_multiplier`]).
    pub fn adamw_step(&mut self, t: u32, lr: f32, wd: f32, adam: crate::Adam, clip: Option<f32>, extra_scale: f32) {
        let sum_sq: f64 = self.terms.iter().filter_map(|t| t.head.as_ref()).flat_map(|h| h.grad.iter()).map(|g| g * g).sum();
        let scale = crate::grad_multiplier(sum_sq, clip, extra_scale);
        for h in self.terms.iter_mut().filter_map(|t| t.head.as_mut()) {
            let mut w: Vec<f32> = h.weight.iter().map(|&x| x as f32).collect();
            let g: Vec<f32> = h.grad.iter().map(|&x| x as f32).collect();
            adam.update_slice(t, lr, wd, scale, &mut w, &mut h.m, &mut h.v, &g);
            h.weight = w.into_iter().map(f64::from).collect();
        }
    }

    /// Every term's report for the step whose micro-steps were committed since [`Self::begin_update`].
    pub fn reports(&self) -> Vec<TermReport> {
        self.terms
            .iter()
            .map(|t| {
                let loss = if t.step.1 > 0 { t.step.0 / t.step.1 as f64 } else { 0.0 };
                TermReport { name: t.spec.term.name(), weight: t.spec.weight, loss, contribution: t.spec.weight * loss, tokens: t.step.1, active: Self::active(&t.spec, self.update), from: t.spec.from, until: t.spec.until }
            })
            .collect()
    }

    /// Every live head's weights and AdamW moments as `<term name>.head.{w,m,v}`, in f32 (the weights are
    /// f32-representable: initialized so and updated through f32), for the exact-resume state.
    pub fn state_tensors(&self) -> Vec<(String, Vec<f32>)> {
        let mut out = Vec::new();
        for t in &self.terms {
            if let Some(h) = &t.head {
                let name = format!("{}.head", t.spec.term.name());
                out.push((format!("{name}.w"), h.weight.iter().map(|&x| x as f32).collect()));
                out.push((format!("{name}.m"), h.m.clone()));
                out.push((format!("{name}.v"), h.v.clone()));
            }
        }
        out
    }

    /// Put back [`Self::state_tensors`] for a run continuing with update `update`: a head whose interval ended before
    /// it is dropped, every other must be in `tensors` with its shape, and nothing else may be.
    pub fn restore_state(&mut self, update: u32, tensors: &[(String, Vec<f32>)]) -> Result<(), String> {
        let mut used = 0;
        for t in &mut self.terms {
            if t.spec.until.is_some_and(|u| update >= u) {
                t.head = None;
                continue;
            }
            let Some(h) = t.head.as_mut() else { continue };
            let name = format!("{}.head", t.spec.term.name());
            let get = |part: &str| tensors.iter().find(|(n, _)| *n == format!("{name}.{part}")).map(|(_, v)| v).filter(|v| v.len() == h.rows * h.cols).ok_or_else(|| format!("the saved state has no {name}.{part} of {} values", h.rows * h.cols));
            let (w, m, v) = (get("w")?, get("m")?, get("v")?);
            h.weight = w.iter().map(|&x| f64::from(x)).collect();
            h.m.clone_from(m);
            h.v.clone_from(v);
            used += 3;
        }
        if used != tensors.len() {
            return Err(format!("the saved state holds {} auxiliary head tensors, this run's live heads {used}", tensors.len()));
        }
        Ok(())
    }

    /// The live auxiliary heads by name (`<term name>.head`) and shape `(rows, cols)`: what a gradient check perturbs.
    pub fn head_names(&self) -> Vec<(String, usize, usize)> {
        self.terms.iter().filter_map(|t| t.head.as_ref().map(|h| (format!("{}.head", t.spec.term.name()), h.rows, h.cols))).collect()
    }

    fn head_mut(&mut self, name: &str) -> Option<&mut AuxHead> {
        self.terms.iter_mut().find(|t| format!("{}.head", t.spec.term.name()) == name).and_then(|t| t.head.as_mut())
    }

    /// A head's weights.
    pub fn read_head(&mut self, name: &str) -> Option<Vec<f64>> {
        self.head_mut(name).map(|h| h.weight.clone())
    }

    /// Overwrite a head's weights (same length).
    pub fn write_head(&mut self, name: &str, w: &[f64]) -> Result<(), String> {
        let h = self.head_mut(name).ok_or_else(|| format!("no auxiliary head {name}"))?;
        if w.len() != h.weight.len() {
            return Err(format!("{name}: {} values for a head of {}", w.len(), h.weight.len()));
        }
        h.weight.copy_from_slice(w);
        Ok(())
    }

    /// A head's accumulated gradient.
    pub fn head_grad(&mut self, name: &str) -> Option<Vec<f64>> {
        self.head_mut(name).map(|h| h.grad.clone())
    }
}

/// A logit term at one position: the position and its row of logits to the term's loss and logit gradient.
type PositionTerm<'a> = &'a dyn Fn(usize, &[f64]) -> (f64, Vec<f64>);

/// `h W^T` over `n` rows.
fn logits_of(hidden: &[f64], head: &[f64], n: usize, d: usize, v: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * v];
    for i in 0..n {
        out[i * v..(i + 1) * v].copy_from_slice(&logits_row(&hidden[i * d..(i + 1) * d], head, v));
    }
    out
}

/// `W h` for one row.
fn logits_row(h: &[f64], head: &[f64], v: usize) -> Vec<f64> {
    math::matvec(head, h, v)
}

/// Fold a row's logit gradient `g` times `scale` into the gradient of its input `h` (`dh += scale g W`) and of the
/// head (`dW += scale g h^T`).
fn fold_logit_grad(g: &[f64], scale: f64, h: &[f64], head: &[f64], dh: &mut [f64], dw: &mut [f64], d: usize) {
    let gs: Vec<f64> = g.iter().map(|x| x * scale).collect();
    add(dh, &math::matvec_t(head, &gs, d));
    math::outer_add(dw, &gs, h);
}

/// [`fold_logit_grad`] for a row whose input `z` is an auxiliary head's output: the head gradient is folded and the
/// gradient of `z` returned.
fn fold_head_grad(g: &[f64], scale: f64, z: &[f64], head: &[f64], dw: &mut [f64], d: usize) -> Vec<f64> {
    let gs: Vec<f64> = g.iter().map(|x| x * scale).collect();
    math::outer_add(dw, &gs, z);
    math::matvec_t(head, &gs, d)
}

fn add(a: &mut [f64], b: &[f64]) {
    a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
}

fn push_residual(out: &mut Vec<(usize, Vec<f64>)>, layer: usize, g: Vec<f64>) {
    match out.iter_mut().find(|(l, _)| *l == layer) {
        Some((_, acc)) => add(acc, &g),
        None => out.push((layer, g)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: ModelShape = ModelShape { n_layers: 2, d_model: 8, vocab: 16, block: 8 };
    const ALL: ObjectiveSupport = ObjectiveSupport { head_terms: true, residual_terms: true, teacher: true };

    #[test]
    fn the_json_form_is_typed_and_refuses_what_it_does_not_know() {
        let spec = ObjectiveSpec::parse(r#"[{"term": "z_loss", "weight": 1e-4}, {"term": {"multi_token": {"offset": 2}}, "weight": 0.3, "until": 50},
            {"term": {"distill": {"temperature": 2.0, "top_k": 4, "tail": "renormalize"}}, "weight": 0.5}]"#)
        .unwrap();
        assert_eq!(spec.terms[1], TermSpec { term: TermKind::MultiToken { offset: 2 }, weight: 0.3, from: 1, until: Some(50) });
        assert!(spec.needs_teacher());
        assert!(ObjectiveSpec::parse(r#"[{"term": "z_loss", "weight": 1, "wieght": 2}]"#).is_err());
        assert!(ObjectiveSpec::parse(r#"[{"term": {"multi_token": {"offset": 2, "depth": 1}}, "weight": 1}]"#).is_err());
        assert!(ObjectiveSpec::parse(r#"[{"term": "telepathy", "weight": 1}]"#).is_err());
    }

    #[test]
    fn a_spec_the_model_cannot_run_is_refused_naming_the_term() {
        let check = |json: &str, support: ObjectiveSupport, teacher: Option<ModelShape>| ObjectiveSpec::parse(json).unwrap().check("m", SHAPE, support, teacher);
        assert!(check(r#"[{"term": "z_loss", "weight": 0.1}]"#, ALL, None).is_ok());
        for (json, why) in [
            (r#"[{"term": "z_loss", "weight": 0}]"#, "weight"),
            (r#"[{"term": "z_loss", "weight": 1, "from": 5, "until": 5}]"#, "empty"),
            (r#"[{"term": "label_smoothing", "weight": 1.0}]"#, "below 1"),
            (r#"[{"term": {"multi_token": {"offset": 1}}, "weight": 1}]"#, "offset"),
            (r#"[{"term": {"multi_token": {"offset": 8}}, "weight": 1}]"#, "offset"),
            (r#"[{"term": {"intermediate_head": {"layer": 2}}, "weight": 1}]"#, "inside"),
            (r#"[{"term": {"distill": {}}, "weight": 1}]"#, "teacher"),
            (r#"[{"term": "z_loss", "weight": 1}, {"term": "z_loss", "weight": 2}]"#, "twice"),
        ] {
            let e = check(json, ALL, None).unwrap_err();
            assert!(e.contains(why), "{json}: {e}");
        }
        let teacher = ModelShape { vocab: 17, ..SHAPE };
        assert!(check(r#"[{"term": {"distill": {}}, "weight": 1}]"#, ALL, Some(teacher)).unwrap_err().contains("vocabulary"));
        assert!(check(r#"[{"term": {"hidden_align": {"layer": 1, "teacher_layer": 3}}, "weight": 1}]"#, ALL, Some(SHAPE)).unwrap_err().contains("teacher_layer"));
        assert!(check(r#"[{"term": "z_loss", "weight": 1}]"#, ALL, Some(SHAPE)).unwrap_err().contains("no objective term reads it"));
        let heads_only = ObjectiveSupport { head_terms: true, ..Default::default() };
        let e = check(r#"[{"term": {"intermediate_head": {"layer": 1}}, "weight": 1}]"#, heads_only, None).unwrap_err();
        assert!(e.contains("intermediate_head@1") && e.contains("does not provide"), "{e}");
    }

    #[test]
    fn a_term_is_active_over_its_interval_and_its_head_is_dropped_after_it() {
        let spec = ObjectiveSpec::parse(r#"[{"term": {"intermediate_head": {"layer": 1}}, "weight": 0.5, "from": 2, "until": 4}]"#).unwrap();
        let mut terms = ObjectiveTerms::new(&spec, SHAPE, None, 1e-6, 1);
        let active: Vec<bool> = (1..=5)
            .map(|t| {
                terms.begin_update(t);
                terms.any_active()
            })
            .collect();
        assert_eq!(active, [false, true, true, false, false]);
        assert!(terms.head_names().is_empty(), "the head is gone once its interval is over");
    }
}
