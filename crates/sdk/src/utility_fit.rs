// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for measuring what each training document is worth to a model for its
// clients. If your team needs expertise in data valuation and data selection for pretraining then you can procure
// our services by sending an email to info@swedishembedded.com.

//! The trainer-side half of [`crate::DocumentUtility`]: the measurement as a visit of whichever model an
//! architecture's full-parameter trainer builds ([`UtilityFit`]), and the records it produces. Kept apart from the
//! pipeline so the architecture table ([`crate::chat_trainer`]) needs nothing of the pipeline.

use model::finetune::ModelFit;
use model::utility::{DocumentBatch, UtilityCost, UtilityOpts, UtilityTracker, NO_DOCUMENT};
use model::{FitReport, Model};

/// One document's measurement.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct DocumentScore {
    /// The document's 0-based line in the corpus.
    pub document: usize,
    /// Its supervised tokens (its own tokens and the separator after it).
    pub tokens: u32,
    /// The summed negative log-probability of its tokens.
    pub nll: f64,
    /// The estimate of `<g_d, g_T>`: positive when a step on the document lowers the target loss to first order.
    pub utility: f64,
}

/// What a measurement found and cost.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct DocumentUtilityReport {
    pub documents: Vec<DocumentScore>,
    /// The target corpus's mean loss per token, and the norm of its sketched gradient.
    pub target_loss: f64,
    pub target_grad_norm: f64,
    pub sketch_dim: usize,
    pub seed: u64,
    pub block: u32,
    pub rows: u32,
    /// Forwards, backwards, projected values and seconds, summed over the batches.
    pub cost: UtilityCost,
    /// The standard deviation bound of each utility estimate relative to `|g_d| |g_T|`: `sqrt(2 / sketch_dim)`.
    pub relative_error_bound: f64,
}

/// One row of `block + 1` tokens and the document each position's label belongs to.
pub(crate) struct PackedRow {
    pub tokens: Vec<u32>,
    pub targets: Vec<u32>,
    pub documents: Vec<u32>,
}

/// A measurement handed to an architecture's trainer ([`crate::chat_trainer::ChatEntry::utility`]).
pub(crate) struct UtilityJob<'a> {
    pub rows: &'a [PackedRow],
    pub target: &'a [PackedRow],
    pub batch: usize,
    pub block: usize,
    pub opts: UtilityOpts,
}

/// The measurement over whichever model the trainer builds: the target sketch once, then each batch of rows.
pub(crate) struct UtilityFit<'a> {
    pub job: UtilityJob<'a>,
    pub report: Option<DocumentUtilityReport>,
}

/// `batch` rows of `rows` from `at` as one flat batch, short batches filled with unsupervised rows.
fn flatten(rows: &[PackedRow], at: usize, batch: usize, block: usize) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let (mut t, mut y, mut d) = (Vec::with_capacity(batch * block), Vec::with_capacity(batch * block), Vec::with_capacity(batch * block));
    for r in at..at + batch {
        match rows.get(r) {
            Some(row) => {
                t.extend(&row.tokens);
                y.extend(&row.targets);
                d.extend(&row.documents);
            }
            None => {
                t.extend(std::iter::repeat_n(0, block));
                y.extend(std::iter::repeat_n(model::IGNORE, block));
                d.extend(std::iter::repeat_n(NO_DOCUMENT, block));
            }
        }
    }
    (t, y, d)
}

impl ModelFit for UtilityFit<'_> {
    fn fit<M: Model>(&mut self, model: M) -> std::io::Result<(FitReport, M)> {
        let UtilityJob { rows, target, batch, block, opts } = &self.job;
        let mut tracker = UtilityTracker::new(*opts).map_err(std::io::Error::other)?;
        let targets: Vec<_> = (0..target.len()).step_by(*batch).map(|at| flatten(target, at, *batch, *block)).collect();
        let target_batches: Vec<DocumentBatch<'_>> = targets.iter().map(|(t, y, d)| DocumentBatch { tokens: t, targets: y, documents: d }).collect();
        let mut documents: Vec<DocumentScore> = Vec::new();
        let mut cost = UtilityCost::default();
        let (mut target_loss, mut target_grad_norm) = (0.0, 0.0);
        for (k, at) in (0..rows.len()).step_by(*batch).enumerate() {
            let (t, y, d) = flatten(rows, at, *batch, *block);
            // One update: the target sketch is taken at the first batch and kept, the weights never moving.
            let report = tracker.measure(&model, 1, &DocumentBatch { tokens: &t, targets: &y, documents: &d }, if k == 0 { &target_batches } else { &[] }).map_err(std::io::Error::other)?;
            (target_loss, target_grad_norm) = (report.target_loss, report.target_grad_norm);
            cost.forwards += report.cost.forwards;
            cost.backwards += report.cost.backwards;
            cost.projected += report.cost.projected;
            cost.seconds += report.cost.seconds;
            for m in report.documents {
                let id = m.document as usize;
                match documents.iter_mut().find(|s| s.document == id) {
                    Some(s) => {
                        s.tokens += m.tokens;
                        s.nll += m.nll;
                        s.utility += m.utility;
                    }
                    None => documents.push(DocumentScore { document: id, tokens: m.tokens, nll: m.nll, utility: m.utility }),
                }
            }
        }
        documents.sort_by_key(|s| s.document);
        self.report = Some(DocumentUtilityReport { documents, target_loss, target_grad_norm, sketch_dim: opts.sketch_dim, seed: opts.seed, block: *block as u32, rows: *batch as u32, cost, relative_error_bound: 0.0 });
        let report = FitReport { emulated_gemm: None, initial_loss: 0.0, final_loss: None, steps_completed: 0, resumed_at: None, interrupted: false, evaluations: Vec::new(), kept_best: None, stopped_early: false, applied_steps: 0, exposure: None, ledger: Default::default() };
        Ok((report, model))
    }
}
