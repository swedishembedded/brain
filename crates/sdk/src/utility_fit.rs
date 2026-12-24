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
use model::utility::{OwnedBatch, UtilityCost, UtilityOpts, UtilityReport, UtilityTracker, NO_DOCUMENT};
use model::{FitReport, Model};

/// The longest sketch a request may ask for: the projection costs `parameters x sketch_dim` per document.
pub const MAX_SKETCH_DIM: usize = 65_536;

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

impl DocumentUtilityReport {
    /// The report of a measurement `r` over rows of `block` tokens in batches of `rows`, its documents in corpus order.
    pub(crate) fn of(r: UtilityReport, seed: u64, block: u32, rows: u32) -> DocumentUtilityReport {
        let mut documents: Vec<DocumentScore> = r.documents.into_iter().map(|d| DocumentScore { document: d.document as usize, tokens: d.tokens, nll: d.nll, utility: d.utility }).collect();
        documents.sort_by_key(|d| d.document);
        DocumentUtilityReport { documents, target_loss: r.target_loss, target_grad_norm: r.target_grad_norm, sketch_dim: r.sketch_dim, seed, block, rows, cost: r.cost, relative_error_bound: (2.0 / r.sketch_dim as f64).sqrt() }
    }
}

/// The documents `docs` (already read), each encoded with `tok` and followed by the separator, packed into batches of
/// `batch` rows of `block` inputs: each label the next token, labelled with its document's index, a document longer
/// than a row continuing on the next, the last batch filled with unsupervised rows. A token past `vocab` is refused.
pub(crate) fn pack_documents(docs: &[String], tok: &dyn data::tokenizer::Tokenizer, (separator, separator_id): (&str, u32), vocab: usize, batch: usize, block: usize) -> Result<Vec<OwnedBatch>, String> {
    let mut stream: Vec<(u32, u32)> = Vec::new();
    for (d, doc) in docs.iter().enumerate() {
        let ids = data::text_record::encode_documents(tok, std::slice::from_ref(doc), separator, separator_id);
        if let Some(id) = ids.iter().find(|id| **id as usize >= vocab) {
            return Err(format!("document {d} encodes to token {id}, past the model's vocabulary of {vocab}"));
        }
        stream.extend(ids.into_iter().map(|id| (id, d as u32)));
    }
    let mut rows: Vec<(Vec<u32>, Vec<u32>, Vec<u32>)> = Vec::new();
    let mut at = 0;
    while at + 1 < stream.len() {
        let end = (at + block).min(stream.len() - 1);
        let mut row = (vec![0; block], vec![model::IGNORE; block], vec![NO_DOCUMENT; block]);
        for i in 0..end - at {
            row.0[i] = stream[at + i].0;
            row.1[i] = stream[at + i + 1].0;
            row.2[i] = stream[at + i + 1].1;
        }
        rows.push(row);
        at = end;
    }
    Ok(rows
        .chunks(batch)
        .map(|chunk| {
            let mut b = OwnedBatch { tokens: Vec::with_capacity(batch * block), targets: Vec::with_capacity(batch * block), documents: Vec::with_capacity(batch * block) };
            for (t, y, d) in chunk {
                b.tokens.extend(t);
                b.targets.extend(y);
                b.documents.extend(d);
            }
            let missing = (batch - chunk.len()) * block;
            b.tokens.extend(std::iter::repeat_n(0, missing));
            b.targets.extend(std::iter::repeat_n(model::IGNORE, missing));
            b.documents.extend(std::iter::repeat_n(NO_DOCUMENT, missing));
            b
        })
        .collect())
}

/// A measurement handed to an architecture's trainer ([`crate::chat_trainer::ChatEntry::utility`]).
pub(crate) struct UtilityJob {
    pub batches: Vec<OwnedBatch>,
    pub target: Vec<OwnedBatch>,
    pub rows: u32,
    pub block: u32,
    pub opts: UtilityOpts,
}

/// The measurement over whichever model the trainer builds, at its weights as loaded.
pub(crate) struct UtilityFit {
    pub job: UtilityJob,
    pub report: Option<DocumentUtilityReport>,
}

impl ModelFit for UtilityFit {
    fn fit<M: Model>(&mut self, model: M) -> std::io::Result<(FitReport, M)> {
        let job = &self.job;
        let mut tracker = UtilityTracker::new(job.opts).map_err(std::io::Error::other)?;
        let measured = tracker.measure_all(&model, 1, &job.batches, &job.target).map_err(std::io::Error::other)?;
        self.report = Some(DocumentUtilityReport::of(measured, job.opts.seed, job.block, job.rows));
        let report = FitReport { utility: Vec::new(), probes: Vec::new(), emulated_gemm: None, initial_loss: 0.0, final_loss: None, steps_completed: 0, resumed_at: None, interrupted: false, evaluations: Vec::new(), kept_best: None, stopped_early: false, applied_steps: 0, exposure: None, ledger: Default::default(), optimizer_groups: None };
        Ok((report, model))
    }
}
