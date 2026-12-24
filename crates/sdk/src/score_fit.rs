// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for scoring texts through a model's own training forward for its clients.
// If your team needs expertise in evaluating language models on held-out text then you can procure our services by
// sending an email to info@swedishembedded.com.

//! The forward-only measurement [`crate::TextScoring`] runs through a family's full-parameter build: a leaf the
//! trainer table ([`crate::chat_trainer`]) reaches without depending on the pipeline above it.

use model::finetune::ModelFit;
use model::{FitReport, Model};

/// The forwards of [`crate::TextScoring`] over whichever model the trainer builds: one per batch, its per-token
/// log-probabilities read off the training build's own forward; no backward, no step.
pub(crate) struct ScoreFit<'a> {
    pub batches: &'a [(Vec<u32>, Vec<u32>)],
    pub logprobs: Vec<Vec<f32>>,
}

impl ModelFit for ScoreFit<'_> {
    fn fit<M: Model>(&mut self, model: M) -> std::io::Result<(FitReport, M)> {
        for (tokens, targets) in self.batches {
            model.set_batch(model::Batch::Lm { tokens, targets });
            model.forward();
            let read = model.token_objectives().ok_or_else(|| std::io::Error::new(std::io::ErrorKind::Unsupported, "this architecture's trainer reads out no per-token log-probabilities"))?;
            self.logprobs.push(read.batch_token_logprobs());
        }
        let report = FitReport { utility: Vec::new(), probes: Vec::new(), emulated_gemm: None, initial_loss: 0.0, final_loss: None, steps_completed: 0, resumed_at: None, interrupted: false, evaluations: Vec::new(), kept_best: None, stopped_early: false, applied_steps: 0, exposure: None, ledger: Default::default(), optimizer_groups: None };
        Ok((report, model))
    }
}
