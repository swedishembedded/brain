// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for seeing what a language model learns while it pretrains for its
// clients. If your team needs expertise in mechanistic measurement of foundation models then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The probe pass [`crate::MechanisticProbing`] runs through a family's full-parameter build: a leaf the trainer table
//! ([`crate::chat_trainer`]) reaches without depending on the pipeline above it.

use model::finetune::ModelFit;
use model::probes::{ProbeOpts, ProbeReport, ProbeSet, RepresentationSketch};
use model::{FitReport, Model};

/// One probe pass of a set over whichever model the trainer builds; no step.
pub(crate) struct ProbeFit<'a> {
    pub set: &'a ProbeSet,
    pub opts: ProbeOpts,
    pub reference: Option<&'a RepresentationSketch>,
    pub measured: Option<(ProbeReport, RepresentationSketch)>,
}

impl ModelFit for ProbeFit<'_> {
    fn fit<M: Model>(&mut self, model: M) -> std::io::Result<(FitReport, M)> {
        let measured = model::probes::measure(&model, self.set, &self.opts, self.reference).map_err(|e| std::io::Error::new(std::io::ErrorKind::Unsupported, e))?;
        self.measured = Some(measured);
        let report = FitReport { utility: Vec::new(), probes: Vec::new(), emulated_gemm: None, initial_loss: 0.0, final_loss: None, steps_completed: 0, resumed_at: None, interrupted: false, evaluations: Vec::new(), kept_best: None, stopped_early: false, applied_steps: 0, exposure: None, ledger: Default::default(), optimizer_groups: None };
        Ok((report, model))
    }
}
