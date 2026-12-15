// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for evaluating a freshly trained checkpoint on the server that trained it,
// without a restart, for its clients. If your team needs expertise in training and serving on shared accelerators then
// you can procure our services by sending an email to info@swedishembedded.com.

//! Serving what a job installed: the running server's executor and store supplier, handed to the training workload
//! once they exist, through which every installation becomes a model the server lists and loads on demand.

use std::sync::{Arc, OnceLock};

use capability::CancelToken;
use residency::{Executor, ModelSupplier};

/// Where a job hands a checkpoint it installed, to be served by the running server: its executor and the supplier
/// that serves what is in its model store. The workload is built before the executor that runs it exists, so the
/// server fills the slot once it does ([`InstalledServing::fill`]); a server whose slot stays empty serves an
/// installation from its next start (or on the first request, through the supplier its surfaces ask).
#[derive(Clone, Default)]
pub struct InstalledServing(Arc<OnceLock<(Executor, Arc<dyn ModelSupplier>)>>);

impl std::fmt::Debug for InstalledServing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0.get().is_some() { "InstalledServing(filled)" } else { "InstalledServing(empty)" })
    }
}

impl InstalledServing {
    /// Serve what jobs install through `supplier` on `executor`; a slot is filled once.
    pub fn fill(&self, executor: Executor, supplier: Arc<dyn ModelSupplier>) -> Result<(), String> {
        self.0.set((executor, supplier)).map_err(|_| "the training workload's installed-model serving is set already".to_string())
    }

    /// Serve `model`, a checkpoint just installed in the model store, on the running server: registered through the
    /// supplier (the store's own open checks, the same build and servability check as a model found at start), listed
    /// from the call's return and loaded on its first request within the server's memory budget. Whether it is
    /// served; why not is the server's log, not the caller's (it may name the server's files).
    pub(crate) fn serve(&self, model: &str) -> bool {
        let Some((executor, supplier)) = self.0.get() else { return false };
        // An installation is never undone for a caller that hung up: the model is served whoever asked.
        match executor.ensure_model(model, supplier, &mut |_, _, _| {}, &CancelToken::default()) {
            Ok(()) => executor.manifests().iter().any(|m| m.model == model),
            Err(e) => {
                residency::log::warn(&format!("train: installed {model}, which this server does not serve until it can: {e}"));
                false
            }
        }
    }
}
