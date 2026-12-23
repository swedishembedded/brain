// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for accounting for the compute a
// training run spends - every operation priced, classified and tied to the
// hardware it ran on - for its clients. If your team needs expertise in
// measuring what pretraining costs and where its time goes then you can procure
// our services by sending an email to info@swedishembedded.com.

//! The operation ledger of a full-parameter run: the floating-point work of each kind of operation it did (forward,
//! backward, optimizer, recomputation, evaluation, diagnostics), each figure classified by how it was obtained, and
//! the identity of the hardware it ran on.
//!
//! A figure is `calculated` when it is the architecture's exact pricing of the kernels the operation dispatches
//! (`modelcost`'s training pricer, every kernel covered), `estimated` when it follows from a stated rule or the
//! pricing leaves kernels without a cost formula (their work is then missing from it), and `unknown` (with a `null`
//! figure, never 0) when nothing prices it. `measured` is reserved for a hardware counter, which no backend reports
//! to a run today.

use std::path::Path;

/// Floating-point operations an AdamW update costs per parameter: the two moment updates, their bias corrections,
/// the square root, the division, the decoupled weight decay and the step (an operation count, not a kernel's).
const ADAMW_FLOPS_PER_PARAM: u64 = 12;

/// What a run's work is priced from: the per-row cost of the architecture's training build (when it has a pricer)
/// and the parameter count.
pub(crate) struct Pricing {
    /// The forward and backward of one row of the run's block, or why there is none.
    per_row: Result<modelcost::TrainCost, String>,
    params: u64,
}

impl Pricing {
    /// The pricing of `arch`'s training build over rows of `block` tokens of the checkpoint `open` with `params`
    /// parameters. Never fails the run: what cannot be priced is reported unknown with its reason.
    pub(crate) fn of(arch: &str, open: &Path, block: u32, params: u64) -> Pricing {
        let per_row = match modelcost::train_pricer(arch) {
            None => Err(format!("{arch} has no training pricer")),
            Some(price) => config_of(open).and_then(|config| price(&config, block)),
        };
        Pricing { per_row, params }
    }

    /// The priced work of one step that computed `work.computed_tokens` in rows of `block`: the forward and backward
    /// of its rows, their replayed forwards when `recompute`, and its AdamW update when it `applied` one; `None` when
    /// the architecture has no training pricer (the step's work is then unknown, never 0). Summed over a run's steps it
    /// is the trained work of [`Self::ledger`].
    pub(crate) fn step_flops(&self, work: &model::StepWork, block: u32, applied: bool, recompute: bool) -> Option<u64> {
        let cost = self.per_row.as_ref().ok()?;
        let rows = work.computed_tokens / u64::from(block.max(1));
        let replay = if recompute { cost.forward.flops } else { 0 };
        let optimizer = if applied { self.params.saturating_mul(ADAMW_FLOPS_PER_PARAM) } else { 0 };
        Some(rows.saturating_mul(cost.forward.flops + cost.backward.flops + replay).saturating_add(optimizer))
    }

    /// The ledger of a run that forwarded `forwarded_tokens` training tokens in rows of `block`, applied `applied`
    /// updates, scored `eval_rows` held-out rows, and replayed every layer's forward before its backward when
    /// `recompute`.
    pub(crate) fn ledger(&self, forwarded_tokens: u64, block: u32, applied: u32, eval_rows: u64, recompute: bool) -> serde_json::Value {
        let rows = forwarded_tokens / u64::from(block.max(1));
        let priced = |pick: fn(&modelcost::TrainCost) -> modelcost::CostSummary, times: u64| match &self.per_row {
            Ok(cost) => {
                let summary = pick(cost);
                let class = if summary.coverage >= 1.0 { "calculated" } else { "estimated" };
                serde_json::json!({"flops": summary.flops.saturating_mul(times), "classification": class, "coverage": summary.coverage, "basis": "the architecture's training pricer, per row"})
            }
            Err(why) => serde_json::json!({"flops": null, "classification": "unknown", "basis": why}),
        };
        let forward = priced(|c| c.forward, rows);
        let backward = priced(|c| c.backward, rows);
        let recomputed = match recompute {
            true => {
                let mut replay = priced(|c| c.forward, rows);
                if replay["flops"].is_u64() {
                    replay["classification"] = serde_json::json!("estimated");
                    replay["basis"] = serde_json::json!("one more forward of every trained row (activations=recompute)");
                }
                replay
            }
            false => serde_json::json!({"flops": 0, "classification": "calculated", "basis": "the backward keeps every activation; nothing is recomputed"}),
        };
        let six_nd = 6u64.saturating_mul(self.params).saturating_mul(forwarded_tokens);
        let trained = forward["flops"].as_u64().zip(backward["flops"].as_u64()).map(|(f, b)| f + b);
        serde_json::json!({
            "forward": forward,
            "backward": backward,
            "optimizer": {"flops": u64::from(applied).saturating_mul(self.params).saturating_mul(ADAMW_FLOPS_PER_PARAM), "classification": "estimated", "basis": format!("{ADAMW_FLOPS_PER_PARAM} operations per parameter per applied AdamW update")},
            "recompute": recomputed,
            "evaluation": priced(|c| c.forward, eval_rows),
            "diagnostics": {"flops": 0, "classification": "calculated", "basis": "the run computes no diagnostics"},
            "six_nd": {"flops": six_nd, "params": self.params, "tokens": forwarded_tokens, "ratio": trained.filter(|_| six_nd > 0).map(|t| t as f64 / six_nd as f64)},
        })
    }
}

impl Pricing {
    /// The training work of the first `applied` updates that forwarded `forwarded_tokens` tokens in rows of `block`:
    /// forward, backward, recomputation and optimizer, as [`Self::ledger`] prices them; `None` when the architecture's
    /// training build has no pricer. What a milestone checkpoint reports as the FLOPs spent to reach it (evaluation
    /// excluded).
    pub(crate) fn training_flops(&self, forwarded_tokens: u64, block: u32, applied: u32, recompute: bool) -> Option<u64> {
        let ledger = self.ledger(forwarded_tokens, block, applied, 0, recompute);
        ["forward", "backward", "recompute", "optimizer"].iter().map(|kind| ledger[*kind]["flops"].as_u64()).sum()
    }
}

/// The configuration of the checkpoint `open`: its directory's `config.json`, or the config its weights file embeds.
fn config_of(open: &Path) -> Result<serde_json::Value, String> {
    if open.is_dir() {
        let path = open.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        return serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()));
    }
    let path = open.to_str().ok_or_else(|| format!("{}: not a UTF-8 path", open.display()))?;
    Ok(checkpoint::weightio::WeightReader::open(path).map_err(|e| format!("{path}: {e}"))?.config())
}

/// The hardware and software a run ran on, as `brain perf` records it for a result, without the working tree's
/// commit (a served run's working directory is not the build's).
pub(crate) fn hardware(device_requested: &str) -> serde_json::Value {
    let mut env = perf::env::Env::capture(device_requested).to_json();
    if let Some(fields) = env.as_object_mut() {
        for key in ["commit", "dirty", "flags"] {
            fields.remove(key);
        }
    }
    env
}
