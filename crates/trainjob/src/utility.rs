// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for measuring what each training document is worth to a model for its
// clients. If your team needs expertise in data valuation and data selection for pretraining then you can procure
// our services by sending an email to info@swedishembedded.com.

//! `document_utility`: each candidate document's loss under a base and the estimated inner product of its gradient
//! with the gradient of a target corpus, through a random sketch ([`brain::DocumentUtility`]), as a job of the
//! service: the measurement an orchestrator takes to choose what a pretraining run sees. The candidates and the target
//! come by digest or blob (JSONL `{"text": ...}` documents); no weight changes and nothing is installed. The report
//! lists every candidate, so the candidate corpus is bounded ([`MAX_DOCUMENTS`]) to keep it within one datagram.

use capability::{ActionResult, ActionSpec, Blob, BlobSpec, Invocation, Media, ParamSpec, ParamType, Progress};
use serde::Deserialize;
use serde_json::json;

use crate::consolidate::allow_cpu_param;
use crate::job::{self, trainer_failure, utf8, JobEnv, Workdir};
use crate::request::{check_attached, DataRefs};

/// The action's name.
pub const ACTION: &str = "document_utility";
/// The most candidate documents one measurement reports.
pub const MAX_DOCUMENTS: usize = 256;
/// The longest separator token named, in bytes.
pub const MAX_SEPARATOR_BYTES: usize = 128;

/// What `document_utility` is.
pub fn spec() -> ActionSpec {
    let count = |name: &str, help: &str, default: u32, min: f64, max: f64| ParamSpec::new(name, ParamType::Int, help).default(json!(default)).min(min).max(max).step(1.0);
    ActionSpec::new(ACTION, "measure each candidate document's loss under a base and the estimated inner product of its gradient with the gradient of a target corpus (a random sketch: no model-sized gradient per document), without changing the base: the report lists every candidate and what the measurement cost")
        .training()
        .cancellable()
        .param(ParamSpec::new("base", ParamType::Str, "the base model, `<vendor>/<repo>` in the server's model store, of an architecture with a full-parameter trainer").required())
        .param(ParamSpec::new("data", ParamType::Str, "JSON document naming the corpora: {\"train\": SRC, \"held_out\": SRC}, the candidate documents and the target corpus, where SRC is {\"digest\": \"<blake3 hex>\"} or {\"blob\": \"dataset\" | \"held_out\"}").required())
        .param(count("rows", "rows per measured batch", 4, 1.0, 64.0))
        .param(count("block", "tokens per row, at most the model's positions", 256, 2.0, capability::bounds::CONTEXT_TOKENS))
        .param(count("sketch_dim", "rows of the gradient sketch: each estimate's standard deviation is at most sqrt(2 / sketch_dim) |g_d| |g_T|", 1024, 1.0, brain::document_utility::MAX_SKETCH_DIM as f64))
        .param(ParamSpec::new("seed", ParamType::Int, "seed of the sketch (random when omitted; the report carries the one used)").min(0.0).max(capability::bounds::EXACT_INTEGER))
        .param(ParamSpec::new("separator", ParamType::Str, "the special token every document is followed by (default `<|endoftext|>`; the vocabulary must hold it)"))
        .param(ParamSpec::new("arch", ParamType::Str, "the base's architecture when its checkpoint does not tell it"))
        .param(allow_cpu_param())
        .input(BlobSpec::new("dataset", Media::Bytes, "the candidate documents (JSONL)"))
        .input(BlobSpec::new("held_out", Media::Bytes, "the target corpus (JSONL)"))
        .output(BlobSpec::new("report", Media::Text, "the report (JSON) when the server has no artifact store"))
}

/// The scalar settings, exactly the params the spec declares.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
    pub base: String,
    pub data: String,
    pub rows: u32,
    pub block: u32,
    pub sketch_dim: u32,
    pub seed: Option<u64>,
    pub separator: Option<String>,
    pub arch: Option<String>,
    pub allow_cpu: bool,
}

/// A request that passed the spec and every check that needs no file and no device.
#[derive(Debug)]
pub struct Request {
    pub params: Params,
    pub data: DataRefs,
}

impl Request {
    /// Reads the validated invocation `inv`: the `data` document must name the candidates (`train`) and the target
    /// (`held_out`) and nothing else.
    pub fn from_invocation(inv: &Invocation) -> Result<Request, String> {
        let params: Params = serde_json::from_value(inv.params.clone()).map_err(|e| format!("{ACTION}: {e}"))?;
        let data = DataRefs::parse(&params.data)?;
        let unsupported: Vec<&str> = [
            (data.held_out_text.is_some(), "held_out_text"),
            (data.monitor.is_some(), "monitor"),
            (data.start_adapter.is_some(), "start_adapter"),
            (!data.replay.is_empty(), "replay"),
            (!data.weighted_replay.is_empty(), "weighted_replay"),
        ]
        .into_iter()
        .filter_map(|(named, name)| named.then_some(name))
        .collect();
        if !unsupported.is_empty() {
            return Err(format!("{ACTION}: {} are not corpora of a utility measurement (it takes the candidates as train and the target as held_out)", unsupported.join(", ")));
        }
        if data.held_out.is_none() {
            return Err(format!("{ACTION}: the data document names no target corpus (held_out)"));
        }
        if let Some(sep) = &params.separator {
            if sep.is_empty() || sep.len() > MAX_SEPARATOR_BYTES {
                return Err(format!("{ACTION}: separator must be 1 to {MAX_SEPARATOR_BYTES} bytes"));
            }
        }
        if let Some(arch) = &params.arch {
            if arch.is_empty() || arch.len() > 32 || !arch.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit()) {
                return Err(format!("{ACTION}: arch is 1 to 32 lowercase letters and digits"));
            }
        }
        check_attached(&data, inv)?;
        Ok(Request { params, data })
    }
}

/// The card bytes a measurement of `request` on the base in `base_dir` reserves: the full-parameter footprint at the
/// tokens of one batch (it takes a backward per document on that build).
pub fn footprint(request: &Request, base_dir: &std::path::Path) -> Result<brain::TrainFootprint, String> {
    let p = &request.params;
    let mut ft = brain::ChatFullFineTune::from_pretrained(utf8(base_dir)?);
    if let Some(arch) = &p.arch {
        ft = ft.arch(arch.as_str());
    }
    ft.footprint(p.block.saturating_mul(p.rows)).map_err(|e| format!("{ACTION}: {e}"))
}

/// Lines of `path` that hold a document (`brain::DocumentUtility` reads one per non-blank line).
fn documents_in(path: &std::path::Path) -> Result<usize, String> {
    use std::io::BufRead;
    let file = std::fs::File::open(path).map_err(|e| format!("{ACTION}: the candidates cannot be read: {e}"))?;
    let mut count = 0;
    for line in std::io::BufReader::new(file).lines() {
        let line = line.map_err(|e| format!("{ACTION}: the candidates cannot be read: {e}"))?;
        count += usize::from(!line.trim().is_empty());
    }
    Ok(count)
}

/// Runs the `document_utility` job `inv` on the device this thread is scoped to. Cancellation is observed before
/// the corpora are staged and before the measurement starts; the measurement itself runs to its end.
pub fn run(env: &JobEnv, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
    inv.cancel.check()?;
    let request = Request::from_invocation(inv)?;
    let p = &request.params;
    let base_dir = job::resolve_base(env.models_dir.as_deref(), &p.base)?;
    let work = Workdir::create(env)?;
    progress(Progress::event(0, 1, json!({"type": "stage", "stage": "staging the corpora", "phase": crate::observe::STAGING})));
    let staged = job::stage(&request.data, &inv.blobs, env.store.as_ref(), &work)?;
    let target = staged.held_out.as_ref().ok_or("document_utility: no target corpus was staged")?;
    let documents = documents_in(&staged.train)?;
    if documents == 0 || documents > MAX_DOCUMENTS {
        return Err(format!("{ACTION}: the candidates hold {documents} documents; a measurement takes 1 to {MAX_DOCUMENTS}"));
    }
    inv.cancel.check()?;
    let mut run = brain::DocumentUtility::from_pretrained(utf8(&base_dir)?).placed(true).corpus(&staged.train).target(target).rows(p.rows).block(p.block).sketch_dim(p.sketch_dim as usize);
    if let Some(seed) = p.seed {
        run = run.seed(seed);
    }
    if let Some(sep) = &p.separator {
        run = run.separator(sep.as_str());
    }
    if let Some(arch) = &p.arch {
        run = run.arch(arch.as_str());
    }
    progress(Progress::event(0, 1, json!({"type": "stage", "stage": "loading the base and measuring", "phase": crate::observe::MODEL_LOAD})));
    let measured = run.run().map_err(trainer_failure)?;
    let report = report(&measured);
    work.ensure_within_quota()?;
    let mut outcome = capability::Outcome::new();
    if env.store.is_none() {
        outcome = outcome.blob("report", Blob::new(Media::Text, report.to_string().into_bytes()));
    }
    outcome.outputs = report;
    Ok(outcome)
}

/// The report of a measurement: every candidate's loss and utility, the target's loss, the sketch and the cost.
pub(crate) fn report(m: &brain::DocumentUtilityReport) -> serde_json::Value {
    json!({
        "status": "completed",
        "objective": "document_utility",
        "documents": m.documents,
        "target_loss": m.target_loss,
        "target_grad_norm": m.target_grad_norm,
        "sketch_dim": m.sketch_dim,
        "relative_error_bound": m.relative_error_bound,
        "seed": m.seed,
        "rows": m.rows,
        "block": m.block,
        "cost": m.cost,
    })
}
