// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for measuring what a language model learns while it pretrains, as a served
// job an orchestrator compares checkpoints with, for its clients. If your team needs expertise in mechanistic
// measurement of foundation models then you can procure our services by sending an email to info@swedishembedded.com.

//! `probe`: one mechanistic probe pass over a base ([`brain::MechanisticProbing`]): per head the attention entropy,
//! previous-token, self, first-token and distance summaries and the induction score; per residual boundary the
//! logit-lens loss, activation statistics and linear CKA with the boundary before (and with a `reference` base's same
//! boundary on the same positions); per layer the MLP activations' statistics; the per-layer gradient norms; every
//! linear's spectrum; expert utilization for a model with experts; and what each part cost. The definitions are
//! `model::probes`'. Nothing trains and nothing is installed; the whole report rides the result.
//!
//! Bounded at [`MAX_TEXTS`] probe texts (each its first `block` positions), [`MAX_INDUCTION_ROWS`] induction rows and
//! a block of at most [`MAX_BLOCK`] positions: the attention summaries are `O(heads block^2)` host work per row and
//! layer. A corpus past a bound is refused by name, never cut.

use capability::{ActionResult, ActionSpec, BlobSpec, Invocation, Media, ParamSpec, ParamType, Progress};
use serde::Deserialize;
use serde_json::json;

use crate::consolidate::allow_cpu_param;
use crate::job::{self, bring, trainer_failure, utf8, JobEnv, Workdir};
use crate::request::{Source, SourceDoc};

/// The action's name.
pub const ACTION: &str = "probe";
/// The most probe texts one job takes.
pub const MAX_TEXTS: usize = 64;
/// The most induction rows one job takes.
pub const MAX_INDUCTION_ROWS: u32 = 64;
/// The longest row one job probes.
pub const MAX_BLOCK: u32 = 1024;

/// What `probe` is.
pub fn spec() -> ActionSpec {
    ActionSpec::new(ACTION, "a mechanistic probe pass over a base: attention entropy and pattern summaries and the induction score per head, logit-lens loss, activation statistics and linear CKA per residual boundary (and against a reference base), MLP activation statistics, per-layer gradient norms, every linear's spectrum and expert utilization, with what each part cost; nothing trains")
        .training()
        .cancellable()
        .param(ParamSpec::new("base", ParamType::Str, "the model probed, `<vendor>/<repo>` in the server's model store, of an architecture with a full-parameter trainer whose model offers probe seams").required())
        .param(ParamSpec::new("data", ParamType::Str, "JSON document naming the probe texts: {\"texts\": SRC} where SRC is {\"digest\": \"<blake3 hex>\"} or {\"blob\": \"texts\"}; JSONL, one {\"text\", \"domain\"?} record a line").required())
        .param(ParamSpec::new("reference", ParamType::Str, "another model of the base's architecture in the model store, probed on the same positions first: each boundary's linear CKA against it"))
        .param(ParamSpec::new("block", ParamType::Int, "positions per row (default the smaller of 256 and the model's positions); each text's first block positions").min(4.0).max(f64::from(MAX_BLOCK)).step(1.0))
        .param(ParamSpec::new("rows", ParamType::Int, "rows per forward").default(json!(4)).min(1.0).max(64.0).step(1.0))
        .param(ParamSpec::new("induction_rows", ParamType::Int, "rows of the induction set (a random sequence repeated once); 0 measures no induction score").default(json!(4)).min(0.0).max(f64::from(MAX_INDUCTION_ROWS)).step(1.0))
        .param(ParamSpec::new("seed", ParamType::Int, "the seed the induction set is drawn from (default a random one, reported)").min(0.0).max(capability::bounds::EXACT_INTEGER))
        .param(ParamSpec::new("gradients", ParamType::Bool, "measure the per-layer gradient norms (one forward and backward per text batch)").default(json!(true)))
        .param(ParamSpec::new("spectra", ParamType::Bool, "measure every linear's singular values").default(json!(true)))
        .param(ParamSpec::new("cka_tokens", ParamType::Int, "real text positions CKA is measured over; 0 measures none").default(json!(model::probes::DEFAULT_CKA_TOKENS)).min(0.0).max(model::probes::MAX_CKA_TOKENS as f64).step(1.0))
        .param(ParamSpec::new("separator", ParamType::Str, "the special token every text is preceded by (default the vocabulary's document separator)"))
        .param(ParamSpec::new("arch", ParamType::Str, "the base's architecture when its checkpoint does not tell it"))
        .param(allow_cpu_param())
        .input(BlobSpec::new("texts", Media::Bytes, "the probe texts (JSONL), instead of a digest"))
}

/// The scalar settings, exactly the params the spec declares.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
    pub base: String,
    pub data: String,
    pub reference: Option<String>,
    pub block: Option<u32>,
    pub rows: u32,
    pub induction_rows: u32,
    pub seed: Option<u64>,
    pub gradients: bool,
    pub spectra: bool,
    pub cka_tokens: usize,
    pub separator: Option<String>,
    pub arch: Option<String>,
    pub allow_cpu: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DataDoc {
    texts: SourceDoc,
}

/// A request that passed the spec and every check that needs no file and no device.
#[derive(Debug)]
pub struct Request {
    pub params: Params,
    pub texts: Source,
}

impl Request {
    /// Reads the validated invocation `inv`: a bounded `data` document naming the texts once, by digest or as the blob
    /// `texts`, and a separator of the size a token has.
    pub fn from_invocation(inv: &Invocation) -> Result<Request, String> {
        let params: Params = serde_json::from_value(inv.params.clone()).map_err(|e| format!("{ACTION}: {e}"))?;
        if params.data.len() > crate::request::MAX_DATA_DOCUMENT_BYTES {
            return Err(format!("{ACTION}: data: the document is {} bytes; at most {} are accepted", params.data.len(), crate::request::MAX_DATA_DOCUMENT_BYTES));
        }
        let doc: DataDoc = serde_json::from_str(&params.data).map_err(|e| format!("{ACTION}: data: {e}"))?;
        let texts = doc.texts.resolve("texts").map_err(|e| format!("{ACTION}: {e}"))?;
        match &texts {
            Source::Blob(name) if name != "texts" => return Err(format!("{ACTION}: data: \"{name}\" is not an input of this action (inputs: texts)")),
            Source::Blob(name) if !inv.blobs.contains_key(name) => return Err(format!("{ACTION}: the input blob \"{name}\" is not attached")),
            _ => {}
        }
        if let Some(extra) = inv.blobs.keys().find(|k| !matches!(&texts, Source::Blob(n) if n == *k)) {
            return Err(format!("{ACTION}: the input blob \"{extra}\" is attached but the data document does not use it"));
        }
        if let Some(sep) = &params.separator {
            if sep.is_empty() || sep.len() > crate::request::MAX_SEPARATOR_BYTES {
                return Err(format!("{ACTION}: separator must be 1 to {} bytes", crate::request::MAX_SEPARATOR_BYTES));
            }
        }
        Ok(Request { params, texts })
    }

    /// The digests the request names.
    pub fn digests(&self) -> Vec<crate::store::Digest> {
        match &self.texts {
            Source::Digest(d) => vec![*d],
            Source::Blob(_) => Vec::new(),
        }
    }

    /// The SDK probe pass over the base in `base_dir` (against the reference in `reference_dir`), every setting applied.
    pub fn probing(&self, base_dir: &std::path::Path, reference_dir: Option<&std::path::Path>) -> Result<brain::MechanisticProbing, String> {
        let p = &self.params;
        let mut probing = brain::MechanisticProbing::from_pretrained(utf8(base_dir)?).rows(p.rows).induction_rows(p.induction_rows).gradients(p.gradients).spectra(p.spectra).cka_tokens(p.cka_tokens).placed(true);
        if let Some(dir) = reference_dir {
            probing = probing.reference(utf8(dir)?);
        }
        if let Some(block) = p.block {
            probing = probing.block(block);
        }
        if let Some(seed) = p.seed {
            probing = probing.seed(seed);
        }
        if let Some(sep) = &p.separator {
            probing = probing.separator(sep.as_str());
        }
        if let Some(arch) = &p.arch {
            probing = probing.arch(arch.as_str());
        }
        Ok(probing)
    }
}

/// The texts of the staged JSONL file `path`, counted against [`MAX_TEXTS`] before anything is encoded.
fn check_count(path: &std::path::Path) -> Result<(), String> {
    use std::io::BufRead;
    let file = std::fs::File::open(path).map_err(|e| format!("{ACTION}: reading the texts: {e}"))?;
    let mut count = 0usize;
    for line in std::io::BufReader::new(file).lines() {
        let line = line.map_err(|e| format!("{ACTION}: reading the texts: {e}"))?;
        if !line.trim().is_empty() {
            count += 1;
            if count > MAX_TEXTS {
                return Err(format!("{ACTION}: the probe set holds more than {MAX_TEXTS} texts; probe a sample"));
            }
        }
    }
    Ok(())
}

/// The report of `measured`.
pub fn report_of(measured: &brain::MechanisticReport) -> Result<serde_json::Value, String> {
    let probe = serde_json::to_value(&measured.report).map_err(|e| format!("{ACTION}: the report: {e}"))?;
    Ok(json!({"status": "completed", "arch": measured.arch, "base_digest": measured.base_digest, "reference_digest": measured.reference_digest, "block": measured.block, "rows": measured.rows, "seed": measured.seed, "texts": measured.texts, "probe": probe}))
}

/// Runs the `probe` job `inv`.
pub fn run(env: &JobEnv, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
    inv.cancel.check()?;
    let request = Request::from_invocation(inv)?;
    let p = &request.params;
    let base_dir = job::resolve_base(env.models_dir.as_deref(), &p.base)?;
    let reference_dir = p.reference.as_deref().map(|r| job::resolve_base(env.models_dir.as_deref(), r)).transpose()?;
    let work = Workdir::create(env)?;
    progress(Progress::event(0, 1, json!({"type": "stage", "stage": "staging the probe texts", "phase": crate::observe::STAGING})));
    let staged = work.path().join("texts.jsonl");
    bring(&request.texts, &inv.blobs, env.store.as_ref(), work.staging(), &staged)?;
    check_count(&staged)?;
    inv.cancel.check()?;
    progress(Progress::event(0, 1, json!({"type": "stage", "stage": "loading the base and probing", "phase": crate::observe::MODEL_LOAD})));
    let measured = request.probing(&base_dir, reference_dir.as_deref())?.texts(&staged).run().map_err(trainer_failure)?;
    let mut outcome = capability::Outcome::new();
    outcome.outputs = report_of(&measured)?;
    Ok(outcome)
}
