// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for scoring language models on held-out text as a served job, so an
// orchestrator compares models in bits per byte without linking the engine, for its clients. If your team needs
// expertise in evaluating pretrained models on shared accelerators then you can procure our services by sending an
// email to info@swedishembedded.com.

//! `score_text`: the per-token log-probabilities a base gives each text of a JSONL corpus (`{"text", "domain"?}` a
//! line), as a job of the service ([`brain::TextScoring`]): every text's source digest, domain, token count, UTF-8
//! bytes and negative log-likelihood, and the totals per domain, in the report; with `per_token`, each text's token ids
//! and log-probabilities in `scores.json` (`brain.text-scores/v1`), published to the artifact store and listed in
//! `files` (or returned as the output blob `scores` by a server without one). Nothing trains and nothing is installed.
//!
//! The texts are bounded at [`MAX_TEXTS`] (the report lists each, and rides one datagram) and at [`MAX_TOKENS`] tokens
//! in all (the forwards the job costs); a corpus past either is refused by name, never cut.

use capability::{ActionResult, ActionSpec, Blob, BlobSpec, Invocation, Media, ParamSpec, ParamType, Progress};
use serde::Deserialize;
use serde_json::json;

use crate::consolidate::allow_cpu_param;
use crate::job::{self, bring, store_failure, trainer_failure, utf8, JobEnv, Workdir};
use crate::request::{Source, SourceDoc};

/// The action's name.
pub const ACTION: &str = "score_text";
/// The most texts one job scores.
pub const MAX_TEXTS: usize = 256;
/// The most tokens one job scores, every text's together.
pub const MAX_TOKENS: usize = 1 << 20;
/// The format of `scores.json`.
pub const SCORES_FORMAT: &str = "brain.text-scores/v1";
/// The name `scores.json` is listed under.
pub const SCORES_FILE: &str = "scores.json";

/// What `score_text` is.
pub fn spec() -> ActionSpec {
    ActionSpec::new(ACTION, "score texts under a base: each text's per-token log-probabilities (natural log) with its source digest, domain, token count and UTF-8 bytes, so bits per byte compare models with different tokenizers; the totals per domain in the report, the per-token values in scores.json (per_token)")
        .training()
        .cancellable()
        .param(ParamSpec::new("base", ParamType::Str, "the model scored, `<vendor>/<repo>` in the server's model store, of an architecture with a full-parameter trainer").required())
        .param(ParamSpec::new("data", ParamType::Str, "JSON document naming the texts: {\"texts\": SRC} where SRC is {\"digest\": \"<blake3 hex>\"} or {\"blob\": \"texts\"}; JSONL, one {\"text\", \"domain\"?} record a line").required())
        .param(ParamSpec::new("per_token", ParamType::Bool, "also return each text's token ids and log-probabilities (scores.json)").default(json!(false)))
        .param(ParamSpec::new("block", ParamType::Int, "positions per scoring window (default the smaller of 1024 and the model's positions); a longer text is scored in consecutive windows, every token once").min(2.0).max(capability::bounds::CONTEXT_TOKENS).step(1.0))
        .param(ParamSpec::new("rows", ParamType::Int, "windows per forward").default(json!(4)).min(1.0).max(256.0).step(1.0))
        .param(ParamSpec::new("separator", ParamType::Str, "the special token every text is preceded by, as context only (default the vocabulary's document separator)"))
        .param(ParamSpec::new("arch", ParamType::Str, "the base's architecture when its checkpoint does not tell it"))
        .param(allow_cpu_param())
        .input(BlobSpec::new("texts", Media::Bytes, "the texts (JSONL), instead of a digest"))
        .output(BlobSpec::new("scores", Media::Text, "scores.json when the server has no artifact store to publish it to"))
}

/// The scalar settings, exactly the params the spec declares.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
    pub base: String,
    pub data: String,
    pub per_token: bool,
    pub block: Option<u32>,
    pub rows: u32,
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

    /// The SDK scoring of the base in `base_dir`, every setting applied.
    pub fn scoring(&self, base_dir: &std::path::Path) -> Result<brain::TextScoring, String> {
        let p = &self.params;
        let mut scoring = brain::TextScoring::from_pretrained(utf8(base_dir)?).rows(p.rows).placed(true);
        if let Some(block) = p.block {
            scoring = scoring.block(block);
        }
        if let Some(sep) = &p.separator {
            scoring = scoring.separator(sep.as_str());
        }
        if let Some(arch) = &p.arch {
            scoring = scoring.arch(arch.as_str());
        }
        Ok(scoring)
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
                return Err(format!("{ACTION}: the corpus holds more than {MAX_TEXTS} texts; score it in parts"));
            }
        }
    }
    Ok(())
}

/// The report of `scores`: each text's totals, the totals per domain, and with `per_token` the document of
/// `scores.json`.
pub fn report_of(scores: &brain::TextScores) -> (serde_json::Value, serde_json::Value) {
    let texts: Vec<serde_json::Value> = scores.texts.iter().map(|t| json!({"source": t.source, "domain": t.domain, "tokens": t.token_ids.len(), "bytes": t.bytes, "nll": t.nll()})).collect();
    let domains: serde_json::Map<String, serde_json::Value> = scores.by_domain().into_iter().map(|(name, d)| (name, json!({"texts": d.texts, "tokens": d.tokens, "bytes": d.bytes, "nll": d.nll, "bits_per_byte": d.bits_per_byte()}))).collect();
    let report = json!({"status": "completed", "arch": scores.arch, "base_digest": scores.base_digest, "block": scores.block, "separator": scores.separator, "texts": texts, "domains": domains});
    let file = json!({"format": SCORES_FORMAT, "base_digest": scores.base_digest, "texts": scores.texts});
    (report, file)
}

/// Runs the `score_text` job `inv`.
pub fn run(env: &JobEnv, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
    inv.cancel.check()?;
    let request = Request::from_invocation(inv)?;
    let p = &request.params;
    let base_dir = job::resolve_base(env.models_dir.as_deref(), &p.base)?;
    let work = Workdir::create(env)?;
    progress(Progress::event(0, 1, json!({"type": "stage", "stage": "staging the texts", "phase": crate::observe::STAGING})));
    let staged = work.path().join("texts.jsonl");
    bring(&request.texts, &inv.blobs, env.store.as_ref(), work.staging(), &staged)?;
    check_count(&staged)?;
    inv.cancel.check()?;
    progress(Progress::event(0, 1, json!({"type": "stage", "stage": "loading the base and scoring", "phase": crate::observe::MODEL_LOAD})));
    let scores = request.scoring(&base_dir)?.max_tokens(MAX_TOKENS).texts(&staged).run().map_err(trainer_failure)?;
    let (mut report, file) = report_of(&scores);
    let mut outcome = capability::Outcome::new();
    if p.per_token {
        let bytes = file.to_string().into_bytes();
        match &env.store {
            Some(store) => {
                let digest = store.publish_bytes(&bytes).map_err(|e| store_failure(&e))?;
                report["files"] = json!([{"name": SCORES_FILE, "digest": digest.hex(), "bytes": bytes.len()}]);
                report["scores_digest"] = json!(digest.hex());
            }
            None => outcome = outcome.blob("scores", Blob::new(Media::Text, bytes)),
        }
    }
    outcome.outputs = report;
    Ok(outcome)
}
