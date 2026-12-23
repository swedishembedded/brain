// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for preparing pretraining corpora once, as content-addressed token shards
// a training service reuses by digest, for its clients. If your team needs expertise in pretraining data pipelines on
// shared accelerators then you can procure our services by sending an email to info@swedishembedded.com.

//! `tokenize_corpus`: a JSONL corpus (`{"text", "domain"?}` a line, by digest or blob) as a token corpus
//! (`brain.token-corpus/v1`, [`brain::TokenizeCorpus`]) under a base's tokenizer, published to the artifact store like a
//! checkpoint: every file of the corpus directory by digest and a manifest of them (`manifest_digest`) that a
//! `pretrain` names as `data.train` ([`stage_token_corpus`]). Host work: no card is claimed.
//!
//! A `resume_key` makes the job idempotent: a completed key answers with the result it recorded.

use capability::{ActionResult, ActionSpec, BlobSpec, Invocation, Media, ParamSpec, ParamType, Progress};
use serde::Deserialize;
use serde_json::json;

use crate::consolidate::{check_resume, open_run, publish_checkpoint, resume_key_param};
use crate::job::{self, bring, trainer_failure, utf8, JobEnv, Workdir};
use crate::request::{Source, SourceDoc};
use crate::store::ArtifactStore;

/// The action's name.
pub const ACTION: &str = "tokenize_corpus";
/// The largest shard asked for, in tokens.
pub const MAX_SHARD_TOKENS: f64 = (1u64 << 30) as f64;
/// The host memory a job reserves: the encoder streams a document at a time, the tokenizer and a shard's buffer.
pub const HOST_BYTES: u64 = 1 << 30;

/// What `tokenize_corpus` is.
pub fn spec() -> ActionSpec {
    ActionSpec::new(ACTION, "tokenize a JSONL text corpus ({\"text\", \"domain\"?} a line) under a base's tokenizer into token shards (brain.token-corpus/v1) with a document index naming each document's source digest and domain; every file is published to the artifact store and listed in a manifest whose digest a pretrain names as data.train")
        .training()
        .cancellable()
        .param(ParamSpec::new("base", ParamType::Str, "the model whose tokenizer encodes the corpus, `<vendor>/<repo>` in the server's model store").required())
        .param(ParamSpec::new("data", ParamType::Str, "JSON document naming the corpus: {\"train\": SRC} where SRC is {\"digest\": \"<blake3 hex>\"} or {\"blob\": \"dataset\"}").required())
        .param(ParamSpec::new("shard_tokens", ParamType::Int, "a shard is closed after the first document that brings it to at least this many tokens").default(json!(brain::from_scratch::PRETRAIN_SHARD_TOKENS)).min(1.0).max(MAX_SHARD_TOKENS).step(1.0))
        .param(ParamSpec::new("separator", ParamType::Str, "the special token every document is followed by (default the vocabulary's document separator, as pretrain's)"))
        .param(resume_key_param())
        .input(BlobSpec::new("dataset", Media::Bytes, "the corpus (JSONL), instead of a digest"))
}

/// The scalar settings, exactly the params the spec declares.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
    pub base: String,
    pub data: String,
    pub shard_tokens: u64,
    pub separator: Option<String>,
    pub resume_key: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DataDoc {
    train: SourceDoc,
}

/// A request that passed the spec and every check that needs no file.
#[derive(Debug)]
pub struct Request {
    pub params: Params,
    pub corpus: Source,
}

impl Request {
    /// Reads the validated invocation `inv`: a bounded `data` document naming the corpus once, by digest or as the blob
    /// `dataset`, a separator of the size a token has and a resume key of the run-record grammar.
    pub fn from_invocation(inv: &Invocation) -> Result<Request, String> {
        let params: Params = serde_json::from_value(inv.params.clone()).map_err(|e| format!("{ACTION}: {e}"))?;
        if params.data.len() > crate::request::MAX_DATA_DOCUMENT_BYTES {
            return Err(format!("{ACTION}: data: the document is {} bytes; at most {} are accepted", params.data.len(), crate::request::MAX_DATA_DOCUMENT_BYTES));
        }
        let doc: DataDoc = serde_json::from_str(&params.data).map_err(|e| format!("{ACTION}: data: {e}"))?;
        let corpus = doc.train.resolve("train").map_err(|e| format!("{ACTION}: {e}"))?;
        match &corpus {
            Source::Blob(name) if name != "dataset" => return Err(format!("{ACTION}: data: \"{name}\" is not an input of this action (inputs: dataset)")),
            Source::Blob(name) if !inv.blobs.contains_key(name) => return Err(format!("{ACTION}: the input blob \"{name}\" is not attached")),
            _ => {}
        }
        if let Some(extra) = inv.blobs.keys().find(|k| !matches!(&corpus, Source::Blob(n) if n == *k)) {
            return Err(format!("{ACTION}: the input blob \"{extra}\" is attached but the data document does not use it"));
        }
        if let Some(sep) = &params.separator {
            if sep.is_empty() || sep.len() > crate::request::MAX_SEPARATOR_BYTES {
                return Err(format!("{ACTION}: separator must be 1 to {} bytes", crate::request::MAX_SEPARATOR_BYTES));
            }
        }
        check_resume(ACTION, params.resume_key.as_deref(), None)?;
        Ok(Request { params, corpus })
    }

    /// The digests the request names.
    pub fn digests(&self) -> Vec<crate::store::Digest> {
        match &self.corpus {
            Source::Digest(d) => vec![*d],
            Source::Blob(_) => Vec::new(),
        }
    }
}

/// Runs the `tokenize_corpus` job `inv`.
pub fn run(env: &JobEnv, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
    inv.cancel.check()?;
    let request = Request::from_invocation(inv)?;
    let p = &request.params;
    let store = env.store.as_ref().ok_or_else(|| format!("{ACTION}: this server has no artifact store (--artifact-store) to publish the corpus to"))?;
    let run = match open_run(env, ACTION, p.resume_key.as_deref(), inv, None, &crate::runs::Layout::single())? {
        Some(crate::runs::Opened::Completed(mut result)) => {
            result["resume"] = crate::runs::completed_report(p.resume_key.as_deref().unwrap_or_default());
            let mut outcome = capability::Outcome::new();
            outcome.outputs = result;
            return Ok(outcome);
        }
        Some(crate::runs::Opened::Run(run)) => Some(*run),
        None => None,
    };
    let base_dir = job::resolve_base(env.models_dir.as_deref(), &p.base)?;
    let work = Workdir::create(env)?;
    progress(Progress::event(0, 1, json!({"type": "stage", "stage": "staging the corpus", "phase": crate::observe::STAGING})));
    let staged = work.path().join("corpus.jsonl");
    bring(&request.corpus, &inv.blobs, Some(store), work.staging(), &staged)?;
    inv.cancel.check()?;
    progress(Progress::event(0, 1, json!({"type": "stage", "stage": "tokenizing", "phase": crate::observe::MODEL_LOAD})));
    let mut tokenize = brain::TokenizeCorpus::from_pretrained(utf8(&base_dir)?).corpus(&staged).out_dir(work.path().join("tokens")).shard_tokens(p.shard_tokens);
    if let Some(sep) = &p.separator {
        tokenize = tokenize.separator(sep.as_str());
    }
    let corpus = tokenize.run().map_err(trainer_failure)?;
    work.ensure_within_quota()?;
    inv.cancel.check()?;
    let (digest, manifest) = publish_checkpoint(store, &corpus.dir)?;
    let domains: serde_json::Map<String, serde_json::Value> = corpus.domains.iter().map(|d| (d.name.clone(), json!({"documents": d.documents, "tokens": d.tokens}))).collect();
    let mut report = json!({
        "status": "completed",
        "base": p.base,
        "manifest_digest": digest.hex(),
        "corpus_revision": corpus.revision,
        "tokenizer_digest": corpus.tokenizer,
        "separator": corpus.separator,
        "documents": corpus.documents,
        "tokens": corpus.tokens,
        "shards": corpus.shards,
        "domains": domains,
        "files": manifest["files"],
    });
    if let Some(run) = run {
        run.finish(&mut report, None)?;
    }
    let mut outcome = capability::Outcome::new();
    outcome.outputs = report;
    Ok(outcome)
}

/// The token corpus `source` names, staged as a directory in `work`, when it names one: a digest of the artifact store
/// whose content is a manifest of published files (as [`run`] publishes a corpus) is fetched file by file, each verified
/// against its digest; anything else (a JSONL corpus, a blob) is `None`, staged as a file by the caller.
pub fn stage_token_corpus(source: &Source, store: Option<&ArtifactStore>, work: &Workdir, cancel: &capability::CancelToken, action: &str) -> Result<Option<std::path::PathBuf>, String> {
    let (Source::Digest(digest), Some(store)) = (source, store) else { return Ok(None) };
    if !crate::install::is_manifest(store, digest) {
        return Ok(None);
    }
    let dir = work.path().join("train.tokens");
    std::fs::create_dir_all(&dir).map_err(|e| format!("{action}: staging the token corpus: {e}"))?;
    crate::install::stage_checkpoint(store, digest, work, &dir, cancel, action)?;
    Ok(Some(dir))
}
