// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training services that create a model from
// nothing - vocabulary, chat format and initialization - on shared serving
// hardware, for its clients. If your team needs expertise in building small
// models of its own end to end, you can procure our services by sending an
// email to info@swedishembedded.com.

//! `init_model`: a model from nothing, as a job of the service ([`brain::ModelInit`]). A byte-level BPE vocabulary is
//! learned from a corpus (by digest or blob) with the caller's special tokens, the caller's chat template is checked
//! against the contract training and serving rely on, and a checkpoint of the caller's configuration of a declaring
//! architecture is initialised from a seed. The checkpoint leaves like every checkpoint job's: a manifest of its
//! files in the artifact store and, with `install_as`, a model of the model store a later `pretrain` or `full_train`
//! names as its base.

use capability::{ActionResult, ActionSpec, BlobSpec, Invocation, Media, ParamSpec, ParamType, Progress};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::consolidate::{check_install_name, check_resume, checkpoint_outcome_of, open_run, resume_key_param};
use crate::job::{bring, trainer_failure, JobEnv, Workdir};
use crate::request::Source;
use crate::store::Digest;

/// The action's name.
pub const ACTION: &str = "init_model";
/// The longest `config` or `tokenizer` document accepted, in bytes.
pub const MAX_DOCUMENT_BYTES: usize = 64 * 1024;
/// The most parameters a model created here may have: what its initialization holds in host memory is bounded by it.
pub const MAX_PARAMS: u64 = 4 << 30;
/// The most corpus bytes the vocabulary is learned from.
pub const MAX_TOKENIZER_BYTES: f64 = (1u64 << 30) as f64;

/// What `init_model` is.
pub fn spec() -> ActionSpec {
    ActionSpec::new(ACTION, "create a model from nothing: learn a byte-level BPE vocabulary with declared special tokens on a text corpus, check a chat template, and initialise a checkpoint of a declared configuration of an architecture that declares it; the checkpoint leaves by manifest digest in the artifact store (and optionally into the model store)")
        .training()
        .cancellable()
        .param(ParamSpec::new("arch", ParamType::Str, "the architecture, a registry id whose trainer declares a from-scratch initialization (`ouro`, `qwen3`)").required())
        .param(ParamSpec::new("config", ParamType::Str, "the model's configuration, a JSON object in the architecture's config.json spelling; `vocab_size` may be left out (the tokenizer's is written)").required())
        .param(ParamSpec::new("tokenizer", ParamType::Str, "JSON document: {\"vocab_size\": N, \"special_tokens\": [...], \"eos_token\": T, \"bos_token\"?: T, \"pad_token\"?: T, \"split_digits\"?: bool}; the vocabulary is 256 bytes, the learned merges, then the special tokens in declared order; `split_digits` makes every digit its own token").required())
        .param(ParamSpec::new("chat_template", ParamType::Str, "the chat template (Jinja); without one the model is a base model that serves raw prompts"))
        .param(ParamSpec::new("sampling", ParamType::Str, "JSON object: the sampling the model is served with when a request names none, written into its generation_config.json (`do_sample`, `temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty`); without it a chat model is served with the chat fallback (temperature 0.7, top-k 20, top-p 0.95)"))
        .param(ParamSpec::new("corpus_digest", ParamType::Str, "the text corpus the vocabulary is learned from (JSONL, one {\"text\": ...} document per line), as a blake3 digest of the server's artifact store (or attach it as the input blob `corpus`); exactly one of the corpus and an imported tokenizer file"))
        .param(ParamSpec::new("tokenizer_file_digest", ParamType::Str, "an existing tokenizer.json (byte-level BPE) imported instead of learning a vocabulary, as a blake3 digest of the server's artifact store (or attach it as the input blob `tokenizer_file`): its vocabulary size must be the tokenizer document's vocab_size and every declared special token one of its special tokens, keeping its id"))
        .param(ParamSpec::new("init", ParamType::Str, "JSON document of how the weights are drawn: {\"distribution\"?: {\"kind\": \"normal\" | \"uniform\"} | {\"kind\": \"truncated_normal\", \"cutoff\": c}, \"std\"?: s, \"residual_depth_factor\"?: f | null, \"embedding_std\"?: s | null, \"mup\"?: {\"base_width\": w0, \"width\": w}} (default the dense decoders' recipe: normal, std 0.02, residual projections at std / sqrt(2 L)); recorded in the checkpoint's init.json"))
        .param(ParamSpec::new("tokenizer_bytes", ParamType::Int, "learn the vocabulary from at most this many bytes of the corpus's first documents").default(json!(brain::from_scratch::DEFAULT_TOKENIZER_BYTES)).min(1.0).max(MAX_TOKENIZER_BYTES).step(1.0))
        .param(ParamSpec::new("seed", ParamType::Int, "seed of the initialization (random when omitted; the report carries the one used)").min(0.0).max(capability::bounds::EXACT_INTEGER))
        .param(ParamSpec::new("install_as", ParamType::Str, "also install the checkpoint in the server's model store as `local/<this name>` (letters, digits, `.`, `_`, `-`; it must not exist yet)"))
        .param(resume_key_param())
        .input(BlobSpec::new("corpus", Media::Bytes, "the text corpus, instead of `corpus_digest`"))
        .input(BlobSpec::new("tokenizer_file", Media::Bytes, "the tokenizer.json to import, instead of `tokenizer_file_digest`"))
}

/// The vocabulary a request declares.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenizerDoc {
    pub vocab_size: usize,
    pub special_tokens: Vec<String>,
    pub eos_token: String,
    pub bos_token: Option<String>,
    pub pad_token: Option<String>,
    /// Every digit its own pre-token ([`brain::ModelInit::split_digits`]).
    #[serde(default)]
    pub split_digits: bool,
}

/// The scalar settings, exactly the params the spec declares.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
    pub arch: String,
    pub config: String,
    pub tokenizer: String,
    pub chat_template: Option<String>,
    pub sampling: Option<String>,
    pub corpus_digest: Option<String>,
    pub tokenizer_file_digest: Option<String>,
    pub init: Option<String>,
    pub tokenizer_bytes: u64,
    pub seed: Option<u64>,
    pub install_as: Option<String>,
    pub resume_key: Option<String>,
}

/// A request that passed the spec and every check that needs no file.
#[derive(Debug)]
pub struct Request {
    pub params: Params,
    /// Where the vocabulary comes from: a corpus it is learned from, or a tokenizer file imported as it is.
    pub vocabulary: Vocabulary,
    /// The SDK pipeline it runs, every setting but the corpus and the out directory applied.
    pub init: brain::ModelInit,
    /// The parameters of the model it creates.
    pub params_count: u64,
}

/// Where a created model's vocabulary comes from.
#[derive(Debug)]
pub enum Vocabulary {
    /// Learned from this corpus.
    Learned(Source),
    /// This `tokenizer.json`, imported.
    Imported(Source),
}

impl Vocabulary {
    /// The source the job stages.
    pub fn source(&self) -> &Source {
        match self {
            Vocabulary::Learned(s) | Vocabulary::Imported(s) => s,
        }
    }
}

fn document<T: serde::de::DeserializeOwned>(what: &str, text: &str) -> Result<T, String> {
    if text.len() > MAX_DOCUMENT_BYTES {
        return Err(format!("{ACTION}: {what}: the document is {} bytes; at most {MAX_DOCUMENT_BYTES} are accepted", text.len()));
    }
    serde_json::from_str(text).map_err(|e| format!("{ACTION}: {what}: {e}"))
}

impl Request {
    /// Reads the validated invocation `inv`: the corpus named exactly once, the documents well formed and bounded, the
    /// architecture one that declares the capability, the configuration its own and within [`MAX_PARAMS`].
    pub fn from_invocation(inv: &Invocation) -> Result<Request, String> {
        let params: Params = serde_json::from_value(inv.params.clone()).map_err(|e| format!("{ACTION}: {e}"))?;
        let named = |digest: &Option<String>, blob: &str, field: &str| -> Result<Option<Source>, String> {
            match (digest, inv.blobs.contains_key(blob)) {
                (Some(digest), false) => Ok(Some(Source::Digest(Digest::parse(digest).map_err(|e| format!("{ACTION}: {field}: {e}"))?))),
                (None, true) => Ok(Some(Source::Blob(blob.to_string()))),
                (None, false) => Ok(None),
                (Some(_), true) => Err(format!("{ACTION}: name the {blob} once: as the input blob `{blob}` or as `{field}`")),
            }
        };
        let vocabulary = match (named(&params.corpus_digest, "corpus", "corpus_digest")?, named(&params.tokenizer_file_digest, "tokenizer_file", "tokenizer_file_digest")?) {
            (Some(corpus), None) => Vocabulary::Learned(corpus),
            (None, Some(file)) => Vocabulary::Imported(file),
            _ => return Err(format!("{ACTION}: name exactly one of a corpus to learn the vocabulary from (`corpus`/`corpus_digest`) and a tokenizer file to import (`tokenizer_file`/`tokenizer_file_digest`)")),
        };
        if let Some(extra) = inv.blobs.keys().find(|k| !matches!(k.as_str(), "corpus" | "tokenizer_file")) {
            return Err(format!("{ACTION}: the input blob \"{extra}\" is not an input of this action"));
        }
        if let Some(name) = &params.install_as {
            check_install_name(name)?;
        }
        check_resume(ACTION, params.resume_key.as_deref(), None)?;
        let config: Value = document("config", &params.config)?;
        let tokenizer: TokenizerDoc = document("tokenizer", &params.tokenizer)?;
        let mut init = brain::ModelInit::new(params.arch.as_str())
            .config(config)
            .vocab_size(tokenizer.vocab_size)
            .special_tokens(tokenizer.special_tokens)
            .eos_token(tokenizer.eos_token)
            .split_digits(tokenizer.split_digits)
            .tokenizer_bytes(params.tokenizer_bytes);
        if let Some(t) = tokenizer.bos_token {
            init = init.bos_token(t);
        }
        if let Some(t) = tokenizer.pad_token {
            init = init.pad_token(t);
        }
        if let Some(t) = &params.chat_template {
            init = init.chat_template(t.as_str());
        }
        if let Some(seed) = params.seed {
            init = init.seed(seed);
        }
        if let Some(text) = &params.sampling {
            init = init.sampling(document("sampling", text)?);
        }
        if let Some(text) = &params.init {
            let spec: brain::InitSpec = document("init", text)?;
            spec.validate().map_err(|e| format!("{ACTION}: init: {e}"))?;
            init = init.init(spec);
        }
        let (_, params_count) = init.plan().map_err(|e| format!("{ACTION}: {e}"))?;
        if params_count > MAX_PARAMS {
            return Err(format!("{ACTION}: the configuration has {params_count} parameters; at most {MAX_PARAMS} are created here"));
        }
        Ok(Request { params, vocabulary, init, params_count })
    }

    /// The host memory the job holds: the initialised weights (and their copy as they are written) and the corpus text
    /// the vocabulary is learned from.
    pub fn host_bytes(&self) -> u64 {
        8 * self.params_count + 4 * self.params.tokenizer_bytes + (256 << 20)
    }
}

/// Runs the `init_model` job `inv`. Host work: it takes no card.
pub fn run(env: &JobEnv, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
    inv.cancel.check()?;
    let request = Request::from_invocation(inv)?;
    // An initialization has no training state: a resumable one is idempotent, its recorded result answered again.
    let run = match open_run(env, ACTION, request.params.resume_key.as_deref(), inv, request.params.seed, &crate::runs::Layout::single())? {
        Some(crate::runs::Opened::Completed(mut result)) => {
            result["resume"] = crate::runs::completed_report(request.params.resume_key.as_deref().unwrap_or_default());
            let mut outcome = capability::Outcome::new();
            outcome.outputs = result;
            return Ok(outcome);
        }
        Some(crate::runs::Opened::Run(run)) => Some(*run),
        None => None,
    };
    let init = match &run {
        Some(r) => request.init.clone().seed(r.seed()),
        None => request.init.clone(),
    };
    let work = Workdir::create(env)?;
    progress(Progress::event(0, 1, json!({"type": "stage", "stage": "staging the vocabulary's source", "phase": crate::observe::STAGING})));
    let init = match &request.vocabulary {
        Vocabulary::Learned(source) => {
            let corpus = work.path().join("corpus.jsonl");
            bring(source, &inv.blobs, env.store.as_ref(), work.staging(), &corpus)?;
            init.corpus(corpus)
        }
        Vocabulary::Imported(source) => {
            let file = work.path().join("tokenizer.json");
            bring(source, &inv.blobs, env.store.as_ref(), work.staging(), &file)?;
            init.tokenizer(file)
        }
    };
    inv.cancel.check()?;
    progress(Progress::event(0, 1, json!({"type": "stage", "stage": "making the vocabulary and initialising the weights", "phase": crate::observe::MODEL_LOAD})));
    let out = work.path().join("model");
    let made = init.out_dir(&out).run().map_err(trainer_failure)?;
    let report = json!({
        "status": "completed",
        "objective": "init",
        "arch": made.arch,
        "seed": made.seed,
        "vocab_size": made.vocab_size,
        "merges": made.merges,
        "params": made.params,
        "config": made.config,
        "tokenizer_digest": made.tokenizer_digest,
        "tokenizer_documents": made.tokenizer_documents,
        "tokenizer_bytes": made.tokenizer_bytes,
        "tool_calls": made.tool_calls,
        "vocabulary": match request.vocabulary { Vocabulary::Learned(_) => "learned", Vocabulary::Imported(_) => "imported" },
        // The draw's settings; the per-parameter record is the checkpoint's init.json, published with its files.
        "init": {"format": made.init.format, "algorithm": made.init.algorithm, "rng": made.init.rng, "seed": made.init.seed, "spec": made.init.spec},
    });
    work.ensure_within_quota()?;
    checkpoint_outcome_of(env, &made.checkpoint, request.params.install_as.as_deref(), report, run.map(|r| (r, None)))
}
