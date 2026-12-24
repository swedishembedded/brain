// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training language models from
// random weights - vocabulary, chat format, initialization and pretraining -
// for its clients. If your team needs expertise in building a small model of
// its own end to end then you can procure our services by sending an email to
// info@swedishembedded.com.

//! A model from nothing: [`ModelInit`] trains a byte-level BPE vocabulary on a corpus, declares its special tokens and
//! chat template and writes a randomly initialised checkpoint of a declared configuration; [`Pretrain`] trains any
//! checkpoint on raw text. Both are architecture-generic: the architecture is a registry id whose trainer declares
//! the capability ([`model::finetune::ChatTrainer::FROM_SCRATCH`] for an initialization, a full-parameter trainer
//! for pretraining), and every other one is refused by name. [`crate::from_scratch_architectures`] lists the first.
//!
//! ```no_run
//! # fn main() -> brain::Result<()> {
//! let made = brain::ModelInit::new("ouro")
//!     .config(serde_json::json!({"hidden_size": 256, "num_hidden_layers": 4, "num_attention_heads": 4,
//!         "num_key_value_heads": 4, "head_dim": 64, "intermediate_size": 704, "max_position_embeddings": 2048,
//!         "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "total_ut_steps": 4, "tie_word_embeddings": false}))
//!     .corpus("corpus.jsonl")
//!     .vocab_size(4096)
//!     .special_tokens(["<|endoftext|>", "<|im_start|>", "<|im_end|>"])
//!     .eos_token("<|im_end|>")
//!     .chat_template(std::fs::read_to_string("template.jinja")?)
//!     .out_dir("models/local/tiny")
//!     .run()?;
//! let trained = brain::Pretrain::from_pretrained(made.checkpoint.to_str().unwrap()).corpus("corpus.jsonl").steps(1000).out_dir("runs/pretrain").run()?;
//! # let _ = trained; Ok(()) }
//! ```
//!
//! **The corpus** is JSONL, one document per line as `{"text": "..."}` (unknown fields refused, blank lines skipped),
//! or a token corpus directory (`brain.token-corpus/v1`, [`data::token_shard`]) encoded with the checkpoint's own
//! tokenizer. For pretraining each JSONL document is encoded with that tokenizer, special tokens matched whole (so a
//! conversation serialized in the model's chat template trains the template's own tokens), followed by the
//! separator token, and streamed into a token corpus under `out_dir/prepared`. The run trains windows of at most
//! `block` tokens that never cross a document: a document longer than a row is cut into consecutive windows, each
//! window's last token trained on the document's next token, and nothing of one document is visible from or trained
//! by another. The windows are drawn in shuffled epochs, and the outcome reports the exposure ledger
//! ([`model::exposure`]). A held-out corpus is prepared the same way and scored every `eval_every` steps.
//!
//! **The template contract** a from-scratch model meets is checked before a weight is written: the template compiles,
//! a conversation renders with its last assistant turn a suffix of the prompt the model is asked from (the boundary
//! training masks by), the text it writes after an assistant turn contains the `eos_token` (so the model learns to
//! stop and serving stops it), and, when the template has a place for tools, an assistant tool-call turn renders and
//! the serving parser reads the same call back from it: `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`
//! (or the `<function=...>` form, when the template writes it).

use std::path::{Path, PathBuf};

use crate::text_corpus::read_text_corpus;
use crate::finetune::{base_digest, digest, fit_opts, resolve_seed, Asked};
use crate::full_finetune::{chat_entry, plan_before_load, FullLayout, FullRun};
use crate::{CancelToken, Device, Error, FineTuneProgress, FineTuneStatus, Result};

/// The fewest tokens a vocabulary holds beyond its 256 bytes and special tokens: one merge.
const MIN_MERGES: usize = 1;
/// The largest vocabulary [`ModelInit`] trains.
pub const MAX_VOCAB: usize = 1 << 20;
/// The most special tokens a vocabulary declares, and the longest one in bytes.
pub const MAX_SPECIAL_TOKENS: usize = 1024;
pub const MAX_SPECIAL_TOKEN_BYTES: usize = 128;
/// The largest `tokenizer.json` [`ModelInit::tokenizer`] reads.
pub const MAX_TOKENIZER_FILE_BYTES: u64 = 64 << 20;
/// The longest chat template accepted, in bytes.
pub const MAX_TEMPLATE_BYTES: usize = 64 * 1024;
/// The corpus text a vocabulary is learned from by default: the first this-many bytes of documents.
pub const DEFAULT_TOKENIZER_BYTES: u64 = 64 << 20;
/// The separator a pretraining corpus's documents are followed by unless the run names one.
pub const DEFAULT_SEPARATOR: &str = data::text_record::DEFAULT_SEPARATOR;

/// A from-scratch model: vocabulary, chat format and random initialization. See the module doc.
#[derive(Clone, Debug)]
pub struct ModelInit {
    arch: String,
    config: serde_json::Value,
    corpus: Option<PathBuf>,
    tokenizer: Option<PathBuf>,
    tokenizer_bytes: u64,
    vocab_size: usize,
    special_tokens: Vec<String>,
    split_digits: bool,
    eos_token: Option<String>,
    bos_token: Option<String>,
    pad_token: Option<String>,
    chat_template: Option<String>,
    sampling: serde_json::Map<String, serde_json::Value>,
    init: model::init_spec::InitSpec,
    seed: Option<u64>,
    out_dir: Option<PathBuf>,
}

/// What [`ModelInit`] made.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelInitOutcome {
    /// The checkpoint directory: the family's weights beside `tokenizer.json`, `tokenizer_config.json` and
    /// `generation_config.json`. A base like any other: [`Pretrain`] and [`crate::ChatFullFineTune`] train it and
    /// `brain serve` serves it.
    pub checkpoint: PathBuf,
    pub arch: String,
    /// The seed of the initialization: the one asked for or the one drawn. The same seed, corpus and settings
    /// write the same files.
    pub seed: u64,
    /// The vocabulary: 256 bytes, the merges, then the special tokens in declared order (or an imported
    /// tokenizer's, [`ModelInit::tokenizer`]).
    pub vocab_size: usize,
    pub merges: usize,
    /// The parameters of the initialised model.
    pub params: u64,
    /// The configuration written, `vocab_size` included, in the family's `config.json` spelling.
    pub config: serde_json::Value,
    /// `sha256:<hex>` of the `tokenizer.json` written.
    pub tokenizer_digest: String,
    /// Corpus documents and bytes the vocabulary was learned from (0 for an imported tokenizer).
    pub tokenizer_documents: usize,
    pub tokenizer_bytes: u64,
    /// The chat template has a place for tools and its tool-call turn reads back through the serving parser.
    pub tool_calls: bool,
    /// The record of the initialization, also written as the checkpoint's `init.json`
    /// ([`model::init_spec::INIT_FILE`]): spec, generator and seed, every parameter's role, distribution, standard
    /// deviation and learning-rate scale, shared and vocabulary-dependent parameters.
    pub init: model::init_spec::InitManifest,
}

impl ModelInit {
    /// A model of architecture `arch` (a registry id, `ouro` or `qwen3`).
    pub fn new(arch: impl Into<String>) -> ModelInit {
        ModelInit {
            arch: arch.into(),
            config: serde_json::Value::Object(Default::default()),
            corpus: None,
            tokenizer: None,
            tokenizer_bytes: DEFAULT_TOKENIZER_BYTES,
            vocab_size: 0,
            special_tokens: Vec::new(),
            split_digits: false,
            eos_token: None,
            bos_token: None,
            pad_token: None,
            chat_template: None,
            sampling: serde_json::Map::new(),
            init: model::init_spec::InitSpec::default(),
            seed: None,
            out_dir: None,
        }
    }

    /// The model's configuration, a JSON object in the architecture's `config.json` spelling. `vocab_size` may be
    /// left out (the trained vocabulary's is written); given, it must equal [`Self::vocab_size`].
    pub fn config(mut self, config: serde_json::Value) -> Self {
        self.config = config;
        self
    }

    /// The JSONL text corpus (`{"text": ...}` per line) the vocabulary is learned from (required unless a
    /// tokenizer is imported).
    pub fn corpus(mut self, path: impl Into<PathBuf>) -> Self {
        self.corpus = Some(path.into());
        self
    }

    /// Use an existing `tokenizer.json` (Hugging Face byte-level BPE) instead of learning a vocabulary: no corpus
    /// is read, the vocabulary size is the tokenizer's ([`Self::vocab_size`], when given, must equal it) and every
    /// declared special token must be one of its special tokens, keeping its id. The file is copied byte for byte.
    pub fn tokenizer(mut self, path: impl Into<PathBuf>) -> Self {
        self.tokenizer = Some(path.into());
        self
    }

    /// How the weights are drawn ([`model::init_spec::InitSpec`]: distribution, standard deviation, residual depth
    /// scaling, embedding scale, muP width multipliers); default the dense decoders' recipe. Recorded in the
    /// checkpoint's `init.json`.
    pub fn init(mut self, spec: model::init_spec::InitSpec) -> Self {
        self.init = spec;
        self
    }

    /// Learn the vocabulary from at most this many bytes of the corpus's first documents (default 64 MiB).
    pub fn tokenizer_bytes(mut self, bytes: u64) -> Self {
        self.tokenizer_bytes = bytes;
        self
    }

    /// The whole vocabulary: 256 byte tokens, the learned merges and the special tokens (required).
    pub fn vocab_size(mut self, tokens: usize) -> Self {
        self.vocab_size = tokens;
        self
    }

    /// The special tokens, matched whole before byte-pair encoding and never learned as pieces: chat delimiters,
    /// tool-call tags, the document separator. They take the last ids, in this order.
    pub fn special_tokens<S: Into<String>>(mut self, tokens: impl IntoIterator<Item = S>) -> Self {
        self.special_tokens = tokens.into_iter().map(Into::into).collect();
        self
    }

    /// Make every digit its own pre-token (off by default): a number is then read one digit a token, each digit
    /// the same token in every number, and no learned piece holds a digit. The `tokenizer.json` declares the split
    /// (a `Digits` step before the byte-level one), so every loader cuts text the same way.
    pub fn split_digits(mut self, on: bool) -> Self {
        self.split_digits = on;
        self
    }

    /// The token that ends a generation (required, one of the special tokens): the end of an assistant turn.
    pub fn eos_token(mut self, token: impl Into<String>) -> Self {
        self.eos_token = Some(token.into());
        self
    }

    /// The token a template may open a conversation with (`{{ bos_token }}`), one of the special tokens.
    pub fn bos_token(mut self, token: impl Into<String>) -> Self {
        self.bos_token = Some(token.into());
        self
    }

    /// The padding token, one of the special tokens.
    pub fn pad_token(mut self, token: impl Into<String>) -> Self {
        self.pad_token = Some(token.into());
        self
    }

    /// The chat template (Jinja, as a `tokenizer_config.json` carries it). Without one the model is a base model:
    /// it pretrains and serves raw prompts, and a chat fine-tune refuses it.
    pub fn chat_template(mut self, jinja: impl Into<String>) -> Self {
        self.chat_template = Some(jinja.into());
        self
    }

    /// The sampling the model is served with when a request names none, written into its `generation_config.json`
    /// in that file's spelling (`do_sample`, `temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty`; checked
    /// by [`ModelInit::plan`]). Every checkpoint trained from it carries it; without it a chat model is served with
    /// the chat fallback ([`data::generation::SamplingDefaults::CHAT_FALLBACK`]), which a tiny model trained to act
    /// greedily may not survive.
    pub fn sampling(mut self, settings: serde_json::Map<String, serde_json::Value>) -> Self {
        self.sampling = settings;
        self
    }

    /// The seed of the initialization (default: a random draw, reported on the outcome).
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// The checkpoint directory to write (required): absent or empty.
    pub fn out_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.out_dir = Some(dir.into());
        self
    }

    /// Check what can be checked without reading the corpus: the architecture declares the capability, the
    /// vocabulary and its special tokens are well formed, the configuration is the architecture's. Returns the
    /// configuration with `vocab_size` set and its parameter count.
    pub fn plan(&self) -> Result<(serde_json::Value, u64)> {
        let chat = chat_entry(&self.arch)?;
        if !chat.declares_init {
            return Err(Error::Backend(format!("ModelInit: {}: the architecture does not declare a from-scratch initialization (those that do: {})", self.arch, crate::from_scratch_architectures().join(", "))));
        }
        let specials = &self.special_tokens;
        if specials.is_empty() || specials.len() > MAX_SPECIAL_TOKENS {
            return Err(Error::Backend(format!("ModelInit: declare 1 to {MAX_SPECIAL_TOKENS} special tokens (the eos token at least)")));
        }
        for (i, t) in specials.iter().enumerate() {
            if t.is_empty() || t.len() > MAX_SPECIAL_TOKEN_BYTES || t.chars().any(char::is_control) {
                return Err(Error::Backend(format!("ModelInit: special token {t:?} must be 1 to {MAX_SPECIAL_TOKEN_BYTES} bytes without control characters")));
            }
            if specials[..i].contains(t) {
                return Err(Error::Backend(format!("ModelInit: special token {t:?} is declared twice")));
            }
        }
        let eos = self.eos_token.as_deref().ok_or_else(|| Error::MissingArgument("ModelInit: no eos token; call .eos_token(...)".to_string()))?;
        for (what, token) in [("eos_token", Some(eos)), ("bos_token", self.bos_token.as_deref()), ("pad_token", self.pad_token.as_deref())] {
            if let Some(token) = token.filter(|t| !specials.iter().any(|s| s == t)) {
                return Err(Error::Backend(format!("ModelInit: {what} {token:?} is not one of the special tokens")));
            }
        }
        if let Some(key) = self.sampling.keys().find(|k| !data::generation::SamplingDefaults::KEYS.contains(&k.as_str())) {
            return Err(Error::Backend(format!("ModelInit: sampling: {key:?} is not a sampling setting (those are {})", data::generation::SamplingDefaults::KEYS.join(", "))));
        }
        data::generation::SamplingDefaults::from_json(&serde_json::Value::Object(self.sampling.clone())).map_err(|e| Error::Backend(format!("ModelInit: sampling: {e}")))?;
        self.init.validate().map_err(|e| Error::Backend(format!("ModelInit: {e}")))?;
        let vocab_size = match self.imported_tokenizer()? {
            Some((_, tok)) => {
                if self.vocab_size != 0 && self.vocab_size != tok.vocab_size() {
                    return Err(Error::Backend(format!("ModelInit: vocab_size {} is not the imported tokenizer's {}", self.vocab_size, tok.vocab_size())));
                }
                if let Some(t) = specials.iter().find(|t| tok.special_id(t).is_none()) {
                    return Err(Error::Backend(format!("ModelInit: special token {t:?} is not a special token of the imported tokenizer")));
                }
                tok.vocab_size()
            }
            None => {
                let floor = 256 + specials.len() + MIN_MERGES;
                if self.vocab_size < floor || self.vocab_size > MAX_VOCAB {
                    return Err(Error::Backend(format!("ModelInit: vocab_size {} must be {floor} to {MAX_VOCAB} (256 bytes, {} special tokens and at least one merge)", self.vocab_size, specials.len())));
                }
                self.vocab_size
            }
        };
        if let Some(t) = &self.chat_template {
            if t.len() > MAX_TEMPLATE_BYTES {
                return Err(Error::Backend(format!("ModelInit: the chat template is {} bytes; at most {MAX_TEMPLATE_BYTES} are accepted", t.len())));
            }
        }
        let serde_json::Value::Object(mut config) = self.config.clone() else { return Err(Error::Backend("ModelInit: config must be a JSON object".to_string())) };
        match config.get("vocab_size") {
            Some(v) if v.as_u64() != Some(vocab_size as u64) => return Err(Error::Backend(format!("ModelInit: config.vocab_size {v} is not the vocabulary's {vocab_size}"))),
            _ => {}
        }
        config.insert("vocab_size".to_string(), serde_json::json!(vocab_size));
        let config = serde_json::Value::Object(config);
        let params = (chat.init_params)(&config).map_err(|e| Error::Backend(format!("ModelInit: config: {e}")))?;
        Ok((config, params))
    }

    /// The imported tokenizer's bytes and parse, when [`Self::tokenizer`] names one (bounded like any model file).
    fn imported_tokenizer(&self) -> Result<Option<(Vec<u8>, data::qwen_tokenizer::QwenBpe)>> {
        let Some(path) = &self.tokenizer else { return Ok(None) };
        let at = |e: &dyn std::fmt::Display| Error::Backend(format!("ModelInit: tokenizer {}: {e}", path.display()));
        let len = std::fs::metadata(path).map_err(|e| at(&e))?.len();
        if len > MAX_TOKENIZER_FILE_BYTES {
            return Err(at(&format!("{len} bytes; at most {MAX_TOKENIZER_FILE_BYTES} are accepted")));
        }
        let bytes = std::fs::read(path).map_err(|e| at(&e))?;
        let tok = data::qwen_tokenizer::QwenBpe::from_json_bytes(&bytes).map_err(|e| at(&e))?;
        if tok.vocab_size() > MAX_VOCAB {
            return Err(at(&format!("{} tokens; at most {MAX_VOCAB} are accepted", tok.vocab_size())));
        }
        Ok(Some((bytes, tok)))
    }

    /// Write the checkpoint. Nothing is left in the out directory when a check fails.
    pub fn run(&self) -> Result<ModelInitOutcome> {
        let (config, params) = self.plan()?;
        let chat = chat_entry(&self.arch)?;
        if self.tokenizer.is_none() {
            self.corpus.as_deref().ok_or_else(|| Error::MissingArgument("ModelInit: no corpus; call .corpus(path) or .tokenizer(path)".to_string()))?;
        }
        let out = self.out_dir.as_deref().ok_or_else(|| Error::MissingArgument("ModelInit: no out directory; call .out_dir(path)".to_string()))?;
        if out.exists() && std::fs::read_dir(out).map_err(|e| Error::Backend(format!("{}: {e}", out.display())))?.next().is_some() {
            return Err(Error::Backend(format!("ModelInit: {} is not empty", out.display())));
        }
        std::fs::create_dir_all(out).map_err(|e| Error::Backend(format!("{}: {e}", out.display())))?;
        let made = self.write(out, &chat, config, params);
        if made.is_err() {
            std::fs::remove_dir_all(out).ok();
        }
        made
    }

    fn write(&self, out: &Path, chat: &crate::chat_trainer::ChatEntry, config: serde_json::Value, params: u64) -> Result<ModelInitOutcome> {
        let specials: Vec<&str> = self.special_tokens.iter().map(String::as_str).collect();
        let vocab_size = config["vocab_size"].as_u64().expect("set by plan") as usize;
        // The tokenizer file, its merge count, the id of each special token and the corpus it was learned from.
        let (tokenizer_bytes, merges, special_ids, docs) = match self.imported_tokenizer()? {
            Some((bytes, tok)) => {
                let merges = serde_json::from_slice::<serde_json::Value>(&bytes).ok().and_then(|v| v["model"]["merges"].as_array().map(Vec::len)).unwrap_or(0);
                let ids: Vec<usize> = specials.iter().map(|t| tok.special_id(t).expect("checked by plan") as usize).collect();
                (bytes, merges, ids, Vec::new())
            }
            None => {
                let corpus = self.corpus.as_deref().expect("checked by run");
                let docs = read_text_corpus(corpus, Some(self.tokenizer_bytes))?;
                let merges = vocab_size - 256 - specials.len();
                let bpe = data::bytebpe::ByteBpe::train_reserving_with(&docs.join("\n"), merges, &specials, self.split_digits);
                if bpe.merge_count() < merges {
                    return Err(Error::Backend(format!("ModelInit: the corpus yields {} merges and vocab_size {vocab_size} needs {merges}: give more text or a smaller vocabulary", bpe.merge_count())));
                }
                let tokenizer = bpe.to_hf_tokenizer_json(&specials).map_err(|e| Error::Backend(format!("ModelInit: {e}")))?;
                let bytes = serde_json::to_vec(&tokenizer).map_err(|e| Error::Backend(e.to_string()))?;
                (bytes, merges, (0..specials.len()).map(|i| 256 + merges + i).collect(), docs)
            }
        };
        let write = |name: &str, bytes: &[u8]| std::fs::write(out.join(name), bytes).map_err(|e| Error::Backend(format!("{}: {e}", out.join(name).display())));
        write("tokenizer.json", &tokenizer_bytes)?;
        let id_of = |t: &str| specials.iter().position(|s| *s == t).map(|i| special_ids[i]);
        let eos = self.eos_token.as_deref().expect("checked by plan");
        let mut tokenizer_config = serde_json::json!({
            "tokenizer_class": "PreTrainedTokenizerFast",
            "clean_up_tokenization_spaces": false,
            "eos_token": eos,
            "bos_token": self.bos_token,
            "pad_token": self.pad_token,
            "added_tokens_decoder": specials.iter().enumerate().map(|(i, s)| (special_ids[i].to_string(), serde_json::json!({"content": s, "lstrip": false, "normalized": false, "rstrip": false, "single_word": false, "special": true}))).collect::<serde_json::Map<_, _>>(),
        });
        if let Some(t) = &self.chat_template {
            tokenizer_config["chat_template"] = serde_json::json!(t);
        }
        write("tokenizer_config.json", &serde_json::to_vec_pretty(&tokenizer_config).map_err(|e| Error::Backend(e.to_string()))?)?;
        let mut generation = serde_json::json!({"eos_token_id": [id_of(eos)], "bos_token_id": self.bos_token.as_deref().and_then(id_of), "pad_token_id": self.pad_token.as_deref().and_then(id_of)});
        for (k, v) in &self.sampling {
            generation[k] = v.clone();
        }
        write("generation_config.json", &serde_json::to_vec_pretty(&generation).map_err(|e| Error::Backend(e.to_string()))?)?;
        let tool_calls = match &self.chat_template {
            Some(_) => check_template(out, eos)?,
            None => false,
        };
        let seed = self.seed.unwrap_or_else(crate::random_seed);
        let init = (chat.init_checkpoint)(&config, &self.init, seed, out).map_err(|e| Error::Backend(format!("ModelInit: {e}")))?;
        write(model::init_spec::INIT_FILE, &serde_json::to_vec_pretty(&init).map_err(|e| Error::Backend(e.to_string()))?)?;
        Ok(ModelInitOutcome {
            checkpoint: out.to_path_buf(),
            arch: self.arch.clone(),
            seed,
            vocab_size,
            merges,
            params,
            config,
            tokenizer_digest: digest(&out.join("tokenizer.json"))?,
            tokenizer_documents: docs.len(),
            tokenizer_bytes: docs.iter().map(|d| d.len() as u64).sum(),
            tool_calls,
            init,
        })
    }
}

/// Holds the chat template in `dir` to the contract of the module doc, read exactly as training and serving read it.
/// Returns whether it serves tool calls.
fn check_template(dir: &Path, eos: &str) -> Result<bool> {
    let refuse = |why: String| Error::Backend(format!("ModelInit: the chat template {why}"));
    let (tok, tmpl) = crate::finetune::tokenizer_and_template(dir).map_err(|e| refuse(format!("does not load: {e}")))?;
    let end = tmpl.assistant_turn_end().map_err(|e| refuse(e.to_string()))?;
    if !end.contains(eos) {
        return Err(refuse(format!("writes {end:?} after an assistant turn, which does not hold the eos token {eos:?}: the model would never learn to stop")));
    }
    let tools = tmpl.source().contains("tools");
    let plain = serde_json::json!({"messages": [{"role": "system", "content": "probe system", "train": false}, {"role": "user", "content": "probe question", "train": false}, {"role": "assistant", "content": "probe answer", "train": true}]});
    let tool = serde_json::json!({
        "tools": [{"type": "function", "function": {"name": "probe_tool", "description": "a probe", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}],
        "messages": [
            {"role": "user", "content": "probe question", "train": false},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "probe_tool", "arguments": "{\"path\": \"a.txt\"}"}}], "train": true},
        ],
    });
    let probes: Vec<&serde_json::Value> = if tools { vec![&plain, &tool] } else { vec![&plain] };
    let probe_path = dir.join(".template-probe.jsonl");
    std::fs::write(&probe_path, probes.iter().map(|p| p.to_string()).collect::<Vec<_>>().join("\n")).map_err(|e| Error::Backend(format!("{}: {e}", probe_path.display())))?;
    let asked = Asked { tok: &tok, tmpl: &tmpl, no_think: None, render: data::chat::RenderOpts::default(), pack: false, images: &data::chat::TextOnly::TRAINER };
    let samples = asked.read(&probe_path);
    std::fs::remove_file(&probe_path).ok();
    let samples = samples.map_err(|e| refuse(format!("cannot render a conversation for training: {e}")))?;
    if !tools {
        return Ok(false);
    }
    // The tool-call turn as training supervises it, read back by the parser serving uses for this template.
    let format = qwen3::chat::ChatFormat::own_template(dir).map_err(refuse)?;
    let mut inv = capability::Invocation::new();
    inv.params = serde_json::json!({"messages": serde_json::json!([{"role": "user", "content": "probe question"}]).to_string(), "tools": tool["tools"].to_string()});
    let mut seen = Vec::new();
    for sample in &samples {
        let (ids, mask) = sample.encode_with(&tok, &tmpl, data::chat::RenderOpts::default()).map_err(|e| refuse(e.to_string()))?;
        let supervised: Vec<u32> = ids.iter().zip(&mask).filter(|(_, m)| **m).map(|(id, _)| *id).collect();
        let text = data::tokenizer::Tokenizer::decode(&tok, &supervised);
        let Ok(reply) = qwen3::chat::parse_reply_as(&format, &inv, &text) else { continue };
        let calls: Vec<serde_json::Value> = reply.outputs.get("tool_calls").and_then(|c| c.as_str()).and_then(|c| serde_json::from_str(c).ok()).unwrap_or_default();
        let read_back = calls.first().is_some_and(|c| c["name"] == "probe_tool" && serde_json::from_str::<serde_json::Value>(c["arguments"].as_str().unwrap_or("null")).ok() == Some(serde_json::json!({"path": "a.txt"})));
        if read_back {
            return Ok(true);
        }
        seen.push(text);
    }
    Err(refuse(format!("writes the tool-call turn as {seen:?}, which the serving parser does not read back as the call (it reads <tool_call>{{\"name\": ..., \"arguments\": {{...}}}}</tool_call>)")))
}

/// Raw-text pretraining of a checkpoint. See the module doc.
#[derive(Clone, Debug)]
pub struct Pretrain {
    base: String,
    arch: Option<String>,
    models_dir: Option<String>,
    corpus: Option<PathBuf>,
    held_out: Option<PathBuf>,
    separator: Option<String>,
    steps: u32,
    batch: u32,
    block: u32,
    lr: f32,
    min_lr: Option<f32>,
    warmup: Option<u32>,
    weight_decay: f32,
    grad_clip: f32,
    grad_accum: u32,
    eval_every: u32,
    eval_batches: u32,
    strict_updates: bool,
    exit_entropy: Option<f32>,
    objectives: crate::ObjectiveSpec,
    teacher: Option<String>,
    ensemble: Vec<String>,
    utility: Option<UtilityProbeRequest>,
    probes: Option<ProbeRequest>,
    seed: Option<u64>,
    out_dir: Option<PathBuf>,
    device: Device,
    placed: bool,
    resume_state: Option<PathBuf>,
    checkpoint_every: u32,
    optimizer: Option<model::optimizer::OptimizerSpec>,
    schedule: Option<model::schedule::Schedule>,
    precision: model::TrainPrecision,
    /// This run as one rank of a data-parallel group.
    parallel: Option<crate::DataParallel>,
    stages: u32,
    pipeline_schedule: crate::PipelineSchedule,
    budget: model::Budget,
    clock: Option<std::sync::Arc<dyn model::RunClock>>,
    control: Option<model::RunControl>,
    checkpoint_at: CheckpointAt,
    milestones_dir: Option<PathBuf>,
    mixture: Option<model::DomainMixture>,
    head_skipping: bool,
    loop_passes: Option<u32>,
    /// How many ranks of the data-parallel group split the routed experts ([`Self::expert_parallel`]); 1 keeps every
    /// expert on every rank.
    expert_parallel: u32,
    mup: bool,
    tempo: Option<(model::pipetempo::StageLr, Option<f32>)>,
    initial_moments: Option<PathBuf>,
}

/// The milestones whose weights a pretraining run keeps ([`Pretrain::checkpoint_at`]).
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointAt {
    /// Step counts, each between 1 and the run's steps.
    #[serde(default)]
    pub steps: Vec<u32>,
    /// Token counts (forwarded over every rank): the checkpoint is the first step whose tokens reach each, within the
    /// run.
    #[serde(default)]
    pub tokens: Vec<u64>,
    /// Score the held-out corpus's texts under each kept checkpoint ([`crate::TextScoring`]).
    #[serde(default)]
    pub score: bool,
}

/// The most milestones one run keeps.
pub const MAX_MILESTONES: usize = 64;

impl CheckpointAt {
    /// Whether no milestone is named.
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty() && self.tokens.is_empty()
    }

    /// The step counts the milestones name for a run of `steps` steps forwarding `per_step` tokens a step, ascending
    /// and each once; a milestone outside the run is refused by name.
    fn steps_of(&self, steps: u32, per_step: u64) -> Result<Vec<u32>> {
        if self.steps.len() + self.tokens.len() > MAX_MILESTONES {
            return Err(Error::InvalidRequest(format!("Pretrain: checkpoint_at names {} milestones; at most {MAX_MILESTONES}", self.steps.len() + self.tokens.len())));
        }
        if self.score && self.is_empty() {
            return Err(Error::InvalidRequest("Pretrain: checkpoint_at scores the checkpoints it keeps, and names no milestone".to_string()));
        }
        let mut at = Vec::with_capacity(self.steps.len() + self.tokens.len());
        for &step in &self.steps {
            if step == 0 || step > steps {
                return Err(Error::InvalidRequest(format!("Pretrain: checkpoint_at step {step} is not between 1 and the run's {steps} steps")));
            }
            at.push(step);
        }
        for &tokens in &self.tokens {
            let step = tokens.div_ceil(per_step.max(1));
            if tokens == 0 || step > u64::from(steps) {
                return Err(Error::InvalidRequest(format!("Pretrain: checkpoint_at tokens {tokens} is not reached by a run of {steps} steps of {per_step} tokens")));
            }
            at.push(step as u32);
        }
        at.sort_unstable();
        at.dedup();
        Ok(at)
    }
}

/// Mixture weights a run can draw by: at least one domain, each named once with a finite weight of at least 0, some
/// weight above 0 (the domains themselves are checked against the corpus when it is opened).
fn check_mixture_weights(weights: &[(String, f64)]) -> Result<()> {
    if weights.is_empty() || weights.len() > data::token_shard::MAX_DOMAINS {
        return Err(Error::InvalidRequest(format!("Pretrain: mixture weighs 1 to {} domains, not {}", data::token_shard::MAX_DOMAINS, weights.len())));
    }
    for (i, (name, weight)) in weights.iter().enumerate() {
        if !(weight.is_finite() && *weight >= 0.0) {
            return Err(Error::InvalidRequest(format!("Pretrain: mixture weight of {name:?} is {weight}; a weight is finite and at least 0")));
        }
        if weights[..i].iter().any(|(n, _)| n == name) {
            return Err(Error::InvalidRequest(format!("Pretrain: mixture names {name:?} twice")));
        }
    }
    if weights.iter().all(|(_, w)| *w == 0.0) {
        return Err(Error::InvalidRequest("Pretrain: mixture gives no domain any weight".to_string()));
    }
    Ok(())
}

/// A checkpoint a run kept at a milestone ([`Pretrain::checkpoint_at`]).
#[derive(Clone, Debug, PartialEq)]
pub struct MilestoneCheckpoint {
    /// Updates applied when it was kept.
    pub step: u32,
    /// Tokens forwarded to reach it, over every rank.
    pub tokens: u64,
    /// The training FLOPs spent to reach it (forward, backward, recompute, optimizer); `None` where the architecture
    /// has no training pricer.
    pub flops: Option<u64>,
    /// The exported checkpoint directory.
    pub dir: PathBuf,
    /// `sha256:<hex>` of its weights file.
    pub weights_digest: String,
    /// The held-out texts it scored, when [`CheckpointAt::score`].
    pub scored: Option<crate::TextScores>,
}

impl MilestoneCheckpoint {
    /// The checkpoint as a report lists it: its step, tokens, FLOPs, weights digest and, when scored, the held-out
    /// totals per domain.
    pub fn report(&self) -> serde_json::Value {
        let scored = self.scored.as_ref().map(|s| {
            let domains: serde_json::Map<String, serde_json::Value> = s.by_domain().into_iter().map(|(name, d)| (name, serde_json::json!({"texts": d.texts, "tokens": d.tokens, "bytes": d.bytes, "nll": d.nll, "bits_per_byte": d.bits_per_byte()}))).collect();
            serde_json::json!({"texts": s.texts.len(), "domains": domains})
        });
        serde_json::json!({"step": self.step, "tokens": self.tokens, "flops": self.flops, "weights_sha256": self.weights_digest, "scored": scored})
    }
}

/// The documents a pretraining run measures as it trains ([`Pretrain::utility_probe`]).
#[derive(Clone, Debug)]
struct UtilityProbeRequest {
    candidates: PathBuf,
    target: PathBuf,
    every: u32,
    sketch_dim: usize,
}

/// The mechanistic probe passes a pretraining run takes as it trains ([`Pretrain::probes`]).
#[derive(Clone, Debug)]
struct ProbeRequest {
    every: u32,
    texts: Option<PathBuf>,
    induction_rows: u32,
}

/// What one pretraining run did.
#[derive(Clone, Debug, PartialEq)]
pub struct PretrainOutcome {
    pub status: FineTuneStatus,
    /// The trained checkpoint directory; `None` unless completed.
    pub checkpoint: Option<PathBuf>,
    /// `sha256:<hex>` of its weights file.
    pub weights_digest: Option<String>,
    pub base_digest: String,
    pub seed: u64,
    pub steps: u32,
    pub steps_completed: u32,
    pub resumed_at: Option<u32>,
    pub initial_loss: f32,
    pub final_loss: Option<f32>,
    /// `(step, train loss over the interval, held-out loss)` of every evaluation, those before a resume included.
    pub evaluations: Vec<(u32, f32, f32)>,
    pub documents: usize,
    pub tokens: usize,
    pub held_out_documents: usize,
    pub held_out_tokens: usize,
    /// The separator token and its id.
    pub separator: String,
    pub separator_id: u32,
    pub batch: u32,
    pub block: u32,
    pub lr: f32,
    /// The exit-entropy weight the run trained with (0 for a family without exit gates).
    pub exit_entropy: f32,
    /// `sha256:<hex>` of the training corpus's manifest: the corpus revision the run trained on
    /// ([`data::token_shard`]).
    pub corpus_revision: String,
    /// What the run showed the model, per domain and per document ([`model::exposure`]); `None` for a run that took
    /// no step.
    pub exposure: Option<model::exposure::ExposureLedger>,
    /// The auxiliary objective terms the run trained with, as given ([`Pretrain::objectives`]).
    pub objectives: crate::ObjectiveSpec,
    /// Each term's report for the last step this call took; empty without terms or steps.
    pub terms: Vec<crate::TermReport>,
    /// The optimizer the run trained with, every constant written out; `None`: the default AdamW.
    pub optimizer: Option<serde_json::Value>,
    /// The schedule the run trained with, every default written out; `None`: the default warmup-cosine.
    pub schedule: Option<serde_json::Value>,
    /// How the run was spread over ranks, cards and servers, as it ran ([`crate::ParallelReport`]).
    pub parallel: crate::ParallelReport,
    /// Every setting the run trained with, defaults included, as the trainer resolved them ([`Pretrain::check`]
    /// answers the same document before a run).
    pub resolved: serde_json::Value,
    /// What the run did in total, those steps before a resume included: steps attempted, applied and skipped, tokens
    /// forwarded and supervised.
    pub ledger: crate::RunLedger,
    /// What each step this call trained measured, in order ([`crate::StepWork`]).
    pub step_work: Vec<crate::StepWork>,
    /// The floating-point work of each kind of operation over the whole run, each figure classified
    /// (`calculated`/`estimated`/`unknown`, an unknown figure `null`), with the comparison against 6ND.
    pub operations: serde_json::Value,
    /// The hardware and software the run ran on (backend, adapter, device capabilities, CPU, memory, OS, build).
    pub hardware: serde_json::Value,
    /// Each linear's emulated low-precision GEMM numerics, every line saying "emulated"; `None` when every GEMM ran in
    /// f32 (the run's `train_precision` names none).
    pub emulated_gemm: Option<String>,
    /// The utility measurements this call took ([`Pretrain::utility_probe`]): the steps completed at each, and each
    /// candidate document's loss and gradient utility against the target, with what the measurement cost.
    pub utility: Vec<(u32, crate::utility_fit::DocumentUtilityReport)>,
    /// The mechanistic probe passes this call took ([`Pretrain::probes`]): the steps completed at each and what it
    /// measured, with its cost.
    pub probes: Vec<(u32, model::probes::ProbeReport)>,
    /// The checkpoints kept at the run's milestones, by step ([`Pretrain::checkpoint_at`]); empty without milestones.
    pub checkpoints: Vec<MilestoneCheckpoint>,
    /// What each segment this call trained did, by step, when the run is the PipeTempo experiment arm
    /// ([`Pretrain::pipetempo`]); empty for every other run.
    pub tempo: Vec<(u32, crate::TempoSegmentReport)>,
}

impl PretrainOutcome {
    /// The run's report: the document the served `pretrain` job answers with. Every measurement the run did not take
    /// is `null`, never 0.
    pub fn report(&self) -> serde_json::Value {
        let ledger = &self.ledger;
        let mut work = crate::finetune::work_json(&self.step_work);
        work["flops"] = self.operations.clone();
        let segments: Vec<serde_json::Value> = self.tempo.iter().map(|(step, s)| serde_json::json!({"step": step, "segment": s.to_json()})).collect();
        let tempo = (!segments.is_empty()).then(|| serde_json::json!({"experimental": true, "segments": segments}));
        serde_json::json!({
            "hardware": self.hardware,
            "status": match self.status { FineTuneStatus::Completed => "completed", FineTuneStatus::Cancelled => "cancelled" },
            "objective": "pretrain",
            "weights_sha256": self.weights_digest,
            "base_digest": self.base_digest,
            "seed": self.seed,
            "steps": self.steps,
            "steps_completed": self.steps_completed,
            "resumed_at": self.resumed_at,
            "initial_loss": self.initial_loss,
            "final_loss": self.final_loss,
            "evaluations": self.evaluations.iter().map(|(step, train, eval)| serde_json::json!({"step": step, "train_loss": train, "eval_loss": eval})).collect::<Vec<_>>(),
            "documents": self.documents,
            "held_out_documents": self.held_out_documents,
            "held_out_tokens": self.held_out_tokens,
            "separator": self.separator,
            "separator_id": self.separator_id,
            "batch": self.batch,
            "block": self.block,
            "lr": self.lr,
            "exit_entropy": self.exit_entropy,
            "objectives": self.objectives,
            "terms": self.terms,
            "emulated_gemm": self.emulated_gemm.as_deref().map(|g| g.lines().collect::<Vec<_>>()),
            "corpus_revision": self.corpus_revision,
            "exposure": self.exposure.as_ref().map(|ledger| exposure_json(&ledger.totals)),
            "optimizer": self.optimizer,
            "schedule": self.schedule,
            "parallel": self.parallel,
            "resolved": self.resolved,
            "updates": updates_json(ledger),
            "tokens": {
                "corpus": self.tokens,
                "forwarded": ledger.forwarded_tokens,
                "loss": ledger.loss_tokens,
                "scope": ledger.scope.name(),
                "counted_from_step": ledger.counted_from,
            },
            "work": work,
            "control": ledger.control.to_json(false),
            "budget": {
                "max_tokens": self.resolved["budget"]["max_tokens"],
                "max_seconds": self.resolved["budget"]["max_seconds"],
                "stopped": ledger.budget_stop.map(|stop| stop.to_json()),
            },
            "checkpoints": self.checkpoints.iter().map(MilestoneCheckpoint::report).collect::<Vec<_>>(),
            // The experimental arm's segments, never a synchronous schedule's steps; null for every other run.
            "pipetempo": tempo,
        })
    }
}

/// The run's exposure totals and per-domain exposure (the ledger without its per-document counts).
fn exposure_json(e: &model::exposure::Exposure) -> serde_json::Value {
    serde_json::json!({
        "complete": e.complete,
        "forwarded": e.forwarded_tokens,
        "loss": e.loss_tokens,
        "update": e.update_tokens,
        "discarded": e.discarded_tokens,
        "unique": e.unique_tokens,
        "domains": e.domains.iter().map(|d| serde_json::json!({"name": d.name, "loss": d.loss_tokens, "trainable": d.trainable_tokens, "epochs": d.epochs, "delivered_share": d.delivered_share, "requested_share": d.requested_share})).collect::<Vec<_>>(),
    })
}

/// The update counts of a run as a report states them: attempted, applied, skipped for non-finite values and declined
/// by the objective, the last two counted after `counted_from_step`.
fn updates_json(ledger: &crate::RunLedger) -> serde_json::Value {
    serde_json::json!({"attempted": ledger.attempted, "applied": ledger.applied, "skipped_nonfinite": ledger.skipped_nonfinite, "declined": ledger.declined(), "counted_from_step": ledger.counted_from})
}

/// What a pretraining run of some settings would train with, as [`Pretrain::check`] found it.
#[derive(Clone, Debug, PartialEq)]
pub struct PretrainPlan {
    /// The registry id of the architecture whose trainer would run.
    pub arch: String,
    /// The weight of the exit-distribution entropy in the objective (0 for an architecture without exit gates).
    pub exit_entropy: f32,
    /// The separator token every document would be followed by, and its id.
    pub separator: String,
    pub separator_id: u32,
    /// Every setting the run would train with, defaults included ([`PretrainOutcome::resolved`]).
    pub resolved: serde_json::Value,
}

impl Pretrain {
    /// Pretraining of `base`: a checkpoint file or directory, or a `vendor/repo` reference in the model store.
    pub fn from_pretrained(base: impl Into<String>) -> Pretrain {
        Pretrain {
            base: base.into(),
            arch: None,
            models_dir: None,
            corpus: None,
            held_out: None,
            separator: None,
            steps: 100,
            batch: 8,
            block: 256,
            lr: 1e-3,
            min_lr: None,
            warmup: None,
            weight_decay: 0.1,
            grad_clip: 1.0,
            grad_accum: 1,
            eval_every: 0,
            eval_batches: 8,
            strict_updates: false,
            exit_entropy: None,
            objectives: crate::ObjectiveSpec::default(),
            teacher: None,
            ensemble: Vec::new(),
            utility: None,
            probes: None,
            seed: None,
            out_dir: None,
            device: Device::default(),
            placed: false,
            resume_state: None,
            checkpoint_every: 0,
            optimizer: None,
            schedule: None,
            precision: model::TrainPrecision::default(),
            parallel: None,
            stages: 0,
            pipeline_schedule: crate::PipelineSchedule::GPipe,
            budget: model::Budget::default(),
            clock: None,
            control: None,
            checkpoint_at: CheckpointAt::default(),
            milestones_dir: None,
            mixture: None,
            head_skipping: false,
            loop_passes: None,
            expert_parallel: 1,
            mup: false,
            tempo: None,
            initial_moments: None,
        }
    }

    /// Train with the PipeTempo experiment arm instead of the synchronous schedule (arXiv:2612.17260,
    /// [`model::pipetempo`]): over a model cut into [`Self::stages`] pipeline stages (two or more, by an architecture
    /// whose trainer cuts stages), each step is a segment of [`Self::grad_accum`] micro-batches in which every stage
    /// updates its own weights on its own window of backwards (host AdamW at the run's betas and [`Self::weight_decay`],
    /// each stage's rate the run's times `stage_lr`'s factor of its window, each stage's window gradient clipped to
    /// `clip` on its own norm when given), with weight stashing and at most one update of staleness. Its updates are
    /// not the synchronous schedule's and are reported as the arm's: every step's progress carries its segment
    /// ([`crate::FineTuneProgress::tempo`]), the resolved settings name `pipetempo` as experimental and no pipeline
    /// schedule. The arm's state is saved at segment boundaries with the resume state, so a resumed run ends where the
    /// uninterrupted one does. Every setting it does not run (a selected optimizer or schedule, objective terms, a
    /// mixture, a data-parallel group, a precision other than fp32, evaluations, a budget, run control, a utility probe,
    /// mechanistic probes, head skipping, loop forcing, an exit-entropy weight) is refused by name before anything is
    /// read. Part of the run's resume identity.
    pub fn pipetempo(mut self, stage_lr: crate::StageLr, clip: Option<f32>) -> Self {
        self.tempo = Some((stage_lr, clip));
        self
    }

    /// The PipeTempo arm's settings ([`Self::pipetempo`]): the run's AdamW betas and weight decay.
    fn tempo_spec(&self) -> Option<model::pipetempo::TempoSpec> {
        self.tempo.map(|(stage_lr, clip)| {
            let adam = model::Adam::default();
            model::pipetempo::TempoSpec { adam_beta1: adam.beta1, adam_beta2: adam.beta2, adam_eps: adam.eps, weight_decay: self.weight_decay, stage_lr, clip }
        })
    }

    /// Skip the LM-head chunks that hold no supervised token in the forward and the backward (off by default): the
    /// loss and every gradient are the unskipped ones up to the order of the head's weight-gradient sum, and each step's
    /// work states what was not computed ([`crate::StepWork`]'s eliminated work). An architecture whose model cannot
    /// skip is refused by name before anything is read. Part of the run's resume identity when on.
    pub fn head_skipping(mut self, on: bool) -> Self {
        self.head_skipping = on;
        self
    }

    /// Train a looped model's first `passes` loops only (loop forcing): the exit distribution is over them, the last
    /// taking the remaining mass, and the deeper loops are not run. The checkpoint keeps its configuration, so it is
    /// served at every loop it declares. An architecture without loops to force is refused by name before anything is
    /// read, and a count outside the base's loops when the model is built. Part of the run's resume identity.
    pub fn loop_passes(mut self, passes: u32) -> Self {
        self.loop_passes = Some(passes);
        self
    }

    /// Split a mixture-of-experts model's routed experts over `degree` ranks of the run's data-parallel group
    /// ([`Self::data_parallel`]; expert parallelism, `model::moe::ep`): rank `i` computes expert shard `i` of every
    /// layer for every rank's tokens, which reach it and return in an all-to-all exchange each forward and backward,
    /// and holds that shard's weight gradients; the dense tensors stay replicated and reduce over the group as before.
    /// The step is the replicated group's within the reduction band (the expert GEMMs sum in another order). 1 (the
    /// default) keeps every expert on every rank. The degree must divide the group's size: below it, its consecutive
    /// ranks form an expert group, every expert group exchanges in the same all-to-all of the group
    /// ([`model::SubGroup`]) and each expert's gradient reduces over every rank with the dense tensors. The experts
    /// must split evenly over the degree; a degree above one is
    /// refused by name for an architecture without routed experts, without a group, and beside a sharded state, a
    /// utility probe or probe passes. Part of the run's resume identity when above one.
    pub fn expert_parallel(mut self, degree: u32) -> Self {
        self.expert_parallel = degree;
        self
    }

    /// Start a fresh run's AdamW moments from the file at `path` instead of zeros: a `brain-moments/1` file (what
    /// `OptimizerMigration::migrate_file` writes for a grown model from its parent's state) or a run's saved training
    /// state. Every parameter the run optimises must have its moments there at its size and the file may name no
    /// other; a mismatch fails before the first step, naming the parameter. A resumed run continues its own moments
    /// and ignores the file. The moments go into the model's own AdamW state, so a selected optimizer (or muP's role
    /// groups) is refused by name before anything is read, as is a sharded optimizer state at the first step.
    pub fn initial_moments(mut self, path: impl Into<PathBuf>) -> Self {
        self.initial_moments = Some(path.into());
        self
    }

    /// Train a muP-initialized base with muP's learning rates (off by default): every tensor's rate is
    /// [`Self::lr`] times the `lr_scale` its initialization recorded in the base's `init.json`
    /// ([`crate::InitManifest`]: `width / base_width` divides the rate of the hidden matrices, routers and the head),
    /// applied through the run's optimizer as role groups (AdamW at [`Self::weight_decay`] unless
    /// [`Self::optimizer`] names a rule; one that already gives those roles a group is refused). The resolved
    /// settings state the multiplier and the per-tensor groups. A base whose initialization is not muP, or whose
    /// embedding is tied to its head, is refused by name before the corpus is read. Part of the run's resume identity
    /// through its optimizer.
    pub fn mup(mut self, on: bool) -> Self {
        self.mup = on;
        self
    }

    /// Draw the training documents from a mixture of the corpus's domains instead of shuffled epochs: each named domain
    /// at its requested share of the records (smooth weighted round robin, delivered within one record of the share at
    /// every prefix), a domain left out not trained, and `exhaustion` saying what a domain that has delivered every
    /// document once does ([`crate::Exhaustion`]). The report's exposure states each domain's requested and delivered
    /// share and epochs. A JSONL corpus's domains are its records' `domain`s (`text` when a record names none). Part of
    /// the run's resume identity.
    pub fn mixture(mut self, weights: Vec<(String, f64)>, exhaustion: crate::Exhaustion) -> Self {
        self.mixture = Some(model::DomainMixture { weights, exhaustion });
        self
    }

    /// Keep the weights at these milestones (see [`CheckpointAt`]): each exported like the final checkpoint after the
    /// step that reaches it, listed in [`PretrainOutcome::checkpoints`] with its tokens, FLOPs and weights digest and,
    /// with `score`, the held-out texts it scores. A kept checkpoint is a base a new run starts from (a fork, a new run
    /// identity), never a resume of this one. Not part of the resume identity: it changes what is kept, not what is
    /// trained.
    pub fn checkpoint_at(mut self, at: CheckpointAt) -> Self {
        self.checkpoint_at = at;
        self
    }

    /// Where the milestone checkpoints are written, as `step-<N>` directories (default `milestones` in the out
    /// directory). A resumed run finds the ones its earlier attempts kept here, so a caller whose out directory does
    /// not outlive an attempt names one that does.
    pub fn milestones_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.milestones_dir = Some(dir.into());
        self
    }

    /// Tokens one step forwards over every rank: rows of `block` tokens, `batch` a micro-batch, `grad_accum`
    /// micro-batches a step.
    fn tokens_per_step(&self) -> u64 {
        u64::from(self.batch) * u64::from(self.block) * u64::from(self.grad_accum) * self.parallel.as_ref().map_or(1, crate::DataParallel::world) as u64
    }

    /// Steer the run while it trains through `handle` ([`crate::RunControl`]): every [`crate::ControlUpdate`] sent
    /// on it (a learning-rate scale, a checkpoint now, a step to stop after, domain weights) applies at the next step
    /// boundary, is recorded with that step in the report's `control`, and is carried by the [`Self::resume_state`],
    /// so a resumed run stays under it. A checkpoint now needs a resume state; domain weights need data with
    /// weighted domains; an update the run cannot honour is recorded as refused and changes nothing.
    pub fn run_control(mut self, handle: crate::RunControl) -> Self {
        self.control = Some(handle);
        self
    }

    /// Stop after the step at which the run has forwarded this many tokens, completed: the checkpoint is written as at
    /// its last step, and the report states the limit, what was used and the overshoot. Counted over the whole run, a
    /// resumed run's earlier steps included (and over every rank of a data-parallel group).
    pub fn max_tokens(mut self, tokens: u64) -> Self {
        self.budget.max_tokens = Some(tokens);
        self
    }

    /// Stop after the step at which the run has spent this many seconds in its training loop, completed, as
    /// [`Self::max_tokens`] does (rank 0's clock decides for a data-parallel group).
    pub fn max_seconds(mut self, seconds: f64) -> Self {
        self.budget.max_seconds = Some(seconds);
        self
    }

    /// The clock the run's seconds are counted by (default the system's monotonic clock): a test that holds a run to
    /// [`Self::max_seconds`] owns its time this way.
    pub fn clock(mut self, clock: std::sync::Arc<dyn model::RunClock>) -> Self {
        self.clock = Some(clock);
        self
    }

    /// What the run stores each trainable parameter as (see [`crate::ChatFullFineTune::train_precision`]): one typed
    /// value, parsed from `state=int8,sr=on,...` by [`model::TrainPrecision::parse`]; fp32 everywhere by default. A
    /// choice the architecture's trainer does not run is refused by name before the corpus is read.
    pub fn train_precision(mut self, precision: model::TrainPrecision) -> Self {
        self.precision = precision;
        self
    }

    /// Train as one rank of a data-parallel group ([`crate::DataParallel`]): every rank runs this pretraining with the
    /// same settings and the same [`Self::seed`], each trains on its own share of the windows drawn (window `n` of the
    /// run's stream goes to rank `n % world`), and every step's gradients are reduced over the group, sharded as the
    /// group's [`crate::DataParallel::sharding`] says. Rank 0 alone writes the checkpoint.
    pub fn data_parallel(mut self, rank: crate::DataParallel) -> Self {
        self.parallel = Some(rank);
        self
    }

    /// Cut the model into exactly this many pipeline stages (see [`crate::ChatFullFineTune::stages`]); an
    /// architecture whose trainer lays itself out refuses a count by name.
    pub fn stages(mut self, stages: u32) -> Self {
        self.stages = stages;
        self
    }

    /// The order a pipelined model's stages run each step's micro-batches in: GPipe (the default; every forward, then
    /// every backward) or 1F1B (warm-up forwards, then a forward and a backward in turn), which compute the same
    /// gradients. Each step's progress carries what its stages measured ([`crate::FineTuneProgress::pipeline`]). An
    /// architecture whose trainer cuts no stages refuses a schedule other than GPipe by name, and so does a run whose
    /// model ends up as one stage.
    pub fn pipeline_schedule(mut self, schedule: crate::PipelineSchedule) -> Self {
        self.pipeline_schedule = schedule;
        self
    }

    /// The architecture of the base when the checkpoint does not tell it.
    pub fn arch(mut self, id: impl Into<String>) -> Self {
        self.arch = Some(id.into());
        self
    }
    /// The models directory a `vendor/repo` base resolves in.
    pub fn models_dir(mut self, dir: impl Into<String>) -> Self {
        self.models_dir = Some(dir.into());
        self
    }
    /// The training corpus (required): a JSONL file of `{"text": ...}` documents, or a token corpus directory
    /// written with this checkpoint's tokenizer.
    pub fn corpus(mut self, path: impl Into<PathBuf>) -> Self {
        self.corpus = Some(path.into());
        self
    }
    /// A held-out corpus (JSONL or a token corpus directory), scored every [`Self::eval_every`] steps and never
    /// trained on.
    pub fn held_out(mut self, path: impl Into<PathBuf>) -> Self {
        self.held_out = Some(path.into());
        self
    }
    /// The special token every document is followed by (default `<|endoftext|>`; the vocabulary must hold it).
    pub fn separator(mut self, token: impl Into<String>) -> Self {
        self.separator = Some(token.into());
        self
    }
    /// Optimizer steps (default 100).
    pub fn steps(mut self, steps: u32) -> Self {
        self.steps = steps;
        self
    }
    /// Rows per micro-batch (default 8).
    pub fn batch(mut self, rows: u32) -> Self {
        self.batch = rows;
        self
    }
    /// Tokens per row (default 256), at most the model's positions.
    pub fn block(mut self, tokens: u32) -> Self {
        self.block = tokens;
        self
    }
    /// The peak learning rate (default 1e-3).
    pub fn lr(mut self, lr: f32) -> Self {
        self.lr = lr;
        self
    }
    /// The rate the cosine decays to (default a tenth of the peak).
    pub fn min_lr(mut self, lr: f32) -> Self {
        self.min_lr = Some(lr);
        self
    }
    /// Linear warmup steps (default a twentieth of the run).
    pub fn warmup(mut self, steps: u32) -> Self {
        self.warmup = Some(steps);
        self
    }
    /// AdamW's decoupled weight decay (default 0.1).
    pub fn weight_decay(mut self, decay: f32) -> Self {
        self.weight_decay = decay;
        self
    }
    /// The global gradient-norm clip (default 1; 0 turns it off).
    pub fn grad_clip(mut self, clip: f32) -> Self {
        self.grad_clip = clip;
        self
    }
    /// Micro-batches summed into one optimizer step (default 1).
    pub fn grad_accum(mut self, micro_batches: u32) -> Self {
        self.grad_accum = micro_batches;
        self
    }
    /// Score the held-out corpus every this-many steps (default 0: never; needs [`Self::held_out`]).
    pub fn eval_every(mut self, steps: u32) -> Self {
        self.eval_every = steps;
        self
    }
    /// Batches of held-out windows one evaluation averages (default 8).
    pub fn eval_batches(mut self, batches: u32) -> Self {
        self.eval_batches = batches;
        self
    }
    /// The weight of the exit-distribution entropy in the objective of a family with exit gates (a looped decoder):
    /// `loss - beta * H(p)` over the supervised positions, which keeps pretraining from collapsing the exit mass onto
    /// one depth. Default [`PRETRAIN_EXIT_ENTROPY`] for such a family, 0 for every other; `0` turns it off, and a
    /// non-zero weight is refused by a family without exit gates.
    pub fn exit_entropy(mut self, beta: f32) -> Self {
        self.exit_entropy = Some(beta);
        self
    }

    /// Abort at the first step whose loss or gradient is not finite (default: skip it).
    pub fn strict_updates(mut self, strict: bool) -> Self {
        self.strict_updates = strict;
        self
    }
    /// Auxiliary objective terms trained beside the next-token loss (`model::objectives`: z-loss, label smoothing,
    /// multi-token prediction, an intermediate-layer head, full or top-K distillation, hidden-state alignment), each
    /// weighted and active over an interval of updates; a term the architecture's trainer cannot run is refused by
    /// name before training. The step loss and held-out loss stay the next-token loss; each term reports its own
    /// loss, weight and contribution on every step ([`crate::FineTuneProgress::terms`]). Default: none.
    pub fn objectives(mut self, spec: crate::ObjectiveSpec) -> Self {
        self.objectives = spec;
        self
    }
    /// Measure each document of the JSONL `candidates` corpus (its loss, and its gradient's inner product with the
    /// gradient of the JSONL `target` corpus through a `sketch_dim`-row sketch, as [`crate::DocumentUtility`]) every
    /// `every` steps as the run trains, the first before the first step and the last on the final weights when the
    /// cadence lands on the end: what an orchestrator reads to decide what the run should see next. The measurement
    /// changes nothing the run trains with; its results and cost are in [`PretrainOutcome::utility`].
    pub fn utility_probe(mut self, candidates: impl Into<PathBuf>, target: impl Into<PathBuf>, every: u32, sketch_dim: usize) -> Self {
        self.utility = Some(UtilityProbeRequest { candidates: candidates.into(), target: target.into(), every, sketch_dim });
        self
    }
    /// Take a mechanistic probe pass ([`crate::MechanisticProbing`]'s measurements) every `every` steps as the run
    /// trains, the first before the first step and the last on the final weights when the cadence lands on the end:
    /// over the first `block` positions of each text of the JSONL `texts` corpus (when given) and `induction_rows`
    /// rows of the induction set drawn from the run's seed. The passes change nothing the run trains with; what they
    /// measured and cost is in [`PretrainOutcome::probes`]. Off by default.
    pub fn probes(mut self, every: u32, texts: Option<PathBuf>, induction_rows: u32) -> Self {
        self.probes = Some(ProbeRequest { every, texts, induction_rows });
        self
    }
    /// The teacher a `distill` or `hidden_align` term reads: a checkpoint of the base's architecture (a file,
    /// directory or `vendor/repo` in the model store; for `distill`, with the base's vocabulary).
    pub fn teacher(mut self, base: impl Into<String>) -> Self {
        self.teacher = Some(base.into());
        self
    }
    /// Further teachers a `distill` term reads beside [`Self::teacher`]: it then distils the mean of every teacher's
    /// distribution at its temperature (an ensemble of at most [`model::objectives::MAX_ENSEMBLE`] teachers, each of the
    /// base's architecture and vocabulary). A `hidden_align` term reads one teacher and is refused beside an ensemble.
    /// Part of the run's resume identity.
    pub fn ensemble_teachers<S: Into<String>>(mut self, bases: impl IntoIterator<Item = S>) -> Self {
        self.ensemble = bases.into_iter().map(Into::into).collect();
        self
    }
    /// The seed of the window draws (default a random draw, or the one a resumed state was saved with).
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }
    /// Where the prepared corpus and the checkpoint go (required). One directory per run.
    pub fn out_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.out_dir = Some(dir.into());
        self
    }
    /// The device the run is placed on.
    pub fn device(mut self, device: Device) -> Self {
        self.device = device;
        self
    }
    /// Run on the device this thread is already scoped to (see [`crate::ChatFullFineTune::placed`]).
    pub fn placed(mut self, on: bool) -> Self {
        self.placed = on;
        self
    }
    /// Exact resume through this training-state file (see [`crate::ChatFullFineTune::resume_state`]).
    pub fn resume_state(mut self, path: impl Into<PathBuf>) -> Self {
        self.resume_state = Some(path.into());
        self
    }
    /// Also save the resume state every this-many steps (default 0: only when stopped).
    pub fn checkpoint_every(mut self, steps: u32) -> Self {
        self.checkpoint_every = steps;
        self
    }

    /// The update rule of every tensor and its parameter groups (default: AdamW with [`Self::weight_decay`]); see
    /// [`crate::OptimizerSpec::from_json`] for the JSON form. Part of the run's resume identity.
    pub fn optimizer(mut self, spec: model::optimizer::OptimizerSpec) -> Self {
        self.optimizer = Some(spec);
        self
    }
    /// The learning-rate and weight-decay schedule, as factors of [`Self::lr`] and [`Self::weight_decay`] (default:
    /// warmup then cosine to [`Self::min_lr`]); see [`crate::Schedule::from_json`]. Part of the run's
    /// resume identity.
    pub fn schedule(mut self, schedule: model::schedule::Schedule) -> Self {
        self.schedule = Some(schedule);
        self
    }

    /// Check these settings against the base before anything is trained: the base resolves, its architecture has a
    /// full-parameter trainer that runs the precision and stage count asked for, the row fits the model's positions,
    /// the vocabulary holds the separator and the optimiser's plan is one the trainer accepts. Reads the base's config
    /// and tokenizer only (no weight, no corpus), so a scheduler can refuse a run before it is queued;
    /// [`Self::run_with`] makes the same checks.
    ///
    /// # Errors
    /// The refusal [`Self::run_with`] would give for the same settings, before it reads anything else.
    pub fn check(&self) -> Result<PretrainPlan> {
        let base = self.resolve()?;
        self.milestone_steps()?;
        let (separator, separator_id) = self.separator_of(&PretrainBase::read_tokenizer(&base.model_dir)?)?;
        let (opts, exit_entropy) = self.plan(&base, self.seed.unwrap_or_default())?;
        let resolved = self.resolved(&base, &opts, &separator, self.seed);
        Ok(PretrainPlan { arch: base.arch, exit_entropy, separator, separator_id, resolved })
    }

    /// What this run asks of a card: one rank's full-parameter footprint at one micro-batch of `batch` rows of
    /// `block` tokens (see [`crate::ChatFullFineTune::footprint`]); a model, not a measurement.
    ///
    /// # Errors
    /// The base is not found or is of an architecture without a full-parameter trainer.
    pub fn footprint(&self) -> Result<crate::TrainFootprint> {
        let base = self.resolve()?;
        crate::full_finetune::sharded_footprint_of(&base.open, self.block, self.batch, crate::Sharding::Replicated, 1, &self.precision)
    }

    /// How a pretraining run over `world` ranks on cards of `card_bytes` each shards, and what each rank then asks of
    /// its card: the rule of [`crate::ChatFullFineTune::sharding_plan`] over this run's micro-batch and precision.
    ///
    /// # Errors
    /// The refusals of [`crate::ChatFullFineTune::sharding_plan`].
    pub fn sharding_plan(&self, world: usize, card_bytes: Option<u64>, asked: Option<crate::Sharding>) -> Result<crate::ShardingPlan> {
        let base = self.resolve()?;
        let precision = &self.precision;
        // Expert parallelism runs with a replicated state ([`Self::expert_parallel`]).
        let admits = |s: crate::Sharding| match self.expert_parallel > 1 && !s.is_replicated() {
            true => Err(format!("expert parallelism over {} ranks runs with a replicated state", self.expert_parallel)),
            false => s.admits(precision),
        };
        crate::full_finetune::pick_sharding(world, card_bytes, asked, admits, |s| crate::full_finetune::sharded_footprint_of(&base.open, self.block, self.batch, s, world, precision))
    }

    /// The base, its architecture's trainer and the checks that need nothing but the base's config: the layout over
    /// the hardware and the row against the model's positions.
    fn resolve(&self) -> Result<PretrainBase> {
        if self.batch == 0 || self.block < 2 || self.grad_accum == 0 {
            return Err(Error::InvalidRequest("Pretrain: batch and grad_accum must be at least 1 and block at least 2".to_string()));
        }
        let store_root = loader::model_dir::resolve(self.models_dir.as_deref());
        let (weights, model_dir, _) = loader::model_dir::resolve_base(&self.base, store_root.as_deref()).map_err(Error::ModelNotFound)?;
        let arch = match self.arch.as_deref() {
            Some(named) => named,
            None => crate::study::arch_of_checkpoint(&model_dir).map_or("qwen3", |a| a.id),
        };
        let chat = chat_entry(arch)?;
        if let Some((_, clip)) = self.tempo {
            if !chat.pipelined {
                return Err(Error::InvalidRequest(format!("Pretrain: PipeTempo (experimental) runs over pipeline stages, and the {} architecture's trainer cuts its model into none", chat.model)));
            }
            if self.stages < 2 {
                return Err(Error::InvalidRequest("Pretrain: PipeTempo (experimental) runs over two or more pipeline stages; ask for them with stages".to_string()));
            }
            if self.pipeline_schedule != crate::PipelineSchedule::GPipe {
                return Err(Error::InvalidRequest(format!("Pretrain: PipeTempo (experimental) runs its own order of micro-batches, not the {} schedule; name one of the two", self.pipeline_schedule.name())));
            }
            if self.parallel.is_some() {
                return Err(Error::InvalidRequest("Pretrain: PipeTempo (experimental): a data-parallel group is not run by this arm; train it with the synchronous schedule".to_string()));
            }
            if clip.is_some_and(|c| !(c.is_finite() && c > 0.0)) {
                return Err(Error::InvalidRequest("Pretrain: PipeTempo (experimental): clip must be a positive finite norm".to_string()));
            }
        }
        self.layout().check("Pretrain", &chat)?;
        if self.head_skipping && !chat.head_skipping {
            return Err(Error::InvalidRequest(format!("Pretrain: head skipping asked for, and the {} architecture's model has no selective LM-head chunks", chat.model)));
        }
        if let Some(path) = &self.initial_moments {
            if self.optimizer.is_some() || self.mup {
                return Err(Error::InvalidRequest("Pretrain: initial moments go into the model's own AdamW state, and this run selects an optimizer (or muP's role groups) that keeps its state on the host".to_string()));
            }
            if !path.is_file() {
                return Err(Error::InvalidRequest(format!("Pretrain: the initial moments file {} does not exist", path.display())));
            }
        }
        match self.expert_parallel {
            0 => return Err(Error::InvalidRequest("Pretrain: expert_parallel must be at least 1".to_string())),
            1 => {}
            degree if !chat.expert_parallel => return Err(Error::InvalidRequest(format!("Pretrain: expert parallelism over {degree} ranks asked for, and the {} architecture's model has no routed experts to split", chat.model))),
            // A rank's group is checked here when the run has one; one checked before its ranks exist (a served
            // admission) is held to its layout there, and the run refuses a degree without a group (`run_with`).
            degree => {
                if let Some(rank) = &self.parallel {
                    rank.expert_group(degree).map_err(|e| Error::InvalidRequest(format!("Pretrain: {e}")))?;
                }
            }
        }
        match self.loop_passes {
            Some(0) => return Err(Error::InvalidRequest("Pretrain: loop_passes must be at least 1".to_string())),
            Some(passes) if !chat.loop_forcing => return Err(Error::InvalidRequest(format!("Pretrain: loop forcing to {passes} passes asked for, and the {} architecture's trainer has no loops to force", chat.model))),
            _ => {}
        }
        let open = (chat.checkpoint_path)(&weights, &model_dir);
        let build = (chat.build_options)(&open).map_err(|e| Error::Backend(format!("Pretrain: {e}")))?;
        let mup = if self.mup { Some(mup_of(&model_dir)?) } else { None };
        if let Some(positions) = crate::full_finetune::positions_of(&open) {
            if u64::from(self.block) > positions {
                return Err(Error::InvalidRequest(format!("Pretrain: block {} is longer than the model's {positions} positions", self.block)));
            }
        }
        let teacher = match (&self.teacher, self.objectives.needs_teacher()) {
            (Some(named), true) => {
                let (weights, dir, _) = loader::model_dir::resolve_base(named, store_root.as_deref()).map_err(Error::ModelNotFound)?;
                Some((chat.checkpoint_path)(&weights, &dir))
            }
            (None, true) => return Err(Error::InvalidRequest("Pretrain: a distill or hidden_align objective term needs a teacher; call .teacher(base)".to_string())),
            (Some(_), false) => return Err(Error::InvalidRequest("Pretrain: a teacher was given but no objective term reads it".to_string())),
            (None, false) => None,
        };
        if !self.ensemble.is_empty() && teacher.is_none() {
            return Err(Error::InvalidRequest("Pretrain: an ensemble of teachers extends the teacher of a distill term; call .teacher(base) first".to_string()));
        }
        self.objectives.check_ensemble(self.ensemble.len()).map_err(|e| Error::InvalidRequest(format!("Pretrain: {e}")))?;
        let ensemble = self
            .ensemble
            .iter()
            .map(|named| {
                let (weights, dir, _) = loader::model_dir::resolve_base(named, store_root.as_deref()).map_err(Error::ModelNotFound)?;
                Ok((chat.checkpoint_path)(&weights, &dir))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(PretrainBase { arch: arch.to_string(), chat, open, model_dir, teacher, build, mup, ensemble })
    }

    /// The milestone steps, checked: within the run and at most [`MAX_MILESTONES`].
    fn milestone_steps(&self) -> Result<Vec<u32>> {
        self.checkpoint_at.steps_of(self.steps, self.tokens_per_step())
    }

    fn layout(&self) -> FullLayout<'_> {
        FullLayout { precision: &self.precision, parallel: self.parallel.as_ref(), stages: self.stages, schedule: self.pipeline_schedule }
    }

    /// The separator token documents are followed by: the one named, else the vocabulary's document separator.
    fn separator_of(&self, tok: &data::qwen_tokenizer::QwenBpe) -> Result<(String, u32)> {
        match &self.separator {
            Some(named) => {
                let id = tok.special_id(named).ok_or_else(|| Error::InvalidRequest(format!("Pretrain: the vocabulary has no special token {named:?} to separate documents with; name one with separator")))?;
                Ok((named.clone(), id))
            }
            None => data::text_record::document_separator(tok).map_err(|e| Error::InvalidRequest(format!("Pretrain: {e}; name a separator"))),
        }
    }

    /// The optimiser's validated options with `seed`, and the exit-entropy weight they carry.
    fn plan(&self, base: &PretrainBase, seed: u64) -> Result<(model::FitOpts, f32)> {
        if let Some(mixture) = &self.mixture {
            check_mixture_weights(&mixture.weights)?;
        }
        let (chat, teacher) = (&base.chat, base.teacher.as_deref());
        let exit_entropy = crate::full_finetune::exit_entropy_for(chat, self.exit_entropy, PRETRAIN_EXIT_ENTROPY)?;
        let optimizer = match &base.mup {
            Some(mup) => Some(self.mup_optimizer(mup.clone())?),
            None => self.optimizer.clone(),
        };
        let requested = self.layout().apply(model::FitOpts {
            batch_size: self.batch,
            min_lr: self.min_lr.unwrap_or(self.lr / 10.0),
            warmup: self.warmup.unwrap_or((self.steps / 20).max(1)),
            weight_decay: self.weight_decay,
            grad_clip: self.grad_clip,
            grad_accum: self.grad_accum,
            eval_interval: self.eval_every,
            eval_batches: self.eval_batches,
            strict_updates: self.strict_updates,
            exit_entropy,
            budget: self.budget,
            clock: self.clock.clone(),
            control: self.control.clone(),
            // The initial loss is the first step's: a pretraining step is long, and five probe forwards cost a
            // third of one.
            initial_probe_batches: 0,
            objectives: self.objectives.clone(),
            teacher: teacher.map(Path::to_path_buf),
            teacher_ensemble: base.ensemble.clone(),
            optimizer,
            schedule: self.schedule.clone(),
            mixture: self.mixture.clone(),
            head_skipping: self.head_skipping,
            loop_passes: self.loop_passes,
            initial_moments: self.initial_moments.clone(),
            expert_parallel: self.parallel.as_ref().map(|rank| rank.expert_group(self.expert_parallel)).transpose().map_err(|e| Error::InvalidRequest(format!("Pretrain: {e}")))?.flatten(),
            ..fit_opts(self.steps, self.block, self.lr, seed)
        });
        let opts = model::training_plan::ValidatedTrainingPlan::build(requested, &[]).map_err(|e| Error::InvalidRequest(format!("Pretrain: {e}")))?.into_opts();
        if self.tempo.is_some() {
            model::pipetempo::refuse_unrun(&opts).map_err(|e| Error::InvalidRequest(format!("Pretrain: {e}")))?;
        }
        Ok((opts, exit_entropy))
    }

    /// The run's optimizer under muP's learning rates ([`Self::mup`]): the selected one (AdamW at
    /// [`Self::weight_decay`] by default) with the rate of every role muP scales divided by the width multiplier.
    fn mup_optimizer(&self, mup: (model::init_spec::Mup, Vec<model::roles::ParamRole>)) -> Result<model::optimizer::OptimizerSpec> {
        let (mup, roles) = mup;
        let mut spec = match &self.optimizer {
            Some(spec) => spec.clone(),
            None => {
                let adam = model::Adam::default();
                let rule = crate::RuleChoice::from_json(&serde_json::json!({"rule": "adamw", "beta1": adam.beta1, "beta2": adam.beta2, "eps": adam.eps, "weight_decay": self.weight_decay})).map_err(|e| Error::InvalidRequest(format!("Pretrain: {e}")))?;
                model::optimizer::OptimizerSpec::uniform(rule)
            }
        };
        let lr_scale = mup.base_width as f32 / mup.width as f32;
        for role in roles {
            if spec.groups.iter().any(|g| g.role == role) {
                return Err(Error::InvalidRequest(format!("Pretrain: muP sets the learning rate of the {} role, and the optimizer already gives it a group; drop that group or train without mup", role.name())));
            }
            spec.groups.push(model::optimizer::GroupSpec { role, rule: None, lr_scale, weight_decay: None });
        }
        Ok(spec)
    }

    /// Every effective setting of a run with the validated options `opts`, defaults included: what a caller can
    /// compare two runs by. `seed` is the run's (`None` before a run has drawn one).
    fn resolved(&self, base: &PretrainBase, opts: &model::FitOpts, separator: &str, seed: Option<u64>) -> serde_json::Value {
        let arch = base.arch.as_str();
        let precision = if opts.precision.is_default() { "fp32".to_string() } else { format!("{:?}", opts.precision) };
        serde_json::json!({
            "arch": arch,
            "steps": opts.steps,
            "batch": opts.batch_size,
            "block": opts.block_size,
            "grad_accum": opts.grad_accum,
            // A selected optimizer and schedule as their own documents state them (every constant written out); the
            // defaults as the model's own AdamW step and warmup-cosine curve run them.
            "optimizer": match &opts.optimizer {
                Some(spec) => serde_json::json!({"spec": spec.to_json(), "lr": opts.lr, "weight_decay": opts.weight_decay, "grad_clip": opts.grad_clip}),
                None => serde_json::json!({"rule": "adamw", "lr": opts.lr, "weight_decay": opts.weight_decay, "beta1": opts.adam.beta1, "beta2": opts.adam.beta2, "eps": opts.adam.eps, "grad_clip": opts.grad_clip}),
            },
            "schedule": match &opts.schedule {
                Some(schedule) => serde_json::json!({"spec": schedule.to_json(), "peak_lr": opts.lr}),
                None => serde_json::json!({"kind": "warmup_cosine", "unit": "steps", "warmup": opts.warmup, "decay_steps": opts.decay_iters, "peak_lr": opts.lr, "min_lr": opts.min_lr}),
            },
            // The scalar settings by the names a request gives them, as the run took them.
            "lr": opts.lr,
            "min_lr": opts.min_lr,
            "warmup": opts.warmup,
            "weight_decay": opts.weight_decay,
            "grad_clip": opts.grad_clip,
            "objectives": opts.objectives,
            "eval_every": opts.eval_interval,
            "eval_batches": opts.eval_batches,
            "separator": separator,
            "seed": seed,
            "exit_entropy": opts.exit_entropy,
            "train_precision": precision,
            "sharding": opts.sharding,
            "world_size": self.parallel.as_ref().map_or(1, crate::DataParallel::world),
            "expert_parallel": self.expert_parallel,
            "stages": opts.stages,
            // The PipeTempo arm runs no synchronous schedule: it is named as the experimental arm it is.
            "pipeline_schedule": if self.tempo.is_some() { serde_json::Value::Null } else { serde_json::json!(opts.pipeline_schedule.name()) },
            "pipetempo": self.tempo_spec().map(|spec| serde_json::json!({"experimental": true, "spec": spec})),
            "strict_updates": opts.strict_updates,
            "checkpoint_every": self.checkpoint_every,
            "budget": {"max_tokens": opts.budget.max_tokens, "max_seconds": opts.budget.max_seconds},
            "mixture": opts.mixture.as_ref().map(|m| serde_json::json!({"weights": m.weights.iter().map(|(d, w)| (d.clone(), serde_json::json!(w))).collect::<serde_json::Map<_, _>>(), "exhaustion": format!("{:?}", m.exhaustion).to_lowercase()})),
            "checkpoint_at": {"steps": self.checkpoint_at.steps, "tokens": self.checkpoint_at.tokens, "score": self.checkpoint_at.score},
            "head_skipping": opts.head_skipping,
            "loop_passes": opts.loop_passes,
            "initial_moments": opts.initial_moments.as_ref().map(|p| p.display().to_string()),
            "mup": base.mup.as_ref().map(|(m, _)| serde_json::json!({"base_width": m.base_width, "width": m.width, "lr_scale": m.base_width as f32 / m.width as f32})),
            // What the base's configuration builds into the model (loop arrangement and memory, residual width,
            // attention scale): part of the run's identity through the base's digest.
            "build": base.build,
        })
    }

    /// Run to completion.
    pub fn run(&self) -> Result<PretrainOutcome> {
        self.run_with(&CancelToken::default(), |_| {})
    }

    /// Run, reporting every optimizer step (and every evaluation, on its step) and stopping at the next step boundary
    /// once `cancel` fires.
    pub fn run_with(&self, cancel: &CancelToken, mut on_progress: impl FnMut(&FineTuneProgress)) -> Result<PretrainOutcome> {
        let corpus = self.corpus.as_deref().ok_or_else(|| Error::MissingArgument("Pretrain: no corpus; call .corpus(path)".to_string()))?;
        let out_dir = self.out_dir.as_deref().ok_or_else(|| Error::MissingArgument("Pretrain: no out directory; call .out_dir(path)".to_string()))?;
        if self.eval_every > 0 && self.held_out.is_none() {
            return Err(Error::InvalidRequest("Pretrain: eval_every needs a held-out corpus".to_string()));
        }
        if self.checkpoint_at.score && self.held_out.is_none() {
            return Err(Error::InvalidRequest("Pretrain: checkpoint_at scores the held-out corpus under each kept checkpoint, and the run has none".to_string()));
        }
        // Every check that needs no corpus and no weight comes first: a refused run reads and writes nothing.
        let base = self.resolve()?;
        if self.expert_parallel > 1 && self.parallel.is_none() {
            return Err(Error::InvalidRequest(format!("Pretrain: expert parallelism over {} ranks splits the experts over the ranks of a data-parallel group; train as a rank of one (data_parallel)", self.expert_parallel)));
        }
        let PretrainBase { arch, chat, open, model_dir, teacher, ensemble, .. } = &base;
        let milestones = self.milestone_steps()?;
        let milestones_dir = self.milestones_dir.clone().unwrap_or_else(|| out_dir.join("milestones"));
        let tok_path = model_dir.join("tokenizer.json");
        let tok = PretrainBase::read_tokenizer(model_dir)?;
        let (separator, separator_id) = self.separator_of(&tok)?;
        let set = if self.placed {
            gpu_core::devices::ComputeSet { gpus: gpu_core::devices::current_gpu().into_iter().collect(), ..gpu_core::devices::ambient_compute_set().clone() }
        } else {
            crate::device::resolve(&self.device)?
        };
        // Where this rank trains, as resolved: what the run's report says it ran on.
        let ran_on = crate::data_parallel::place_rank("Pretrain", self.parallel.as_ref(), self.seed, &set.gpus)?;
        // The fp32 plan prices every weight and gradient on the cards; a resident build plans its own state.
        if self.precision.resident.is_none() {
            plan_before_load(open, self.block, &set)?;
        }
        let seed = resolve_seed(self.seed, self.resume_state.as_deref())?;
        let (opts, exit_entropy) = self.plan(&base, seed)?;

        let vocab = (chat.vocab)(open).map_err(Error::Backend)?;
        let tokenizer = digest(&tok_path)?;
        let prepared = out_dir.join("prepared");
        std::fs::create_dir_all(&prepared).map_err(|e| Error::Backend(format!("{}: {e}", prepared.display())))?;
        let io = |e: std::io::Error| Error::Backend(format!("{}: {e}", prepared.display()));
        let text = TextCorpus { tok: &tok, separator: &separator, separator_id, tokenizer: &tokenizer, vocab };
        let train = text.prepare(corpus, &prepared, "train")?;
        let held_out = self.held_out.as_deref().map(|path| text.prepare(path, &prepared, "val")).transpose()?;
        if held_out.is_none() {
            // No held-out corpus: an empty held-out stream, the dataset's "nothing to score".
            data::binio::write_u32_bin(&prepared.join("val.u32.bin"), &[]).map_err(io)?;
        }
        std::fs::write(prepared.join("meta.json"), data::binio::Meta::vocab_only(vocab)).map_err(io)?;

        // The documents measured as the run trains, packed at the run's batch shape ([`Self::utility_probe`]).
        let mut opts = opts;
        opts.utility = match &self.utility {
            Some(u) => {
                if u.every == 0 || u.sketch_dim == 0 || u.sketch_dim > crate::utility_fit::MAX_SKETCH_DIM {
                    return Err(Error::InvalidRequest(format!("Pretrain: the utility probe needs every at least 1 and sketch_dim 1 to {}", crate::utility_fit::MAX_SKETCH_DIM)));
                }
                let pack = |path: &Path| -> Result<Vec<model::utility::OwnedBatch>> {
                    let docs = read_text_corpus(path, None)?;
                    crate::utility_fit::pack_documents(&docs, &tok, (&separator, separator_id), vocab, self.batch as usize, self.block as usize).map_err(|e| Error::Backend(format!("{}: {e}", path.display())))
                };
                let (batches, target) = (pack(&u.candidates)?, pack(&u.target)?);
                if batches.is_empty() || target.is_empty() {
                    return Err(Error::InvalidRequest("Pretrain: the utility candidates and target must each encode to at least two tokens".to_string()));
                }
                // The target sketch is refreshed at every measurement: the weights have moved since the last.
                let opts = model::utility::UtilityOpts { sketch_dim: u.sketch_dim, seed, refresh_every: 1 };
                Some(std::sync::Arc::new(model::utility::UtilityProbe { every: u.every, opts, batches, target }))
            }
            None => None,
        };
        opts.probes = match &self.probes {
            Some(p) => {
                if p.every == 0 || (p.texts.is_none() && p.induction_rows == 0) {
                    return Err(Error::InvalidRequest("Pretrain: probes need every at least 1 and probe texts or induction rows".to_string()));
                }
                let texts = p.texts.as_deref().map(|path| read_text_corpus(path, None)).transpose()?.unwrap_or_default();
                let set = crate::mechanistic::probe_set(&texts, &tok, separator_id, vocab, self.batch as usize, self.block as usize, p.induction_rows as usize, seed).map_err(|e| Error::InvalidRequest(format!("Pretrain: the probe set: {e}")))?;
                Some(std::sync::Arc::new(model::probes::ProbeSchedule { every: p.every, set, opts: model::probes::ProbeOpts::default() }))
            }
            None => None,
        };
        let base_digest = base_digest(open)?;
        let mut identity = serde_json::json!({
            "objective": "pretrain",
            "base": base_digest,
            "corpus": train.revision,
            "held_out": held_out.as_ref().map(|c| c.revision.clone()),
            "separator": separator,
            // Windows that never cross a document: a state trained on the document-blind stream is not this run's.
            "documents": "windows/1",
        });
        // Part of the arithmetic: a state trained at another weight is not this run's. Absent at 0, so the identity
        // of a run of a family without exit gates is what it was.
        if exit_entropy > 0.0 {
            identity["exit_entropy"] = serde_json::json!(exit_entropy);
        }
        // The same for the auxiliary terms and the teacher they read: absent without terms.
        if !self.objectives.terms.is_empty() {
            identity["objectives"] = serde_json::json!(self.objectives);
        }
        if !ensemble.is_empty() {
            identity["teacher_ensemble"] = serde_json::json!(ensemble.iter().map(|p| crate::finetune::base_digest(p)).collect::<Result<Vec<_>>>()?);
        }
        if let Some(path) = &teacher {
            identity["teacher"] = serde_json::json!(crate::finetune::base_digest(path)?);
        }
        // The arm's updates are not the synchronous schedule's: a state of one is never continued by the other.
        if let Some(spec) = self.tempo_spec() {
            identity["pipetempo"] = serde_json::json!(spec);
        }
        // The expert GEMMs sum in the order the degree lays them out: absent at one, so a run that splits nothing keeps
        // the identity it had.
        if self.expert_parallel > 1 {
            identity["expert_parallel"] = serde_json::json!(self.expert_parallel);
        }
        let run = FullRun { chat, open, tokenizer_dir: model_dir, prepared_dir: &prepared, out_dir, opts: &opts, set: &set, precision: &self.precision, resume_state: self.resume_state.as_deref(), checkpoint_every: self.checkpoint_every, identity, parallel: self.parallel.as_ref(), policy_gradient: None, stream: None, tempo: self.tempo_spec() };
        let params = crate::full_finetune::param_count(open)?;
        let recompute = matches!(self.precision.activations, Some(model::saved::SavedPolicy::Recompute));
        let pricing = crate::work_ledger::Pricing::of(arch, open, self.block, params);
        let mut terms = Vec::new();
        // Each step's priced work, its update counted when the run's applied count gained one over the step before (on
        // this call's first step, which has no step before it here, when every attempted update so far was applied).
        let mut applied_before: Option<u32> = None;
        let mut segments = Vec::new();
        let mut on_step = |p: &FineTuneProgress| {
            terms.clone_from(&p.terms);
            if let Some(segment) = &p.tempo {
                segments.push((p.step, segment.clone()));
            }
            let applied = match applied_before {
                Some(before) => p.ledger.applied > before,
                None => p.ledger.applied == p.ledger.attempted,
            };
            applied_before = Some(p.ledger.applied);
            let mut priced = p.clone();
            priced.flops = pricing.step_flops(&p.work, self.block, applied, recompute);
            on_progress(&priced);
        };
        // A milestone's checkpoint is exported where the run's versions go and stays there: nothing more to hand on.
        let mut keep = |_: u32, _: &Path| -> std::io::Result<()> { Ok(()) };
        let versions = (!milestones.is_empty()).then(|| crate::full_finetune::Versions { every: 0, at: milestones.clone(), initial: false, dir: Some(milestones_dir.clone()), publish: &mut keep });
        let trained = run.train_and_export(cancel, &mut on_step, versions)?;
        let mut resolved = self.resolved(&base, &opts, &separator, Some(seed));
        // A selected optimizer's groups resolve over the model's own tensors inside the fit loop: stated as resolved.
        if let Some(groups) = &trained.report.optimizer_groups {
            resolved["optimizer"]["groups"] = groups.clone();
        }
        let ledger = trained.report.ledger.clone();
        let eval_rows = trained.report.evaluations.len() as u64 * u64::from(self.eval_batches) * u64::from(self.batch);
        let operations = pricing.ledger(ledger.forwarded_tokens, self.block, ledger.applied, eval_rows, recompute);
        // The milestones the run reached, each exported by this attempt or an earlier one of the same run.
        let reached = if trained.status == FineTuneStatus::Completed && self.parallel.as_ref().is_none_or(|p| p.rank() == 0) { milestones.iter().copied().filter(|&m| m <= trained.report.steps_completed).collect() } else { Vec::new() };
        let mut checkpoints = Vec::with_capacity(reached.len());
        for step in reached {
            let dir = milestones_dir.join(format!("step-{step}"));
            if !dir.is_dir() {
                return Err(Error::Backend(format!("Pretrain: the checkpoint at step {step} was not kept in {} (the run resumed past it from another milestones directory)", milestones_dir.display())));
            }
            let tokens = u64::from(step) * self.tokens_per_step();
            let scored = match (&self.held_out, self.checkpoint_at.score) {
                (Some(held_out), true) => {
                    let scoring = crate::TextScoring::from_pretrained(crate::finetune::utf8(&dir)?).arch(arch.as_str()).separator(separator.as_str()).block(self.block).rows(self.batch).texts(held_out);
                    let scoring = if self.placed { scoring.placed(true) } else { scoring.device(self.device.clone()) };
                    Some(scoring.run()?)
                }
                _ => None,
            };
            checkpoints.push(MilestoneCheckpoint { step, tokens, flops: pricing.training_flops(tokens, self.block, step, recompute), weights_digest: digest(&crate::full_finetune::weights_file_of(&dir))?, dir, scored });
        }
        let hardware = crate::work_ledger::hardware(if set.gpus.is_empty() { "cpu" } else { "gpu" });
        Ok(PretrainOutcome {
            status: trained.status,
            checkpoint: trained.checkpoint,
            weights_digest: trained.weights_digest,
            base_digest,
            seed,
            steps: self.steps,
            steps_completed: trained.report.steps_completed,
            resumed_at: trained.report.resumed_at,
            initial_loss: trained.report.initial_loss,
            final_loss: trained.report.final_loss,
            evaluations: trained.report.evaluations.iter().map(|e| (e.step, e.train_loss, e.eval_loss)).collect(),
            documents: train.documents,
            tokens: train.tokens as usize,
            held_out_documents: held_out.as_ref().map_or(0, |c| c.documents),
            held_out_tokens: held_out.as_ref().map_or(0, |c| c.tokens as usize),
            corpus_revision: train.revision,
            exposure: trained.report.exposure.clone(),
            separator,
            separator_id,
            batch: self.batch,
            block: self.block,
            lr: self.lr,
            exit_entropy,
            objectives: self.objectives.clone(),
            terms,
            optimizer: self.optimizer.as_ref().map(model::optimizer::OptimizerSpec::to_json),
            schedule: self.schedule.as_ref().map(model::schedule::Schedule::to_json),
            parallel: crate::data_parallel::ParallelReport::of(self.parallel.as_ref(), ran_on),
            resolved,
            ledger,
            step_work: trained.step_work,
            operations,
            hardware,
            emulated_gemm: trained.report.emulated_gemm.clone(),
            utility: trained.report.utility.iter().map(|(step, r)| (*step, crate::utility_fit::DocumentUtilityReport::of(r.clone(), seed, self.block, self.batch))).collect(),
            probes: trained.report.probes.clone(),
            checkpoints,
            tempo: segments,
        })
    }
}

/// Tokens a pretraining corpus shard is closed at (64 MiB of `u32` tokens).
pub const PRETRAIN_SHARD_TOKENS: u64 = 1 << 24;

/// What a pretraining split was prepared from.
struct PreparedCorpus {
    documents: usize,
    tokens: u64,
    revision: String,
}

/// How a pretraining corpus is encoded: the checkpoint's tokenizer and the separator that ends every document.
struct TextCorpus<'a> {
    tok: &'a data::qwen_tokenizer::QwenBpe,
    separator: &'a str,
    separator_id: u32,
    tokenizer: &'a str,
    vocab: usize,
}

impl TextCorpus<'_> {
    /// Make `source` the `split` of the prepared dataset `prepared`: a token corpus directory
    /// ([`data::token_shard`]) is opened against the checkpoint's tokenizer and verified; a JSONL file is encoded a
    /// document at a time into a corpus under `prepared` (each document followed by the separator, in its record's domain,
    /// `text` when it names none), streamed so memory does not grow with the corpus.
    fn prepare(&self, source: &Path, prepared: &Path, split: &str) -> Result<PreparedCorpus> {
        let io = |e: std::io::Error| Error::Backend(format!("{}: {e}", source.display()));
        for stale in ["u32.bin", "bin", "corpus.json"] {
            let file = prepared.join(format!("{split}.{stale}"));
            if file.exists() {
                std::fs::remove_file(&file).map_err(|e| Error::Backend(format!("{}: {e}", file.display())))?;
            }
        }
        let corpus = if source.is_dir() {
            let corpus = data::token_shard::TokenCorpus::open(source, self.tokenizer).map_err(io)?;
            corpus.verify().map_err(io)?;
            corpus
        } else {
            let out = prepared.join(format!("{split}.tokens"));
            if out.exists() {
                std::fs::remove_dir_all(&out).map_err(|e| Error::Backend(format!("{}: {e}", out.display())))?;
            }
            self.encode(source, &out)?;
            data::token_shard::TokenCorpus::open(&out, self.tokenizer).map_err(io)?
        };
        if corpus.manifest().vocab_size > self.vocab as u64 {
            return Err(Error::Backend(format!("{}: the corpus has a vocabulary of {} and the model {}", source.display(), corpus.manifest().vocab_size, self.vocab)));
        }
        data::token_shard::write_split_corpus(prepared, split, &corpus).map_err(io)?;
        Ok(PreparedCorpus { documents: corpus.documents().len(), tokens: corpus.tokens(), revision: corpus.revision().to_string() })
    }

    /// Encode the JSONL corpus at `path` into a token corpus at `out` ([`encode_jsonl`]).
    fn encode(&self, path: &Path, out: &Path) -> Result<()> {
        encode_jsonl(self.tok, self.separator, self.separator_id, self.tokenizer, self.vocab, path, out, PRETRAIN_SHARD_TOKENS).map(drop)
    }
}

/// Encode the JSONL corpus at `path` (`{"text", "domain"?}` per line, blank lines skipped) into a token corpus at `out`
/// ([`data::token_shard`]): each document encoded with `tok` and followed by the separator `separator_id`, in its
/// record's domain (the corpus declares its domains in the order they first appear), a shard closed at
/// `shard_tokens`. Streamed: memory does not grow with the corpus (two passes, the first reading only the domains).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_jsonl(tok: &data::qwen_tokenizer::QwenBpe, separator: &str, separator_id: u32, tokenizer: &str, vocab: usize, path: &Path, out: &Path, shard_tokens: u64) -> Result<data::token_shard::CorpusSummary> {
    use std::io::BufRead;
    let refuse = |at: usize, why: String| Error::Backend(format!("{}: line {}: {why}", path.display(), at + 1));
    let open = || std::fs::File::open(path).map(std::io::BufReader::new).map_err(|e| Error::Backend(format!("{}: {e}", path.display())));
    let mut domains: Vec<String> = Vec::new();
    for (at, line) in open()?.lines().enumerate() {
        let line = line.map_err(|e| refuse(at, e.to_string()))?;
        if line.trim().is_empty() {
            continue;
        }
        let record = data::text_record::parse_record(&line).map_err(|e| refuse(at, e))?;
        if !domains.contains(&record.domain) {
            domains.push(record.domain);
        }
    }
    if domains.is_empty() {
        return Err(Error::Backend(format!("{}: holds no documents", path.display())));
    }
    let spec = data::token_shard::CorpusSpec { tokenizer: tokenizer.to_string(), vocab_size: vocab as u64, domains, shard_tokens };
    let mut writer = data::token_shard::CorpusWriter::create(out, spec).map_err(|e| Error::Backend(e.to_string()))?;
    for (at, line) in open()?.lines().enumerate() {
        let line = line.map_err(|e| refuse(at, e.to_string()))?;
        if line.trim().is_empty() {
            continue;
        }
        let record = data::text_record::parse_record(&line).map_err(|e| refuse(at, e))?;
        let mut ids = data::tokenizer::Tokenizer::encode(tok, &record.text);
        ids.push(separator_id);
        writer.push_document(data::token_shard::source_digest(record.text.as_bytes()), &record.domain, &ids).map_err(|e| refuse(at, format!("{e} (separator {separator:?})")))?;
    }
    writer.finish().map_err(|e| Error::Backend(format!("{}: {e}", out.display())))
}

/// The base a [`Pretrain`] trains, resolved: its architecture's trainer and the files it opens.
struct PretrainBase {
    arch: String,
    chat: crate::chat_trainer::ChatEntry,
    /// The checkpoint the trainer opens.
    open: PathBuf,
    /// The directory of the base's tokenizer files.
    model_dir: PathBuf,
    /// The checkpoint the objective terms' teacher is read from, when a term reads one.
    teacher: Option<PathBuf>,
    /// The research options the base's configuration builds ([`model::finetune::ChatTrainer::build_options`]).
    build: serde_json::Value,
    /// The base's muP widths and the parameter roles whose rate muP scales, when the run trains with muP's learning
    /// rates ([`Pretrain::mup`]).
    mup: Option<(model::init_spec::Mup, Vec<model::roles::ParamRole>)>,
    /// The further teachers of a distillation ensemble.
    ensemble: Vec<PathBuf>,
}

/// The muP widths of the base whose files are in `model_dir`, read from its `init.json`, and the parameter roles whose
/// learning rate muP divides by the width multiplier, as the record has them: the head, the hidden matrices (residual
/// projections included) and the routers ([`model::init_spec::InitSpec`] records `lr_scale` for exactly those). Refused
/// by name when it has none, its initialization is not muP, or its embedding serves as its head (muP gives the two
/// different rates).
fn mup_of(model_dir: &Path) -> Result<(model::init_spec::Mup, Vec<model::roles::ParamRole>)> {
    let path = model_dir.join(model::init_spec::INIT_FILE);
    let bytes = std::fs::read(&path).map_err(|e| Error::InvalidRequest(format!("Pretrain: mup reads the base's initialization record, and {} cannot be read ({e}); only a muP-initialized base trains with muP's rates", path.display())))?;
    let manifest: model::init_spec::InitManifest = serde_json::from_slice(&bytes).map_err(|e| Error::Backend(format!("{}: {e}", path.display())))?;
    let mup = manifest.spec.mup.ok_or_else(|| Error::InvalidRequest(format!("Pretrain: mup asked for, and the base was not initialized with muP ({} names no mup widths)", path.display())))?;
    if !manifest.shared.is_empty() {
        return Err(Error::InvalidRequest("Pretrain: mup asked for, and the base's embedding serves as its head: muP gives the two different learning rates, so a tied model does not train with muP's rates".to_string()));
    }
    use model::init_spec::InitRole;
    use model::roles::ParamRole;
    let has = |want: &dyn Fn(InitRole) -> bool| manifest.parameters.iter().any(|p| want(p.role));
    let roles = [(ParamRole::Head, has(&|r| r == InitRole::Head)), (ParamRole::HiddenMatrix, has(&|r| matches!(r, InitRole::Hidden | InitRole::ResidualOut))), (ParamRole::Router, has(&|r| r == InitRole::Router))]
        .into_iter()
        .filter_map(|(role, present)| present.then_some(role))
        .collect();
    Ok((mup, roles))
}

impl PretrainBase {
    fn read_tokenizer(model_dir: &Path) -> Result<data::qwen_tokenizer::QwenBpe> {
        let tok_path = model_dir.join("tokenizer.json");
        data::qwen_tokenizer::QwenBpe::from_file(crate::finetune::utf8(&tok_path)?).map_err(|e| Error::Backend(format!("{}: {e}", tok_path.display())))
    }
}


/// The exit-entropy weight of pretraining a family with exit gates, unless the run names one: the weight of the first
/// pretraining stage of the entropy-regularised looped-decoder recipe (arXiv:2510.25741).
pub const PRETRAIN_EXIT_ENTROPY: f32 = 0.1;
