// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for tokenizing a pretraining corpus once, as content-addressed token
// shards every run reuses, for its clients. If your team needs expertise in pretraining data pipelines then you can
// procure our services by sending an email to info@swedishembedded.com.

//! [`TokenizeCorpus`]: a JSONL corpus (`{"text", "domain"?}` a line) as a token corpus ([`data::token_shard`],
//! `brain.token-corpus/v1`) under a checkpoint's tokenizer: each document encoded and followed by the separator token
//! [`crate::Pretrain`] trains with, in its record's domain, shards closed at a token count. The corpus names the
//! tokenizer by digest, so a pretraining run of a checkpoint with another tokenizer refuses it, and its manifest's
//! digest is its revision: the same corpus under the same tokenizer is the same bytes however it was ingested.

use std::path::PathBuf;

use crate::{Error, Result};

/// A corpus tokenized by [`TokenizeCorpus::run`].
#[derive(Clone, Debug, PartialEq)]
pub struct TokenizedCorpus {
    /// The corpus directory.
    pub dir: PathBuf,
    /// `sha256:<hex>` of its `manifest.json`: the corpus revision a pretraining report names.
    pub revision: String,
    /// `sha256:<hex>` of the `tokenizer.json` it was encoded with.
    pub tokenizer: String,
    /// The separator token every document is followed by.
    pub separator: String,
    pub documents: u64,
    pub tokens: u64,
    pub shards: usize,
    /// Every domain the corpus declares, in declared order, with its documents and tokens.
    pub domains: Vec<DomainCount>,
}

/// One domain of a [`TokenizedCorpus`].
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct DomainCount {
    pub name: String,
    pub documents: u64,
    pub tokens: u64,
}

/// A JSONL corpus as token shards under a checkpoint's tokenizer. See the module doc.
#[derive(Clone, Debug)]
pub struct TokenizeCorpus {
    base: String,
    models_dir: Option<String>,
    corpus: Option<PathBuf>,
    out_dir: Option<PathBuf>,
    separator: Option<String>,
    shard_tokens: u64,
}

impl TokenizeCorpus {
    /// Tokenize under the tokenizer of `base`: a checkpoint directory, or a `vendor/repo` reference in the model store.
    pub fn from_pretrained(base: impl Into<String>) -> TokenizeCorpus {
        TokenizeCorpus { base: base.into(), models_dir: None, corpus: None, out_dir: None, separator: None, shard_tokens: crate::from_scratch::PRETRAIN_SHARD_TOKENS }
    }
    /// The models directory a `vendor/repo` base resolves in.
    pub fn models_dir(mut self, dir: impl Into<String>) -> Self {
        self.models_dir = Some(dir.into());
        self
    }
    /// The JSONL corpus (required).
    pub fn corpus(mut self, path: impl Into<PathBuf>) -> Self {
        self.corpus = Some(path.into());
        self
    }
    /// The directory the corpus is written to, which must not exist yet (required).
    pub fn out_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.out_dir = Some(dir.into());
        self
    }
    /// The special token every document is followed by (default the vocabulary's document separator, as
    /// [`crate::Pretrain`]'s).
    pub fn separator(mut self, token: impl Into<String>) -> Self {
        self.separator = Some(token.into());
        self
    }
    /// A shard is closed after the first document that brings it to at least this many tokens (default
    /// [`crate::from_scratch::PRETRAIN_SHARD_TOKENS`]).
    pub fn shard_tokens(mut self, tokens: u64) -> Self {
        self.shard_tokens = tokens;
        self
    }

    /// Tokenize the corpus.
    ///
    /// # Errors
    /// No corpus or out directory, a base not found or whose tokenizer cannot be read, a separator the vocabulary does
    /// not hold, a record that is not a raw-text record, or a corpus the token format refuses.
    pub fn run(&self) -> Result<TokenizedCorpus> {
        let corpus = self.corpus.as_deref().ok_or_else(|| Error::MissingArgument("TokenizeCorpus: no corpus; call .corpus(path)".to_string()))?;
        let out = self.out_dir.as_deref().ok_or_else(|| Error::MissingArgument("TokenizeCorpus: no out directory; call .out_dir(path)".to_string()))?;
        if self.shard_tokens == 0 {
            return Err(Error::InvalidRequest("TokenizeCorpus: shard_tokens must be at least 1".to_string()));
        }
        let store_root = loader::model_dir::resolve(self.models_dir.as_deref());
        let (weights, model_dir, _) = loader::model_dir::resolve_base(&self.base, store_root.as_deref()).map_err(Error::ModelNotFound)?;
        let tok_path = model_dir.join("tokenizer.json");
        let tok = data::qwen_tokenizer::QwenBpe::from_file(crate::finetune::utf8(&tok_path)?).map_err(|e| Error::Backend(format!("{}: {e}", tok_path.display())))?;
        let (separator, separator_id) = match &self.separator {
            Some(named) => {
                let id = tok.special_id(named).ok_or_else(|| Error::InvalidRequest(format!("TokenizeCorpus: the vocabulary has no special token {named:?}")))?;
                (named.clone(), id)
            }
            None => data::text_record::document_separator(&tok).map_err(|e| Error::InvalidRequest(format!("TokenizeCorpus: {e}; name a separator")))?,
        };
        // The vocabulary the corpus declares is the model's (its embedding rows), as a pretraining run checks it.
        let vocab = match crate::study::arch_of_checkpoint(&model_dir) {
            Some(arch) => {
                let chat = crate::full_finetune::chat_entry(arch.id)?;
                (chat.vocab)(&(chat.checkpoint_path)(&weights, &model_dir)).map_err(Error::Backend)?
            }
            None => data::tokenizer::Tokenizer::vocab_size(&tok),
        };
        let tokenizer = crate::finetune::digest(&tok_path)?;
        let summary = crate::from_scratch::encode_jsonl(&tok, &separator, separator_id, &tokenizer, vocab, corpus, out, self.shard_tokens)?;
        let opened = data::token_shard::TokenCorpus::open(&summary.dir, &tokenizer).map_err(|e| Error::Backend(format!("{}: {e}", summary.dir.display())))?;
        Ok(TokenizedCorpus { domains: domain_counts(&opened), dir: summary.dir, revision: summary.revision, tokenizer, separator, documents: summary.documents, tokens: summary.tokens, shards: summary.shards })
    }
}

/// Documents and tokens per declared domain of `corpus`.
fn domain_counts(corpus: &data::token_shard::TokenCorpus) -> Vec<DomainCount> {
    let mut counts: Vec<DomainCount> = corpus.manifest().domains.iter().map(|name| DomainCount { name: name.clone(), documents: 0, tokens: 0 }).collect();
    for d in corpus.documents() {
        let c = &mut counts[d.domain as usize];
        c.documents += 1;
        c.tokens += d.tokens;
    }
    counts
}

