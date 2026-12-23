// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for measuring what each training document is worth to a model for its
// clients. If your team needs expertise in data valuation and data selection for pretraining then you can procure
// our services by sending an email to info@swedishembedded.com.

//! [`DocumentUtility`]: each document of a corpus's loss under a checkpoint and the estimated inner product of its
//! gradient with the gradient of a target corpus (`model::utility`): the measurement an orchestrator takes to decide
//! which documents a pretraining run should see. The documents are encoded with the checkpoint's tokenizer, each
//! followed by the separator token, and packed into rows of `block` positions (a document longer than a row spans
//! rows, and its parts' losses and utilities add up, both being sums over its tokens); the target corpus is packed
//! the same way. Any architecture with a full-parameter trainer runs it; no weight changes.

use std::path::{Path, PathBuf};

use model::utility::{UtilityOpts, NO_DOCUMENT};

pub use crate::utility_fit::{DocumentScore, DocumentUtilityReport};
use crate::utility_fit::{PackedRow, UtilityJob};

use crate::from_scratch::read_text_corpus;
use crate::{Device, Error, Result};

/// Per-document loss and gradient utility of a checkpoint. See the module doc.
#[derive(Clone, Debug)]
pub struct DocumentUtility {
    base: String,
    arch: Option<String>,
    models_dir: Option<String>,
    corpus: Option<PathBuf>,
    target: Option<PathBuf>,
    separator: Option<String>,
    rows: u32,
    block: u32,
    sketch_dim: usize,
    seed: Option<u64>,
    device: Device,
    placed: bool,
}

/// The longest sketch a request may ask for: the projection costs `parameters x sketch_dim` per document.
pub const MAX_SKETCH_DIM: usize = 65_536;

impl DocumentUtility {
    /// Measure the documents of a corpus against `base`: a checkpoint file or directory, or a `vendor/repo` reference.
    pub fn from_pretrained(base: impl Into<String>) -> DocumentUtility {
        DocumentUtility { base: base.into(), arch: None, models_dir: None, corpus: None, target: None, separator: None, rows: 4, block: 256, sketch_dim: 1024, seed: None, device: Device::default(), placed: false }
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
    /// The JSONL corpus whose documents are measured (required).
    pub fn corpus(mut self, path: impl Into<PathBuf>) -> Self {
        self.corpus = Some(path.into());
        self
    }
    /// The JSONL target corpus whose gradient the documents are compared with (required).
    pub fn target(mut self, path: impl Into<PathBuf>) -> Self {
        self.target = Some(path.into());
        self
    }
    /// The special token every document is followed by (default `<|endoftext|>`).
    pub fn separator(mut self, token: impl Into<String>) -> Self {
        self.separator = Some(token.into());
        self
    }
    /// Rows per batch (default 4).
    pub fn rows(mut self, rows: u32) -> Self {
        self.rows = rows;
        self
    }
    /// Tokens per row (default 256), at most the model's positions.
    pub fn block(mut self, tokens: u32) -> Self {
        self.block = tokens;
        self
    }
    /// Rows of the gradient sketch (default 1024): each estimate's standard deviation is at most
    /// `sqrt(2 / sketch_dim) |g_d| |g_T|`.
    pub fn sketch_dim(mut self, dim: usize) -> Self {
        self.sketch_dim = dim;
        self
    }
    /// The seed of the sketch (default a random draw, reported).
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }
    /// The device the measurement runs on.
    pub fn device(mut self, device: Device) -> Self {
        self.device = device;
        self
    }
    /// Run on the device this thread is already scoped to.
    pub fn placed(mut self, on: bool) -> Self {
        self.placed = on;
        self
    }

    /// Measure every document.
    pub fn run(&self) -> Result<DocumentUtilityReport> {
        let corpus = self.corpus.as_deref().ok_or_else(|| Error::MissingArgument("DocumentUtility: no corpus; call .corpus(path)".to_string()))?;
        let target = self.target.as_deref().ok_or_else(|| Error::MissingArgument("DocumentUtility: no target corpus; call .target(path)".to_string()))?;
        if self.rows == 0 || self.block < 2 {
            return Err(Error::InvalidRequest("DocumentUtility: rows must be at least 1 and block at least 2".to_string()));
        }
        if self.sketch_dim == 0 || self.sketch_dim > MAX_SKETCH_DIM {
            return Err(Error::InvalidRequest(format!("DocumentUtility: sketch_dim must be 1 to {MAX_SKETCH_DIM}")));
        }
        let store_root = loader::model_dir::resolve(self.models_dir.as_deref());
        let (weights, model_dir, _) = loader::model_dir::resolve_base(&self.base, store_root.as_deref()).map_err(Error::ModelNotFound)?;
        let arch = match self.arch.as_deref() {
            Some(named) => named,
            None => crate::study::arch_of_checkpoint(&model_dir).map_or("qwen3", |a| a.id),
        };
        let chat = crate::full_finetune::chat_entry(arch)?;
        let open = (chat.checkpoint_path)(&weights, &model_dir);
        let tok_path = model_dir.join("tokenizer.json");
        let tok = data::qwen_tokenizer::QwenBpe::from_file(crate::finetune::utf8(&tok_path)?).map_err(|e| Error::Backend(format!("{}: {e}", tok_path.display())))?;
        let (separator, separator_id) = match &self.separator {
            Some(named) => {
                let id = tok.special_id(named).ok_or_else(|| Error::InvalidRequest(format!("DocumentUtility: the vocabulary has no special token {named:?}")))?;
                (named.clone(), id)
            }
            None => data::text_record::document_separator(&tok).map_err(|e| Error::InvalidRequest(format!("DocumentUtility: {e}; name a separator")))?,
        };
        let vocab = (chat.vocab)(&open).map_err(Error::Backend)?;
        let pack = |path: &Path| -> Result<Vec<PackedRow>> {
            let docs = read_text_corpus(path, None)?;
            let mut stream: Vec<(u32, usize)> = Vec::new();
            for (d, doc) in docs.iter().enumerate() {
                let ids = data::text_record::encode_documents(&tok, std::slice::from_ref(doc), &separator, separator_id);
                if let Some(id) = ids.iter().find(|id| **id as usize >= vocab) {
                    return Err(Error::Backend(format!("{}: document {d} encodes to token {id}, past the model's vocabulary of {vocab}", path.display())));
                }
                stream.extend(ids.into_iter().map(|id| (id, d)));
            }
            Ok(pack_rows(&stream, self.block as usize))
        };
        let rows = pack(corpus)?;
        let target_rows = pack(target)?;
        if rows.is_empty() || target_rows.is_empty() {
            return Err(Error::InvalidRequest("DocumentUtility: the corpus and the target must each encode to at least two tokens".to_string()));
        }
        if !self.placed {
            crate::device::resolve(&self.device)?;
        }
        let seed = self.seed.unwrap_or_else(data::rng::random_seed);
        let opts = model::FitOpts { batch_size: self.rows, ..crate::finetune::fit_opts(1, self.block, 0.0, seed) };
        let job = UtilityJob { rows: &rows, target: &target_rows, batch: self.rows as usize, block: self.block as usize, opts: UtilityOpts { sketch_dim: self.sketch_dim, seed, refresh_every: 1 } };
        let measured = (chat.utility)(&open, &opts, job).map_err(|e| crate::error::training_error("document utility", e))?;
        Ok(DocumentUtilityReport { relative_error_bound: (2.0 / self.sketch_dim as f64).sqrt(), sketch_dim: self.sketch_dim, seed, block: self.block, rows: self.rows, ..measured })
    }
}

/// The token stream cut into rows of `block` inputs, each label the next token, labelled with its document; the last
/// row padded with unsupervised positions.
fn pack_rows(stream: &[(u32, usize)], block: usize) -> Vec<PackedRow> {
    let mut rows = Vec::new();
    let mut at = 0;
    while at + 1 < stream.len() {
        let end = (at + block).min(stream.len() - 1);
        let n = end - at;
        let mut row = PackedRow { tokens: vec![0; block], targets: vec![model::IGNORE; block], documents: vec![NO_DOCUMENT; block] };
        for i in 0..n {
            row.tokens[i] = stream[at + i].0;
            row.targets[i] = stream[at + i + 1].0;
            row.documents[i] = stream[at + i + 1].1 as u32;
        }
        rows.push(row);
        at = end;
    }
    rows
}

