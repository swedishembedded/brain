// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for comparing language models with different tokenizers honestly, on the
// same text in bits per byte, for its clients. If your team needs expertise in evaluating pretrained language models
// then you can procure our services by sending an email to info@swedishembedded.com.

//! [`TextScoring`]: the per-token log-probabilities a checkpoint gives each text of a JSONL corpus (`{"text",
//! "domain"?}` a line), with the token ids and the text's UTF-8 bytes, so a caller computes negative log-likelihood,
//! perplexity and bits per byte (independent of the tokenizer) per text and per domain.
//!
//! Each text is encoded with the checkpoint's tokenizer and preceded by the document separator, which is context only:
//! every token of the text is predicted, the first from the separator alone. A text longer than one row of `block`
//! positions is scored in consecutive windows: window `k` predicts the tokens `[k block + 1, (k + 1) block + 1)` of the
//! separator-led sequence from the token before them and the window's own earlier tokens, so every token is predicted
//! exactly once and its context restarts at a window boundary (the first token of a window sees one token before it).
//! Nothing is cut or skipped. Any architecture with a full-parameter trainer scores through its training build, the
//! same forward that trains it; no weight changes.

use std::path::{Path, PathBuf};

use crate::{Device, Error, Result};

/// One text scored: where it came from, its domain, each token's id and log-probability (natural log) and its UTF-8
/// length.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct ScoredText {
    /// `sha256:<hex>` of the text's UTF-8 bytes.
    pub source: String,
    /// The record's domain (`text` when it names none).
    pub domain: String,
    /// The text's tokens, in order (the separator before them is not one of them).
    pub token_ids: Vec<u32>,
    /// `log p(token_ids[i] | context)`, one per token.
    pub token_logprobs: Vec<f32>,
    /// UTF-8 bytes of the text.
    pub bytes: usize,
}

impl ScoredText {
    /// The text's negative log-likelihood in nats: the sum over its tokens.
    pub fn nll(&self) -> f64 {
        -self.token_logprobs.iter().map(|&lp| f64::from(lp)).sum::<f64>()
    }
}

/// What [`TextScoring::run`] measured.
#[derive(Clone, Debug, PartialEq)]
pub struct TextScores {
    /// The architecture whose trainer scored.
    pub arch: String,
    /// `sha256:<hex>` naming the checkpoint scored.
    pub base_digest: String,
    /// The row length the windows were cut at.
    pub block: u32,
    /// The separator token every text was preceded by.
    pub separator: String,
    /// Every text, in the corpus's order.
    pub texts: Vec<ScoredText>,
}

/// Per-domain totals of a set of scored texts: what bits per byte is computed from.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct DomainTotals {
    pub texts: u64,
    pub tokens: u64,
    pub bytes: u64,
    /// Negative log-likelihood, nats.
    pub nll: f64,
}

impl DomainTotals {
    /// Bits per UTF-8 byte; `None` over no bytes.
    pub fn bits_per_byte(&self) -> Option<f64> {
        (self.bytes > 0).then(|| self.nll / std::f64::consts::LN_2 / self.bytes as f64)
    }
}

impl TextScores {
    /// Totals per domain, by domain name.
    pub fn by_domain(&self) -> std::collections::BTreeMap<String, DomainTotals> {
        let mut out: std::collections::BTreeMap<String, DomainTotals> = std::collections::BTreeMap::new();
        for t in &self.texts {
            let d = out.entry(t.domain.clone()).or_default();
            d.texts += 1;
            d.tokens += t.token_ids.len() as u64;
            d.bytes += t.bytes as u64;
            d.nll += t.nll();
        }
        out
    }
}

/// Per-token log-probabilities of texts under a checkpoint. See the module doc.
#[derive(Clone, Debug)]
pub struct TextScoring {
    base: String,
    arch: Option<String>,
    models_dir: Option<String>,
    texts: Option<PathBuf>,
    separator: Option<String>,
    rows: u32,
    block: Option<u32>,
    max_tokens: Option<usize>,
    device: Device,
    placed: bool,
}

/// The row length scored at unless one is named: at most this, and at most the model's positions.
pub const DEFAULT_SCORE_BLOCK: u32 = 1024;

impl TextScoring {
    /// Score texts under `base`: a checkpoint file or directory, or a `vendor/repo` reference.
    pub fn from_pretrained(base: impl Into<String>) -> TextScoring {
        TextScoring { base: base.into(), arch: None, models_dir: None, texts: None, separator: None, rows: 4, block: None, max_tokens: None, device: Device::default(), placed: false }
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
    /// The JSONL texts to score, `{"text", "domain"?}` a line (required).
    pub fn texts(mut self, path: impl Into<PathBuf>) -> Self {
        self.texts = Some(path.into());
        self
    }
    /// The special token every text is preceded by (default the vocabulary's document separator).
    pub fn separator(mut self, token: impl Into<String>) -> Self {
        self.separator = Some(token.into());
        self
    }
    /// Windows scored per forward (default 4).
    pub fn rows(mut self, rows: u32) -> Self {
        self.rows = rows;
        self
    }
    /// Positions per window (default the smaller of [`DEFAULT_SCORE_BLOCK`] and the model's positions).
    pub fn block(mut self, tokens: u32) -> Self {
        self.block = Some(tokens);
        self
    }
    /// Refuse, before any forward, texts that encode to more than `tokens` tokens in all.
    pub fn max_tokens(mut self, tokens: usize) -> Self {
        self.max_tokens = Some(tokens);
        self
    }
    /// The device the scoring runs on.
    pub fn device(mut self, device: Device) -> Self {
        self.device = device;
        self
    }
    /// Run on the device this thread is already scoped to.
    pub fn placed(mut self, on: bool) -> Self {
        self.placed = on;
        self
    }

    /// What scoring asks of a card: the full-parameter build at one batch of `rows` windows of `block` positions (see
    /// [`crate::ChatFullFineTune::footprint`]); a model, not a measurement.
    ///
    /// # Errors
    /// The base is not found or has no full-parameter trainer.
    pub fn footprint(&self) -> Result<crate::TrainFootprint> {
        let (open, _, block, _) = self.resolve()?;
        crate::full_finetune::sharded_footprint_of(&open, block, self.rows, crate::Sharding::Replicated, 1, &model::TrainPrecision::default())
    }

    /// The checkpoint to open, its directory, the row length and the architecture, each checked.
    fn resolve(&self) -> Result<(PathBuf, PathBuf, u32, String)> {
        if self.rows == 0 {
            return Err(Error::InvalidRequest("TextScoring: rows must be at least 1".to_string()));
        }
        let store_root = loader::model_dir::resolve(self.models_dir.as_deref());
        let (weights, model_dir, _) = loader::model_dir::resolve_base(&self.base, store_root.as_deref()).map_err(Error::ModelNotFound)?;
        let arch = match self.arch.as_deref() {
            Some(named) => named,
            None => crate::study::arch_of_checkpoint(&model_dir).map_or("qwen3", |a| a.id),
        };
        let chat = crate::full_finetune::chat_entry(arch)?;
        let open = (chat.checkpoint_path)(&weights, &model_dir);
        let positions = crate::full_finetune::positions_of(&open);
        let block = self.block.unwrap_or_else(|| positions.map_or(DEFAULT_SCORE_BLOCK, |p| DEFAULT_SCORE_BLOCK.min(u32::try_from(p).unwrap_or(u32::MAX))));
        if block < 2 || positions.is_some_and(|p| u64::from(block) > p) {
            return Err(Error::InvalidRequest(format!("TextScoring: block {block} must be at least 2 and at most the model's {} positions", positions.unwrap_or(u64::MAX))));
        }
        Ok((open, model_dir, block, arch.to_string()))
    }

    /// Score every text.
    ///
    /// # Errors
    /// No texts, a base that is not found or has no full-parameter trainer, a block outside `[2, positions]`, a text
    /// that is not a raw-text record, or an architecture whose trainer reads out no per-token log-probabilities.
    pub fn run(&self) -> Result<TextScores> {
        let path = self.texts.as_deref().ok_or_else(|| Error::MissingArgument("TextScoring: no texts; call .texts(path)".to_string()))?;
        let (open, model_dir, block, arch) = self.resolve()?;
        let chat = crate::full_finetune::chat_entry(&arch)?;
        let tok_path = model_dir.join("tokenizer.json");
        let tok = data::qwen_tokenizer::QwenBpe::from_file(crate::finetune::utf8(&tok_path)?).map_err(|e| Error::Backend(format!("{}: {e}", tok_path.display())))?;
        let (separator, separator_id) = match &self.separator {
            Some(named) => {
                let id = tok.special_id(named).ok_or_else(|| Error::InvalidRequest(format!("TextScoring: the vocabulary has no special token {named:?}")))?;
                (named.clone(), id)
            }
            None => data::text_record::document_separator(&tok).map_err(|e| Error::InvalidRequest(format!("TextScoring: {e}; name a separator")))?,
        };
        let vocab = (chat.vocab)(&open).map_err(Error::Backend)?;
        let records = read_records(path)?;
        let mut texts = Vec::with_capacity(records.len());
        for (i, record) in records.iter().enumerate() {
            let ids = data::tokenizer::Tokenizer::encode(&tok, &record.text);
            if let Some(id) = ids.iter().find(|id| **id as usize >= vocab) {
                return Err(Error::Backend(format!("{}: text {i} encodes to token {id}, past the model's vocabulary of {vocab}", path.display())));
            }
            texts.push(ScoredText { source: format!("sha256:{}", hex(&data::token_shard::source_digest(record.text.as_bytes()))), domain: record.domain.clone(), token_logprobs: Vec::with_capacity(ids.len()), token_ids: ids, bytes: record.text.len() });
        }
        let tokens: usize = texts.iter().map(|t| t.token_ids.len()).sum();
        if let Some(max) = self.max_tokens.filter(|&max| tokens > max) {
            return Err(Error::InvalidRequest(format!("TextScoring: the texts encode to {tokens} tokens; at most {max} are scored at once")));
        }
        let windows = windows_of(&texts, separator_id, block as usize);
        if !self.placed {
            crate::device::resolve(&self.device)?;
        }
        let rows = self.rows as usize;
        let batches: Vec<(Vec<u32>, Vec<u32>)> = windows.chunks(rows).map(|chunk| flatten(chunk, rows, block as usize)).collect();
        let opts = model::FitOpts { batch_size: self.rows, ..crate::finetune::fit_opts(1, block, 0.0, 0) };
        let logprobs = (chat.score_texts)(&open, &opts, &batches).map_err(|e| crate::error::training_error("text scoring", e))?;
        for (chunk, lp) in windows.chunks(rows).zip(&logprobs) {
            for (row, w) in chunk.iter().enumerate() {
                let at = row * block as usize;
                texts[w.text].token_logprobs.extend_from_slice(&lp[at..at + w.targets.len()]);
            }
        }
        Ok(TextScores { arch, base_digest: crate::finetune::base_digest(&open)?, block, separator, texts })
    }
}

/// The records of the JSONL file `path`, blank lines skipped; at least one.
fn read_records(path: &Path) -> Result<Vec<data::text_record::TextRecord>> {
    use std::io::BufRead;
    let file = std::fs::File::open(path).map_err(|e| Error::Backend(format!("{}: {e}", path.display())))?;
    let mut records = Vec::new();
    for (at, line) in std::io::BufReader::new(file).lines().enumerate() {
        let line = line.map_err(|e| Error::Backend(format!("{}: line {}: {e}", path.display(), at + 1)))?;
        if !line.trim().is_empty() {
            records.push(data::text_record::parse_record(&line).map_err(|e| Error::Backend(format!("{}: line {}: {e}", path.display(), at + 1)))?);
        }
    }
    if records.is_empty() {
        return Err(Error::Backend(format!("{}: holds no texts", path.display())));
    }
    Ok(records)
}

/// One window of one text: its inputs and the tokens they predict.
struct Window {
    text: usize,
    inputs: Vec<u32>,
    targets: Vec<u32>,
}

/// The windows of `block` positions every text is scored in (see the module doc); a text with no tokens has none.
fn windows_of(texts: &[ScoredText], separator: u32, block: usize) -> Vec<Window> {
    let mut out = Vec::new();
    for (i, t) in texts.iter().enumerate() {
        let mut seq = Vec::with_capacity(t.token_ids.len() + 1);
        seq.push(separator);
        seq.extend_from_slice(&t.token_ids);
        // Window k predicts seq[p..p + n) from seq[p - 1..p - 1 + n), p = 1 + k block, n at most block.
        let mut p = 1;
        while p < seq.len() {
            let n = block.min(seq.len() - p);
            out.push(Window { text: i, inputs: seq[p - 1..p - 1 + n].to_vec(), targets: seq[p..p + n].to_vec() });
            p += n;
        }
    }
    out
}

/// `rows` windows as one flat batch of `block` positions a row, short rows and missing rows unsupervised.
fn flatten(windows: &[Window], rows: usize, block: usize) -> (Vec<u32>, Vec<u32>) {
    let mut x = vec![0u32; rows * block];
    let mut y = vec![model::IGNORE; rows * block];
    for (row, w) in windows.iter().enumerate() {
        x[row * block..row * block + w.inputs.len()].copy_from_slice(&w.inputs);
        y[row * block..row * block + w.targets.len()].copy_from_slice(&w.targets);
    }
    (x, y)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_token_is_predicted_once_across_windows_and_the_separator_only_leads() {
        let text = |n: u32| ScoredText { source: String::new(), domain: "text".into(), token_ids: (10..10 + n).collect(), token_logprobs: Vec::new(), bytes: 0 };
        let texts = [text(7), text(0), text(3)];
        let windows = windows_of(&texts, 1, 4);
        let predicted: Vec<u32> = windows.iter().filter(|w| w.text == 0).flat_map(|w| w.targets.clone()).collect();
        assert_eq!(predicted, (10..17).collect::<Vec<_>>(), "each token once, in order");
        assert_eq!(windows[0].inputs, [1, 10, 11, 12], "the first window starts at the separator");
        assert_eq!(windows[1].inputs, [13, 14, 15], "the next window's context is the token before its first target");
        assert!(windows.iter().all(|w| w.text != 1), "a text with no tokens has no window");
        assert!(windows.iter().all(|w| w.inputs.len() == w.targets.len() && w.inputs.len() <= 4));
    }
}
