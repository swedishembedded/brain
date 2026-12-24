// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for seeing what a language model learns while it pretrains (induction
// heads forming, layers that stop contributing, collapsing ranks, dead units) for its clients. If your team needs
// expertise in mechanistic measurement of foundation models then you can procure our services by sending an email to
// info@swedishembedded.com.

//! [`MechanisticProbing`]: one mechanistic probe pass ([`model::probes`]) over a checkpoint: attention entropy and
//! pattern summaries per head, the induction score, the logit-lens loss and activation statistics at every residual
//! boundary, linear CKA between consecutive boundaries and against a reference checkpoint, the MLP activations'
//! statistics, per-layer gradient norms, every linear's spectrum and (for a model with experts) expert utilization.
//! The definitions are `model::probes`'; this module turns a probe corpus into the probe set and runs the pass
//! through the family's full-parameter build, the same forward that trains it. Nothing trains and no weight changes.
//!
//! The probe set: each text of the JSONL corpus (`{"text", "domain"?}` a line) is encoded with the checkpoint's
//! tokenizer, preceded by the document separator, and its first `block` positions become one row (a probe measures a
//! sample of positions, so a longer text is cut, a shorter one padded after its end, which causal attention keeps
//! out of every real position); `rows` texts make a batch. The induction set is `induction_rows` rows of `block / 2`
//! distinct random non-special tokens repeated once, drawn from the seed ([`model::probes::induction_rows`]).

use std::path::PathBuf;

use model::probes::{ProbeOpts, ProbeReport, ProbeRows, ProbeSet};

use crate::{Device, Error, Result};

/// The row length probed unless one is named: at most this, and at most the model's positions.
pub const DEFAULT_PROBE_BLOCK: u32 = 256;

/// What [`MechanisticProbing::run`] measured.
#[derive(Clone, Debug, PartialEq)]
pub struct MechanisticReport {
    /// The architecture whose trainer probed.
    pub arch: String,
    /// `sha256:<hex>` naming the checkpoint probed.
    pub base_digest: String,
    /// `sha256:<hex>` of the reference checkpoint CKA compared with, when one was named.
    pub reference_digest: Option<String>,
    pub block: u32,
    pub rows: u32,
    /// The seed the induction set was drawn from (drawn at random when none was given).
    pub seed: u64,
    pub texts: usize,
    pub report: ProbeReport,
}

/// A mechanistic probe pass over a checkpoint. See the module doc.
#[derive(Clone, Debug)]
pub struct MechanisticProbing {
    base: String,
    reference: Option<String>,
    arch: Option<String>,
    models_dir: Option<String>,
    texts: Option<PathBuf>,
    separator: Option<String>,
    rows: u32,
    block: Option<u32>,
    induction_rows: u32,
    seed: Option<u64>,
    opts: ProbeOpts,
    device: Device,
    placed: bool,
}

impl MechanisticProbing {
    /// Probe `base`: a checkpoint file or directory, or a `vendor/repo` reference.
    pub fn from_pretrained(base: impl Into<String>) -> MechanisticProbing {
        MechanisticProbing { base: base.into(), reference: None, arch: None, models_dir: None, texts: None, separator: None, rows: 4, block: None, induction_rows: 4, seed: None, opts: ProbeOpts::default(), device: Device::default(), placed: false }
    }
    /// Another checkpoint of the same architecture, probed on the same set first: each boundary's CKA against its.
    pub fn reference(mut self, base: impl Into<String>) -> Self {
        self.reference = Some(base.into());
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
    /// The JSONL probe texts, `{"text", "domain"?}` a line (required).
    pub fn texts(mut self, path: impl Into<PathBuf>) -> Self {
        self.texts = Some(path.into());
        self
    }
    /// The special token every text is preceded by (default the vocabulary's document separator).
    pub fn separator(mut self, token: impl Into<String>) -> Self {
        self.separator = Some(token.into());
        self
    }
    /// Texts per forward (default 4).
    pub fn rows(mut self, rows: u32) -> Self {
        self.rows = rows;
        self
    }
    /// Positions per row (default the smaller of [`DEFAULT_PROBE_BLOCK`] and the model's positions).
    pub fn block(mut self, tokens: u32) -> Self {
        self.block = Some(tokens);
        self
    }
    /// Rows of the induction set (default 4; 0 measures no induction score).
    pub fn induction_rows(mut self, rows: u32) -> Self {
        self.induction_rows = rows;
        self
    }
    /// The seed the induction set is drawn from (default a random one, reported).
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }
    /// Measure the per-layer gradient norms (default on: one forward and backward per text batch).
    pub fn gradients(mut self, on: bool) -> Self {
        self.opts.gradients = on;
        self
    }
    /// Measure every linear's spectrum (default on).
    pub fn spectra(mut self, on: bool) -> Self {
        self.opts.spectra = on;
        self
    }
    /// Real text positions CKA is measured over (default [`model::probes::DEFAULT_CKA_TOKENS`], at most
    /// [`model::probes::MAX_CKA_TOKENS`]; 0 measures none).
    pub fn cka_tokens(mut self, tokens: usize) -> Self {
        self.opts.cka_tokens = tokens;
        self
    }
    /// The magnitude at or below which a unit counts as dead at a position.
    pub fn dead_tolerance(mut self, tolerance: f64) -> Self {
        self.opts.dead_tolerance = tolerance;
        self
    }
    /// The device the pass runs on.
    pub fn device(mut self, device: Device) -> Self {
        self.device = device;
        self
    }
    /// Run on the device this thread is already scoped to.
    pub fn placed(mut self, on: bool) -> Self {
        self.placed = on;
        self
    }

    /// What the pass asks of a card: the full-parameter build at one batch of `rows` rows of `block` positions (see
    /// [`crate::ChatFullFineTune::footprint`]); a model, not a measurement.
    ///
    /// # Errors
    /// The base is not found or has no full-parameter trainer.
    pub fn footprint(&self) -> Result<crate::TrainFootprint> {
        let (open, _, block, _) = self.resolve(&self.base)?;
        crate::full_finetune::sharded_footprint_of(&open, block, self.rows, crate::Sharding::Replicated, 1, &model::TrainPrecision::default())
    }

    /// The checkpoint `base` names, its directory, the row length and the architecture, each checked.
    fn resolve(&self, base: &str) -> Result<(PathBuf, PathBuf, u32, String)> {
        if self.rows == 0 {
            return Err(Error::InvalidRequest("MechanisticProbing: rows must be at least 1".to_string()));
        }
        let store_root = loader::model_dir::resolve(self.models_dir.as_deref());
        let (weights, model_dir, _) = loader::model_dir::resolve_base(base, store_root.as_deref()).map_err(Error::ModelNotFound)?;
        let arch = match self.arch.as_deref() {
            Some(named) => named,
            None => crate::study::arch_of_checkpoint(&model_dir).map_or("qwen3", |a| a.id),
        };
        let chat = crate::full_finetune::chat_entry(arch)?;
        let open = (chat.checkpoint_path)(&weights, &model_dir);
        let positions = crate::full_finetune::positions_of(&open);
        let block = self.block.unwrap_or_else(|| positions.map_or(DEFAULT_PROBE_BLOCK, |p| DEFAULT_PROBE_BLOCK.min(u32::try_from(p).unwrap_or(u32::MAX))));
        if block < 4 || positions.is_some_and(|p| u64::from(block) > p) {
            return Err(Error::InvalidRequest(format!("MechanisticProbing: block {block} must be at least 4 and at most the model's {} positions", positions.unwrap_or(u64::MAX))));
        }
        Ok((open, model_dir, block, arch.to_string()))
    }

    /// Run the pass.
    ///
    /// # Errors
    /// No texts, a base or reference that is not found or has no full-parameter trainer, a reference of another
    /// architecture, a block outside `[4, positions]`, a text that is not a raw-text record or encodes to fewer than
    /// one token, or a model that offers no probe seams.
    pub fn run(&self) -> Result<MechanisticReport> {
        let path = self.texts.as_deref().ok_or_else(|| Error::MissingArgument("MechanisticProbing: no texts; call .texts(path)".to_string()))?;
        let (open, model_dir, block, arch) = self.resolve(&self.base)?;
        let chat = crate::full_finetune::chat_entry(&arch)?;
        let tok_path = model_dir.join("tokenizer.json");
        let tok = data::qwen_tokenizer::QwenBpe::from_file(crate::finetune::utf8(&tok_path)?).map_err(|e| Error::Backend(format!("{}: {e}", tok_path.display())))?;
        let separator = match &self.separator {
            Some(named) => tok.special_id(named).ok_or_else(|| Error::InvalidRequest(format!("MechanisticProbing: the vocabulary has no special token {named:?}")))?,
            None => data::text_record::document_separator(&tok).map_err(|e| Error::InvalidRequest(format!("MechanisticProbing: {e}; name a separator")))?.1,
        };
        let vocab = (chat.vocab)(&open).map_err(Error::Backend)?;
        let texts = crate::text_corpus::read_text_corpus(path, None)?;
        let seed = self.seed.unwrap_or_else(data::rng::random_seed);
        let set = probe_set(&texts, &tok, separator, vocab, self.rows as usize, block as usize, self.induction_rows as usize, seed).map_err(|e| Error::InvalidRequest(format!("MechanisticProbing: {}: {e}", path.display())))?;
        if !self.placed {
            crate::device::resolve(&self.device)?;
        }
        let opts = model::FitOpts { batch_size: self.rows, ..crate::finetune::fit_opts(1, block, 0.0, seed) };
        let failed = |e| crate::error::training_error("the probe pass", e);
        let (reference_digest, sketch) = match &self.reference {
            Some(reference) => {
                let (ref_open, _, _, ref_arch) = self.resolve(reference)?;
                if ref_arch != arch {
                    return Err(Error::InvalidRequest(format!("MechanisticProbing: the reference is a {ref_arch} checkpoint and the base a {arch} one; CKA compares one architecture")));
                }
                let only_sketch = ProbeOpts { gradients: false, spectra: false, ..self.opts };
                let (_, sketch) = (chat.probe)(&ref_open, &opts, &set, only_sketch, None).map_err(failed)?;
                (Some(crate::finetune::base_digest(&ref_open)?), Some(sketch))
            }
            None => (None, None),
        };
        let (report, _) = (chat.probe)(&open, &opts, &set, self.opts, sketch.as_ref()).map_err(failed)?;
        Ok(MechanisticReport { arch, base_digest: crate::finetune::base_digest(&open)?, reference_digest, block, rows: self.rows, seed, texts: texts.len(), report })
    }
}

/// The probe set of `texts` (see the module doc) at the batch shape `rows` x `block`.
#[allow(clippy::too_many_arguments)] // every argument is one fact of the set; a struct would only rename them
pub(crate) fn probe_set(texts: &[String], tok: &data::qwen_tokenizer::QwenBpe, separator: u32, vocab: usize, rows: usize, block: usize, induction_rows: usize, seed: u64) -> std::result::Result<ProbeSet, String> {
    let mut sequences = Vec::with_capacity(texts.len());
    for (i, text) in texts.iter().enumerate() {
        let mut seq = vec![separator];
        seq.extend(data::tokenizer::Tokenizer::encode(tok, text).into_iter().take(block));
        if seq.len() < 2 {
            return Err(format!("text {i} encodes to no token"));
        }
        if let Some(id) = seq.iter().find(|id| **id as usize >= vocab) {
            return Err(format!("text {i} encodes to token {id}, past the model's vocabulary of {vocab}"));
        }
        sequences.push(seq);
    }
    let text = sequences.chunks(rows).map(|chunk| ProbeRows::from_sequences(chunk, rows, block)).collect::<std::result::Result<Vec<_>, _>>()?;
    // The induction tokens are ordinary ones: below the first special token of the vocabulary.
    let ordinary = (0..vocab as u32).find(|id| tok.is_special(*id)).filter(|&first| first >= 2).unwrap_or(vocab as u32);
    let induction = if induction_rows == 0 {
        Vec::new()
    } else {
        let mut batches = Vec::new();
        for start in (0..induction_rows).step_by(rows) {
            // Each batch its own seed, so batches differ; padded rows past the count measure nothing.
            let mut batch = model::probes::induction_rows(rows, block, 0, ordinary, seed.wrapping_add(start as u64))?;
            for r in (induction_rows - start).min(rows)..rows {
                batch.lengths[r] = 0;
                batch.targets[r * block..(r + 1) * block].fill(model::IGNORE);
            }
            batches.push(batch);
        }
        batches
    };
    Ok(ProbeSet { text, induction })
}
