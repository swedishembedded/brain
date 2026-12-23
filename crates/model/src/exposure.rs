// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for accounting exactly what data a model was trained on - tokens,
// domains, epochs and per-document exposure - for its clients. If your team needs expertise in auditable
// foundation-model pretraining then you can procure our services by sending an email to info@swedishembedded.com.

//! The exposure ledger of a causal-LM run: what the model was shown and what reached its weights.
//!
//! Counted per optimizer step and cumulated over the run (a resumed run continues the counts its saved state carried):
//!
//! - **forwarded**: positions the model computed in training micro-steps, row padding included;
//! - **loss**: positions that carried a supervised target (the loss denominator);
//! - **update**: loss positions of steps whose optimizer update was applied;
//! - **discarded**: loss positions of steps that were not applied (skipped by the objective or the update gate);
//!   `update + discarded == loss` at every step boundary;
//! - **unique**: distinct training targets trained at least once (a target of a record trained twice counts once);
//! - per **domain** of a token corpus: loss positions, the domain's trainable targets, the effective epochs (loss over
//!   trainable) and the delivered share beside the requested one when the run draws a mixture;
//! - per **document**: the loss positions each document contributed ([`ExposureLedger::documents`]).

use data::loader::{BatchConfig, TokenDataset};

/// The cumulative exposure of a run at a step boundary. See the module doc.
#[derive(Clone, Debug, PartialEq)]
pub struct Exposure {
    /// Whether the counts cover the whole run: `false` when it resumed from a saved state that carried no ledger,
    /// and they cover only the steps since the resume.
    pub complete: bool,
    pub forwarded_tokens: u64,
    pub loss_tokens: u64,
    pub update_tokens: u64,
    pub discarded_tokens: u64,
    /// `None` for a plain token stream, whose windows have no record identity.
    pub unique_tokens: Option<u64>,
    /// Per domain of a token corpus, in the corpus's order; empty for any other dataset.
    pub domains: Vec<DomainExposure>,
}

/// One domain's exposure.
#[derive(Clone, Debug, PartialEq)]
pub struct DomainExposure {
    pub name: String,
    pub loss_tokens: u64,
    /// Targets the domain's documents hold for training: one pass over the domain trains this many.
    pub trainable_tokens: u64,
    /// Effective epochs over the domain: `loss_tokens / trainable_tokens`.
    pub epochs: f64,
    /// The domain's share of the run's loss positions.
    pub delivered_share: f64,
    /// The share the run's mixture requested, when it draws one.
    pub requested_share: Option<f64>,
}

/// The run's whole ledger: the totals and, per document of the dataset (a corpus document, or a fine-tune example),
/// the loss positions it contributed.
#[derive(Clone, Debug, PartialEq)]
pub struct ExposureLedger {
    pub totals: Exposure,
    pub documents: Vec<u64>,
}

/// The counting behind the ledger, owned by the objective.
pub(crate) struct ExposureTracker {
    complete: bool,
    forwarded: u64,
    loss: u64,
    update: u64,
    discarded: u64,
    /// Loss positions of the step in progress, until its update is known to be applied or not.
    pending: u64,
    applied: Option<u32>,
    /// One bit per example: trained at least once. `None` for a plain token stream.
    seen: Option<Vec<u64>>,
    unique: u64,
    documents: Vec<u64>,
    /// The domain of each document and each domain's name and trainable targets, for a token corpus.
    document_domain: Vec<u32>,
    domains: Vec<(String, u64)>,
    domain_loss: Vec<u64>,
    requested: Option<Vec<f64>>,
}

impl ExposureTracker {
    /// A ledger over `train`'s records, laid out in rows of `cfg`.
    pub(crate) fn new(train: &TokenDataset, cfg: &BatchConfig) -> ExposureTracker {
        let examples = train.example_count().unwrap_or(0);
        // A corpus document too short to train has no example and still has its entry.
        let documents = train.corpus().map_or(examples, |c| c.documents().len());
        let (document_domain, mut domains) = match train.corpus() {
            Some(corpus) => (corpus.documents().iter().map(|d| d.domain).collect(), corpus.manifest().domains.iter().map(|n| (n.clone(), 0u64)).collect()),
            None => (Vec::new(), Vec::new()),
        };
        if !domains.is_empty() {
            for e in 0..examples {
                let doc = train.example_document(e).expect("an example of the dataset");
                domains[document_domain[doc] as usize].1 += train.example_supervised(e, cfg).expect("an example of the dataset");
            }
        }
        let n = domains.len();
        ExposureTracker {
            complete: true,
            forwarded: 0,
            loss: 0,
            update: 0,
            discarded: 0,
            pending: 0,
            applied: None,
            seen: train.example_count().map(|n| vec![0u64; n.div_ceil(64)]),
            unique: 0,
            documents: vec![0; documents],
            document_domain,
            domains,
            domain_loss: vec![0; n],
            requested: None,
        }
    }

    /// The shares a mixture requested, one per corpus domain.
    pub(crate) fn set_requested(&mut self, shares: Vec<f64>) {
        self.requested = Some(shares);
    }

    /// One training micro-batch: `forwarded` positions computed, `loss` supervised, and the examples it trained (none
    /// for a plain token stream).
    pub(crate) fn record(&mut self, train: &TokenDataset, cfg: &BatchConfig, forwarded: u64, loss: u64, examples: &[usize]) {
        self.forwarded += forwarded;
        self.loss += loss;
        self.pending += loss;
        for &e in examples {
            let targets = train.example_supervised(e, cfg).unwrap_or(0);
            if let Some(seen) = self.seen.as_mut() {
                let (word, bit) = (e / 64, 1u64 << (e % 64));
                if seen[word] & bit == 0 {
                    seen[word] |= bit;
                    self.unique += targets;
                }
            }
            if let Some(doc) = train.example_document(e) {
                self.documents[doc] += targets;
                if let Some(&domain) = self.document_domain.get(doc) {
                    self.domain_loss[domain as usize] += targets;
                }
            }
        }
    }

    /// The run's applied-update count after a step (or before the first): the step's loss positions reached the
    /// weights when it grew.
    pub(crate) fn updates_applied(&mut self, applied: u32) {
        let pending = std::mem::take(&mut self.pending);
        match self.applied {
            Some(before) if applied > before => self.update += pending,
            Some(_) => self.discarded += pending,
            None => {}
        }
        self.applied = Some(applied);
    }

    /// The run resumed from a saved state that carried no ledger: the counts start at the resume.
    pub(crate) fn mark_incomplete(&mut self) {
        self.complete = false;
    }

    pub(crate) fn totals(&self) -> Exposure {
        let total_loss: u64 = self.domain_loss.iter().sum();
        Exposure {
            complete: self.complete,
            forwarded_tokens: self.forwarded,
            loss_tokens: self.loss,
            update_tokens: self.update,
            discarded_tokens: self.discarded,
            unique_tokens: self.seen.as_ref().map(|_| self.unique),
            domains: self
                .domains
                .iter()
                .enumerate()
                .map(|(i, (name, trainable))| DomainExposure {
                    name: name.clone(),
                    loss_tokens: self.domain_loss[i],
                    trainable_tokens: *trainable,
                    epochs: if *trainable > 0 { self.domain_loss[i] as f64 / *trainable as f64 } else { 0.0 },
                    delivered_share: if total_loss > 0 { self.domain_loss[i] as f64 / total_loss as f64 } else { 0.0 },
                    requested_share: self.requested.as_ref().map(|r| r[i]),
                })
                .collect(),
        }
    }

    pub(crate) fn ledger(&self) -> ExposureLedger {
        ExposureLedger { totals: self.totals(), documents: self.documents.clone() }
    }

    /// The counts, for a resume ([`Self::restore`]).
    pub(crate) fn save(&self) -> serde_json::Value {
        let seen: Option<Vec<u8>> = self.seen.as_ref().map(|s| s.iter().flat_map(|w| w.to_le_bytes()).collect());
        serde_json::json!({
            "complete": self.complete,
            "forwarded": self.forwarded,
            "loss": self.loss,
            "update": self.update,
            "discarded": self.discarded,
            "pending": self.pending,
            "unique": self.unique,
            "seen": seen.map(|b| data::base64::encode(&b)),
            "documents": self.documents,
            "domain_loss": self.domain_loss,
        })
    }

    /// Put back what [`Self::save`] wrote for the same dataset; a ledger of another shape is refused.
    pub(crate) fn restore(&mut self, saved: &serde_json::Value) -> std::io::Result<()> {
        let refuse = |why: String| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("the saved exposure ledger {why}"));
        let int = |key: &str| saved.get(key).and_then(serde_json::Value::as_u64).ok_or_else(|| refuse(format!("has no count {key:?}")));
        let ints = |key: &str, len: usize| -> std::io::Result<Vec<u64>> {
            let v: Vec<u64> = saved.get(key).and_then(serde_json::Value::as_array).ok_or_else(|| refuse(format!("has no list {key:?}")))?.iter().map(|x| x.as_u64().ok_or_else(|| refuse(format!("{key:?} holds {x}, not a count")))).collect::<Result<_, _>>()?;
            if v.len() != len {
                return Err(refuse(format!("counts {} {key:?} for a dataset of {len}", v.len())));
            }
            Ok(v)
        };
        let seen = match (saved.get("seen"), &self.seen) {
            (Some(serde_json::Value::String(b64)), Some(own)) => {
                let bytes = data::base64::decode(b64).map_err(|e| refuse(format!("\"seen\": {e}")))?;
                if bytes.len() != own.len() * 8 {
                    return Err(refuse(format!("marks {} examples' worth of bits for a dataset of {}", bytes.len() * 8, own.len() * 64)));
                }
                Some(bytes.as_chunks::<8>().0.iter().map(|&c| u64::from_le_bytes(c)).collect())
            }
            (Some(serde_json::Value::Null) | None, None) => None,
            _ => return Err(refuse("does not match the dataset's records (one is a token stream)".to_string())),
        };
        let complete = saved.get("complete").and_then(serde_json::Value::as_bool).ok_or_else(|| refuse("has no flag \"complete\"".to_string()))?;
        let (forwarded, loss, update, discarded, pending, unique) = (int("forwarded")?, int("loss")?, int("update")?, int("discarded")?, int("pending")?, int("unique")?);
        if update + discarded + pending != loss {
            return Err(refuse(format!("counts {update} update, {discarded} discarded and {pending} pending tokens of {loss} loss tokens")));
        }
        self.documents = ints("documents", self.documents.len())?;
        self.domain_loss = ints("domain_loss", self.domain_loss.len())?;
        (self.complete, self.forwarded, self.loss, self.update, self.discarded, self.pending, self.unique, self.seen) = (complete, forwarded, loss, update, discarded, pending, unique, seen);
        Ok(())
    }
}
