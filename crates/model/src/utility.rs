// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for measuring what each training document is worth to a model for its
// clients. If your team needs expertise in data valuation, gradient sketches and data selection for pretraining then
// you can procure our services by sending an email to info@swedishembedded.com.

//! Per-document loss and gradient utility (PT-B15): what each document of a batch costs the model and how its gradient
//! lines up with the gradient of a target set, measured without holding a model-sized gradient per document.
//!
//! * **Loss.** [`document_losses`] sums the negative log-probabilities a forward read back
//!   ([`crate::training::TokenObjectives::batch_token_logprobs`]) over each document's supervised positions.
//! * **Utility.** The utility of document `d` is `<g_d, g_T>`, `g_d` the gradient of its summed loss (in the context
//!   its row gives it) and `g_T` the gradient of the target set's mean loss. Both are projected through one random
//!   sketch `S` of `k` rows with independent `+-1/sqrt(k)` entries ([`GradientSketch`]; `E[S^T S] = I`), and the
//!   utility is estimated as `<S g_d, S g_T>`: unbiased, with standard deviation at most `sqrt(2 / k) |g_d| |g_T|`.
//!   `S` is never stored: its entries are a keyed hash of the seed, the parameter, the element and the row. A document
//!   costs one forward and one backward with the other positions' labels ignored, then a projection of the model's
//!   own gradient buffers (`O(P k)`); what is kept per document is `k` numbers.
//! * **Refresh.** The target sketch is a function of the weights, so a run that measures repeatedly refreshes it every
//!   [`UtilityOpts::refresh_every`] optimizer updates ([`UtilityTracker`]), and every measurement says which update
//!   its target was taken at.

use std::time::Instant;

use serde::Serialize;

use crate::{Batch, Model, IGNORE};

/// The position belongs to no document ([`document_losses`]).
pub const NO_DOCUMENT: u32 = u32::MAX;

/// One document's loss over a batch.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DocumentLoss {
    pub document: u32,
    /// Its supervised positions.
    pub tokens: u32,
    /// The summed negative log-probability of its labels.
    pub nll: f64,
}

impl DocumentLoss {
    /// The mean negative log-probability per supervised token (0 for none).
    pub fn mean(&self) -> f64 {
        if self.tokens == 0 {
            0.0
        } else {
            self.nll / f64::from(self.tokens)
        }
    }
}

/// Each document's summed loss: `logprobs[i]` (a forward's per-position label log-probability) over the positions
/// `i` whose label is supervised and whose `documents[i]` names it, in order of first appearance.
pub fn document_losses(logprobs: &[f32], targets: &[u32], documents: &[u32]) -> Vec<DocumentLoss> {
    assert!(logprobs.len() == targets.len() && targets.len() == documents.len(), "one log-probability, label and document per position");
    let mut out: Vec<DocumentLoss> = Vec::new();
    for i in (0..targets.len()).filter(|&i| targets[i] != IGNORE && documents[i] != NO_DOCUMENT) {
        let at = match out.iter().position(|d| d.document == documents[i]) {
            Some(at) => at,
            None => {
                out.push(DocumentLoss { document: documents[i], tokens: 0, nll: 0.0 });
                out.len() - 1
            }
        };
        out[at].tokens += 1;
        out[at].nll -= f64::from(logprobs[i]);
    }
    out
}

/// A random projection of a model's gradient onto `dim` numbers ([`crate::utility`] module doc).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GradientSketch {
    pub dim: usize,
    pub seed: u64,
}

impl GradientSketch {
    /// `S g` for the gradient `grads` (by parameter name; the names key the entries, so the projection does not depend
    /// on the order the parameters come in).
    pub fn project(&self, grads: &[(String, Vec<f32>)]) -> Vec<f64> {
        let scale = 1.0 / (self.dim as f64).sqrt();
        let mut out = vec![0.0f64; self.dim];
        for (name, g) in grads {
            let key = self.seed ^ fnv1a(name);
            for (j, &x) in g.iter().enumerate().filter(|(_, x)| **x != 0.0) {
                let x = f64::from(x) * scale;
                let base = mix(key ^ (j as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                // One 64-bit draw gives the signs of 64 rows.
                for (c, rows) in out.chunks_mut(64).enumerate() {
                    let word = mix(base ^ c as u64);
                    for (r, o) in rows.iter_mut().enumerate() {
                        if (word >> r) & 1 == 1 {
                            *o += x;
                        } else {
                            *o -= x;
                        }
                    }
                }
            }
        }
        out
    }
}

fn fnv1a(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3))
}

/// SplitMix64's finalizer.
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// How a utility measurement runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UtilityOpts {
    /// Rows of the sketch (at least 1): the estimate's standard deviation shrinks as `1 / sqrt(dim)`.
    pub sketch_dim: usize,
    pub seed: u64,
    /// Optimizer updates a target sketch stays valid for (at least 1).
    pub refresh_every: u32,
}

/// One document's loss and estimated utility.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DocumentUtility {
    pub document: u32,
    pub tokens: u32,
    pub nll: f64,
    /// `<S g_d, S g_T>`, the estimate of `<g_d, g_T>`.
    pub utility: f64,
}

/// What a measurement cost.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct UtilityCost {
    pub forwards: u64,
    pub backwards: u64,
    /// Gradient values projected times sketch rows: the projection's multiply-adds.
    pub projected: u64,
    pub seconds: f64,
}

/// A measurement over one batch.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct UtilityReport {
    pub documents: Vec<DocumentUtility>,
    /// The update the target sketch was taken at, and the target set's mean loss then.
    pub target_update: u32,
    pub target_loss: f64,
    /// `|S g_T|`.
    pub target_grad_norm: f64,
    pub sketch_dim: usize,
    pub cost: UtilityCost,
}

/// The target sketch of the latest refresh.
#[derive(Clone, Debug)]
struct Target {
    sketch: Vec<f64>,
    loss: f64,
    update: u32,
}

/// Per-document utility against a target set, the target sketch refreshed as the weights move.
#[derive(Clone, Debug)]
pub struct UtilityTracker {
    opts: UtilityOpts,
    target: Option<Target>,
}

/// [`DocumentBatch`] owning its rows: what a measurement repeated during a run keeps ([`UtilityProbe`]).
#[derive(Clone, Debug, PartialEq)]
pub struct OwnedBatch {
    pub tokens: Vec<u32>,
    pub targets: Vec<u32>,
    pub documents: Vec<u32>,
}

impl OwnedBatch {
    pub fn view(&self) -> DocumentBatch<'_> {
        DocumentBatch { tokens: &self.tokens, targets: &self.targets, documents: &self.documents }
    }
}

/// A utility measurement a training run takes every [`Self::every`] steps ([`crate::FitOpts::utility`]): the candidate
/// documents' batches and the target's, at the model's batch shape.
#[derive(Clone, Debug, PartialEq)]
pub struct UtilityProbe {
    /// Steps between measurements (at least 1); the first is taken before the first step.
    pub every: u32,
    pub opts: UtilityOpts,
    pub batches: Vec<OwnedBatch>,
    pub target: Vec<OwnedBatch>,
}

/// One batch of rows: tokens, labels and the document of each position.
pub struct DocumentBatch<'a> {
    pub tokens: &'a [u32],
    pub targets: &'a [u32],
    pub documents: &'a [u32],
}

fn read_grads<M: Model>(model: &M) -> Vec<(String, Vec<f32>)> {
    model.param_names().into_iter().map(|n| (model.read_grad(&n), n)).map(|(g, n)| (n, g)).collect()
}

impl UtilityTracker {
    pub fn new(opts: UtilityOpts) -> Result<UtilityTracker, String> {
        if opts.sketch_dim == 0 || opts.refresh_every == 0 {
            return Err(format!("utility: sketch_dim ({}) and refresh_every ({}) must be at least 1", opts.sketch_dim, opts.refresh_every));
        }
        Ok(UtilityTracker { opts, target: None })
    }

    fn sketch(&self) -> GradientSketch {
        GradientSketch { dim: self.opts.sketch_dim, seed: self.opts.seed }
    }

    /// Whether the target sketch must be (re)taken before measuring at update `update`.
    pub fn stale(&self, update: u32) -> bool {
        self.target.as_ref().is_none_or(|t| update < t.update || update - t.update >= self.opts.refresh_every)
    }

    /// [`Self::measure`] over several batches: a document spanning batches reports the sum of its parts (losses and
    /// utilities are sums over its tokens), in order of first appearance; the costs add up.
    pub fn measure_all<M: Model>(&mut self, model: &M, update: u32, batches: &[OwnedBatch], target: &[OwnedBatch]) -> Result<UtilityReport, String> {
        let target: Vec<DocumentBatch<'_>> = target.iter().map(OwnedBatch::view).collect();
        let mut total: Option<UtilityReport> = None;
        for b in batches {
            let r = self.measure(model, update, &b.view(), &target)?;
            match total.as_mut() {
                None => total = Some(r),
                Some(t) => {
                    t.cost.forwards += r.cost.forwards;
                    t.cost.backwards += r.cost.backwards;
                    t.cost.projected += r.cost.projected;
                    t.cost.seconds += r.cost.seconds;
                    for d in r.documents {
                        match t.documents.iter_mut().find(|x| x.document == d.document) {
                            Some(x) => {
                                x.tokens += d.tokens;
                                x.nll += d.nll;
                                x.utility += d.utility;
                            }
                            None => t.documents.push(d),
                        }
                    }
                }
            }
        }
        total.ok_or_else(|| "utility: no batch to measure".to_string())
    }

    /// Each document of `batch`'s loss and utility at the model's current weights (update `update`), the target
    /// sketch refreshed from `target` first when it is stale. `model` is left with its gradients zeroed; its rows and
    /// positions must be the batches'.
    pub fn measure<M: Model>(&mut self, model: &M, update: u32, batch: &DocumentBatch<'_>, target: &[DocumentBatch<'_>]) -> Result<UtilityReport, String> {
        let clock = Instant::now();
        let mut cost = UtilityCost::default();
        let sketch = self.sketch();
        let params: u64 = model.param_names().iter().map(|n| model.read_grad(n).len() as u64).sum();
        if self.stale(update) {
            if target.is_empty() {
                return Err("utility: the target sketch is stale and no target batch was given".into());
            }
            // The mean target loss: each batch's gradient weighted by its share of the supervised tokens.
            let total: usize = target.iter().map(|b| b.targets.iter().filter(|&&y| y != IGNORE).count()).sum();
            if total == 0 {
                return Err("utility: the target batches have no supervised token".into());
            }
            let mut acc = vec![0.0; sketch.dim];
            let mut loss = 0.0;
            for b in target {
                let count = b.targets.iter().filter(|&&y| y != IGNORE).count();
                if count == 0 {
                    continue;
                }
                model.zero_grads();
                model.set_batch(Batch::Lm { tokens: b.tokens, targets: b.targets });
                loss += f64::from(model.forward()) * count as f64 / total as f64;
                model.backward();
                (cost.forwards, cost.backwards) = (cost.forwards + 1, cost.backwards + 1);
                let s = sketch.project(&read_grads(model));
                cost.projected += params * sketch.dim as u64;
                acc.iter_mut().zip(&s).for_each(|(a, x)| *a += x * count as f64 / total as f64);
            }
            self.target = Some(Target { sketch: acc, loss, update });
        }
        let t = self.target.as_ref().expect("taken above");
        // One forward for every document's loss.
        model.set_batch(Batch::Lm { tokens: batch.tokens, targets: batch.targets });
        model.forward();
        cost.forwards += 1;
        let logprobs = model.token_objectives().ok_or_else(|| crate::training::Unsupported::of::<M>(crate::training::Capability::TokenObjectives).to_string())?.batch_token_logprobs();
        let losses = document_losses(&logprobs, batch.targets, batch.documents);
        let mut documents = Vec::with_capacity(losses.len());
        for d in losses {
            let masked: Vec<u32> = (0..batch.targets.len()).map(|i| if batch.documents[i] == d.document { batch.targets[i] } else { IGNORE }).collect();
            model.zero_grads();
            model.set_batch(Batch::Lm { tokens: batch.tokens, targets: &masked });
            model.forward();
            model.backward();
            (cost.forwards, cost.backwards) = (cost.forwards + 1, cost.backwards + 1);
            // The backward differentiates the mean over the document's tokens; the utility is of its summed loss.
            let s: Vec<f64> = sketch.project(&read_grads(model)).into_iter().map(|x| x * f64::from(d.tokens)).collect();
            cost.projected += params * sketch.dim as u64;
            let utility = s.iter().zip(&t.sketch).map(|(a, b)| a * b).sum();
            documents.push(DocumentUtility { document: d.document, tokens: d.tokens, nll: d.nll, utility });
        }
        model.zero_grads();
        cost.seconds = clock.elapsed().as_secs_f64();
        Ok(UtilityReport { documents, target_update: t.update, target_loss: t.loss, target_grad_norm: t.sketch.iter().map(|x| x * x).sum::<f64>().sqrt(), sketch_dim: sketch.dim, cost })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn document_losses_are_segment_sums_over_supervised_positions() {
        let lp = [-1.0f32, -2.0, -0.5, -4.0, -0.25, -3.0];
        let targets = [1, 2, IGNORE, 4, 5, 6];
        let docs = [7, 7, 7, 9, 9, NO_DOCUMENT];
        assert_eq!(document_losses(&lp, &targets, &docs), vec![DocumentLoss { document: 7, tokens: 2, nll: 3.0 }, DocumentLoss { document: 9, tokens: 2, nll: 4.25 }]);
    }

    #[test]
    fn the_sketch_preserves_inner_products_in_expectation_and_is_order_free() {
        let a = vec![("w".to_string(), vec![1.0f32, -2.0, 0.5, 3.0]), ("b".to_string(), vec![0.25f32, -1.0])];
        let b = vec![("b".to_string(), vec![2.0f32, 0.5]), ("w".to_string(), vec![-1.0f32, 1.0, 4.0, 0.0])];
        let exact = -1.0 - 2.0 + 2.0 + 0.0 + 0.5 - 0.5f64;
        // Averaged over many independent sketches the estimate converges on the exact inner product.
        let mean: f64 = (0..2000u64).map(|s| {
            let k = GradientSketch { dim: 16, seed: s };
            k.project(&a).iter().zip(k.project(&b)).map(|(x, y)| x * y).sum::<f64>()
        }).sum::<f64>() / 2000.0;
        // |a| |b| sqrt(2 / 16) / sqrt(2000) is the standard error; 6 of them.
        let (na, nb) = (15.3125f64.sqrt(), 22.25f64.sqrt());
        assert!((mean - exact).abs() < 6.0 * na * nb * (2.0f64 / 16.0).sqrt() / 2000f64.sqrt(), "{mean} vs {exact}");
        let k = GradientSketch { dim: 8, seed: 3 };
        let reordered = vec![a[1].clone(), a[0].clone()];
        // The names key the entries: reordering the parameters changes only the order of the additions.
        for (x, y) in k.project(&a).iter().zip(k.project(&reordered)) {
            assert!((x - y).abs() <= 1e-12 * x.abs().max(1.0), "{x} vs {y}");
        }
    }

    #[test]
    fn the_target_is_refreshed_every_so_many_updates() {
        let mut t = UtilityTracker::new(UtilityOpts { sketch_dim: 4, seed: 1, refresh_every: 2 }).unwrap();
        assert!(t.stale(1));
        t.target = Some(Target { sketch: vec![0.0; 4], loss: 0.0, update: 1 });
        assert_eq!((t.stale(1), t.stale(2), t.stale(3)), (false, false, true));
        assert!(UtilityTracker::new(UtilityOpts { sketch_dim: 0, seed: 1, refresh_every: 1 }).is_err());
    }
}
