// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! The representation an edit writes: for each association, the residual
//! stream vector `z = h + delta` at the subject's last token, at the boundary
//! after the last edited layer, that makes the model produce (or stop
//! producing) the target.
//!
//! `delta` is found by gradient steps on that one vector, through the layers
//! above it, with every weight fixed: the residual rows are overridden
//! ([`model::editing::EditSeams`]) and their gradient read back. The objective
//! is the target's negative log-likelihood over the prompt alone and the
//! prompt behind each context prefix, plus a decay on `|delta|^2 / |h|^2`. An
//! erasure minimizes the unlikelihood `-log(1 - p)` of each target token
//! instead, whose gradient is the cross-entropy gradient weighted by
//! `-p / (1 - p)`: it fades as the target becomes improbable, so the
//! representation moves only as far as the erasure needs (an unbounded ascent
//! of the likelihood erases the relation for every subject, measured). `|delta|`
//! is clamped to a share of `|h|`. The steps taken are a cost of the edit and
//! the report counts them.

use model::Model;

use super::batch::{focus_positions, Sequence, Shape};
use super::{Association, Kind, Settings};

/// What the search found for one association.
#[derive(Clone, Debug)]
pub struct Found {
    /// `h + delta` at the prompt's own focus (no prefix).
    pub z: Vec<f32>,
    /// `|delta| / |h|`.
    pub relative_shift: f64,
    /// The objective's target term at the returned vector (the best measured):
    /// the mean negative log-likelihood of an insertion, the mean unlikelihood
    /// of an erasure.
    pub final_loss: f64,
    pub steps: u32,
}

/// The sequences the search optimizes over: per association, the prompt and
/// each further phrasing, alone and behind every prefix, each followed by the
/// target. An association's first sequence is its prompt alone.
pub(crate) fn search_sequences(assocs: &[Association], prefixes: &[Vec<u32>]) -> Vec<(usize, Sequence)> {
    let mut seqs = Vec::new();
    for (e, a) in assocs.iter().enumerate() {
        let phrasings = std::iter::once((&a.prompt, a.subject_last)).chain(a.phrasings.iter().map(|p| (&p.prompt, p.subject_last)));
        for (phrasing, subject_last) in phrasings {
            for prefix in std::iter::once(&Vec::new()).chain(prefixes) {
                let mut prompt = prefix.clone();
                prompt.extend_from_slice(phrasing);
                seqs.push((e, Sequence::completion(&prompt, &a.target, Some(prefix.len() + subject_last))));
            }
        }
    }
    seqs
}

struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    t: i32,
}

impl Adam {
    fn step(&mut self, x: &mut [f32], g: &[f32], lr: f32) {
        const B1: f32 = 0.9;
        const B2: f32 = 0.999;
        self.t += 1;
        let (c1, c2) = (1.0 - B1.powi(self.t), 1.0 - B2.powi(self.t));
        for i in 0..x.len() {
            self.m[i] = B1 * self.m[i] + (1.0 - B1) * g[i];
            self.v[i] = B2 * self.v[i] + (1.0 - B2) * g[i] * g[i];
            x[i] -= lr * (self.m[i] / c1) / ((self.v[i] / c2).sqrt() + 1e-8);
        }
    }
}

fn norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// Search `z` for every association at residual boundary `boundary`; also
/// returns the forward-and-backward passes the search ran.
pub(crate) fn search<M: Model>(model: &mut M, shape: Shape, boundary: usize, assocs: &[Association], settings: &Settings, on_step: &mut dyn FnMut(u32, f64)) -> Result<(Vec<Found>, u64), String> {
    let seqs = search_sequences(assocs, &settings.prefixes);
    // Which sequences carry no prefix: per association, every `1 + prefixes` sequences start a phrasing's run with
    // the bare phrasing.
    let unprefixed: Vec<bool> = {
        let mut seen = vec![0usize; assocs.len()];
        seqs.iter().map(|(e, _)| { let i = seen[*e]; seen[*e] += 1; i.is_multiple_of(1 + settings.prefixes.len()) }).collect()
    };
    shape.check(&seqs.iter().map(|(_, s)| s.clone()).collect::<Vec<_>>())?;
    let d = model.edit_seams().ok_or("the model offers no edit seams")?.residual_width();

    // The clean residual at every focus row, before anything is overridden.
    let mut h = vec![0.0f32; seqs.len() * d];
    for (c, chunk) in seqs.chunks(shape.rows).enumerate() {
        let refs: Vec<&Sequence> = chunk.iter().map(|(_, s)| s).collect();
        shape.set(model, &refs);
        let rows = model.edit_seams().unwrap().capture(&[model::editing::Tap::Residual(boundary)], &focus_positions(&refs))?.remove(0);
        h[c * shape.rows * d..c * shape.rows * d + rows.len()].copy_from_slice(&rows);
    }
    // Each association's own row: its first sequence is the prompt with no prefix.
    let first: Vec<usize> = (0..assocs.len()).map(|e| seqs.iter().position(|(i, _)| *i == e).expect("every association has a sequence")).collect();
    let h_norm: Vec<f32> = first.iter().map(|&s| norm(&h[s * d..(s + 1) * d]).max(1e-6)).collect();

    let mut delta = vec![0.0f32; assocs.len() * d];
    let mut adam: Vec<Adam> = (0..assocs.len()).map(|_| Adam { m: vec![0.0; d], v: vec![0.0; d], t: 0 }).collect();
    let mut done = vec![false; assocs.len()];
    // The best vector each search has measured (a step's update is measured only by the next step, and an
    // oscillating step can end worse than one before it): what the search returns. Ranked by how far the weakest
    // target token clears its bar, then by the loss.
    let mut best = delta.clone();
    let mut best_rank = vec![(f64::NEG_INFINITY, f64::NEG_INFINITY); assocs.len()];
    let mut best_loss = vec![f64::NAN; assocs.len()];
    let mut loss = vec![f64::NAN; assocs.len()];
    let mut steps = vec![0u32; assocs.len()];
    let mut passes = 0u64;

    let erasing = assocs.iter().any(|a| a.kind == Kind::Erase);
    if erasing {
        model.token_objectives_mut().ok_or("the model reports no per-token log-probabilities")?.enable_weighted_loss();
    }
    model.edit_seams_mut().ok_or("the model offers no edit seams")?.set_residual_override(Some((boundary, shape.rows as u32)))?;
    let outcome = (|| -> Result<(), String> {
        for step in 0..settings.target_steps {
            let mut grad = vec![0.0f32; assocs.len() * d];
            let mut nll = vec![0.0f64; assocs.len()];
            let mut count = vec![0usize; assocs.len()];
            // An erasure's largest first-token probability over its sequences.
            let mut first = vec![0.0f64; assocs.len()];
            // An insertion's smallest target-token probability over its sequences.
            // An insertion's smallest target-token probability over its unprefixed sequences (the prompt and its
            // phrasings, what is measured) and over all of them.
            let mut weakest = vec![1.0f64; assocs.len()];
            let mut weakest_all = vec![1.0f64; assocs.len()];
            // Only the sequences of associations still searching: a converged one's vector no longer moves.
            let active: Vec<usize> = (0..seqs.len()).filter(|&i| !done[seqs[i].0]).collect();
            let active_tokens: usize = active.iter().map(|&i| seqs[i].1.scored().count()).sum();
            for part in active.chunks(shape.rows) {
                let chunk: Vec<&(usize, Sequence)> = part.iter().map(|&i| &seqs[i]).collect();
                // Pad to the override's fixed row count with copies of the first sequence, unscored: their rows get
                // their own clean value and no gradient.
                let mut refs: Vec<&Sequence> = chunk.iter().map(|(_, s)| s).collect();
                let pad = Sequence { targets: vec![model::train::IGNORE; refs[0].tokens.len()], ..refs[0].clone() };
                let real = refs.len();
                while refs.len() < shape.rows {
                    refs.push(&pad);
                }
                let mut values = Vec::with_capacity(shape.rows * d);
                for r in 0..refs.len() {
                    let s = part[r.min(real - 1)];
                    let row = &h[s * d..(s + 1) * d];
                    if r < real {
                        let e = chunk[r].0;
                        values.extend(row.iter().zip(&delta[e * d..(e + 1) * d]).map(|(x, y)| x + y));
                    } else {
                        values.extend_from_slice(&h[part[0] * d..(part[0] + 1) * d]);
                    }
                }
                shape.set(model, &refs);
                passes += 1;
                let seams = model.edit_seams().unwrap();
                seams.write_override(&focus_positions(&refs), &values)?;
                let objectives = model.token_objectives().ok_or("the model reports no per-token log-probabilities")?;
                objectives.set_loss_denominator(active_tokens as f32);
                model.zero_grads();
                model.forward();
                let lp = objectives.batch_token_logprobs();
                if erasing {
                    // An insertion's tokens weigh 1, an erasure's -p / (1 - p): the gradient of -log(1 - p).
                    let mut weights = vec![0.0f32; shape.rows * shape.block];
                    for (r, (e, s)) in chunk.iter().enumerate() {
                        for p in s.scored() {
                            let i = r * shape.block + p;
                            weights[i] = match assocs[*e].kind {
                                Kind::Insert => 1.0,
                                Kind::Erase => {
                                    let prob = lp[i].exp().min(0.999);
                                    -prob / (1.0 - prob)
                                }
                            };
                        }
                    }
                    objectives.set_loss_weights(&weights);
                }
                model.backward();
                let g = model.edit_seams().unwrap().override_grad()?;
                for (r, (e, s)) in chunk.iter().enumerate() {
                    let plain = unprefixed[part[r]];
                    for (acc, v) in grad[e * d..(e + 1) * d].iter_mut().zip(&g[r * d..(r + 1) * d]) {
                        *acc += v;
                    }
                    for (k, p) in s.scored().enumerate() {
                        let logp = f64::from(lp[r * shape.block + p]);
                        nll[*e] += match assocs[*e].kind {
                            Kind::Insert => -logp,
                            Kind::Erase => -(1.0 - logp.exp()).max(1e-12).ln(),
                        };
                        if k == 0 {
                            first[*e] = first[*e].max(logp.exp());
                        }
                        weakest_all[*e] = weakest_all[*e].min(logp.exp());
                        if plain {
                            weakest[*e] = weakest[*e].min(logp.exp());
                        }
                        count[*e] += 1;
                    }
                }
            }
            for e in 0..assocs.len() {
                // A converged association was not run this step: its last measurement stands.
                if done[e] || count[e] == 0 {
                    continue;
                }
                let mean = nll[e] / count[e] as f64;
                loss[e] = mean;
                let rank = match assocs[e].kind {
                    Kind::Insert => (weakest[e], weakest_all[e] - mean),
                    Kind::Erase => (-first[e], -mean),
                };
                if rank > best_rank[e] {
                    best_rank[e] = rank;
                    best_loss[e] = mean;
                    best[e * d..(e + 1) * d].copy_from_slice(&delta[e * d..(e + 1) * d]);
                }
                // Converged: an insertion whose target is near certain, an erasure whose target no sequence starts.
                let converged = match assocs[e].kind {
                    Kind::Insert => weakest[e] >= settings.target_margin,
                    Kind::Erase => first[e] < settings.erase_prob,
                };
                if converged {
                    done[e] = true;
                    continue;
                }
                let x = &mut delta[e * d..(e + 1) * d];
                let scale = 2.0 * settings.target_decay / (h_norm[e] * h_norm[e]);
                let g: Vec<f32> = grad[e * d..(e + 1) * d].iter().zip(x.iter()).map(|(g, x)| g + scale * x).collect();
                adam[e].step(x, &g, settings.target_lr);
                let cap = settings.target_clamp * h_norm[e];
                let n = norm(x);
                if n > cap {
                    x.iter_mut().for_each(|v| *v *= cap / n);
                }
                steps[e] = step + 1;
            }
            on_step(step + 1, loss.iter().sum::<f64>() / assocs.len() as f64);
            if done.iter().all(|&f| f) {
                break;
            }
        }
        Ok(())
    })();
    model.edit_seams_mut().unwrap().set_residual_override(None)?;
    outcome?;

    let found = (0..assocs.len())
        .map(|e| {
            let row = &h[first[e] * d..(first[e] + 1) * d];
            let dl = &best[e * d..(e + 1) * d];
            Found { z: row.iter().zip(dl).map(|(x, y)| x + y).collect(), relative_shift: f64::from(norm(dl) / h_norm[e]), final_loss: best_loss[e], steps: steps[e] }
        })
        .collect();
    Ok((found, passes))
}
