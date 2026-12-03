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
//! is the mean of the target's negative log-likelihood over the prompt alone
//! and the prompt behind each context prefix, plus a decay on
//! `|delta|^2 / |h|^2`, per association: searching several together leaves
//! each one's objective what it is alone. An
//! erasure minimizes the unlikelihood `-log(1 - p)` of each target token
//! instead, whose gradient is the cross-entropy gradient weighted by
//! `-p / (1 - p)`: it fades as the target becomes improbable, so the
//! representation moves only as far as the erasure needs (an unbounded ascent
//! of the likelihood erases the relation for every subject, measured). `|delta|`
//! is clamped to a share of `|h|`. The steps taken are a cost of the edit and
//! the report counts them.
//!
//! A residual stream of several copies (hyper-connections) takes the top edited
//! projection's output `y` into copy `j` with a per-row gain `g_j`
//! (`Tap::WriteGains`), so only changes of the form `g ⊗ dy` can be written
//! there. The search then moves `dy` (the projection's output width) and
//! overrides the stream with `h + g ⊗ dy`, each sequence with its own gains:
//! searched freely over every copy, the representation found was mostly one no
//! output change can write (on DeepSeek V4.1, 75-88% of it stayed unwritten).

use model::editing::Editable;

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

/// The gradient of one association's objective (its own mean loss plus `decay_scale |x|^2 / 2`) from `batch`, the
/// gradient read back for its vector `x`. The batch's loss is a mean over all `active_tokens` of the associations
/// searched together, so `batch` is the association's own mean's gradient scaled by `own_tokens / active_tokens`;
/// rescaled to its own mean, its balance with the decay does not depend on how many associations are searched
/// together (it did, and a hundred associations searched at once never converged, measured).
fn own_gradient(batch: &[f32], active_tokens: usize, own_tokens: usize, decay_scale: f32, x: &[f32]) -> Vec<f32> {
    let own = active_tokens as f32 / own_tokens.max(1) as f32;
    batch.iter().zip(x).map(|(g, x)| own * g + decay_scale * x).collect()
}

/// Search `z` for every association at residual boundary `boundary`; also
/// returns the forward-and-backward passes the search ran.
pub(crate) fn search<M: Editable>(model: &mut M, shape: Shape, boundary: usize, writer: Option<&str>, assocs: &[Association], settings: &Settings, on_step: &mut dyn FnMut(u32, f64)) -> Result<(Vec<Found>, u64), String> {
    let seqs = search_sequences(assocs, &settings.prefixes);
    // Which sequences carry no prefix: per association, every `1 + prefixes` sequences start a phrasing's run with
    // the bare phrasing.
    let unprefixed: Vec<bool> = {
        let mut seen = vec![0usize; assocs.len()];
        seqs.iter().map(|(e, _)| { let i = seen[*e]; seen[*e] += 1; i.is_multiple_of(1 + settings.prefixes.len()) }).collect()
    };
    shape.check(&seqs.iter().map(|(_, s)| s.clone()).collect::<Vec<_>>())?;
    let d = model.edit_seams().ok_or("the model offers no edit seams")?.residual_width();

    // The clean residual at every focus row, before anything is overridden, and (for a stream of several copies) the
    // gains each copy takes the top projection's output with there.
    let mut h = vec![0.0f32; seqs.len() * d];
    let mut gains: Vec<f32> = Vec::new();
    let mut copies = 1usize;
    for (c, chunk) in seqs.chunks(shape.rows).enumerate() {
        let refs: Vec<&Sequence> = chunk.iter().map(|(_, s)| s).collect();
        shape.set(model, &refs);
        let mut taps = vec![model::editing::Tap::Residual(boundary)];
        if let Some(name) = writer {
            taps.push(model::editing::Tap::WriteGains(name));
        }
        let mut got = model.edit_seams().unwrap().capture(&taps, &focus_positions(&refs))?.into_iter();
        let rows = got.next().expect("a residual tap");
        h[c * shape.rows * d..c * shape.rows * d + rows.len()].copy_from_slice(&rows);
        if let Some(g) = got.next() {
            copies = g.len() / refs.len();
            gains.extend(g);
        }
    }
    if writer.is_none() {
        gains = vec![1.0; seqs.len()];
    }
    if copies == 0 || d % copies != 0 {
        return Err(format!("the residual stream's width {d} is not {copies} copies of one output width"));
    }
    // The searched change's width: the stream's, or one copy's.
    let dw = d / copies;
    let gains_of = |s: usize| &gains[s * copies..(s + 1) * copies];
    // `g ⊗ delta`: the stream change the search's vector makes in sequence `s`.
    let expand = |delta: &[f32], s: usize| -> Vec<f32> { gains_of(s).iter().flat_map(|g| delta.iter().map(move |x| g * x)).collect() };
    // Each association's own row: its first sequence is the prompt with no prefix.
    let first: Vec<usize> = (0..assocs.len()).map(|e| seqs.iter().position(|(i, _)| *i == e).expect("every association has a sequence")).collect();
    let h_norm: Vec<f32> = first.iter().map(|&s| norm(&h[s * d..(s + 1) * d]).max(1e-6)).collect();
    // `|g|` at each association's own focus: the stream change is `|g| |delta|` long.
    let g_norm: Vec<f32> = first.iter().map(|&s| norm(gains_of(s)).max(1e-6)).collect();

    let mut delta = vec![0.0f32; assocs.len() * dw];
    let mut adam: Vec<Adam> = (0..assocs.len()).map(|_| Adam { m: vec![0.0; dw], v: vec![0.0; dw], t: 0 }).collect();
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
            let mut grad = vec![0.0f32; assocs.len() * dw];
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
                        values.extend(row.iter().zip(expand(&delta[e * dw..(e + 1) * dw], s)).map(|(x, y)| x + y));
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
                    // the chain rule through `h + g ⊗ delta`
                    for (j, gj) in gains_of(part[r]).iter().enumerate() {
                        for (acc, v) in grad[e * dw..(e + 1) * dw].iter_mut().zip(&g[r * d + j * dw..r * d + (j + 1) * dw]) {
                            *acc += gj * v;
                        }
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
                    best[e * dw..(e + 1) * dw].copy_from_slice(&delta[e * dw..(e + 1) * dw]);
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
                let x = &mut delta[e * dw..(e + 1) * dw];
                let scale = 2.0 * settings.target_decay * g_norm[e] * g_norm[e] / (h_norm[e] * h_norm[e]);
                let g = own_gradient(&grad[e * dw..(e + 1) * dw], active_tokens, count[e], scale, x);
                adam[e].step(x, &g, settings.target_lr);
                let cap = settings.target_clamp * h_norm[e] / g_norm[e];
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
            let dl = expand(&best[e * dw..(e + 1) * dw], first[e]);
            Found { z: row.iter().zip(&dl).map(|(x, y)| x + y).collect(), relative_shift: f64::from(norm(&dl) / h_norm[e]), final_loss: best_loss[e], steps: steps[e] }
        })
        .collect();
    Ok((found, passes))
}

#[cfg(test)]
mod tests {
    use super::own_gradient;

    /// An association's step is the same whether it is searched alone or among many: the batch gradient its vector
    /// reads back shrinks with the other associations' tokens, and the decay's pull must not grow against it.
    #[test]
    fn an_associations_step_does_not_depend_on_its_batch_mates() {
        let own_mean = [0.4f32, -1.2, 0.3];
        let x = [0.5f32, 0.1, -0.2];
        let (own_tokens, decay) = (6usize, 0.7f32);
        let step = |active: usize| {
            let batch: Vec<f32> = own_mean.iter().map(|g| g * own_tokens as f32 / active as f32).collect();
            own_gradient(&batch, active, own_tokens, decay, &x)
        };
        let alone = step(own_tokens);
        for active in [12, 60, 600] {
            for (a, b) in alone.iter().zip(step(active)) {
                assert!((a - b).abs() < 1e-5, "alone {alone:?}, among {active} tokens {b}");
            }
        }
    }
}
