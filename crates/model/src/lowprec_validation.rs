// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for qualifying FP8 and FP4 training recipes before a long pretraining run
// depends on them for its clients. If your team needs expertise in low-precision training numerics and their
// acceptance criteria then you can procure our services by sending an email to info@swedishembedded.com.

//! Validation of a low-precision training recipe against its f32 reference over a horizon (PT-B21c, B-023).
//!
//! A recipe ([`crate::lowprec`]) can keep the loss reduction of a short run and still fail over a long one: rounding
//! that is biased drifts the weights step after step, a gradient flushed to zero stalls the update of the weights it
//! feeds, the loss of rare tokens (whose logits see few and small gradients) degrades before the mean loss shows it,
//! and a run can diverge long after its first steps. This module measures each of those from two runs that differ
//! only in their GEMM numerics (same initial weights, same data order, same seed) and holds them to thresholds that
//! are data ([`Thresholds`], JSON), not code: the named documents in `crates/model/assets/lowprec_validation/` are
//! the tiny CPU check's and the long-horizon GPU qualification's.
//!
//! Each run is a [`Trace`]: its loss per step, its rare-token loss per evaluation (both runs evaluated at the same
//! steps), the fraction of the watched weights each update left bit-for-bit unchanged ([`stagnant_fraction`]) and the
//! watched weights before the first and after the last update. [`compare`] turns a reference and a candidate into a
//! [`Comparison`]:
//!
//! | measure | definition |
//! |---|---|
//! | `loss_gap` | `(mean_w(L_c) - mean_w(L_r)) / mean_w(L_r)`, `mean_w` the mean over the last `window` steps |
//! | `rare_loss_gap` | the same over the last `window` rare-token evaluations |
//! | `diverged_at` | the first step at or past `warmup` whose candidate loss is not finite or exceeds `divergence_ratio` times the reference's |
//! | `weight_bias` | `abs(mean(W_c - W_r)) / rms(W_r - W_0)`: the signed drift the recipe accumulated, against how far training moved the weights |
//! | `stagnation_excess` | `mean(S_c) - mean(S_r)` over the updates, `S` the stagnant fraction |
//!
//! [`validate`] compares every seed's pair and reports each failure by seed and measure; a recipe passes when no
//! seed fails any threshold. Everything is f64 on the host: a trace is a few numbers per step and two weight vectors.

use serde::{Deserialize, Serialize};

/// The acceptance thresholds of one validation (`crates/model/assets/lowprec_validation/*.json`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Thresholds {
    /// Steps (and rare-token evaluations) the loss gaps average over at the end of the run.
    pub window: usize,
    /// Steps at the start the divergence check skips (the first updates of a fresh model move the loss the most).
    pub warmup: usize,
    /// The largest relative final-window loss gap of the candidate over the reference.
    pub max_loss_gap: f64,
    /// The largest relative final-window rare-token loss gap.
    pub max_rare_loss_gap: f64,
    /// A step past `warmup` whose candidate loss exceeds this multiple of the reference's is a divergence.
    pub divergence_ratio: f64,
    /// The largest accumulated weight bias.
    pub max_weight_bias: f64,
    /// The largest excess of the candidate's stagnant fraction over the reference's.
    pub max_stagnation_excess: f64,
}

/// The named threshold documents shipped with the engine, by name.
const NAMED: [(&str, &str); 2] = [("tiny_cpu", include_str!("../assets/lowprec_validation/tiny_cpu.json")), ("long_horizon", include_str!("../assets/lowprec_validation/long_horizon.json"))];

impl Thresholds {
    /// Parse a threshold document, refusing unknown fields and values that cannot be thresholds.
    pub fn from_json(text: &str) -> Result<Thresholds, String> {
        let t: Thresholds = serde_json::from_str(text).map_err(|e| format!("lowprec validation thresholds: {e}"))?;
        t.check()?;
        Ok(t)
    }

    /// The shipped document `name` (`tiny_cpu`, `long_horizon`).
    pub fn named(name: &str) -> Result<Thresholds, String> {
        let (_, text) = NAMED.iter().find(|(n, _)| *n == name).ok_or_else(|| format!("lowprec validation: no threshold document named {name:?} (known: {})", NAMED.map(|(n, _)| n).join(", ")))?;
        Thresholds::from_json(text)
    }

    fn check(&self) -> Result<(), String> {
        if self.window == 0 {
            return Err("lowprec validation thresholds: window must be at least 1".into());
        }
        for (name, v) in [("max_loss_gap", self.max_loss_gap), ("max_rare_loss_gap", self.max_rare_loss_gap), ("max_weight_bias", self.max_weight_bias), ("max_stagnation_excess", self.max_stagnation_excess)] {
            if !(v.is_finite() && v >= 0.0) {
                return Err(format!("lowprec validation thresholds: {name} {v} must be finite and non-negative"));
            }
        }
        if !(self.divergence_ratio.is_finite() && self.divergence_ratio > 1.0) {
            return Err(format!("lowprec validation thresholds: divergence_ratio {} must be finite and above 1", self.divergence_ratio));
        }
        Ok(())
    }

    /// Every threshold `c` exceeds, each naming the measure, its value and the bound.
    pub fn failures(&self, c: &Comparison) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(step) = c.diverged_at {
            out.push(format!("diverged at step {step} (loss above {} times the reference's, or not finite)", self.divergence_ratio));
        }
        for (name, v, bound) in [("loss_gap", c.loss_gap, self.max_loss_gap), ("rare_loss_gap", c.rare_loss_gap, self.max_rare_loss_gap), ("weight_bias", c.weight_bias, self.max_weight_bias), ("stagnation_excess", c.stagnation_excess, self.max_stagnation_excess)] {
            // A NaN measure fails.
            if v.is_nan() || v > bound {
                out.push(format!("{name} {v:.6} above {bound}"));
            }
        }
        out
    }
}

/// What one run recorded for the validation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Trace {
    /// The training loss of every step, in order.
    pub losses: Vec<f64>,
    /// The rare-token loss of every evaluation, in order (the two runs evaluate at the same steps).
    pub rare_losses: Vec<f64>,
    /// Per update, the fraction of the watched weights it left bit-for-bit unchanged ([`stagnant_fraction`]).
    pub stagnant: Vec<f64>,
    /// The watched weights before the first update (the same in both runs) and after the last.
    pub initial_weights: Vec<f32>,
    pub final_weights: Vec<f32>,
}

/// The measures of a candidate run against its reference ([`compare`]).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Comparison {
    pub loss_gap: f64,
    pub rare_loss_gap: f64,
    pub diverged_at: Option<usize>,
    pub weight_bias: f64,
    pub stagnation_excess: f64,
}

/// The fraction of `before`'s entries an update left bit-for-bit unchanged in `after`.
pub fn stagnant_fraction(before: &[f32], after: &[f32]) -> f64 {
    assert_eq!(before.len(), after.len(), "stagnant_fraction: the snapshots must be the same weights");
    if before.is_empty() {
        return 0.0;
    }
    before.iter().zip(after).filter(|(a, b)| a.to_bits() == b.to_bits()).count() as f64 / before.len() as f64
}

fn tail_mean(v: &[f64], window: usize) -> f64 {
    let tail = &v[v.len() - window.min(v.len())..];
    tail.iter().sum::<f64>() / tail.len() as f64
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

/// The candidate's measures against the reference under `thresholds`' window and warmup. Refuses traces that are not
/// two runs of one problem: different lengths, empty losses or evaluations, different watched weights or initial
/// weights that differ.
pub fn compare(reference: &Trace, candidate: &Trace, thresholds: &Thresholds) -> Result<Comparison, String> {
    let same = |what: &str, a: usize, b: usize| if a == b { Ok(()) } else { Err(format!("lowprec validation: the runs recorded {a} and {b} {what}")) };
    same("steps", reference.losses.len(), candidate.losses.len())?;
    same("rare-token evaluations", reference.rare_losses.len(), candidate.rare_losses.len())?;
    same("updates", reference.stagnant.len(), candidate.stagnant.len())?;
    same("watched weights", reference.initial_weights.len(), candidate.initial_weights.len())?;
    same("final watched weights", reference.final_weights.len(), reference.initial_weights.len())?;
    same("final watched weights", candidate.final_weights.len(), candidate.initial_weights.len())?;
    if reference.losses.is_empty() || reference.rare_losses.is_empty() || reference.initial_weights.is_empty() {
        return Err("lowprec validation: a trace needs at least one step, one rare-token evaluation and one watched weight".into());
    }
    if reference.initial_weights.iter().zip(&candidate.initial_weights).any(|(a, b)| a.to_bits() != b.to_bits()) {
        return Err("lowprec validation: the runs start from different weights; compare runs of one initialization".into());
    }
    let gap = |c: f64, r: f64| (c - r) / r;
    let loss_gap = gap(tail_mean(&candidate.losses, thresholds.window), tail_mean(&reference.losses, thresholds.window));
    let rare_loss_gap = gap(tail_mean(&candidate.rare_losses, thresholds.window), tail_mean(&reference.rare_losses, thresholds.window));
    let diverged_at = candidate.losses.iter().zip(&reference.losses).enumerate().skip(thresholds.warmup).find(|(_, (c, r))| !c.is_finite() || **c > thresholds.divergence_ratio * **r).map(|(step, _)| step);
    let (mut drift, mut moved) = (0.0f64, 0.0f64);
    for ((&w0, &wr), &wc) in reference.initial_weights.iter().zip(&reference.final_weights).zip(&candidate.final_weights) {
        drift += f64::from(wc) - f64::from(wr);
        moved += (f64::from(wr) - f64::from(w0)).powi(2);
    }
    let n = reference.initial_weights.len() as f64;
    let rms_moved = (moved / n).sqrt();
    let weight_bias = if rms_moved > 0.0 { (drift / n).abs() / rms_moved } else { f64::INFINITY };
    let stagnation_excess = mean(&candidate.stagnant) - mean(&reference.stagnant);
    Ok(Comparison { loss_gap, rare_loss_gap, diverged_at, weight_bias, stagnation_excess })
}

/// Every seed's comparison and the failures, each prefixed with its seed's index.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Validation {
    pub seeds: Vec<Comparison>,
    pub failures: Vec<String>,
}

impl Validation {
    pub fn passed(&self) -> bool {
        self.failures.is_empty()
    }
}

/// Compare each seed's `(reference, candidate)` pair and hold it to `thresholds`.
pub fn validate(pairs: &[(Trace, Trace)], thresholds: &Thresholds) -> Result<Validation, String> {
    if pairs.is_empty() {
        return Err("lowprec validation: no seed to validate".into());
    }
    let mut out = Validation { seeds: Vec::new(), failures: Vec::new() };
    for (seed, (reference, candidate)) in pairs.iter().enumerate() {
        let c = compare(reference, candidate, thresholds)?;
        out.failures.extend(thresholds.failures(&c).into_iter().map(|f| format!("seed {seed}: {f}")));
        out.seeds.push(c);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loose() -> Thresholds {
        Thresholds { window: 2, warmup: 1, max_loss_gap: 0.1, max_rare_loss_gap: 0.2, divergence_ratio: 2.0, max_weight_bias: 0.1, max_stagnation_excess: 0.1 }
    }

    fn trace(losses: &[f64], rare: &[f64], stagnant: &[f64], w1: &[f32]) -> Trace {
        Trace { losses: losses.to_vec(), rare_losses: rare.to_vec(), stagnant: stagnant.to_vec(), initial_weights: vec![0.0; w1.len()], final_weights: w1.to_vec() }
    }

    /// Every measure worked by hand on a four-step trace.
    #[test]
    fn each_measure_is_its_definition() {
        let r = trace(&[4.0, 3.0, 2.0, 2.0], &[6.0, 5.0, 4.0], &[0.0, 0.1], &[1.0, -1.0, 1.0, -1.0]);
        let c = trace(&[4.0, 3.5, 2.3, 2.3], &[6.0, 5.5, 5.0], &[0.2, 0.3], &[1.5, -0.5, 1.5, -0.5]);
        let got = compare(&r, &c, &loose()).unwrap();
        // Final window of 2: 2.3 against 2.0; rare 5.25 against 4.5.
        assert!((got.loss_gap - 0.15).abs() < 1e-12, "{got:?}");
        assert!((got.rare_loss_gap - (5.25 - 4.5) / 4.5).abs() < 1e-12, "{got:?}");
        assert_eq!(got.diverged_at, None);
        // The candidate sits 0.5 above the reference everywhere; the reference moved every weight by 1.
        assert!((got.weight_bias - 0.5).abs() < 1e-12, "{got:?}");
        assert!((got.stagnation_excess - 0.2).abs() < 1e-12, "{got:?}");
        let failures = loose().failures(&got);
        assert!(failures.len() == 3 && failures.iter().any(|f| f.starts_with("loss_gap")) && failures.iter().any(|f| f.starts_with("weight_bias")) && failures.iter().any(|f| f.starts_with("stagnation_excess")), "{failures:?}");
    }

    /// A blow-up past the warmup and a non-finite loss are divergences at their step; one inside the warmup is not.
    #[test]
    fn divergence_is_the_first_step_past_warmup_out_of_bounds() {
        let r = trace(&[1.0, 1.0, 1.0, 1.0], &[1.0], &[0.0], &[1.0]);
        let at = |losses: &[f64]| compare(&r, &trace(losses, &[1.0], &[0.0], &[1.0]), &loose()).unwrap().diverged_at;
        assert_eq!(at(&[5.0, 1.0, 1.0, 1.0]), None, "inside the warmup");
        assert_eq!(at(&[1.0, 1.0, 2.5, 1.0]), Some(2));
        assert_eq!(at(&[1.0, f64::NAN, 1.0, 1.0]), Some(1));
        let v = validate(&[(r.clone(), r.clone()), (r.clone(), trace(&[1.0, 1.0, 1.0, f64::INFINITY], &[1.0], &[0.0], &[1.0]))], &loose()).unwrap();
        assert!(!v.passed() && v.failures.iter().any(|f| f.starts_with("seed 1: diverged at step 3")), "{v:?}");
        assert!(v.failures.iter().all(|f| f.starts_with("seed 1")), "the identical pair passes: {v:?}");
    }

    #[test]
    fn runs_of_different_problems_are_refused() {
        let r = trace(&[1.0, 1.0], &[1.0], &[0.0], &[1.0]);
        assert!(compare(&r, &trace(&[1.0], &[1.0], &[0.0], &[1.0]), &loose()).unwrap_err().contains("steps"));
        let mut moved = r.clone();
        moved.initial_weights[0] = 0.5;
        assert!(compare(&r, &moved, &loose()).unwrap_err().contains("different weights"));
        assert!(validate(&[], &loose()).is_err());
    }

    #[test]
    fn stagnation_counts_unchanged_bits() {
        assert_eq!(stagnant_fraction(&[1.0, 2.0, 3.0, -0.0], &[1.0, 2.5, 3.0, 0.0]), 0.5);
    }

    /// The shipped documents parse and hold the long-horizon qualification tighter than the tiny check; a document
    /// with an unknown field or a meaningless bound is refused.
    #[test]
    fn the_named_threshold_documents_are_data() {
        let (tiny, long) = (Thresholds::named("tiny_cpu").unwrap(), Thresholds::named("long_horizon").unwrap());
        assert!(long.max_loss_gap < tiny.max_loss_gap && long.max_rare_loss_gap < tiny.max_rare_loss_gap && long.window > tiny.window);
        assert!(Thresholds::named("nope").unwrap_err().contains("tiny_cpu, long_horizon"));
        let text = serde_json::to_string(&loose()).unwrap();
        assert_eq!(Thresholds::from_json(&text).unwrap(), loose());
        assert!(Thresholds::from_json(&text.replace("\"window\"", "\"windw\"")).is_err());
        assert!(Thresholds::from_json(&text.replace("\"divergence_ratio\":2.0", "\"divergence_ratio\":0.5")).unwrap_err().contains("divergence_ratio"));
    }
}
