// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training a model on new work without losing what its released
// version already does, for its clients. If your team needs expertise in continual fine-tuning and regression-safe
// model updates then you can procure our services by sending an email to info@swedishembedded.com.

//! KL terms on per-token log-probabilities, applied through the shared weighted cross-entropy backward
//! ([`crate::training::TokenObjectives`]): one forward, the term's per-token weights, one backward.
//!
//! **KL to the champion on a rehearsal set.** A rehearsal token is one the champion (the released model a run must
//! not regress from) produced, with its log-probability under the champion `c` recorded beside it (the `score`
//! action). With `u = new_lp - champion_lp`, the token's term is `beta * (e^u - u - 1)`: non-negative, zero where the
//! policy and the champion agree, and its expectation over the champion's tokens is `beta * KL(champion || policy)`
//! (the policy-to-champion ratio has mean 1 under the champion). Descended with the token fixed, its gradient is
//! `beta * (e^u - 1) * grad new_lp`, whose expectation over the champion's tokens is `sum_a (pi_a - c_a) grad ln pi_a
//! = grad KL(champion || policy)` exactly: the forward KL, which keeps the policy covering what the champion does,
//! with the ratio as a control variate (plain cross-entropy on the same tokens has the same expectation and pushes
//! on long after the policy matches the champion; this term stops there).
//!
//! The ordinary cross-entropy backward writes `-grad new_lp` per position, so the term enters as the CE-gradient
//! weight `beta * (1 - e^u)`: positive where the policy gives the token less than the champion does, negative where
//! it gives more. The exponential is continued along its tangent past [`MAX_LOG_RATIO`] ([`bounded_exp`]), so the
//! loss and the weight stay finite and the weight stays the loss's derivative.

use crate::training::TokenObjectives;

/// The largest exponent evaluated exactly: `exp(20)` is about 4.9e8, far outside any trust region and still finite
/// in f32. Past it the exponential continues along its tangent at the cap ([`bounded_exp`]), so a policy that has
/// drifted cannot make a loss or a weight overflow, and the weight stays the derivative of the loss reported.
pub const MAX_LOG_RATIO: f32 = 20.0;

/// `exp(x)` and its slope, continued linearly beyond [`MAX_LOG_RATIO`]: `exp(c) * (1 + x - c)` there, whose value and
/// slope match the exponential at the cap. The term built on it is C1, so a loss and its analytic gradient weight
/// agree everywhere, including past the cap. Evaluated in f64 so the extension does not round at the cap.
#[must_use]
pub fn bounded_exp(x: f64) -> (f64, f64) {
    let cap = f64::from(MAX_LOG_RATIO);
    if x <= cap {
        let e = x.exp();
        (e, e)
    } else {
        let at_cap = cap.exp();
        (at_cap * (1.0 + x - cap), at_cap)
    }
}

/// The default weight of the KL-to-champion term on a rehearsal token (a run sets its own: `FitOpts::champion_beta`,
/// the policy gradient's `champion_beta`): at 1 a rehearsal token pulls a policy below the champion as hard as
/// cross-entropy does at the start (`1 - e^u` is close to 1 far below it), and stops pulling once the policy gives
/// the token what the champion gives it.
pub const DEFAULT_CHAMPION_BETA: f32 = 1.0;

/// Refuse a KL-to-champion weight that is not a finite number of at least 0, naming the parameter.
pub fn check_champion_beta(beta: f32) -> Result<f32, String> {
    if beta.is_finite() && beta >= 0.0 {
        Ok(beta)
    } else {
        Err(format!("champion_beta {beta}: the KL-to-champion weight is a finite number of at least 0"))
    }
}

/// One rehearsal token's KL-to-champion term: its loss and its CE-gradient weight (the loss's derivative in the
/// token's log-probability, negated).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChampionTerm {
    pub loss: f64,
    pub weight: f64,
}

/// The KL-to-champion term of one rehearsal token (see the module doc): `new_lp` the policy's log-probability of it,
/// `champion_lp` the champion's, `beta` the term's weight.
#[must_use]
pub fn champion_term(new_lp: f32, champion_lp: f32, beta: f32) -> ChampionTerm {
    let u = f64::from(new_lp) - f64::from(champion_lp);
    let (e, slope) = bounded_exp(u);
    let beta = f64::from(beta);
    ChampionTerm { loss: beta * (e - u - 1.0), weight: beta * (1.0 - slope) }
}

/// The batch's per-token weights for the forward of a step that carries rehearsal tokens: `weights` with every
/// rehearsal position (`champion` not NaN) at 0, so the forward's cross-entropy leaves them out and the term alone
/// stands for them.
#[must_use]
pub fn forward_weights(weights: &[f32], champion: &[f32]) -> Vec<f32> {
    assert_eq!(weights.len(), champion.len(), "one champion log-probability (or NaN) per position");
    weights.iter().zip(champion).map(|(&w, c)| if c.is_nan() { w } else { 0.0 }).collect()
}

/// After the forward of a batch set with [`forward_weights`]: set the backward's per-token weights (`weights` where
/// `champion` is NaN, the term's weight at every rehearsal position) and return the term's loss over the batch,
/// divided by `denominator` (the count the forward's cross-entropy is divided by, so the two add into one per-token
/// mean). `beta` must be finite and at least 0, `denominator` positive. A rehearsal position must be a supervised one
/// (its target scored by the forward); the dataset that pairs them checks it.
pub fn apply_champion_kl(objectives: &dyn TokenObjectives, weights: &[f32], champion: &[f32], beta: f32, denominator: f32) -> f64 {
    assert!(beta.is_finite() && beta >= 0.0, "champion KL weight {beta} is not a finite number of at least 0");
    assert!(denominator > 0.0, "loss denominator {denominator} is not positive");
    let new_lps = objectives.batch_token_logprobs();
    assert_eq!(new_lps.len(), champion.len(), "one champion log-probability (or NaN) per position of the batch");
    assert_eq!(weights.len(), champion.len(), "one weight per position of the batch");
    let mut loss = 0.0;
    let backward: Vec<f32> = new_lps
        .iter()
        .zip(champion)
        .zip(weights)
        .map(|((&new_lp, &champion_lp), &w)| {
            if champion_lp.is_nan() {
                return w;
            }
            let term = champion_term(new_lp, champion_lp, beta);
            loss += term.loss;
            term.weight as f32
        })
        .collect();
    objectives.set_loss_weights(&backward);
    loss / f64::from(denominator)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_term_is_zero_where_policy_and_champion_agree_and_positive_elsewhere() {
        assert_eq!(champion_term(-1.3, -1.3, 0.5), ChampionTerm { loss: 0.0, weight: 0.0 });
        for (new_lp, champion_lp) in [(-0.1, -3.0), (-3.0, -0.1), (-50.0, -0.01), (-0.01, -60.0)] {
            let t = champion_term(new_lp, champion_lp, 0.5);
            assert!(t.loss > 0.0 && t.loss.is_finite() && t.weight.is_finite(), "{new_lp} {champion_lp}: {t:?}");
            // A policy below the champion is pulled up (positive CE weight), one above it pushed down.
            assert_eq!(t.weight > 0.0, new_lp < champion_lp, "{new_lp} {champion_lp}: {t:?}");
        }
    }

    #[test]
    fn the_weight_is_the_negated_derivative_of_the_loss_past_the_cap_too() {
        for (new_lp, champion_lp) in [(-2.0f32, -0.5f32), (-0.2, -2.5), (-0.01, -25.0), (-0.01, -40.0)] {
            let h = 1e-3f32;
            let numeric = (champion_term(new_lp + h, champion_lp, 0.7).loss - champion_term(new_lp - h, champion_lp, 0.7).loss) / (2.0 * f64::from(h));
            let weight = champion_term(new_lp, champion_lp, 0.7).weight;
            assert!((weight + numeric).abs() <= 1e-3 * numeric.abs().max(1.0), "{new_lp} {champion_lp}: weight {weight} vs -dL/dlp {}", -numeric);
        }
    }

    /// Over every token of a small vocabulary, weighted by the champion's probability: the term's expected value is
    /// `beta * KL(c || pi)` and its expected gradient in the logits is `beta * (pi - c)`, the gradient of that KL.
    #[test]
    fn over_the_champions_tokens_the_term_is_the_forward_kl_and_its_gradient() {
        let softmax = |z: &[f64]| {
            let m = z.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = z.iter().map(|v| (v - m).exp()).collect();
            let s: f64 = e.iter().sum();
            e.into_iter().map(|v| v / s).collect::<Vec<f64>>()
        };
        let pi = softmax(&[0.3, -1.2, 2.0, 0.0, -0.5]);
        let c = softmax(&[1.0, 0.4, -0.3, 0.9, -2.0]);
        let beta = 0.8;
        let kl: f64 = c.iter().zip(&pi).map(|(c, p)| c * (c / p).ln()).sum();
        let expected_loss: f64 = (0..5).map(|a| c[a] * champion_term(pi[a].ln() as f32, c[a].ln() as f32, beta as f32).loss).sum();
        assert!((expected_loss - beta * kl).abs() < 1e-5, "{expected_loss} vs {}", beta * kl);
        // d/dz of the term at token a is weight_a * (pi - onehot(a)) (the CE backward's row, scaled).
        for j in 0..5 {
            let grad: f64 = (0..5).map(|a| c[a] * champion_term(pi[a].ln() as f32, c[a].ln() as f32, beta as f32).weight * (pi[j] - f64::from(u8::from(a == j)))).sum();
            assert!((grad - beta * (pi[j] - c[j])).abs() < 1e-5, "logit {j}: {grad} vs {}", beta * (pi[j] - c[j]));
        }
    }

    #[test]
    fn forward_weights_drop_exactly_the_rehearsal_positions() {
        assert_eq!(forward_weights(&[1.0, 0.5, 2.0], &[f32::NAN, -0.3, f32::NAN]), [1.0, 0.0, 2.0]);
    }
}
