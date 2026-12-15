// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Evaluation arithmetic for small exams: the exact one-sided paired binomial sign test a promote/reject decision
//! rests on ([`sign_test`]), its critical count and power ([`sign_test_critical`], [`sign_test_power`]), the unbiased
//! pass@k estimator ([`pass_at_k`]), and intervals for a pass rate: Wilson ([`wilson_interval`]), exact
//! Clopper-Pearson ([`exact_interval`]) and family-clustered ([`clustered_interval`]). Callers pass pairs and counts;
//! nothing here knows what a task is.
//!
//! The sign test lived in `bench::metrics`, but `brain-bench` links every model crate it benchmarks, and the sign
//! test is the significance bar [`crate::gate::gate`] computes, so keeping it there made the gate unreachable from a
//! model crate (see the crate doc). This arithmetic depends on nothing, so it lives where the layering lets every
//! caller use it; `bench::metrics` re-exports the sign test.
//!
//! No external statistics dependency: binomial terms are summed in log space (no overflow or underflow at any exam
//! size), and the normal quantile is found by bisection on a Simpson-integrated normal CDF.

/// Result of [`sign_test`]: the discordant-pair count, how many of those
/// favored the candidate, and the resulting one-sided p-value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SignTest {
    /// Number of discordant pairs (`candidate != baseline`); concordant
    /// (tied) pairs carry no directional information and are excluded.
    pub n: usize,
    /// Of those `n` discordant pairs, how many favored the candidate
    /// (`candidate > baseline`).
    pub k: usize,
    /// One-sided `P(Binomial(n, 0.5) >= k)` - the chance of seeing at least
    /// this many candidate wins among the discordant pairs if the true win
    /// probability were 0.5 (candidate no better than baseline).
    pub p_value: f64,
}

/// Exact one-sided paired sign test, conditioned on discordant pairs only
/// (self-improve roadmap P16's promotion gate; hoisted from an inlined
/// version this fixes two defects in: summing the binomial tail over *every*
/// pair rather than just the discordant ones - wrong-shaped for a binary
/// 0/1 outcome, since a tied pair is not evidence either way - and a
/// `n - k` `usize` subtraction that underflowed whenever `k > n`).
///
/// `candidate` and `baseline` must be the same length, one paired score per
/// task, same tasks in the same order for both arms.
pub fn sign_test(candidate: &[f64], baseline: &[f64]) -> SignTest {
    assert_eq!(candidate.len(), baseline.len(), "sign_test: paired arrays must have equal length");
    let mut n = 0usize;
    let mut k = 0usize;
    for (c, b) in candidate.iter().zip(baseline) {
        if c > b {
            n += 1;
            k += 1;
        } else if c < b {
            n += 1;
        }
    }
    SignTest { n, k, p_value: binom_tail(n, k, 0.5) }
}

/// The fewest candidate wins among `discordant` pairs that [`sign_test`] rejects at one-sided level `alpha`: the
/// smallest `k` with `P(Binomial(discordant, 0.5) >= k) <= alpha`. `None` when no count can (too few pairs).
pub fn sign_test_critical(discordant: usize, alpha: f64) -> Option<usize> {
    (0..=discordant).find(|&k| binom_tail(discordant, k, 0.5) <= alpha)
}

/// The probability that [`sign_test`] rejects at one-sided level `alpha` over `tasks` paired tasks, when each task is
/// discordant with probability `discordance` and a discordant task favours the candidate with probability
/// `win_share`: what an exam of that size can detect. The discordant count is itself binomial, so the power sums the
/// rejection probability over every count it can take.
pub fn sign_test_power(tasks: usize, discordance: f64, win_share: f64, alpha: f64) -> Result<f64, String> {
    for (name, v) in [("discordance", discordance), ("win_share", win_share), ("alpha", alpha)] {
        if !(0.0..=1.0).contains(&v) {
            return Err(format!("sign_test_power: {name} {v} is not a probability"));
        }
    }
    let mut power = 0.0;
    for m in 0..=tasks {
        if let Some(k) = sign_test_critical(m, alpha) {
            power += binom_pmf(tasks, m, discordance) * binom_tail(m, k, win_share);
        }
    }
    Ok(power)
}

/// The unbiased pass@k estimate from `n` samples of which `c` passed: the probability that at least one of `k`
/// samples drawn without replacement passed, `1 - C(n-c, k) / C(n, k)`, as a running product (no factorials).
pub fn pass_at_k(n: usize, c: usize, k: usize) -> Result<f64, String> {
    if c > n || k == 0 || k > n {
        return Err(format!("pass_at_k: needs 0 <= c <= n and 1 <= k <= n, got n={n} c={c} k={k}"));
    }
    if n - c < k {
        return Ok(1.0);
    }
    // C(n-c, k) / C(n, k) = prod over i in (n-c, n] of (1 - k / i).
    let all_fail: f64 = (n - c + 1..=n).map(|i| 1.0 - k as f64 / i as f64).product();
    Ok(1.0 - all_fail)
}

/// A two-sided confidence interval for a proportion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interval {
    pub low: f64,
    pub high: f64,
}

/// The Wilson score interval for `successes` of `trials` at two-sided `confidence` (0.95 for 95 %).
pub fn wilson_interval(successes: usize, trials: usize, confidence: f64) -> Result<Interval, String> {
    check_proportion("wilson_interval", successes, trials, confidence)?;
    let z = normal_quantile((1.0 + confidence) / 2.0);
    let (n, p) = (trials as f64, successes as f64 / trials as f64);
    let denominator = 1.0 + z * z / n;
    let centre = (p + z * z / (2.0 * n)) / denominator;
    let half = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt() / denominator;
    Ok(Interval { low: (centre - half).max(0.0), high: (centre + half).min(1.0) })
}

/// The exact (Clopper-Pearson) interval for `successes` of `trials` at two-sided `confidence`: the rates at which
/// the observed count sits exactly in either tail of `(1 - confidence) / 2`. Never covers less than `confidence`.
pub fn exact_interval(successes: usize, trials: usize, confidence: f64) -> Result<Interval, String> {
    check_proportion("exact_interval", successes, trials, confidence)?;
    let tail = (1.0 - confidence) / 2.0;
    // Each tail is monotone in the rate, so bisection finds where it crosses `tail`.
    let crossing = |rises: &dyn Fn(f64) -> bool| {
        let (mut lo, mut hi) = (0.0f64, 1.0f64);
        for _ in 0..100 {
            let mid = (lo + hi) / 2.0;
            if rises(mid) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        (lo + hi) / 2.0
    };
    let low = if successes == 0 { 0.0 } else { crossing(&|p| binom_tail(trials, successes, p) >= tail) };
    let high = if successes == trials { 1.0 } else { crossing(&|p| 1.0 - binom_tail(trials, successes + 1, p) <= tail) };
    Ok(Interval { low, high })
}

/// An interval for the overall pass rate of tasks grouped into families (`(successes, trials)` per family), whose
/// outcomes may be correlated within a family: the pooled rate with a cluster-robust standard error (the
/// between-family spread of residuals, with the small-sample factor C / (C - 1)), as a normal interval clamped to
/// [0, 1]. Needs at least two families.
pub fn clustered_interval(families: &[(usize, usize)], confidence: f64) -> Result<Interval, String> {
    if families.len() < 2 {
        return Err(format!("clustered_interval: needs at least two families, got {}", families.len()));
    }
    if let Some((i, &(s, t))) = families.iter().enumerate().find(|(_, &(s, t))| s > t || t == 0) {
        return Err(format!("clustered_interval: family {i} has {s} successes of {t} trials"));
    }
    check_confidence("clustered_interval", confidence)?;
    let successes: usize = families.iter().map(|f| f.0).sum();
    let trials: usize = families.iter().map(|f| f.1).sum();
    let rate = successes as f64 / trials as f64;
    let spread: f64 = families.iter().map(|&(s, t)| (s as f64 - rate * t as f64).powi(2)).sum();
    let clusters = families.len() as f64;
    let se = (clusters / (clusters - 1.0) * spread).sqrt() / trials as f64;
    let half = normal_quantile((1.0 + confidence) / 2.0) * se;
    Ok(Interval { low: (rate - half).max(0.0), high: (rate + half).min(1.0) })
}

fn check_proportion(who: &str, successes: usize, trials: usize, confidence: f64) -> Result<(), String> {
    if trials == 0 || successes > trials {
        return Err(format!("{who}: {successes} successes of {trials} trials"));
    }
    check_confidence(who, confidence)
}

fn check_confidence(who: &str, confidence: f64) -> Result<(), String> {
    if confidence > 0.0 && confidence < 1.0 {
        Ok(())
    } else {
        Err(format!("{who}: confidence {confidence} is not strictly between 0 and 1"))
    }
}

/// `P(Binomial(n, p) = k)`, in log space.
fn binom_pmf(n: usize, k: usize, p: f64) -> f64 {
    if k > n {
        return 0.0;
    }
    if p <= 0.0 || p >= 1.0 {
        let certain = if p <= 0.0 { 0 } else { n };
        return f64::from(u8::from(k == certain));
    }
    (ln_choose(n, k) + k as f64 * p.ln() + (n - k) as f64 * (1.0 - p).ln()).exp()
}

/// `P(Binomial(n, p) >= k)`; zero for `k > n`.
fn binom_tail(n: usize, k: usize, p: f64) -> f64 {
    (k..=n).map(|i| binom_pmf(n, i, p)).sum::<f64>().min(1.0)
}

/// `ln C(n, k)` as a sum of logarithms over the shorter side (no factorial overflows).
fn ln_choose(n: usize, k: usize) -> f64 {
    let k = k.min(n - k);
    (0..k).map(|i| ((n - i) as f64 / (i + 1) as f64).ln()).sum()
}

/// The standard normal quantile: bisection on the normal CDF, itself Simpson's rule over the density (error far
/// below 1e-12 for the quantiles a confidence level asks for).
fn normal_quantile(q: f64) -> f64 {
    let cdf = |z: f64| {
        const PANELS: usize = 2048;
        let h = z / PANELS as f64;
        let density = |t: f64| (-t * t / 2.0).exp();
        let inner: f64 = (1..PANELS).map(|i| density(i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 }).sum();
        0.5 + (density(0.0) + inner + density(z)) * h / 3.0 / (2.0 * std::f64::consts::PI).sqrt()
    };
    let (mut lo, mut hi) = (-12.0f64, 12.0f64);
    for _ in 0..100 {
        let mid = (lo + hi) / 2.0;
        if cdf(mid) < q {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo + hi) / 2.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sign_test_all_discordant_pairs_favor_candidate() {
        let candidate = [1.0, 1.0, 1.0, 1.0, 1.0];
        let baseline = [0.0, 0.0, 0.0, 0.0, 0.0];
        let r = sign_test(&candidate, &baseline);
        assert_eq!(r.n, 5);
        assert_eq!(r.k, 5);
        assert!((r.p_value - 0.5f64.powi(5)).abs() < 1e-9, "p={}", r.p_value);
    }

    #[test]
    fn sign_test_conditions_on_discordant_pairs_only() {
        // Two tied pairs carry no directional evidence and must not count
        // toward `n` - this is the "sums over ALL pairs" defect the hoist
        // fixes: with the old (buggy) shape, tied pairs would each
        // contribute as a "loss," diluting a real, significant win.
        let candidate = [1.0, 0.0, 1.0];
        let baseline = [1.0, 0.0, 0.0];
        let r = sign_test(&candidate, &baseline);
        assert_eq!(r.n, 1);
        assert_eq!(r.k, 1);
        assert!((r.p_value - 0.5).abs() < 1e-9);
    }

    #[test]
    fn sign_test_no_discordant_pairs_is_not_significant() {
        let candidate = [1.0, 0.0, 1.0];
        let baseline = [1.0, 0.0, 1.0];
        let r = sign_test(&candidate, &baseline);
        assert_eq!(r.n, 0);
        assert_eq!(r.k, 0);
        assert_eq!(r.p_value, 1.0);
    }

    #[test]
    fn sign_test_mixed_discordant_pairs_matches_hand_binomial_tail() {
        // 4 discordant pairs, 3 favor the candidate:
        // P(Binomial(4,0.5) >= 3) = (C(4,3) + C(4,4)) / 16 = 5/16.
        let candidate = [1.0, 1.0, 1.0, 0.0, 5.0];
        let baseline = [0.0, 0.0, 0.0, 1.0, 5.0];
        let r = sign_test(&candidate, &baseline);
        assert_eq!(r.n, 4);
        assert_eq!(r.k, 3);
        assert!((r.p_value - 5.0 / 16.0).abs() < 1e-9, "p={}", r.p_value);
    }

    fn close(got: f64, want: f64, tol: f64) -> bool {
        (got - want).abs() <= tol
    }

    #[test]
    fn the_binomial_tail_matches_hand_values_and_is_zero_past_n() {
        assert!(close(binom_tail(4, 3, 0.5), 5.0 / 16.0, 1e-12));
        assert!(close(binom_tail(20, 15, 0.5), 0.020_694_732_666_015_625, 1e-12));
        assert!(close(binom_tail(10, 0, 0.3), 1.0, 1e-12));
        assert_eq!(binom_tail(3, 5, 0.5), 0.0);
        assert!(binom_tail(5000, 2600, 0.5) > 0.0 && binom_tail(5000, 2600, 0.5) < 0.01, "large n neither overflows nor underflows");
    }

    /// Twenty discordant pairs need fifteen candidate wins at one-sided 0.05 (P(X >= 15) = 0.0207, P(X >= 14) =
    /// 0.0577); sixty tasks with 40 % discordance and a 75 % win share reject with probability 0.76.
    #[test]
    fn the_sign_test_critical_count_and_power_match_hand_values() {
        assert_eq!(sign_test_critical(20, 0.05), Some(15));
        assert_eq!(sign_test_critical(4, 0.05), None, "four pairs can never reach 0.05");
        assert_eq!(sign_test_critical(5, 0.05), Some(5));
        let power = sign_test_power(60, 0.4, 0.75, 0.05).unwrap();
        assert!(close(power, 0.76, 0.01), "power {power}");
        assert!(sign_test_power(60, 0.4, 0.5, 0.05).unwrap() <= 0.05, "no effect rejects at most at the level");
        assert!(sign_test_power(60, 1.5, 0.75, 0.05).is_err());
    }

    #[test]
    fn pass_at_k_is_the_unbiased_estimator() {
        assert!(close(pass_at_k(10, 3, 1).unwrap(), 0.3, 1e-12), "k = 1 is the pass rate");
        assert!(close(pass_at_k(10, 3, 10).unwrap(), 1.0, 1e-12), "k = n is whether any passed");
        assert!(close(pass_at_k(10, 0, 10).unwrap(), 0.0, 1e-12));
        assert!(close(pass_at_k(5, 2, 2).unwrap(), 1.0 - 3.0 / 10.0, 1e-12), "1 - C(3,2)/C(5,2)");
        assert!(close(pass_at_k(200, 1, 100).unwrap(), 0.5, 1e-12), "one pass in 200, half the 100-subsets hold it");
        for (n, c, k) in [(5, 6, 1), (5, 2, 0), (5, 2, 6)] {
            assert!(pass_at_k(n, c, k).is_err(), "n={n} c={c} k={k}");
        }
    }

    /// Reference values: Wilson 8/10 at 95 % is (0.4902, 0.9433); Clopper-Pearson 8/10 is (0.4439, 0.9748) and 0/10
    /// has upper bound 1 - 0.025^(1/10).
    #[test]
    fn the_intervals_match_reference_values() {
        let w = wilson_interval(8, 10, 0.95).unwrap();
        assert!(close(w.low, 0.4902, 1e-4) && close(w.high, 0.9433, 1e-4), "{w:?}");
        let e = exact_interval(8, 10, 0.95).unwrap();
        assert!(close(e.low, 0.4439, 1e-4) && close(e.high, 0.9748, 1e-4), "{e:?}");
        let zero = exact_interval(0, 10, 0.95).unwrap();
        assert!(zero.low == 0.0 && close(zero.high, 1.0 - 0.025f64.powf(0.1), 1e-9), "{zero:?}");
        assert!(close(normal_quantile(0.975), 1.959_963_984_540_054, 1e-9));
        assert!(wilson_interval(3, 2, 0.95).is_err() && exact_interval(1, 0, 0.95).is_err() && wilson_interval(1, 2, 1.0).is_err());
    }

    /// Four families of four tasks, 8 of 16 passed: residuals 1, -1, 2, -2 give a cluster-robust variance of
    /// 4/3 * 10 / 256, so the 95 % interval is 0.5 -/+ 1.96 * 0.2282. Correlated families widen it past Wilson's.
    #[test]
    fn the_clustered_interval_matches_a_hand_value_and_widens_for_correlated_families() {
        let c = clustered_interval(&[(3, 4), (1, 4), (4, 4), (0, 4)], 0.95).unwrap();
        let half = 1.959_963_984_540_054 * (4.0f64 / 3.0 * 10.0 / 256.0).sqrt();
        assert!(close(c.low, 0.5 - half, 1e-9) && close(c.high, 0.5 + half, 1e-9), "{c:?}");
        let w = wilson_interval(8, 16, 0.95).unwrap();
        assert!(c.high - c.low > w.high - w.low, "{c:?} vs {w:?}");
        assert!(clustered_interval(&[(3, 4)], 0.95).is_err(), "one family has no between-family spread");
        assert!(clustered_interval(&[(5, 4), (1, 4)], 0.95).is_err());
    }

    /// Coverage, computed exactly over every outcome at 91 true rates from 0.05 to 0.95: Wilson's mean coverage is
    /// within two points of nominal; the exact interval never covers less than nominal (it is conservative by
    /// construction, so its mean sits above).
    #[test]
    fn the_intervals_cover_at_their_nominal_level() {
        for n in [10usize, 30, 100] {
            let rates: Vec<f64> = (5..=95).map(|i| f64::from(i) / 100.0).collect();
            let coverage = |interval: &dyn Fn(usize) -> Interval, p: f64| -> f64 {
                (0..=n).filter(|&x| (interval(x).low..=interval(x).high).contains(&p)).map(|x| binom_tail(n, x, p) - binom_tail(n, x + 1, p)).sum()
            };
            let wilson: Vec<Interval> = (0..=n).map(|x| wilson_interval(x, n, 0.95).unwrap()).collect();
            let exact: Vec<Interval> = (0..=n).map(|x| exact_interval(x, n, 0.95).unwrap()).collect();
            let wilson_mean = rates.iter().map(|&p| coverage(&|x| wilson[x], p)).sum::<f64>() / rates.len() as f64;
            assert!(close(wilson_mean, 0.95, 0.02), "n={n}: Wilson mean coverage {wilson_mean}");
            let exact_min = rates.iter().map(|&p| coverage(&|x| exact[x], p)).fold(1.0, f64::min);
            assert!(exact_min >= 0.95 - 1e-9, "n={n}: exact coverage dips to {exact_min}");
        }
    }
}
