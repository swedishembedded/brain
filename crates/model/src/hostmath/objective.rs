// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pretraining objectives whose every term is differentiated exactly
// for its clients. If your team needs expertise in auxiliary losses, distillation and representation alignment for
// language-model pretraining then you can procure our services by sending an email to info@swedishembedded.com.

//! The per-position loss and gradient of every auxiliary pretraining objective term ([`crate::objectives`]), in f64.
//!
//! Each function takes one position's values (a row of logits, a hidden state) and returns the term's loss at that
//! position and its gradient with respect to every input that is not a constant of the term (teacher values are
//! constants). The callers average over the term's valid positions; nothing here knows about batches, layers or
//! models. Notation: `z` a row of student logits, `softmax(z)_j = exp(z_j - lse(z))`.

/// `(lse(z), softmax(z))`, stable for any finite row.
pub fn softmax(z: &[f64]) -> (f64, Vec<f64>) {
    let max = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = z.iter().map(|&v| (v - max).exp()).sum();
    let lse = max + sum.ln();
    (lse, z.iter().map(|&v| (v - lse).exp()).collect())
}

/// The cross-entropy of label `y`: `lse(z) - z_y`, gradient `softmax(z) - e_y`.
pub fn label_ce(z: &[f64], y: usize) -> (f64, Vec<f64>) {
    let (lse, mut g) = softmax(z);
    g[y] -= 1.0;
    (lse - z[y], g)
}

/// The z-loss `lse(z)^2` (the log-partition pushed toward 0), gradient `2 lse(z) softmax(z)`.
pub fn z_loss(z: &[f64]) -> (f64, Vec<f64>) {
    let (lse, p) = softmax(z);
    (lse * lse, p.into_iter().map(|pj| 2.0 * lse * pj).collect())
}

/// The cross-entropy of the uniform target less that of label `y`: `mean_j(-log p_j) - (-log p_y)`. Weighted by
/// `epsilon` and added to the label cross-entropy it gives the `epsilon`-smoothed cross-entropy
/// `(1 - epsilon) CE + epsilon U`. Gradient `(softmax(z) - 1/V) - (softmax(z) - e_y) = e_y - 1/V`.
pub fn label_smoothing(z: &[f64], y: usize) -> (f64, Vec<f64>) {
    let v = z.len() as f64;
    let (lse, _) = softmax(z);
    let uniform = lse - z.iter().sum::<f64>() / v;
    let label = lse - z[y];
    let mut g = vec![-1.0 / v; z.len()];
    g[y] += 1.0;
    (uniform - label, g)
}

/// How top-K distillation treats the teacher's probability outside its K largest tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TailMass {
    /// The tail is one more category: `KL([p_1..p_K, r] || [q_1..q_K, q_tail])`, `r = 1 - sum p_k`,
    /// `q_tail = 1 - sum q_k`, so the student keeps the teacher's total tail mass without matching its shape.
    Bucket,
    /// Both distributions renormalized over the teacher's K tokens: the tail is dropped and the student is matched
    /// only in its relative odds among them.
    Renormalize,
}

/// Full-distribution distillation at temperature `tau`: `tau^2 KL(softmax(t / tau) || softmax(z / tau))`, gradient
/// with respect to `z` `tau (softmax(z / tau) - softmax(t / tau))` (the `tau^2` keeps the gradient scale of the hard
/// loss, Hinton et al.).
pub fn kl_full(z: &[f64], teacher: &[f64], tau: f64) -> (f64, Vec<f64>) {
    let scaled = |r: &[f64]| r.iter().map(|&v| v / tau).collect::<Vec<_>>();
    let (lse_q, q) = softmax(&scaled(z));
    let (lse_p, p) = softmax(&scaled(teacher));
    let kl: f64 = (0..z.len()).filter(|&j| p[j] > 0.0).map(|j| p[j] * ((teacher[j] / tau - lse_p) - (z[j] / tau - lse_q))).sum();
    (tau * tau * kl, (0..z.len()).map(|j| tau * (q[j] - p[j])).collect())
}

/// The logits of an ensemble of teachers at temperature `tau`: `tau log(mean_m softmax(z_m / tau))`, whose
/// `softmax(. / tau)` is exactly the mean of the members' distributions, so every distillation form reads an ensemble
/// as one teacher. Computed per token as a log-sum-exp over the members (no member's zero probability makes it
/// infinite while another member's is not).
pub fn ensemble_logits(members: &[&[f64]], tau: f64) -> Vec<f64> {
    let v = members.first().map_or(0, |m| m.len());
    let logp: Vec<Vec<f64>> = members
        .iter()
        .map(|z| {
            let scaled: Vec<f64> = z.iter().map(|&x| x / tau).collect();
            let (lse, _) = softmax(&scaled);
            scaled.iter().map(|&s| s - lse).collect()
        })
        .collect();
    let ln_m = (members.len() as f64).ln();
    (0..v)
        .map(|j| {
            let top = logp.iter().map(|l| l[j]).fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = logp.iter().map(|l| (l[j] - top).exp()).sum();
            tau * (top + sum.ln() - ln_m)
        })
        .collect()
}

/// The teacher's `k` most probable tokens of a row of its logits, most probable first (ties to the lower id).
pub fn top_k(teacher: &[f64], k: usize) -> Vec<usize> {
    let mut ids: Vec<usize> = (0..teacher.len()).collect();
    ids.sort_by(|&a, &b| teacher[b].total_cmp(&teacher[a]).then(a.cmp(&b)));
    ids.truncate(k);
    ids
}

/// Top-K distillation at temperature `tau` over the teacher's `ids` ([`top_k`]), its tail treated as `tail` says,
/// times `tau^2`; gradient with respect to `z`.
///
/// Bucket: with `g = dL/dq` (`-p_k / q_k` on the K tokens, `-r / q_tail` on every other) and `sum_j q_j g_j = -1`,
/// `dL/dz_j = q_j (g_j + 1) / tau`: `(q_k - p_k) / tau` on the K tokens, `q_j (1 - r / q_tail) / tau` elsewhere.
/// Renormalize: the softmax gradient over the support, `(q^_k - p^_k) / tau`, zero elsewhere.
pub fn kl_top_k(z: &[f64], teacher: &[f64], ids: &[usize], tau: f64, tail: TailMass) -> (f64, Vec<f64>) {
    let scaled = |r: &[f64]| r.iter().map(|&v| v / tau).collect::<Vec<_>>();
    let (_, q) = softmax(&scaled(z));
    let (_, p) = softmax(&scaled(teacher));
    let mut g = vec![0.0; z.len()];
    let p_in: f64 = ids.iter().map(|&j| p[j]).sum();
    let q_in: f64 = ids.iter().map(|&j| q[j]).sum();
    let mut kl = 0.0;
    match tail {
        TailMass::Bucket => {
            for &j in ids {
                if p[j] > 0.0 {
                    kl += p[j] * (p[j] / q[j]).ln();
                }
            }
            let (r, q_tail) = ((1.0 - p_in).max(0.0), (1.0 - q_in).max(f64::MIN_POSITIVE));
            if r > 0.0 {
                kl += r * (r / q_tail).ln();
            }
            let off = 1.0 - r / q_tail;
            g.iter_mut().enumerate().for_each(|(j, gj)| *gj = q[j] * off / tau);
            for &j in ids {
                g[j] = (q[j] - p[j]) / tau;
            }
        }
        TailMass::Renormalize => {
            for &j in ids {
                let (ph, qh) = (p[j] / p_in, q[j] / q_in);
                if ph > 0.0 {
                    kl += ph * (ph / qh).ln();
                }
                g[j] = (qh - ph) / tau;
            }
        }
    }
    (tau * tau * kl, g.into_iter().map(|v| v * tau * tau).collect())
}

/// `x / rms(x)` with `rms(x) = sqrt(mean(x^2) + eps)` (an RMS norm without a gain), and the map of its gradient:
/// returns `(y, inv)` where `inv = 1 / rms(x)`.
pub fn rms_normalize(x: &[f64], eps: f64) -> (Vec<f64>, f64) {
    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + eps).sqrt();
    (x.iter().map(|v| v * inv).collect(), inv)
}

/// The gradient with respect to `x` of `y = x / rms(x)` given `dy`: `inv (dy - y mean(dy * y))`.
pub fn rms_normalize_backward(y: &[f64], inv: f64, dy: &[f64]) -> Vec<f64> {
    let dot = y.iter().zip(dy).map(|(a, b)| a * b).sum::<f64>() / y.len() as f64;
    y.iter().zip(dy).map(|(yi, di)| inv * (di - yi * dot)).collect()
}

/// How a student hidden state is compared with a teacher's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlignLoss {
    /// `||a - t||^2 / dim`.
    Mse,
    /// `1 - cos(a, t)`.
    Cosine,
}

/// The alignment loss of a projected student state `a` against teacher state `t`, and its gradient with respect to
/// `a` (`t` is a constant).
pub fn align(a: &[f64], t: &[f64], loss: AlignLoss) -> (f64, Vec<f64>) {
    match loss {
        AlignLoss::Mse => {
            let n = a.len() as f64;
            let l = a.iter().zip(t).map(|(x, y)| (x - y) * (x - y)).sum::<f64>() / n;
            (l, a.iter().zip(t).map(|(x, y)| 2.0 * (x - y) / n).collect())
        }
        AlignLoss::Cosine => {
            let na = a.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
            let nt = t.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
            let dot: f64 = a.iter().zip(t).map(|(x, y)| x * y).sum();
            let c = dot / (na * nt);
            // d cos / d a = t / (|a||t|) - cos a / |a|^2
            (1.0 - c, a.iter().zip(t).map(|(x, y)| -(y / (na * nt) - c * x / (na * na))).collect())
        }
    }
}

/// `y = P x` (`p: [rows, cols]` row-major, `x: [cols]`).
pub fn matvec(p: &[f64], x: &[f64], rows: usize) -> Vec<f64> {
    let cols = x.len();
    (0..rows).map(|r| (0..cols).map(|c| p[r * cols + c] * x[c]).sum()).collect()
}

/// `x^T P` (`p: [rows, cols]`, `y: [rows]`), the gradient of `P x` with respect to `x` given `dy = y`.
pub fn matvec_t(p: &[f64], y: &[f64], cols: usize) -> Vec<f64> {
    let mut out = vec![0.0; cols];
    for (r, yr) in y.iter().enumerate() {
        for c in 0..cols {
            out[c] += p[r * cols + c] * yr;
        }
    }
    out
}

/// `dP += dy x^T`.
pub fn outer_add(dp: &mut [f64], dy: &[f64], x: &[f64]) {
    let cols = x.len();
    for (r, d) in dy.iter().enumerate() {
        for c in 0..cols {
            dp[r * cols + c] += d * x[c];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Central differences of `f` at `x` against `grad`, relative to the gradient's scale.
    fn fd(f: &dyn Fn(&[f64]) -> f64, x: &[f64], grad: &[f64]) {
        let h = 1e-6;
        let scale = grad.iter().fold(1e-3f64, |m, g| m.max(g.abs()));
        for i in 0..x.len() {
            let (mut a, mut b) = (x.to_vec(), x.to_vec());
            a[i] += h;
            b[i] -= h;
            let numeric = (f(&a) - f(&b)) / (2.0 * h);
            assert!((numeric - grad[i]).abs() <= 1e-6 * scale, "component {i}: numeric {numeric} vs analytic {}", grad[i]);
        }
    }

    const Z: [f64; 6] = [0.3, -1.2, 2.0, 0.7, -0.4, 1.1];
    const T: [f64; 6] = [1.0, 0.2, -0.5, 2.2, 0.0, -1.3];

    #[test]
    fn every_term_gradient_is_its_loss_differentiated() {
        fd(&|z| label_ce(z, 3).0, &Z, &label_ce(&Z, 3).1);
        fd(&|z| z_loss(z).0, &Z, &z_loss(&Z).1);
        fd(&|z| label_smoothing(z, 1).0, &Z, &label_smoothing(&Z, 1).1);
        fd(&|z| kl_full(z, &T, 1.7).0, &Z, &kl_full(&Z, &T, 1.7).1);
        let ids = top_k(&T, 3);
        assert_eq!(ids, vec![3, 0, 1]);
        for tail in [TailMass::Bucket, TailMass::Renormalize] {
            fd(&|z| kl_top_k(z, &T, &ids, 1.3, tail).0, &Z, &kl_top_k(&Z, &T, &ids, 1.3, tail).1);
        }
        for loss in [AlignLoss::Mse, AlignLoss::Cosine] {
            fd(&|a| align(a, &T, loss).0, &Z, &align(&Z, &T, loss).1);
        }
        let (y, inv) = rms_normalize(&Z, 1e-6);
        let dy = T.to_vec();
        fd(&|x| rms_normalize(x, 1e-6).0.iter().zip(&dy).map(|(a, b)| a * b).sum(), &Z, &rms_normalize_backward(&y, inv, &dy));
    }

    #[test]
    fn an_ensemble_is_one_teacher_whose_distribution_is_the_members_mean() {
        let a = [1.0, -0.5, 2.0, 0.0];
        let b = [-1.0, 3.0, 0.5, 0.25];
        for tau in [0.5, 1.0, 2.0] {
            let ens = ensemble_logits(&[&a, &b], tau);
            let (_, p) = softmax(&ens.iter().map(|x| x / tau).collect::<Vec<_>>());
            let (_, pa) = softmax(&a.iter().map(|x| x / tau).collect::<Vec<_>>());
            let (_, pb) = softmax(&b.iter().map(|x| x / tau).collect::<Vec<_>>());
            for j in 0..4 {
                assert!((p[j] - 0.5 * (pa[j] + pb[j])).abs() < 1e-12, "tau {tau}, token {j}");
            }
        }
        let one = ensemble_logits(&[&a, &a], 1.0);
        let (_, p1) = softmax(&one);
        let (_, pa) = softmax(&a);
        assert!(p1.iter().zip(&pa).all(|(x, y)| (x - y).abs() < 1e-12), "an ensemble of one teacher twice is that teacher");
    }

    #[test]
    fn divergences_vanish_at_the_teacher_and_the_tail_treatments_differ_only_by_the_tail() {
        assert!(kl_full(&T, &T, 2.0).0.abs() < 1e-12);
        let ids = top_k(&T, 2);
        for tail in [TailMass::Bucket, TailMass::Renormalize] {
            assert!(kl_top_k(&T, &T, &ids, 1.0, tail).0.abs() < 1e-12, "{tail:?}");
        }
        // A student that matches the teacher on its top-2 odds but not on the tail mass: renormalized sees nothing,
        // the bucket sees the tail.
        let mut z = T;
        z.iter_mut().enumerate().filter(|(j, _)| !ids.contains(j)).for_each(|(_, v)| *v -= 3.0);
        assert!(kl_top_k(&z, &T, &ids, 1.0, TailMass::Renormalize).0.abs() < 1e-12);
        assert!(kl_top_k(&z, &T, &ids, 1.0, TailMass::Bucket).0 > 1e-3);
        // Smoothing: (1 - e) CE + e U equals CE + e * label_smoothing.
        let (ce, u) = (label_ce(&Z, 2).0, softmax(&Z).0 - Z.iter().sum::<f64>() / 6.0);
        assert!(((1.0 - 0.1) * ce + 0.1 * u - (ce + 0.1 * label_smoothing(&Z, 2).0)).abs() < 1e-12);
    }
}
