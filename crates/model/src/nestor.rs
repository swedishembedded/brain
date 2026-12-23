// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for attention that spends compute
// only where a sequence needs it for its clients. If your team needs expertise
// in sparse and conditional attention with exact backward passes then you can
// procure our services by sending an email to info@swedishembedded.com.

//! Nested conditional attention (Nestor): each query attends only to the substructures of the sequence it routes
//! to, chosen at two nested levels. The keys are cut into fine blocks of `fine` tokens and the fine blocks into
//! coarse groups of `coarse` blocks. For query `i`:
//!
//! 1. its own coarse group is always kept; of the earlier groups it keeps the `keep_coarse` whose summary (the mean
//!    key of the group) scores highest against it;
//! 2. inside its own group every fine block up to its own is kept; inside each other kept group it keeps the
//!    `keep_fine` fine blocks whose mean key scores highest;
//! 3. it attends causally, softmax at scale `1/sqrt(d)`, over the tokens of the kept blocks.
//!
//! The routing is a hard choice with no gradient (the gradient flows through the attention over what was chosen,
//! as in block-sparse attention); [`backward`] differentiates exactly that, touching only the kept tokens.
//! [`dense_reference`] computes the same function as dense causal attention under the selection's mask, which is
//! what the sparse path is held to, and [`Cost`] counts the dot products the sparse path executed (routing scores and
//! attention scores) beside the dense causal count. Ties in a routing score go to the earlier block. The math is
//! generic over [`Fp`] and row-major `[n, d]` for one head.

use crate::hostmath::scalar::Fp;

/// The geometry of one head's nested routing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// Tokens.
    pub n: usize,
    /// Head width.
    pub d: usize,
    /// Tokens per fine block.
    pub fine: usize,
    /// Fine blocks per coarse group.
    pub coarse: usize,
    /// Earlier coarse groups a query keeps.
    pub keep_coarse: usize,
    /// Fine blocks a query keeps inside each other kept group.
    pub keep_fine: usize,
}

impl Shape {
    fn validate(&self) -> Result<(), String> {
        if self.n == 0 || self.d == 0 || self.fine == 0 || self.coarse == 0 {
            return Err(format!("nestor: n {}, d {}, fine {} and coarse {} must be positive", self.n, self.d, self.fine, self.coarse));
        }
        Ok(())
    }

    fn group_tokens(&self) -> usize {
        self.fine * self.coarse
    }
}

/// The tokens each query attends to, ascending.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Selection {
    pub keys: Vec<Vec<usize>>,
}

/// Dot products executed by the sparse path and by dense causal attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cost {
    /// Query-summary scores the routing computed.
    pub routing: u64,
    /// Query-key scores the attention computed (each also a weighted value read).
    pub attention: u64,
    /// Query-key scores dense causal attention computes: `n (n + 1) / 2`.
    pub dense: u64,
}

impl Cost {
    /// Executed over dense: what the routing saved, routing included.
    pub fn fraction(&self) -> f64 {
        (self.routing + self.attention) as f64 / self.dense as f64
    }
}

fn dot<T: Fp>(a: &[T], b: &[T]) -> T {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

/// The mean key of tokens `range`.
fn mean_key<T: Fp>(k: &[T], d: usize, range: std::ops::Range<usize>) -> Vec<T> {
    let len = T::from_f64(range.len() as f64);
    let mut m = vec![T::ZERO; d];
    for t in range {
        for c in 0..d {
            m[c] += k[t * d + c];
        }
    }
    m.into_iter().map(|x| x / len).collect()
}

/// The `keep` candidates scoring highest (ties to the earlier), ascending.
fn top<T: Fp>(scores: &[(usize, T)], keep: usize) -> Vec<usize> {
    let mut order: Vec<&(usize, T)> = scores.iter().collect();
    order.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
    let mut kept: Vec<usize> = order.into_iter().take(keep).map(|s| s.0).collect();
    kept.sort_unstable();
    kept
}

/// Route every query ([`Selection`]) and count the routing scores computed.
pub fn route<T: Fp>(q: &[T], k: &[T], s: Shape) -> Result<(Selection, u64), String> {
    s.validate()?;
    if q.len() != s.n * s.d || k.len() != s.n * s.d {
        return Err(format!("nestor: q {} and k {} values for {} tokens of {}", q.len(), k.len(), s.n, s.d));
    }
    let (d, gt) = (s.d, s.group_tokens());
    let groups = s.n.div_ceil(gt);
    let group_keys: Vec<Vec<T>> = (0..groups).map(|g| mean_key(k, d, g * gt..((g + 1) * gt).min(s.n))).collect();
    let blocks = s.n.div_ceil(s.fine);
    let block_keys: Vec<Vec<T>> = (0..blocks).map(|b| mean_key(k, d, b * s.fine..((b + 1) * s.fine).min(s.n))).collect();
    let mut routing = 0u64;
    let mut keys = Vec::with_capacity(s.n);
    for i in 0..s.n {
        let qi = &q[i * d..(i + 1) * d];
        let own_group = i / gt;
        let scores: Vec<(usize, T)> = (0..own_group).map(|g| (g, dot(qi, &group_keys[g]))).collect();
        routing += scores.len() as u64;
        let mut kept_blocks: Vec<usize> = Vec::new();
        for g in top(&scores, s.keep_coarse) {
            let in_group: Vec<(usize, T)> = (g * s.coarse..((g + 1) * s.coarse).min(blocks)).map(|b| (b, dot(qi, &block_keys[b]))).collect();
            routing += in_group.len() as u64;
            kept_blocks.extend(top(&in_group, s.keep_fine));
        }
        kept_blocks.extend(own_group * s.coarse..=i / s.fine);
        keys.push(kept_blocks.iter().flat_map(|&b| b * s.fine..((b + 1) * s.fine).min(i + 1)).collect());
    }
    Ok((Selection { keys }, routing))
}

/// Attention of every query over its selected keys: the outputs `[n, d]`, the selection and the cost.
pub fn forward<T: Fp>(q: &[T], k: &[T], v: &[T], s: Shape) -> Result<(Vec<T>, Selection, Cost), String> {
    let (sel, routing) = route(q, k, s)?;
    if v.len() != s.n * s.d {
        return Err(format!("nestor: v holds {} values for {} tokens of {}", v.len(), s.n, s.d));
    }
    let out = attend(q, k, v, s, &sel);
    let attention = sel.keys.iter().map(|ks| ks.len() as u64).sum();
    Ok((out, sel, Cost { routing, attention, dense: (s.n * (s.n + 1) / 2) as u64 }))
}

/// The softmax weights of query `i` over its keys.
fn weights<T: Fp>(q: &[T], k: &[T], d: usize, i: usize, keys: &[usize]) -> Vec<T> {
    let scale = T::ONE / T::from_f64(d as f64).sqrt();
    let qi = &q[i * d..(i + 1) * d];
    let logits: Vec<T> = keys.iter().map(|&j| dot(qi, &k[j * d..(j + 1) * d]) * scale).collect();
    let max = logits.iter().copied().fold(logits[0], |m, x| if x > m { x } else { m });
    let e: Vec<T> = logits.iter().map(|&x| (x - max).exp()).collect();
    let z: T = e.iter().copied().sum();
    e.into_iter().map(|x| x / z).collect()
}

fn attend<T: Fp>(q: &[T], k: &[T], v: &[T], s: Shape, sel: &Selection) -> Vec<T> {
    let d = s.d;
    let mut out = vec![T::ZERO; s.n * d];
    for (i, keys) in sel.keys.iter().enumerate() {
        for (&j, &p) in keys.iter().zip(&weights(q, k, d, i, keys)) {
            for c in 0..d {
                out[i * d + c] += p * v[j * d + c];
            }
        }
    }
    out
}

/// `(dq, dk, dv)`, each `[n, d]`.
pub type QkvGrads<T> = (Vec<T>, Vec<T>, Vec<T>);

/// Gradients `(dq, dk, dv)` of [`forward`]'s output under `dout` with the selection held: only selected keys are read.
pub fn backward<T: Fp>(q: &[T], k: &[T], v: &[T], dout: &[T], s: Shape, sel: &Selection) -> Result<QkvGrads<T>, String> {
    let d = s.d;
    if dout.len() != s.n * d || sel.keys.len() != s.n {
        return Err(format!("nestor: dout {} values and {} selections for {} tokens of {d}", dout.len(), sel.keys.len(), s.n));
    }
    let scale = T::ONE / T::from_f64(d as f64).sqrt();
    let (mut dq, mut dk, mut dv) = (vec![T::ZERO; s.n * d], vec![T::ZERO; s.n * d], vec![T::ZERO; s.n * d]);
    for (i, keys) in sel.keys.iter().enumerate() {
        let p = weights(q, k, d, i, keys);
        let go = &dout[i * d..(i + 1) * d];
        // dp_j = <go, v_j>; dlogit_j = p_j (dp_j - sum_l p_l dp_l).
        let dp: Vec<T> = keys.iter().map(|&j| dot(go, &v[j * d..(j + 1) * d])).collect();
        let mean: T = p.iter().zip(&dp).map(|(&a, &b)| a * b).sum();
        for (n, &j) in keys.iter().enumerate() {
            let dl = p[n] * (dp[n] - mean) * scale;
            for c in 0..d {
                dv[j * d + c] += p[n] * go[c];
                dq[i * d + c] += dl * k[j * d + c];
                dk[j * d + c] += dl * q[i * d + c];
            }
        }
    }
    Ok((dq, dk, dv))
}

/// Dense causal attention over all `n` keys with every key outside `sel` masked out: the function [`forward`] must
/// compute, by the dense path (every causal score computed, the masked ones dropped before the softmax).
pub fn dense_reference<T: Fp>(q: &[T], k: &[T], v: &[T], s: Shape, sel: &Selection) -> Vec<T> {
    let d = s.d;
    let scale = T::ONE / T::from_f64(d as f64).sqrt();
    let mut out = vec![T::ZERO; s.n * d];
    for i in 0..s.n {
        let qi = &q[i * d..(i + 1) * d];
        let logits: Vec<Option<T>> = (0..=i).map(|j| sel.keys[i].binary_search(&j).ok().map(|_| dot(qi, &k[j * d..(j + 1) * d]) * scale)).collect();
        let max = logits.iter().flatten().copied().fold(None, |m: Option<T>, x| Some(m.map_or(x, |m| if x > m { x } else { m }))).expect("a query sees its own key");
        let z: T = logits.iter().flatten().map(|&x| (x - max).exp()).sum();
        for (j, l) in logits.iter().enumerate() {
            if let Some(l) = l {
                let p = (*l - max).exp() / z;
                for c in 0..d {
                    out[i * d + c] += p * v[j * d + c];
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use data::rng::Lcg;

    const S: Shape = Shape { n: 48, d: 4, fine: 4, coarse: 3, keep_coarse: 1, keep_fine: 1 };

    fn fill(n: usize, seed: u64) -> Vec<f64> {
        Lcg::new(seed).vec(n).into_iter().map(f64::from).collect()
    }

    /// Every query keeps its own coarse group up to itself and, of each earlier kept group, `keep_fine` blocks; the
    /// sparse path computes the dense masked reference and executes fewer dot products than dense causal attention;
    /// keeping everything is dense causal attention.
    #[test]
    fn the_sparse_path_is_the_dense_masked_reference_at_a_fraction_of_the_cost() {
        let (q, k, v) = (fill(S.n * S.d, 1), fill(S.n * S.d, 2), fill(S.n * S.d, 3));
        let (out, sel, cost) = forward(&q, &k, &v, S).unwrap();
        for (i, keys) in sel.keys.iter().enumerate() {
            let own: Vec<usize> = (i / 12 * 12..=i).collect();
            assert!(own.iter().all(|t| keys.contains(t)), "query {i} keeps its own group");
            assert_eq!(keys.len(), own.len() + if i >= 12 { 4 } else { 0 }, "query {i}: one fine block of one earlier group");
            assert!(keys.windows(2).all(|w| w[0] < w[1]) && keys.iter().all(|&j| j <= i));
        }
        let reference = dense_reference(&q, &k, &v, S, &sel);
        assert!(out.iter().zip(&reference).all(|(a, b)| (a - b).abs() < 1e-12));
        assert_eq!(cost.dense, 48 * 49 / 2);
        assert!(cost.fraction() < 0.6, "{cost:?}");

        let all = Shape { keep_coarse: 99, keep_fine: 99, ..S };
        let (full, sel_all, _) = forward(&q, &k, &v, all).unwrap();
        assert!(sel_all.keys.iter().enumerate().all(|(i, ks)| *ks == (0..=i).collect::<Vec<_>>()));
        let dense = dense_reference(&q, &k, &v, all, &sel_all);
        assert!(full.iter().zip(&dense).all(|(a, b)| (a - b).abs() < 1e-12));
    }

    /// The sparse backward against f64 central differences of `<c, forward>` with the routing held (the test checks
    /// every perturbation keeps the selection), every entry of q, k and v.
    #[test]
    fn the_sparse_backward_matches_finite_differences() {
        let s = Shape { n: 16, d: 3, fine: 2, coarse: 2, keep_coarse: 1, keep_fine: 1 };
        let (q, k, v, c) = (fill(s.n * s.d, 4), fill(s.n * s.d, 5), fill(s.n * s.d, 6), fill(s.n * s.d, 7));
        let (_, sel, _) = forward(&q, &k, &v, s).unwrap();
        let (dq, dk, dv) = backward(&q, &k, &v, &c, s, &sel).unwrap();
        let h = 1e-6;
        let loss = |q: &[f64], k: &[f64], v: &[f64]| {
            let (o, s2, _) = forward(q, k, v, s).unwrap();
            assert_eq!(s2, sel, "a perturbation of {h} moved the routing");
            o.iter().zip(&c).map(|(a, b)| a * b).sum::<f64>()
        };
        for (which, analytic) in [(0, &dq), (1, &dk), (2, &dv)] {
            for i in 0..analytic.len() {
                let mut x = [q.clone(), k.clone(), v.clone()];
                x[which][i] += h;
                let up = loss(&x[0], &x[1], &x[2]);
                x[which][i] -= 2.0 * h;
                let fd = (up - loss(&x[0], &x[1], &x[2])) / (2.0 * h);
                assert!((analytic[i] - fd).abs() <= 1e-7 * (1.0 + fd.abs()), "d{}[{i}]: {} vs {fd}", ["q", "k", "v"][which], analytic[i]);
            }
        }
    }

    #[test]
    fn bad_shapes_are_refused() {
        assert!(forward(&[0.0f64; 4], &[0.0; 4], &[0.0; 4], Shape { fine: 0, ..S }).unwrap_err().contains("positive"));
        assert!(forward(&[0.0f64; 4], &[0.0; 4], &[0.0; 4], S).unwrap_err().contains("values"));
    }
}
