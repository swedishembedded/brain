// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! QSA properties that hold for any input: dense causal attention below the budget, no future token reaches a
//! query (its own open group included), and a cached decode equals the prefill of the same tokens.

use data::rng::Lcg;

use super::{attend, QsaCache, QsaNorms, QsaRows, QsaShape, QsaStep};
use crate::lsa::attend::{dense_selection, sparse_attention, sparse_attention_backward, AttentionShape};

fn shape(ratio: usize, budget: usize) -> QsaShape {
    QsaShape { heads: 4, kv_heads: 2, head_dim: 8, rope_half: 2, index_heads: 3, index_head_dim: 8, ratio, budget, eps: 1e-6 }
}

/// Random projected inputs of `t` tokens and their norm gains.
#[derive(Clone)]
struct Inputs {
    q_full: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    index_qk: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    gains: [Vec<f32>; 4],
}

impl Inputs {
    fn new(rng: &mut Lcg, sh: &QsaShape, t: usize) -> Inputs {
        let mut fill = |n: usize, a: f32| (0..n).map(|_| rng.scaled(a)).collect::<Vec<f32>>();
        let (q_full, k, v, index_qk) = (fill(t * sh.q_full_dim(), 1.0), fill(t * sh.kv_dim(), 1.0), fill(t * sh.kv_dim(), 1.0), fill(t * sh.index_qk_dim(), 1.0));
        let gains = [fill(sh.head_dim, 0.1), fill(sh.head_dim, 0.1), fill(sh.index_head_dim, 0.1), fill(sh.index_head_dim, 0.1)];
        let table = crate::rope_table::half_split_table(2 * sh.rope_half, 10_000.0, t);
        Inputs { q_full, k, v, index_qk, cos: table.cos, sin: table.sin, gains }
    }

    fn norms(&self) -> QsaNorms<'_> {
        QsaNorms { q_norm: &self.gains[0], k_norm: &self.gains[1], index_q_norm: &self.gains[2], index_k_norm: &self.gains[3] }
    }

    /// Tokens `from..to` through `cache`.
    fn run(&self, sh: &QsaShape, cache: &mut QsaCache, from: usize, to: usize) -> QsaStep {
        let rows = QsaRows {
            q_full: &self.q_full[from * sh.q_full_dim()..to * sh.q_full_dim()],
            k: &self.k[from * sh.kv_dim()..to * sh.kv_dim()],
            v: &self.v[from * sh.kv_dim()..to * sh.kv_dim()],
            index_qk: &self.index_qk[from * sh.index_qk_dim()..to * sh.index_qk_dim()],
            cos: &self.cos[from * sh.rope_half..to * sh.rope_half],
            sin: &self.sin[from * sh.rope_half..to * sh.rope_half],
        };
        cache.extend(sh, &self.norms(), &rows, to - from).unwrap()
    }

    /// Every input of token `t` replaced by fresh values.
    fn perturb(&mut self, rng: &mut Lcg, sh: &QsaShape, t: usize) {
        for (buf, w) in [(&mut self.q_full, sh.q_full_dim()), (&mut self.k, sh.kv_dim()), (&mut self.v, sh.kv_dim()), (&mut self.index_qk, sh.index_qk_dim())] {
            buf[t * w..(t + 1) * w].iter_mut().for_each(|x| *x = rng.scaled(2.0));
        }
    }
}

fn row<'a>(step: &'a QsaStep, sh: &QsaShape, r: usize) -> (Vec<i32>, &'a [f32]) {
    let w = sh.out_dim();
    (step.selection.row(r).to_vec(), &step.gated[r * w..(r + 1) * w])
}

#[test]
fn below_the_budget_qsa_is_dense_causal_attention() {
    for (ratio, budget) in [(2, 8), (4, 12)] {
        let sh = shape(ratio, budget);
        let t = budget + ratio - 1;
        let mut rng = Lcg::random();
        let x = Inputs::new(&mut rng, &sh, t);
        let step = x.run(&sh, &mut QsaCache::new(), 0, t);
        let positions: Vec<u32> = (0..t as u32).collect();
        let dense = dense_selection(&positions);
        for r in 0..t {
            assert_eq!(step.selection.row(r), dense.row(r), "ratio {ratio}: row {r} reads every causal token in order");
        }
        let mut cache = QsaCache::new();
        x.run(&sh, &mut cache, 0, t);
        // The rotated queries are not exposed; recover the dense output from the same cache and selection.
        let q = rotated_queries(&x, &sh, t);
        let shape = AttentionShape { n_heads: sh.heads, n_kv_heads: sh.kv_heads, head_dim: sh.head_dim };
        let attn = sparse_attention(&q, cache.keys(), cache.values(), shape, 1.0 / (sh.head_dim as f32).sqrt(), &dense).unwrap();
        assert_eq!(step.attn, attn, "ratio {ratio}: the attention is dense causal attention bit for bit");
    }
}

/// The attention queries `extend` builds, recomputed from their definition.
fn rotated_queries(x: &Inputs, sh: &QsaShape, t: usize) -> Vec<f32> {
    let hd = sh.head_dim;
    let query: Vec<f32> = x.q_full.chunks_exact(2 * hd).flat_map(|h| &h[..hd]).copied().collect();
    let gain: Vec<f32> = x.gains[0].iter().map(|w| 1.0 + w).collect();
    let mut q = crate::hostmath::rmsnorm_rows(&query, &gain, t * sh.heads, hd, sh.eps);
    crate::hostmath::rope2d_partial_rows(&mut q, t, sh.heads, hd, sh.rope_half, &x.cos, &x.sin);
    q
}

#[test]
fn past_the_budget_each_query_reads_its_budget_and_its_open_group_only() {
    for (ratio, budget) in [(2, 8), (4, 12)] {
        let sh = shape(ratio, budget);
        let t = 6 * budget + ratio + 1;
        let x = Inputs::new(&mut Lcg::random(), &sh, t);
        let step = x.run(&sh, &mut QsaCache::new(), 0, t);
        let mut self_excluded = 0;
        for pos in 0..t {
            let ids = step.selection.row(pos);
            let complete = (pos + 1) / ratio;
            let groups = complete.min(budget / ratio);
            assert_eq!(ids.len(), groups * ratio + (pos + 1) % ratio, "ratio {ratio}: row {pos} width");
            assert!(ids.iter().all(|&p| p >= 0 && p as usize <= pos), "ratio {ratio}: row {pos} reads past itself: {ids:?}");
            let open: Vec<i32> = ((complete * ratio) as i32..=pos as i32).collect();
            assert!(ids.ends_with(&open), "ratio {ratio}: row {pos} keeps its open group {open:?}: {ids:?}");
            for g in ids[..groups * ratio].chunks_exact(ratio) {
                assert!((g[0] as usize).is_multiple_of(ratio) && g.windows(2).all(|w| w[1] == w[0] + 1), "ratio {ratio}: row {pos} reads whole groups: {ids:?}");
            }
            self_excluded += usize::from(!ids.contains(&(pos as i32)));
        }
        assert!(self_excluded > 0, "ratio {ratio}: some complete query group is outside its own selection (no local window)");
    }
}

#[test]
fn no_future_token_reaches_a_query_even_inside_its_open_group() {
    for (ratio, budget) in [(2, 8), (4, 12)] {
        let sh = shape(ratio, budget);
        let t = 5 * budget;
        let mut rng = Lcg::random();
        let original = Inputs::new(&mut rng, &sh, t);
        let base = original.run(&sh, &mut QsaCache::new(), 0, t);
        // A cut right after a group start leaves the later tokens of that same group in the future.
        for cut in [budget + 1, 2 * budget + ratio - 1, 3 * budget] {
            let mut x = original.clone();
            for f in cut + 1..t {
                x.perturb(&mut rng, &sh, f);
            }
            let changed = x.run(&sh, &mut QsaCache::new(), 0, t);
            for r in 0..=cut {
                assert_eq!(row(&changed, &sh, r), row(&base, &sh, r), "ratio {ratio}: row {r} saw a token after {cut}");
            }
            assert!((cut + 1..t).any(|r| row(&changed, &sh, r).1 != row(&base, &sh, r).1), "ratio {ratio}: the perturbation is visible later");
        }
    }
}

#[test]
fn cached_decode_equals_the_prefill_of_the_same_tokens() {
    for (ratio, budget) in [(2, 8), (4, 12)] {
        let sh = shape(ratio, budget);
        let t = 4 * budget + 3;
        let x = Inputs::new(&mut Lcg::random(), &sh, t);
        let mut whole = QsaCache::new();
        let all = x.run(&sh, &mut whole, 0, t);
        // A prefill ending inside a group, then one token at a time.
        let split = 2 * budget + 1;
        let mut cache = QsaCache::new();
        let head = x.run(&sh, &mut cache, 0, split);
        for r in 0..split {
            assert_eq!(row(&head, &sh, r), row(&all, &sh, r), "ratio {ratio}: prefill row {r}");
        }
        for p in split..t {
            let step = x.run(&sh, &mut cache, p, p + 1);
            assert_eq!(row(&step, &sh, 0), row(&all, &sh, p), "ratio {ratio}: decode at {p}");
        }
        assert_eq!((cache.keys(), cache.values(), cache.pooled_keys(), cache.open_keys(), cache.open_rope()), (whole.keys(), whole.values(), whole.pooled_keys(), whole.open_keys(), whole.open_rope()));
        assert_eq!(cache.pooled_keys().len(), t / ratio * sh.index_head_dim, "ratio {ratio}: complete groups only");
    }
}

/// Central finite differences of `loss` at `x[i]`, for every `i`.
fn numeric_grad(x: &[f64], mut loss: impl FnMut(&[f64]) -> f64) -> Vec<f64> {
    const H: f64 = 1e-6;
    let mut probe = x.to_vec();
    (0..x.len())
        .map(|i| {
            probe[i] = x[i] + H;
            let hi = loss(&probe);
            probe[i] = x[i] - H;
            let lo = loss(&probe);
            probe[i] = x[i];
            (hi - lo) / (2.0 * H)
        })
        .collect()
}

#[test]
fn the_attention_backward_matches_f64_finite_differences_for_a_fixed_sparse_selection() {
    let sh = shape(2, 8);
    let t = 3 * sh.budget + 1;
    let mut rng = Lcg::random();
    let x = Inputs::new(&mut rng, &sh, t);
    let mut cache = QsaCache::new();
    let step = x.run(&sh, &mut cache, 0, t);
    let causal = (0..t).map(|p| p + 1).sum::<usize>();
    let read: usize = (0..t).map(|r| step.selection.row(r).len()).sum();
    assert!(read < causal, "the selection is sparse ({read} of {causal} causal reads), so the check differentiates a real selection");

    let wide = |v: &[f32]| v.iter().map(|&x| f64::from(x)).collect::<Vec<f64>>();
    let (q, k, v) = (wide(&rotated_queries(&x, &sh, t)), wide(cache.keys()), wide(cache.values()));
    let gate = (0..t * sh.out_dim()).map(|_| f64::from(rng.scaled(1.0))).collect::<Vec<f64>>();
    let weight = (0..t * sh.out_dim()).map(|_| f64::from(rng.scaled(1.0))).collect::<Vec<f64>>();
    let loss = |q: &[f64], k: &[f64], v: &[f64]| {
        let (attn, _) = attend(&sh, q, k, v, &gate, &step.selection).unwrap();
        attn.iter().zip(&weight).map(|(a, w)| a * w).sum::<f64>()
    };

    let shape = AttentionShape { n_heads: sh.heads, n_kv_heads: sh.kv_heads, head_dim: sh.head_dim };
    let scale = 1.0 / (sh.head_dim as f64).sqrt();
    let grads = sparse_attention_backward(&q, &k, &v, &weight, shape, scale, &step.selection).unwrap();

    for (name, analytic, numeric) in [
        ("q", &grads.dq, numeric_grad(&q, |q| loss(q, &k, &v))),
        ("k", &grads.dk, numeric_grad(&k, |k| loss(&q, k, &v))),
        ("v", &grads.dv, numeric_grad(&v, |v| loss(&q, &k, v))),
    ] {
        let worst = analytic.iter().zip(&numeric).map(|(a, n)| (a - n).abs() / (1.0 + n.abs())).fold(0.0, f64::max);
        assert!(worst < 1e-6, "d{name}: analytic and finite-difference gradients differ by {worst:e}");
        assert!(analytic.iter().any(|g| g.abs() > 1e-3), "d{name} is not trivially zero");
    }
}
