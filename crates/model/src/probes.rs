// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for seeing what a language model learns while it pretrains (induction
// heads forming, layers that stop contributing, collapsing ranks, dead units) for its clients. If your team needs
// expertise in mechanistic measurement and interpretability of foundation models then you can procure our services
// by sending an email to info@swedishembedded.com.

//! Mechanistic probes: numerical observations of a model's inside, taken in an evaluation pass over a probe set and
//! computed on the host from captured activations, never during a training step and never changing a weight.
//! (Not to be confused with [`crate::probe`], the GEMM throughput microbenchmark.)
//!
//! A model offers the captures through [`ProbeSeams`] ([`crate::Model::probe_seams`]): the residual stream at every
//! layer boundary, each layer's attention queries and keys as the attention kernels read them (normed, rotated and
//! scaled), each layer's MLP hidden activations, and the final norm and LM head. [`measure`] runs a [`ProbeSet`]
//! through it and returns a [`ProbeReport`]. Every quantity below is computed in f64.
//!
//! # Definitions
//!
//! Notation: a row of `t` positions has `len <= t` real tokens (the rest is padding after them, which causal attention
//! keeps out of every real position's computation); only real positions are measured. `p_ij` is the attention
//! probability from query position `i` to key position `j <= i` of one head:
//! `p_i = softmax_j(scale * q_i . k_j)` over `j = 0..=i`, `scale` the model's score scale (`1/sqrt(head_dim)`), the
//! key head of query head `h` being `h / (heads / kv_heads)`.
//!
//! - **Attention entropy** of a head: the mean over real query positions of `-sum_j p_ij ln p_ij` (nats).
//! - **Previous-token score**: the mean over real `i >= 1` of `p_{i,i-1}`. **Self mass**: the mean over real `i` of
//!   `p_ii`. **First-token mass** (attention sink): the mean over real `i >= 1` of `p_{i,0}`. **Mean distance**: the
//!   mean over real `i` of `sum_j p_ij (i - j)`.
//! - **Induction score** of a head (Olsson et al., 2022): over the induction set, the mean over real positions `i`
//!   whose token occurred earlier of `p_{i, prev(i) + 1}`, where `prev(i)` is the latest `j < i` with
//!   `token_j = token_i`: the attention to the token that followed the previous occurrence of the current token. The
//!   induction set ([`induction_rows`]) is a random sequence of distinct tokens repeated once, so in its second half
//!   `prev(i) + 1 = i - L + 1` exactly; a uniform head scores `1/(i+1)` there, an induction head near 1.
//! - **Logit-lens loss** at boundary `b` (nostalgebraist, 2020): the mean over supervised real positions of the
//!   cross-entropy of the target under `z = s * W rmsnorm(r_b) g`, where `r_b` is the residual stream at boundary `b`
//!   (`0` the embedding output, `b` the output of layer `b - 1`, the last the input of the final norm), `g` and the
//!   norm's epsilon are the final norm's, `W` the LM head and `s` the model's logit multiplier. At the last boundary
//!   it is the model's own loss.
//! - **Linear CKA** (Kornblith et al., 2019) of two representations `X [n, p]` and `Y [n, q]` of the same `n`
//!   positions: with columns centred, `CKA = |Y^T X|_F^2 / (|X^T X|_F |Y^T Y|_F)`, equivalently
//!   `<K_X, K_Y>_F / (|K_X|_F |K_Y|_F)` with `K = X_c X_c^T` the centred Gram matrix (the form [`measure`] keeps, so
//!   two checkpoints compare without holding either's activations). Undefined (absent) when either side is constant.
//!   Reported between consecutive boundaries and, given a reference sketch of another checkpoint on the same
//!   positions, between each boundary and the reference's same boundary.
//! - **Activation statistics** of a `[positions, units]` stream: mean, standard deviation (population), kurtosis
//!   `m4 / m2^2` (3 for a Gaussian; absent for a constant stream), the largest magnitude, and the **dead fraction**:
//!   the fraction of units whose magnitude never exceeds [`ProbeOpts::dead_tolerance`] at any measured position.
//! - **Weight spectra** of each linear ([`crate::Model::linear_sites`]): the exact singular values (eigenvalues of the
//!   smaller Gram matrix, [`crate::eigen::symmetric_eigen`]), the spectral norm `s_1`, the Frobenius norm, the stable
//!   rank `|W|_F^2 / s_1^2` and the effective rank ([`crate::hostmath::matrix::effective_rank`], Roy and Vetterli).
//! - **Gradient norms**: the L2 norm of the gradient of the mean probe-set loss (each text batch's loss is the mean
//!   over its supervised tokens; the batches are averaged) over every tensor of a layer (`blocks.<l>.`), every other
//!   tensor by name, and in total.
//! - **Expert utilization** (a model with a [`crate::moe_routing::MoeProbe`]): per MoE layer, over the text
//!   forwards, [`crate::moe_routing::layer_diagnostics`]: router entropy, load per expert, its largest share,
//!   inactive experts and each expert's gradient norm. Absent for a dense model.
//!
//! The probe pass costs, per text batch, one captured forward plus (with gradients) one forward and backward; per
//! induction batch one captured forward; the attention summaries `O(heads t^2 head_dim)` host work per row and layer;
//! the spectra `O(min(m,n)^2 max(m,n))` per linear. [`ProbeCost`] reports each part's seconds and the passes run.

use std::collections::BTreeMap;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::{Batch, Model, IGNORE};

/// The default magnitude at or below which a unit counts as dead at a position.
pub const DEFAULT_DEAD_TOLERANCE: f64 = 1e-6;
/// The default number of real text positions the CKA Gram matrices are formed over.
pub const DEFAULT_CKA_TOKENS: usize = 256;
/// The most positions a CKA Gram matrix is formed over (`n^2` f64 per boundary).
pub const MAX_CKA_TOKENS: usize = 1024;
/// How many leading singular values a spectrum report lists.
pub const TOP_SINGULAR_VALUES: usize = 8;

/// The shape of what a model's captures hold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbeGeometry {
    pub layers: usize,
    /// Residual stream width.
    pub width: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Width of each layer's MLP hidden activations.
    pub mlp_width: usize,
    /// The factor attention scores are multiplied by before the softmax (`1/sqrt(head_dim)`).
    pub score_scale: f64,
}

/// One captured forward of the current batch: `rows` rows of `t` positions.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Capture {
    pub rows: usize,
    pub t: usize,
    /// `layers + 1` boundaries, each `[rows * t, width]`.
    pub residuals: Vec<Vec<f32>>,
    /// Per layer, `[rows * t, heads * head_dim]`: the queries the attention scores are formed from.
    pub queries: Vec<Vec<f32>>,
    /// Per layer, `[rows * t, kv_heads * head_dim]`.
    pub keys: Vec<Vec<f32>>,
    /// Per layer, `[rows * t, mlp_width]`.
    pub mlp_hidden: Vec<Vec<f32>>,
}

/// The final norm and LM head the logit lens applies to every boundary.
#[derive(Clone, Debug, PartialEq)]
pub struct Lens {
    /// The final RMS norm's gain, `[width]`.
    pub norm_gain: Vec<f32>,
    pub eps: f64,
    /// The LM head, `[vocab, width]`.
    pub head: Vec<f32>,
    pub vocab: usize,
    /// Multiplies the logits (1 for a plain head).
    pub logit_scale: f64,
}

/// A model whose activations a probe pass can read. Every method refuses with a reason a caller can show when the
/// build cannot serve it.
pub trait ProbeSeams {
    fn probe_geometry(&self) -> Result<ProbeGeometry, String>;
    /// Run the current batch forward (no loss, no backward, no weight change) and capture it.
    fn capture_probe(&self) -> Result<Capture, String>;
    fn lens(&self) -> Result<Lens, String>;
}

/// Rows of one probe batch at the model's batch shape: tokens and next-token targets, `rows * t` each, and the real
/// length of every row.
#[derive(Clone, Debug, PartialEq)]
pub struct ProbeRows {
    pub tokens: Vec<u32>,
    pub targets: Vec<u32>,
    pub lengths: Vec<usize>,
}

impl ProbeRows {
    /// `rows` of `t` positions from token sequences, each cut to `t + 1` tokens: a row's inputs are its first `len`
    /// tokens and its targets the next ones; padding is token 0 with no target.
    ///
    /// # Errors
    /// A sequence of fewer than two tokens, or more sequences than rows.
    pub fn from_sequences(sequences: &[Vec<u32>], rows: usize, t: usize) -> Result<ProbeRows, String> {
        if sequences.len() > rows {
            return Err(format!("probes: {} sequences for {rows} rows", sequences.len()));
        }
        let mut out = ProbeRows { tokens: vec![0; rows * t], targets: vec![IGNORE; rows * t], lengths: vec![0; rows] };
        for (r, seq) in sequences.iter().enumerate() {
            if seq.len() < 2 {
                return Err(format!("probes: sequence {r} has {} tokens; at least two are needed", seq.len()));
            }
            let len = (seq.len() - 1).min(t);
            out.tokens[r * t..r * t + len].copy_from_slice(&seq[..len]);
            out.targets[r * t..r * t + len].copy_from_slice(&seq[1..=len]);
            out.lengths[r] = len;
        }
        Ok(out)
    }

    fn rows(&self) -> usize {
        self.lengths.len()
    }
}

/// `rows` rows of the induction set: each a sequence of `t / 2` tokens drawn from `[lo, hi)` without replacement
/// (with replacement when the range holds fewer), repeated once, with its next-token targets. The draws are seeded.
///
/// # Errors
/// `t < 4` or an empty range.
pub fn induction_rows(rows: usize, t: usize, lo: u32, hi: u32, seed: u64) -> Result<ProbeRows, String> {
    if t < 4 || hi <= lo {
        return Err(format!("probes: the induction set needs at least 4 positions and a token range; got {t} positions and [{lo}, {hi})"));
    }
    let half = t / 2;
    let range = (hi - lo) as usize;
    let mut rng = data::rng::Lcg::new(seed);
    let mut sequences = Vec::with_capacity(rows);
    for _ in 0..rows {
        let mut pool: Vec<u32> = (lo..hi).collect();
        let segment: Vec<u32> = (0..half)
            .map(|k| {
                if range >= half {
                    let pick = k + (rng.next_u64() % (range - k) as u64) as usize;
                    pool.swap(k, pick);
                    pool[k]
                } else {
                    lo + (rng.next_u64() % range as u64) as u32
                }
            })
            .collect();
        // `2 * half` inputs need one more token for the last target: the segment's first token again.
        let mut seq: Vec<u32> = segment.iter().chain(&segment).copied().collect();
        seq.push(segment[0]);
        sequences.push(seq);
    }
    ProbeRows::from_sequences(&sequences, rows, t)
}

/// What a probe pass measures on.
#[derive(Clone, Debug, PartialEq)]
pub struct ProbeSet {
    /// Natural text: attention summaries, logit lens, activations, CKA, gradients, expert utilization.
    pub text: Vec<ProbeRows>,
    /// The repeated random sequences the induction score is measured on.
    pub induction: Vec<ProbeRows>,
}

/// What a probe pass computes besides the captures every report has.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbeOpts {
    pub dead_tolerance: f64,
    /// The gradient norms (one forward and backward per text batch).
    pub gradients: bool,
    /// The weight spectra.
    pub spectra: bool,
    /// Real text positions the CKA Gram matrices are formed over (at most [`MAX_CKA_TOKENS`]); 0 measures no CKA.
    pub cka_tokens: usize,
}

impl Default for ProbeOpts {
    fn default() -> Self {
        ProbeOpts { dead_tolerance: DEFAULT_DEAD_TOLERANCE, gradients: true, spectra: true, cka_tokens: DEFAULT_CKA_TOKENS }
    }
}

/// A probe pass taken every [`Self::every`] steps of a training run ([`crate::FitOpts::probes`]).
#[derive(Clone, Debug, PartialEq)]
pub struct ProbeSchedule {
    /// Steps between probes (at least 1); the first is taken before the first step.
    pub every: u32,
    pub set: ProbeSet,
    pub opts: ProbeOpts,
}

// ---------------------------------------------------------------------------------------------------------------
// Attention.

/// The causal attention probabilities of query head `head` of row `row` over its first `len` positions: `[len, len]`
/// row major, zero above the diagonal. See the module doc.
pub fn attention_probs(q: &[f32], k: &[f32], geometry: &ProbeGeometry, t: usize, row: usize, head: usize, len: usize) -> Vec<f64> {
    let (hd, hq, hk) = (geometry.head_dim, geometry.heads * geometry.head_dim, geometry.kv_heads * geometry.head_dim);
    let kv = head / (geometry.heads / geometry.kv_heads).max(1);
    let mut probs = vec![0.0; len * len];
    let mut scores = Vec::with_capacity(len);
    for i in 0..len {
        let qi = &q[(row * t + i) * hq + head * hd..][..hd];
        scores.clear();
        for j in 0..=i {
            let kj = &k[(row * t + j) * hk + kv * hd..][..hd];
            scores.push(geometry.score_scale * qi.iter().zip(kj).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>());
        }
        let (_, p) = crate::hostmath::objective::softmax(&scores);
        probs[i * len..i * len + i + 1].copy_from_slice(&p);
    }
    probs
}

/// The latest earlier position of each position's token, `None` where the token is new.
pub fn previous_occurrences(tokens: &[u32]) -> Vec<Option<usize>> {
    let mut last: BTreeMap<u32, usize> = BTreeMap::new();
    tokens
        .iter()
        .enumerate()
        .map(|(i, tok)| last.insert(*tok, i))
        .collect()
}

/// Sums of one head's attention summaries over the positions measured so far.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HeadSums {
    entropy: f64,
    self_mass: f64,
    distance: f64,
    positions: u64,
    previous: f64,
    first: f64,
    later: u64,
    induction: f64,
    repeats: u64,
}

impl HeadSums {
    /// Adds the summaries of one `[len, len]` probability matrix (see the module doc).
    pub fn add_pattern(&mut self, probs: &[f64], len: usize) {
        for i in 0..len {
            let row = &probs[i * len..i * len + i + 1];
            self.entropy -= row.iter().filter(|&&p| p > 0.0).map(|p| p * p.ln()).sum::<f64>();
            self.self_mass += row[i];
            self.distance += row.iter().enumerate().map(|(j, p)| p * (i - j) as f64).sum::<f64>();
            self.positions += 1;
            if i >= 1 {
                self.previous += row[i - 1];
                self.first += row[0];
                self.later += 1;
            }
        }
    }

    /// Adds the induction attention of one `[len, len]` probability matrix over `tokens` (its first `len`).
    pub fn add_induction(&mut self, probs: &[f64], len: usize, tokens: &[u32]) {
        for (i, prev) in previous_occurrences(&tokens[..len]).into_iter().enumerate() {
            if let Some(j) = prev {
                self.induction += probs[i * len + j + 1];
                self.repeats += 1;
            }
        }
    }

    /// The summaries as means.
    pub fn report(&self) -> HeadReport {
        let mean = |s: f64, n: u64| (n > 0).then(|| s / n as f64);
        HeadReport {
            entropy: mean(self.entropy, self.positions),
            previous_token: mean(self.previous, self.later),
            self_mass: mean(self.self_mass, self.positions),
            first_token: mean(self.first, self.later),
            mean_distance: mean(self.distance, self.positions),
            induction: mean(self.induction, self.repeats),
        }
    }
}

/// One head's attention summaries; each absent when nothing was measured.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HeadReport {
    pub entropy: Option<f64>,
    pub previous_token: Option<f64>,
    pub self_mass: Option<f64>,
    pub first_token: Option<f64>,
    pub mean_distance: Option<f64>,
    pub induction: Option<f64>,
}

// ---------------------------------------------------------------------------------------------------------------
// Logit lens.

/// The cross-entropy of `target` under the lens applied to one residual row `r` (see the module doc).
pub fn lens_cross_entropy(r: &[f32], lens: &Lens, target: usize) -> f64 {
    let width = r.len();
    let x: Vec<f64> = r.iter().map(|v| f64::from(*v)).collect();
    let (u, _) = crate::hostmath::objective::rms_normalize(&x, lens.eps);
    let u: Vec<f64> = u.iter().zip(&lens.norm_gain).map(|(a, g)| a * f64::from(*g)).collect();
    let z: Vec<f64> = (0..lens.vocab)
        .map(|v| lens.logit_scale * lens.head[v * width..(v + 1) * width].iter().zip(&u).map(|(w, a)| f64::from(*w) * a).sum::<f64>())
        .collect();
    crate::hostmath::objective::label_ce(&z, target).0
}

// ---------------------------------------------------------------------------------------------------------------
// Representation similarity.

/// The centred Gram matrix `X_c X_c^T` (`[n, n]`) of `x` (`[n, p]`, row major).
pub fn centered_gram(x: &[f32], n: usize, p: usize) -> Vec<f64> {
    let mut mean = vec![0.0f64; p];
    for row in x.chunks(p).take(n) {
        mean.iter_mut().zip(row).for_each(|(m, v)| *m += f64::from(*v));
    }
    mean.iter_mut().for_each(|m| *m /= n.max(1) as f64);
    let centred: Vec<f64> = x[..n * p].iter().enumerate().map(|(i, v)| f64::from(*v) - mean[i % p]).collect();
    let mut gram = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let g: f64 = centred[i * p..(i + 1) * p].iter().zip(&centred[j * p..(j + 1) * p]).map(|(a, b)| a * b).sum();
            gram[i * n + j] = g;
            gram[j * n + i] = g;
        }
    }
    gram
}

/// Linear CKA from two centred Gram matrices of the same positions; `None` when either is zero.
pub fn cka_from_grams(kx: &[f64], ky: &[f64]) -> Option<f64> {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let denom = (dot(kx, kx) * dot(ky, ky)).sqrt();
    (denom > 0.0 && denom.is_finite()).then(|| dot(kx, ky) / denom)
}

/// Linear CKA of `x` (`[n, p]`) and `y` (`[n, q]`); `None` when either is constant over the positions.
pub fn linear_cka(x: &[f32], y: &[f32], n: usize, p: usize, q: usize) -> Option<f64> {
    cka_from_grams(&centered_gram(x, n, p), &centered_gram(y, n, q))
}

// ---------------------------------------------------------------------------------------------------------------
// Activation statistics.

/// Running moments and per-unit peaks of a `[positions, units]` stream.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ActivationSums {
    count: u64,
    moments: [f64; 4],
    absmax: f64,
    unit_peak: Vec<f64>,
}

impl ActivationSums {
    /// Adds one position's activations.
    pub fn add_row(&mut self, row: &[f32]) {
        if self.unit_peak.is_empty() {
            self.unit_peak = vec![0.0; row.len()];
        }
        for (peak, v) in self.unit_peak.iter_mut().zip(row) {
            let x = f64::from(*v);
            let (x2, a) = (x * x, x.abs());
            self.moments[0] += x;
            self.moments[1] += x2;
            self.moments[2] += x2 * x;
            self.moments[3] += x2 * x2;
            self.count += 1;
            self.absmax = self.absmax.max(a);
            *peak = peak.max(a);
        }
    }

    /// The statistics of everything added (see the module doc).
    pub fn report(&self, dead_tolerance: f64) -> ActivationStats {
        if self.count == 0 {
            return ActivationStats::default();
        }
        let n = self.count as f64;
        let [e1, e2, e3, e4] = self.moments.map(|m| m / n);
        let m2 = (e2 - e1 * e1).max(0.0);
        let m4 = (e4 - 4.0 * e1 * e3 + 6.0 * e1 * e1 * e2 - 3.0 * e1.powi(4)).max(0.0);
        let dead = self.unit_peak.iter().filter(|&&p| p <= dead_tolerance).count();
        ActivationStats {
            values: self.count,
            mean: Some(e1),
            std: Some(m2.sqrt()),
            kurtosis: (m2 > 0.0).then(|| m4 / (m2 * m2)),
            absmax: Some(self.absmax),
            dead_fraction: Some(dead as f64 / self.unit_peak.len() as f64),
        }
    }
}

/// The statistics of an activation stream; each absent over no values.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ActivationStats {
    pub values: u64,
    pub mean: Option<f64>,
    pub std: Option<f64>,
    pub kurtosis: Option<f64>,
    pub absmax: Option<f64>,
    pub dead_fraction: Option<f64>,
}

// ---------------------------------------------------------------------------------------------------------------
// Spectra and gradients.

/// The spectrum summary of one `[rows, cols]` weight matrix (see the module doc).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpectrumReport {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub spectral_norm: f64,
    pub frobenius: f64,
    /// `|W|_F^2 / s_1^2`; absent for a zero matrix.
    pub stable_rank: Option<f64>,
    pub effective_rank: f64,
    /// The leading singular values, descending (at most [`TOP_SINGULAR_VALUES`]).
    pub top: Vec<f64>,
}

/// The singular values of `w` (`[rows, cols]`), descending, from the eigenvalues of its smaller Gram matrix.
pub fn singular_values(w: &[f32], rows: usize, cols: usize) -> Vec<f64> {
    let a: Vec<f64> = w.iter().map(|v| f64::from(*v)).collect();
    let (gram, n) = if rows <= cols {
        (crate::hostmath::matrix::matmul_nt(&a, &a, rows, cols, rows), rows)
    } else {
        (crate::hostmath::matrix::matmul_tn(&a, &a, rows, cols, cols), cols)
    };
    let (values, _) = crate::eigen::symmetric_eigen(&gram, n);
    values.iter().rev().map(|l| l.max(0.0).sqrt()).collect()
}

/// The spectrum summary of `w` under `name`.
pub fn spectrum(name: &str, w: &[f32], rows: usize, cols: usize) -> SpectrumReport {
    let s = singular_values(w, rows, cols);
    let frobenius = crate::hostmath::matrix::frobenius(w);
    let s1 = s.first().copied().unwrap_or(0.0);
    SpectrumReport {
        name: name.to_string(),
        rows,
        cols,
        spectral_norm: s1,
        frobenius,
        stable_rank: (s1 > 0.0).then(|| frobenius * frobenius / (s1 * s1)),
        effective_rank: crate::hostmath::matrix::effective_rank(&s),
        top: s.iter().take(TOP_SINGULAR_VALUES).copied().collect(),
    }
}

/// The layer a tensor name belongs to (`blocks.<l>.`), if any.
pub fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("blocks.")?.split('.').next()?.parse().ok()
}

/// Gradient L2 norms grouped by layer (see the module doc).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GradientNorms {
    pub total: f64,
    /// Indexed by layer.
    pub layers: Vec<f64>,
    /// Every tensor outside a layer, by name.
    pub other: BTreeMap<String, f64>,
}

/// The norms of named gradients over `layers` layers, each scaled by `scale`.
pub fn gradient_norms<'a>(named: impl IntoIterator<Item = (&'a str, &'a [f32])>, layers: usize, scale: f64) -> GradientNorms {
    let mut squares = vec![0.0f64; layers];
    let mut other: BTreeMap<String, f64> = BTreeMap::new();
    let mut total = 0.0;
    for (name, g) in named {
        let sq: f64 = g.iter().map(|v| (f64::from(*v) * scale).powi(2)).sum();
        total += sq;
        match layer_of(name).filter(|l| *l < layers) {
            Some(l) => squares[l] += sq,
            None => *other.entry(name.to_string()).or_default() += sq,
        }
    }
    GradientNorms { total: total.sqrt(), layers: squares.into_iter().map(f64::sqrt).collect(), other: other.into_iter().map(|(k, v)| (k, v.sqrt())).collect() }
}

// ---------------------------------------------------------------------------------------------------------------
// The probe pass.

/// One MoE layer's expert utilization over the probe set's text.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExpertReport {
    pub layer: usize,
    pub tokens: u64,
    pub router_entropy: f64,
    pub load: Vec<u64>,
    /// The busiest expert's share of the assignments; absent over none.
    pub load_max_share: Option<f64>,
    pub inactive: Vec<usize>,
    pub grad_norm: Vec<f64>,
}

/// One residual boundary.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BoundaryReport {
    pub boundary: usize,
    pub lens_loss: Option<f64>,
    pub activations: ActivationStats,
    /// Linear CKA with the boundary before; absent at boundary 0.
    pub cka_previous: Option<f64>,
    /// Linear CKA with the reference sketch's same boundary, when one was given.
    pub cka_reference: Option<f64>,
}

/// One layer's attention and MLP.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LayerReport {
    pub layer: usize,
    pub heads: Vec<HeadReport>,
    /// The largest induction score of the layer's heads.
    pub induction_max: Option<f64>,
    pub mlp: ActivationStats,
}

/// What each part of the pass cost.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProbeCost {
    pub forwards: u64,
    pub backwards: u64,
    pub capture_seconds: f64,
    pub attention_seconds: f64,
    pub gradient_seconds: f64,
    pub spectra_seconds: f64,
    pub seconds: f64,
}

/// Positions measured.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProbeTokens {
    pub text: u64,
    pub induction: u64,
    pub cka: u64,
}

/// Everything one probe pass measured (see the module doc for each definition).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProbeReport {
    pub layers: usize,
    pub heads: usize,
    pub tokens: ProbeTokens,
    /// `layers + 1` boundaries.
    pub boundaries: Vec<BoundaryReport>,
    pub attention: Vec<LayerReport>,
    /// The largest induction score of any head.
    pub induction_score: Option<f64>,
    pub gradients: Option<GradientNorms>,
    pub spectra: Vec<SpectrumReport>,
    /// Empty for a dense model.
    pub experts: Vec<ExpertReport>,
    pub cost: ProbeCost,
}

/// The centred Gram matrix of every boundary over the same positions: what CKA against another checkpoint needs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RepresentationSketch {
    /// The tokens of the positions, in order (two sketches compare only over the same ones).
    pub tokens: Vec<u32>,
    pub grams: Vec<Vec<f64>>,
}

fn check_capture(c: &Capture, g: &ProbeGeometry, rows: usize) -> Result<(), String> {
    let n = c.rows * c.t;
    let ok = c.rows == rows
        && c.residuals.len() == g.layers + 1
        && c.residuals.iter().all(|r| r.len() == n * g.width)
        && c.queries.len() == g.layers
        && c.queries.iter().all(|q| q.len() == n * g.heads * g.head_dim)
        && c.keys.len() == g.layers
        && c.keys.iter().all(|k| k.len() == n * g.kv_heads * g.head_dim)
        && c.mlp_hidden.len() == g.layers
        && c.mlp_hidden.iter().all(|h| h.len() == n * g.mlp_width);
    if ok && g.kv_heads > 0 && g.heads.is_multiple_of(g.kv_heads) {
        Ok(())
    } else {
        Err(format!("probes: a capture of {} rows of {} positions does not match the model's {} rows and geometry {g:?}", c.rows, c.t, rows))
    }
}

/// Runs `set` through `model` and measures everything [`ProbeReport`] lists; with `reference`, CKA against it too.
/// Returns the report and this pass's representation sketch. The model's weights are not changed; with gradients, its
/// accumulated gradients are left zero.
///
/// # Errors
/// The model offers no probe seams or refuses a capture, a batch does not match the model's shape, or a reference
/// sketch was taken over other positions.
pub fn measure<M: Model>(model: &M, set: &ProbeSet, opts: &ProbeOpts, reference: Option<&RepresentationSketch>) -> Result<(ProbeReport, RepresentationSketch), String> {
    let clock = Instant::now();
    let seams = model.probe_seams().ok_or("probes: this model offers no probe seams")?;
    let g = seams.probe_geometry()?;
    let lens = seams.lens()?;
    if opts.cka_tokens > MAX_CKA_TOKENS || opts.dead_tolerance.is_nan() || opts.dead_tolerance < 0.0 {
        return Err(format!("probes: cka_tokens must be at most {MAX_CKA_TOKENS} and dead_tolerance a number of at least 0"));
    }
    if set.text.is_empty() && set.induction.is_empty() {
        return Err("probes: the probe set holds no batch".into());
    }
    let mut cost = ProbeCost::default();
    let mut tokens = ProbeTokens::default();
    let mut heads = vec![vec![HeadSums::default(); g.heads]; g.layers];
    let mut residual = vec![ActivationSums::default(); g.layers + 1];
    let mut mlp = vec![ActivationSums::default(); g.layers];
    let mut lens_sum = vec![(0.0f64, 0u64); g.layers + 1];
    let mut cka_rows: Vec<Vec<f32>> = vec![Vec::new(); g.layers + 1];
    let mut cka_tokens: Vec<u32> = Vec::new();

    for (batch, induction) in set.text.iter().map(|b| (b, false)).chain(set.induction.iter().map(|b| (b, true))) {
        let rows = batch.rows();
        model.set_batch(Batch::Lm { tokens: &batch.tokens, targets: &batch.targets });
        let at = Instant::now();
        let c = seams.capture_probe()?;
        cost.capture_seconds += at.elapsed().as_secs_f64();
        cost.forwards += 1;
        check_capture(&c, &g, rows)?;
        if batch.tokens.len() != rows * c.t || batch.lengths.iter().any(|&l| l > c.t) {
            return Err(format!("probes: a batch of {} tokens and lengths {:?} does not fit {rows} rows of {} positions", batch.tokens.len(), batch.lengths, c.t));
        }
        let at = Instant::now();
        for (r, &len) in batch.lengths.iter().enumerate() {
            let row_tokens = &batch.tokens[r * c.t..r * c.t + len];
            for l in 0..g.layers {
                for (h, sums) in heads[l].iter_mut().enumerate() {
                    let probs = attention_probs(&c.queries[l], &c.keys[l], &g, c.t, r, h, len);
                    if induction {
                        sums.add_induction(&probs, len, row_tokens);
                    } else {
                        sums.add_pattern(&probs, len);
                    }
                }
            }
            if induction {
                tokens.induction += len as u64;
                continue;
            }
            tokens.text += len as u64;
            for i in 0..len {
                let pos = r * c.t + i;
                let target = batch.targets[pos];
                for (b, res) in c.residuals.iter().enumerate() {
                    let row = &res[pos * g.width..(pos + 1) * g.width];
                    residual[b].add_row(row);
                    if target != IGNORE && (target as usize) < lens.vocab {
                        lens_sum[b].0 += lens_cross_entropy(row, &lens, target as usize);
                        lens_sum[b].1 += 1;
                    }
                    if cka_tokens.len() < opts.cka_tokens {
                        cka_rows[b].extend_from_slice(row);
                    }
                }
                for (l, hidden) in c.mlp_hidden.iter().enumerate() {
                    mlp[l].add_row(&hidden[pos * g.mlp_width..(pos + 1) * g.mlp_width]);
                }
                if cka_tokens.len() < opts.cka_tokens {
                    cka_tokens.push(batch.tokens[pos]);
                }
            }
        }
        cost.attention_seconds += at.elapsed().as_secs_f64();
    }

    // The training-forward pass: gradient norms and, for a model with experts, their utilization.
    let moe = model.moe_probe();
    let mut gradients = None;
    let mut experts = Vec::new();
    if (opts.gradients || moe.is_some()) && !set.text.is_empty() {
        let at = Instant::now();
        model.zero_grads();
        if let Some(p) = moe {
            p.record_routing(true);
        }
        for batch in &set.text {
            model.set_batch(Batch::Lm { tokens: &batch.tokens, targets: &batch.targets });
            model.forward();
            model.backward();
            cost.forwards += 1;
            cost.backwards += 1;
        }
        if let Some(p) = moe {
            let routed = p.take_routing();
            p.record_routing(false);
            for (layer, count) in p.moe_layers() {
                let batches: Vec<&crate::moe_routing::RoutedBatch> = routed.iter().filter(|b| b.layer == layer).collect();
                let norms = (0..count)
                    .map(|e| p.expert_tensors(layer, e).iter().map(|n| model.read_grad(n).iter().map(|&v| f64::from(v).powi(2)).sum::<f64>()).sum::<f64>().sqrt() / set.text.len() as f64)
                    .collect();
                let d = crate::moe_routing::layer_diagnostics(layer, count, &batches, norms, p.expert_capacity())?;
                let assigned: u64 = d.load.iter().sum();
                experts.push(ExpertReport {
                    layer,
                    tokens: d.tokens,
                    router_entropy: d.router_entropy,
                    load_max_share: (assigned > 0).then(|| *d.load.iter().max().unwrap_or(&0) as f64 / assigned as f64),
                    load: d.load,
                    inactive: d.inactive,
                    grad_norm: d.grad_norm,
                });
            }
        }
        if opts.gradients {
            let names = model.param_names();
            let grads: Vec<Vec<f32>> = names.iter().map(|n| model.read_grad(n)).collect();
            gradients = Some(gradient_norms(names.iter().map(String::as_str).zip(grads.iter().map(Vec::as_slice)), g.layers, 1.0 / set.text.len() as f64));
        }
        model.zero_grads();
        cost.gradient_seconds = at.elapsed().as_secs_f64();
    }

    let mut spectra = Vec::new();
    if opts.spectra {
        let at = Instant::now();
        for site in model.linear_sites() {
            let w = model.read_weight(&site.name);
            let s = &site.spec;
            let m: Vec<f32> = if w.len() == s.out * s.inn {
                w
            } else {
                let mut m = Vec::with_capacity(s.out * s.inn);
                for r in 0..s.out {
                    let at = (s.row0 + r) * s.row_stride + s.col0;
                    m.extend_from_slice(w.get(at..at + s.inn).ok_or_else(|| format!("probes: {} holds no [{}, {}] slice at row {}", site.name, s.out, s.inn, s.row0))?);
                }
                m
            };
            spectra.push(spectrum(&site.name, &m, s.out, s.inn));
        }
        cost.spectra_seconds = at.elapsed().as_secs_f64();
    }

    let n = cka_tokens.len();
    let grams: Vec<Vec<f64>> = if n >= 2 { cka_rows.iter().map(|x| centered_gram(x, n, g.width)).collect() } else { Vec::new() };
    let reference = match reference {
        Some(r) if r.tokens != cka_tokens || r.grams.len() != grams.len() => return Err("probes: the reference sketch was taken over other positions or another depth; CKA compares the same positions".into()),
        other => other,
    };
    let boundaries = (0..=g.layers)
        .map(|b| BoundaryReport {
            boundary: b,
            lens_loss: (lens_sum[b].1 > 0).then(|| lens_sum[b].0 / lens_sum[b].1 as f64),
            activations: residual[b].report(opts.dead_tolerance),
            cka_previous: if b == 0 || grams.is_empty() { None } else { cka_from_grams(&grams[b - 1], &grams[b]) },
            cka_reference: reference.and_then(|r| cka_from_grams(&r.grams[b], grams.get(b)?)),
        })
        .collect();
    let attention: Vec<LayerReport> = (0..g.layers)
        .map(|l| {
            let reports: Vec<HeadReport> = heads[l].iter().map(HeadSums::report).collect();
            let induction_max = reports.iter().filter_map(|h| h.induction).reduce(f64::max);
            LayerReport { layer: l, heads: reports, induction_max, mlp: mlp[l].report(opts.dead_tolerance) }
        })
        .collect();
    tokens.cka = n as u64;
    cost.seconds = clock.elapsed().as_secs_f64();
    let report = ProbeReport {
        layers: g.layers,
        heads: g.heads,
        tokens,
        boundaries,
        induction_score: attention.iter().filter_map(|l| l.induction_max).reduce(f64::max),
        attention,
        gradients,
        spectra,
        experts,
        cost,
    };
    Ok((report, RepresentationSketch { tokens: cka_tokens, grams }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use data::rng::Lcg;

    fn geometry(heads: usize, kv_heads: usize, head_dim: usize) -> ProbeGeometry {
        ProbeGeometry { layers: 1, width: 4, heads, kv_heads, head_dim, mlp_width: 4, score_scale: 1.0 / (head_dim as f64).sqrt() }
    }

    /// An f64 oracle of one head's causal softmax, written from the definition independently of the code above.
    fn oracle_probs(q: &[[f64; 2]], k: &[[f64; 2]], scale: f64) -> Vec<Vec<f64>> {
        (0..q.len())
            .map(|i| {
                let s: Vec<f64> = (0..=i).map(|j| scale * (q[i][0] * k[j][0] + q[i][1] * k[j][1])).collect();
                let m = s.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = s.iter().map(|v| (v - m).exp()).collect();
                let z: f64 = e.iter().sum();
                e.iter().map(|v| v / z).collect()
            })
            .collect()
    }

    #[test]
    fn attention_probabilities_are_the_causal_softmax_of_each_heads_scores_with_grouped_keys() {
        // Two query heads sharing one key head; head_dim 2; two rows of three positions, the second row measured.
        let g = geometry(2, 1, 2);
        let mut rng = Lcg::new(7);
        let q: Vec<f32> = (0..2 * 3 * 4).map(|_| rng.signed()).collect();
        let k: Vec<f32> = (0..2 * 3 * 2).map(|_| rng.signed()).collect();
        for head in 0..2 {
            let got = attention_probs(&q, &k, &g, 3, 1, head, 3);
            let qh: Vec<[f64; 2]> = (0..3).map(|i| [f64::from(q[(3 + i) * 4 + head * 2]), f64::from(q[(3 + i) * 4 + head * 2 + 1])]).collect();
            let kh: Vec<[f64; 2]> = (0..3).map(|i| [f64::from(k[(3 + i) * 2]), f64::from(k[(3 + i) * 2 + 1])]).collect();
            let want = oracle_probs(&qh, &kh, 1.0 / 2f64.sqrt());
            for i in 0..3 {
                for j in 0..3 {
                    let w = if j <= i { want[i][j] } else { 0.0 };
                    assert!((got[i * 3 + j] - w).abs() < 1e-12, "head {head} ({i},{j}): {} against {w}", got[i * 3 + j]);
                }
            }
        }
    }

    #[test]
    fn head_summaries_of_hand_built_patterns() {
        // A uniform causal pattern over 4 positions: entropy mean of ln(i+1), self mass mean of 1/(i+1), previous and
        // first-token mass mean over i >= 1 of 1/(i+1), mean distance mean of i/2.
        let len = 4;
        let mut uniform = vec![0.0; len * len];
        for i in 0..len {
            for j in 0..=i {
                uniform[i * len + j] = 1.0 / (i + 1) as f64;
            }
        }
        let mut s = HeadSums::default();
        s.add_pattern(&uniform, len);
        let r = s.report();
        let mean = |f: &dyn Fn(f64) -> f64, from: usize| (from..len).map(|i| f(i as f64)).sum::<f64>() / (len - from) as f64;
        assert!((r.entropy.unwrap() - mean(&|i| (i + 1.0).ln(), 0)).abs() < 1e-12);
        assert!((r.self_mass.unwrap() - mean(&|i| 1.0 / (i + 1.0), 0)).abs() < 1e-12);
        assert!((r.previous_token.unwrap() - mean(&|i| 1.0 / (i + 1.0), 1)).abs() < 1e-12);
        assert!((r.first_token.unwrap() - mean(&|i| 1.0 / (i + 1.0), 1)).abs() < 1e-12);
        assert!((r.mean_distance.unwrap() - mean(&|i| i / 2.0, 0)).abs() < 1e-12);
        assert_eq!(r.induction, None, "nothing measured is absent, never 0");

        // A pure previous-token head: zero entropy, previous-token score 1, distance 1 past the first position.
        let mut prev = vec![0.0; len * len];
        prev[0] = 1.0;
        for i in 1..len {
            prev[i * len + i - 1] = 1.0;
        }
        let mut s = HeadSums::default();
        s.add_pattern(&prev, len);
        let r = s.report();
        assert_eq!((r.entropy, r.previous_token, r.mean_distance), (Some(0.0), Some(1.0), Some(0.75)));
    }

    #[test]
    fn an_induction_head_scores_one_and_a_uniform_head_its_chance_level() {
        // tokens a b c a b c: positions 3, 4, 5 repeat 0, 1, 2; the induction target of i is prev(i) + 1 = i - 2.
        let tokens = [5u32, 6, 7, 5, 6, 7];
        assert_eq!(previous_occurrences(&tokens), [None, None, None, Some(0), Some(1), Some(2)]);
        let len = tokens.len();
        let mut induction = vec![0.0; len * len];
        for i in 0..len {
            let target = if i >= 3 { i - 2 } else { 0 };
            induction[i * len + target] = 1.0;
        }
        let mut s = HeadSums::default();
        s.add_induction(&induction, len, &tokens);
        assert_eq!(s.report().induction, Some(1.0));
        let mut uniform = vec![0.0; len * len];
        for i in 0..len {
            for j in 0..=i {
                uniform[i * len + j] = 1.0 / (i + 1) as f64;
            }
        }
        let mut s = HeadSums::default();
        s.add_induction(&uniform, len, &tokens);
        assert!((s.report().induction.unwrap() - (1.0 / 4.0 + 1.0 / 5.0 + 1.0 / 6.0) / 3.0).abs() < 1e-12);
    }

    #[test]
    fn the_induction_set_repeats_distinct_seeded_tokens_once() {
        let rows = induction_rows(2, 9, 10, 40, 3).unwrap();
        assert_eq!(rows.lengths, [8, 8], "an odd row keeps one padded position");
        let first = &rows.tokens[..9];
        assert_eq!(first[..4], first[4..8]);
        let mut distinct = first[..4].to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), 4);
        assert!(first[..8].iter().all(|t| (10..40).contains(t)));
        assert_eq!(rows.targets[..8], [first[1], first[2], first[3], first[0], first[1], first[2], first[3], first[0]]);
        assert_eq!(rows.targets[8], IGNORE);
        assert_eq!(induction_rows(2, 9, 10, 40, 3).unwrap(), rows, "seeded");
        assert_ne!(induction_rows(2, 9, 10, 40, 4).unwrap(), rows);
        assert!(induction_rows(1, 3, 0, 9, 1).is_err() && induction_rows(1, 8, 4, 4, 1).is_err());
    }

    #[test]
    fn the_lens_cross_entropy_is_the_label_cross_entropy_of_the_normed_head_logits() {
        // width 2, vocab 3: r = (3, 4), rms = sqrt(12.5 + eps), gain (1, 2), head rows (1,0), (0,1), (1,1), scale 2.
        let lens = Lens { norm_gain: vec![1.0, 2.0], eps: 0.5, head: vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0], vocab: 3, logit_scale: 2.0 };
        let inv = 1.0 / 13.0f64.sqrt();
        let u = [3.0 * inv, 8.0 * inv];
        let z = [2.0 * u[0], 2.0 * u[1], 2.0 * (u[0] + u[1])];
        let lse = z.iter().map(|v| v.exp()).sum::<f64>().ln();
        for (target, zt) in z.iter().enumerate() {
            assert!((lens_cross_entropy(&[3.0, 4.0], &lens, target) - (lse - zt)).abs() < 1e-12);
        }
    }

    #[test]
    fn linear_cka_agrees_in_both_forms_and_is_invariant_to_rotation_and_scale() {
        let (n, p) = (6, 3);
        let mut rng = Lcg::new(11);
        let x: Vec<f32> = (0..n * p).map(|_| rng.signed()).collect();
        // Y = 2.5 X R with R a rotation in the plane of the first two columns: CKA 1.
        let (c, s) = (0.6f32, 0.8f32);
        let y: Vec<f32> = x.chunks(p).flat_map(|r| [2.5 * (c * r[0] - s * r[1]), 2.5 * (s * r[0] + c * r[1]), 2.5 * r[2]]).collect();
        assert!((linear_cka(&x, &y, n, p, p).unwrap() - 1.0).abs() < 1e-6);
        // The feature form |Y^T X|_F^2 / (|X^T X|_F |Y^T Y|_F) on independent columns, in f64 from the definition.
        let z: Vec<f32> = (0..n * 2).map(|_| rng.signed()).collect();
        let centre = |a: &[f32], w: usize| {
            let m: Vec<f64> = (0..w).map(|j| (0..n).map(|i| f64::from(a[i * w + j])).sum::<f64>() / n as f64).collect();
            (0..n * w).map(|i| f64::from(a[i]) - m[i % w]).collect::<Vec<f64>>()
        };
        let (xc, zc) = (centre(&x, p), centre(&z, 2));
        let cross = |a: &[f64], wa: usize, b: &[f64], wb: usize| {
            let mut s = 0.0;
            for i in 0..wa {
                for j in 0..wb {
                    let v: f64 = (0..n).map(|r| a[r * wa + i] * b[r * wb + j]).sum();
                    s += v * v;
                }
            }
            s
        };
        let want = cross(&zc, 2, &xc, p) / (cross(&xc, p, &xc, p).sqrt() * cross(&zc, 2, &zc, 2).sqrt());
        assert!((linear_cka(&x, &z, n, p, 2).unwrap() - want).abs() < 1e-9);
        assert_eq!(linear_cka(&x, &vec![1.0; n], n, p, 1), None, "a constant side is undefined, not 0");
    }

    #[test]
    fn activation_statistics_of_a_known_stream() {
        // Units: (1, -1, 1, -1) varying, (0, 0, 0, 0) dead, (2, 2, 2, 2) constant.
        let mut s = ActivationSums::default();
        for v in [1.0f32, -1.0, 1.0, -1.0] {
            s.add_row(&[v, 0.0, 2.0]);
        }
        let r = s.report(1e-6);
        let values = [1.0, 0.0, 2.0, -1.0, 0.0, 2.0];
        let mean = values.iter().sum::<f64>() / 6.0;
        let m2 = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 6.0;
        let m4 = values.iter().map(|v| (v - mean).powi(4)).sum::<f64>() / 6.0;
        assert_eq!(r.values, 12);
        assert!((r.mean.unwrap() - mean).abs() < 1e-12);
        assert!((r.std.unwrap() - m2.sqrt()).abs() < 1e-12);
        assert!((r.kurtosis.unwrap() - m4 / (m2 * m2)).abs() < 1e-9);
        assert_eq!((r.absmax, r.dead_fraction), (Some(2.0), Some(1.0 / 3.0)));
        let mut constant = ActivationSums::default();
        constant.add_row(&[3.0, 3.0]);
        assert_eq!(constant.report(1e-6).kurtosis, None);
        assert_eq!(ActivationSums::default().report(1e-6), ActivationStats::default());
    }

    #[test]
    fn spectra_of_hand_built_matrices() {
        // diag(3, 1) in a 2 x 3 matrix: s = (3, 1); stable rank 10/9; effective rank exp(H(3/4, 1/4)).
        let w = [3.0f32, 0.0, 0.0, 0.0, 1.0, 0.0];
        for (m, rows, cols) in [(w.to_vec(), 2, 3), (crate::hostmath::matrix::transpose(&w, 2, 3), 3, 2)] {
            let r = spectrum("w", &m, rows, cols);
            assert!((r.spectral_norm - 3.0).abs() < 1e-9 && (r.top[1] - 1.0).abs() < 1e-9, "{r:?}");
            assert!((r.frobenius - 10f64.sqrt()).abs() < 1e-12);
            assert!((r.stable_rank.unwrap() - 10.0 / 9.0).abs() < 1e-9);
            let h = -(0.75f64 * 0.75f64.ln() + 0.25 * 0.25f64.ln());
            assert!((r.effective_rank - h.exp()).abs() < 1e-9);
        }
        assert_eq!(spectrum("zero", &[0.0; 4], 2, 2).stable_rank, None);
    }

    #[test]
    fn gradient_norms_group_by_layer() {
        let named: [(&str, &[f32]); 4] = [("blocks.0.attn.wq.weight", &[3.0, 4.0]), ("blocks.1.mlp.up.weight", &[1.0]), ("blocks.1.ln.weight", &[2.0, 2.0]), ("tok.weight", &[6.0])];
        let n = gradient_norms(named, 2, 0.5);
        assert_eq!(n.layers, [2.5, 1.5]);
        assert_eq!(n.other["tok.weight"], 3.0);
        assert!((n.total - (2.5f64.powi(2) + 1.5f64.powi(2) + 9.0).sqrt()).abs() < 1e-12);
        assert_eq!((layer_of("blocks.12.x"), layer_of("norm.weight"), layer_of("blocks.x.y")), (Some(12), None, None));
    }
}
