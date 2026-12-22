// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pretraining language models with
// fewer tokens through matrix-aware optimizers for its clients. If your team
// needs expertise in orthogonalized optimizers then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The orthogonalized-momentum family. Each rule's specification, as implemented:
//!
//! **`muon/1`** (K. Jordan, 2024). `M <- mu M + G`; `D = G + mu M` with Nesterov, else `M`; `O = NS(D)` with
//! `ns_steps` iterations of `ns_coeffs` after division by `|D|_F + ns_eps`; `W <- W - lr (scale O + wd W)`.
//!
//! **`hyperball/1`** (MuonH, Wen et al., arXiv:2606.16899). The Muon direction `O` as above; the radius `R` is the
//! configured one or the weight's Frobenius norm at its first update; `W <- R n(W - lr R n(O))`, `n(X) = X / (|X|_F
//! + eps)`. No weight decay: the norm is fixed.
//!
//! **`muon_gs/1`** (Glentis, Li and Hong, arXiv:2610.37647, Algorithm 1). The Muon step `P = scale O` with its
//! radial part removed: `P' = P - <W, P>_F / |W|_F^2 W`; `W <- W - lr (P' + wd W)` (the paper's runs use `wd = 0`).
//!
//! **`samuon/1`, `samuon_lite/1`** (Wu, Yu, Zhang and Woodland, arXiv:2608.25990, Algorithm 1).
//! `M <- mu M + (1 - mu) G`; warmup weight `w_t = (1 - cos(pi min(t / H, 1))) / 2` (`w_t = 1` for `H = 0`);
//! `gamma_t = 1 + (gamma - 1) w_t`. Full: the top `k` singular pairs of `M` by the randomized SVD, target scales
//! `s_i = 1 + (gamma - 1) ln i / ln k`, `s_i(t) = 1 + (s_i - 1) w_t`,
//! `O = gamma_t NS(M) - sum_i (gamma_t - s_i(t)) u_i v_i^T`. Lite (`k = 1`): `(u_1, v_1)` by `power_iters` rounds of
//! power iteration, `O = gamma_t NS(M) - (gamma_t - 1) u_1 v_1^T`. `W <- W - lr (kappa O + wd W)`,
//! `kappa = sqrt(rows / cols)` (Scion's `sqrt(d_out / d_in)`). The sketches are seeded by `seed` and the step index.
//!
//! **`muon_nsr/1`, `muon_vs/1`** (arXiv:2601.14603, Algorithm 1).
//! `Gamma <- beta Gamma + beta (1 - beta) (M - G)^2` (with the previous `M`); `M <- beta M + (1 - beta) G`; bias
//! corrections `1 - beta^t`; `L = G + beta / (1 - beta) M_hat`; NSR: `N = L / (sqrt(L^2 + gamma Gamma_hat) + eps)`,
//! VS: `N = L / (sqrt(Gamma_hat) + eps)`; `W <- W - lr (scale NS(N) + wd W)`. The paper does not state `eps`; it is
//! required here.
//!
//! **`monarch_muon/1`** (Miasnikov et al., arXiv:2610.17429, Algorithm 1). The tensor is one block-diagonal Monarch
//! factor of `blocks` stacked `[rows / blocks, cols]` blocks; each block `j`: `M_j <- beta M_j + (1 - beta) G_j`,
//! `W_j <- W_j - lr (scale(block) NS(M_j) + wd W_j)`.

use optim::rule::StepScalars;

use super::{apply, MatrixShape, MatrixState, MuonScale};
use crate::hostmath::matrix::{self, NEWTON_SCHULZ_QUINTIC};

fn quintic() -> [f64; 3] {
    NEWTON_SCHULZ_QUINTIC
}
fn five() -> u32 {
    5
}
fn ns_eps() -> f32 {
    1e-7
}
fn muon_momentum() -> f32 {
    0.95
}
fn yes() -> bool {
    true
}

fn check_ns(rule: &str, steps: u32, eps: f32) -> Result<(), String> {
    if steps == 0 {
        return Err(format!("{rule}: ns_steps must be at least 1"));
    }
    if !(eps.is_finite() && eps >= 0.0) {
        return Err(format!("{rule}: ns_eps {eps} is not a finite non-negative number"));
    }
    Ok(())
}

fn check_unit(rule: &str, field: &str, v: f32) -> Result<(), String> {
    if !(0.0..1.0).contains(&v) {
        return Err(format!("{rule}: {field} {v} is not in [0, 1)"));
    }
    Ok(())
}

fn check_nonneg(rule: &str, field: &str, v: f32) -> Result<(), String> {
    if !(v.is_finite() && v >= 0.0) {
        return Err(format!("{rule}: {field} {v} is not a finite non-negative number"));
    }
    Ok(())
}

/// `steps` Newton-Schulz iterations on `x` (`shape`).
fn ns(x: &[f32], shape: MatrixShape, steps: u32, coeffs: [f64; 3], eps: f32) -> Vec<f32> {
    matrix::newton_schulz(x, shape.rows, shape.cols, steps as usize, coeffs, f64::from(eps))
}

/// Muon: orthogonalized (Nesterov) momentum. Slot 0: the momentum buffer.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Muon {
    #[serde(default = "muon_momentum")]
    pub momentum: f32,
    #[serde(default = "yes")]
    pub nesterov: bool,
    #[serde(default = "five")]
    pub ns_steps: u32,
    #[serde(default = "quintic")]
    pub ns_coeffs: [f64; 3],
    #[serde(default = "ns_eps")]
    pub ns_eps: f32,
    #[serde(default = "shape_ratio")]
    pub scale: MuonScale,
    #[serde(default)]
    pub weight_decay: f32,
}

fn shape_ratio() -> MuonScale {
    MuonScale::ShapeRatio
}

impl Muon {
    /// The reference constants: momentum 0.95 with Nesterov, five quintic iterations, `ns_eps` 1e-7, the shape-ratio
    /// scale, and `weight_decay`.
    pub fn reference(weight_decay: f32) -> Muon {
        Muon { momentum: 0.95, nesterov: true, ns_steps: 5, ns_coeffs: NEWTON_SCHULZ_QUINTIC, ns_eps: 1e-7, scale: MuonScale::ShapeRatio, weight_decay }
    }

    pub(super) fn validate(&self) -> Result<(), String> {
        check_unit("muon", "momentum", self.momentum)?;
        check_ns("muon", self.ns_steps, self.ns_eps)?;
        check_nonneg("muon", "weight_decay", self.weight_decay)
    }

    /// Fold `g` into the momentum `m` and return the orthogonalized direction `O` (unscaled).
    fn direction(&self, shape: MatrixShape, g: &[f32], m: &mut [f32]) -> Vec<f32> {
        let mu = self.momentum;
        m.iter_mut().zip(g).for_each(|(m, &g)| *m = mu * *m + g);
        let d: Vec<f32> = if self.nesterov { g.iter().zip(m.iter()).map(|(&g, &m)| g + mu * m).collect() } else { m.to_vec() };
        ns(&d, shape, self.ns_steps, self.ns_coeffs, self.ns_eps)
    }

    pub(super) fn update(&self, shape: MatrixShape, w: &mut [f32], g: &[f32], state: &mut MatrixState, s: StepScalars) {
        let o = self.direction(shape, g, &mut state.slots[0]);
        let k = self.scale.factor(shape);
        let d: Vec<f32> = o.iter().map(|o| k * o).collect();
        apply(w, &d, s.lr, self.weight_decay);
    }
}

/// MuonH: the Muon direction on a sphere of fixed Frobenius radius. Slots: momentum, then the radius.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hyperball {
    #[serde(default = "muon_momentum")]
    pub momentum: f32,
    #[serde(default = "yes")]
    pub nesterov: bool,
    #[serde(default = "five")]
    pub ns_steps: u32,
    #[serde(default = "quintic")]
    pub ns_coeffs: [f64; 3],
    #[serde(default = "ns_eps")]
    pub ns_eps: f32,
    /// The radius every weight is held at; `None` keeps each weight's norm at its first update.
    #[serde(default)]
    pub radius: Option<f32>,
    /// The `eps` of the normalizations (required: the reference implementation's value is not a published constant).
    pub eps: f32,
}

impl Hyperball {
    fn muon(&self) -> Muon {
        Muon { momentum: self.momentum, nesterov: self.nesterov, ns_steps: self.ns_steps, ns_coeffs: self.ns_coeffs, ns_eps: self.ns_eps, scale: MuonScale::Unit, weight_decay: 0.0 }
    }

    pub(super) fn validate(&self) -> Result<(), String> {
        self.muon().validate().map_err(|e| e.replacen("muon", "hyperball", 1))?;
        check_nonneg("hyperball", "eps", self.eps)?;
        if let Some(r) = self.radius {
            if !(r.is_finite() && r > 0.0) {
                return Err(format!("hyperball: radius {r} is not a finite positive number"));
            }
        }
        Ok(())
    }

    pub(super) fn update(&self, shape: MatrixShape, w: &mut [f32], g: &[f32], state: &mut MatrixState, s: StepScalars) {
        let o = self.muon().direction(shape, g, &mut state.slots[0]);
        let r = state.slots[1][0];
        let on = (matrix::frobenius(&o) + f64::from(self.eps)) as f32;
        let z: Vec<f32> = w.iter().zip(&o).map(|(&w, &o)| w - s.lr * r * (o / on)).collect();
        let zn = (matrix::frobenius(&z) + f64::from(self.eps)) as f32;
        w.iter_mut().zip(&z).for_each(|(w, &z)| *w = r * (z / zn));
    }
}

/// MuonGS: the Muon step with its radial component removed. Slot 0: the momentum buffer.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MuonGs {
    #[serde(default = "muon_momentum")]
    pub momentum: f32,
    #[serde(default = "yes")]
    pub nesterov: bool,
    #[serde(default = "five")]
    pub ns_steps: u32,
    #[serde(default = "quintic")]
    pub ns_coeffs: [f64; 3],
    #[serde(default = "ns_eps")]
    pub ns_eps: f32,
    #[serde(default = "shape_ratio")]
    pub scale: MuonScale,
    #[serde(default)]
    pub weight_decay: f32,
}

impl MuonGs {
    /// The Muon whose step this projects.
    pub fn muon(&self) -> Muon {
        Muon { momentum: self.momentum, nesterov: self.nesterov, ns_steps: self.ns_steps, ns_coeffs: self.ns_coeffs, ns_eps: self.ns_eps, scale: self.scale, weight_decay: self.weight_decay }
    }

    pub(super) fn validate(&self) -> Result<(), String> {
        self.muon().validate().map_err(|e| e.replacen("muon", "muon_gs", 1))
    }

    pub(super) fn update(&self, shape: MatrixShape, w: &mut [f32], g: &[f32], state: &mut MatrixState, s: StepScalars) {
        let muon = self.muon();
        let o = muon.direction(shape, g, &mut state.slots[0]);
        let k = muon.scale.factor(shape);
        let p: Vec<f32> = o.iter().map(|o| k * o).collect();
        let ww = matrix::frobenius_dot(w, w);
        let radial = if ww > 0.0 { (matrix::frobenius_dot(w, &p) / ww) as f32 } else { 0.0 };
        let d: Vec<f32> = p.iter().zip(w.iter()).map(|(&p, &w)| p - radial * w).collect();
        apply(w, &d, s.lr, self.weight_decay);
    }
}

/// SAMuon and SAMuon-lite: a head-anchored spectral profile over Muon. Slot 0: the momentum buffer.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SaMuon {
    pub momentum: f32,
    /// The tail boost `gamma` (1 is Muon).
    pub gamma: f32,
    /// Steps of the cosine warmup of the profile (`H`; 0 applies the target profile from the first step).
    pub warmup_steps: u32,
    /// SAMuon-lite (`k = 1` by power iteration) instead of the rank-`k` profile.
    #[serde(default)]
    pub lite: bool,
    /// Profile rank `k` of the full variant (at least 2).
    #[serde(default)]
    pub rank: usize,
    /// Extra sketch columns of the full variant's randomized SVD.
    #[serde(default)]
    pub oversample: usize,
    /// Power iterations: of the lite variant's leading pair, or the full variant's subspace iterations.
    pub power_iters: u32,
    #[serde(default = "five")]
    pub ns_steps: u32,
    #[serde(default = "quintic")]
    pub ns_coeffs: [f64; 3],
    #[serde(default = "ns_eps")]
    pub ns_eps: f32,
    #[serde(default)]
    pub weight_decay: f32,
    /// Seed of the sketches (with the step index).
    #[serde(default)]
    pub seed: u64,
}

impl SaMuon {
    pub(super) fn validate(&self, shape: MatrixShape) -> Result<(), String> {
        self.validate_constants()?;
        if !self.lite && self.rank + self.oversample > shape.rows.min(shape.cols) {
            return Err(format!("samuon: rank {} plus oversample {} must fit a {} x {} matrix", self.rank, self.oversample, shape.rows, shape.cols));
        }
        Ok(())
    }

    pub(super) fn validate_constants(&self) -> Result<(), String> {
        check_unit("samuon", "momentum", self.momentum)?;
        check_ns("samuon", self.ns_steps, self.ns_eps)?;
        check_nonneg("samuon", "weight_decay", self.weight_decay)?;
        if !(self.gamma.is_finite() && self.gamma >= 1.0) {
            return Err(format!("samuon: gamma {} is not a finite number of at least 1", self.gamma));
        }
        if self.power_iters == 0 {
            return Err("samuon: power_iters must be at least 1".into());
        }
        if !self.lite && self.rank < 2 {
            return Err(format!("samuon: the full profile needs rank of at least 2, got {}", self.rank));
        }
        Ok(())
    }

    /// The warmup weight `w_t`.
    pub fn warmup_weight(&self, t: u32) -> f64 {
        if self.warmup_steps == 0 {
            return 1.0;
        }
        let x = (f64::from(t) / f64::from(self.warmup_steps)).min(1.0);
        0.5 * (1.0 - (std::f64::consts::PI * x).cos())
    }

    pub(super) fn update(&self, shape: MatrixShape, w: &mut [f32], g: &[f32], state: &mut MatrixState, s: StepScalars) {
        let (rows, cols) = (shape.rows, shape.cols);
        let mu = self.momentum;
        let m = &mut state.slots[0];
        m.iter_mut().zip(g).for_each(|(m, &g)| *m = mu * *m + (1.0 - mu) * g);
        let wt = self.warmup_weight(s.t);
        let gamma_t = 1.0 + (f64::from(self.gamma) - 1.0) * wt;
        let mut o: Vec<f32> = ns(m, shape, self.ns_steps, self.ns_coeffs, self.ns_eps).iter().map(|&x| (gamma_t * f64::from(x)) as f32).collect();
        let seed = self.seed ^ u64::from(s.t).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        // (coefficient, u, v) of each head direction taken back to its scale.
        let heads: Vec<(f64, Vec<f32>, Vec<f32>)> = if self.lite {
            let t = matrix::power_iteration(m, rows, cols, self.power_iters as usize, seed);
            vec![(gamma_t - 1.0, t.u, t.v)]
        } else {
            let k = self.rank;
            let svd = matrix::randomized_svd(m, rows, cols, k, self.oversample, self.power_iters as usize, seed).expect("validated rank");
            (0..k)
                .map(|i| {
                    let target = 1.0 + (f64::from(self.gamma) - 1.0) * ((i + 1) as f64).ln() / (k as f64).ln();
                    let s_t = 1.0 + (target - 1.0) * wt;
                    let u = (0..rows).map(|r| svd.u[r * k + i]).collect();
                    let v = (0..cols).map(|c| svd.v[c * k + i]).collect();
                    (gamma_t - s_t, u, v)
                })
                .collect()
        };
        for (coef, u, v) in &heads {
            for r in 0..rows {
                for c in 0..cols {
                    o[r * cols + c] -= (*coef * f64::from(u[r]) * f64::from(v[c])) as f32;
                }
            }
        }
        let kappa = (rows as f32 / cols as f32).sqrt();
        o.iter_mut().for_each(|x| *x *= kappa);
        apply(w, &o, s.lr, self.weight_decay);
    }
}

/// Which variance normalization [`VarianceAdaptiveMuon`] applies before orthogonalization.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum VarianceVariant {
    /// Muon-NSR: `L / (sqrt(L^2 + gamma Gamma_hat) + eps)`.
    NoiseToSignal { gamma: f32 },
    /// Muon-VS: `L / (sqrt(Gamma_hat) + eps)`.
    VarianceScaled,
}

/// Variance-adaptive Muon (Muon-NSR, Muon-VS). Slots: momentum `M`, variance `Gamma`.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VarianceAdaptiveMuon {
    pub variant: VarianceVariant,
    /// The shared EMA rate `beta`.
    pub beta: f32,
    /// The stabilizer `eps` (not stated by the paper).
    pub eps: f32,
    pub scale: MuonScale,
    #[serde(default = "five")]
    pub ns_steps: u32,
    #[serde(default = "quintic")]
    pub ns_coeffs: [f64; 3],
    #[serde(default = "ns_eps")]
    pub ns_eps: f32,
    #[serde(default)]
    pub weight_decay: f32,
}

impl VarianceAdaptiveMuon {
    pub(super) fn validate(&self) -> Result<(), String> {
        let name = "variance_adaptive_muon";
        if !(self.beta > 0.0 && self.beta < 1.0) {
            return Err(format!("{name}: beta {} is not in (0, 1)", self.beta));
        }
        check_ns(name, self.ns_steps, self.ns_eps)?;
        check_nonneg(name, "eps", self.eps)?;
        check_nonneg(name, "weight_decay", self.weight_decay)?;
        if let VarianceVariant::NoiseToSignal { gamma } = self.variant {
            check_nonneg(name, "gamma", gamma)?;
        }
        Ok(())
    }

    pub(super) fn update(&self, shape: MatrixShape, w: &mut [f32], g: &[f32], state: &mut MatrixState, s: StepScalars) {
        let b = self.beta;
        let (m, rest) = state.slots.split_at_mut(1);
        let (m, gamma) = (&mut m[0], &mut rest[0]);
        for i in 0..g.len() {
            let dev = m[i] - g[i];
            gamma[i] = b * gamma[i] + b * (1.0 - b) * dev * dev;
            m[i] = b * m[i] + (1.0 - b) * g[i];
        }
        let bc = 1.0 - f64::from(b).powi(s.t as i32);
        let look = f64::from(b) / (1.0 - f64::from(b));
        let n: Vec<f32> = (0..g.len())
            .map(|i| {
                let l = f64::from(g[i]) + look * f64::from(m[i]) / bc;
                let gh = f64::from(gamma[i]) / bc;
                let denom = match self.variant {
                    VarianceVariant::NoiseToSignal { gamma } => (l * l + f64::from(gamma) * gh).sqrt(),
                    VarianceVariant::VarianceScaled => gh.sqrt(),
                };
                (l / (denom + f64::from(self.eps))) as f32
            })
            .collect();
        let k = self.scale.factor(shape);
        let d: Vec<f32> = ns(&n, shape, self.ns_steps, self.ns_coeffs, self.ns_eps).iter().map(|o| k * o).collect();
        apply(w, &d, s.lr, self.weight_decay);
    }
}

/// Monarch-Muon over one block-diagonal factor of `blocks` stacked blocks. Slot 0: every block's momentum.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MonarchMuon {
    pub blocks: usize,
    pub momentum: f32,
    pub scale: MuonScale,
    #[serde(default = "five")]
    pub ns_steps: u32,
    #[serde(default = "quintic")]
    pub ns_coeffs: [f64; 3],
    #[serde(default = "ns_eps")]
    pub ns_eps: f32,
    #[serde(default)]
    pub weight_decay: f32,
}

impl MonarchMuon {
    pub(super) fn validate(&self, shape: MatrixShape) -> Result<(), String> {
        self.validate_constants()?;
        if !shape.rows.is_multiple_of(self.blocks) {
            return Err(format!("monarch_muon: {} rows are not {} equal blocks", shape.rows, self.blocks));
        }
        Ok(())
    }

    pub(super) fn validate_constants(&self) -> Result<(), String> {
        check_unit("monarch_muon", "momentum", self.momentum)?;
        check_ns("monarch_muon", self.ns_steps, self.ns_eps)?;
        check_nonneg("monarch_muon", "weight_decay", self.weight_decay)?;
        if self.blocks == 0 {
            return Err("monarch_muon: blocks must be at least 1".into());
        }
        Ok(())
    }

    pub(super) fn update(&self, shape: MatrixShape, w: &mut [f32], g: &[f32], state: &mut MatrixState, s: StepScalars) {
        let block = MatrixShape { rows: shape.rows / self.blocks, cols: shape.cols };
        let n = block.numel();
        let k = self.scale.factor(block);
        let b = self.momentum;
        let m = &mut state.slots[0];
        for j in 0..self.blocks {
            let span = j * n..(j + 1) * n;
            m[span.clone()].iter_mut().zip(&g[span.clone()]).for_each(|(m, &g)| *m = b * *m + (1.0 - b) * g);
            let d: Vec<f32> = ns(&m[span.clone()], block, self.ns_steps, self.ns_coeffs, self.ns_eps).iter().map(|o| k * o).collect();
            apply(&mut w[span], &d, s.lr, self.weight_decay);
        }
    }
}
