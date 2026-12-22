// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pretraining language models with
// fewer tokens through matrix-aware optimizers for its clients. If your team
// needs expertise in second-order and Kronecker-factored optimizers then you can
// procure our services by sending an email to info@swedishembedded.com.

//! Kronecker-factored preconditioners. Each rule's specification, as implemented:
//!
//! **`shampoo/1`** (Gupta, Koren and Singer, arXiv:1802.09568, Algorithm 1 for a matrix). `L_0 = eps I_rows`,
//! `R_0 = eps I_cols`; `L <- L + G G^T`, `R <- R + G^T G`; `W <- W - lr (L^(-1/4) G R^(-1/4) + wd W)`. The inverse
//! roots are taken through the symmetric eigendecomposition in `f64` at every step.
//!
//! **`soap/1`** (Vyas et al., arXiv:2409.11321). `L <- bs L + (1 - bs) G G^T`, `R <- bs R + (1 - bs) G^T G`; at the
//! first step and every `precondition_frequency` steps after it the bases `Q_L`, `Q_R` become the eigenvectors of
//! `L`, `R` (an exact eigendecomposition, not the paper's single QR power step). The first step stops there and
//! leaves the weight unchanged: in the eigenbases of its own gradient's factors that gradient is diagonal, and Adam's
//! first step would divide its rounding noise by itself. From the second step, with `k = t - 1` moment updates: `M <-
//! b1 M + (1 - b1) G` in the weight's own basis; `G' = Q_L^T G Q_R`, `V <- b2 V + (1 - b2) G'^2` in the rotated
//! basis; `N' = (Q_L^T M Q_R / (1 - b1^k)) / (sqrt(V / (1 - b2^k)) + eps)`; `W <- W - lr (Q_L N' Q_R^T + wd W)`. `V` is
//! not rotated when the bases change.

use optim::rule::StepScalars;

use super::{apply, MatrixShape, MatrixState};
use crate::hostmath::matrix::{matmul, matmul_nt, matmul_tn};

/// `a += eps I` for an `n x n` matrix.
pub(super) fn add_identity(a: &mut [f32], n: usize, eps: f32) {
    (0..n).for_each(|i| a[i * n + i] += eps);
}

/// The symmetric eigendecomposition of an `n x n` f32 matrix in f64: eigenvalues ascending, eigenvectors as rows.
fn eigen(a: &[f32], n: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let a: Vec<f64> = a.iter().map(|&x| f64::from(x)).collect();
    crate::eigen::symmetric_eigen(&a, n)
}

/// `a^(-1/root)` of a symmetric positive-definite `n x n` matrix.
fn inverse_root(a: &[f32], n: usize, root: f64) -> Vec<f64> {
    let (values, vectors) = eigen(a, n);
    let mut out = vec![0f64; n * n];
    for (l, v) in values.iter().zip(&vectors) {
        let f = l.max(f64::MIN_POSITIVE).powf(-1.0 / root);
        for i in 0..n {
            for j in 0..n {
                out[i * n + j] += f * v[i] * v[j];
            }
        }
    }
    out
}

fn check_rate(rule: &str, field: &str, v: f32) -> Result<(), String> {
    if !(0.0..1.0).contains(&v) {
        return Err(format!("{rule}: {field} {v} is not in [0, 1)"));
    }
    Ok(())
}

/// Shampoo for one matrix. Slots: `L` (`rows^2`), `R` (`cols^2`).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shampoo {
    /// The initial diagonal `eps` of both factors.
    pub epsilon: f32,
    #[serde(default)]
    pub weight_decay: f32,
}

impl Shampoo {
    pub(super) fn validate(&self) -> Result<(), String> {
        if !(self.epsilon.is_finite() && self.epsilon > 0.0) {
            return Err(format!("shampoo: epsilon {} is not a finite positive number", self.epsilon));
        }
        if !(self.weight_decay.is_finite() && self.weight_decay >= 0.0) {
            return Err(format!("shampoo: weight_decay {} is not a finite non-negative number", self.weight_decay));
        }
        Ok(())
    }

    pub(super) fn update(&self, shape: MatrixShape, w: &mut [f32], g: &[f32], state: &mut MatrixState, s: StepScalars) {
        let (r, c) = (shape.rows, shape.cols);
        let ggt = matmul_nt(g, g, r, c, r);
        let gtg = matmul_tn(g, g, r, c, c);
        state.slots[0].iter_mut().zip(&ggt).for_each(|(l, x)| *l += x);
        state.slots[1].iter_mut().zip(&gtg).for_each(|(l, x)| *l += x);
        let left = inverse_root(&state.slots[0], r, 4.0);
        let right = inverse_root(&state.slots[1], c, 4.0);
        let g64: Vec<f64> = g.iter().map(|&x| f64::from(x)).collect();
        let p = matmul(&matmul(&left, &g64, r, r, c), &right, r, c, c);
        let d: Vec<f32> = p.iter().map(|&x| x as f32).collect();
        apply(w, &d, s.lr, self.weight_decay);
    }
}

/// SOAP for one matrix. Slots: `M` (`n`), `V` (`n`), `L` (`rows^2`), `R` (`cols^2`), `Q_L` (`rows^2`), `Q_R`
/// (`cols^2`); a basis holds its eigenvectors as columns, ascending in eigenvalue.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Soap {
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    /// The EMA rate of the Kronecker factors.
    pub shampoo_beta: f32,
    /// Steps between basis recomputations (at least 1).
    pub precondition_frequency: u32,
    #[serde(default)]
    pub weight_decay: f32,
}

impl Soap {
    pub(super) fn validate(&self) -> Result<(), String> {
        check_rate("soap", "beta1", self.beta1)?;
        check_rate("soap", "beta2", self.beta2)?;
        check_rate("soap", "shampoo_beta", self.shampoo_beta)?;
        if self.precondition_frequency == 0 {
            return Err("soap: precondition_frequency must be at least 1".into());
        }
        if !(self.eps.is_finite() && self.eps >= 0.0 && self.weight_decay.is_finite() && self.weight_decay >= 0.0) {
            return Err(format!("soap: eps {} and weight_decay {} must be finite non-negative numbers", self.eps, self.weight_decay));
        }
        Ok(())
    }

    pub(super) fn update(&self, shape: MatrixShape, w: &mut [f32], g: &[f32], state: &mut MatrixState, s: StepScalars) {
        let (r, c) = (shape.rows, shape.cols);
        let bs = self.shampoo_beta;
        let ggt = matmul_nt(g, g, r, c, r);
        let gtg = matmul_tn(g, g, r, c, c);
        let [m, v, l, rf, ql, qr] = &mut state.slots[..] else { unreachable!("soap keeps six slots") };
        l.iter_mut().zip(&ggt).for_each(|(a, x)| *a = bs * *a + (1.0 - bs) * x);
        rf.iter_mut().zip(&gtg).for_each(|(a, x)| *a = bs * *a + (1.0 - bs) * x);
        if (s.t - 1).is_multiple_of(self.precondition_frequency) {
            for (basis, factor, n) in [(&mut *ql, &*l, r), (&mut *qr, &*rf, c)] {
                let (_, vectors) = eigen(factor, n);
                for (j, vec) in vectors.iter().enumerate() {
                    for i in 0..n {
                        basis[i * n + j] = vec[i] as f32;
                    }
                }
            }
        }
        if s.t == 1 {
            return;
        }
        let k = (s.t - 1) as i32;
        let b1 = self.beta1;
        m.iter_mut().zip(g).for_each(|(m, &g)| *m = b1 * *m + (1.0 - b1) * g);
        let rotate = |x: &[f32]| matmul(&matmul_tn(ql, x, r, r, c), qr, r, c, c);
        let g_rot = rotate(g);
        let b2 = self.beta2;
        v.iter_mut().zip(&g_rot).for_each(|(v, &x)| *v = b2 * *v + (1.0 - b2) * x * x);
        let (bc1, bc2) = (1.0 - f64::from(b1).powi(k), 1.0 - f64::from(b2).powi(k));
        let n_rot: Vec<f32> = rotate(m).iter().zip(v.iter()).map(|(&mr, &v)| ((f64::from(mr) / bc1) / ((f64::from(v) / bc2).sqrt() + f64::from(self.eps))) as f32).collect();
        let d = matmul_nt(&matmul(ql, &n_rot, r, r, c), qr, r, c, c);
        apply(w, &d, s.lr, self.weight_decay);
    }
}
