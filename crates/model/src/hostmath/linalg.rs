// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for numerically sound host-side
// linear algebra in machine-learning pipelines for its clients. If your team
// needs expertise in solving large symmetric systems reliably then you can
// procure our services by sending an email to info@swedishembedded.com.

//! Dense symmetric positive-definite systems in `f64`: the Cholesky
//! factorization `A = L Lᵀ` and the triangular solves that use it.
//!
//! What needs it: a second-moment matrix of a model's activations is
//! symmetric positive semi-definite and as wide as a layer (thousands), and
//! the questions asked of it (a Mahalanobis distance, a preservation-weighted
//! least-squares edit) are solves against it, never an explicit inverse. The
//! factorization is the left-looking (row) form, `n³/3` multiply-adds, with
//! the rows below each pivot computed in parallel; the solves take the right
//! hand sides as rows (`[m, n]`, one system per row) and solve them in
//! parallel.
//!
//! Every matrix is row-major. A factor is the lower triangle of an `n × n`
//! buffer; the strict upper triangle is zero.

/// Why a factorization failed: the pivot at `row` was not positive and finite,
/// so the matrix (with whatever ridge the caller added) is not positive
/// definite to working precision.
#[derive(Clone, Debug, PartialEq)]
pub struct NotPositiveDefinite {
    pub row: usize,
    pub pivot: f64,
}

impl std::fmt::Display for NotPositiveDefinite {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the matrix is not positive definite: pivot {} at row {} (add a ridge, or the system is singular)", self.pivot, self.row)
    }
}

impl std::error::Error for NotPositiveDefinite {}

/// Run `f(i, row)` over consecutive `row_len`-wide rows of `buf`, in parallel
/// where the host has threads to spare.
fn rows_par(buf: &mut [f64], row_len: usize, work_per_row: usize, f: impl Fn(usize, &mut [f64]) + Sync) {
    #[cfg(not(target_arch = "wasm32"))]
    backend_cpu::par::items_mut(buf, row_len, work_per_row, f);
    #[cfg(target_arch = "wasm32")]
    {
        let _ = work_per_row;
        buf.chunks_mut(row_len).enumerate().for_each(|(i, row)| f(i, row));
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The lower Cholesky factor of the `n × n` symmetric matrix `a` (only its
/// lower triangle is read) with `ridge` added to the diagonal.
pub fn cholesky(a: &[f64], n: usize, ridge: f64) -> Result<Vec<f64>, NotPositiveDefinite> {
    assert_eq!(a.len(), n * n, "cholesky: a {n} x {n} matrix holds {} values, not {}", n * n, a.len());
    let mut l = vec![0.0f64; n * n];
    for j in 0..n {
        let (head, tail) = l.split_at_mut((j + 1) * n);
        let row_j = &mut head[j * n..(j + 1) * n];
        let pivot = a[j * n + j] + ridge - dot(&row_j[..j], &row_j[..j]);
        if !(pivot > 0.0 && pivot.is_finite()) {
            return Err(NotPositiveDefinite { row: j, pivot });
        }
        let diag = pivot.sqrt();
        row_j[j] = diag;
        let row_j = &row_j[..j];
        rows_par(tail, n, j + 1, |k, row_i| {
            let i = j + 1 + k;
            row_i[j] = (a[i * n + j] - dot(&row_i[..j], row_j)) / diag;
        });
    }
    Ok(l)
}

/// Solve `L Lᵀ x = b` for every row `b` of `rhs` (`[m, n]`) in place, `l` the
/// factor [`cholesky`] returned.
pub fn cholesky_solve_rows(l: &[f64], n: usize, rhs: &mut [f64]) {
    assert_eq!(l.len(), n * n, "cholesky_solve_rows: the factor is not {n} x {n}");
    assert_eq!(rhs.len() % n.max(1), 0, "cholesky_solve_rows: the right-hand sides are not whole rows of {n}");
    if n == 0 {
        return;
    }
    rows_par(rhs, n, n * n, |_, x| {
        // L y = b, by rows of L.
        for i in 0..n {
            let li = &l[i * n..i * n + i];
            x[i] = (x[i] - dot(li, &x[..i])) / l[i * n + i];
        }
        // Lᵀ x = y: column i of Lᵀ is row i of L, so walk rows backwards and
        // retire each solved unknown from the rows above it.
        for i in (0..n).rev() {
            x[i] /= l[i * n + i];
            let xi = x[i];
            let li = &l[i * n..i * n + i];
            for (xk, lik) in x[..i].iter_mut().zip(li) {
                *xk -= lik * xi;
            }
        }
    });
}

/// `min / max` of the factor's squared diagonal: a cheap lower bound on the
/// reciprocal condition number of `L Lᵀ` (the true value is at most this),
/// what a report states so an ill-conditioned solve is visible.
pub fn reciprocal_condition_bound(l: &[f64], n: usize) -> f64 {
    let diag = (0..n).map(|i| l[i * n + i] * l[i * n + i]);
    let (lo, hi) = diag.fold((f64::INFINITY, 0.0f64), |(lo, hi), v| (lo.min(v), hi.max(v)));
    if n == 0 || hi == 0.0 {
        return 0.0;
    }
    lo / hi
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `M Mᵀ + n I` for a deterministic `M`: symmetric positive definite.
    fn spd(n: usize, seed: u64) -> Vec<f64> {
        let m: Vec<f64> = crate::hostmath::randn(n * n, seed).into_iter().map(f64::from).collect();
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] = dot(&m[i * n..(i + 1) * n], &m[j * n..(j + 1) * n]) + if i == j { n as f64 } else { 0.0 };
            }
        }
        a
    }

    #[test]
    fn the_factor_reproduces_the_matrix() {
        let n = 37;
        let a = spd(n, 1);
        let l = cholesky(&a, n, 0.0).unwrap();
        for i in 0..n {
            for j in 0..n {
                let got = dot(&l[i * n..i * n + n], &l[j * n..j * n + n]);
                assert!((got - a[i * n + j]).abs() < 1e-9 * a[i * n + i].abs(), "({i}, {j}): {got} vs {}", a[i * n + j]);
            }
            assert!(l[i * n + i + 1..(i + 1) * n].iter().all(|&v| v == 0.0), "row {i} has an upper entry");
        }
    }

    #[test]
    fn solving_rows_inverts_the_product() {
        let n = 29;
        let a = spd(n, 2);
        let l = cholesky(&a, n, 0.0).unwrap();
        let want: Vec<f64> = crate::hostmath::randn(3 * n, 3).into_iter().map(f64::from).collect();
        // b = A x for three x, then solve back.
        let mut b: Vec<f64> = want.chunks(n).flat_map(|x| (0..n).map(move |i| (i, x))).map(|(i, x)| dot(&a[i * n..(i + 1) * n], x)).collect();
        cholesky_solve_rows(&l, n, &mut b);
        for (got, want) in b.iter().zip(&want) {
            assert!((got - want).abs() < 1e-9, "{got} vs {want}");
        }
    }

    #[test]
    fn a_singular_matrix_is_refused_and_a_ridge_repairs_it() {
        // Rank one: v vᵀ.
        let v = [1.0, 2.0, 3.0];
        let a: Vec<f64> = (0..9).map(|k| v[k / 3] * v[k % 3]).collect();
        let err = cholesky(&a, 3, 0.0).unwrap_err();
        assert_eq!(err.row, 1, "the second pivot is the first that vanishes");
        let l = cholesky(&a, 3, 1e-6).unwrap();
        assert!(reciprocal_condition_bound(&l, 3) < 1e-5, "a near-singular system reads as ill conditioned");
    }
}
