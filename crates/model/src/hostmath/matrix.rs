// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for shape-aware optimizers that train
// large models on less data for its clients. If your team needs expertise in the
// numerical linear algebra behind matrix optimizers then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The reference matrix operations the shape-aware optimizers run on: dense
//! products, Newton-Schulz orthogonalization, the polar factor, power
//! iteration, the spectral norm, a randomized low-rank SVD and the effective
//! rank of a spectrum.
//!
//! Every operation is generic over [`Fp`]: the optimizers run them in `f32`,
//! and the tests run the same code in `f64` against `crate::eigen`'s
//! eigendecomposition, which none of these call except the small `l x l`
//! eigenproblem inside [`randomized_svd`] (the step of the randomized SVD that
//! is an eigendecomposition by definition).
//!
//! Matrices are row-major. A `[rows, cols]` matrix with `rows > cols` is
//! orthogonalized through its transpose, so the Gram matrix every iteration
//! forms is always the small side (`min(rows, cols)` squared).

use super::scalar::Fp;

/// Muon's quintic Newton-Schulz coefficients `(a, b, c)` of `X <- a X + (b A + c A^2) X`, `A = X X^T`: the widely
/// published reference values, tuned so five iterations map every singular value of a Frobenius-normalized matrix
/// into roughly `[0.7, 1.2]` rather than converging to 1.
pub const NEWTON_SCHULZ_QUINTIC: [f64; 3] = [3.4445, -4.7750, 2.0315];

/// The cubic Newton-Schulz iteration `X <- 1.5 X - 0.5 X X^T X`, which converges quadratically to the polar factor
/// for singular values in `(0, sqrt(3))`.
pub const NEWTON_SCHULZ_CUBIC: [f64; 3] = [1.5, -0.5, 0.0];

/// `a [m, k] @ b [k, n]`, rows in parallel for `f32`.
pub fn matmul<T: Fp>(a: &[T], b: &[T], m: usize, k: usize, n: usize) -> Vec<T> {
    debug_assert_eq!((a.len(), b.len()), (m * k, k * n));
    rows_of(m, n, |i, row| {
        let ai = &a[i * k..(i + 1) * k];
        for (p, &x) in ai.iter().enumerate() {
            for (o, &y) in row.iter_mut().zip(&b[p * n..(p + 1) * n]) {
                *o += x * y;
            }
        }
    })
}

/// `a [m, k] @ b[n, k]^T`: every row of `a` against every row of `b`.
pub fn matmul_nt<T: Fp>(a: &[T], b: &[T], m: usize, k: usize, n: usize) -> Vec<T> {
    debug_assert_eq!((a.len(), b.len()), (m * k, n * k));
    rows_of(m, n, |i, row| {
        let ai = &a[i * k..(i + 1) * k];
        for (j, o) in row.iter_mut().enumerate() {
            *o = ai.iter().zip(&b[j * k..(j + 1) * k]).map(|(&x, &y)| x * y).sum();
        }
    })
}

/// `a[k, m]^T @ b [k, n]`.
pub fn matmul_tn<T: Fp>(a: &[T], b: &[T], k: usize, m: usize, n: usize) -> Vec<T> {
    matmul(&transpose(a, k, m), b, m, k, n)
}

/// The transpose of `a` (`[rows, cols]` to `[cols, rows]`).
pub fn transpose<T: Fp>(a: &[T], rows: usize, cols: usize) -> Vec<T> {
    debug_assert_eq!(a.len(), rows * cols);
    let mut t = vec![T::ZERO; a.len()];
    for i in 0..rows {
        for j in 0..cols {
            t[j * rows + i] = a[i * cols + j];
        }
    }
    t
}

/// The Frobenius norm, accumulated in `f64`.
pub fn frobenius<T: Fp>(a: &[T]) -> f64 {
    a.iter().map(|x| x.to_f64() * x.to_f64()).sum::<f64>().sqrt()
}

/// The Frobenius inner product `<a, b>`, accumulated in `f64`.
pub fn frobenius_dot<T: Fp>(a: &[T], b: &[T]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x.to_f64() * y.to_f64()).sum()
}

/// `m` rows of `n` zeros filled by `fill(row_index, row)`, in parallel for `f32` (the host pool) and serially for the
/// oracle-sized `f64`.
fn rows_of<T: Fp>(m: usize, n: usize, fill: impl Fn(usize, &mut [T]) + Sync) -> Vec<T> {
    let mut out = vec![T::ZERO; m * n];
    if n == 0 {
        return out;
    }
    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
        backend_cpu::par::chunks_mut(&mut out, n, |i, row| fill(i, row));
    } else {
        out.chunks_mut(n).enumerate().for_each(|(i, row)| fill(i, row));
    }
    out
}

/// One Newton-Schulz step `X <- a X + (b A + c A^2) X`, `A = X X^T`, on a short-wide `x` (`[r, c]`, `r <= c`).
fn newton_schulz_step<T: Fp>(x: &[T], r: usize, c: usize, [a, b, cc]: [f64; 3]) -> Vec<T> {
    let gram = matmul_nt(x, x, r, c, r);
    let mut poly: Vec<T> = gram.iter().map(|&g| T::from_f64(b) * g).collect();
    if cc != 0.0 {
        let gram2 = matmul(&gram, &gram, r, r, r);
        poly.iter_mut().zip(&gram2).for_each(|(p, &g2)| *p += T::from_f64(cc) * g2);
    }
    let px = matmul(&poly, x, r, r, c);
    x.iter().zip(&px).map(|(&xi, &pi)| T::from_f64(a) * xi + pi).collect()
}

/// `g` (`[rows, cols]`) as a short-wide working matrix: transposed when it is tall. Returns the matrix and its
/// `(short, long)` dimensions.
fn short_wide<T: Fp>(g: &[T], rows: usize, cols: usize) -> (Vec<T>, usize, usize, bool) {
    if rows > cols {
        (transpose(g, rows, cols), cols, rows, true)
    } else {
        (g.to_vec(), rows, cols, false)
    }
}

/// Undo [`short_wide`].
fn restore_shape<T: Fp>(x: Vec<T>, r: usize, c: usize, transposed: bool) -> Vec<T> {
    if transposed {
        transpose(&x, r, c)
    } else {
        x
    }
}

/// `steps` Newton-Schulz iterations with `coeffs` on `g` (`[rows, cols]`) after dividing it by its Frobenius norm plus
/// `eps`: Muon's approximate orthogonalization with [`NEWTON_SCHULZ_QUINTIC`]. A zero matrix stays zero.
pub fn newton_schulz<T: Fp>(g: &[T], rows: usize, cols: usize, steps: usize, coeffs: [f64; 3], eps: f64) -> Vec<T> {
    assert_eq!(g.len(), rows * cols, "newton_schulz: {} values for a {rows} x {cols} matrix", g.len());
    let (mut x, r, c, transposed) = short_wide(g, rows, cols);
    let inv = T::from_f64(1.0 / (frobenius(&x) + eps));
    x.iter_mut().for_each(|v| *v *= inv);
    for _ in 0..steps {
        x = newton_schulz_step(&x, r, c, coeffs);
    }
    restore_shape(x, r, c, transposed)
}

/// The polar factor `U V^T` of `a = U S V^T` (`[rows, cols]`): the cubic Newton-Schulz iteration from the
/// Frobenius-normalized matrix, run until an iteration moves the iterate by at most `tol` (Frobenius) or refused after
/// `max_iters`. Zero singular values stay zero, so a rank-deficient `a` gives the partial isometry on its range.
pub fn polar_factor<T: Fp>(a: &[T], rows: usize, cols: usize, tol: f64, max_iters: usize) -> Result<Vec<T>, String> {
    if a.len() != rows * cols {
        return Err(format!("polar_factor: {} values for a {rows} x {cols} matrix", a.len()));
    }
    let norm = frobenius(a);
    if norm == 0.0 || !norm.is_finite() {
        return Err(format!("polar_factor: the matrix has Frobenius norm {norm}"));
    }
    let (mut x, r, c, transposed) = short_wide(a, rows, cols);
    let inv = T::from_f64(1.0 / norm);
    x.iter_mut().for_each(|v| *v *= inv);
    for _ in 0..max_iters {
        let next = newton_schulz_step(&x, r, c, NEWTON_SCHULZ_CUBIC);
        let moved = next.iter().zip(&x).map(|(p, q)| (p.to_f64() - q.to_f64()).powi(2)).sum::<f64>().sqrt();
        x = next;
        if moved <= tol {
            return Ok(restore_shape(x, r, c, transposed));
        }
    }
    Err(format!("polar_factor: no convergence to {tol:e} in {max_iters} iterations (an ill-conditioned matrix)"))
}

/// The leading singular triple `(sigma, u, v)` of a matrix: `a v = sigma u`, `u` and `v` unit vectors.
#[derive(Clone, Debug, PartialEq)]
pub struct SingularTriple<T> {
    pub sigma: f64,
    pub u: Vec<T>,
    pub v: Vec<T>,
}

fn normalized<T: Fp>(v: &mut [T]) -> f64 {
    let n = frobenius(v);
    if n > 0.0 {
        let inv = T::from_f64(1.0 / n);
        v.iter_mut().for_each(|x| *x *= inv);
    }
    n
}

/// `iters` rounds of power iteration on `a` (`[rows, cols]`) from a seeded Gaussian start: `u = a v / |a v|`,
/// `v = a^T u / |a^T u|`, `sigma = |a^T u|`. The error in `sigma` shrinks as `(sigma_2 / sigma_1)^(2 iters)`.
pub fn power_iteration<T: Fp>(a: &[T], rows: usize, cols: usize, iters: usize, seed: u64) -> SingularTriple<T> {
    assert_eq!(a.len(), rows * cols, "power_iteration: {} values for a {rows} x {cols} matrix", a.len());
    let mut v: Vec<T> = super::gaussian(cols, seed).into_iter().map(|x| T::from_f64(f64::from(x))).collect();
    normalized(&mut v);
    let mut u = vec![T::ZERO; rows];
    let mut sigma = 0.0;
    for _ in 0..iters.max(1) {
        u = matmul(a, &v, rows, cols, 1);
        normalized(&mut u);
        v = matmul_tn(a, &u, rows, cols, 1);
        sigma = normalized(&mut v);
    }
    SingularTriple { sigma, u, v }
}

/// The largest singular value of `a` by [`power_iteration`].
pub fn spectral_norm<T: Fp>(a: &[T], rows: usize, cols: usize, iters: usize, seed: u64) -> f64 {
    power_iteration(a, rows, cols, iters, seed).sigma
}

/// A rank-`k` truncated SVD `a ~ u diag(s) v^T`: `u` is `[rows, k]`, `v` is `[cols, k]`, `s` descending.
#[derive(Clone, Debug, PartialEq)]
pub struct LowRankSvd<T> {
    pub u: Vec<T>,
    pub s: Vec<f64>,
    pub v: Vec<T>,
    pub rank: usize,
}

/// The randomized SVD (Halko, Martinsson and Tropp, 2011): a seeded Gaussian sketch of `rank + oversample` columns,
/// `power_iters` rounds of subspace iteration (each re-orthonormalized), an orthonormal basis `Q` of the range (a
/// rank-deficient sketch keeps zero columns), then the exact SVD of the small `Q^T a` through the eigendecomposition of its Gram matrix.
pub fn randomized_svd<T: Fp>(a: &[T], rows: usize, cols: usize, rank: usize, oversample: usize, power_iters: usize, seed: u64) -> Result<LowRankSvd<T>, String> {
    let l = rank + oversample;
    if a.len() != rows * cols {
        return Err(format!("randomized_svd: {} values for a {rows} x {cols} matrix", a.len()));
    }
    if rank == 0 || l > rows.min(cols) {
        return Err(format!("randomized_svd: rank {rank} plus oversampling {oversample} must be within 1 ..= {} for a {rows} x {cols} matrix", rows.min(cols)));
    }
    let omega: Vec<T> = super::gaussian(cols * l, seed).into_iter().map(|x| T::from_f64(f64::from(x))).collect();
    let mut q = super::range_basis(&matmul(a, &omega, rows, cols, l), rows, l)?;
    for _ in 0..power_iters {
        let z = super::range_basis(&matmul_tn(a, &q, rows, cols, l), cols, l)?;
        q = super::range_basis(&matmul(a, &z, rows, cols, l), rows, l)?;
    }
    // B = Q^T a [l, cols]; B B^T = W diag(s^2) W^T.
    let b = matmul_tn(&q, a, rows, l, cols);
    let gram: Vec<f64> = matmul_nt(&b, &b, l, cols, l).iter().map(|g| g.to_f64()).collect();
    let (values, vectors) = crate::eigen::symmetric_eigen(&gram, l);
    let mut u = vec![T::ZERO; rows * rank];
    let mut v = vec![T::ZERO; cols * rank];
    let mut s = Vec::with_capacity(rank);
    for j in 0..rank {
        let idx = l - 1 - j;
        let sigma = values[idx].max(0.0).sqrt();
        let w = &vectors[idx];
        for i in 0..rows {
            u[i * rank + j] = T::from_f64((0..l).map(|p| q[i * l + p].to_f64() * w[p]).sum());
        }
        if sigma > 0.0 {
            for c in 0..cols {
                v[c * rank + j] = T::from_f64((0..l).map(|p| b[p * cols + c].to_f64() * w[p]).sum::<f64>() / sigma);
            }
        }
        s.push(sigma);
    }
    Ok(LowRankSvd { u, s, v, rank })
}

/// The effective rank of a spectrum (Roy and Vetterli, 2007): `exp` of the entropy of the singular values normalized
/// to sum to one. `n` equal values give `n`, a single non-zero value gives 1, and an all-zero spectrum gives 0.
pub fn effective_rank(singular_values: &[f64]) -> f64 {
    let total: f64 = singular_values.iter().map(|s| s.abs()).sum();
    if total == 0.0 || !total.is_finite() {
        return 0.0;
    }
    let entropy: f64 = singular_values.iter().map(|s| s.abs() / total).filter(|&p| p > 0.0).map(|p| -p * p.ln()).sum();
    entropy.exp()
}

#[cfg(test)]
mod tests {
    use super::*;
    use data::rng::Lcg;

    fn random(rows: usize, cols: usize, seed: u64) -> Vec<f64> {
        let mut rng = Lcg::new(seed);
        (0..rows * cols).map(|_| f64::from(rng.signed())).collect()
    }

    /// The singular values of `a` from `crate::eigen` on `a^T a`, descending.
    fn singular_values(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
        let (values, _) = crate::eigen::symmetric_eigen(&matmul_tn(a, a, rows, cols, cols), cols);
        values.iter().rev().map(|l| l.max(0.0).sqrt()).collect()
    }

    /// `a (a^T a)^(-1/2)` through `crate::eigen`: the polar factor of a full-column-rank `a`.
    fn polar_by_eigen(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
        let (values, vectors) = crate::eigen::symmetric_eigen(&matmul_tn(a, a, rows, cols, cols), cols);
        let mut inv_sqrt = vec![0f64; cols * cols];
        for (l, v) in values.iter().zip(&vectors) {
            for i in 0..cols {
                for j in 0..cols {
                    inv_sqrt[i * cols + j] += v[i] * v[j] / l.sqrt();
                }
            }
        }
        matmul(a, &inv_sqrt, rows, cols, cols)
    }

    fn max_diff(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
    }

    /// Spec: the polar factor of a full-rank matrix, tall or wide, is `a (a^T a)^(-1/2)` as `crate::eigen` computes it.
    #[test]
    fn polar_factor_matches_the_eigendecomposition() {
        for (rows, cols, seed) in [(9usize, 5usize, 1u64), (5, 9, 2), (6, 6, 3)] {
            let a = random(rows, cols, seed);
            let got = polar_factor(&a, rows, cols, 1e-14, 200).unwrap();
            let want = if rows >= cols { polar_by_eigen(&a, rows, cols) } else { transpose(&polar_by_eigen(&transpose(&a, rows, cols), cols, rows), cols, rows) };
            assert!(max_diff(&got, &want) < 1e-10, "{rows}x{cols}: polar factor off by {}", max_diff(&got, &want));
        }
    }

    /// Spec: five quintic Newton-Schulz steps leave the singular directions of `g` and map every singular value into
    /// the band the coefficients were tuned for; a tall matrix is orthogonalized as its transpose.
    #[test]
    fn quintic_newton_schulz_lands_singular_values_in_its_band() {
        let (rows, cols) = (12usize, 7usize);
        let g = random(rows, cols, 7);
        let o = newton_schulz(&g, rows, cols, 5, NEWTON_SCHULZ_QUINTIC, 1e-7);
        let sv = singular_values(&o, rows, cols);
        assert!(sv.iter().all(|&s| (0.6..=1.25).contains(&s)), "singular values {sv:?}");
        // Same left/right singular directions as the polar factor: o^T polar is symmetric positive definite.
        let p = polar_factor(&g, rows, cols, 1e-14, 200).unwrap();
        let m = matmul_tn(&o, &p, rows, cols, cols);
        assert!(max_diff(&m, &transpose(&m, cols, cols)) < 1e-9);
        let t = newton_schulz(&transpose(&g, rows, cols), cols, rows, 5, NEWTON_SCHULZ_QUINTIC, 1e-7);
        assert!(max_diff(&transpose(&t, cols, rows), &o) < 1e-12);
        // The f32 instantiation tracks the f64 one to f32 rounding.
        let g32: Vec<f32> = g.iter().map(|&x| x as f32).collect();
        let o32 = newton_schulz(&g32, rows, cols, 5, NEWTON_SCHULZ_QUINTIC, 1e-7);
        let d = o32.iter().zip(&o).map(|(&x, &y)| (f64::from(x) - y).abs()).fold(0.0, f64::max);
        assert!(d < 1e-5, "f32 Newton-Schulz off by {d}");
    }

    /// Spec: power iteration's sigma is the largest singular value from `crate::eigen`, and `a v = sigma u`.
    #[test]
    fn spectral_norm_and_power_iteration_match_the_eigendecomposition() {
        let (rows, cols) = (10usize, 6usize);
        let a = random(rows, cols, 11);
        let want = singular_values(&a, rows, cols)[0];
        let t = power_iteration(&a, rows, cols, 200, 5);
        assert!((t.sigma - want).abs() < 1e-10 * want, "{} vs {want}", t.sigma);
        let av = matmul(&a, &t.v, rows, cols, 1);
        assert!(max_diff(&av, &t.u.iter().map(|x| x * t.sigma).collect::<Vec<_>>()) < 1e-9);
        assert!((spectral_norm(&a, rows, cols, 200, 9) - want).abs() < 1e-10 * want);
    }

    /// Spec: the randomized SVD of an exactly rank-3 matrix recovers its singular values (as `crate::eigen` gives them)
    /// and reconstructs it; on a full-rank matrix with power iterations the leading values agree closely.
    #[test]
    fn randomized_svd_recovers_a_low_rank_matrix() {
        let (rows, cols, r) = (14usize, 11usize, 3usize);
        let a = matmul(&random(rows, r, 21), &random(r, cols, 22), rows, r, cols);
        let svd = randomized_svd(&a, rows, cols, r, 2, 1, 4).unwrap();
        let want = singular_values(&a, rows, cols);
        assert!(max_diff(&svd.s, &want[..r]) < 1e-10, "{:?} vs {:?}", svd.s, &want[..r]);
        let us: Vec<f64> = (0..rows * r).map(|i| svd.u[i] * svd.s[i % r]).collect();
        let rebuilt = matmul_nt(&us, &svd.v, rows, r, cols);
        assert!(max_diff(&rebuilt, &a) < 1e-10);
        let full = random(rows, cols, 23);
        let svd = randomized_svd(&full, rows, cols, 2, 4, 6, 8).unwrap();
        let want = singular_values(&full, rows, cols);
        assert!(max_diff(&svd.s, &want[..2]) < 1e-6 * want[0], "{:?} vs {:?}", svd.s, &want[..2]);
        assert!(randomized_svd(&full, rows, cols, 9, 3, 0, 1).is_err(), "rank plus oversampling past the short side is refused");
    }

    /// Spec: the effective rank of `n` equal singular values is `n`, of one is 1, of none is 0.
    #[test]
    fn effective_rank_counts_equal_directions() {
        assert!((effective_rank(&[2.0; 5]) - 5.0).abs() < 1e-12);
        assert!((effective_rank(&[3.0, 0.0, 0.0]) - 1.0).abs() < 1e-12);
        assert_eq!(effective_rank(&[0.0, 0.0]), 0.0);
        let mixed = effective_rank(&[4.0, 1.0, 1.0]);
        assert!(mixed > 1.0 && mixed < 3.0);
    }
}
