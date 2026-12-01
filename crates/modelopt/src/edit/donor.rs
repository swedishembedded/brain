// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements transfer of fine-tuned capabilities between
// models of one lineage for its clients. If your team needs expertise in
// packaging what a fine-tune learned as a small, composable patch, you can
// procure our services by sending an email to info@swedishembedded.com.

//! What a fine-tuned donor learned, as a low-rank patch over its base: for
//! each linear, the difference `dW = W_donor - W_base` compressed to rank `r`
//! as `B A` (scale 1, the adapter shape an edit also leaves).
//!
//! The compression is the randomized range finder: `Y = (dW dW^T)^q dW G` for
//! a Gaussian `G` of `r + oversample` columns, `Q` an orthonormal basis of `Y`
//! (modified Gram-Schmidt, twice), then the small matrix `Q^T dW`'s leading
//! directions by the symmetric eigendecomposition of its Gram. With `q` power
//! iterations the basis tracks the leading singular subspace closely even
//! when the spectrum decays slowly. The share of `||dW||_F^2` the rank-`r`
//! patch keeps is reported, so a too-small rank is visible, not silent.

/// One linear's compressed difference.
#[derive(Clone, Debug)]
pub struct Patch {
    /// `[rank, in]`, row-major.
    pub a: Vec<f32>,
    /// `[out, rank]`, row-major.
    pub b: Vec<f32>,
    pub rank: usize,
    /// `||B A||_F^2 / ||dW||_F^2`: the share of the difference kept.
    pub energy_kept: f64,
    /// `||dW||_F / ||W_base||_F`.
    pub relative_change: f64,
}

/// Orthonormalize the columns of `y` (`[rows, cols]`, row-major) in place:
/// modified Gram-Schmidt, run twice for orthogonality to working precision.
/// A column that is (numerically) dependent on the earlier ones becomes zero.
fn orthonormalize(y: &mut [f64], rows: usize, cols: usize) {
    for _ in 0..2 {
        for j in 0..cols {
            for k in 0..j {
                let dot: f64 = (0..rows).map(|i| y[i * cols + j] * y[i * cols + k]).sum();
                (0..rows).for_each(|i| y[i * cols + j] -= dot * y[i * cols + k]);
            }
            let norm = (0..rows).map(|i| y[i * cols + j].powi(2)).sum::<f64>().sqrt();
            let inv = if norm > 1e-12 { 1.0 / norm } else { 0.0 };
            (0..rows).for_each(|i| y[i * cols + j] *= inv);
        }
    }
}

/// `d [out, in] * m [in, cols]`.
fn mul(d: &[f64], out: usize, inn: usize, m: &[f64], cols: usize) -> Vec<f64> {
    let mut r = vec![0.0f64; out * cols];
    #[cfg(not(target_arch = "wasm32"))]
    backend_cpu::par::items_mut(&mut r, cols, inn * cols, |o, row| {
        for (k, &dk) in d[o * inn..(o + 1) * inn].iter().enumerate() {
            if dk != 0.0 {
                row.iter_mut().zip(&m[k * cols..(k + 1) * cols]).for_each(|(v, &x)| *v += dk * x);
            }
        }
    });
    #[cfg(target_arch = "wasm32")]
    for o in 0..out {
        for k in 0..inn {
            let dk = d[o * inn + k];
            for c in 0..cols {
                r[o * cols + c] += dk * m[k * cols + c];
            }
        }
    }
    r
}

/// `d^T [in, out] * m [out, cols]`.
fn mul_t(d: &[f64], out: usize, inn: usize, m: &[f64], cols: usize) -> Vec<f64> {
    let mut r = vec![0.0f64; inn * cols];
    for o in 0..out {
        let mrow = &m[o * cols..(o + 1) * cols];
        for k in 0..inn {
            let dk = d[o * inn + k];
            if dk != 0.0 {
                r[k * cols..(k + 1) * cols].iter_mut().zip(mrow).for_each(|(v, &x)| *v += dk * x);
            }
        }
    }
    r
}

/// Compress `donor - base` (both `[out, in]`) to `rank`, with `oversample`
/// extra sketch columns and `power` power iterations; `seed` draws the sketch.
pub fn compress(base: &[f32], donor: &[f32], out: usize, inn: usize, rank: usize, oversample: usize, power: u32, seed: u64) -> Result<Patch, String> {
    if base.len() != out * inn || donor.len() != out * inn {
        return Err(format!("the base holds {} and the donor {} values, not [{out}, {inn}]", base.len(), donor.len()));
    }
    if rank == 0 {
        return Err("a patch of rank 0".into());
    }
    let d: Vec<f64> = donor.iter().zip(base).map(|(&x, &y)| f64::from(x) - f64::from(y)).collect();
    if d.iter().any(|v| !v.is_finite()) {
        return Err("the difference is not finite".into());
    }
    let total: f64 = d.iter().map(|v| v * v).sum();
    let base_norm = base.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt();
    let relative_change = total.sqrt() / base_norm.max(f64::MIN_POSITIVE);
    let width = (rank + oversample).min(out).min(inn).max(1);
    let rank = rank.min(width);
    if total == 0.0 {
        return Ok(Patch { a: vec![0.0; rank * inn], b: vec![0.0; out * rank], rank, energy_kept: 1.0, relative_change });
    }
    // Y = dW G, then (dW dW^T) Y per power iteration, each re-orthonormalized.
    let g: Vec<f64> = model::hostmath::randn(inn * width, seed).into_iter().map(f64::from).collect();
    let mut y = mul(&d, out, inn, &g, width);
    orthonormalize(&mut y, out, width);
    for _ in 0..power {
        let mut z = mul_t(&d, out, inn, &y, width);
        orthonormalize(&mut z, inn, width);
        y = mul(&d, out, inn, &z, width);
        orthonormalize(&mut y, out, width);
    }
    // Small = Q^T dW: [width, in], as the transpose of dW^T Q.
    let small_t = mul_t(&d, out, inn, &y, width);
    let mut gram = vec![0.0f64; width * width];
    for i in 0..width {
        for j in 0..=i {
            let v: f64 = (0..inn).map(|k| small_t[k * width + i] * small_t[k * width + j]).sum();
            gram[i * width + j] = v;
            gram[j * width + i] = v;
        }
    }
    let (values, vectors) = model::eigen::symmetric_eigen(&gram, width);
    // The leading `rank` eigenvectors (ascending order: take from the end).
    let lead: Vec<&Vec<f64>> = vectors.iter().rev().take(rank).collect();
    let kept: f64 = values.iter().rev().take(rank).map(|v| v.max(0.0)).sum();
    // A = U_r^T Small ([rank, in]), B = Q U_r ([out, rank]).
    let mut a = vec![0.0f32; rank * inn];
    for (r, u) in lead.iter().enumerate() {
        for k in 0..inn {
            a[r * inn + k] = (0..width).map(|i| u[i] * small_t[k * width + i]).sum::<f64>() as f32;
        }
    }
    let mut b = vec![0.0f32; out * rank];
    for o in 0..out {
        for (r, u) in lead.iter().enumerate() {
            b[o * rank + r] = (0..width).map(|i| y[o * width + i] * u[i]).sum::<f64>() as f32;
        }
    }
    Ok(Patch { a, b, rank, energy_kept: (kept / total).min(1.0), relative_change })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A difference of exact rank 3 is recovered exactly at rank 3, and a
    /// rank-1 patch of it keeps the share its leading direction holds.
    #[test]
    fn a_low_rank_difference_is_recovered() {
        let (out, inn) = (20, 30);
        let base = model::hostmath::randn(out * inn, 1);
        let u = model::hostmath::randn(out * 3, 2);
        let v = model::hostmath::randn(3 * inn, 3);
        // Distinct scales so the directions are ordered.
        let scale = [5.0f32, 2.0, 0.5];
        let mut donor = base.clone();
        for o in 0..out {
            for k in 0..inn {
                donor[o * inn + k] += (0..3).map(|r| scale[r] * u[o * 3 + r] * v[r * inn + k]).sum::<f32>();
            }
        }
        let p = compress(&base, &donor, out, inn, 3, 4, 1, 7).unwrap();
        assert!((p.energy_kept - 1.0).abs() < 1e-9, "{}", p.energy_kept);
        for o in 0..out {
            for k in 0..inn {
                let want = donor[o * inn + k] - base[o * inn + k];
                let got: f32 = (0..3).map(|r| p.b[o * 3 + r] * p.a[r * inn + k]).sum();
                assert!((got - want).abs() < 1e-4 * (1.0 + want.abs()), "[{o}, {k}]: {got} vs {want}");
            }
        }
        let one = compress(&base, &donor, out, inn, 1, 4, 2, 7).unwrap();
        assert!(one.energy_kept > 0.5 && one.energy_kept < 1.0, "{}", one.energy_kept);
        assert!(compress(&base, &donor[..10], out, inn, 1, 4, 1, 7).is_err());
    }
}
