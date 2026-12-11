// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for hand-written backward passes whose every gradient is checked against
// finite differences for its clients. If your team needs expertise in training numerics then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The row-major building blocks every sublayer of the trainer composes, generic over [`Fp`] (`f64` is the
//! finite-difference oracle, `f32` the trainer): linears, RMS norms, the partial rotation and the scalar activations,
//! each with its backward.

use model::hostmath::scalar::Fp;

pub(crate) fn sigmoid<T: Fp>(x: T) -> T {
    T::ONE / (T::ONE + (-x).exp())
}

pub(crate) fn silu<T: Fp>(x: T) -> T {
    x * sigmoid(x)
}

/// `d silu(x) / dx`.
pub(crate) fn dsilu<T: Fp>(x: T) -> T {
    let s = sigmoid(x);
    s * (T::ONE + x * (T::ONE - s))
}

/// `log(1 + e^x)`, stable for both signs (`gdn_decay_gate.wgsl`'s form).
pub(crate) fn softplus<T: Fp>(x: T) -> T {
    x.max(T::ZERO) + (T::ONE + (-x.abs()).exp()).ln()
}

pub(crate) fn dot<T: Fp>(a: &[T], b: &[T]) -> T {
    a.iter().zip(b).fold(T::ZERO, |acc, (&x, &y)| acc + x * y)
}

/// `out += src`.
pub(crate) fn add_into<T: Fp>(out: &mut [T], src: &[T]) {
    out.iter_mut().zip(src).for_each(|(o, &s)| *o += s);
}

pub(crate) fn cast<A: Fp, B: Fp>(v: &[A]) -> Vec<B> {
    v.iter().map(|x| B::from_f64(x.to_f64())).collect()
}

/// `y [rows, out] = x [rows, inn] w^T` for a checkpoint-layout `w [out, inn]`.
pub(crate) fn linear<T: Fp>(x: &[T], w: &[T], rows: usize, inn: usize, out: usize) -> Vec<T> {
    debug_assert_eq!(w.len(), out * inn, "linear weight");
    let mut y = Vec::with_capacity(rows * out);
    for r in 0..rows {
        y.extend(T::matvec(w, &x[r * inn..(r + 1) * inn], out, inn));
    }
    y
}

/// Backward of [`linear`]: returns `dx`, and adds `dy^T x` into `dw` when the weight trains.
pub(crate) fn linear_bwd<T: Fp>(x: &[T], w: &[T], dy: &[T], rows: usize, inn: usize, out: usize, dw: Option<&mut [T]>) -> Vec<T> {
    let mut dx = vec![T::ZERO; rows * inn];
    for r in 0..rows {
        let (dyr, dxr) = (&dy[r * out..(r + 1) * out], &mut dx[r * inn..(r + 1) * inn]);
        for (o, &g) in dyr.iter().enumerate() {
            if g == T::ZERO {
                continue;
            }
            for (d, &wv) in dxr.iter_mut().zip(&w[o * inn..(o + 1) * inn]) {
                *d += g * wv;
            }
        }
    }
    if let Some(dw) = dw {
        for r in 0..rows {
            let xr = &x[r * inn..(r + 1) * inn];
            for (o, &g) in dy[r * out..(r + 1) * out].iter().enumerate() {
                if g == T::ZERO {
                    continue;
                }
                for (d, &xv) in dw[o * inn..(o + 1) * inn].iter_mut().zip(xr) {
                    *d += g * xv;
                }
            }
        }
    }
    dx
}

/// `y = x * rsqrt(mean(x^2) + eps) * gain` over rows of `d`; `zero_centred` applies `1 + gain`. The gain is indexed by
/// the flat element index modulo its length, so a `[d]` gain serves every row (one per head) and a `[k * d]` gain
/// serves `k` consecutive groups of a wider row (the per-stream norms). Returns `y` and each row's `rsqrt`.
pub(crate) fn rms<T: Fp>(x: &[T], gain: &[T], d: usize, eps: T, zero_centred: bool) -> (Vec<T>, Vec<T>) {
    let rows = x.len() / d;
    let (mut y, mut inv) = (Vec::with_capacity(x.len()), Vec::with_capacity(rows));
    for (r, row) in x.chunks_exact(d).enumerate() {
        let iv = T::ONE / (dot(row, row) / T::from_f64(d as f64) + eps).sqrt();
        inv.push(iv);
        for (i, &v) in row.iter().enumerate() {
            let g = gain[(r * d + i) % gain.len()];
            y.push(v * iv * if zero_centred { T::ONE + g } else { g });
        }
    }
    (y, inv)
}

/// Backward of [`rms`] (`gain` indexed modulo its length, so one gain can serve every head): returns `dx`, adds the
/// gain gradient into `dgain` when it trains.
pub(crate) fn rms_bwd<T: Fp>(x: &[T], gain: &[T], inv: &[T], dy: &[T], d: usize, zero_centred: bool, mut dgain: Option<&mut [T]>) -> Vec<T> {
    let mut dx = vec![T::ZERO; x.len()];
    let n = T::from_f64(d as f64);
    for (r, (row, dyr)) in x.chunks_exact(d).zip(dy.chunks_exact(d)).enumerate() {
        let iv = inv[r];
        let mut proj = T::ZERO;
        for i in 0..d {
            let gi = gain[(r * d + i) % gain.len()];
            let g = if zero_centred { T::ONE + gi } else { gi };
            proj += dyr[i] * g * row[i] * iv;
            if let Some(dg) = dgain.as_deref_mut() {
                let at = (r * d + i) % dg.len();
                dg[at] += dyr[i] * row[i] * iv;
            }
        }
        for i in 0..d {
            let gi = gain[(r * d + i) % gain.len()];
            let g = if zero_centred { T::ONE + gi } else { gi };
            dx[r * d + i] = iv * (dyr[i] * g - row[i] * iv * proj / n);
        }
    }
    dx
}

/// The rotate-half partial rotation of the first `2 * half` channels of every `head_dim`-wide head of `buf`
/// (`[rows, heads, head_dim]`), row `r` by `cos`/`sin` row `r`; `sign` `-1` is the inverse (the backward).
pub(crate) fn rope<T: Fp>(buf: &mut [T], heads: usize, head_dim: usize, half: usize, cos: &[T], sin: &[T], sign: T) {
    let rows = buf.len() / (heads * head_dim);
    for r in 0..rows {
        for h in 0..heads {
            let base = (r * heads + h) * head_dim;
            for d in 0..half {
                let (c, s) = (cos[r * half + d], sign * sin[r * half + d]);
                let (x1, x2) = (buf[base + d], buf[base + d + half]);
                buf[base + d] = x1 * c - x2 * s;
                buf[base + d + half] = x2 * c + x1 * s;
            }
        }
    }
}
