// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for widening a transformer's
// residual stream without widening its compute for its clients. If your team
// needs expertise in residual-stream architectures and hand-written backward
// passes then you can procure our services by sending an email to
// info@swedishembedded.com.

//! Hierarchical residual streams (HiRes): an outer residual stream `outer` wide carries the model's state while each
//! sublayer computes at an inner width `inner`. A sublayer reads the stream through its own RMSNorm and a read
//! projection and writes its output back through an independent RMSNorm on the output and a write projection:
//!
//! ```text
//! u  = R (rmsnorm(x) * g_read)          R [inner, outer]   the sublayer's input        [inner]
//! y  = sublayer(u)                                          the caller's block          [inner]
//! x' = x + W (rmsnorm(y) * g_write)     W [outer, inner]   the stream after it         [outer]
//! ```
//!
//! A dense family opts in by wrapping each sublayer with [`read`] and [`write`] and naming the four tensors of
//! [`param_list`] per sublayer; its block keeps its own width. The math is generic over [`Fp`] (`f64` is the
//! finite-difference oracle, `f32` a trainer's host path) and row-major over `rows` tokens; [`read_backward`] and
//! [`write_backward`] accumulate weight gradients into [`Grads`] and return the input gradients.

use crate::hostmath::scalar::Fp;

/// The two widths and the norms' epsilon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub outer: usize,
    pub inner: usize,
    pub eps: f64,
}

/// One sublayer's read and write weights, row major in `[out, in]`.
#[derive(Clone, Copy)]
pub struct Weights<'a, T> {
    /// `read_norm.weight [outer]`.
    pub read_norm: &'a [T],
    /// `read.weight [inner, outer]`.
    pub read: &'a [T],
    /// `write_norm.weight [inner]`.
    pub write_norm: &'a [T],
    /// `write.weight [outer, inner]`.
    pub write: &'a [T],
}

/// Gradients of [`Weights`], same layouts, accumulated.
#[derive(Clone, Debug, PartialEq)]
pub struct Grads<T> {
    pub read_norm: Vec<T>,
    pub read: Vec<T>,
    pub write_norm: Vec<T>,
    pub write: Vec<T>,
}

impl<T: Fp> Grads<T> {
    pub fn zeros(s: Shape) -> Grads<T> {
        Grads { read_norm: vec![T::ZERO; s.outer], read: vec![T::ZERO; s.inner * s.outer], write_norm: vec![T::ZERO; s.inner], write: vec![T::ZERO; s.outer * s.inner] }
    }
}

/// The tensors one sublayer's streams add, under `prefix` (`blocks.3.attn_hires.`), with their element counts.
pub fn param_list(prefix: &str, s: Shape) -> Vec<(String, usize)> {
    vec![
        (format!("{prefix}read_norm.weight"), s.outer),
        (format!("{prefix}read.weight"), s.inner * s.outer),
        (format!("{prefix}write_norm.weight"), s.inner),
        (format!("{prefix}write.weight"), s.outer * s.inner),
    ]
}

fn check<T>(s: Shape, w: &Weights<'_, T>) -> Result<(), String> {
    if s.outer == 0 || s.inner == 0 || !(s.eps.is_finite() && s.eps >= 0.0) {
        return Err(format!("hires: outer {} and inner {} must be positive and eps {} finite and non-negative", s.outer, s.inner, s.eps));
    }
    for (name, got, want) in [("read_norm", w.read_norm.len(), s.outer), ("read", w.read.len(), s.inner * s.outer), ("write_norm", w.write_norm.len(), s.inner), ("write", w.write.len(), s.outer * s.inner)] {
        if got != want {
            return Err(format!("hires: {name} holds {got} values, the shape needs {want}"));
        }
    }
    Ok(())
}

fn rows_of(what: &str, v: usize, width: usize, rows: usize) -> Result<(), String> {
    if v != width * rows {
        return Err(format!("hires: the {what} holds {v} values, not {rows} rows of {width}"));
    }
    Ok(())
}

/// `1 / sqrt(mean(v^2) + eps)`.
fn inv_rms<T: Fp>(v: &[T], eps: f64) -> T {
    let ms = v.iter().map(|&a| a * a).sum::<T>() / T::from_f64(v.len() as f64);
    T::ONE / (ms + T::from_f64(eps)).sqrt()
}

/// `out[o] = sum_i m[o, i] v[i]` for `m [out, in]`.
fn matvec<T: Fp>(m: &[T], v: &[T], out: usize) -> Vec<T> {
    let n = v.len();
    (0..out).map(|o| m[o * n..(o + 1) * n].iter().zip(v).map(|(&a, &b)| a * b).sum()).collect()
}

/// The gradient of `v * r * g` (r = inv_rms(v)) with respect to `v`, given the gradient `dn` of its output; adds the
/// gain's gradient into `dg`.
fn rmsnorm_backward<T: Fp>(v: &[T], g: &[T], dn: &[T], eps: f64, dg: &mut [T]) -> Vec<T> {
    let r = inv_rms(v, eps);
    let dh: Vec<T> = dn.iter().zip(g).map(|(&a, &b)| a * b).collect();
    for i in 0..v.len() {
        dg[i] += dn[i] * v[i] * r;
    }
    let proj = dh.iter().zip(v).map(|(&a, &b)| a * b).sum::<T>() / T::from_f64(v.len() as f64);
    v.iter().zip(&dh).map(|(&x, &d)| r * (d - x * r * r * proj)).collect()
}

/// The sublayer inputs `u [rows, inner]` of streams `x [rows, outer]`.
pub fn read<T: Fp>(x: &[T], w: &Weights<'_, T>, s: Shape, rows: usize) -> Result<Vec<T>, String> {
    check(s, w)?;
    rows_of("stream", x.len(), s.outer, rows)?;
    Ok(x.chunks(s.outer)
        .flat_map(|row| {
            let r = inv_rms(row, s.eps);
            let n: Vec<T> = row.iter().zip(w.read_norm).map(|(&a, &g)| a * r * g).collect();
            matvec(w.read, &n, s.inner)
        })
        .collect())
}

/// The stream gradient `dx [rows, outer]` from the input gradient `du [rows, inner]`; adds `read_norm` and `read`
/// gradients into `grads`.
pub fn read_backward<T: Fp>(x: &[T], w: &Weights<'_, T>, du: &[T], s: Shape, rows: usize, grads: &mut Grads<T>) -> Result<Vec<T>, String> {
    check(s, w)?;
    rows_of("stream", x.len(), s.outer, rows)?;
    rows_of("input gradient", du.len(), s.inner, rows)?;
    let mut dx = Vec::with_capacity(x.len());
    for (row, du) in x.chunks(s.outer).zip(du.chunks(s.inner)) {
        let r = inv_rms(row, s.eps);
        let n: Vec<T> = row.iter().zip(w.read_norm).map(|(&a, &g)| a * r * g).collect();
        let mut dn = vec![T::ZERO; s.outer];
        for (o, &d) in du.iter().enumerate() {
            for i in 0..s.outer {
                grads.read[o * s.outer + i] += d * n[i];
                dn[i] += w.read[o * s.outer + i] * d;
            }
        }
        dx.extend(rmsnorm_backward(row, w.read_norm, &dn, s.eps, &mut grads.read_norm));
    }
    Ok(dx)
}

/// The streams after the sublayer: `x + W (rmsnorm(y) * g_write)` for its outputs `y [rows, inner]`.
pub fn write<T: Fp>(x: &[T], y: &[T], w: &Weights<'_, T>, s: Shape, rows: usize) -> Result<Vec<T>, String> {
    check(s, w)?;
    rows_of("stream", x.len(), s.outer, rows)?;
    rows_of("sublayer output", y.len(), s.inner, rows)?;
    Ok(x.chunks(s.outer)
        .zip(y.chunks(s.inner))
        .flat_map(|(xr, yr)| {
            let r = inv_rms(yr, s.eps);
            let m: Vec<T> = yr.iter().zip(w.write_norm).map(|(&a, &g)| a * r * g).collect();
            let up = matvec(w.write, &m, s.outer);
            xr.iter().zip(up).map(|(&a, b)| a + b).collect::<Vec<T>>()
        })
        .collect())
}

/// From the gradient `dout [rows, outer]` of [`write`]'s output: the stream gradient (`dout` itself, the residual
/// path) and the sublayer output's gradient `dy [rows, inner]`; adds `write_norm` and `write` gradients into `grads`.
pub fn write_backward<T: Fp>(y: &[T], w: &Weights<'_, T>, dout: &[T], s: Shape, rows: usize, grads: &mut Grads<T>) -> Result<(Vec<T>, Vec<T>), String> {
    check(s, w)?;
    rows_of("sublayer output", y.len(), s.inner, rows)?;
    rows_of("output gradient", dout.len(), s.outer, rows)?;
    let mut dy = Vec::with_capacity(y.len());
    for (yr, d) in y.chunks(s.inner).zip(dout.chunks(s.outer)) {
        let r = inv_rms(yr, s.eps);
        let m: Vec<T> = yr.iter().zip(w.write_norm).map(|(&a, &g)| a * r * g).collect();
        let mut dm = vec![T::ZERO; s.inner];
        for (o, &g) in d.iter().enumerate() {
            for i in 0..s.inner {
                grads.write[o * s.inner + i] += g * m[i];
                dm[i] += w.write[o * s.inner + i] * g;
            }
        }
        dy.extend(rmsnorm_backward(yr, w.write_norm, &dm, s.eps, &mut grads.write_norm));
    }
    Ok((dout.to_vec(), dy))
}

#[cfg(test)]
mod tests {
    use super::*;
    use data::rng::Lcg;

    const S: Shape = Shape { outer: 6, inner: 3, eps: 1e-6 };
    const ROWS: usize = 2;

    fn fill(n: usize, seed: u64) -> Vec<f64> {
        Lcg::new(seed).vec(n).into_iter().map(f64::from).collect()
    }

    /// A row worked by hand: x = [3, 4] has rms sqrt(12.5), so the read norm is x / sqrt(12.5) and R = [1, -1] reads
    /// -1 / sqrt(12.5); y = [2] normalises to 1 and W = [0.5, 2] writes [3.5, 6].
    #[test]
    fn the_forward_of_a_row_worked_by_hand() {
        let s = Shape { outer: 2, inner: 1, eps: 0.0 };
        let w = Weights { read_norm: &[1.0, 1.0], read: &[1.0, -1.0], write_norm: &[1.0], write: &[0.5, 2.0] };
        let u = read(&[3.0f64, 4.0], &w, s, 1).unwrap();
        assert!((u[0] + 1.0 / 12.5f64.sqrt()).abs() < 1e-15, "{u:?}");
        assert_eq!(write(&[3.0f64, 4.0], &[2.0], &w, s, 1).unwrap(), [3.5, 6.0]);
    }

    /// One whole sublayer, `x' = write(x, tanh(read(x)))`, under the loss `<c, x'>`: every gradient entry (stream and
    /// all four weights) against central differences in f64 (elementwise: the stream gradient sums the residual path
    /// and the read path).
    #[test]
    fn the_backward_of_a_sublayer_matches_finite_differences() {
        let (x, c) = (fill(ROWS * S.outer, 1), fill(ROWS * S.outer, 2));
        let (gr, rd, gw, wr) = (fill(S.outer, 3), fill(S.inner * S.outer, 4), fill(S.inner, 5), fill(S.outer * S.inner, 6));
        let loss = |x: &[f64], gr: &[f64], rd: &[f64], gw: &[f64], wr: &[f64]| {
            let w = Weights { read_norm: gr, read: rd, write_norm: gw, write: wr };
            let y: Vec<f64> = read(x, &w, S, ROWS).unwrap().iter().map(|v| v.tanh()).collect();
            write(x, &y, &w, S, ROWS).unwrap().iter().zip(&c).map(|(a, b)| a * b).sum::<f64>()
        };
        let w = Weights { read_norm: &gr, read: &rd, write_norm: &gw, write: &wr };
        let u = read(&x, &w, S, ROWS).unwrap();
        let y: Vec<f64> = u.iter().map(|v| v.tanh()).collect();
        let mut g = Grads::zeros(S);
        let (dx_res, dy) = write_backward(&y, &w, &c, S, ROWS, &mut g).unwrap();
        let du: Vec<f64> = dy.iter().zip(&y).map(|(d, t)| d * (1.0 - t * t)).collect();
        let dx_read = read_backward(&x, &w, &du, S, ROWS, &mut g).unwrap();
        let dx: Vec<f64> = dx_res.iter().zip(&dx_read).map(|(a, b)| a + b).collect();
        let h = 1e-6;
        let fd = |which: usize, i: usize| {
            let mut v = [x.clone(), gr.clone(), rd.clone(), gw.clone(), wr.clone()];
            let at = |v: &[Vec<f64>; 5]| loss(&v[0], &v[1], &v[2], &v[3], &v[4]);
            v[which][i] += h;
            let up = at(&v);
            v[which][i] -= 2.0 * h;
            (up - at(&v)) / (2.0 * h)
        };
        for (which, name, analytic) in [(0, "x", &dx), (1, "read_norm", &g.read_norm), (2, "read", &g.read), (3, "write_norm", &g.write_norm), (4, "write", &g.write)] {
            for (i, &a) in analytic.iter().enumerate() {
                let n = fd(which, i);
                assert!((a - n).abs() <= 1e-7 * (1.0 + n.abs()), "d{name}[{i}]: {a} vs {n}");
            }
        }
    }

    #[test]
    fn mismatched_shapes_are_refused() {
        let w = Weights { read_norm: &[1.0f64; 6], read: &[0.0; 18], write_norm: &[1.0; 3], write: &[0.0; 17] };
        assert!(read(&[0.0; 6], &w, S, 1).unwrap_err().contains("write holds 17"));
        let w = Weights { write: &[0.0; 18], ..w };
        assert!(read(&[0.0; 5], &w, S, 1).unwrap_err().contains("stream"));
        assert_eq!(param_list("b.0.", S).iter().map(|p| p.1).sum::<usize>(), 6 + 18 + 3 + 18);
    }
}
