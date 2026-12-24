// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for getting more quality out of
// every pass of a looped language model for its clients. If your team needs
// expertise in recurrent-depth architectures and hand-written backward passes
// then you can procure our services by sending an email to
// info@swedishembedded.com.

//! HelixLoop loop transition blocks (Xiao and Li, arXiv:2612.24497, read 2026-12-23): a small learned block with its
//! own parameters at each core pass's exit that rescales what the pass wrote and adds a refinement, before the next
//! pass (or the readout) reads the stream.
//!
//! The paper's Local transition (Section 3.3, Eq. 2-3, Appendix A.1, Algorithm 1), per token, from the pass increment
//! `D = h_r - h_{r-1}` and the trajectory summary `s = s_{r-1}` (the stream entering the pass; `s_0` is the prelude's
//! output, the stream entering the first pass):
//!
//! ```text
//! s^ = rms(s)   D^ = rms(D)   x^ = rms(s + D)                gainless RMSNorms                       [d]
//! e  = SiLU(W_s s^ + W_d D^)                                  the encoder's interaction                [r]
//! q  = W_q x^   k = W_k e   v = W_v e   beta = sigmoid(W_b e)                                          [r]
//! o  = beta * SiLU(q) * v + (1 - beta) * k                    the token-local mixer (Eq. 3)            [r]
//! g  = 1 + tanh(R_g o)      u = R_u o                         the bounded channel gain and the update  [d]
//! s_r = s + g * D + u                                         the stream after the transition (Eq. 2)  [d]
//! ```
//!
//! What this implementation decides where the paper leaves it open (recorded in the pretraining ledger, PT-B19):
//!
//! * One block per pass (`m = 1`). The paper revises each of a pass's `m` Attention-Residual blocks
//!   (`B'_j = g * B_j + [j = m] u`); a decoder without an Attention-Residual pool has one block per pass, the pass's
//!   whole increment, so the revised stream and the summary coincide: `s_r` is both.
//! * The paper names the inputs of `q, k, v, beta` only as "token-local projections" with `e` conditioning "keys,
//!   values, and gates": here `q` reads `x^` and `k, v, beta` read `e`. Its low-rank skip `c_t` (rank 68) is omitted
//!   and the readout reads `o` alone (the paper's also mixes `e` and `x^` in).
//! * The readouts `R_g`, `R_u` start at zero ("zero-initializing the readout projections sets `g_r = 1` and
//!   `u_r = 0` at step 0"), so a model with transition blocks starts as the model without them, exactly.
//! * The parameters are per pass (the paper's "pass-specific encoder", better than its shared control).
//!
//! Dynamic loop termination is not part of the block: a looped model's exit gates already decide where a token stops
//! (Ouro). The math is generic over [`Fp`] (`f64` is the finite-difference oracle) and row major over `rows` tokens;
//! [`backward`] accumulates weight gradients into [`Grads`] and returns the gradients of `s` and `D`.

use crate::hostmath::scalar::Fp;

/// The stream width `d`, the encoder width `r` (the paper's 64) and the norms' epsilon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub d: usize,
    pub r: usize,
    pub eps: f64,
}

/// The names of one transition's tensors under its prefix and their `[out, in]` shapes, in declared order.
const TENSORS: [(&str, Dims); 8] = [("w_s", Dims::RD), ("w_d", Dims::RD), ("w_q", Dims::RD), ("w_k", Dims::RR), ("w_v", Dims::RR), ("w_b", Dims::RR), ("r_g", Dims::DR), ("r_u", Dims::DR)];

#[derive(Clone, Copy)]
enum Dims {
    RD,
    RR,
    DR,
}

impl Dims {
    fn numel(self, s: Shape) -> usize {
        match self {
            Dims::RD | Dims::DR => s.r * s.d,
            Dims::RR => s.r * s.r,
        }
    }
}

/// One transition's weights, row major in `[out, in]`.
#[derive(Clone, Copy)]
pub struct Weights<'a, T> {
    /// `w_s [r, d]`, `w_d [r, d]`: the encoder's projections of the normalized summary and increment.
    pub w_s: &'a [T],
    pub w_d: &'a [T],
    /// `w_q [r, d]` of `x^`; `w_k`, `w_v`, `w_b` `[r, r]` of `e`.
    pub w_q: &'a [T],
    pub w_k: &'a [T],
    pub w_v: &'a [T],
    pub w_b: &'a [T],
    /// `r_g [d, r]`, `r_u [d, r]`: the readouts of the gain and the update (zero at initialization).
    pub r_g: &'a [T],
    pub r_u: &'a [T],
}

impl<'a, T> Weights<'a, T> {
    fn all(&self) -> [&'a [T]; 8] {
        [self.w_s, self.w_d, self.w_q, self.w_k, self.w_v, self.w_b, self.r_g, self.r_u]
    }
}

/// Gradients of [`Weights`], same layouts, accumulated.
#[derive(Clone, Debug, PartialEq)]
pub struct Grads<T> {
    pub w_s: Vec<T>,
    pub w_d: Vec<T>,
    pub w_q: Vec<T>,
    pub w_k: Vec<T>,
    pub w_v: Vec<T>,
    pub w_b: Vec<T>,
    pub r_g: Vec<T>,
    pub r_u: Vec<T>,
}

impl<T: Fp> Grads<T> {
    pub fn zeros(s: Shape) -> Grads<T> {
        let z = |dims: Dims| vec![T::ZERO; dims.numel(s)];
        Grads { w_s: z(Dims::RD), w_d: z(Dims::RD), w_q: z(Dims::RD), w_k: z(Dims::RR), w_v: z(Dims::RR), w_b: z(Dims::RR), r_g: z(Dims::DR), r_u: z(Dims::DR) }
    }
}

/// The tensors one transition adds under `prefix` (`transitions.1.`), with their element counts, in declared order.
pub fn param_list(prefix: &str, s: Shape) -> Vec<(String, usize)> {
    TENSORS.iter().map(|(name, dims)| (format!("{prefix}{name}.weight"), dims.numel(s))).collect()
}

/// Whether the tensor `name` of [`param_list`] is a readout, which starts at zero so the block starts as the identity.
pub fn is_readout(name: &str) -> bool {
    name.ends_with("r_g.weight") || name.ends_with("r_u.weight")
}

fn check<T>(s: Shape, w: &Weights<'_, T>) -> Result<(), String> {
    if s.d == 0 || s.r == 0 || !(s.eps.is_finite() && s.eps >= 0.0) {
        return Err(format!("helix: d {} and r {} must be positive and eps {} finite and non-negative", s.d, s.r, s.eps));
    }
    for ((name, dims), got) in TENSORS.iter().zip(w.all().map(<[T]>::len)) {
        if got != dims.numel(s) {
            return Err(format!("helix: {name} holds {got} values, the shape needs {}", dims.numel(s)));
        }
    }
    Ok(())
}

fn rows_of(what: &str, v: usize, s: Shape, rows: usize) -> Result<(), String> {
    if v != s.d * rows {
        return Err(format!("helix: the {what} holds {v} values, not {rows} rows of {}", s.d));
    }
    Ok(())
}

fn inv_rms<T: Fp>(v: &[T], eps: f64) -> T {
    let ms = v.iter().map(|&a| a * a).sum::<T>() / T::from_f64(v.len() as f64);
    T::ONE / (ms + T::from_f64(eps)).sqrt()
}

fn rms<T: Fp>(v: &[T], eps: f64) -> Vec<T> {
    let r = inv_rms(v, eps);
    v.iter().map(|&a| a * r).collect()
}

/// The gradient of the gainless `rms(v)` with respect to `v`, given its output's gradient `dn`.
fn rms_backward<T: Fp>(v: &[T], dn: &[T], eps: f64) -> Vec<T> {
    let r = inv_rms(v, eps);
    let proj = dn.iter().zip(v).map(|(&a, &b)| a * b).sum::<T>() / T::from_f64(v.len() as f64);
    v.iter().zip(dn).map(|(&x, &d)| r * (d - x * r * r * proj)).collect()
}

fn sigmoid<T: Fp>(x: T) -> T {
    T::ONE / (T::ONE + (-x).exp())
}

fn silu<T: Fp>(x: T) -> T {
    x * sigmoid(x)
}

/// `d silu(x) / dx = sigmoid(x) (1 + x (1 - sigmoid(x)))`.
fn silu_grad<T: Fp>(x: T) -> T {
    let sg = sigmoid(x);
    sg * (T::ONE + x * (T::ONE - sg))
}

/// `out[o] = sum_i m[o, i] v[i]`.
fn matvec<T: Fp>(m: &[T], v: &[T], out: usize) -> Vec<T> {
    let n = v.len();
    (0..out).map(|o| m[o * n..(o + 1) * n].iter().zip(v).map(|(&a, &b)| a * b).sum()).collect()
}

/// `out[i] = sum_o m[o, i] d[o]`, and `grad[o, i] += d[o] v[i]`.
fn matvec_backward<T: Fp>(m: &[T], v: &[T], d: &[T], grad: &mut [T]) -> Vec<T> {
    let n = v.len();
    let mut out = vec![T::ZERO; n];
    for (o, &dv) in d.iter().enumerate() {
        for i in 0..n {
            grad[o * n + i] += dv * v[i];
            out[i] += m[o * n + i] * dv;
        }
    }
    out
}

/// One token's intermediates.
struct Row<T> {
    s_hat: Vec<T>,
    d_hat: Vec<T>,
    x_hat: Vec<T>,
    a: Vec<T>,
    e: Vec<T>,
    q: Vec<T>,
    k: Vec<T>,
    v: Vec<T>,
    beta: Vec<T>,
    o: Vec<T>,
    /// `tanh(R_g o)`.
    t: Vec<T>,
    u: Vec<T>,
}

fn row_forward<T: Fp>(s_row: &[T], d_row: &[T], w: &Weights<'_, T>, s: Shape) -> Row<T> {
    let x: Vec<T> = s_row.iter().zip(d_row).map(|(&a, &b)| a + b).collect();
    let (s_hat, d_hat, x_hat) = (rms(s_row, s.eps), rms(d_row, s.eps), rms(&x, s.eps));
    let a: Vec<T> = matvec(w.w_s, &s_hat, s.r).into_iter().zip(matvec(w.w_d, &d_hat, s.r)).map(|(p, q)| p + q).collect();
    let e: Vec<T> = a.iter().map(|&v| silu(v)).collect();
    let q = matvec(w.w_q, &x_hat, s.r);
    let (k, v) = (matvec(w.w_k, &e, s.r), matvec(w.w_v, &e, s.r));
    let beta: Vec<T> = matvec(w.w_b, &e, s.r).into_iter().map(sigmoid).collect();
    let o: Vec<T> = (0..s.r).map(|i| beta[i] * silu(q[i]) * v[i] + (T::ONE - beta[i]) * k[i]).collect();
    let t: Vec<T> = matvec(w.r_g, &o, s.d).into_iter().map(Fp::tanh).collect();
    let u = matvec(w.r_u, &o, s.d);
    Row { s_hat, d_hat, x_hat, a, e, q, k, v, beta, o, t, u }
}

/// The streams after the transition, `s + g * D + u` `[rows, d]`, of summaries `s` and pass increments `delta`.
pub fn forward<T: Fp>(s_in: &[T], delta: &[T], w: &Weights<'_, T>, s: Shape, rows: usize) -> Result<Vec<T>, String> {
    check(s, w)?;
    rows_of("summary", s_in.len(), s, rows)?;
    rows_of("increment", delta.len(), s, rows)?;
    let mut out = Vec::with_capacity(s_in.len());
    for (s_row, d_row) in s_in.chunks(s.d).zip(delta.chunks(s.d)) {
        let row = row_forward(s_row, d_row, w, s);
        out.extend((0..s.d).map(|i| s_row[i] + (T::ONE + row.t[i]) * d_row[i] + row.u[i]));
    }
    Ok(out)
}

/// The gradients `(ds, ddelta)` `[rows, d]` from the output gradient `dout`; adds every weight's gradient into `grads`.
pub fn backward<T: Fp>(s_in: &[T], delta: &[T], w: &Weights<'_, T>, dout: &[T], s: Shape, rows: usize, grads: &mut Grads<T>) -> Result<(Vec<T>, Vec<T>), String> {
    check(s, w)?;
    rows_of("summary", s_in.len(), s, rows)?;
    rows_of("increment", delta.len(), s, rows)?;
    rows_of("output gradient", dout.len(), s, rows)?;
    let (mut ds, mut dd) = (Vec::with_capacity(s_in.len()), Vec::with_capacity(s_in.len()));
    for ((s_row, d_row), g_row) in s_in.chunks(s.d).zip(delta.chunks(s.d)).zip(dout.chunks(s.d)) {
        let row = row_forward(s_row, d_row, w, s);
        // s_r = s + (1 + t) * D + u.
        let dt: Vec<T> = (0..s.d).map(|i| g_row[i] * d_row[i] * (T::ONE - row.t[i] * row.t[i])).collect();
        let mut d_o = matvec_backward(w.r_g, &row.o, &dt, &mut grads.r_g);
        for (acc, add) in d_o.iter_mut().zip(matvec_backward(w.r_u, &row.o, g_row, &mut grads.r_u)) {
            *acc += add;
        }
        // o = beta * silu(q) * v + (1 - beta) * k.
        let (mut dq, mut dk, mut dv, mut dz) = (vec![T::ZERO; s.r], vec![T::ZERO; s.r], vec![T::ZERO; s.r], vec![T::ZERO; s.r]);
        for i in 0..s.r {
            let sq = silu(row.q[i]);
            let dbeta = d_o[i] * (sq * row.v[i] - row.k[i]);
            dz[i] = dbeta * row.beta[i] * (T::ONE - row.beta[i]);
            dq[i] = d_o[i] * row.beta[i] * row.v[i] * silu_grad(row.q[i]);
            dv[i] = d_o[i] * row.beta[i] * sq;
            dk[i] = d_o[i] * (T::ONE - row.beta[i]);
        }
        let dx_hat = matvec_backward(w.w_q, &row.x_hat, &dq, &mut grads.w_q);
        let mut de = matvec_backward(w.w_k, &row.e, &dk, &mut grads.w_k);
        for add in [matvec_backward(w.w_v, &row.e, &dv, &mut grads.w_v), matvec_backward(w.w_b, &row.e, &dz, &mut grads.w_b)] {
            de.iter_mut().zip(add).for_each(|(acc, a)| *acc += a);
        }
        let da: Vec<T> = de.iter().zip(&row.a).map(|(&g, &a)| g * silu_grad(a)).collect();
        let ds_hat = matvec_backward(w.w_s, &row.s_hat, &da, &mut grads.w_s);
        let dd_hat = matvec_backward(w.w_d, &row.d_hat, &da, &mut grads.w_d);
        let x: Vec<T> = s_row.iter().zip(d_row).map(|(&a, &b)| a + b).collect();
        let dx = rms_backward(&x, &dx_hat, s.eps);
        let (ds_norm, dd_norm) = (rms_backward(s_row, &ds_hat, s.eps), rms_backward(d_row, &dd_hat, s.eps));
        ds.extend((0..s.d).map(|i| g_row[i] + ds_norm[i] + dx[i]));
        dd.extend((0..s.d).map(|i| g_row[i] * (T::ONE + row.t[i]) + dd_norm[i] + dx[i]));
    }
    Ok((ds, dd))
}

#[cfg(test)]
mod tests {
    use super::*;
    use data::rng::Lcg;

    const S: Shape = Shape { d: 5, r: 3, eps: 1e-6 };
    const ROWS: usize = 2;

    fn fill(n: usize, seed: u64, scale: f32) -> Vec<f64> {
        Lcg::new(seed).vec(n).into_iter().map(|v| f64::from(v * scale)).collect()
    }

    fn weights(seed: u64) -> Vec<Vec<f64>> {
        TENSORS.iter().enumerate().map(|(i, (_, dims))| fill(dims.numel(S), seed + i as u64, 0.8)).collect()
    }

    fn view(w: &[Vec<f64>]) -> Weights<'_, f64> {
        Weights { w_s: &w[0], w_d: &w[1], w_q: &w[2], w_k: &w[3], w_v: &w[4], w_b: &w[5], r_g: &w[6], r_u: &w[7] }
    }

    fn sigmoid64(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    /// One channel worked in closed form: with `d = r = 1` and `eps = 0` every RMSNorm of a positive value is 1, so
    /// `e = silu(w_s + w_d)`, `o = beta silu(w_q) w_v e + (1 - beta) w_k e` with `beta = sigmoid(w_b e)`, and the
    /// stream is `s + (1 + tanh(r_g o)) D + r_u o`.
    #[test]
    fn the_forward_of_one_channel_worked_in_closed_form() {
        let s = Shape { d: 1, r: 1, eps: 0.0 };
        let (ws, wd, wq, wk, wv, wb, rg, ru) = (0.3, -0.7, 1.1, 0.4, -0.9, 0.6, 0.5, -1.3);
        let w = Weights { w_s: &[ws], w_d: &[wd], w_q: &[wq], w_k: &[wk], w_v: &[wv], w_b: &[wb], r_g: &[rg], r_u: &[ru] };
        let (s_in, delta) = (2.0f64, 0.25f64);
        let a: f64 = ws + wd;
        let e = a * sigmoid64(a);
        let beta = sigmoid64(wb * e);
        let o = beta * wq * sigmoid64(wq) * wv * e + (1.0 - beta) * wk * e;
        let golden = s_in + (1.0 + (rg * o).tanh()) * delta + ru * o;
        let got = forward(&[s_in], &[delta], &w, s, 1).unwrap();
        assert!((got[0] - golden).abs() <= 1e-15, "{} vs {golden}", got[0]);
        // The update's readout gradient under the loss `s_r` is `o` itself.
        let mut g = Grads::zeros(s);
        backward(&[s_in], &[delta], &w, &[1.0], s, 1, &mut g).unwrap();
        assert!((g.r_u[0] - o).abs() <= 1e-15, "{} vs {o}", g.r_u[0]);
    }

    /// Zero readouts (the initialization) give `g = 1`, `u = 0`: the stream after the block is the stream the pass
    /// wrote, bit for bit, whatever the other weights.
    #[test]
    fn zero_readouts_are_the_identity() {
        let mut w = weights(10);
        w[6].iter_mut().for_each(|v| *v = 0.0);
        w[7].iter_mut().for_each(|v| *v = 0.0);
        let (s_in, delta) = (fill(ROWS * S.d, 1, 1.0), fill(ROWS * S.d, 2, 1.0));
        let out = forward(&s_in, &delta, &view(&w), S, ROWS).unwrap();
        let pass: Vec<f64> = s_in.iter().zip(&delta).map(|(a, b)| a + b).collect();
        assert_eq!(out, pass);
        assert!(param_list("t.0.", S).iter().filter(|(n, _)| is_readout(n)).count() == 2);
    }

    /// Every gradient entry (summary, increment and all eight weights) against central differences in f64 under the
    /// loss `<c, s_r>`.
    #[test]
    fn the_backward_matches_finite_differences() {
        let (s_in, delta, c) = (fill(ROWS * S.d, 1, 1.0), fill(ROWS * S.d, 2, 1.0), fill(ROWS * S.d, 3, 1.0));
        let w = weights(20);
        let mut g = Grads::zeros(S);
        let (ds, dd) = backward(&s_in, &delta, &view(&w), &c, S, ROWS, &mut g).unwrap();
        let loss = |v: &[Vec<f64>]| forward(&v[0], &v[1], &view(&v[2..]), S, ROWS).unwrap().iter().zip(&c).map(|(a, b)| a * b).sum::<f64>();
        let base: Vec<Vec<f64>> = [s_in.clone(), delta.clone()].into_iter().chain(w.iter().cloned()).collect();
        let h = 1e-6;
        let analytic = [&ds, &dd, &g.w_s, &g.w_d, &g.w_q, &g.w_k, &g.w_v, &g.w_b, &g.r_g, &g.r_u];
        let names = ["s", "delta", "w_s", "w_d", "w_q", "w_k", "w_v", "w_b", "r_g", "r_u"];
        for (which, (grad, name)) in analytic.iter().zip(names).enumerate() {
            for (i, &a) in grad.iter().enumerate() {
                let mut v = base.clone();
                v[which][i] += h;
                let up = loss(&v);
                v[which][i] -= 2.0 * h;
                let n = (up - loss(&v)) / (2.0 * h);
                assert!((a - n).abs() <= 1e-7 * (1.0 + n.abs()), "d{name}[{i}]: {a} vs {n}");
            }
        }
    }

    #[test]
    fn mismatched_shapes_are_refused() {
        let mut w = weights(30);
        w[3].pop();
        let x = vec![0.5; S.d];
        assert!(forward(&x, &x, &view(&w), S, 1).unwrap_err().contains("w_k holds 8"));
        let w = weights(30);
        assert!(forward(&x[1..], &x, &view(&w), S, 1).unwrap_err().contains("summary"));
        assert_eq!(param_list("t.", S).iter().map(|p| p.1).sum::<usize>(), 3 * 15 + 3 * 9 + 2 * 15);
    }
}
