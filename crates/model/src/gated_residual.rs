// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training and serving multi-stream residual architectures without
// silent numeric drift for its clients. If your team needs expertise in gated residual streams and hand-written
// backward passes then you can procure our services by sending an email to info@swedishembedded.com.

//! The gated residual stream of Qwen4 (`Qwen4MoeTextGatedResidual`): the residual of a token is `hc` streams
//! `x [hc, d]` flattened to `hc d`, and every sublayer (the attention, the MoE, the MTP block) is wrapped by one
//! mixer that reads the streams into the sublayer input and writes the sublayer output back into all of them.
//!
//! ```text
//! n       = hc_norm(x)                       RMSNorm per stream, gain 1 + w, no pre-norm in the block
//! read    = mean over streams of sigmoid(up(silu(down(n) / hc))) * n          [d]   the sublayer input
//! inject  = 2 sigmoid(W n / hc)                                                [hc]  one gate per stream
//! write   = x + block_out (x) inject         stream g gets x_g + inject_g * block_out
//! ```
//!
//! The model-level `hyper_connection_mixer` (and the MTP's) has no `inject` weight (`W` absent): it only reads, and
//! its read is the input of the head. There is no final norm. Unlike `model::mhc` there is no Sinkhorn mixing matrix
//! and no one-sublayer lag: the gates are computed from the stream entering the same sublayer, so the two modules
//! share no math.
//!
//! The math is generic over [`Fp`] (`f64` is the finite-difference oracle, `f32` the trainer) and row-major over
//! `rows` tokens: a prefill and a single decode token run the same loop. [`Mixer::forward`] returns the activations
//! its backward needs as [`Saved`]; a trainer that keeps them calls [`Mixer::backward`] directly, one that
//! recomputes calls [`Mixer::forward`] again from the stored stream input first (`model::saved::SavedPolicy`).

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

/// Scalar the mixer math is generic over.
pub trait Fp:
    Copy
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + 'static
{
    const ZERO: Self;
    const ONE: Self;
    /// `v` rounded to this type.
    fn fr(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn exp(self) -> Self;
    fn sqrt(self) -> Self;
}

macro_rules! fp_impl {
    ($t:ty) => {
        impl Fp for $t {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            fn fr(v: f64) -> Self {
                v as $t
            }
            fn to_f64(self) -> f64 {
                self as f64
            }
            fn exp(self) -> Self {
                <$t>::exp(self)
            }
            fn sqrt(self) -> Self {
                <$t>::sqrt(self)
            }
        }
    };
}

fp_impl!(f32);
fp_impl!(f64);

fn sigmoid<T: Fp>(x: T) -> T {
    T::ONE / (T::ONE + (-x).exp())
}

/// Geometry and norm epsilon of one mixer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    /// Residual streams (`hc_count`).
    pub hc: usize,
    /// Width of one stream (`hidden_size`).
    pub d: usize,
    /// Width of the low-rank gate (`hc_lowrank`).
    pub rank: usize,
    /// `rms_norm_eps` of `hc_norm`.
    pub eps: f64,
}

impl Shape {
    /// Features of one flattened token, `hc d`.
    #[must_use]
    pub fn width(&self) -> usize {
        self.hc * self.d
    }

    fn validate(&self) -> Result<(), String> {
        if self.hc == 0 || self.d == 0 || self.rank == 0 {
            return Err(format!("gated residual: hc {}, d {} and rank {} must all be positive", self.hc, self.d, self.rank));
        }
        if !(self.eps.is_finite() && self.eps >= 0.0) {
            return Err(format!("gated residual: eps {} must be finite and non-negative", self.eps));
        }
        Ok(())
    }
}

/// The weights of one mixer, row-major in the checkpoint's `[out, in]` layout.
#[derive(Clone, Copy)]
pub struct Weights<'a, T> {
    /// `hc_norm.weight [hc d]`: the norm's gain is `1 + w`.
    pub norm_gain: &'a [T],
    /// `input_mix_weight_down.weight [rank, hc d]`.
    pub down: &'a [T],
    /// `input_mix_weight_up.weight [hc d, rank]`.
    pub up: &'a [T],
    /// `block_inject_weight.weight [hc, hc d]`; `None` for a read-only mixer.
    pub inject: Option<&'a [T]>,
}

/// Gradients of [`Weights`], same layouts.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightGrads<T> {
    pub norm_gain: Vec<T>,
    pub down: Vec<T>,
    pub up: Vec<T>,
    pub inject: Option<Vec<T>>,
}

/// A validated mixer: weights bound to their shape.
#[derive(Clone, Copy)]
pub struct Mixer<'a, T> {
    shape: Shape,
    w: Weights<'a, T>,
}

/// The sublayer input and the per-stream write gates of `rows` tokens, plus what the backward needs.
#[derive(Clone, Debug)]
pub struct Forward<T> {
    /// `[rows, d]`: the sublayer input.
    pub read: Vec<T>,
    /// `[rows, hc]`: `2 sigmoid(W n / hc)`; empty for a read-only mixer.
    pub inject: Vec<T>,
    pub saved: Saved<T>,
}

/// Activations of one forward the backward reads. Everything but `normed` is cheap; a recomputing trainer drops all
/// of it and keeps only the stream input.
#[derive(Clone, Debug)]
pub struct Saved<T> {
    /// `[rows, hc d]`: `hc_norm(x)`.
    pub normed: Vec<T>,
    /// `[rows, hc]`: `rsqrt(mean(x_g^2) + eps)` per stream.
    pub inv_rms: Vec<T>,
    /// `[rows, rank]`: `down(n) / hc` before the SiLU.
    pub pre_act: Vec<T>,
    /// `[rows, hc d]`: the read gates `sigmoid(up(silu(.)))`.
    pub gate: Vec<T>,
}

impl<'a, T: Fp> Mixer<'a, T> {
    /// Bind `weights` to `shape`, checking every length.
    pub fn new(shape: Shape, weights: Weights<'a, T>) -> Result<Self, String> {
        shape.validate()?;
        let width = shape.width();
        let expect = |name: &str, got: usize, want: usize| {
            if got == want {
                Ok(())
            } else {
                Err(format!("gated residual: {name} has {got} values, expected {want}"))
            }
        };
        expect("hc_norm.weight", weights.norm_gain.len(), width)?;
        expect("input_mix_weight_down.weight", weights.down.len(), shape.rank * width)?;
        expect("input_mix_weight_up.weight", weights.up.len(), width * shape.rank)?;
        if let Some(inject) = weights.inject {
            expect("block_inject_weight.weight", inject.len(), shape.hc * width)?;
        }
        Ok(Self { shape, w: weights })
    }

    #[must_use]
    pub fn shape(&self) -> Shape {
        self.shape
    }

    fn check_rows(&self, what: &str, got: usize, per_row: usize, rows: usize) -> Result<(), String> {
        if got == rows * per_row {
            Ok(())
        } else {
            Err(format!("gated residual: {what} has {got} values, expected {rows} x {per_row}"))
        }
    }

    /// Read and write gates of the `rows` flattened tokens in `x [rows, hc d]`.
    pub fn forward(&self, x: &[T], rows: usize) -> Result<Forward<T>, String> {
        let Shape { hc, d, rank, eps } = self.shape;
        let width = self.shape.width();
        self.check_rows("stream input", x.len(), width, rows)?;
        let (eps, hc_t) = (T::fr(eps), T::fr(hc as f64));
        let inject_rows = if self.w.inject.is_some() { hc } else { 0 };
        let mut out = Forward {
            read: vec![T::ZERO; rows * d],
            inject: vec![T::ZERO; rows * inject_rows],
            saved: Saved {
                normed: vec![T::ZERO; rows * width],
                inv_rms: vec![T::ZERO; rows * hc],
                pre_act: vec![T::ZERO; rows * rank],
                gate: vec![T::ZERO; rows * width],
            },
        };
        for r in 0..rows {
            let xr = &x[r * width..(r + 1) * width];
            let n = &mut out.saved.normed[r * width..(r + 1) * width];
            for g in 0..hc {
                let xg = &xr[g * d..(g + 1) * d];
                let mean_sq = xg.iter().fold(T::ZERO, |a, &v| a + v * v) / T::fr(d as f64);
                let inv = T::ONE / (mean_sq + eps).sqrt();
                out.saved.inv_rms[r * hc + g] = inv;
                for j in 0..d {
                    n[g * d + j] = xg[j] * inv * (T::ONE + self.w.norm_gain[g * d + j]);
                }
            }
            let z = &mut out.saved.pre_act[r * rank..(r + 1) * rank];
            for (k, zk) in z.iter_mut().enumerate() {
                *zk = dot(&self.w.down[k * width..(k + 1) * width], n) / hc_t;
            }
            let hidden: Vec<T> = z.iter().map(|&v| v * sigmoid(v)).collect();
            let gate = &mut out.saved.gate[r * width..(r + 1) * width];
            for (o, go) in gate.iter_mut().enumerate() {
                *go = sigmoid(dot(&self.w.up[o * rank..(o + 1) * rank], &hidden));
            }
            for j in 0..d {
                let sum = (0..hc).fold(T::ZERO, |a, g| a + gate[g * d + j] * n[g * d + j]);
                out.read[r * d + j] = sum / hc_t;
            }
            if let Some(inject) = self.w.inject {
                for g in 0..hc {
                    let q = dot(&inject[g * width..(g + 1) * width], n) / hc_t;
                    out.inject[r * hc + g] = T::fr(2.0) * sigmoid(q);
                }
            }
        }
        Ok(out)
    }

    /// Gradient of the stream input from the gradients of the read (`dread [rows, d]`) and the inject gates
    /// (`dinject [rows, hc]`, required exactly when the mixer has an inject weight), with the weight gradients
    /// summed over the rows. The caller adds the identity path of [`write_backward`]'s `dx`.
    pub fn backward(
        &self,
        x: &[T],
        saved: &Saved<T>,
        inject: &[T],
        dread: &[T],
        dinject: &[T],
        rows: usize,
    ) -> Result<(Vec<T>, WeightGrads<T>), String> {
        let Shape { hc, d, rank, .. } = self.shape;
        let width = self.shape.width();
        let inject_rows = if self.w.inject.is_some() { hc } else { 0 };
        self.check_rows("stream input", x.len(), width, rows)?;
        self.check_rows("read gradient", dread.len(), d, rows)?;
        self.check_rows("inject gradient", dinject.len(), inject_rows, rows)?;
        self.check_rows("inject gates", inject.len(), inject_rows, rows)?;
        self.check_rows("saved normed", saved.normed.len(), width, rows)?;
        self.check_rows("saved inverse rms", saved.inv_rms.len(), hc, rows)?;
        self.check_rows("saved pre-activation", saved.pre_act.len(), rank, rows)?;
        self.check_rows("saved gate", saved.gate.len(), width, rows)?;
        let hc_t = T::fr(hc as f64);
        let mut grads = WeightGrads {
            norm_gain: vec![T::ZERO; width],
            down: vec![T::ZERO; rank * width],
            up: vec![T::ZERO; width * rank],
            inject: self.w.inject.map(|_| vec![T::ZERO; hc * width]),
        };
        let mut dx = vec![T::ZERO; rows * width];
        for r in 0..rows {
            let n = &saved.normed[r * width..(r + 1) * width];
            let gate = &saved.gate[r * width..(r + 1) * width];
            let z = &saved.pre_act[r * rank..(r + 1) * rank];
            let mut dn = vec![T::ZERO; width];

            // read = mean_g(gate * n)
            let mut dlogit = vec![T::ZERO; width];
            for g in 0..hc {
                for j in 0..d {
                    let o = g * d + j;
                    let dr = dread[r * d + j] / hc_t;
                    dn[o] += dr * gate[o];
                    dlogit[o] = dr * n[o] * gate[o] * (T::ONE - gate[o]);
                }
            }
            // gate = sigmoid(up . silu(z))
            let sig_z: Vec<T> = z.iter().map(|&v| sigmoid(v)).collect();
            let hidden: Vec<T> = z.iter().zip(&sig_z).map(|(&v, &s)| v * s).collect();
            let mut dhidden = vec![T::ZERO; rank];
            for (o, &dl) in dlogit.iter().enumerate() {
                for k in 0..rank {
                    grads.up[o * rank + k] += dl * hidden[k];
                    dhidden[k] += self.w.up[o * rank + k] * dl;
                }
            }
            // z = down . n / hc
            for k in 0..rank {
                let dz = dhidden[k] * sig_z[k] * (T::ONE + z[k] * (T::ONE - sig_z[k])) / hc_t;
                for i in 0..width {
                    grads.down[k * width + i] += dz * n[i];
                    dn[i] += self.w.down[k * width + i] * dz;
                }
            }
            // inject = 2 sigmoid(W n / hc)
            if let (Some(wi), Some(gi)) = (self.w.inject, grads.inject.as_mut()) {
                for g in 0..hc {
                    let s = inject[r * hc + g] / T::fr(2.0);
                    let dq = dinject[r * hc + g] * T::fr(2.0) * s * (T::ONE - s) / hc_t;
                    for i in 0..width {
                        gi[g * width + i] += dq * n[i];
                        dn[i] += wi[g * width + i] * dq;
                    }
                }
            }
            // n = x * inv * (1 + w), per stream
            for g in 0..hc {
                let inv = saved.inv_rms[r * hc + g];
                let (mut proj, mut count) = (T::ZERO, T::ZERO);
                for j in 0..d {
                    let o = g * d + j;
                    let xhat = x[r * width + o] * inv;
                    grads.norm_gain[o] += dn[o] * xhat;
                    proj += dn[o] * (T::ONE + self.w.norm_gain[o]) * xhat;
                    count += T::ONE;
                }
                for j in 0..d {
                    let o = g * d + j;
                    let xhat = x[r * width + o] * inv;
                    dx[r * width + o] = inv * (dn[o] * (T::ONE + self.w.norm_gain[o]) - xhat * proj / count);
                }
            }
        }
        Ok((dx, grads))
    }
}

/// `out [rows, hc d] = x + block_out (x) inject`: stream `g` of a token gets `x_g + inject_g * block_out`.
pub fn write<T: Fp>(x: &[T], block_out: &[T], inject: &[T], shape: Shape, rows: usize) -> Result<Vec<T>, String> {
    let Shape { hc, d, .. } = shape;
    check_write(shape, rows, x.len(), block_out.len(), inject.len())?;
    let mut out = x.to_vec();
    for r in 0..rows {
        for g in 0..hc {
            let gain = inject[r * hc + g];
            for j in 0..d {
                out[r * hc * d + g * d + j] += gain * block_out[r * d + j];
            }
        }
    }
    Ok(out)
}

/// Gradients of [`write`] given `dout [rows, hc d]`: `(dblock [rows, d], dinject [rows, hc])`. The gradient of `x`
/// is `dout` itself (the identity path).
pub fn write_backward<T: Fp>(
    block_out: &[T],
    inject: &[T],
    dout: &[T],
    shape: Shape,
    rows: usize,
) -> Result<(Vec<T>, Vec<T>), String> {
    let Shape { hc, d, .. } = shape;
    check_write(shape, rows, dout.len(), block_out.len(), inject.len())?;
    let mut dblock = vec![T::ZERO; rows * d];
    let mut dinject = vec![T::ZERO; rows * hc];
    for r in 0..rows {
        for g in 0..hc {
            for j in 0..d {
                let go = dout[r * hc * d + g * d + j];
                dblock[r * d + j] += go * inject[r * hc + g];
                dinject[r * hc + g] += go * block_out[r * d + j];
            }
        }
    }
    Ok((dblock, dinject))
}

fn check_write(shape: Shape, rows: usize, streams: usize, block: usize, inject: usize) -> Result<(), String> {
    shape.validate()?;
    if streams != rows * shape.width() || block != rows * shape.d || inject != rows * shape.hc {
        return Err(format!(
            "gated residual write: streams {streams}, block output {block}, inject {inject} do not match {rows} rows of hc {} d {}",
            shape.hc, shape.d
        ));
    }
    Ok(())
}

fn dot<T: Fp>(a: &[T], b: &[T]) -> T {
    a.iter().zip(b).fold(T::ZERO, |acc, (&x, &y)| acc + x * y)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: Shape = Shape { hc: 3, d: 5, rank: 4, eps: 1e-6 };
    const ROWS: usize = 2;

    fn fill(n: usize, seed: u64, scale: f64) -> Vec<f64> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 2.0 * scale
            })
            .collect()
    }

    struct Params {
        gain: Vec<f64>,
        down: Vec<f64>,
        up: Vec<f64>,
        inject: Option<Vec<f64>>,
    }

    impl Params {
        fn new(with_inject: bool) -> Self {
            let w = SHAPE.width();
            Self {
                gain: fill(w, 1, 0.3),
                down: fill(SHAPE.rank * w, 2, 0.6),
                up: fill(w * SHAPE.rank, 3, 0.8),
                inject: with_inject.then(|| fill(SHAPE.hc * w, 4, 0.7)),
            }
        }
        fn weights(&self) -> Weights<'_, f64> {
            Weights { norm_gain: &self.gain, down: &self.down, up: &self.up, inject: self.inject.as_deref() }
        }
        fn mixer(&self) -> Mixer<'_, f64> {
            Mixer::new(SHAPE, self.weights()).unwrap()
        }
    }

    /// `sum(read * cr) + sum(inject * ci)`, the scalar loss whose gradient the backward must return.
    fn loss(m: &Mixer<f64>, x: &[f64], cr: &[f64], ci: &[f64]) -> f64 {
        let f = m.forward(x, ROWS).unwrap();
        dot(&f.read, cr) + dot(&f.inject, ci)
    }

    fn check(with_inject: bool) {
        let p = Params::new(with_inject);
        let x = fill(ROWS * SHAPE.width(), 5, 1.5);
        let cr = fill(ROWS * SHAPE.d, 6, 1.0);
        let ci = if with_inject { fill(ROWS * SHAPE.hc, 7, 1.0) } else { vec![] };
        let m = p.mixer();
        let f = m.forward(&x, ROWS).unwrap();
        let (dx, g) = m.backward(&x, &f.saved, &f.inject, &cr, &ci, ROWS).unwrap();

        let h = 1e-6;
        let rel = |analytic: f64, fd: f64| (analytic - fd).abs() / (1e-3 + analytic.abs().max(fd.abs()));
        let fd_x = |i: usize| {
            let (mut a, mut b) = (x.clone(), x.clone());
            a[i] += h;
            b[i] -= h;
            (loss(&m, &a, &cr, &ci) - loss(&m, &b, &cr, &ci)) / (2.0 * h)
        };
        for i in 0..x.len() {
            assert!(rel(dx[i], fd_x(i)) < 1e-6, "dx[{i}] {} vs {}", dx[i], fd_x(i));
        }
        let perturbed = |pick: fn(&mut Params) -> &mut Vec<f64>, i: usize, delta: f64| {
            let mut q = Params { gain: p.gain.clone(), down: p.down.clone(), up: p.up.clone(), inject: p.inject.clone() };
            pick(&mut q)[i] += delta;
            loss(&q.mixer(), &x, &cr, &ci)
        };
        let pickers: [(&str, fn(&mut Params) -> &mut Vec<f64>, &Vec<f64>); 3] = [
            ("gain", |q| &mut q.gain, &g.norm_gain),
            ("down", |q| &mut q.down, &g.down),
            ("up", |q| &mut q.up, &g.up),
        ];
        for (name, pick, analytic) in pickers {
            for i in 0..analytic.len() {
                let fd = (perturbed(pick, i, h) - perturbed(pick, i, -h)) / (2.0 * h);
                assert!(rel(analytic[i], fd) < 1e-6, "d{name}[{i}] {} vs {fd}", analytic[i]);
            }
        }
        if let Some(analytic) = &g.inject {
            let pick: fn(&mut Params) -> &mut Vec<f64> = |q| q.inject.as_mut().unwrap();
            for i in 0..analytic.len() {
                let fd = (perturbed(pick, i, h) - perturbed(pick, i, -h)) / (2.0 * h);
                assert!(rel(analytic[i], fd) < 1e-6, "dinject_w[{i}] {} vs {fd}", analytic[i]);
            }
        } else {
            assert!(g.inject.is_none());
        }
    }

    #[test]
    fn the_backward_matches_finite_differences_with_inject() {
        check(true);
    }

    #[test]
    fn the_read_only_mixer_backward_matches_finite_differences() {
        check(false);
    }

    #[test]
    fn the_write_backward_matches_finite_differences() {
        let x = fill(ROWS * SHAPE.width(), 8, 1.0);
        let block = fill(ROWS * SHAPE.d, 9, 1.0);
        let inject = fill(ROWS * SHAPE.hc, 10, 1.0);
        let c = fill(ROWS * SHAPE.width(), 11, 1.0);
        let obj = |b: &[f64], i: &[f64]| dot(&write(&x, b, i, SHAPE, ROWS).unwrap(), &c);
        let (dblock, dinject) = write_backward(&block, &inject, &c, SHAPE, ROWS).unwrap();
        let h = 1e-6;
        for j in 0..block.len() {
            let (mut a, mut b) = (block.clone(), block.clone());
            a[j] += h;
            b[j] -= h;
            let fd = (obj(&a, &inject) - obj(&b, &inject)) / (2.0 * h);
            assert!((dblock[j] - fd).abs() < 1e-8, "dblock[{j}]");
        }
        for j in 0..inject.len() {
            let (mut a, mut b) = (inject.clone(), inject.clone());
            a[j] += h;
            b[j] -= h;
            let fd = (obj(&block, &a) - obj(&block, &b)) / (2.0 * h);
            assert!((dinject[j] - fd).abs() < 1e-8, "dinject[{j}]");
        }
    }

    #[test]
    fn a_token_decoded_alone_equals_its_row_of_a_batch() {
        let p = Params::new(true);
        let m = p.mixer();
        let x = fill(ROWS * SHAPE.width(), 12, 1.0);
        let batch = m.forward(&x, ROWS).unwrap();
        let w = SHAPE.width();
        let last = m.forward(&x[w..], 1).unwrap();
        assert_eq!(last.read, batch.read[SHAPE.d..]);
        assert_eq!(last.inject, batch.inject[SHAPE.hc..]);
    }

    #[test]
    fn mismatched_shapes_are_errors() {
        let p = Params::new(true);
        let w = p.weights();
        let bad = |s: Shape, w: Weights<f64>| Mixer::new(s, w).err().expect("must be rejected");
        assert!(bad(Shape { rank: 0, ..SHAPE }, w).contains("positive"));
        assert!(bad(Shape { eps: f64::NAN, ..SHAPE }, w).contains("eps"));
        assert!(bad(SHAPE, Weights { down: &p.down[1..], ..w }).contains("input_mix_weight_down"));
        assert!(bad(SHAPE, Weights { inject: Some(&p.up), ..w }).contains("block_inject_weight"));
        let m = p.mixer();
        assert!(m.forward(&[0.0; 7], 1).unwrap_err().contains("stream input"));
        let x = fill(SHAPE.width(), 13, 1.0);
        let f = m.forward(&x, 1).unwrap();
        assert!(m.backward(&x, &f.saved, &f.inject, &[0.0; 4], &[0.0; 3], 1).unwrap_err().contains("read gradient"));
        assert!(write(&x, &[0.0; 5], &[0.0; 2], SHAPE, 1).unwrap_err().contains("do not match"));
    }
}
