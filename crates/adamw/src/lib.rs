// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reproducible training for its clients: one
// optimizer definition that every trainer and device kernel agrees with. If
// your team needs expertise in optimizer numerics then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The one host AdamW step.
//!
//! [`Adam::update`] is `torch.optim.AdamW` on one f32 element and the CPU reference every device AdamW kernel is
//! gated against (`optim` re-exports it and runs it from its update rules). [`Adam64`] is the same arithmetic in
//! f64, for a host trainer whose state is f64 (camera, lens and photometric parameters, a small projection head).
//! Both take their bias corrections from [`bias_correction`], and a clipped step takes its gradient multiplier from
//! [`grad_multiplier`]; [`NamedMoments`] holds the moments of a trainer that keys its parameters by name.
//!
//! A leaf crate with no dependencies: a trainer at any layer steps through it without pulling the device stack.

use std::collections::HashMap;

/// AdamW's moment decay rates and denominator epsilon. The default is
/// `torch.optim.AdamW`'s; a run that wants others (β2 0.95 is common for
/// large language models) sets them, and every optimiser in the tree
/// honours them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Adam {
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
}

impl Default for Adam {
    fn default() -> Adam {
        Adam { beta1: 0.9, beta2: 0.999, eps: 1e-8 }
    }
}

/// What every gradient is multiplied by before an AdamW update, given the
/// raw gradient's sum of squares: `extra_scale` (a `1/K` accumulation
/// average) times the clip coefficient of the scaled gradient,
/// `min(1, clip / (‖g · extra_scale‖ + 1e-6))` - torch's `clip_grad_norm_` on
/// the averaged gradient. The device optimiser's clip kernels compute the same.
pub fn grad_multiplier(raw_sum_sq: f64, clip: Option<f32>, extra_scale: f32) -> f32 {
    match clip {
        None => extra_scale,
        Some(max_norm) => {
            let norm = raw_sum_sq.sqrt() as f32 * extra_scale;
            extra_scale * (max_norm / (norm + 1e-6)).min(1.0)
        }
    }
}

/// Adam's bias correction `1 - beta^t` at 1-based step `t`, in f64 by square-and-multiply.
///
/// Not `powi`: LLVM folds `powi` of a step known at compile time to the correctly rounded power but multiplies in
/// the operand's precision at run time, so the same step gave two f32 results in one optimised binary (0.99^3 in f32:
/// 0.97029907 folded, 0.97029901 multiplied), and an update depended on whether its step number was a constant where
/// it was inlined. Explicit multiplications are folded exactly as they run, and f64 carries enough bits that the f32
/// result is the correctly rounded one.
pub fn bias_correction(beta: f64, t: u32) -> f64 {
    let (mut power, mut base, mut e) = (1.0f64, beta, t);
    while e > 0 {
        if e & 1 == 1 {
            power *= base;
        }
        base *= base;
        e >>= 1;
    }
    1.0 - power
}

impl Adam {
    /// The two bias corrections at 1-based step `t`: `1 - beta^t` ([`bias_correction`]), rounded once to f32. Every
    /// AdamW of the workspace takes them from here, the device kernels too (they receive them with the step's rate).
    pub fn bias_corrections(&self, t: u32) -> (f32, f32) {
        (bias_correction(f64::from(self.beta1), t) as f32, bias_correction(f64::from(self.beta2), t) as f32)
    }

    /// One element of a decoupled-weight-decay AdamW step, as `adamw.wgsl`
    /// computes it: `g` already carries any grad scale and clip coefficient,
    /// `bc` is [`Self::bias_corrections`] at this step.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn update(&self, bc: (f32, f32), lr: f32, wd: f32, g: f32, w: &mut f32, m: &mut f32, v: &mut f32) {
        *m = self.beta1 * *m + (1.0 - self.beta1) * g;
        *v = self.beta2 * *v + (1.0 - self.beta2) * g * g;
        let (mhat, vhat) = (*m / bc.0, *v / bc.1);
        *w -= lr * wd * *w;
        *w -= lr * mhat / (vhat.sqrt() + self.eps);
    }

    /// [`Self::update`] over whole slices, every gradient multiplied by `scale`.
    #[allow(clippy::too_many_arguments)]
    pub fn update_slice(&self, t: u32, lr: f32, wd: f32, scale: f32, w: &mut [f32], m: &mut [f32], v: &mut [f32], g: &[f32]) {
        let bc = self.bias_corrections(t);
        for i in 0..w.len() {
            self.update(bc, lr, wd, g[i] * scale, &mut w[i], &mut m[i], &mut v[i]);
        }
    }
}

/// [`Adam`] in f64, for a host trainer whose parameters or state are f64. No weight decay: the step is returned, not
/// applied, because such a trainer moves its parameter through its own map (a rotation composed onto a pose, a
/// focal length scaled by the exponential of its step).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Adam64 {
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
}

impl Adam64 {
    /// β 0.9 and 0.999 with the given denominator epsilon.
    pub fn with_eps(eps: f64) -> Adam64 {
        Adam64 { beta1: 0.9, beta2: 0.999, eps }
    }

    /// The two bias corrections at 1-based step `t` ([`bias_correction`]).
    pub fn bias_corrections(&self, t: u32) -> (f64, f64) {
        (bias_correction(self.beta1, t), bias_correction(self.beta2, t))
    }

    /// Fold gradient `g` into the moments.
    #[inline]
    pub fn moments(&self, g: f64, m: &mut f64, v: &mut f64) {
        *m = self.beta1 * *m + (1.0 - self.beta1) * g;
        *v = self.beta2 * *v + (1.0 - self.beta2) * g * g;
    }

    /// The descent of rate `lr` the moments ask for, `lr m̂ / (√v̂ + eps)`: subtract it from the parameter.
    #[inline]
    pub fn descent(&self, bc: (f64, f64), lr: f64, m: f64, v: f64) -> f64 {
        lr * (m / bc.0) / ((v / bc.1).sqrt() + self.eps)
    }

    /// [`Self::moments`] then [`Self::descent`].
    #[inline]
    pub fn step(&self, bc: (f64, f64), lr: f64, g: f64, m: &mut f64, v: &mut f64) -> f64 {
        self.moments(g, m, v);
        self.descent(bc, lr, *m, *v)
    }
}

/// AdamW state for a trainer whose parameters live in HOST memory, keyed by
/// parameter name.
///
/// A host trainer that owns its weights as a `name -> values` map needs
/// exactly two things from the optimiser: the moments for a parameter,
/// allocated on first use, and a step that IS [`Adam::update_slice`]. Owning
/// the map here is what stops a trainer from keeping its own
/// `HashMap<String, (m, v)>` and re-deciding the first step's initialisation
/// and the shape checks.
pub struct NamedMoments {
    adam: Adam,
    moments: HashMap<String, (Vec<f32>, Vec<f32>)>,
}

impl NamedMoments {
    pub fn new(adam: Adam) -> NamedMoments {
        NamedMoments { adam, moments: HashMap::new() }
    }

    /// Step with `adam` from now on, keeping every stored moment: a trainer whose hyper-parameters arrive with each
    /// step (a resumed run restores its moments before the first step names them).
    pub fn set_adam(&mut self, adam: Adam) {
        self.adam = adam;
    }

    /// Step `name`'s weights `w` in place from gradient `g`: allocate the
    /// moments on first use, then [`Adam::update_slice`] with `scale` on the
    /// gradient (an accumulation average and/or clip coefficient).
    ///
    /// Refuses a gradient whose length differs from `w`, or from the moments
    /// already stored for `name` - a trainer that mixed up two parameters
    /// must see that as an error, not as a silent partial update.
    #[allow(clippy::too_many_arguments)]
    pub fn step(&mut self, t: u32, lr: f32, wd: f32, scale: f32, name: &str, w: &mut [f32], g: &[f32]) -> Result<(), String> {
        let (m, v) = self.moments.entry(name.to_string()).or_insert_with(|| (vec![0.0; w.len()], vec![0.0; w.len()]));
        if g.len() != w.len() {
            return Err(format!("{name}: {} gradient values for {} weights", g.len(), w.len()));
        }
        if m.len() != w.len() || v.len() != w.len() {
            return Err(format!("{name}: moments hold {} and {} values for {} weights", m.len(), v.len(), w.len()));
        }
        self.adam.update_slice(t, lr, wd, scale, w, m, v, g);
        Ok(())
    }

    /// Install the moments of `name` (a resumed run's saved state), refusing a pair whose lengths differ.
    pub fn restore(&mut self, name: &str, m: Vec<f32>, v: Vec<f32>) -> Result<(), String> {
        if m.len() != v.len() {
            return Err(format!("{name}: moments hold {} and {} values", m.len(), v.len()));
        }
        self.moments.insert(name.to_string(), (m, v));
        Ok(())
    }

    /// The moments stored for `name`, when it has been stepped.
    pub fn moments(&self, name: &str) -> Option<(&[f32], &[f32])> {
        self.moments.get(name).map(|(m, v)| (&m[..], &v[..]))
    }

    /// How many parameters have state.
    pub fn len(&self) -> usize {
        self.moments.len()
    }

    pub fn is_empty(&self) -> bool {
        self.moments.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A step's bias corrections are the same bits whether the step number is known when the code is compiled or
    /// only when it runs: an optimised build folded `powi` of a constant step to the correctly rounded power while a
    /// run-time step multiplied, so the same step differed by a rounding in two places of one binary.
    #[test]
    fn bias_corrections_do_not_depend_on_whether_the_step_is_known_at_compile_time() {
        let adam = Adam { beta1: 0.9, beta2: 0.99, eps: 1e-6 };
        assert_eq!(adam.bias_corrections(3), adam.bias_corrections(std::hint::black_box(3)));
        assert_eq!(adam.bias_corrections(7), adam.bias_corrections(std::hint::black_box(7)));
        // The documented value: 1 - beta^t, rounded once to f32.
        for t in [1u32, 2, 3, 10, 1000, 100_000] {
            let want = |b: f32| (1.0 - f64::from(b).powf(f64::from(t))) as f32;
            assert_eq!(adam.bias_corrections(std::hint::black_box(t)), (want(0.9), want(0.99)), "t = {t}");
        }
    }

    /// Spec: the f64 step is the f32 one's arithmetic (torch's AdamW without decay): the first step moves by `lr`
    /// against the gradient's sign in both, through the same moments up to f32 rounding.
    #[test]
    fn the_f64_step_is_the_f32_step_in_f64() {
        let (a32, a64) = (Adam { eps: 1e-12, ..Adam::default() }, Adam64::with_eps(1e-12));
        let (mut w, mut m, mut v) = (1.0f32, 0.0f32, 0.0f32);
        a32.update(a32.bias_corrections(1), 0.5, 0.0, -2.0, &mut w, &mut m, &mut v);
        let (mut m64, mut v64) = (0.0f64, 0.0f64);
        let d = a64.step(a64.bias_corrections(1), 0.5, -2.0, &mut m64, &mut v64);
        assert!((d + 0.5).abs() < 1e-9 && (w - 1.5).abs() < 1e-6, "descent {d}, weight {w}");
        assert!((m64 - f64::from(m)).abs() < 1e-6 && (v64 - f64::from(v)).abs() < 1e-6);
    }

    /// Spec: the clip multiplier is torch's `clip_grad_norm_` coefficient on the averaged gradient, never above 1.
    #[test]
    fn the_clip_multiplier_scales_the_norm_down_to_the_clip_and_never_up() {
        assert_eq!(grad_multiplier(25.0, None, 0.5), 0.5);
        assert!((grad_multiplier(25.0, Some(1.0), 1.0) - 1.0 / (5.0 + 1e-6)).abs() < 1e-7);
        assert_eq!(grad_multiplier(0.04, Some(1.0), 1.0), 1.0);
    }
}
