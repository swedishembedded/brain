// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements gradient-checked training stacks for compact perception models for its clients.
// If your team needs expertise in proving that a hand-written backward pass is right then you can procure our
// services by sending an email to info@swedishembedded.com.

//! Scalar helpers of the training graph, generic over [`Fp`].
//!
//! `f64` is the finite-difference oracle (the graph run in double precision shares no code with the analytic
//! backward it checks), `f32` is the trainer. One graph, two instantiations: the oracle and the trainer cannot drift.

use model::hostmath::scalar::Fp;

/// `x` as a graph scalar.
#[inline]
pub fn r<R: Fp>(x: f64) -> R {
    R::from_f64(x)
}

/// Logistic function.
#[inline]
pub fn sigmoid<R: Fp>(x: R) -> R {
    R::ONE / (R::ONE + (-x).exp())
}

/// `x * sigmoid(x)`.
#[inline]
pub fn silu<R: Fp>(x: R) -> R {
    x * sigmoid(x)
}

/// `d/dx silu(x)`.
#[inline]
pub fn silu_grad<R: Fp>(x: R) -> R {
    let s = sigmoid(x);
    s * (R::ONE + x * (R::ONE - s))
}

const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
const GELU_CUBIC: f64 = 0.044715;

/// `GELU` with the tanh approximation.
#[inline]
pub fn gelu_tanh<R: Fp>(x: R) -> R {
    let inner = r::<R>(SQRT_2_OVER_PI) * (x + r::<R>(GELU_CUBIC) * x * x * x);
    r::<R>(0.5) * x * (R::ONE + inner.tanh())
}

/// `d/dx` of [`gelu_tanh`].
#[inline]
pub fn gelu_tanh_grad<R: Fp>(x: R) -> R {
    let inner = r::<R>(SQRT_2_OVER_PI) * (x + r::<R>(GELU_CUBIC) * x * x * x);
    let t = inner.tanh();
    let dinner = r::<R>(SQRT_2_OVER_PI) * (R::ONE + r::<R>(3.0 * GELU_CUBIC) * x * x);
    r::<R>(0.5) * (R::ONE + t) + r::<R>(0.5) * x * (R::ONE - t * t) * dinner
}
