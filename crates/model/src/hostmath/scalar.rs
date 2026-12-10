// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for verifiable gradient math in
// training stacks for its clients. If your team needs expertise in numerical
// differentiation and finite-difference oracles then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The one scalar abstraction behind every block math that is generic over
//! `f32` and `f64`.
//!
//! A hand-written backward is only trusted once an `f64` finite-difference
//! oracle agrees with it, and `f32` rounding noise swamps a central difference.
//! So the reference math is written once over [`Fp`] and instantiated at `f32`
//! (what ships) and `f64` (what the gradcheck differentiates).

use std::fmt::Debug;
use std::iter::Sum;
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

/// A floating-point scalar the reference math runs on: implemented for `f32`
/// and `f64` only.
pub trait Fp:
    Copy
    + Send
    + Sync
    + Debug
    + PartialOrd
    + Sum
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + 'static
{
    /// Additive identity.
    const ZERO: Self;
    /// Multiplicative identity.
    const ONE: Self;
    /// `v` rounded to this type.
    fn from_f64(v: f64) -> Self;
    /// Widen to `f64` (exact).
    fn to_f64(self) -> f64;
    /// `e^x`.
    fn exp(self) -> Self;
    /// Natural logarithm.
    fn ln(self) -> Self;
    /// Square root.
    fn sqrt(self) -> Self;
    /// Hyperbolic tangent.
    fn tanh(self) -> Self;
    /// Absolute value.
    fn abs(self) -> Self;
    /// Larger of two values (`self` when either is NaN, unlike `f32::max`).
    fn max(self, other: Self) -> Self;
    /// `y[o] = Σ_i w[o·inn+i]·x[i]` - the hot inner product of every linear.
    /// `f32` takes the parallel host matvec; `f64` (oracle-only sizes) stays
    /// serial.
    fn matvec(w: &[Self], x: &[Self], out: usize, inn: usize) -> Vec<Self>;
}

macro_rules! fp_impl {
    ($t:ty, $matvec:expr) => {
        impl Fp for $t {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            #[inline]
            fn from_f64(v: f64) -> Self {
                v as $t
            }
            #[inline]
            fn to_f64(self) -> f64 {
                self as f64
            }
            #[inline]
            fn exp(self) -> Self {
                <$t>::exp(self)
            }
            #[inline]
            fn ln(self) -> Self {
                <$t>::ln(self)
            }
            #[inline]
            fn sqrt(self) -> Self {
                <$t>::sqrt(self)
            }
            #[inline]
            fn tanh(self) -> Self {
                <$t>::tanh(self)
            }
            #[inline]
            fn abs(self) -> Self {
                <$t>::abs(self)
            }
            #[inline]
            fn max(self, other: Self) -> Self {
                if other > self {
                    other
                } else {
                    self
                }
            }
            fn matvec(w: &[Self], x: &[Self], out: usize, inn: usize) -> Vec<Self> {
                $matvec(w, x, out, inn)
            }
        }
    };
}

fn matvec_serial_f64(w: &[f64], x: &[f64], out: usize, inn: usize) -> Vec<f64> {
    (0..out).map(|o| w[o * inn..o * inn + inn].iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}

fp_impl!(f32, super::matvec_par);
fp_impl!(f64, matvec_serial_f64);
