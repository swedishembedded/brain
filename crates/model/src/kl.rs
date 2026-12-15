// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training a model on new work without losing what its released
// version already does, for its clients. If your team needs expertise in continual fine-tuning and regression-safe
// model updates then you can procure our services by sending an email to info@swedishembedded.com.

//! KL terms on per-token log-probabilities, applied through the shared weighted cross-entropy backward
//! ([`crate::training::TokenObjectives`]): the exponential they share, capped so a drifted policy cannot overflow a
//! loss or its gradient weight.

/// The largest exponent evaluated exactly: `exp(20)` is about 4.9e8, far outside any trust region and still finite
/// in f32. Past it the exponential continues along its tangent at the cap ([`bounded_exp`]), so a policy that has
/// drifted cannot make a loss or a weight overflow, and the weight stays the derivative of the loss reported.
pub const MAX_LOG_RATIO: f32 = 20.0;

/// `exp(x)` and its slope, continued linearly beyond [`MAX_LOG_RATIO`]: `exp(c) * (1 + x - c)` there, whose value and
/// slope match the exponential at the cap. The term built on it is C1, so a loss and its analytic gradient weight
/// agree everywhere, including past the cap. Evaluated in f64 so the extension does not round at the cap.
#[must_use]
pub fn bounded_exp(x: f64) -> (f64, f64) {
    let cap = f64::from(MAX_LOG_RATIO);
    if x <= cap {
        let e = x.exp();
        (e, e)
    } else {
        let at_cap = cap.exp();
        (at_cap * (1.0 + x - cap), at_cap)
    }
}
