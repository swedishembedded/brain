// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The projected weight gradient, finite-difference checked: the coefficients of a linear trained only in an
//! orthonormal basis agree with central differences of the model's own forward.

#[brain_testutil::test]
fn projected_weight_gradient_matches_finite_differences() {
    // seed: the batch, the weights and the sketch this check's step and tolerance were tuned on
    let report = gradcheck::check_projected_grad(7);
    report.print();
    let bad = report.failures(2e-3, 2e-2);
    assert!(bad.is_empty(), "{} coefficient(s) disagree with finite differences: {bad:#?}", bad.len());
    assert!(report.dead_gradients().is_empty(), "a coefficient received no gradient: {:?}", report.dead_gradients());
}
