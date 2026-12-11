// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The Qwen4 trainer's backward (`qwen4exp::train`, `gradcheck::qwen4exp`) against `f64` central differences of its own
//! forward: every parameter of the synthetic decoder directionally, the shared small tensors per entry, and the
//! recomputing saved-activation policy against keeping.

use gradcheck::qwen4exp::Fixture;
use model::saved::SavedPolicy;

/// `f64` differences at `eps = 1e-5` resolve a derivative to about `1e-9` relative; the bound leaves room for the
/// conditioning of the deepest products, nothing for a wrong term.
const RTOL: f32 = 1e-6;
const ATOL: f32 = 1e-9;

fn assert_report(r: &gradcheck::Report, what: &str) {
    assert!(!r.checks.is_empty(), "{what}: nothing was checked");
    println!("qwen4exp {what}: {} checks, max rel {:.2e}", r.checks.len(), r.max_rel());
    let bad = r.failures(ATOL, RTOL);
    assert!(bad.is_empty(), "{what}: {} disagree with finite differences: {bad:#?}", bad.len());
}

#[brain_testutil::test]
fn every_parameter_matches_finite_differences() {
    let r = gradcheck::check_qwen4exp(7);
    assert_report(&r, "directional");
    // Only the indexer is outside the derivative: its selection is discrete. Everything else must carry gradient.
    for c in &r.checks {
        if c.param.contains(".indexer.") {
            assert_eq!(c.analytic, 0.0, "{}: the indexer has no gradient", c.param);
        } else {
            assert!(c.numeric.abs() > 1e-7, "{}: the loss does not reach it (numeric {:e})", c.param, c.numeric);
        }
    }
}

#[brain_testutil::test]
fn shared_parameters_match_per_entry() {
    assert_report(&gradcheck::check_qwen4exp_shared(11), "per entry");
}

#[brain_testutil::test]
fn recomputing_layers_gives_the_kept_gradients() {
    let f = Fixture::new(3);
    let (kept, recomputed) = (f.grads(SavedPolicy::Keep), f.grads(SavedPolicy::Recompute));
    assert_eq!(kept, recomputed, "a rebuilt layer must give the gradients of the kept one, bit for bit");
}
