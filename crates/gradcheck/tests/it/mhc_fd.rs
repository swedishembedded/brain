// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The hyper-connection backward (`model::mhc`, `gradcheck::mhc`) against finite differences of the real forward
//! kernels: directionally for every parameter, then per entry for every tensor a reverse pass folds over rows or
//! paths (each mixer's `base` and `scale`, a strided subset of its `fn`, and the input stream, which collects the
//! mixer, collapse and expand paths of the first sublayer). Run under every backend (`BRAIN_DEVICE=cpu` for the JIT).

use gradcheck::mhc::{probe, SUBLAYERS};
use gradcheck::{elementwise_check, elementwise_check_at, CheckModel};

/// The workspace's directional gate.
const ATOL: f32 = 2e-3;
const RTOL: f32 = 2e-2;
/// The per-entry gate's absolute floor: a single-entry central difference of an f32 loss of magnitude ~1e2 at
/// eps 1e-2 resolves a derivative to ~1e-3 (measured: |analytic - numeric| up to 3.6e-3 on entries whose gradient is
/// O(1), with no trend), so entries with a gradient below ~0.1 need this floor; a missing share of a gradient is
/// still caught by RTOL on every entry of size.
const ENTRY_ATOL: f32 = 5e-3;

#[brain_testutil::test]
fn mhc_backward_matches_finite_differences() {
    let report = gradcheck::check_mhc(5);
    report.print();
    let bad = report.failures(ATOL, RTOL);
    assert!(bad.is_empty(), "{} parameter(s) disagree with finite differences: {bad:#?}", bad.len());
    assert!(report.dead_gradients().is_empty(), "dead gradients: {:#?}", report.dead_gradients());
}

#[brain_testutil::test]
fn shared_parameters_match_per_entry() {
    let p = probe(9);
    for s in 0..SUBLAYERS {
        for field in ["base", "scale"] {
            let name = format!("m{s}.{field}");
            let r = elementwise_check(&p, &name, 1e-2);
            let bad = r.failures(ENTRY_ATOL, RTOL);
            assert!(bad.is_empty(), "{name}: {} entr(y/ies) disagree: {bad:#?}", bad.len());
        }
        // fn is [24, 32]: every 7th entry covers every row of the mixer (pre, post and C slots)
        let name = format!("m{s}.fn");
        let n = p.read_weight(&name).len();
        let idx: Vec<usize> = (0..n).step_by(7).collect();
        let r = elementwise_check_at(&p, &name, 1e-2, &idx);
        let bad = r.failures(ENTRY_ATOL, RTOL);
        assert!(bad.is_empty(), "{name}: {} entr(y/ies) disagree: {bad:#?}", bad.len());
    }
    let r = elementwise_check(&p, "x", 1e-2);
    let bad = r.failures(ENTRY_ATOL, RTOL);
    assert!(bad.is_empty(), "x: {} entr(y/ies) disagree: {bad:#?}", bad.len());
}

#[brain_testutil::test]
fn no_parameter_is_disconnected_from_the_loss() {
    let p = probe(11);
    p.zero_grads();
    p.loss();
    p.backward();
    let dead = gradcheck::zero_grad_params(&p, |_| true);
    assert!(dead.is_empty(), "{} parameter(s) received no gradient at all: {dead:?}", dead.len());
}
