// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Gradient-check gate for the KL-to-champion term ([`model::kl`]) on the shared weighted cross-entropy backward, on
//! whichever backend `BRAIN_DEVICE` selects: the objective a step with rehearsal tokens trains (weighted
//! cross-entropy on its ordinary positions plus the term on its rehearsal positions, over one denominator) against
//! finite differences of that same objective, on two architectures.

use gradcheck::{check_champion_kl_gpt2, check_champion_kl_qwen3, Report};

const ATOL: f32 = 4e-3;
const RTOL: f32 = 8.0e-2;

fn gate(report: Report, what: &str) {
    report.print();
    assert!(!report.checks.is_empty(), "{what}: no gradient was checked");
    let fails = report.failures(ATOL, RTOL);
    assert!(fails.is_empty(), "{what}: gradient check failed for {:?}", fails.iter().map(|c| (&c.param, c.abs_err, c.rel_err)).collect::<Vec<_>>());
    let dead = report.dead_gradients();
    assert!(dead.is_empty(), "{what}: silently-dead gradients {:?}", dead.iter().map(|c| (&c.param, c.analytic, c.numeric)).collect::<Vec<_>>());
}

#[brain_testutil::test]
fn the_champion_kl_term_is_differentiated_exactly_through_the_shared_backward() {
    if brain_testutil::gpu_tests_skipped() {
        return;
    }
    for seed in [5u64, 13] {
        gate(check_champion_kl_qwen3(seed), &format!("tiny qwen3, seed {seed}"));
        gate(check_champion_kl_gpt2(seed), &format!("tiny gpt2, seed {seed}"));
    }
}
