// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pretraining objectives whose total gradient is proven against
// finite differences for its clients. If your team needs expertise in verifying composite training objectives then
// you can procure our services by sending an email to info@swedishembedded.com.

//! Gradient-check gate for the composable auxiliary objectives (`model::objectives`, PT-B14): the TOTAL objective a
//! step trains, the next-token cross-entropy plus every term at once, against central differences.
//!
//! * On the f64 oracle (a two-layer causal model written in the harness) every parameter's and every auxiliary
//!   head's directional derivative matches its f64 central difference to 1e-6 relative to the gradient's scale, for
//!   each distillation form (full, top-K with the tail as a bucket, top-K renormalized) beside z-loss, label
//!   smoothing, two multi-token heads, an intermediate head and two hidden-state alignments (MSE and cosine); a term
//!   outside its interval contributes nothing.
//! * On a tiny qwen3, through its seams, the same objective passes the backend's f32 directional check at the
//!   tolerance of the other whole-objective gates (`champion_kl_fd`).
//! * On a tiny Ouro, the head terms taken over its exit distribution (every pass, weighted by its exit probability,
//!   the gradient reaching the exit gates) and an intermediate head on the final pass, beside the exit-weighted loss,
//!   pass the same directional check (the tolerance of `ouro_fd`), the gates' parameters included.

use gradcheck::{check_objectives_oracle, check_objectives_oracle_ensemble, check_objectives_ouro, check_objectives_qwen3};
use model::objectives::ObjectiveSpec;

fn spec(distill: &str) -> ObjectiveSpec {
    let json = r#"[{"term": "z_loss", "weight": 0.05}, {"term": "label_smoothing", "weight": 0.1},
        {"term": {"multi_token": {"offset": 2}}, "weight": 0.3}, {"term": {"multi_token": {"offset": 3}}, "weight": 0.2},
        {"term": {"intermediate_head": {"layer": 1}}, "weight": 0.4}, {"term": {"distill": DISTILL}, "weight": 0.5},
        {"term": {"hidden_align": {"layer": 1, "teacher_layer": 1, "loss": "mse"}}, "weight": 0.25},
        {"term": {"hidden_align": {"layer": 2, "teacher_layer": 1, "loss": "cosine"}}, "weight": 0.15}]"#;
    ObjectiveSpec::parse(&json.replace("DISTILL", distill)).unwrap()
}

const DISTILL: [&str; 3] = [r#"{"temperature": 1.5}"#, r#"{"temperature": 2.0, "top_k": 3, "tail": "bucket"}"#, r#"{"top_k": 4, "tail": "renormalize"}"#];

#[brain_testutil::test]
fn the_total_objective_matches_f64_central_differences_on_the_oracle() {
    for (k, distill) in DISTILL.iter().enumerate() {
        for seed in [3u64, 29] {
            let checks = check_objectives_oracle(&spec(distill), seed ^ k as u64);
            assert_eq!(checks.len(), 7 + 5, "every parameter (7) and every auxiliary head (5) was checked");
            for (name, analytic, numeric) in &checks {
                let scale = analytic.abs().max(numeric.abs()).max(1e-3);
                assert!((analytic - numeric).abs() <= 1e-6 * scale, "{distill}, seed {seed}: {name}: analytic {analytic} vs numeric {numeric}");
                assert!(analytic.abs() > 1e-9, "{distill}, seed {seed}: {name}: the gradient is dead");
            }
        }
    }
    // A term outside its interval adds nothing: with every term starting at update 2, update 1 is the bare
    // cross-entropy, whose gradient the oracle's own backward gives (the heads are checked only while live).
    let later = ObjectiveSpec::parse(r#"[{"term": "z_loss", "weight": 5.0, "from": 2}, {"term": {"multi_token": {"offset": 2}}, "weight": 3.0, "from": 2}]"#).unwrap();
    for (name, analytic, numeric) in check_objectives_oracle(&later, 11) {
        let scale = analytic.abs().max(numeric.abs()).max(1e-3);
        assert!((analytic - numeric).abs() <= 1e-6 * scale, "inactive terms: {name}: {analytic} vs {numeric}");
    }
}

/// The total objective with an ensemble teacher (the mean of three teachers' distributions as the distillation
/// target, each form) matches f64 central differences on the oracle,
/// and the ensemble is refused where it cannot be read.
#[brain_testutil::test]
fn the_total_objective_with_an_ensemble_teacher_matches_f64_central_differences() {
    let ensemble = |distill: &str| {
        let json = r#"[{"term": "z_loss", "weight": 0.05}, {"term": {"multi_token": {"offset": 2}}, "weight": 0.3},
            {"term": {"intermediate_head": {"layer": 1}}, "weight": 0.4}, {"term": {"distill": DISTILL}, "weight": 0.5}]"#;
        ObjectiveSpec::parse(&json.replace("DISTILL", distill)).unwrap()
    };
    for (k, distill) in DISTILL.iter().enumerate() {
        for seed in [5u64, 31] {
            let checks = check_objectives_oracle_ensemble(&ensemble(distill), seed ^ k as u64, 2);
            assert_eq!(checks.len(), 7 + 2, "every parameter (7) and every auxiliary head (2) was checked");
            for (name, analytic, numeric) in &checks {
                let scale = analytic.abs().max(numeric.abs()).max(1e-3);
                assert!((analytic - numeric).abs() <= 1e-6 * scale, "{distill}, seed {seed}: {name}: analytic {analytic} vs numeric {numeric}");
                assert!(analytic.abs() > 1e-9, "{distill}, seed {seed}: {name}: the gradient is dead");
            }
        }
    }
    assert!(spec(DISTILL[0]).check_ensemble(1).unwrap_err().contains("hidden_align"), "hidden_align with an ensemble is refused");
    assert!(ObjectiveSpec::parse(r#"[{"term": "z_loss", "weight": 1.0}]"#).unwrap().check_ensemble(1).unwrap_err().contains("distill"));
    assert!(ensemble(DISTILL[0]).check_ensemble(8).unwrap_err().contains("at most 8"));
}

const ATOL: f32 = 4e-3;
const RTOL: f32 = 8.0e-2;

#[brain_testutil::test]
fn the_total_objective_is_differentiated_exactly_through_the_qwen3_seams() {
    if brain_testutil::gpu_tests_skipped() {
        return;
    }
    for (k, distill) in DISTILL.iter().enumerate().take(2) {
        let report = check_objectives_qwen3(&spec(distill), 5 + k as u64);
        report.print();
        assert!(report.checks.len() > 10, "every tensor and head was checked");
        let fails = report.failures(ATOL, RTOL);
        assert!(fails.is_empty(), "{distill}: {:?}", fails.iter().map(|c| (&c.param, c.analytic, c.numeric)).collect::<Vec<_>>());
        let dead = report.dead_gradients();
        assert!(dead.is_empty(), "{distill}: silently-dead gradients {:?}", dead.iter().map(|c| (&c.param, c.analytic, c.numeric)).collect::<Vec<_>>());
    }
}

#[brain_testutil::test]
fn the_total_objective_is_differentiated_exactly_through_the_ouro_seams() {
    if brain_testutil::gpu_tests_skipped() {
        return;
    }
    let spec = ObjectiveSpec::parse(
        r#"[{"term": "z_loss", "weight": 0.05}, {"term": "label_smoothing", "weight": 0.1},
            {"term": {"multi_token": {"offset": 2}}, "weight": 0.3}, {"term": {"intermediate_head": {"layer": 1}}, "weight": 0.4}]"#,
    )
    .unwrap();
    for seed in [3u64, 11] {
        let report = check_objectives_ouro(&spec, seed);
        report.print();
        assert!(report.checks.iter().any(|c| c.param == "gate.weight") && report.checks.iter().any(|c| c.param == "multi_token@2.head"), "the gates and the heads were checked");
        let fails = report.failures(ATOL, RTOL);
        assert!(fails.is_empty(), "seed {seed}: {:?}", fails.iter().map(|c| (&c.param, c.analytic, c.numeric)).collect::<Vec<_>>());
        let dead = report.dead_gradients();
        assert!(dead.is_empty(), "seed {seed}: silently-dead gradients {:?}", dead.iter().map(|c| (&c.param, c.analytic, c.numeric)).collect::<Vec<_>>());
    }
}
