// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training a language model's own weights from rollouts collected
// outside the trainer, for its clients. If your team needs expertise in full-weight policy-gradient training then you
// can procure our services by sending an email to info@swedishembedded.com.

//! The policy-gradient objective over the base's own weights (no adapter), on a tiny `qwen35::Qwen35`: the recorded
//! dataset trains them in the direction the advantages push, and what needs a frozen copy of the weights being trained
//! (a reference policy, the start-of-run behaviour proxy) is refused by name when the run is prepared, never read
//! under the live weights.

use model::training::Capability;
use model::{fit_controlled, FitControl, Model, Objective};
use qwen35::config::Qwen35Config;
use qwen35::model::Qwen35;
use rl::objective::external::{BehaviourSource, ExternalPolicyGradient, PolicyGradientConfig, ReferencePolicy};
use rl::objective::pg_loss::PgLoss;

use super::external_policy_gradient::{answer_logprobs, no_kl, opts, write_dataset, Row, T};

/// The tiny decoder with every weight trainable, at the exact fp32 kernels.
fn full_model(seed: u64) -> Qwen35 {
    let cfg = Qwen35Config::tiny();
    let init = qwen35::init::init_weights(&cfg, seed);
    <Qwen35 as Model>::new_with_gemm(cfg, 1, T as u32, &init, gpu_core::provider::library::GemmPrecision::Fp32Reference)
}

fn weights(m: &Qwen35) -> Vec<Vec<f32>> {
    m.param_names().iter().map(|n| m.read_weight(n)).collect()
}

#[test]
fn a_recorded_dataset_trains_the_base_weights_in_the_direction_of_the_advantages() {
    let seed = data::rng::random_seed();
    println!("seed {seed}");
    let m = full_model(seed);
    let (good, bad) = (Row::new(&[1, 2, 3, 4, 5, 6], 3, Some(1.0)), Row::new(&[7, 8, 9, 10, 11, 12], 3, Some(-1.0)));
    let (good_before, bad_before) = (answer_logprobs(&m, &good), answer_logprobs(&m, &bad));
    let before = weights(&m);

    let dir = tempfile::tempdir().unwrap();
    let recorded = |row: &Row, reward: f32| Row { behavior: Some(answer_logprobs(&m, row)), ..Row::rewarded(&row.ids, 3, reward, "g") };
    write_dataset(dir.path(), &[recorded(&good, 1.0), recorded(&bad, -1.0)]);
    let run = opts(6, 2, 2e-2);
    let mut objective = ExternalPolicyGradient::open(dir.path(), &run, PolicyGradientConfig { behaviour: BehaviourSource::Recorded, ..no_kl() }).unwrap();
    let (report, m) = fit_controlled(m, &mut objective, &run, None, FitControl::default()).unwrap();
    assert!(!report.interrupted);

    let (good_after, bad_after) = (answer_logprobs(&m, &good), answer_logprobs(&m, &bad));
    let delta = |after: &[f32], before: &[f32]| after.iter().sum::<f32>() - before.iter().sum::<f32>();
    let (up, down) = (delta(&good_after, &good_before), delta(&bad_after, &bad_before));
    println!("log-prob of the rewarded action {up:+.4}, of the penalised action {down:+.4}");
    assert!(up > 1e-3, "the rewarded action became no more likely: {up}");
    assert!(down < -1e-3, "the penalised action became no less likely: {down}");
    assert!(weights(&m).iter().zip(&before).any(|(a, b)| a != b), "no base weight moved");
}

#[test]
fn what_needs_a_frozen_copy_of_the_weights_being_trained_is_refused_by_name() {
    let rewarded = [Row::rewarded(&[1, 2, 3, 4, 5, 6], 3, 1.0, "g"), Row::rewarded(&[7, 8, 9, 10, 11, 12], 3, 0.0, "g")];
    let recorded: Vec<Row> = {
        let m = full_model(3);
        rewarded.iter().map(|row| Row { behavior: Some(answer_logprobs(&m, row)), ..row.clone() }).collect()
    };
    let kl = |reference| PolicyGradientConfig { loss: PgLoss { kl_beta: 0.05, ..no_kl().loss }, reference, behaviour: BehaviourSource::Recorded, ..no_kl() };
    let cases = [
        ("a reference at the base", kl(ReferencePolicy::Base), &recorded),
        ("a reference at the start of the run", kl(ReferencePolicy::StartOfRun), &recorded),
        ("the start-of-run behaviour proxy", PolicyGradientConfig { behaviour: BehaviourSource::StartOfRunProxy, ..no_kl() }, &rewarded.to_vec()),
    ];
    for (what, cfg, rows) in cases {
        let dir = tempfile::tempdir().unwrap();
        write_dataset(dir.path(), rows);
        let mut objective = ExternalPolicyGradient::open(dir.path(), &opts(1, 1, 1e-2), cfg).unwrap();
        let refusal = Objective::<Qwen35>::prepare(&mut objective, &mut full_model(3)).expect_err(what);
        assert_eq!(refusal.capability, Capability::FrozenReference, "{what}: {refusal}");
    }
}
