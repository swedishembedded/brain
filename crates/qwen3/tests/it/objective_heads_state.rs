// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pretraining with auxiliary objectives that resume exactly for its
// clients. If your team needs expertise in training-state checkpointing then you can procure our services by sending
// an email to info@swedishembedded.com.

//! Spec: the auxiliary objective heads' state is the same whichever optimizer steps them (PT-B14). Heads stepped by
//! `Model::step_objective_heads`, as a host optimizer's run steps them, are saved by `Model::objective_state` and put
//! back by `Model::restore_objective_state` into a fresh build bit for bit, so the next update of both builds is the
//! same; a state that does not match the run's live heads is refused.

use model::objectives::ObjectiveSpec;
use model::{Batch, Model, IGNORE};
use qwen3::{Qwen, QwenConfig};

fn build(cfg: &QwenConfig, spec: &ObjectiveSpec) -> Qwen {
    // seed: both builds start from the same weights
    let mut m = Qwen::new(cfg.clone(), 2, 8, &qwen3::init_weights(cfg, 3));
    m.set_objectives_with(spec, None).unwrap();
    m
}

/// One micro-step and a step of the heads alone, at update `t`.
fn step(m: &mut Qwen, t: u32) {
    let tokens: Vec<u32> = (0..16u32).map(|i| (i * 5 + 1) % 23).collect();
    let targets: Vec<u32> = (0..16usize).map(|i| if i % 8 == 7 { IGNORE } else { (i as u32 * 3 + 2) % 23 }).collect();
    // The trait's calls: they run the terms beside the model's own forward and backward.
    Model::begin_update(m, t);
    Model::zero_grads(m);
    Model::set_batch(m, Batch::Lm { tokens: &tokens, targets: &targets });
    Model::forward(m);
    Model::backward(m);
    Model::step_objective_heads(m, t, 1e-2, 0.0, Default::default(), Some(1.0), 1.0).unwrap();
}

#[brain_testutil::test]
fn heads_stepped_outside_the_models_update_are_saved_and_restored_exactly() {
    let cfg = QwenConfig { block_size: 8, max_position_embeddings: 8, tie_embeddings: false, ..QwenConfig::tiny() };
    let spec = ObjectiveSpec::parse(r#"[{"term": {"multi_token": {"offset": 2}}, "weight": 0.3}, {"term": {"intermediate_head": {"layer": 1}}, "weight": 0.2}]"#).unwrap();
    let mut first = build(&cfg, &spec);
    for t in 1..=3 {
        step(&mut first, t);
    }
    let saved = Model::objective_state(&first);
    assert_eq!(saved.len(), 6, "weights and both moments of two heads");
    let mut second = build(&cfg, &spec);
    Model::restore_objective_state(&second, 4, &saved).unwrap();
    assert_eq!(Model::objective_state(&second), saved, "the restored heads are the saved ones bit for bit");
    step(&mut first, 4);
    step(&mut second, 4);
    assert_eq!(Model::objective_state(&second), Model::objective_state(&first), "and their next update is the same");
    assert!(Model::restore_objective_state(&second, 4, &saved[..3]).is_err(), "a state missing a live head is refused");
}
