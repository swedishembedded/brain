// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training a language model's own weights on a card too small to hold
// their dense gradients, for its clients. If your team needs expertise in memory-bounded full-weight reinforcement
// learning from agent trajectories then you can procure our services by sending an email to
// info@swedishembedded.com.

#![cfg(all(feature = "study", feature = "text-only"))]

//! `brain::ChatFullFineTune::projected_gradients` on a `qwen3` base (toy width, CPU backend): the linears' weight
//! gradients are formed in bases fitted to the model's own activations while the policy gradient trains the base's
//! own weights from recorded rollouts.
//!
//! * the checkpoint it writes makes the actions of well-rewarded rollouts likelier and those of badly rewarded ones
//!   less likely, as the dense run's does, and the run's report names the gradient representation and its rank;
//! * a cancelled run resumes to the weights an uninterrupted run writes, with a basis refit on the step it resumes at;
//! * what the run cannot honour (no resident weights to hold the gradients' bases beside, a refresh without a rank,
//!   an architecture that forms dense gradients) is refused by name before a device is claimed.

use std::path::{Path, PathBuf};

use brain::{BehaviourSource, ChatFullFineTune, FineTuneStatus, PgLoss, PolicyGradientConfig, TrainPrecision};

use crate::chat_fixture::{chat_model_dir, cpu, qwen35_model_dir};

/// (prompt, answer, reward): two actions of well-rewarded rollouts and two of badly rewarded ones, one group.
const ROLLOUTS: [(&str, &str, f64); 4] = [("cab", "bad", 1.0), ("fed", "dad", 1.0), ("ace", "cab", -1.0), ("bag", "egg", -1.0)];
/// The supervised tokens of each answer: three letters and the end-of-turn marker.
const ANSWER_TOKENS: usize = 4;
/// The real vocabulary the synthetic checkpoint carries: its near-uniform policy gives every token `1 / VOCAB`.
const VOCAB: f32 = 151_936.0;
const RANK: u32 = 4;

fn record(prompt: &str, answer: &str, reward: Option<f64>) -> String {
    let mut assistant = serde_json::json!({"role": "assistant", "content": answer, "train": true});
    if reward.is_some() {
        assistant["behavior_logprobs"] = serde_json::json!(vec![-VOCAB.ln(); ANSWER_TOKENS]);
    }
    let mut record = serde_json::json!({"messages": [{"role": "user", "content": prompt, "train": false}, assistant], "tools": []});
    if let Some(r) = reward {
        record["reward"] = serde_json::json!(r);
        record["group"] = serde_json::json!("toy");
    }
    record.to_string()
}

fn write_lines(path: &Path, lines: &[String]) -> PathBuf {
    std::fs::write(path, lines.join("\n")).unwrap();
    path.to_path_buf()
}

fn base(model: &Path) -> String {
    model.join("model.safetensors").to_str().unwrap().to_string()
}

fn rollouts(dir: &Path) -> PathBuf {
    write_lines(&dir.join("rollouts.jsonl"), &ROLLOUTS.iter().map(|(p, a, r)| record(p, a, Some(*r))).collect::<Vec<_>>())
}

/// The mean negative log-likelihood of the actions whose reward has the sign of `sign`, under the weights at `weights`.
fn action_loss(weights: &str, dir: &Path, sign: f64) -> f32 {
    let plain = write_lines(&dir.join("plain.jsonl"), &ROLLOUTS.iter().filter(|(_, _, r)| r * sign > 0.0).map(|(p, a, _)| record(p, a, None)).collect::<Vec<_>>());
    brain::score_chat(weights, None, &plain).expect("scoring").loss.expect("a loss")
}

fn config() -> PolicyGradientConfig {
    PolicyGradientConfig { loss: PgLoss { kl_beta: 0.0, log_kl: false, ..PgLoss::RECORDED }, behaviour: BehaviourSource::Recorded, ..Default::default() }
}

fn projected(model: &Path, out: &Path) -> ChatFullFineTune {
    ChatFullFineTune::from_pretrained(base(model))
        .arch("qwen3")
        .out_dir(out)
        .steps(10)
        .lr(3e-2)
        // seed: runs that are compared with each other need the same stream.
        .seed(7)
        .device(cpu())
        .train_precision(TrainPrecision::parse("weights=bf16").unwrap())
        .projected_gradients(RANK)
        .projection_refresh(2)
        .policy_gradient(config())
}

#[brain_testutil::test]
fn projected_gradients_train_the_base_weights_towards_the_rewarded_actions_and_the_report_names_them() {
    let model = chat_model_dir("projected-pg-direction");
    let dataset = rollouts(&model);
    let (good_before, bad_before) = (action_loss(&base(&model), &model, 1.0), action_loss(&base(&model), &model, -1.0));

    let outcome = projected(&model, &model.join("run")).dataset(&dataset).run().expect("the projected policy-gradient run");
    assert_eq!(outcome.status, FineTuneStatus::Completed);
    let checkpoint = outcome.checkpoint.clone().expect("a checkpoint");
    let (good_after, bad_after) = (action_loss(checkpoint.to_str().unwrap(), &model, 1.0), action_loss(checkpoint.to_str().unwrap(), &model, -1.0));
    println!("rewarded actions {good_before:.4} -> {good_after:.4}, penalised actions {bad_before:.4} -> {bad_after:.4} (loss)");
    assert!(good_after < good_before - 1e-3, "{good_before} -> {good_after}");
    assert!(bad_after > bad_before + 1e-3, "{bad_before} -> {bad_after}");

    let report = outcome.report();
    assert_eq!(report["objective"], "full_policy_gradient");
    assert_eq!(report["gradient"], serde_json::json!({"representation": "projected", "rank": RANK, "refresh_every": 2}), "{report}");
    let dense = ChatFullFineTune::from_pretrained(base(&model)).arch("qwen3").out_dir(model.join("dense")).steps(1).lr(1e-3).seed(7).device(cpu()).policy_gradient(config()).dataset(&dataset).run().expect("the dense run");
    assert_eq!(dense.report()["gradient"], serde_json::json!({"representation": "dense"}));
}

/// A projected policy-gradient run cancelled on the step a basis refit is due resumes to the weights an uninterrupted
/// run writes: the bases and the moments come back with the state, and the resumed run refits where the other did.
#[brain_testutil::test]
fn a_cancelled_projected_run_resumes_to_the_uninterrupted_weights() {
    let model = chat_model_dir("projected-pg-resume");
    let dataset = rollouts(&model);
    let straight = projected(&model, &model.join("straight")).dataset(&dataset).run().expect("the uninterrupted run");

    for stop in [3, 4] {
        let out = model.join(format!("interrupted-{stop}"));
        let state = model.join(format!("interrupted-{stop}.state"));
        let cancel = brain::CancelToken::armed();
        let stopped = projected(&model, &out)
            .dataset(&dataset)
            .resume_state(&state)
            .checkpoint_every(1)
            .run_with(&cancel, |p| {
                if p.step == stop {
                    cancel.cancel();
                }
            })
            .expect("the run that is cancelled");
        assert_eq!((stopped.status, stopped.steps_completed), (FineTuneStatus::Cancelled, stop));

        let resumed = projected(&model, &out).dataset(&dataset).resume_state(&state).checkpoint_every(1).run().expect("the resumed run");
        assert_eq!((resumed.status, resumed.resumed_at, resumed.steps_completed), (FineTuneStatus::Completed, Some(stop), 10));
        assert_eq!(resumed.weights_digest, straight.weights_digest, "stopped at step {stop}: the resumed run's weights are the uninterrupted run's");
    }
}

#[brain_testutil::test]
fn what_a_projected_run_cannot_honour_is_refused_by_name() {
    let model = chat_model_dir("projected-refused");
    let dataset = rollouts(&model);
    let out = model.join("run");
    let refused = |ft: ChatFullFineTune| ft.dataset(&dataset).out_dir(&out).policy_gradient(config()).run().expect_err("refused").to_string();
    let plain = || ChatFullFineTune::from_pretrained(base(&model)).arch("qwen3").steps(2).device(cpu());

    let why = refused(plain().projected_gradients(RANK));
    assert!(why.contains("weights=") && why.contains("projected"), "{why}");
    let why = refused(plain().train_precision(TrainPrecision::parse("weights=bf16").unwrap()).projection_refresh(4));
    assert!(why.contains("projected_gradients") && why.contains("refresh"), "{why}");
    let why = refused(plain().train_precision(TrainPrecision::parse("weights=bf16,window=1").unwrap()).projected_gradients(RANK));
    assert!(why.contains("window") && why.contains("projected"), "{why}");
    let why = refused(plain().train_precision(TrainPrecision::parse("weights=bf16").unwrap()).projected_gradients(0));
    assert!(why.contains("rank"), "{why}");

    let other = qwen35_model_dir("projected-refused-qwen35");
    let why = ChatFullFineTune::from_pretrained(base(&other)).arch("qwen35").train_precision(TrainPrecision::parse("weights=bf16").unwrap()).projected_gradients(RANK).dataset(rollouts(&other)).out_dir(other.join("run")).policy_gradient(config()).device(cpu()).run().expect_err("refused").to_string();
    assert!(why.contains("qwen35") && why.contains("projected"), "{why}");
    assert!(!out.join("checkpoint").exists(), "nothing was trained");
}
