// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training a language model's own weights from the rollouts an agent
// collected, for its clients. If your team needs expertise in full-weight reinforcement learning from agent
// trajectories then you can procure our services by sending an email to info@swedishembedded.com.

#![cfg(feature = "study")]

//! `brain::ChatFullFineTune::policy_gradient` on a `qwen35` base (the 27B's architecture at toy width, CPU backend):
//! the same rollout records and the same streamed feed as the adapter's run train the base's own weights, and the
//! checkpoint it writes makes the actions of well-rewarded rollouts likelier and those of badly rewarded ones less
//! likely. A cancelled run resumes to the weights an uninterrupted run writes; what a full-weight run cannot honour
//! (a reference policy, which needs a frozen copy of the weights being trained) is refused before a device is claimed.

use std::path::{Path, PathBuf};

use brain::{BehaviourSource, ChatFullFineTune, FineTuneStatus, PgLoss, PolicyGradientConfig, RolloutStreamSpec};

use crate::chat_fixture::common::{cpu, qwen35_model_dir};

/// (prompt, answer, reward): two actions of well-rewarded rollouts and two of badly rewarded ones, one group.
const ROLLOUTS: [(&str, &str, f64); 4] = [("cab", "bad", 1.0), ("fed", "dad", 1.0), ("ace", "cab", -1.0), ("bag", "egg", -1.0)];
/// The supervised tokens of each answer: three letters and the end-of-turn marker.
const ANSWER_TOKENS: usize = 4;

fn record(prompt: &str, answer: &str, reward: Option<f64>, behavior: Option<Vec<f32>>) -> String {
    let mut assistant = serde_json::json!({"role": "assistant", "content": answer, "train": true});
    if let Some(b) = behavior {
        assistant["behavior_logprobs"] = serde_json::json!(b);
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

/// The actions as plain records, for scoring.
fn plain(dir: &Path) -> PathBuf {
    write_lines(&dir.join("plain.jsonl"), &ROLLOUTS.iter().map(|(p, a, _)| record(p, a, None, None)).collect::<Vec<_>>())
}

/// The summed log-probability of the rewarded and of the penalised actions under the weights at `weights`.
fn action_logprobs(weights: &str, plain: &Path) -> (f32, f32) {
    let readout = brain::score_tokens_qwen35(weights, None, plain, Default::default(), &cpu()).expect("scoring");
    let sum = |records: std::ops::Range<usize>| readout.records[records].iter().flat_map(|r| r.positions.iter().map(|p| p.logprob)).sum::<f32>();
    (sum(0..2), sum(2..4))
}

/// The per-token log-probabilities the base gives each action, as a sampler drawing from it would have recorded them.
fn sampler_logprobs(weights: &str, plain: &Path) -> Vec<Vec<f32>> {
    let readout = brain::score_tokens_qwen35(weights, None, plain, Default::default(), &cpu()).expect("scoring");
    // The answer's own positions: the scored record is the whole row, the sampler recorded the answer.
    readout.records.iter().map(|r| r.positions[r.positions.len() - ANSWER_TOKENS..].iter().map(|p| p.logprob).collect()).collect()
}

/// Rollouts whose recorded behaviour is the base's own.
fn rollouts(dir: &Path, base_weights: &str) -> PathBuf {
    let behaviour = sampler_logprobs(base_weights, &plain(dir));
    write_lines(&dir.join("rollouts.jsonl"), &ROLLOUTS.iter().zip(behaviour).map(|((p, a, reward), b)| record(p, a, Some(*reward), Some(b))).collect::<Vec<_>>())
}

/// Finishes a stream when dropped.
struct Finish<'a>(&'a brain::RolloutStream);

impl Drop for Finish<'_> {
    fn drop(&mut self) {
        self.0.finish();
    }
}

/// What a full-weight run can honour: no reference, behaviour as recorded.
fn config() -> PolicyGradientConfig {
    PolicyGradientConfig { loss: PgLoss { kl_beta: 0.0, log_kl: false, ..PgLoss::RECORDED }, behaviour: BehaviourSource::Recorded, ..Default::default() }
}

fn full(model: &Path, out: &Path) -> ChatFullFineTune {
    ChatFullFineTune::from_pretrained(base(model))
        .arch("qwen35")
        .out_dir(out)
        .steps(10)
        .lr(2e-2)
        // seed: runs that are compared with each other need the same stream.
        .seed(7)
        .device(cpu())
        .policy_gradient(config())
}

#[brain_testutil::test]
fn rollouts_train_the_base_weights_and_the_checkpoint_prefers_the_rewarded_actions() {
    let model = qwen35_model_dir("full-pg-direction");
    let (dataset, plain) = (rollouts(&model, &base(&model)), plain(&model));
    let (good_before, bad_before) = action_logprobs(&base(&model), &plain);

    let outcome = full(&model, &model.join("run")).dataset(&dataset).run().expect("the full-weight policy-gradient run");
    assert_eq!(outcome.status, FineTuneStatus::Completed);
    let weights = outcome.weights.clone().expect("a checkpoint");
    let (good_after, bad_after) = action_logprobs(weights.to_str().unwrap(), &plain);
    println!("rewarded actions {good_before:.4} -> {good_after:.4}, penalised actions {bad_before:.4} -> {bad_after:.4}");
    assert!(good_after > good_before + 1e-3, "{good_before} -> {good_after}");
    assert!(bad_after < bad_before - 1e-3, "{bad_before} -> {bad_after}");

    let pg = outcome.policy_gradient.as_ref().expect("a policy-gradient run reports its statistics");
    assert_eq!((pg.stats.steps.len(), pg.stats.sequences_with_advantage, pg.stats.tokens_recorded_behavior), (10, 4, 4 * ANSWER_TOKENS));
    assert!(pg.stats.steps.iter().all(|s| s.loss.is_finite() && s.kl.is_none()), "no reference, no KL: {:?}", pg.stats.steps[0]);
    let report = outcome.report();
    assert_eq!(report["objective"], "full_policy_gradient");
    assert_eq!(report["policy_gradient"]["steps_taken"], 10);
}

#[brain_testutil::test]
fn a_full_weight_run_refuses_what_needs_a_frozen_copy_of_the_weights_it_trains() {
    let model = qwen35_model_dir("full-pg-refused");
    let dataset = rollouts(&model, &base(&model));
    let out = model.join("run");
    let refused = |config: PolicyGradientConfig| full(&model, &out).dataset(&dataset).policy_gradient(config).run().expect_err("refused").to_string();

    // The default configuration holds the policy to a reference (kl_beta 0.02 against the base).
    let why = refused(PolicyGradientConfig::default());
    assert!(why.contains("kl_beta") && why.contains("reference"), "{why}");
    let why = refused(PolicyGradientConfig { behaviour: BehaviourSource::StartOfRunProxy, ..config() });
    assert!(why.contains("start_of_run_proxy"), "{why}");
    let sft = ChatFullFineTune::from_pretrained(base(&model)).arch("qwen35").dataset(&dataset).out_dir(&out).steps(2).device(cpu());
    let why = sft.run().expect_err("a reward is not silently ignored").to_string();
    assert!(why.contains("reward") && why.contains("policy_gradient"), "{why}");
    assert!(!out.join("checkpoint").exists(), "nothing was trained");
}

/// Groups handed to a stream while the run goes on train the same weights: the records are the batch run's, offered by
/// another thread, and the run ends when the stream is finished.
#[brain_testutil::test]
fn a_streamed_run_trains_the_base_weights_from_groups_offered_while_it_runs() {
    let model = qwen35_model_dir("full-pg-stream");
    let plain = plain(&model);
    let behaviour = sampler_logprobs(&base(&model), &plain);
    let (good_before, bad_before) = action_logprobs(&base(&model), &plain);
    let groups: Vec<String> = (0..4)
        .flat_map(|g| ROLLOUTS.iter().zip(&behaviour).map(move |((p, a, reward), b)| {
            let mut r: serde_json::Value = serde_json::from_str(&record(p, a, Some(*reward), Some(b.clone()))).unwrap();
            r["group"] = serde_json::json!(format!("g{g}"));
            r.to_string()
        }))
        .collect();
    // A group is a rewarded and a penalised rollout of the toy task.
    let pair = |g: usize| [groups[g * 4].clone(), groups[g * 4 + 2].clone()].join("\n");

    let ft = full(&model, &model.join("run")).max_block(128).steps(brain::OPEN_ENDED_STREAM_STEPS);
    let tokens = 2 * ANSWER_TOKENS;
    let stream = ft.open_rollout_stream(RolloutStreamSpec { step_tokens: tokens, queue_tokens: 4 * tokens, max_staleness: None, top_k: None, support: None }, || true, Default::default()).expect("a stream");
    let ft = ft.rollout_stream(&stream);
    let outcome = std::thread::scope(|scope| {
        let feeder = scope.spawn(|| {
            // The run ends once the stream is finished, whether or not every group was taken.
            let _finish = Finish(&stream);
            assert!(stream.wait_ready(std::time::Duration::from_secs(600)), "the run never took records");
            for g in 0..4 {
                stream.ingest(pair(g).as_bytes()).expect("a group is taken");
            }
        });
        let outcome = ft.run().expect("the streamed full-weight run");
        feeder.join().unwrap();
        outcome
    });
    assert_eq!((outcome.status, outcome.steps_completed), (FineTuneStatus::Completed, 4), "{outcome:?}");
    let (good_after, bad_after) = action_logprobs(outcome.weights.as_ref().unwrap().to_str().unwrap(), &plain);
    println!("rewarded actions {good_before:.4} -> {good_after:.4}, penalised actions {bad_before:.4} -> {bad_after:.4}");
    assert!(good_after > good_before, "{good_before} -> {good_after}");
    assert!(bad_after < bad_before, "{bad_before} -> {bad_after}");
}

/// A full-weight policy-gradient run cancelled at a step boundary resumes when run again and writes the bit-identical
/// weights an uninterrupted run writes.
#[brain_testutil::test]
fn a_cancelled_full_weight_run_resumes_to_the_uninterrupted_weights() {
    let model = qwen35_model_dir("full-pg-resume");
    let dataset = rollouts(&model, &base(&model));
    let straight = full(&model, &model.join("straight")).dataset(&dataset).run().expect("the uninterrupted run");

    let out = model.join("interrupted");
    let state = model.join("interrupted.state");
    let cancel = brain::CancelToken::armed();
    let stopped = full(&model, &out)
        .dataset(&dataset)
        .resume_state(&state)
        .checkpoint_every(2)
        .run_with(&cancel, |p| {
            if p.step == 4 {
                cancel.cancel();
            }
        })
        .expect("the run that is cancelled");
    assert_eq!((stopped.status, stopped.steps_completed), (FineTuneStatus::Cancelled, 4));
    assert!(stopped.checkpoint.is_none() && state.exists(), "{stopped:?}");

    let resumed = full(&model, &out).dataset(&dataset).resume_state(&state).checkpoint_every(2).run().expect("the resumed run");
    assert_eq!((resumed.status, resumed.resumed_at, resumed.steps_completed), (FineTuneStatus::Completed, Some(4), 10));
    assert_eq!(resumed.weights_digest, straight.weights_digest, "the resumed run's weights are the uninterrupted run's");
}
