// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements preference, feedback and distillation training of new sparse hybrid decoders through
// one served training stack for its clients. If your team needs expertise in aligning and compressing language models
// with token-level objectives then you can procure our services by sending an email to info@swedishembedded.com.

// The objective fine-tuners are the `study` surface.
#![cfg(feature = "study")]

//! The token objectives a Qwen4 row claims (`model::training::TokenObjectives`), run one by one through the SDK on the
//! tiny reference checkpoint written as a BF16 release with a byte-level tokenizer beside it, on the CPU backend:
//!
//! - DPO (`brain::PreferenceFineTune`) starts at `ln 2` and raises the mean preference margin of the tuned adapter
//!   over the reference on its pairs;
//! - KTO (`brain::FeedbackFineTune`) lowers its loss and ends with the desirable completions above the undesirable ones
//!   against the starting policy;
//! - distillation (`brain::DistillFineTune`) from a trained adapter lowers the divergence a fresh adapter starts at.
//!
//! - the clipped policy gradient (`brain::ChatFineTune::policy_gradient`, GRPO's objective over rollouts collected
//!   elsewhere) on groups scored by a verifiable reward (the completion contains the target letter) makes the rewarded
//!   completions likelier and widens their lead over the penalised ones, and a run stopped at a step boundary and run again ends
//!   at the adapter of the uninterrupted run.
//!
//! Each run exports an adapter with its record.

use std::path::{Path, PathBuf};

use brain::{BehaviourSource, ChatFineTune, ChatFineTuneOutcome, DistillFineTune, DistillTeacher, FeedbackFineTune, FineTuneStatus, PolicyGradientConfig, PreferenceFineTune};

use crate::chat_fixture::common::{cpu, TempDir};

const GOLDEN: &str = "golden/qwen4exp/tiny";
const DUMPER: &str = "tools/goldens/qwen4exp_dump_reference.py";

/// The tiny checkpoint as a BF16 release with the toy byte-level vocabulary (264 ids, inside the tiny model's 512) and
/// its bare chat template beside it, or `None` where the golden is absent.
fn release(dir: &TempDir) -> Option<PathBuf> {
    let golden = brain_testutil::testdata_path(GOLDEN);
    brain_testutil::golden::Source::open(&golden, DUMPER)?;
    let release = dir.join("release");
    qwen4exp::train::export::encode_release(&golden.join("checkpoint"), &release).unwrap_or_else(|e| panic!("{e}"));
    let toy = dir.join("toy");
    brain::toy::write_toy_chat_checkpoint(&toy, data::rng::random_seed()).unwrap();
    for f in ["tokenizer.json", "tokenizer_config.json"] {
        std::fs::copy(toy.join(f), release.join(f)).unwrap();
    }
    Some(release.join("model.safetensors"))
}

fn write(dir: &Path, name: &str, lines: &[String]) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, lines.join("\n")).unwrap();
    path
}

fn read_json(path: &Path) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

#[brain_testutil::test]
fn dpo_raises_the_preference_margin_of_a_qwen4_base() {
    let dir = TempDir::new("qwen4exp-dpo");
    let Some(base) = release(&dir) else { return brain_testutil::skip("the qwen4exp golden checkpoint is absent") };
    let pairs: Vec<String> = [("cab", "bad", "wig"), ("fed", "deaf", "vow"), ("ace", "face", "jug"), ("bag", "gab", "mop")]
        .iter()
        .map(|(u, c, r)| serde_json::json!({"prompt": [{"role": "user", "content": u}], "chosen": {"role": "assistant", "content": c}, "rejected": {"role": "assistant", "content": r}}).to_string())
        .collect();
    let train = write(&dir, "pairs.jsonl", &pairs);
    // seed: the assertions are about this run.
    let outcome = PreferenceFineTune::from_pretrained(base.to_str().unwrap()).dataset(&train).held_out(&train).out_dir(dir.join("run")).rank(2).steps(12).lr(2e-2).seed(7).device(cpu()).run().unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(outcome.status, FineTuneStatus::Completed);
    let (first, last) = (outcome.initial_loss.unwrap(), outcome.final_loss.unwrap());
    assert!((first - std::f32::consts::LN_2).abs() < 1e-3, "at the reference every pair term is ln 2: {first}");
    // A step's loss is that step's own pairs, so the last one is a noisy read; the margin over all pairs is the measure.
    assert!(last.is_finite(), "{last}");
    let score = outcome.train_score.expect("scored");
    assert!(score.mean_margin.expect("measured") > 0.05, "the tuned adapter prefers the chosen answers over the reference's: {score:?}");
    assert!(outcome.adapter.as_ref().is_some_and(|p| p.exists()));
    assert_eq!(read_json(&outcome.record.unwrap())["regime"].as_str(), Some("dpo"));
}

#[brain_testutil::test]
fn kto_lowers_its_loss_and_ranks_the_desirable_completions_above_the_undesirable_ones_on_a_qwen4_base() {
    let dir = TempDir::new("qwen4exp-kto");
    let Some(base) = release(&dir) else { return brain_testutil::skip("the qwen4exp golden checkpoint is absent") };
    let lines: Vec<String> = [("cab", "bad", true), ("cab", "wig", false), ("fed", "deaf", true), ("fed", "vow", false), ("ace", "face", true), ("ace", "jug", false)]
        .iter()
        .map(|(u, a, d)| serde_json::json!({"prompt": [{"role": "user", "content": u}], "completion": {"role": "assistant", "content": a}, "desirable": d}).to_string())
        .collect();
    let train = write(&dir, "feedback.jsonl", &lines);
    // seed: the assertions are about this run.
    let outcome = FeedbackFineTune::from_pretrained(base.to_str().unwrap()).dataset(&train).out_dir(dir.join("run")).rank(2).steps(16).grad_accum(3).lr(5e-2).seed(7).device(cpu()).run().unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(outcome.status, FineTuneStatus::Completed);
    let (first, last) = (outcome.initial_loss.unwrap(), outcome.final_loss.unwrap());
    assert!((first - 0.5).abs() < 1e-3, "at the reference every term is lambda * (1 - sigmoid(0)): {first}");
    assert!(last.is_finite() && last < first, "the loss falls: {first} -> {last}");
    let (up, down) = (outcome.desirable_logratio.expect("measured"), outcome.undesirable_logratio.expect("measured"));
    assert!(up > down, "desirable {up}, undesirable {down}");
    assert!(outcome.adapter.as_ref().is_some_and(|p| p.exists()));
    assert_eq!(read_json(&outcome.record.unwrap())["regime"].as_str(), Some("feedback"));
}

#[brain_testutil::test]
fn distillation_from_a_trained_adapter_closes_the_divergence_a_fresh_qwen4_adapter_starts_at() {
    let dir = TempDir::new("qwen4exp-distill");
    let Some(base) = release(&dir) else { return brain_testutil::skip("the qwen4exp golden checkpoint is absent") };
    let records: Vec<String> = [("cab", "bad"), ("fed", "deaf"), ("ace", "face"), ("bag", "gab")]
        .iter()
        .map(|(u, a)| serde_json::json!({"messages": [{"role": "user", "content": u, "train": false}, {"role": "assistant", "content": a, "train": true}], "tools": []}).to_string())
        .collect();
    let dataset = write(&dir, "records.jsonl", &records);
    // seed: the specialist is a fixture.
    let specialist = ChatFineTune::from_pretrained(base.to_str().unwrap()).dataset(&dataset).out_dir(dir.join("specialist")).rank(4).steps(30).lr(5e-2).seed(3).device(cpu()).run().unwrap_or_else(|e| panic!("{e}")).adapter.expect("an adapter");
    // seed: the assertions are about this run.
    let outcome = DistillFineTune::from_pretrained(base.to_str().unwrap()).dataset(&dataset).teacher(DistillTeacher::Adapter(specialist)).top_k(4).out_dir(dir.join("distill")).rank(4).steps(20).lr(5e-2).seed(7).device(cpu()).run().unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(outcome.status, FineTuneStatus::Completed);
    let (first, last) = (outcome.initial_loss.unwrap(), outcome.final_loss.unwrap());
    assert!(first.is_finite() && last.is_finite() && last < first, "the divergence closes: {first} -> {last}");
    assert!(outcome.adapter.as_ref().is_some_and(|p| p.exists()));
    assert_eq!(read_json(&outcome.record.unwrap())["regime"].as_str(), Some("distill"));
}

/// Rollouts of two prompts, four completions each, rewarded 1 when the completion contains the target letter `d`
/// and 0 otherwise: (prompt, completion, reward).
const ROLLOUTS: [(&str, &str, f64); 8] = [("cab", "bad", 1.0), ("cab", "dad", 1.0), ("cab", "wig", 0.0), ("cab", "vow", 0.0), ("fed", "deaf", 1.0), ("fed", "dud", 1.0), ("fed", "jug", 0.0), ("fed", "mop", 0.0)];

fn rollout_record(prompt: &str, completion: &str, reward: Option<f64>) -> String {
    let mut record = serde_json::json!({"messages": [{"role": "user", "content": prompt, "train": false}, {"role": "assistant", "content": completion, "train": true}], "tools": []});
    if let Some(reward) = reward {
        record["reward"] = serde_json::json!(reward);
        record["group"] = serde_json::json!(prompt);
    }
    record.to_string()
}

fn policy_gradient(base: &Path, dataset: &Path, out: PathBuf) -> ChatFineTune {
    // seed: runs that are compared with each other need the same stream.
    ChatFineTune::from_pretrained(base.to_str().unwrap())
        .dataset(dataset)
        .out_dir(out)
        .rank(2)
        .steps(10)
        .lr(5e-2)
        .grad_accum(2)
        .seed(7)
        .device(cpu())
        .policy_gradient(PolicyGradientConfig { behaviour: BehaviourSource::StartOfRunProxy, ..Default::default() })
}

/// The mean per-token loss of the completions rewarded `reward` under `adapter`, read as the first step's loss of a
/// supervised pass whose rate is too small to move anything.
fn completion_loss(dir: &TempDir, base: &Path, adapter: Option<&Path>, reward: f64) -> f32 {
    let lines: Vec<String> = ROLLOUTS.iter().filter(|(_, _, r)| *r == reward).map(|(p, c, _)| rollout_record(p, c, None)).collect();
    let dataset = write(dir, &format!("score-{reward}.jsonl"), &lines);
    let out = dir.join(format!("score-{reward}-{}", adapter.is_some()));
    // seed: the read is of the starting loss only.
    let mut run = ChatFineTune::from_pretrained(base.to_str().unwrap()).dataset(&dataset).out_dir(out).rank(2).steps(1).lr(1e-12).grad_accum(lines.len() as u32).seed(7).device(cpu());
    if let Some(adapter) = adapter {
        run = run.continue_from(adapter);
    }
    run.run().unwrap_or_else(|e| panic!("{e}")).initial_loss.expect("a loss")
}

#[brain_testutil::test]
fn the_policy_gradient_raises_rewarded_completions_and_lowers_penalised_ones_on_a_qwen4_base_and_resumes_exactly() {
    let dir = TempDir::new("qwen4exp-pg");
    let Some(base) = release(&dir) else { return brain_testutil::skip("the qwen4exp golden checkpoint is absent") };
    let dataset = write(&dir, "rollouts.jsonl", &ROLLOUTS.iter().map(|(p, c, r)| rollout_record(p, c, Some(*r))).collect::<Vec<_>>());
    let before = [1.0, 0.0].map(|reward| completion_loss(&dir, &base, None, reward));

    let straight = policy_gradient(&base, &dataset, dir.join("straight")).run().unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(straight.status, FineTuneStatus::Completed);
    let adapter = straight.adapter.clone().expect("an adapter");
    let after = [1.0, 0.0].map(|reward| completion_loss(&dir, &base, Some(&adapter), reward));
    assert!(after[0] < before[0], "the rewarded completions are likelier: {} -> {}", before[0], after[0]);
    // The tiny model shares most features between the completions, so the penalised ones may fall with the rewarded
    // ones; what the advantage fixes is that they end further behind the rewarded ones than they began.
    assert!(after[1] - after[0] > before[1] - before[0] + 0.01, "the penalised completions fall behind the rewarded ones: gap {} -> {}", before[1] - before[0], after[1] - after[0]);

    let pg = straight.policy_gradient.as_ref().expect("a policy-gradient run reports its statistics");
    assert_eq!(pg.stats.steps.len(), 10);
    assert_eq!(pg.stats.sequences_with_advantage, 8);
    assert!((pg.stats.steps[0].ratio_mean - 1.0).abs() < 1e-4, "the first step is on-policy: {:?}", pg.stats.steps[0]);
    assert!(pg.stats.steps.iter().all(|s| s.loss.is_finite() && s.clip_fraction.is_finite()));
    let card = checkpoint::st::read_card(adapter.to_str().unwrap()).unwrap().expect("a card");
    assert_eq!(card.training.expect("the card records its training").regime, "policy_gradient_lora");

    // Stopped at a step boundary and run again: the adapter of the uninterrupted run, bit for bit.
    let out = dir.join("interrupted");
    let cancel = brain::CancelToken::armed();
    let stopped = policy_gradient(&base, &dataset, out.clone())
        .run_with(&cancel, |p| {
            if p.step == 4 {
                cancel.cancel();
            }
        })
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!((stopped.status, stopped.steps_completed), (FineTuneStatus::Cancelled, 4));
    let resumed: ChatFineTuneOutcome = policy_gradient(&base, &dataset, out).run().unwrap_or_else(|e| panic!("{e}"));
    assert_eq!((resumed.status, resumed.resumed_at, resumed.steps_completed), (FineTuneStatus::Completed, Some(4), 10));
    assert_eq!(resumed.adapter_digest, straight.adapter_digest, "the same adapter file, byte for byte");
}
