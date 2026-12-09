// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for keeping accelerators busy while a language model is fine-tuned on
// short records, for its clients. If your team needs expertise in exact batched fine-tuning and policy-gradient
// training then you can procure our services by sending an email to info@swedishembedded.com.

#![cfg(all(feature = "study", feature = "text-only"))]

//! `ChatFineTune::micro_batch_rows` on the CPU backend: a step's records trained several to a micro-batch are the same
//! training as trained one at a time. The supervised loss, the policy-gradient statistics (importance ratio, clip
//! fraction, KL, entropy, advantages, under every loss aggregation) and the adapter the step produces agree with the
//! one-record-per-micro-batch run up to the order fp32 sums are taken in, and the token accounting counts the padding
//! a micro-batch pays for.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use brain::{BehaviourSource, ChatFineTune, FineTuneProgress, LossAgg, PgLoss, PolicyGradientConfig, PolicyGradientStep};

use crate::chat_fixture::{chat_model_dir, cpu, qwen35_model_dir};

/// The relative distance two fp32 trainings may be from each other when their sums are taken in another order: a
/// reordered sum moves a value by a few units in the last place, which AdamW's normalised step and a few steps of
/// training widen to well under this.
const REORDERED_FP32: f32 = 1e-4;

/// Records of unequal length (the answers are 3, 4, 3 and 5 characters), so a micro-batch of several pads.
const RECORDS: [(&str, &str, f64); 4] = [("cab", "bad", 1.0), ("fed", "deaf", 1.0), ("ace", "cab", -1.0), ("bag", "egg-g", -1.0)];

fn record(prompt: &str, answer: &str, reward: Option<f64>) -> String {
    let mut record = serde_json::json!({"messages": [{"role": "user", "content": prompt, "train": false}, {"role": "assistant", "content": answer, "train": true}], "tools": []});
    if let Some(r) = reward {
        record["reward"] = serde_json::json!(r);
        record["group"] = serde_json::json!("toy");
    }
    record.to_string()
}

fn dataset(dir: &Path, rewarded: bool) -> PathBuf {
    let path = dir.join(if rewarded { "rollouts.jsonl" } else { "records.jsonl" });
    std::fs::write(&path, RECORDS.iter().map(|(p, a, r)| record(p, a, rewarded.then_some(*r))).collect::<Vec<_>>().join("\n")).unwrap();
    path
}

fn base(model: &Path) -> String {
    model.join("model.safetensors").to_str().unwrap().to_string()
}

/// What a run produced: every step's progress, the adapter and the policy-gradient statistics.
struct Trained {
    steps: Vec<FineTuneProgress>,
    adapter: HashMap<String, Vec<f32>>,
    pg: Option<Vec<PolicyGradientStep>>,
}

fn train(fine_tune: ChatFineTune) -> Trained {
    let mut steps = Vec::new();
    let outcome = fine_tune.run_with(&brain::CancelToken::armed(), |p| steps.push(p.clone())).expect("the fine-tune runs");
    let adapter = checkpoint::st::load_safetensors(outcome.adapter.as_ref().unwrap().to_str().unwrap()).unwrap().tensors;
    Trained { steps, adapter, pg: outcome.policy_gradient.map(|pg| pg.stats.steps) }
}

fn close(what: &str, got: f32, want: f32) {
    assert!((got - want).abs() <= REORDERED_FP32 * want.abs().max(1.0), "{what}: {got} against {want}");
}

fn assert_same_training(got: &Trained, want: &Trained) {
    assert_eq!(got.steps.len(), want.steps.len());
    for (i, (g, w)) in got.steps.iter().zip(&want.steps).enumerate() {
        close(&format!("step {} loss", i + 1), g.loss, w.loss);
        assert_eq!(g.grad_norm.is_some(), w.grad_norm.is_some(), "step {}: the gradient norm is reported by both or neither", i + 1);
        if let (Some(g), Some(w)) = (g.grad_norm, w.grad_norm) {
            close(&format!("step {} gradient norm", i + 1), g, w);
        }
        assert_eq!((g.work.useful_tokens, g.work.supervised_positions), (w.work.useful_tokens, w.work.supervised_positions), "step {}: the same records are trained", i + 1);
    }
    assert_eq!(got.adapter.len(), want.adapter.len());
    let scale = want.adapter.values().flatten().fold(0f32, |m, v| m.max(v.abs()));
    assert!(scale > 1e-4, "the fixture must move the adapter: {scale}");
    for (name, w) in &want.adapter {
        let off = got.adapter[name].iter().zip(w).fold(0f32, |m, (g, w)| m.max((g - w).abs()));
        assert!(off <= REORDERED_FP32 * scale, "{name}: the adapter is {off:e} from the one-record run's (largest weight {scale:e})");
    }
    if let (Some(got), Some(want)) = (&got.pg, &want.pg) {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            let step = g.step;
            assert_eq!((g.sequences, g.tokens, g.imitation_tokens), (w.sequences, w.tokens, w.imitation_tokens), "step {step}");
            for (what, got, want) in [
                ("loss", g.loss, w.loss),
                ("clip fraction", g.clip_fraction, w.clip_fraction),
                ("entropy", g.entropy_estimate, w.entropy_estimate),
                ("response length", g.mean_response_tokens, w.mean_response_tokens),
                ("gradient norm", g.grad_norm, w.grad_norm),
                ("importance ratio mean", g.ratio_mean, w.ratio_mean),
                ("importance ratio min", g.ratio_min, w.ratio_min),
                ("importance ratio max", g.ratio_max, w.ratio_max),
                ("mean advantage", g.mean_advantage, w.mean_advantage),
                ("KL", g.kl.unwrap(), w.kl.unwrap()),
            ] {
                close(&format!("step {step} {what}"), got, want);
            }
        }
    }
}

fn sft(model: &Path, out: &str, rows: Option<u32>) -> ChatFineTune {
    let ft = ChatFineTune::from_pretrained(base(model)).dataset(dataset(model, false)).out_dir(model.join(out)).rank(2).steps(3).lr(1e-2).grad_accum(4).seed(7).device(cpu());
    match rows {
        Some(rows) => ft.micro_batch_rows(rows),
        None => ft,
    }
}

#[brain_testutil::test]
fn a_supervised_step_of_records_trained_together_is_the_step_of_records_trained_alone() {
    let model = chat_model_dir("micro-sft");
    let alone = train(sft(&model, "alone", Some(1)));
    for rows in [2, 4] {
        assert_same_training(&train(sft(&model, &format!("rows-{rows}"), Some(rows))), &alone);
    }
}

fn policy_gradient(arch: &str, model: &Path, out: &str, agg: LossAgg, rows: u32) -> ChatFineTune {
    let config = PolicyGradientConfig { loss: PgLoss { loss_agg: agg, ..PgLoss::RECORDED }, behaviour: BehaviourSource::StartOfRunProxy, ..Default::default() };
    ChatFineTune::from_pretrained(base(model)).arch(arch).dataset(dataset(model, true)).out_dir(model.join(out)).rank(2).steps(3).lr(2e-2).grad_accum(4).seed(7).device(cpu()).policy_gradient(config).micro_batch_rows(rows)
}

#[brain_testutil::test]
fn a_policy_gradient_step_of_records_trained_together_reports_what_it_reports_alone() {
    for arch in ["qwen3", "qwen35"] {
        let model = if arch == "qwen3" { chat_model_dir("micro-pg") } else { qwen35_model_dir("micro-pg") };
        for agg in [LossAgg::TokenSum, LossAgg::SeqMean, LossAgg::ConstantLength(8)] {
            let alone = train(policy_gradient(arch, &model, "pg-alone", agg, 1));
            assert!(alone.pg.as_ref().is_some_and(|steps| steps.iter().all(|s| s.kl.is_some())), "{arch} {agg:?}: the fixture measures a KL");
            for rows in [2, 4] {
                println!("{arch} {agg:?}: {rows} records per micro-batch");
                assert_same_training(&train(policy_gradient(arch, &model, "pg-rows", agg, rows)), &alone);
            }
        }
    }
}

#[brain_testutil::test]
fn the_padding_a_micro_batch_pays_for_is_accounted() {
    let model = chat_model_dir("micro-work");
    let (alone, together) = (train(sft(&model, "alone", Some(1))), train(sft(&model, "together", Some(4))));
    for (a, t) in alone.steps.iter().zip(&together.steps) {
        let (a, t) = (a.work, t.work);
        assert_eq!(t.padded_tokens(), t.computed_tokens - t.useful_tokens, "padding is what was computed and not useful");
        assert!(t.computed_tokens >= t.useful_tokens, "{t:?}");
        assert!(t.padded_tokens() > 0, "records of unequal length share one run length: {t:?}");
        assert!(t.computed_tokens >= a.computed_tokens, "four rows padded to the longest compute at least what four records alone do: {t:?} against {a:?}");
    }
}

#[brain_testutil::test]
fn rows_that_do_not_cut_the_step_into_whole_micro_batches_are_refused() {
    let model = chat_model_dir("micro-refused");
    for (rows, why) in [(3, "not a whole number"), (0, "at least 1")] {
        let err = sft(&model, "refused", Some(rows)).run().unwrap_err().to_string();
        assert!(err.contains("micro_batch_rows") && err.contains(why), "{rows}: {err}");
    }
}

/// Finishes a stream when dropped, so the run ends whether or not every group was taken.
struct Finish<'a>(&'a brain::RolloutStream);

impl Drop for Finish<'_> {
    fn drop(&mut self) {
        self.0.finish();
    }
}

/// The supervised tokens of each answer of the `qwen35` fixture: three letters and the end-of-turn marker.
const ANSWER_TOKENS: usize = 4;

/// Four groups of two rollouts (one rewarded, one penalised) offered to a stream while its run goes on, each step
/// taking one group: the step's two records are two micro-batches of one row or one micro-batch of two.
fn streamed(model: &Path, out: &str, rows: u32) -> Trained {
    let pair = |g: usize| {
        [0, 2]
            .map(|i| {
                let (prompt, answer, reward) = RECORDS[i];
                let mut r: serde_json::Value = serde_json::from_str(&record(prompt, answer, Some(reward))).unwrap();
                r["messages"][1]["behavior_logprobs"] = serde_json::json!(vec![-2.5 - 0.1 * i as f64; ANSWER_TOKENS]);
                r["group"] = serde_json::json!(format!("g{g}"));
                r.to_string()
            })
            .join("\n")
    };
    let config = PolicyGradientConfig { behaviour: BehaviourSource::Recorded, ..Default::default() };
    let ft = ChatFineTune::from_pretrained(base(model)).arch("qwen35").out_dir(model.join(out)).rank(2).lr(2e-2).seed(7).device(cpu()).policy_gradient(config).max_block(128).steps(brain::OPEN_ENDED_STREAM_STEPS).micro_batch_rows(rows);
    let tokens = 2 * ANSWER_TOKENS;
    let stream = ft.open_rollout_stream(tokens, 4 * tokens, None, None, None, || true, Default::default()).expect("a stream");
    let ft = ft.rollout_stream(&stream);
    let mut steps = Vec::new();
    let outcome = std::thread::scope(|scope| {
        let feeder = scope.spawn(|| {
            let _finish = Finish(&stream);
            assert!(stream.wait_ready(std::time::Duration::from_secs(600)), "the run never took records");
            for g in 0..4 {
                stream.ingest(pair(g).as_bytes()).expect("a group is taken");
            }
        });
        let outcome = ft.run_with(&brain::CancelToken::armed(), |p| steps.push(p.clone())).expect("the streamed run");
        feeder.join().unwrap();
        outcome
    });
    assert_eq!(outcome.steps_completed, 4, "{outcome:?}");
    let adapter = checkpoint::st::load_safetensors(outcome.adapter.as_ref().unwrap().to_str().unwrap()).unwrap().tensors;
    Trained { steps, adapter, pg: outcome.policy_gradient.map(|pg| pg.stats.steps) }
}

#[brain_testutil::test]
fn a_streamed_step_of_records_trained_together_is_the_step_of_records_trained_alone() {
    let model = qwen35_model_dir("micro-stream");
    let alone = streamed(&model, "stream-alone", 1);
    assert!(alone.pg.as_ref().is_some_and(|steps| steps.len() == 4 && steps.iter().all(|s| s.sequences == 2 && s.kl.is_some())), "{:?}", alone.pg);
    assert_same_training(&streamed(&model, "stream-together", 2), &alone);
}
