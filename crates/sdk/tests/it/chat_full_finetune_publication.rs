// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for serving the weights of a model while it is trained on the rollouts
// its own earlier versions produced, for its clients. If your team needs expertise in online full-weight
// reinforcement learning then you can procure our services by sending an email to info@swedishembedded.com.

#![cfg(all(feature = "study", feature = "text-only"))]

//! `brain::ChatFullFineTune::run_publishing` on a `qwen3` base (toy width, CPU backend): every `publish_every` steps
//! the run hands its publisher the weights it holds as a checkpoint directory a server opens as a base, in the tier
//! the run trains them in, and the weights of the last version are the weights the run writes. A run continued from
//! its saved state offers the weights it continues from, so a resumed run and an uninterrupted one name the same
//! version at the same step.

use std::path::{Path, PathBuf};

use brain::{BehaviourSource, ChatFullFineTune, FineTuneStatus, PgLoss, PolicyGradientConfig, TrainPrecision};

use crate::chat_fixture::{chat_model_dir, cpu};

const ROLLOUTS: [(&str, &str, f64); 4] = [("cab", "bad", 1.0), ("fed", "dad", 1.0), ("ace", "cab", -1.0), ("bag", "egg", -1.0)];
const ANSWER_TOKENS: usize = 4;
const VOCAB: f32 = 151_936.0;

fn rollouts(dir: &Path) -> PathBuf {
    let lines: Vec<String> = ROLLOUTS
        .iter()
        .map(|(prompt, answer, reward)| {
            serde_json::json!({"messages": [{"role": "user", "content": prompt, "train": false}, {"role": "assistant", "content": answer, "train": true, "behavior_logprobs": vec![-VOCAB.ln(); ANSWER_TOKENS]}], "tools": [], "reward": reward, "group": "toy"}).to_string()
        })
        .collect();
    let path = dir.join("rollouts.jsonl");
    std::fs::write(&path, lines.join("\n")).unwrap();
    path
}

fn full(model: &Path, out: &Path) -> ChatFullFineTune {
    let config = PolicyGradientConfig { loss: PgLoss { kl_beta: 0.0, log_kl: false, ..PgLoss::RECORDED }, behaviour: BehaviourSource::Recorded, ..Default::default() };
    ChatFullFineTune::from_pretrained(model.join("model.safetensors").to_str().unwrap()).arch("qwen3").out_dir(out).steps(4).lr(3e-2).seed(7).device(cpu()).policy_gradient(config).publish_every(2).publish_initial(true)
}

/// One version as its publisher saw it: the step, the digest of the weights in the directory it was handed, whether
/// the directory is a checkpoint a server opens, and the size of its weights.
#[derive(Debug, PartialEq)]
struct Version {
    step: u32,
    digest: String,
    complete: bool,
    bytes: u64,
}

fn publisher(seen: &mut Vec<Version>) -> impl FnMut(u32, &Path) -> std::io::Result<()> + '_ {
    move |step, dir| {
        let weights = dir.join("model.safetensors");
        seen.push(Version {
            step,
            digest: brain_modelstore::fetch::file_digest(&weights)?,
            complete: ["config.json", "tokenizer.json"].iter().all(|file| dir.join(file).is_file()),
            bytes: std::fs::metadata(&weights)?.len(),
        });
        Ok(())
    }
}

#[brain_testutil::test]
fn a_run_hands_its_publisher_the_start_and_every_nth_step_as_checkpoints_and_the_last_is_the_run_s_weights() {
    let model = chat_model_dir("publication-versions");
    let dataset = rollouts(&model);
    let mut seen = Vec::new();
    let outcome = full(&model, &model.join("run")).dataset(&dataset).run_publishing(&brain::CancelToken::default(), |_| {}, &mut publisher(&mut seen)).expect("the run");
    assert_eq!(outcome.status, FineTuneStatus::Completed);

    assert_eq!(seen.iter().map(|v| v.step).collect::<Vec<_>>(), vec![0, 2, 4], "the start, then every second step");
    assert!(seen.iter().all(|v| v.complete), "each version is a checkpoint directory a server opens: {seen:?}");
    let digests: std::collections::HashSet<&String> = seen.iter().map(|v| &v.digest).collect();
    assert_eq!(digests.len(), 3, "training changed the weights between versions: {seen:?}");
    assert_eq!(Some(&seen[2].digest), outcome.weights_digest.as_ref(), "the last version is the weights the run writes");
}

#[brain_testutil::test]
fn a_bf16_run_publishes_bf16_weights_and_never_widens_them() {
    let model = chat_model_dir("publication-bf16");
    let dataset = rollouts(&model);
    let (mut dense, mut bf16) = (Vec::new(), Vec::new());
    full(&model, &model.join("dense")).steps(2).dataset(&dataset).run_publishing(&brain::CancelToken::default(), |_| {}, &mut publisher(&mut dense)).expect("the dense run");
    full(&model, &model.join("bf16")).steps(2).train_precision(TrainPrecision::parse("weights=bf16").unwrap()).dataset(&dataset).run_publishing(&brain::CancelToken::default(), |_| {}, &mut publisher(&mut bf16)).expect("the bf16 run");
    assert!(bf16[1].bytes < dense[1].bytes * 3 / 4, "a bf16 run's version holds its linears at 2 bytes, not 4: {} against {}", bf16[1].bytes, dense[1].bytes);
}

/// A run stopped on a publishing step and continued names the version it stopped on when it starts again, and goes on
/// to the versions an uninterrupted run makes.
#[brain_testutil::test]
fn a_resumed_run_offers_the_weights_it_continues_from_and_goes_on_to_the_same_versions() {
    let model = chat_model_dir("publication-resume");
    let dataset = rollouts(&model);
    let mut straight = Vec::new();
    full(&model, &model.join("straight")).dataset(&dataset).run_publishing(&brain::CancelToken::default(), |_| {}, &mut publisher(&mut straight)).expect("the uninterrupted run");

    let (out, state) = (model.join("interrupted"), model.join("interrupted.state"));
    let cancel = brain::CancelToken::armed();
    let mut first = Vec::new();
    let stopped = full(&model, &out)
        .dataset(&dataset)
        .resume_state(&state)
        .checkpoint_every(1)
        .run_publishing(
            &cancel,
            |p| {
                if p.step == 2 {
                    cancel.cancel();
                }
            },
            &mut publisher(&mut first),
        )
        .expect("the run that is cancelled");
    assert_eq!((stopped.status, stopped.steps_completed), (FineTuneStatus::Cancelled, 2));
    assert_eq!(first.iter().map(|v| v.step).collect::<Vec<_>>(), vec![0, 2]);

    let mut second = Vec::new();
    let resumed = full(&model, &out).dataset(&dataset).resume_state(&state).checkpoint_every(1).run_publishing(&brain::CancelToken::default(), |_| {}, &mut publisher(&mut second)).expect("the resumed run");
    assert_eq!((resumed.status, resumed.resumed_at), (FineTuneStatus::Completed, Some(2)));
    assert_eq!(second.iter().map(|v| v.step).collect::<Vec<_>>(), vec![2, 4], "it offers where it continues from, then goes on");
    assert_eq!(second[0].digest, first[1].digest, "the weights it continues from are the version the stopped run made at that step");
    assert_eq!(second[1].digest, straight[2].digest, "and its next version is the uninterrupted run's");
}

#[brain_testutil::test]
fn a_publisher_that_refuses_a_version_ends_the_run_with_its_reason() {
    let model = chat_model_dir("publication-refused");
    let dataset = rollouts(&model);
    let mut refuse = |step: u32, _: &Path| -> std::io::Result<()> {
        match step {
            0 => Ok(()),
            _ => Err(std::io::Error::other("the server will not take version two")),
        }
    };
    let err = full(&model, &model.join("run")).dataset(&dataset).run_publishing(&brain::CancelToken::default(), |_| {}, &mut refuse).unwrap_err();
    assert!(err.to_string().contains("will not take version two"), "{err}");
}

#[brain_testutil::test]
fn publishing_needs_a_publisher() {
    let model = chat_model_dir("publication-unpublished");
    let dataset = rollouts(&model);
    let err = full(&model, &model.join("run")).dataset(&dataset).run().unwrap_err();
    assert!(err.to_string().contains("run_publishing"), "{err}");
}
