// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

#![cfg(feature = "study")]

//! `brain::PreferenceFineTune` end to end on `chat_fixture`'s synthetic chat
//! model, on the CPU backend: validate a preference dataset, train a LoRA
//! adapter by DPO, export it with its record, score it; continue an adapter;
//! cancel and resume exactly.

use std::path::{Path, PathBuf};

use brain::{FineTuneStatus, PreferenceFineTune};

use crate::chat_fixture;
use chat_fixture::{chat_model_dir, chat_model_dir_of, cpu};

/// One `generic-preference-v1` line: a user turn, the preferred answer and
/// the answer to prefer it over.
fn pair(user: &str, chosen: &str, rejected: &str) -> String {
    serde_json::json!({
        "prompt": [{"role": "user", "content": user}],
        "chosen": {"role": "assistant", "content": chosen},
        "rejected": {"role": "assistant", "content": rejected},
        "metadata": {"source": "test"}
    })
    .to_string()
}

fn write_pairs(dir: &Path, name: &str, pairs: &[(&str, &str, &str)]) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, pairs.iter().map(|(u, c, r)| pair(u, c, r)).collect::<Vec<_>>().join("\n")).unwrap();
    path
}

const TRAIN: &[(&str, &str, &str)] = &[("cab", "bad", "wig"), ("fed", "deaf", "vow"), ("ace", "face", "jug"), ("bag", "gab", "mop")];

/// A preference fine-tune of the fixture model, with no seed of its own, on a
/// small pair set and a held-out set, on the CPU.
fn unseeded_fine_tune(model: &Path, out: &Path) -> PreferenceFineTune {
    let train = write_pairs(model, "train.jsonl", TRAIN);
    let held_out = write_pairs(model, "held_out.jsonl", &[("cad", "bead", "kiwi")]);
    PreferenceFineTune::from_pretrained(model.join("model.safetensors").to_str().unwrap())
        .dataset(train)
        .held_out(held_out)
        .out_dir(out)
        .rank(2)
        .steps(8)
        .lr(1e-1)
        .device(cpu())
}

/// [`unseeded_fine_tune`] at a fixed seed.
fn fine_tune(model: &Path, out: &Path) -> PreferenceFineTune {
    // seed: runs that must be compared with each other need the same stream.
    unseeded_fine_tune(model, out).seed(7)
}

/// The dataset is checked against the base's own tokenizer and template,
/// and a pair that cannot fit the row is refused by record before any
/// device is claimed.
#[brain_testutil::test]
fn a_preference_dataset_is_validated_against_the_base() {
    let model = chat_model_dir("pref-validate");
    let path = write_pairs(&model, "pairs.jsonl", TRAIN);
    let summary = brain::validate_preference_dataset_for(&path, &*model, None).expect("the pairs encode");
    assert_eq!(summary.pairs, 4);
    assert_eq!(summary.prompt_messages, 4);
    assert!(summary.longest_tokens.is_some_and(|n| n > 0), "{summary:?}");
    assert_eq!(brain::validate_preference_dataset(&path).expect("parses").longest_tokens, None, "not encoded, not measured");

    let err = brain::validate_preference_dataset_for(&path, &*model, Some(4)).unwrap_err();
    assert!(err.contains("record 1") && err.contains("max_block"), "{err}");

    let err = fine_tune(&model, &model.join("run")).max_block(4).run().unwrap_err();
    assert!(err.to_string().contains("max_block"), "{err}");
}

/// T019: a configuration no run can honour is refused by name before a model is built, by the validated plan every
/// entry point goes through; a zero beta is only a control experiment and has to be asked for as one.
#[brain_testutil::test]
fn a_preference_run_the_plan_refuses_never_builds_a_model() {
    let model = chat_model_dir("pref-plan");
    let out = model.join("run");
    for (what, run) in [
        ("beta", fine_tune(&model, &out).beta(0.0)),
        ("beta", fine_tune(&model, &out).beta(f32::NAN).beta_ablation(true)),
        ("lr", fine_tune(&model, &out).lr(f32::NAN)),
    ] {
        let err = run.run().unwrap_err().to_string();
        assert!(err.contains(what) && err.contains("invalid"), "{what}: {err}");
        assert!(!out.join("adapter.safetensors").exists(), "{what}: nothing was trained");
    }
}

/// DPO over a quantized frozen base: the policy trains its adapter over the base held in the
/// named format, the starting policy is the reference (the first loss is exactly `ln 2`), the
/// margin on the training pairs rises, and a format the architecture does not hold is refused by
/// name before anything is read.
#[brain_testutil::test]
fn dpo_trains_over_the_base_format_it_is_given() {
    let model = chat_model_dir_of("pref-formats", qwen3::QwenConfig::tiny_i8());
    for format in ["bf16", "nf4", "fp8"] {
        let outcome = fine_tune(&model, &model.join(format!("run-{format}"))).base_format(format).run().unwrap_or_else(|e| panic!("{format}: {e}"));
        assert_eq!(outcome.status, FineTuneStatus::Completed, "{format}");
        let initial = outcome.initial_loss.expect("measured");
        assert!((initial - std::f32::consts::LN_2).abs() < 1e-3, "{format}: the starting policy is the reference: {initial}");
        let last = outcome.final_loss.expect("measured");
        assert!(last.is_finite() && last < initial, "{format}: DPO loss {initial} -> {last}");
        if format == "bf16" {
            // The run scores its adapter over the base held at the run's own tier; the public scorer reads f32. The
            // two agree to the rounding of the half tier, not to a different answer.
            let run = outcome.train_score.expect("scored");
            let f32_score = brain::score_preference(model.join("model.safetensors").to_str().unwrap(), outcome.adapter.as_ref().expect("exported"), &model.join("train.jsonl")).expect("the public scorer");
            let (a, b) = (run.mean_margin.expect("measured"), f32_score.mean_margin.expect("measured"));
            assert!((a - b).abs() <= 0.1 * b.abs().max(0.5), "bf16 scoring {a} against f32 scoring {b}");
            assert_eq!(run.pairs, f32_score.pairs);
        }
    }
    let err = fine_tune(&model, &model.join("run-refused")).base_format("fp3").run().unwrap_err().to_string();
    assert!(err.contains("fp3") && err.contains("qwen3"), "{err}");
}

/// DPO from a fresh adapter: the reference is the starting model, so the
/// first loss is exactly `-log sigma(0) = ln 2`; after training, the policy
/// prefers the chosen answers of the TRAINING pairs over the rejected ones
/// by a positive margin relative to that reference. The adapter's card and
/// record carry the regime, beta and the reference.
#[brain_testutil::test]
fn dpo_raises_the_training_preference_margin_and_exports_its_record() {
    let model = chat_model_dir("pref-export");
    let base = model.join("model.safetensors");
    let mut steps_seen = Vec::new();
    let outcome = fine_tune(&model, &model.join("run")).run_with(&brain::CancelToken::armed(), |p| steps_seen.push(p.step)).expect("the fine-tune runs");

    assert_eq!(outcome.status, FineTuneStatus::Completed);
    assert_eq!(steps_seen, (1..=8).collect::<Vec<_>>(), "one progress report per step");
    assert_eq!(outcome.beta, 0.1, "the documented default");
    let initial = outcome.initial_loss.expect("measured");
    assert!((initial - std::f32::consts::LN_2).abs() < 1e-4, "the margin starts at zero against the starting model: {initial}");

    let train = outcome.train_score.expect("a completed run scores its training pairs");
    let (margin, accuracy) = (train.mean_margin.expect("measured"), train.accuracy.expect("measured"));
    let last = outcome.final_loss.expect("measured");
    println!("training pairs after {} steps: DPO loss {initial:.4} -> {last:.4}, mean margin {margin:.4} nats, accuracy {accuracy:.2} ({} pairs)", outcome.steps_completed, train.pairs);
    assert!(last < initial, "the last step's DPO loss must be below the starting ln 2: {last}");
    assert_eq!((train.pairs, train.skipped), (4, 0));
    assert!(margin > 0.0, "the policy must prefer chosen over rejected more than the reference does: {train:?}");
    assert!(accuracy > 0.5, "{train:?}");
    let held_out = outcome.held_out_score.expect("a held-out set was given");
    assert_eq!(held_out.pairs, 1);
    assert!(held_out.mean_margin.is_some_and(f32::is_finite), "{held_out:?}");
    println!("held-out pair: {held_out:?}");

    let adapter = outcome.adapter.clone().expect("a completed run exports its adapter");
    let scored = brain::score_preference(base.to_str().unwrap(), &adapter, &model.join("train.jsonl")).unwrap();
    assert_eq!(scored, train, "the public scorer is the one the run used, and a fresh run's reference is the base");

    let base_digest = brain_modelstore::fetch::file_digest(&base).unwrap();
    let card = checkpoint::st::read_card(adapter.to_str().unwrap()).unwrap().expect("the adapter carries a card");
    let training = card.training.expect("the card records its training run");
    assert_eq!(training.regime, "dpo");
    assert_eq!(training.base_digest.as_deref(), Some(base_digest.as_str()));
    assert_eq!(outcome.base_digest, training.base_digest, "the outcome reports the base digest the card records");
    assert_eq!(training.hyperparams["beta"].as_f64(), Some(0.1f32 as f64));
    assert_eq!(training.hyperparams["reference"]["base_digest"].as_str(), Some(base_digest.as_str()));
    assert!(training.hyperparams["reference"]["adapter_digest"].is_null(), "a fresh run's reference is the base alone");

    let record: serde_json::Value = serde_json::from_slice(&std::fs::read(outcome.record.as_ref().expect("a training record")).unwrap()).unwrap();
    assert_eq!(record["regime"], "dpo");
    assert_eq!(record["adapter_digest"].as_str(), outcome.adapter_digest.as_deref());
    assert_eq!(record["train_score"]["mean_margin"].as_f64().map(|v| v as f32), Some(margin));
}

/// T028: held-out pairs that repeat training pairs are scored as asked, and the run says how many it also trained on,
/// in the outcome and in the training record; a disjoint set repeats none. A pair repeats only when both answers do:
/// the same prompt and chosen answer over another rejected one is a new pair.
#[brain_testutil::test]
fn held_out_pairs_that_repeat_training_pairs_report_the_overlap() {
    let model = chat_model_dir("pref-held-out-overlap");
    let repeating = write_pairs(&model, "repeating.jsonl", &[TRAIN[0], ("cad", "bead", "kiwi"), TRAIN[2], ("cab", "bad", "kiwi")]);
    let outcome = fine_tune(&model, &model.join("repeating")).held_out(&repeating).steps(1).run().expect("repeating held-out pairs are scored, not refused");
    assert_eq!(outcome.held_out_score.map(|s| s.pairs), Some(4), "every held-out pair is scored");
    assert_eq!(outcome.held_out_repeats, Some(2), "two of the four held-out pairs are training pairs");
    let record: serde_json::Value = serde_json::from_slice(&std::fs::read(outcome.record.as_ref().unwrap()).unwrap()).unwrap();
    assert_eq!(record["held_out_repeats"].as_u64(), Some(2), "{record}");

    let disjoint = fine_tune(&model, &model.join("disjoint")).steps(1).run().unwrap();
    assert_eq!(disjoint.held_out_repeats, Some(0));
}

/// Continuing an adapter trains it further against itself: its digest is the
/// new adapter's parent and the reference's adapter.
#[brain_testutil::test]
fn continuing_an_adapter_makes_it_the_reference() {
    let model = chat_model_dir("pref-continue");
    let first = fine_tune(&model, &model.join("first")).run().unwrap();
    let parent = first.adapter.clone().unwrap();

    let second = fine_tune(&model, &model.join("second")).continue_from(&parent).run().unwrap();
    assert_eq!(second.status, FineTuneStatus::Completed);
    assert_eq!(second.trained_from, first.adapter_digest);
    let initial = second.initial_loss.unwrap();
    assert!((initial - std::f32::consts::LN_2).abs() < 1e-4, "the continued adapter is the reference, so the margin starts at zero: {initial}");
    let card = checkpoint::st::read_card(second.adapter.as_ref().unwrap().to_str().unwrap()).unwrap().unwrap();
    let training = card.training.unwrap();
    assert_eq!(training.trained_from, first.adapter_digest);
    assert_eq!(training.hyperparams["reference"]["adapter_digest"].as_str(), first.adapter_digest.as_deref());
}

/// A cancelled run stops at the step boundary, exports nothing and leaves its
/// state; a state from a different beta is refused; running the same
/// fine-tune again resumes it and ends at the byte-identical adapter an
/// uninterrupted run produces.
#[brain_testutil::test]
fn a_cancelled_preference_run_resumes_to_the_uninterrupted_result() {
    let model = chat_model_dir("pref-resume");
    let straight = fine_tune(&model, &model.join("straight")).run().unwrap();

    let out = model.join("interrupted");
    let cancel = brain::CancelToken::armed();
    let stopped = fine_tune(&model, &out)
        .run_with(&cancel, |p| {
            if p.step == 3 {
                cancel.cancel();
            }
        })
        .unwrap();
    assert_eq!(stopped.status, FineTuneStatus::Cancelled);
    assert_eq!(stopped.steps_completed, 3);
    assert!(stopped.adapter.is_none() && stopped.train_score.is_none() && stopped.held_out_score.is_none(), "{stopped:?}");
    assert!(stopped.resume_state.as_ref().is_some_and(|p| p.exists()));

    let err = fine_tune(&model, &out).beta(0.2).run().unwrap_err();
    assert!(err.to_string().contains("different data or a different starting point"), "{err}");

    // The reference is scored over the base as it is held: another base format is another reference.
    let err = fine_tune(&model, &out).base_format("bf16").run().unwrap_err();
    assert!(err.to_string().contains("different data or a different starting point"), "{err}");

    let resumed = fine_tune(&model, &out).run().unwrap();
    assert_eq!(resumed.status, FineTuneStatus::Completed);
    assert_eq!(resumed.resumed_at, Some(3));
    assert_eq!(resumed.steps_completed, 8);
    assert!(!stopped.resume_state.unwrap().exists(), "an exported run leaves no state behind");
    assert_eq!(resumed.adapter_digest, straight.adapter_digest, "the same adapter file, byte for byte");
}

/// A run given no seed draws one and records it - on the outcome, in the
/// training record and on the card - and the recorded seed reproduces the
/// adapter. A cancelled unseeded run resumes when run again unseeded.
#[brain_testutil::test]
fn an_unseeded_preference_run_records_the_seed_it_drew() {
    let model = chat_model_dir("pref-drawn-seed");
    let first = unseeded_fine_tune(&model, &model.join("first")).run().unwrap();
    let record: serde_json::Value = serde_json::from_slice(&std::fs::read(first.record.as_ref().unwrap()).unwrap()).unwrap();
    assert_eq!(record["seed"].as_u64(), Some(first.seed));
    let card = checkpoint::st::read_card(first.adapter.as_ref().unwrap().to_str().unwrap()).unwrap().unwrap();
    assert_eq!(card.training.unwrap().seed, first.seed);

    let again = unseeded_fine_tune(&model, &model.join("again")).seed(first.seed).run().unwrap();
    assert_eq!(again.adapter_digest, first.adapter_digest, "the recorded seed reproduces the adapter");

    let out = model.join("interrupted");
    let cancel = brain::CancelToken::armed();
    let stopped = unseeded_fine_tune(&model, &out)
        .run_with(&cancel, |p| {
            if p.step == 3 {
                cancel.cancel();
            }
        })
        .unwrap();
    assert_eq!(stopped.status, FineTuneStatus::Cancelled);
    let resumed = unseeded_fine_tune(&model, &out).run().unwrap();
    assert_eq!((resumed.status, resumed.resumed_at, resumed.seed), (FineTuneStatus::Completed, Some(3), stopped.seed));
}

/// The chosen-answer anchor is part of the run: it is refused when negative,
/// recorded in the training record, and a state from a run without it is not
/// resumed into one with it.
#[brain_testutil::test]
fn the_chosen_answer_anchor_is_recorded_and_part_of_a_runs_identity() {
    let model = chat_model_dir("pref-nll");
    let err = fine_tune(&model, &model.join("bad")).nll_weight(-1.0).run().unwrap_err();
    assert!(err.to_string().contains("nll_weight"), "{err}");

    let anchored = fine_tune(&model, &model.join("anchored")).nll_weight(0.5).run().unwrap();
    assert_eq!(anchored.nll_weight, 0.5);
    let card = checkpoint::st::read_card(anchored.adapter.as_deref().unwrap().to_str().unwrap()).unwrap().expect("the adapter carries a card");
    let training = card.training.expect("the card records its training run");
    assert_eq!(training.hyperparams["nll_weight"].as_f64(), Some(0.5));
    let plain = fine_tune(&model, &model.join("plain")).run().unwrap();
    assert_ne!(anchored.adapter_digest, plain.adapter_digest, "the anchor changes what is learned");

    let out = model.join("interrupted");
    let cancel = brain::CancelToken::armed();
    fine_tune(&model, &out)
        .run_with(&cancel, |p| {
            if p.step == 2 {
                cancel.cancel();
            }
        })
        .unwrap();
    let err = fine_tune(&model, &out).nll_weight(0.5).run().unwrap_err();
    assert!(err.to_string().contains("different data or a different starting point"), "{err}");
}

/// A larger effective batch and kept reasoning are choices of the run: each
/// is refused when unusable, recorded on the adapter's card, and changes
/// what is learned or how the pairs are rendered.
#[brain_testutil::test]
fn accumulation_and_kept_reasoning_are_recorded_and_change_the_run() {
    let model = chat_model_dir("pref-accum");
    let err = fine_tune(&model, &model.join("zero")).grad_accum(0).run().unwrap_err();
    assert!(err.to_string().contains("grad_accum"), "{err}");

    let plain = fine_tune(&model, &model.join("plain")).run().unwrap();
    let accumulated = fine_tune(&model, &model.join("accum")).grad_accum(2).run().unwrap();
    assert_ne!(accumulated.adapter_digest, plain.adapter_digest, "two pairs per update is a different gradient");
    let card = checkpoint::st::read_card(accumulated.adapter.as_deref().unwrap().to_str().unwrap()).unwrap().expect("the adapter carries a card");
    let hyperparams = card.training.expect("the card records its training run").hyperparams;
    assert_eq!(hyperparams["grad_accum"].as_u64(), Some(2));
    assert_eq!(hyperparams["keep_reasoning"].as_bool(), Some(false));

    let kept = fine_tune(&model, &model.join("kept")).keep_reasoning(true).run().unwrap();
    let card = checkpoint::st::read_card(kept.adapter.as_deref().unwrap().to_str().unwrap()).unwrap().expect("the adapter carries a card");
    assert_eq!(card.training.unwrap().hyperparams["keep_reasoning"].as_bool(), Some(true));
}

/// IPO, SimPO and ORPO train through the same fine-tune: each lowers its own loss, the outcome and the record name it,
/// and the tuned adapter prefers the chosen answers more than the start does.
#[brain_testutil::test]
fn every_pair_loss_trains_and_is_recorded() {
    for loss in [brain::PairLoss::Ipo, brain::PairLoss::SimPo { gamma: 0.1 }, brain::PairLoss::Orpo] {
        let model = chat_model_dir(&format!("pref-{}", loss.name()));
        let outcome = fine_tune(&model, &model.join("run")).loss(loss).run().unwrap_or_else(|e| panic!("{}: {e}", loss.name()));
        assert_eq!((outcome.status, outcome.loss), (FineTuneStatus::Completed, loss));
        let (first, last) = (outcome.initial_loss.unwrap(), outcome.final_loss.unwrap());
        assert!(last < first, "{}: {first} -> {last}", loss.name());
        assert!(outcome.train_score.and_then(|s| s.mean_margin).is_some_and(|m| m > 0.0), "{}: {:?}", loss.name(), outcome.train_score);
        let record: serde_json::Value = serde_json::from_slice(&std::fs::read(outcome.record.unwrap()).unwrap()).unwrap();
        assert_eq!(record["loss"].as_str(), Some(loss.name()));
    }
    let model = chat_model_dir("pref-orpo-ablation");
    let e = fine_tune(&model, &model.join("run")).loss(brain::PairLoss::Orpo).beta(0.0).beta_ablation(true).run().unwrap_err().to_string();
    assert!(e.contains("beta_ablation"), "{e}");
}

/// A base whose weights are a repo directory (a pulled `transformers` checkout, which is how a served trainer names its
/// base) is named by the directory's content digest, not read as one file ("Is a directory": the served preference and
/// feedback jobs failed on it before training a step).
#[brain_testutil::test]
fn a_base_whose_weights_are_a_directory_is_named_by_digest_not_read_as_a_file() {
    let model = chat_model_dir("pref-base-dir");
    let train = write_pairs(&model, "train.jsonl", TRAIN);
    let (store, base) = chat_fixture::chat_model_as_repo_dir(&model);
    let run = PreferenceFineTune::from_pretrained(base).models_dir(store.to_str().unwrap()).dataset(train).out_dir(model.join("by-dir")).rank(2).steps(2).lr(1e-1).seed(7).device(cpu()).run();
    // The fixture is not a loadable `transformers` checkout, so the run ends where the trainer opens the weights; what
    // is gated here is the step before it, which named the base by reading the directory as a file.
    if let Err(e) = run {
        assert!(!e.to_string().contains("Is a directory"), "the base directory was read as a file: {e}");
    }
}
