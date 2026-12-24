// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for running architecture research
// (looped depth, selective heads, width transfer, wider residual streams) as
// ordinary, resumable pretraining runs for its clients. If your team needs
// expertise in turning research components into reproducible training options
// then you can procure our services by sending an email to
// info@swedishembedded.com.

#![cfg(feature = "study")]

//! The build-level research options a standard pretraining run takes ([`brain::Pretrain`]): selective LM-head work,
//! Ouro's loop forcing and cross-loop KV memory, muP's learning rates and qwen3's HiRes residual streams. Each is
//! stated in the run's `resolved` settings, the ones that change the arithmetic are part of its resume identity, a
//! default run states each at its default, and an architecture that cannot run one is refused by name before
//! anything is read.

use std::path::Path;

use brain::{FineTuneStatus, InitSpec, ModelInit, Mup, Pretrain};

use crate::chat_fixture::TempDir;
use crate::from_scratch::{tiny_config, write_corpus, SPECIALS, TEMPLATE};

/// A from-scratch `arch` model of `config` drawn by `init`.
fn made(arch: &str, config: serde_json::Value, init: InitSpec, dir: &TempDir, out: &str) -> brain::ModelInitOutcome {
    ModelInit::new(arch)
        .config(config)
        .corpus(dir.join("corpus.jsonl"))
        .vocab_size(256 + SPECIALS.len() + 120)
        .special_tokens(SPECIALS)
        .eos_token("<|im_end|>")
        .chat_template(TEMPLATE)
        .init(init)
        .seed(7)
        .out_dir(dir.join(out))
        .run()
        .unwrap_or_else(|e| panic!("{arch}: {e}"))
}

/// A short pretraining run of `base` with a fixed draw order, so two runs of the same settings are comparable.
fn run(base: &Path, dir: &TempDir, out: &str) -> Pretrain {
    Pretrain::from_pretrained(base.to_str().unwrap()).corpus(dir.join("corpus.jsonl")).steps(6).batch(2).block(32).lr(5e-3).seed(3).device(crate::chat_fixture::cpu()).out_dir(dir.join(out))
}

fn corpus(dir: &TempDir) {
    write_corpus(&dir.join("corpus.jsonl"), 200, 0);
}

/// A default run states every research option at its default and what its base builds; selective head work trains
/// the plain run's losses (the head's weight gradient sums fewer chunks, so its bits may differ) and is stated; what
/// qwen3 cannot run is refused by name before the corpus is read.
#[brain_testutil::test]
fn a_standard_run_states_its_research_options_and_skips_head_work_on_request() {
    let dir = TempDir::new("research-qwen3");
    corpus(&dir);
    let base = made("qwen3", tiny_config("qwen3").unwrap(), InitSpec::default(), &dir, "base");
    let plain = run(&base.checkpoint, &dir, "plain").run().unwrap();
    let r = &plain.resolved;
    assert_eq!((&r["head_skipping"], &r["loop_passes"], &r["mup"]), (&serde_json::json!(false), &serde_json::Value::Null, &serde_json::Value::Null), "{r}");
    assert_eq!(r["build"], serde_json::json!({"hires_outer_width": null, "attention_scale": "inv_sqrt_head_dim"}), "{r}");

    let skipping = run(&base.checkpoint, &dir, "skipping").head_skipping(true).run().unwrap();
    assert_eq!((skipping.status, &skipping.resolved["head_skipping"]), (FineTuneStatus::Completed, &serde_json::json!(true)));
    let (a, b) = (plain.final_loss.unwrap(), skipping.final_loss.unwrap());
    assert!((a - b).abs() <= 1e-4 * a.abs(), "head skipping trains the plain run's loss: {a} and {b}");

    let check = |p: Pretrain| p.check().unwrap_err().to_string();
    let e = check(run(&base.checkpoint, &dir, "r1").loop_passes(1));
    assert!(e.contains("loop forcing") && e.contains("qwen3"), "{e}");
    let e = check(run(&base.checkpoint, &dir, "r2").mup(true));
    assert!(e.contains("not initialized with muP"), "{e}");
    assert!(!dir.join("r1").exists() && !dir.join("r2").exists(), "a refused run writes nothing");
}

/// Ouro forced to two of its three loops, over a cross-loop KV memory its from-scratch configuration builds: the run
/// states both, trains other weights than the unforced run, resumes exactly, and its saved state is refused by a run
/// that forces nothing (loop forcing is part of the arithmetic). Head skipping and an impossible pass count are refused
/// by name.
#[brain_testutil::test]
fn ouro_trains_forced_loops_over_its_cross_loop_memory_and_resumes_exactly() {
    let dir = TempDir::new("research-ouro");
    corpus(&dir);
    let mut config = tiny_config("ouro").unwrap();
    config["total_ut_steps"] = serde_json::json!(3);
    config["loop_memory"] = serde_json::json!("same_layer");
    let base = made("ouro", config, InitSpec::default(), &dir, "base");
    let forced = |out: &str| run(&base.checkpoint, &dir, out).loop_passes(2);
    let straight = forced("straight").run().unwrap();
    assert_eq!((&straight.resolved["loop_passes"], &straight.resolved["build"]), (&serde_json::json!(2), &serde_json::json!({"total_ut_steps": 3, "loop_arrangement": "repeat", "loop_memory": "same_layer"})), "{}", straight.resolved);
    let unforced = run(&base.checkpoint, &dir, "unforced").run().unwrap();
    assert_ne!(unforced.weights_digest, straight.weights_digest, "the deepest loop is not trained");

    let state = dir.join("forced.state");
    let cancel = brain::CancelToken::armed();
    let first = forced("resumed").resume_state(&state).checkpoint_every(2).run_with(&cancel, |p| {
        if p.step == 4 {
            cancel.cancel();
        }
    });
    assert_eq!(first.unwrap().status, FineTuneStatus::Cancelled);
    let e = run(&base.checkpoint, &dir, "resumed").resume_state(&state).run().unwrap_err().to_string();
    assert!(e.contains("loop_passes"), "a state of a forced run is not continued unforced: {e}");
    let resumed = forced("resumed").resume_state(&state).checkpoint_every(2).run().unwrap();
    assert_eq!((resumed.status, resumed.resumed_at), (FineTuneStatus::Completed, Some(4)));
    assert_eq!(resumed.weights_digest, straight.weights_digest, "the resumed forced run trains the straight run's weights");

    let e = run(&base.checkpoint, &dir, "r1").head_skipping(true).check().unwrap_err().to_string();
    assert!(e.contains("head skipping") && e.contains("ouro"), "{e}");
    let e = run(&base.checkpoint, &dir, "r2").loop_passes(4).run().unwrap_err().to_string();
    assert!(e.contains('4'), "four passes of a three-loop model: {e}");
    assert!(run(&base.checkpoint, &dir, "r3").loop_passes(0).check().is_err());
}

/// A muP-initialized qwen3 trains with muP's learning rates on request: every tensor's rate scale is the one its
/// initialization recorded (half for the hidden matrices and the head at twice the base width, one elsewhere), the
/// run states the widths and attends at muP's scale; a group for a role muP scales is refused by name.
#[brain_testutil::test]
fn a_mup_base_trains_with_the_learning_rates_its_initialization_recorded() {
    let dir = TempDir::new("research-mup");
    corpus(&dir);
    let base = made("qwen3", tiny_config("qwen3").unwrap(), InitSpec { mup: Some(Mup { base_width: 16, width: 32 }), ..InitSpec::default() }, &dir, "base");
    let trained = run(&base.checkpoint, &dir, "mup").mup(true).run().unwrap();
    let r = &trained.resolved;
    assert_eq!(r["mup"], serde_json::json!({"base_width": 16, "width": 32, "lr_scale": 0.5}), "{r}");
    assert_eq!(r["build"]["attention_scale"], "inv_head_dim", "{r}");
    // The parameters at each rate scale, as the optimizer resolved its groups and as the initialization recorded them.
    let mut resolved = std::collections::BTreeMap::new();
    for g in r["optimizer"]["groups"].as_array().unwrap_or_else(|| panic!("groups resolved: {r}")) {
        *resolved.entry(g["lr_scale"].as_f64().unwrap().to_bits()).or_insert(0u64) += g["parameters"].as_u64().unwrap();
    }
    let mut recorded = std::collections::BTreeMap::new();
    for p in &base.init.parameters {
        *recorded.entry(f64::from(p.lr_scale).to_bits()).or_insert(0u64) += p.numel as u64;
    }
    assert_eq!(resolved, recorded, "every tensor trains at the rate scale its initialization recorded");
    assert_eq!(recorded.len(), 2, "two rate scales");

    let grouped = brain::OptimizerSpec::from_json(&serde_json::json!({"rule": "adamw", "groups": [{"role": "hidden_matrix", "lr_scale": 0.3}]})).unwrap();
    let e = run(&base.checkpoint, &dir, "r1").mup(true).optimizer(grouped).check().unwrap_err().to_string();
    assert!(e.contains("hidden_matrix") && e.contains("muP"), "{e}");
}

/// A qwen3 with HiRes residual streams from nothing: `init_model`'s configuration names `hires_outer_width` (which no
/// `transformers` class reads), so the checkpoint is a brain checkpoint carrying it in its header; it pretrains with
/// held-out evaluations, resumes exactly, is exported as the same kind of checkpoint and scores texts through the
/// SDK. A configuration without it is written as the `transformers` directory it always was.
#[brain_testutil::test]
fn a_hires_qwen3_is_initialized_pretrained_resumed_and_evaluated_end_to_end() {
    let dir = TempDir::new("research-hires");
    corpus(&dir);
    write_corpus(&dir.join("held.jsonl"), 20, 300);
    let plain = made("qwen3", tiny_config("qwen3").unwrap(), InitSpec::default(), &dir, "plain");
    assert!(plain.checkpoint.join("config.json").is_file() && !plain.checkpoint.join("model.brain.safetensors").exists());
    let mut config = tiny_config("qwen3").unwrap();
    config["hires_outer_width"] = serde_json::json!(48);
    let base = made("qwen3", config, InitSpec::default(), &dir, "base");
    assert!(base.checkpoint.join("model.brain.safetensors").is_file() && !base.checkpoint.join("config.json").exists());
    assert!(base.params > plain.params && base.init.parameters.iter().any(|p| p.name.contains("hires_attn.read")), "the read and write projections are drawn");

    let hires = |out: &str| run(&base.checkpoint, &dir, out).held_out(dir.join("held.jsonl")).eval_every(3).eval_batches(2);
    let straight = hires("straight").run().unwrap();
    assert_eq!(straight.resolved["build"]["hires_outer_width"], 48, "{}", straight.resolved);
    assert!(straight.evaluations.len() == 2 && straight.evaluations.iter().all(|(_, _, eval)| eval.is_finite()), "{:?}", straight.evaluations);
    let state = dir.join("hires.state");
    let cancel = brain::CancelToken::armed();
    let first = hires("resumed").resume_state(&state).checkpoint_every(2).run_with(&cancel, |p| {
        if p.step == 4 {
            cancel.cancel();
        }
    });
    assert_eq!(first.unwrap().status, FineTuneStatus::Cancelled);
    let resumed = hires("resumed").resume_state(&state).checkpoint_every(2).run().unwrap();
    assert_eq!((resumed.resumed_at, &resumed.weights_digest), (Some(4), &straight.weights_digest), "the resumed run trains the straight run's weights");
    assert_eq!(resumed.evaluations, straight.evaluations, "and evaluates them the same");

    let trained = straight.checkpoint.unwrap();
    let header = checkpoint::weightio::WeightReader::open(trained.join("model.brain.safetensors").to_str().unwrap()).unwrap().config();
    assert_eq!(header["hires_outer_width"], 48, "the exported checkpoint keeps its streams");
    let scored = brain::TextScoring::from_pretrained(trained.to_str().unwrap()).texts(dir.join("held.jsonl")).block(32).device(crate::chat_fixture::cpu()).run().unwrap();
    assert!(scored.texts.len() == 20 && scored.texts.iter().all(|t| t.nll().is_finite() && t.nll() > 0.0), "every held-out text scores under the trained model");
}

/// A chat full fine-tune takes head skipping as `Pretrain` does: a qwen35 run with it trains the plain run's loss (the
/// head's weight gradient sums fewer chunks, so its bits may differ) and its report states it; a run without it reports
/// the document it always did, and an architecture whose model cannot skip is refused by name at the check.
#[brain_testutil::test]
fn a_chat_full_fine_tune_skips_head_work_on_request() {
    let dir = TempDir::new("research-full-train");
    corpus(&dir);
    crate::from_scratch::write_tool_records(&dir.join("tools.jsonl"));
    let tune = |base: &Path, out: &str| brain::ChatFullFineTune::from_pretrained(base.to_str().unwrap()).dataset(dir.join("tools.jsonl")).steps(3).lr(5e-3).seed(3).thinking(false).device(crate::chat_fixture::cpu()).out_dir(dir.join(out));
    let base = made("qwen35", tiny_config("qwen35").unwrap(), InitSpec::default(), &dir, "qwen35");
    let plain = tune(&base.checkpoint, "plain").run().unwrap();
    let skipping = tune(&base.checkpoint, "skipping").head_skipping(true).run().unwrap();
    assert_eq!((plain.status, skipping.status), (FineTuneStatus::Completed, FineTuneStatus::Completed));
    let (a, b) = (plain.final_loss.unwrap(), skipping.final_loss.unwrap());
    assert!((a - b).abs() <= 1e-4 * a.abs(), "head skipping trains the plain run's loss: {a} and {b}");
    assert_eq!((plain.report().get("head_skipping"), &skipping.report()["head_skipping"]), (None, &serde_json::json!(true)));

    let looped = made("ouro", tiny_config("ouro").unwrap(), InitSpec::default(), &dir, "ouro");
    let e = tune(&looped.checkpoint, "refused").head_skipping(true).check().unwrap_err().to_string();
    assert!(e.contains("head skipping") && e.contains("ouro"), "{e}");
}
