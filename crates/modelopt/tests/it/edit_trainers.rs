// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! Spec of the build an edit runs on through the SDK: each architecture's LoRA
//! build over its checkpoint held as an fp32 frozen base, visited by
//! `modelopt::EditFit`. The edit holds on it, which needs that build to offer
//! the edit seams and to take the edit's weights in place.

use gpu_core::select::Dtype;
use model::finetune::{ChatTrainer, LoraRequest};
use model::ops::TierPolicy;
use model::FitOpts;
use modelopt::edit::batch::Shape;
use modelopt::edit::{Association, EditRequest, Kind, MomentSource, Probe, Settings};
use modelopt::EditFit;

const ROWS: usize = 4;
const BLOCK: usize = 16;

fn rows(n: usize, len: usize, vocab: u32, seed: u64) -> Vec<Vec<u32>> {
    model::hostmath::randn(n * len, seed).chunks(len).map(|r| r.iter().map(|x| ((x.abs() * 7919.0) as u32) % vocab).collect()).collect()
}

/// Edit the checkpoint at `path` through `T`'s LoRA build over an fp32 frozen base, naming no projection: the edit
/// writes the MLP output projection the model declares (`down`, `down_proj`, ...).
fn edit_through<T: ChatTrainer>(path: &std::path::Path, vocab: u32) -> modelopt::edit::Edited {
    edit_held_as::<T>(path, vocab, &TierPolicy::uniform(Dtype::F32))
}

fn edit_held_as<T: ChatTrainer>(path: &std::path::Path, vocab: u32, base: &TierPolicy) -> modelopt::edit::Edited {
    let assoc = Association { id: "a".into(), kind: Kind::Insert, prompt: vec![1, 2, 3, 4, 5], subject_last: 4, target: vec![9], phrasings: Vec::new(), paraphrases: Vec::new(), neighbourhood: vec![Probe { prompt: vec![3, 4, 5, 6], target: vec![7] }], recovery: Vec::new(), keep: Vec::new() };
    let settings = Settings { layers: vec![1, 2], target_steps: 60, prefixes: rows(2, 3, vocab, 9), ..Settings::default() };
    let preserved = rows(12, 12, vocab, 4);
    let request = EditRequest { associations: std::slice::from_ref(&assoc), settings: &settings, shape: Shape { rows: ROWS, block: BLOCK }, preserved: &preserved, moments: None, source: MomentSource { weights: "w".into(), text: "t".into() } };
    let mut progress = |_| {};
    let mut fit = EditFit { request, on_progress: &mut progress, edited: None, peak_bytes: None };
    let opts = FitOpts { batch_size: ROWS as u32, block_size: BLOCK as u32, steps: 1, seed: 1, ..Default::default() };
    T::train_lora(path, &LoraRequest { rank: 1, alpha: 1.0, continue_from: None, base, modules_to_save: &[] }, &opts, &mut fit).expect("the LoRA build runs the edit");
    assert!(fit.peak_bytes.is_some_and(|b| b > 0), "the edit reports the device bytes its build held at most");
    fit.edited.expect("the edit ran")
}

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("brain-edit-trainers-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[brain_testutil::test]
fn qwen3s_frozen_base_build_takes_an_edit() {
    let cfg = qwen3::QwenConfig { d_model: 64, d_ff: 96, n_layers: 4, block_size: BLOCK as u32, max_position_embeddings: BLOCK as u32, tie_embeddings: false, ..qwen3::QwenConfig::tiny() };
    let mut init = qwen3::init_weights(&cfg, 5);
    init.get_mut("lm_head.weight").unwrap().iter_mut().for_each(|w| *w *= 50.0);
    let m = qwen3::Qwen::new_training_on(None, cfg.clone(), 1, BLOCK as u32, &init, gpu_core::provider::library::GemmPrecision::Fp32Reference, &qwen3::model::FullFtBuild::ambient()).unwrap();
    let dir = scratch("qwen3");
    let path = dir.join("model.safetensors");
    m.save(path.to_str().unwrap());
    drop(m);
    let edited = edit_through::<qwen3::finetune::Qwen3Trainer>(&path, cfg.vocab);
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(edited.report.after.efficacy, Some(1.0), "{:?}", edited.report.associations[0].after.target);
}

/// A base too large for its card in fp32 is held in bf16 with only the edited projections in fp32: the edit reads and
/// writes those in place and holds as it does on an fp32 base.
#[brain_testutil::test]
fn qwen3s_bf16_frozen_base_takes_an_edit_at_its_fp32_sites() {
    let cfg = qwen3::QwenConfig { d_model: 64, d_ff: 96, n_layers: 4, block_size: BLOCK as u32, max_position_embeddings: BLOCK as u32, tie_embeddings: false, ..qwen3::QwenConfig::tiny() };
    let mut init = qwen3::init_weights(&cfg, 5);
    init.get_mut("lm_head.weight").unwrap().iter_mut().for_each(|w| *w *= 50.0);
    let m = qwen3::Qwen::new_training_on(None, cfg.clone(), 1, BLOCK as u32, &init, gpu_core::provider::library::GemmPrecision::Fp32Reference, &qwen3::model::FullFtBuild::ambient()).unwrap();
    let dir = scratch("qwen3bf");
    let path = dir.join("model.safetensors");
    m.save(path.to_str().unwrap());
    drop(m);
    let policy = TierPolicy::uniform(Dtype::BF16).with(&["blocks.1.mlp.down.weight", "blocks.2.mlp.down.weight"], Dtype::F32);
    let edited = edit_held_as::<qwen3::finetune::Qwen3Trainer>(&path, cfg.vocab, &policy);
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(edited.report.after.efficacy, Some(1.0), "{:?}", edited.report.associations[0].after.target);
}

#[brain_testutil::test]
fn qwen35s_frozen_base_build_takes_an_edit() {
    let cfg = qwen35::config::Qwen35Config { block_size: BLOCK as u32, max_position_embeddings: BLOCK as u32, ..qwen35::config::Qwen35Config::tiny() };
    let mut init = qwen35::init::init_weights(&cfg, 5);
    init.get_mut("lm_head.weight").unwrap().iter_mut().for_each(|w| *w *= 50.0);
    let m = qwen35::model::Qwen35::new_train_on(gpu_core::Gpu::new_cpu(qwen35::model::pipelines()), cfg.clone(), 1, BLOCK as u32, &init);
    let dir = scratch("qwen35");
    let path = dir.join("model.safetensors");
    m.save(path.to_str().unwrap());
    drop(m);
    let edited = edit_through::<qwen35::finetune::Qwen35Trainer>(&path, cfg.vocab);
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(edited.report.after.efficacy, Some(1.0), "{:?}", edited.report.associations[0].after.target);
}

#[brain_testutil::test]
fn ripples_frozen_base_build_takes_an_edit() {
    let cfg = ricursive::TrainConfig { block_size: BLOCK as u32, ..ricursive::TrainConfig::tiny() };
    let vocab = cfg.model.vocab_size as u32;
    let mut init = cfg.tiny_weights(5);
    init.get_mut("lm_head.weight").unwrap().iter_mut().for_each(|w| *w *= 50.0);
    let m = ricursive::Ripple::build(cfg, 1, BLOCK as u32, &init, &ricursive::TrainOpts::default(), true).unwrap();
    let dir = scratch("ripple");
    let path = dir.join("model.safetensors");
    model::Model::save(&m, path.to_str().unwrap());
    drop(m);
    let edited = edit_through::<ricursive::finetune::RippleTrainer>(&path, vocab);
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(edited.report.after.efficacy, Some(1.0), "{:?}", edited.report.associations[0].after.target);
}

#[brain_testutil::test]
fn qwen35moes_frozen_base_build_takes_an_edit() {
    let cfg = qwen35moe::config::Qwen35Config { block_size: BLOCK as u32, max_position_embeddings: BLOCK as u32, ..qwen35moe::config::Qwen35Config::tiny() };
    let mut init = qwen35moe::init::init_weights(&cfg, 5);
    init.get_mut("lm_head.weight").unwrap().iter_mut().for_each(|w| *w *= 50.0);
    let m = qwen35moe::model::Qwen35::new_train_on(gpu_core::Gpu::new_cpu(qwen35moe::model::pipelines()), cfg.clone(), 1, BLOCK as u32, &init);
    let dir = scratch("qwen35moe");
    let path = dir.join("model.safetensors");
    model::Model::save(&m, path.to_str().unwrap());
    drop(m);
    let edited = edit_through::<qwen35moe::finetune::Qwen35MoeTrainer>(&path, cfg.vocab);
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(edited.report.after.efficacy, Some(1.0), "{:?}", edited.report.associations[0].after.target);
}
