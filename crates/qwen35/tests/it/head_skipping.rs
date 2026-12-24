// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training language models without
// paying for work that cannot change the result for its clients. If your team
// needs expertise in measured training-efficiency work then you can procure our
// services by sending an email to info@swedishembedded.com.

//! Selective LM-head work on qwen35 (PT-B17, the shared `model::head_ce` live chunks): with head skipping on, the
//! chunked head computes no 64-row chunk whose targets are all IGNORE, in the forward or the backward. The loss and
//! every gradient are the unskipped build's (the head's weight gradient sums fewer chunks, so within the binary32
//! bound of the step), the work left out is reported priced per skipped GEMM, a batch that skips nothing reports
//! nothing, and a build without the chunked head says so by name.

use std::collections::HashMap;

use gpu_core::Gpu;
use model::{Model, IGNORE};
use qwen35::config::Qwen35Config;
use qwen35::model::{pipelines, Qwen35, TrainOpts};

const T: u32 = 24;
const B: u32 = 8;
/// The rows of one head chunk once the head's budget forces chunking.
const CHUNK: u64 = 64;

/// Sequences 0-2 carry no target, so the first 64 of the 192 rows the head reads are one unsupervised chunk.
fn batch() -> (Vec<u32>, Vec<u32>) {
    let n = (T * B) as usize;
    let x = (0..n).map(|i| ((i * 7 + 3) % 29) as u32).collect();
    let y = (0..n).map(|i| if i < 3 * T as usize { IGNORE } else { ((i * 11 + 5) % 29) as u32 }).collect();
    (x, y)
}

/// The loss, every gradient in the configuration's order and the work reported eliminated, of one forward and backward.
type Run = (f32, Vec<(String, Vec<f32>)>, Option<model::EliminatedWork>);

fn run(cfg: &Qwen35Config, init: &HashMap<String, Vec<f32>>, skipping: bool, y: &[u32]) -> Run {
    let opts = TrainOpts { head_budget_words: Some(CHUNK * u64::from(cfg.vocab)), gemm_precision: gpu_core::provider::library::GemmPrecision::Fp32Reference, ..TrainOpts::default() };
    let mut m = Qwen35::new_train_opts_on(Gpu::new(pipelines()), cfg.clone(), B, T, init, &opts);
    if skipping {
        Model::enable_head_skipping(&mut m).expect("a full qwen35 build skips head chunks");
    }
    let (x, _) = batch();
    Model::set_batch(&m, model::Batch::Lm { tokens: &x, targets: y });
    m.zero_grads();
    let loss = Model::forward(&m);
    Model::backward(&m);
    let grads = cfg.param_list().into_iter().map(|(name, _)| (name.clone(), m.read_grad(&name))).collect();
    (loss, grads, Model::eliminated_work(&m))
}

#[brain_testutil::test]
fn skipped_head_chunks_train_as_the_unskipped_head_and_report_the_work_they_eliminate() {
    let cfg = Qwen35Config::tiny();
    let init = qwen35::init::init_weights(&cfg, 0xa6);
    let (_, y) = batch();
    let (loss, grads, none) = run(&cfg, &init, false, &y);
    assert_eq!(none, None, "the default build eliminates nothing");
    let (skipped_loss, skipped_grads, eliminated) = run(&cfg, &init, true, &y);
    assert_eq!(loss.to_bits(), skipped_loss.to_bits(), "the loss sums the same per-token values; the skipped ones are zero");
    for ((name, a), (_, b)) in grads.iter().zip(&skipped_grads) {
        let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-12);
        let worst = a.iter().zip(b).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
        assert!(worst <= 1e-5 * scale, "{name}: the skipping build's gradient differs by {worst} (scale {scale})");
    }
    // Forward: the logits of the 64 skipped rows. Backward: their recomputed logits (three chunks), the input
    // gradient and the trained head's weight gradient.
    let forward_flops = CHUNK * 2 * u64::from(cfg.vocab) * u64::from(cfg.d_model);
    assert_eq!(eliminated, Some(model::EliminatedWork { head_rows: CHUNK, forward_flops, backward_flops: 3 * forward_flops }));

    let supervised: Vec<u32> = (0..(T * B) as usize).map(|i| ((i * 11 + 5) % 29) as u32).collect();
    let (_, _, nothing) = run(&cfg, &init, true, &supervised);
    assert_eq!(nothing, Some(model::EliminatedWork::default()), "a batch with every chunk supervised skips nothing");
}

#[brain_testutil::test]
fn a_build_without_the_chunked_head_says_so() {
    let cfg = Qwen35Config::tiny();
    let init = qwen35::init::init_weights(&cfg, 1);
    let mut m = Qwen35::new_on(Gpu::new(pipelines()), cfg, 1, T, &init);
    let e = Model::enable_head_skipping(&mut m).unwrap_err();
    assert!(e.contains("head skipping") && e.contains("chunked LM head"), "{e}");
}
