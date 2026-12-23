// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training language models without paying for work that cannot change
// the result for its clients. If your team needs expertise in measured training-efficiency work then you can procure
// our services by sending an email to info@swedishembedded.com.

//! Spec: selective LM-head work (training efficiency A6, PT-B17).
//!
//! * With head skipping on (`Model::enable_head_skipping`), the chunked LM head computes no chunk of rows whose
//!   targets are all IGNORE, in the forward or the backward: a prompt's chunks cost no logits, no softmax, no input
//!   or weight gradient.
//! * That is an optimisation of a training path, so it is held to the path it replaces (testing rule 2b): one full
//!   fine-tuning step over the eight real A2 records, from one fixed state, through the unskipped path run twice (its
//!   band) and the skipping path, comparing the loss, every supervised log-probability, every gradient and every
//!   weight after the update.
//! * The work it eliminated is reported (`Model::eliminated_work`, summed into `StepWork::eliminated` by the fit loop)
//!   from the chunks it did not dispatch: the test counts the all-IGNORE 64-row chunks of each micro-batch itself and
//!   prices their skipped GEMMs (`2 V d` FLOPs per row for the logits, the backward's recomputed logits, the input
//!   gradient and the head's weight gradient).
//! * A build that cannot skip says so by name.

use std::collections::HashMap;

use brain_testutil::step_parity::{self, Observation};
use model::Model;
use qwen3::{Qwen, QwenConfig, IGNORE};

use super::step_parity::{pack, records, BLOCK, ROWS};

/// The rows a head chunk holds once the tile budget forces chunking.
const CHUNK: usize = 64;

fn config(vocab: u32) -> QwenConfig {
    QwenConfig { vocab, block_size: BLOCK, max_position_embeddings: BLOCK, d_model: 32, d_ff: 64, ..QwenConfig::tiny() }
}

/// The fixed state every path starts from.
fn init(cfg: &QwenConfig) -> HashMap<String, Vec<f32>> {
    // seed: one fixed problem both paths are compared on
    qwen3::init_weights(cfg, 0xa6)
}

/// One optimiser step over the records, `ROWS` a micro-batch; the observation and the work reported eliminated.
fn step(skipping: bool) -> (Observation, model::EliminatedWork, u64) {
    let (recs, vocab) = records();
    let cfg = config(vocab);
    let w = init(&cfg);
    // A 64-row chunk of logits fits the binding budget; the head is built under it.
    let mut m = model::block::with_tile_budget_words(CHUNK as u64 * u64::from(vocab), || Qwen::new(cfg.clone(), ROWS as u32, BLOCK, &w));
    if skipping {
        Model::enable_head_skipping(&mut m).expect("a full qwen3 build skips head chunks");
    }
    let t = BLOCK as usize;
    let batches: Vec<(Vec<u32>, Vec<u32>)> = recs.chunks(ROWS).map(|rows| pack(&rows.iter().collect::<Vec<_>>(), t)).collect();
    let count = batches.iter().map(|(_, y)| y.iter().filter(|&&v| v != IGNORE).count()).sum::<usize>() as f32;
    let (mut obs, mut eliminated, mut expected) = (Observation::default(), model::EliminatedWork::default(), 0u64);
    m.zero_grads();
    for (x, y) in &batches {
        Model::set_batch(&m, model::Batch::Lm { tokens: x, targets: y });
        m.set_loss_denominator(count);
        obs.loss += f64::from(m.forward());
        let lp = m.batch_token_logprobs();
        obs.logprobs.extend((0..y.len()).filter(|&i| y[i] != IGNORE).map(|i| lp[i]));
        m.backward();
        eliminated += Model::eliminated_work(&m).unwrap_or_default();
        expected += skipped_rows(y, t, Model::computed_tokens(&m).unwrap() as usize / ROWS);
    }
    let names = m.param_names();
    obs.grads = names.iter().map(|n| (n.clone(), m.read_grad(n))).collect();
    m.adamw_step(1, 1e-3, 0.0, model::Adam::default(), Some(1.0), 1.0);
    obs.weights = names.iter().map(|n| (n.clone(), m.read_weight(n))).collect();
    let per_row = 2 * u64::from(vocab) * u64::from(cfg.d_model);
    (obs, eliminated, expected * per_row)
}

/// Rows in the all-IGNORE chunks of a micro-batch, counted from its targets laid out as the model computes them: each
/// row's first `run` positions, row after row, cut into `CHUNK`-row chunks.
fn skipped_rows(y: &[u32], t: usize, run: usize) -> u64 {
    let laid: Vec<u32> = y.chunks(t).flat_map(|row| row[..run].iter().copied()).collect();
    laid.chunks(CHUNK).filter(|c| c.iter().all(|&v| v == IGNORE)).map(|c| c.len() as u64).sum()
}

#[brain_testutil::test]
fn skipped_head_chunks_train_as_the_unskipped_head_and_report_the_work_they_eliminate() {
    let (old, none, _) = step(false);
    let (old_again, _, _) = step(false);
    let (new, eliminated, forward_flops) = step(true);
    assert_eq!(none, model::EliminatedWork::default(), "the default path eliminates nothing");
    let positions = ROWS * BLOCK as usize + 4;
    step_parity::assert_parity("head chunks skipped", &old, &old_again, &new, brain_testutil::training::step_bound(positions));
    assert!(forward_flops > 0, "the records' prompts leave whole chunks unsupervised");
    // Forward: the logits. Backward: the recomputed logits, the input gradient and the trained head's weight gradient.
    assert_eq!(eliminated, model::EliminatedWork { forward_flops, backward_flops: 3 * forward_flops, head_rows: forward_flops / (2 * u64::from(records().1) * 32) });
}

#[brain_testutil::test]
fn a_build_whose_head_cannot_skip_says_so() {
    let cfg = QwenConfig::tiny();
    let w = qwen3::init_weights(&cfg, 1);
    let mut m = Qwen::new(cfg, 2, 6, &w);
    m.enable_external_head();
    let e = Model::enable_head_skipping(&mut m).unwrap_err();
    assert!(e.contains("head skipping") && e.contains("external"), "{e}");
}
