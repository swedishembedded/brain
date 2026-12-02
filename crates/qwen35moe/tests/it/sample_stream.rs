// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! `qwen35moe::sample::generate_kv_stream` -
//! the per-token-callback streaming variants added for `qwen35moe::caps`
//! (P13's `capability` wiring). Mirrors `qwen3::sample`'s own
//! `eos_stops_on_any_id_in_the_slice` / `with_head_matches_the_self_reading_wrapper`
//! coverage for the analogous claims on this crate's streaming entry points:
//! streaming must produce the SAME tokens as the non-streaming `generate_kv`
//! (the callback is purely an observability hook, not a behavior change), an
//! `eos` slice must stop generation at the FIRST id it contains, and the
//! logits the device head gives are those of the f32 head.

use data::rng::{random_seed, Rng};
use qwen35moe::config::Qwen35Config;
use qwen35moe::model::Qwen35;
use qwen35moe::sample::{generate_kv, generate_kv_stream};

fn tiny_model() -> (Qwen35, Vec<u32>) {
    let cfg = Qwen35Config::tiny();
    let init = qwen35moe::init::init_weights(&cfg, 11);
    let cap = cfg.block_size;
    let model = Qwen35::new(cfg.clone(), 1, cap, &init);
    let prompt: Vec<u32> = (0..4).map(|i| (i * 7 + 1) % cfg.vocab).collect();
    (model, prompt)
}

#[brain_testutil::test]
fn streaming_matches_non_streaming_and_calls_back_once_per_token() {
    let (model, prompt) = tiny_model();
    let seed = random_seed();
    let mut r1 = Rng::new(seed);
    let plain = generate_kv(&model, &prompt, 6, 0.0, 0, 1.0, &[], &mut r1);

    let mut calls = Vec::new();
    let mut r2 = Rng::new(seed);
    let streamed = generate_kv_stream(&model, &prompt, 6, 0.0, 0, 1.0, &[], &mut r2, &mut |i, t| {
        calls.push((i, t));
        true
    });
    assert_eq!(streamed, plain, "streaming must produce the same tokens as generate_kv");
    assert_eq!(calls.len(), plain.len(), "on_token must fire exactly once per accepted token");
    for (i, (idx, tok)) in calls.iter().enumerate() {
        assert_eq!(*idx, i, "callback index must be the token's position in the output");
        assert_eq!(*tok, plain[i]);
    }
}

#[brain_testutil::test]
fn eos_stops_on_any_id_in_the_slice() {
    let (model, prompt) = tiny_model();
    let seed = random_seed();
    let mut r0 = Rng::new(seed);
    let full = generate_kv(&model, &prompt, 8, 0.0, 0, 1.0, &[], &mut r0);
    assert!(!full.is_empty(), "greedy generation produced nothing to test against");
    let never_occurs = 999_999u32;
    let stop_at_id = full[0];

    let mut r1 = Rng::new(seed);
    let truncated = generate_kv_stream(&model, &prompt, 8, 0.0, 0, 1.0, &[never_occurs, stop_at_id], &mut r1, &mut |_, _| true);
    assert!(truncated.is_empty(), "must stop before emitting the eos id (the very first sampled token here)");

    // Order in the slice must not matter.
    let mut r2 = Rng::new(seed);
    let truncated2 = generate_kv_stream(&model, &prompt, 8, 0.0, 0, 1.0, &[stop_at_id, never_occurs], &mut r2, &mut |_, _| true);
    assert_eq!(truncated2, truncated);

    // An empty eos slice never stops early.
    let mut r3 = Rng::new(seed);
    let no_stop = generate_kv_stream(&model, &prompt, 8, 0.0, 0, 1.0, &[], &mut r3, &mut |_, _| true);
    assert_eq!(no_stop, full, "empty eos slice must not stop generation");
}

#[brain_testutil::test]
fn on_token_returning_false_stops_generation_early_but_keeps_the_token() {
    let (model, prompt) = tiny_model();
    let seed = random_seed();
    let mut rng = Rng::new(seed);
    let mut seen = 0usize;
    let out = generate_kv_stream(&model, &prompt, 10, 0.0, 0, 1.0, &[], &mut rng, &mut |_, _| {
        seen += 1;
        seen < 3 // stop after the 3rd accepted token
    });
    assert_eq!(out.len(), 3, "generation must stop as soon as on_token returns false, keeping that token");
}

#[brain_testutil::test]
fn the_device_head_gives_the_logits_of_the_f32_head() {
    let (model, prompt) = tiny_model();
    let head = model.read_weight(model.cfg.head_weight());
    model.reset_decode_cache();
    let hidden = prompt.iter().fold(Vec::new(), |_, &t| model.step(t));
    let (vocab, d) = (model.cfg.vocab as usize, model.cfg.d_model as usize);
    let want = model::hostmath::matvec_par(&head, &hidden, vocab, d);
    let got = model.head_logits(&hidden);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).abs() <= 1e-4 * w.abs().max(1.0), "logit {i}: device {g}, host {w}");
    }
}
