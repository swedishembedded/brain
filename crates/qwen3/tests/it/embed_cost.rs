// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements batched text-embedding services for
// retrieval and search for its clients. If your team needs expertise in
// serving embedding models at throughput then you can procure our services
// by sending an email to info@swedishembedded.com.

//! What one `embed` request costs on the real Qwen3-Embedding-0.6B through the batched build the served resident
//! runs it on: tokenizing it, and one forward of one input against one of a full build of eight. A request that runs
//! alone should cost a fraction of a full forward; a ratio near one means the forward computes rows it does not need.
//!
//! ```text
//! make test/one P=brain-qwen3 T=it ARGS="embed_cost --ignored [--device gpu0 --backend cuda]"
//! ```

use std::time::{Duration, Instant};

use data::qwen_tokenizer::QwenBpe;
use qwen3::embed::{embed_ids, BatchEmbedder};

/// Forwards timed per shape, after one warm-up.
const RUNS: usize = 5;

fn median(mut runs: Vec<Duration>) -> Duration {
    runs.sort();
    runs[runs.len() / 2]
}

#[brain_testutil::test]
#[ignore = "benchmark: needs Qwen/Qwen3-Embedding-0.6B in the model store"]
fn one_embed_request_costs_a_fraction_of_a_full_batch() {
    let Some(dir) = brain_testutil::stored_model("Qwen/Qwen3-Embedding-0.6B") else { return };
    let tok = QwenBpe::from_file(dir.join("tokenizer.json").to_str().expect("utf-8 path")).expect("tokenizer");
    let passages: Vec<String> = (0..8)
        .map(|i| format!("Fakturan nummer {i} avser leverans av reservdelar till verkstaden i Göteborg under november, med betalning inom trettio dagar och dröjsmålsränta enligt avtalet."))
        .collect();
    let clock = Instant::now();
    let ids: Vec<Vec<u32>> = passages.iter().map(|p| embed_ids(&tok, p, None, 0)).collect();
    let tokenize = clock.elapsed() / passages.len() as u32;
    let len = ids.iter().map(Vec::len).max().expect("passages").next_power_of_two() as u32;
    let clock = Instant::now();
    let embedder = BatchEmbedder::open(dir.to_str().expect("utf-8 path"), 8, len).expect("the batched build opens");
    let build = clock.elapsed();
    let inputs: Vec<&[u32]> = ids.iter().map(Vec::as_slice).collect();
    let time = |n: usize| {
        embedder.last_states(&inputs[..n]).expect("embedded");
        median(
            (0..RUNS)
                .map(|_| {
                    let clock = Instant::now();
                    embedder.last_states(&inputs[..n]).expect("embedded");
                    clock.elapsed()
                })
                .collect(),
        )
    };
    let (one, eight) = (time(1), time(8));
    println!(
        "{} tokens a passage, rows of {len}: tokenize {tokenize:?} a passage, build {build:?}, one input {one:?} ({:.1}/s), eight inputs {eight:?} ({:.1}/s); one costs {:.2} of eight",
        ids[0].len(),
        1.0 / one.as_secs_f64(),
        8.0 / eight.as_secs_f64(),
        one.as_secs_f64() / eight.as_secs_f64()
    );
    assert!(one < eight, "one input must cost less than a full batch: {one:?} vs {eight:?}");
}
