// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: the forward served by the shared continuous-batching scheduler (`model::serve::Scheduler` over
//! `deepseek41::serve::Engine`) generates, for every request of a batch of different prompts, the greedy tokens that
//! request generates alone through `Model::forward` (prefill, then one decode step per token), on the tiny configuration
//! with fp32 activations. The scheduler batches the prompts' prefills and every decode step into one forward call each.

use deepseek41::forward::{kernels, Model, Numerics};
use deepseek41::serve::Engine;
use deepseek41::weights::Weights;
use model::serve::{Request, Scheduler};

use crate::forward::{tiny_config, DUMPER};

#[brain_testutil::test]
fn the_scheduler_serves_a_batch_as_each_request_alone() {
    let dir = brain_testutil::testdata_path("golden/deepseek41");
    let Some(src) = brain_testutil::golden::Source::open(&dir, DUMPER) else { return };
    if !src.require(&[("dim", 64), ("n_layers", 9)]) {
        return;
    }
    let enc_dir = dir.join("tiny/hf-encoded");
    let cfg = tiny_config(&enc_dir);
    let vocab = data::engram_vocab::compressed_vocab(&std::fs::read_to_string(enc_dir.join("tokenizer.json")).expect("tokenizer.json")).expect("compressed vocabulary");
    let taps = brain_testutil::parity::load(&dir.join("fp32/text.safetensors"));
    let prompt: Vec<u32> = taps["prefill/tokens"].data.iter().map(|&v| v as u32).collect();
    let prompts = [prompt.clone(), prompt[..prompt.len() - 3].to_vec(), prompt[2..].to_vec(), prompt.iter().rev().copied().collect()];
    let max_new = 6;
    let g = gpu_core::testgpu::dev(kernels());
    let model = || Model::new(&g, tiny_config(&enc_dir), Weights::load(&enc_dir, &cfg).unwrap(), vocab.map.clone(), Numerics::Fp32, cfg.n_layers as usize).unwrap_or_else(|e| panic!("{e}"));
    let alone = model();
    let want: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| {
            let mut cache = alone.cache(64);
            let mut logits = alone.forward(&mut cache, p, None).unwrap();
            let mut out = Vec::new();
            for _ in 0..max_new {
                let t = model::hostmath::argmax_row(&logits) as u32;
                out.push(t);
                logits = alone.forward(&mut cache, &[t], None).unwrap();
            }
            out
        })
        .collect();
    let served = model();
    let budget = served.cache_bytes(64) * prompts.len() as u64;
    let mut s = Scheduler::new(Engine::new(served, 64, budget).unwrap_or_else(|e| panic!("{e}")), prompts.len());
    let ids: Vec<u64> = prompts.iter().map(|p| s.submit(Request { prompt: p.clone(), max_new, stop: vec![] })).collect();
    let got = s.run();
    for (i, id) in ids.iter().enumerate() {
        assert_eq!(got[id], want[i], "request {i}: the served tokens differ from its own greedy run");
    }
    println!("served {} requests of {max_new} tokens in batched calls, each equal to its own run", prompts.len());
}
