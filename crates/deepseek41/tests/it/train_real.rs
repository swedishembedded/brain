// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! GPU ladder rung 1b (`large-models.md`): QLoRA on the whole release (763 B parameters) on ONE device. The frozen
//! weights stay as the checkpoint stores them: dense layers on the device as fp8 tiles (kept within a budget planned
//! from the device's free memory, else streamed per layer), routed experts as MXFP4 read when the router selects them
//! (held in the expert cache within its budget) and multiplied as stored by the grouped GEMMs, the Engram rows read as
//! exact ranges; adapters (rank 16 on `wq_a`, `wq_b`, `wkv`, `wo_b` of all 40 layers) train with AdamW; every layer is
//! recomputed in the backward from its kept input (`deepseek41::train`).
//!
//! Two runs: the served arithmetic (`Numerics::Quant`: the frozen products over e4m3 rows on the op façade's tensor-core
//! paths, straight-through gradients) and the activation-f32 one. Each plans the device's expert cache and, behind it,
//! a host-memory tier of experts from the measured free memory; the trainer plans each step's expert reads.
//!
//! Data: a small text already in the repository (`crates/qwen35/tests/fixtures/real_prompts.txt`, the project's own
//! documentation prose), tokenized by the release's tokenizer and cut into sequences of [`SEQ`] tokens: the first
//! [`TRAIN`] train, the last [`HELD`] are held out. The harness trains [`EPOCHS`] passes over the train sequences and
//! prints each step's loss, wall time and phases, tokens per second, the device's peak and the host's peak RSS, then the
//! held-out loss before and after, and one more step under the backend's kernel timers (device time against wall time);
//! it asserts that the training loss on the fixed batch went down (the last pass against the first) and that the
//! held-out loss did not blow up (within a tenth of its start).

use std::time::Instant;

use data::qwen_tokenizer::QwenBpe;
use data::tokenizer::Tokenizer;
use deepseek41::forward::{ExpertEviction, Model, Numerics};
use deepseek41::train::{kernels, lora_cfg, TrainOptions, Trainer};
use deepseek41::weights::{Reads, Weights};

use crate::forward_real::{device_available, gib, host_available, print_kernel_times, proc_io, release};

/// Tokens per sequence.
const SEQ: usize = 64;
/// Sequences trained on and held out.
const TRAIN: usize = 2;
const HELD: usize = 2;
/// Passes over the train sequences.
const EPOCHS: usize = 4;
const RANK: u32 = 16;
const ALPHA: f32 = 32.0;
const LR: f32 = 5e-4;

const TEXT: &str = include_str!("../../../qwen35/tests/fixtures/real_prompts.txt");

fn mean(v: &[f32]) -> f32 {
    v.iter().sum::<f32>() / v.len() as f32
}

#[brain_testutil::test]
#[ignore = "a training harness for one GPU with the release; long (the experts a step selects are read from storage)"]
fn qlora_learns_on_the_release_on_one_device() {
    harness(Numerics::Quant);
}

#[brain_testutil::test]
#[ignore = "a training harness for one GPU with the release; long (the experts a step selects are read from storage)"]
fn qlora_learns_on_the_release_on_one_device_in_f32_activations() {
    harness(Numerics::Fp32);
}

/// The harness (module doc) in `numerics`: the served arithmetic (`Numerics::Quant`, the frozen products on the op
/// façade's tensor-core paths) or the activation-f32 one (every dense product over the weights' f32 decode).
fn harness(numerics: Numerics) {
    let Some(r) = release() else { return };
    println!("numerics: {numerics:?}");
    let tok = QwenBpe::from_file(&r.ckpt.join("tokenizer.json").to_string_lossy()).unwrap_or_else(|e| panic!("{e}"));
    let mut ids = vec![0u32];
    ids.extend(tok.encode(TEXT));
    let seqs: Vec<Vec<u32>> = ids.as_chunks::<SEQ>().0.iter().map(|c| c.to_vec()).collect();
    assert!(seqs.len() >= TRAIN + HELD, "{} tokens give {} sequences of {SEQ}", ids.len(), seqs.len());
    let (train, held) = (&seqs[..TRAIN], &seqs[seqs.len() - HELD..]);
    println!("data: {} tokens, {} sequences of {SEQ}: {TRAIN} train (the first), {HELD} held out (the last)", ids.len(), seqs.len());

    brain_testutil::reset_peak_rss();
    let g = gpu_core::testgpu::dev(kernels());
    let w = Weights::open_with(&r.ckpt, &r.cfg, Reads::Direct).unwrap_or_else(|e| panic!("{e}"));
    let model = Model::new(&g, r.cfg.clone(), w, r.vocab.clone(), numerics, r.cfg.n_layers as usize).unwrap_or_else(|e| panic!("{e}"));
    let seed = data::rng::random_seed();
    let t = Trainer::new(&model, lora_cfg(RANK, ALPHA), SEQ, seed, TrainOptions::stored()).unwrap_or_else(|e| panic!("{e}"));
    let n_adapter: usize = t.adapter_names().iter().map(|n| t.read_adapter(n).len()).sum();
    println!("adapters: rank {RANK}, alpha {ALPHA}, {} tensors, {:.1} M parameters; seed {seed}", t.adapter_names().len(), n_adapter as f64 / 1e6);

    // the first held-out pass streams every layer (nothing kept): it measures the step's working set
    g.reset_memory_peak();
    let live0 = g.memory_usage().map_or(0, |u| u.live);
    let t0 = Instant::now();
    let first = t.loss(&held[0]).unwrap_or_else(|e| panic!("{e}"));
    let work = g.memory_usage().map_or(0, |u| u.peak_live.saturating_sub(live0));
    println!("held-out sequence 0 streamed: loss {first:.4} in {:.1} s; forward working set {:.2} GiB", t0.elapsed().as_secs_f64(), gib(work));
    // a backward recomputes a layer and holds its gradients beside the forward's working set: keep twice that free
    if let Some(avail) = device_available(&g) {
        let room = avail.saturating_sub(2 * work);
        let dense = model.dense_resident_bytes().min(room);
        model.set_resident_budget(dense);
        model.set_expert_cache(room - dense, ExpertEviction::Lru);
        println!(
            "plan: device available {:.1} GiB, reserve {:.1} GiB: layer weights {:.1} GiB (all {:.1}), expert cache {:.1} GiB ({} experts)",
            gib(avail),
            gib(2 * work),
            gib(dense),
            gib(model.dense_resident_bytes()),
            gib(room - dense),
            (room - dense) / model.expert_bytes().max(1)
        );
    }
    // the host tier behind the device cache: what the host has free, less twice the process's peak so far
    if let Some(avail) = host_available() {
        let host = avail.saturating_sub(2 * brain_testutil::peak_rss_bytes());
        model.set_expert_host_cache(host);
        println!("plan: host available {:.1} GiB: expert host tier {:.1} GiB ({} experts)", gib(avail), gib(host), host / model.expert_bytes().max(1));
    }
    let held_loss = |label: &str| -> f32 {
        let t0 = Instant::now();
        let v: Vec<f32> = held.iter().map(|s| t.loss(s).unwrap_or_else(|e| panic!("{e}"))).collect();
        println!("held-out loss {label}: {:.4} ({v:?}) in {:.1} s", mean(&v), t0.elapsed().as_secs_f64());
        mean(&v)
    };
    let before = held_loss("before");
    let mut per_epoch: Vec<Vec<f32>> = Vec::new();
    let (mut wall, mut tokens) = (0.0, 0usize);
    for epoch in 0..EPOCHS {
        let mut losses = Vec::new();
        for (i, seq) in train.iter().enumerate() {
            let step = (epoch * TRAIN + i + 1) as u32;
            model.reset_expert_cache_stats();
            g.reset_memory_peak();
            let t0 = Instant::now();
            let loss = t.step(seq, step, LR).unwrap_or_else(|e| panic!("step {step}: {e}"));
            let dt = t0.elapsed().as_secs_f64();
            if epoch > 0 {
                (wall, tokens) = (wall + dt, tokens + seq.len());
            }
            let (st, tm) = (model.expert_cache_stats(), t.times());
            println!(
                "step {step} (epoch {epoch}, sequence {i}): loss {loss:.4}, {dt:.1} s ({:.1} tokens/s; forward {:.1}, head {:.1}, backward {:.1}, optimizer {:.2} s), experts {} selected: {} hit, {} from host memory, {} read from storage ({:.1} GB), device peak {:.1} GiB, host peak RSS {:.1} GiB",
                seq.len() as f64 / dt,
                tm.forward,
                tm.head,
                tm.backward,
                tm.optimizer,
                t.selected_experts(),
                st.hits,
                st.host_hits,
                st.storage_reads(),
                (st.storage_reads() * model.expert_bytes()) as f64 / 1e9,
                gib(g.memory_usage().map_or(0, |u| u.peak_live)),
                gib(brain_testutil::peak_rss_bytes())
            );
            losses.push(loss);
        }
        println!("epoch {epoch}: mean training loss {:.4}", mean(&losses));
        if epoch + 1 < EPOCHS {
            held_loss(&format!("after epoch {epoch}"));
        }
        per_epoch.push(losses);
    }
    let after = held_loss("after");
    // one more step on the first sequence with the backend's kernel timers on: device time against wall time
    if g.set_kernel_timing(true) {
        g.reset_kernel_times();
        let (io0, t0) = (model.w.bytes_requested(), Instant::now());
        let loss = t.step(&train[0], (EPOCHS * TRAIN + 1) as u32, LR).unwrap_or_else(|e| panic!("{e}"));
        let wall = t0.elapsed().as_secs_f64();
        let tm = t.times();
        println!(
            "profiled step: loss {loss:.4}, wall {wall:.2} s (forward {:.2}, head {:.2}, backward {:.2}, optimizer {:.2}), checkpoint bytes asked {:.2} GB (process storage reads so far {:.1} GB)",
            tm.forward,
            tm.head,
            tm.backward,
            tm.optimizer,
            (model.w.bytes_requested() - io0) as f64 / 1e9,
            proc_io("read_bytes") as f64 / 1e9
        );
        if let Some(times) = g.kernel_times() {
            let busy: f64 = times.iter().map(|t| t.1).sum::<f64>() / 1e3;
            println!("profiled step: device kernel time {busy:.2} s of {wall:.2} s wall ({:.0} % busy)", 100.0 * busy / wall);
        }
        print_kernel_times(&g, "profiled step", 1);
        g.set_kernel_timing(false);
    }
    println!(
        "summary: training loss {:.4} -> {:.4} (first pass -> last), held-out {before:.4} -> {after:.4}; {:.1} s/step, {:.2} tokens/s over the cached passes; host peak RSS {:.1} GiB",
        mean(&per_epoch[0]),
        mean(per_epoch.last().expect("epochs")),
        wall / ((EPOCHS - 1) * TRAIN).max(1) as f64,
        tokens as f64 / wall.max(1e-9),
        gib(brain_testutil::peak_rss_bytes())
    );
    assert!(mean(per_epoch.last().expect("epochs")) < mean(&per_epoch[0]), "the training loss did not go down");
    // a fixed two-sequence batch is overfit: the held-out loss must not blow up
    assert!(after < before * 1.1, "the held-out loss blew up ({before} -> {after})");
}
