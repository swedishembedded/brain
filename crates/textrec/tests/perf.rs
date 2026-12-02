// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for measuring and shortening the
// time a text recognizer takes to train and to read a plate for its clients.
// If your team needs expertise in OCR latency and training throughput on
// GPUs then you can procure our services by sending an email to
// info@swedishembedded.com.

//! Where a recognizer's time goes on the card named on the command line: the
//! synchronised training step with its per-kernel device times, and the
//! batch-1 read (upload, forward, readback, CTC decode) that a deployed
//! reader pays per plate.
//!
//! ```text
//! cargo test --profile fast -p brain-textrec --test perf -- --ignored --nocapture --device gpu1 --backend cuda
//! ```

use std::time::Instant;

use data::rng::Lcg;
use textrec::model::{device, TextRec};
use textrec::{Arch, TextRecConfig};

const CHARSET: &str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const BATCH: u32 = 128;
const TRAIN_STEPS: usize = 30;
const READS: usize = 300;

fn stats(mut ms: Vec<f64>) -> (f64, f64, f64) {
    ms.sort_by(f64::total_cmp);
    let mean = ms.iter().sum::<f64>() / ms.len() as f64;
    (mean, ms[ms.len() / 2], ms[(ms.len() * 95 / 100).min(ms.len() - 1)])
}

/// Sequences of 7 classes, the length of a plate.
fn labels(n: usize) -> Vec<Vec<u32>> {
    (0..n).map(|i| (0..7).map(|j| 1 + ((i * 7 + j * 5) % 36) as u32).collect()).collect()
}

fn train_step_profile(arch: Arch) {
    let cfg = TextRecConfig::new(arch, 48, 192, CHARSET).unwrap();
    let m = TextRec::new(device(), cfg.clone(), BATCH, None, 7, true).unwrap();
    let ctx = m.ctx();
    let img = Lcg::new(3).vec_scaled((BATCH * 3 * cfg.height * cfg.width) as usize, 0.5).into_iter().map(|v| v + 0.5).collect::<Vec<_>>();
    let lab = labels(BATCH as usize);
    let step = |i: usize| {
        m.set_images(&img).unwrap();
        m.train_step(&ctx, &lab, i as u32 + 1, 1e-3, 1e-4).unwrap();
    };
    for i in 0..3 {
        step(i);
    }
    let times: Vec<f64> = (0..TRAIN_STEPS)
        .map(|i| {
            let t = Instant::now();
            step(i + 3);
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    let (mean, p50, p95) = stats(times);
    println!("{arch:?} train step, batch {BATCH}, 48x192: mean {mean:.2} ms  p50 {p50:.2}  p95 {p95:.2}  ({:.1} steps/s)", 1e3 / mean);
    if m.gpu.set_kernel_timing(true) {
        m.gpu.reset_kernel_times();
        for i in 0..5 {
            step(i + 100);
        }
        let mut rows = m.gpu.kernel_times().unwrap_or_default();
        rows.sort_by(|a, b| b.1.total_cmp(&a.1));
        let total: f64 = rows.iter().map(|r| r.1).sum();
        println!("  device time per step {:.2} ms; top kernels (ms per step, share, calls per step):", total / 5.0);
        for (name, ms, calls) in rows.iter().take(10) {
            println!("    {name:<28} {:8.3}  {:5.1}%  {:.1}", ms / 5.0, 100.0 * ms / total, *calls as f64 / 5.0);
        }
        m.gpu.set_kernel_timing(false);
    }
}

fn read_latency(arch: Arch) {
    let cfg = TextRecConfig::new(arch, 48, 192, CHARSET).unwrap();
    let m = TextRec::new(device(), cfg.clone(), 1, None, 7, false).unwrap();
    let ctx = m.ctx();
    let img = Lcg::new(5).vec_scaled((3 * cfg.height * cfg.width) as usize, 0.5).into_iter().map(|v| v + 0.5).collect::<Vec<_>>();
    let read = || {
        m.set_images(&img).unwrap();
        m.decode(&m.logits(&ctx), 1)
    };
    for _ in 0..20 {
        read();
    }
    let times: Vec<f64> = (0..READS)
        .map(|_| {
            let t = Instant::now();
            read();
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    let (mean, p50, p95) = stats(times);
    println!("{arch:?} read, batch 1, 48x192, upload + forward + readback + greedy CTC: mean {mean:.3} ms  p50 {p50:.3}  p95 {p95:.3}");
    // Stages, each closed by a device wait so the next one starts on an idle card.
    let mut stage = [0.0f64; 4];
    for _ in 0..100 {
        let t = Instant::now();
        m.set_images(&img).unwrap();
        m.gpu.poll_wait();
        stage[0] += t.elapsed().as_secs_f64();
        let t = Instant::now();
        m.forward(&ctx);
        m.gpu.poll_wait();
        stage[1] += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let logits = m.read_logits();
        stage[2] += t.elapsed().as_secs_f64();
        let t = Instant::now();
        m.decode(&logits, 1);
        stage[3] += t.elapsed().as_secs_f64();
    }
    println!("  stages (ms): upload {:.3}  forward {:.3}  readback {:.3}  decode {:.3}", stage[0] * 10.0, stage[1] * 10.0, stage[2] * 10.0, stage[3] * 10.0);
    if m.gpu.set_kernel_timing(true) {
        m.gpu.reset_kernel_times();
        for _ in 0..20 {
            read();
        }
        let mut rows = m.gpu.kernel_times().unwrap_or_default();
        rows.sort_by(|a, b| b.1.total_cmp(&a.1));
        let total: f64 = rows.iter().map(|r| r.1).sum();
        println!("  device time per read {:.3} ms; kernels (ms per read, calls per read):", total / 20.0);
        for (name, ms, calls) in rows.iter().take(12) {
            println!("    {name:<28} {:8.4}  {:.1}", ms / 20.0, *calls as f64 / 20.0);
        }
        m.gpu.set_kernel_timing(false);
    }
}

fn crnn_training_step() {
    train_step_profile(Arch::Crnn);
}

fn mixer_training_step() {
    train_step_profile(Arch::Mixer);
}

fn lcnet_training_step() {
    train_step_profile(Arch::Lcnet);
}

fn batch_one_reads() {
    for arch in [Arch::Crnn, Arch::Mixer, Arch::Lcnet] {
        read_latency(arch);
    }
}

brain_testutil::card_tests!(; ignored: crnn_training_step, mixer_training_step, lcnet_training_step, batch_one_reads);
