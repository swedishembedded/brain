// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for measuring and shortening the
// time an object detector takes to train and to answer a frame for its
// clients. If your team needs expertise in detector latency and training
// throughput on GPUs then you can procure our services by sending an email to
// info@swedishembedded.com.

//! Where the detector's time goes on the card named on the command line: a
//! synchronised training step by stage with its per-kernel device times, and
//! the batch-1 detection of one image by stage.
//!
//! ```text
//! cargo test --profile fast -p brain-yolov8 --test perf -- --ignored --nocapture --device gpu1 --backend cuda \
//!     -- --weights det.safetensors --image frame.jpg --nc 80
//! ```
//!
//! The detection test needs the checkpoint and the image after `--`; the
//! training step takes the class count `--nc` (80, the CLI's default).

use std::time::Instant;

use data::rng::Lcg;
use yolov8::model::{GtBox, LossMode};
use yolov8::{Yolo, YoloConfig};

const BATCH: u32 = 16;
const TRAIN_STEPS: usize = 12;
const DETECTS: usize = 200;

fn stats(mut ms: Vec<f64>) -> (f64, f64, f64) {
    ms.sort_by(f64::total_cmp);
    let mean = ms.iter().sum::<f64>() / ms.len() as f64;
    (mean, ms[ms.len() / 2], ms[(ms.len() * 95 / 100).min(ms.len() - 1)])
}

fn flag(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn training_step() {
    let nc = flag("--nc").map_or(80, |v| v.parse().expect("--nc is a class count"));
    let cfg = YoloConfig { nc, ..YoloConfig::yolov8n() };
    let init = yolov8::init_weights(&cfg, 7);
    let m = Yolo::new(cfg.clone(), BATCH, 0, &init);
    m.set_mode(LossMode::Detection);
    m.set_eval(false);
    m.set_update_running(true);
    let side = cfg.input as usize;
    let img: Vec<f32> = Lcg::new(3).vec_scaled(BATCH as usize * 3 * side * side, 0.5).into_iter().map(|v| v + 0.5).collect();
    // One plate-sized box per image.
    let gts: Vec<GtBox> = (0..BATCH).map(|j| GtBox { img: j, cls: 0, cx: 0.5, cy: 0.55, w: 0.2, h: 0.07 }).collect();
    let step = |t: u32, stage: &mut [f64; 5]| {
        let s = Instant::now();
        m.set_image(&img);
        m.set_targets(&gts);
        m.zero_grads();
        m.poll_wait();
        stage[0] += ms(s);
        let s = Instant::now();
        let loss = m.forward();
        stage[1] += ms(s);
        let s = Instant::now();
        m.backward();
        m.poll_wait();
        stage[2] += ms(s);
        let s = Instant::now();
        m.adamw_step(t, 1e-3, 1e-4, Default::default(), Some(10.0), 1.0);
        m.poll_wait();
        stage[3] += ms(s);
        assert!(loss.is_finite());
    };
    let mut sink = [0.0; 5];
    for t in 0..3 {
        step(t + 1, &mut sink);
    }
    let mut stage = [0.0; 5];
    let total = Instant::now();
    for t in 0..TRAIN_STEPS {
        step(t as u32 + 4, &mut stage);
    }
    let wall = ms(total) / TRAIN_STEPS as f64;
    let per = |i: usize| stage[i] / TRAIN_STEPS as f64;
    println!(
        "yolov8n train step, batch {BATCH}, {side}x{side}, nc {nc}: {wall:.1} ms ({:.2} steps/s)  upload {:.1}  forward+loss {:.1}  backward {:.1}  adamw {:.1}",
        1e3 / wall,
        per(0),
        per(1),
        per(2),
        per(3)
    );
    if m.gpu.set_kernel_timing(true) {
        m.gpu.reset_kernel_times();
        for t in 0..3 {
            step(t + 100, &mut sink);
        }
        let mut rows = m.gpu.kernel_times().unwrap_or_default();
        rows.sort_by(|a, b| b.1.total_cmp(&a.1));
        let total: f64 = rows.iter().map(|r| r.1).sum();
        println!("  device time per step {:.1} ms; top kernels (ms per step, share, calls per step):", total / 3.0);
        for (name, t, calls) in rows.iter().take(12) {
            println!("    {name:<32} {:8.2}  {:5.1}%  {:.1}", t / 3.0, 100.0 * t / total, *calls as f64 / 3.0);
        }
        m.gpu.set_kernel_timing(false);
    }
    // The host stages of the loss, printed by the model itself under `--kernel-profile`.
    println!("  loss stages of one step (ms), from the model's own stage timers:");
    gpu_core::profile::set_profile(true);
    step(200, &mut sink);
    gpu_core::profile::set_profile(false);
}

fn batch_one_detection() {
    let (Some(weights), Some(image)) = (flag("--weights"), flag("--image")) else {
        brain_testutil::skip_unavailable("pass --weights <checkpoint> --image <file> after `--`");
        return;
    };
    let m = Yolo::try_load_at(&weights, 1, 0).unwrap();
    let rgb = image::open(&image).unwrap().to_rgb8();
    let (w, h) = (rgb.width(), rgb.height());
    let hwc: Vec<f32> = rgb.as_raw().iter().map(|&v| v as f32 / 255.0).collect();
    let run = || m.detect(&hwc, w, h, 0.25, 0.45);
    let found = run().len();
    for _ in 0..20 {
        run();
    }
    let times: Vec<f64> = (0..DETECTS)
        .map(|_| {
            let t = Instant::now();
            run();
            ms(t)
        })
        .collect();
    let (mean, p50, p95) = stats(times);
    println!("yolov8 detect, batch 1, {w}x{h} -> {}: {found} boxes, upload + letterbox + forward + decode + NMS: mean {mean:.3} ms  p50 {p50:.3}  p95 {p95:.3}", m.cfg.input);

    // The same call in its stages, each closed by a device wait.
    let mut stage = [0.0f64; 4];
    for _ in 0..50 {
        let t = Instant::now();
        let lb = m.set_image_letterboxed(0, &hwc, w, h);
        m.poll_wait();
        stage[0] += ms(t);
        let t = Instant::now();
        m.set_eval(true);
        m.forward_net_pub();
        m.poll_wait();
        stage[1] += ms(t);
        let t = Instant::now();
        let (cls, boxl) = m.raw_logits();
        stage[2] += ms(t);
        let t = Instant::now();
        let a = m.num_anchors() as usize;
        let dist = yolov8::infer::dfl_decode_dist(&m.gpu, &boxl, a, m.cfg.reg_max as usize);
        let anchors = m.anchor_geometry();
        yolov8::infer::decode_detections(&cls, &dist, &anchors, 1, a, m.cfg.nc as usize, &[lb], &[(w, h)], 0.25, 0.45, 300);
        stage[3] += ms(t);
    }
    println!("  stages (ms): upload+letterbox {:.3}  forward {:.3}  logits readback {:.3}  dfl+decode+nms {:.3}", stage[0] / 50.0, stage[1] / 50.0, stage[2] / 50.0, stage[3] / 50.0);
    if m.gpu.set_kernel_timing(true) {
        m.gpu.reset_kernel_times();
        for _ in 0..10 {
            run();
        }
        let mut rows = m.gpu.kernel_times().unwrap_or_default();
        rows.sort_by(|a, b| b.1.total_cmp(&a.1));
        let total: f64 = rows.iter().map(|r| r.1).sum();
        println!("  device time per detect {:.3} ms; kernels (ms per detect, calls per detect):", total / 10.0);
        for (name, t, calls) in rows.iter().take(14) {
            println!("    {name:<32} {:8.4}  {:.1}", t / 10.0, *calls as f64 / 10.0);
        }
        m.gpu.set_kernel_timing(false);
    }
}

brain_testutil::card_tests!(; ignored: training_step, batch_one_detection);
