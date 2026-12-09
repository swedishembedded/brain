// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! P6 end-to-end inference smoke (CPU backend).
//!
//! The decode/NMS/letterbox/box-math GOLDEN tests live in `p6_nms.rs` and do not
//! need a model. This file only smoke-tests that `Yolo::detect` runs the full
//! pipeline on a random-weight tiny model + random image and returns finite,
//! well-formed boxes (NO convergence claim). It is the slow, model-driven path,
//! so it is gated behind `MOE_SKIP_GPU_TESTS` like the rest of the suite.

use yolov8::{init_weights, Yolo, YoloConfig};

fn skip() -> bool {
    brain_testutil::gpu_tests_skipped()
}

// Deterministic LCG -> (-1,1), matching the other yolo tests.
fn randvec(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1) | 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 32) as u32 as f32 / u32::MAX as f32) * 2.0 - 1.0
        })
        .collect()
}

#[brain_testutil::test]
fn detect_runs_end_to_end_finite() {
    if skip() {
        return;
    }
    let cfg = YoloConfig::tiny(2);
    let init = init_weights(&cfg, 7);
    let model = Yolo::new(cfg.clone(), 1, cfg.input, &init);

    // Random HWC-RGB image in [0,1], non-square to exercise letterbox padding.
    let (w0, h0) = (96u32, 64u32);
    let img: Vec<f32> = randvec(0xBEEF, (w0 * h0 * 3) as usize).iter().map(|v| (v + 1.0) * 0.5).collect();

    // Low conf threshold so we get some boxes from random weights.
    let dets = model.detect(&img, w0, h0, 0.0, 0.5);
    for d in &dets {
        assert!(d.iter().all(|v| v.is_finite()), "non-finite detection {d:?}");
        // boxes in original-image coords: clamped within the frame, x1<=x2 etc.
        assert!(d[0] >= 0.0 && d[0] <= w0 as f32 + 1.0);
        assert!(d[1] >= 0.0 && d[1] <= h0 as f32 + 1.0);
        assert!(d[2] >= 0.0 && d[2] <= w0 as f32 + 1.0);
        assert!(d[3] >= 0.0 && d[3] <= h0 as f32 + 1.0);
        assert!((d[5] as u32) < cfg.nc, "class id in range");
        assert!(d[4] >= 0.0 && d[4] <= 1.0, "confidence in [0,1]");
    }
    eprintln!("detect smoke produced {} boxes", dets.len());
}

#[brain_testutil::test]
fn set_eval_toggle_is_reversible_and_changes_nothing_structural() {
    if skip() {
        return;
    }
    let cfg = YoloConfig::tiny(2);
    let init = init_weights(&cfg, 3);
    let model = Yolo::new(cfg, 1, 128, &init);
    assert!(!model.is_eval(), "model defaults to train-mode BN");
    model.set_eval(true);
    assert!(model.is_eval());
    model.set_eval(false);
    assert!(!model.is_eval(), "toggle is reversible");
}

/// The device letterbox into the network's input equals the host letterbox plus
/// upload bit for bit, so the raw logits of the two paths are identical. Odd
/// pads in both orientations (96x65 and 65x96 onto the 128 square), batch of 2
/// so the second image checks the slot offset.
#[brain_testutil::test]
fn device_letterbox_input_equals_host_letterbox_input_bitwise() {
    let cfg = YoloConfig::tiny(2);
    let size = cfg.input;
    let init = init_weights(&cfg, 5);
    let host = Yolo::new(cfg.clone(), 2, size, &init);
    let device = Yolo::new(cfg.clone(), 2, size, &init);
    let unit = |seed: u64, n: u32| -> Vec<f32> { randvec(seed, n as usize).iter().map(|v| (v + 1.0) * 0.5).collect() };
    let sizes = [(96u32, 65u32), (65, 96)];
    let imgs: Vec<Vec<f32>> = sizes.iter().enumerate().map(|(i, &(w, h))| unit(0xA0 + i as u64, w * h * 3)).collect();

    let chw_len = (3 * size * size) as usize;
    let mut input = vec![0f32; 2 * chw_len];
    for (i, &(w, h)) in sizes.iter().enumerate() {
        let (chw, lb) = yolov8::boxmath::letterbox_rgb(&imgs[i], w, h, size, 114.0 / 255.0);
        input[i * chw_len..(i + 1) * chw_len].copy_from_slice(&chw);
        assert_eq!(device.set_image_letterboxed(i as u32, &imgs[i], w, h), lb, "image {i}: transform");
    }
    host.set_image(&input);
    for m in [&host, &device] {
        m.set_eval(true);
        m.forward_net_pub();
    }
    assert_eq!(host.raw_logits(), device.raw_logits(), "device-letterboxed input must reproduce the host path's logits");
}

/// A model that starts in train-mode BN (the loaded default) must not re-collapse its BatchNorm
/// statistics on every `detect`: the call flips to eval mode and back, and that round trip changes
/// no statistic, so only the first call may read the normalisation parameters back.
#[brain_testutil::test]
fn repeated_detect_reads_back_only_its_logits() {
    if skip() {
        return;
    }
    let cfg = YoloConfig::tiny(2);
    let init = init_weights(&cfg, 7);
    let model = Yolo::new(cfg.clone(), 1, cfg.input, &init);
    let (w0, h0) = (96u32, 64u32);
    let img: Vec<f32> = randvec(0xBEEF, (w0 * h0 * 3) as usize).iter().map(|v| (v + 1.0) * 0.5).collect();
    let Some(before) = model.gpu.stats() else {
        brain_testutil::skip_unavailable("the backend does not count readbacks");
        return;
    };
    let first = model.detect(&img, w0, h0, 0.0, 0.5);
    let after_first = model.gpu.stats().unwrap();
    let second = model.detect(&img, w0, h0, 0.0, 0.5);
    let after_second = model.gpu.stats().unwrap();
    assert_eq!(first, second, "a repeated detect is the same detect");
    let (cold, warm) = (after_first.readbacks - before.readbacks, after_second.readbacks - after_first.readbacks);
    assert!(warm <= 3, "a warm detect reads back the class logits, the box logits and the decoded distances, not {warm} buffers (the first call read {cold})");
}

/// The device buffers a frame is staged through are kept between frames and rebuilt when the frame's geometry
/// changes: a stream mixing sizes detects each frame exactly as a model that has seen nothing else does.
#[brain_testutil::test]
fn detect_is_independent_of_the_frames_before_it() {
    if skip() {
        return;
    }
    let cfg = YoloConfig::tiny(2);
    let init = init_weights(&cfg, 11);
    let frame = |seed: u64, w0: u32, h0: u32| -> Vec<f32> { randvec(seed, (w0 * h0 * 3) as usize).iter().map(|v| (v + 1.0) * 0.5).collect() };
    let frames = [(96u32, 64u32, frame(1, 96, 64)), (65, 96, frame(2, 65, 96)), (96, 64, frame(1, 96, 64)), (200, 150, frame(3, 200, 150))];
    let streamed = Yolo::new(cfg.clone(), 1, cfg.input, &init);
    for (w0, h0, img) in &frames {
        let alone = Yolo::new(cfg.clone(), 1, cfg.input, &init);
        assert_eq!(streamed.detect(img, *w0, *h0, 0.0, 0.5), alone.detect(img, *w0, *h0, 0.0, 0.5), "{w0}x{h0}");
    }
}

/// A photograph detected from its 8-bit bytes gives exactly the detections of its `byte / 255` floats: the
/// bytes are uploaded and widened on the device, the network sees the same input.
#[brain_testutil::test]
fn an_rgb8_photograph_detects_like_its_float_pixels() {
    if skip() {
        return;
    }
    let cfg = YoloConfig::tiny(2);
    let init = init_weights(&cfg, 7);
    let model = Yolo::new(cfg.clone(), 1, cfg.input, &init);
    let (w0, h0) = (97u32, 61u32);
    let bytes: Vec<u8> = randvec(0xB17E, (w0 * h0 * 3) as usize).iter().map(|v| ((v + 1.0) * 127.5) as u8).collect();
    let floats: Vec<f32> = bytes.iter().map(|&b| f32::from(b) / 255.0).collect();
    let from_floats = model.detect(&floats, w0, h0, 0.0, 0.5);
    let from_bytes = model.detect_pixels(yolov8::Pixels::Rgb8(&bytes), w0, h0, 0.0, 0.5);
    assert!(!from_floats.is_empty());
    assert_eq!(from_bytes, from_floats);
}
