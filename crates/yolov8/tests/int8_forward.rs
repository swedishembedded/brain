// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements int8 inference for object detectors on GPUs without tensor cores for its
// clients. If your team needs expertise in quantising a detector onto the packed dot product of the card it
// already owns without losing detections then you can procure our services by sending an email to
// info@swedishembedded.com.

//! The opt-in int8 forward of the detector ([`Yolo::enable_int8`]): it is refused where the device has no
//! int8 forward, it runs the int8 kernels on the layers they serve and the fp32 kernels on the rest, and its
//! logits track the fp32 forward's.
//!
//! The logits of a randomly initialised network are the demanding case: nothing in them is regular enough
//! for the quantisation error to hide in, so the bound here is on the cosine similarity of the two forwards'
//! raw class and box logits, and the measured accuracy on real detections is reported by the perf harness.

use data::rng::Lcg;
use yolov8::{Yolo, YoloConfig};

/// Cosine similarity of two logit sets.
fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
    let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (norm(a) * norm(b))
}

fn images(cfg: &YoloConfig, n: usize, seed: u64) -> Vec<Vec<f32>> {
    let len = 3 * (cfg.input * cfg.input) as usize;
    (0..n).map(|i| Lcg::new(seed + i as u64).vec_scaled(len, 0.5).into_iter().map(|v| v + 0.5).collect()).collect()
}

fn model() -> Yolo {
    let cfg = YoloConfig::yolov8n();
    Yolo::new(cfg.clone(), 1, 0, &yolov8::init_weights(&cfg, 7))
}

fn logits(m: &Yolo, chw: &[f32]) -> (Vec<f32>, Vec<f32>) {
    m.set_image(chw);
    m.set_eval(true);
    m.forward_net_pub();
    m.raw_logits()
}

fn the_int8_forward_is_refused_where_the_device_has_none() {
    let cfg = YoloConfig::tiny(3);
    let m = Yolo::new_on(gpu_core::Gpu::new_cpu(yolov8::net::PIPELINES), cfg.clone(), 1, 0, &yolov8::init_weights(&cfg, 7));
    let quant = yolov8::calib::calibrate(&m, &images(&cfg, 1, 1));
    let err = m.enable_int8(quant).unwrap_err();
    assert!(err.contains("CUDA"), "{err}");
    assert!(!m.is_int8());
}

fn the_int8_forward_tracks_the_fp32_logits_and_runs_the_int8_kernels() {
    let m = model();
    if m.gpu.kind() != "cuda" || !m.gpu.set_kernel_timing(true) {
        brain_testutil::skip_unavailable("needs a CUDA card that times its kernels");
        return;
    }
    let calibration = images(&m.cfg, 4, 100);
    let probe = &images(&m.cfg, 1, 500)[0];
    let (cls32, box32) = logits(&m, probe);
    assert!(m.enable_int8(yolov8::calib::calibrate_int8(&m, &calibration)).is_ok());
    m.gpu.reset_kernel_times();
    let (cls8, box8) = logits(&m, probe);
    let names: Vec<String> = m.gpu.kernel_times().unwrap_or_default().into_iter().map(|r| r.0).collect();
    m.gpu.set_kernel_timing(false);
    // The stem (3 input channels) and the head's final projections stay fp32; every other conv is int8.
    assert!(names.iter().any(|n| n.contains("conv2d_i8_fwd")), "no int8 conv ran: {names:?}");
    assert!(names.iter().any(|n| n.contains("conv2d_act_fwd")), "the stem left the fp32 conv: {names:?}");
    assert!(cosine(&cls8, &cls32) > 0.98, "class logits cosine {}", cosine(&cls8, &cls32));
    assert!(cosine(&box8, &box32) > 0.98, "box logits cosine {}", cosine(&box8, &box32));
    // Off again, the forward is the fp32 one to the bit.
    m.disable_int8();
    assert!(!m.is_int8());
    let (cls_back, box_back) = logits(&m, probe);
    assert_eq!((cls_back, box_back), (cls32, box32));
}

brain_testutil::card_tests!(the_int8_forward_tracks_the_fp32_logits_and_runs_the_int8_kernels; host: the_int8_forward_is_refused_where_the_device_has_none);
