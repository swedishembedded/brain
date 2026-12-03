// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements int8 inference for object detectors on GPUs without tensor cores for its
// clients. If your team needs expertise in measuring what quantising a detector costs in detections then you
// can procure our services by sending an email to info@swedishembedded.com.

//! What the int8 forward costs a detector in detections: the fp32 and the int8 forward run over the same
//! labelled images, each judged against the truth boxes, and against each other.
//!
//! ```text
//! cargo test --release -p brain-yolov8 --test int8_accuracy -- --ignored --nocapture --device gpu0 --backend cuda \
//!     -- --weights det.safetensors --dataset bench/ --calibration images/ [--calib-n 256] [--conf 0.25] [--iou 0.45]
//! ```
//!
//! `--dataset` is a `vision.dataset/v1` directory (`samples.jsonl` with `[x, y, w, h]` pixel boxes). The scales
//! are calibrated over the first `--calib-n` images of `--calibration` (in name order) only - a directory
//! disjoint from the dataset, so the judged images never inform a scale. Nothing here tunes anything: it reports.
//!
//! To compare calibration or layer choices without looking at the benchmark, judge a held-out part of the
//! calibration source itself: `--dataset` its own `vision.dataset/v1` directory, `--exclude-calibrated` to drop the
//! images the scales came from, `--limit N` to cap the judged images. `--keep-fp32 a,b` leaves the layers whose
//! names contain `a` or `b` on fp32 and `--list-layers` prints the int8 layers' names; `--percentile p` calibrates to each tensor's p-th magnitude
//! percentile instead of `calib::INT8_CALIBRATION_PERCENTILE`.

use std::path::Path;

use yolov8::boxmath::iou;
use yolov8::Yolo;

fn flag(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

struct Sample {
    image: std::path::PathBuf,
    truth: Vec<[f32; 4]>,
}

/// The dataset's samples with their boxes as `[x1, y1, x2, y2]`.
fn samples(dir: &Path) -> Vec<Sample> {
    let text = std::fs::read_to_string(dir.join("samples.jsonl")).expect("samples.jsonl");
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v: serde_json::Value = serde_json::from_str(l).expect("a samples.jsonl row");
            let truth = v["objects"]
                .as_array()
                .expect("objects")
                .iter()
                .map(|o| {
                    let b: Vec<f32> = o["box"].as_array().expect("box").iter().map(|n| n.as_f64().expect("number") as f32).collect();
                    [b[0], b[1], b[0] + b[2], b[1] + b[3]]
                })
                .collect();
            Sample { image: dir.join(v["image"].as_str().expect("image")), truth }
        })
        .collect()
}

/// Detections `[x1, y1, x2, y2, conf, class]` of `m` over `image`.
fn detect(m: &Yolo, image: &Path, conf: f32, nms_iou: f32) -> Vec<[f32; 6]> {
    let rgb = image::open(image).expect("image").to_rgb8();
    let hwc: Vec<f32> = rgb.as_raw().iter().map(|&v| f32::from(v) / 255.0).collect();
    m.detect(&hwc, rgb.width(), rgb.height(), conf, nms_iou)
}

#[derive(Default)]
struct Score {
    truths: usize,
    recovered: usize,
    detections: usize,
    false_positives: usize,
}

impl Score {
    fn add(&mut self, truth: &[[f32; 4]], dets: &[[f32; 6]]) {
        self.truths += truth.len();
        self.detections += dets.len();
        self.recovered += truth.iter().filter(|t| dets.iter().any(|d| iou([d[0], d[1], d[2], d[3]], **t) >= 0.5)).count();
        self.false_positives += dets.iter().filter(|d| !truth.iter().any(|t| iou([d[0], d[1], d[2], d[3]], *t) >= 0.5)).count();
    }
    fn line(&self, name: &str) -> String {
        format!(
            "{name:<5} recall@0.5 {}/{} = {:.4}   detections {}   unmatched {}",
            self.recovered,
            self.truths,
            self.recovered as f64 / self.truths.max(1) as f64,
            self.detections,
            self.false_positives
        )
    }
}

fn int8_against_fp32() {
    let (Some(weights), Some(dataset), Some(calibration)) = (flag("--weights"), flag("--dataset"), flag("--calibration")) else {
        brain_testutil::skip_unavailable("pass --weights, --dataset and --calibration after `--`");
        return;
    };
    let conf = flag("--conf").map_or(0.25, |v| v.parse().expect("--conf is a score"));
    let nms_iou = flag("--iou").map_or(0.45, |v| v.parse().expect("--iou is an overlap"));
    let calib_n = flag("--calib-n").map_or(256, |v| v.parse().expect("--calib-n is an image count"));
    let m = Yolo::try_load_at(&weights, 1, 0).unwrap();
    let mut set = samples(Path::new(&dataset));
    if flag("--exclude-calibrated").is_some() {
        let mut files: Vec<_> = std::fs::read_dir(&calibration).unwrap().filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_file()).collect();
        files.sort();
        files.truncate(calib_n);
        set.retain(|s| !files.iter().any(|f| f.file_name() == s.image.file_name()));
    }
    if let Some(limit) = flag("--limit") {
        set.truncate(limit.parse().expect("--limit is an image count"));
    }
    let fp32: Vec<Vec<[f32; 6]>> = set.iter().map(|s| detect(&m, &s.image, conf, nms_iou)).collect();
    let inputs = yolov8::calib::load_calib_images(&calibration, m.cfg.input, calib_n).expect("calibration images");
    println!("int8 scales calibrated over {} images of {calibration}; judging {} images of {dataset}", inputs.len(), set.len());
    let mut quant = match flag("--percentile") {
        Some(p) => yolov8::calib::calibrate_with(&m, &inputs, vision::RangeCollector::clipped(p.parse().expect("--percentile is a fraction"))),
        None => yolov8::calib::calibrate_int8(&m, &inputs),
    };
    if let Some(keep) = flag("--keep-fp32") {
        // Layers whose name contains one of the comma-separated parts stay fp32: which layers carry the loss.
        let parts: Vec<&str> = keep.split(',').collect();
        quant.act_scales.retain(|name, _| !parts.iter().any(|p| name.contains(p)));
    }
    if flag("--list-layers").is_some() {
        let mut names: Vec<_> = quant.act_scales.iter().collect();
        names.sort_by(|a, b| a.0.cmp(b.0));
        println!("int8 layers: {names:?}");
    }
    m.enable_int8(quant).expect("int8 forward");
    let int8: Vec<Vec<[f32; 6]>> = set.iter().map(|s| detect(&m, &s.image, conf, nms_iou)).collect();

    let (mut s32, mut s8) = (Score::default(), Score::default());
    let (mut paired, mut iou_sum, mut iou_min, mut conf_shift, mut same_count) = (0usize, 0.0f64, 1.0f32, 0.0f64, 0usize);
    for ((s, a), b) in set.iter().zip(&fp32).zip(&int8) {
        s32.add(&s.truth, a);
        s8.add(&s.truth, b);
        same_count += usize::from(a.len() == b.len());
        // Each fp32 detection against the int8 detection that overlaps it most.
        for d in a {
            if let Some((o, v)) = b.iter().map(|e| (e, iou([d[0], d[1], d[2], d[3]], [e[0], e[1], e[2], e[3]]))).max_by(|x, y| x.1.total_cmp(&y.1)) {
                paired += 1;
                iou_sum += f64::from(v);
                iou_min = iou_min.min(v);
                conf_shift += f64::from((o[4] - d[4]).abs());
            }
        }
    }
    println!("{}", s32.line("fp32"));
    println!("{}", s8.line("int8"));
    println!(
        "int8 vs fp32: {same_count}/{} images with the same detection count; {paired} of {} fp32 detections have an int8 counterpart, mean IoU {:.4}, min IoU {:.4}, mean |confidence shift| {:.4}",
        set.len(),
        s32.detections,
        iou_sum / paired.max(1) as f64,
        iou_min,
        conf_shift / paired.max(1) as f64
    );
}

brain_testutil::card_tests!(; ignored: int8_against_fp32);
