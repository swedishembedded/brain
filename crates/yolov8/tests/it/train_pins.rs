// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements behaviour-preserving restructuring of training loops for its clients. If your team
// needs expertise in sharing training machinery between models without moving what any of them learns then you can
// procure our services by sending an email to info@swedishembedded.com.

//! What a short vision-dataset run produces, pinned (`brain_testutil::pinned`): the loss of every step and the
//! weights it keeps. The run crosses the warmup into the cosine decay, so a change to the learning-rate schedule,
//! the step order or the optimizer has to show what it moved.

use std::path::Path;

use brain_testutil::pinned::{assert_device_pinned, PerBackend, Pins};
use data::vision::{Dataset, Object, Sample, Split};

/// A white box on black at sizes that are not the model's: four train and two val images.
fn dataset(dir: &Path) {
    std::fs::create_dir_all(dir.join("images")).unwrap();
    let samples: Vec<Sample> = (0..6u32)
        .map(|i| {
            let (w, h) = (96 + 8 * i, 64);
            let bbox = [10.0 + 4.0 * i as f32, 12.0, 40.0, 20.0];
            let img = image::RgbImage::from_fn(w, h, |x, y| {
                let inside = (x as f32) >= bbox[0] && (x as f32) < bbox[0] + bbox[2] && (y as f32) >= bbox[1] && (y as f32) < bbox[1] + bbox[3];
                image::Rgb(if inside { [240, 240, 240] } else { [10, 10, 10] })
            });
            let id = format!("s{i}");
            img.save(dir.join(format!("images/{id}.png"))).unwrap();
            Sample { id: id.clone(), image: format!("images/{id}.png"), width: w, height: h, split: if i < 4 { Split::Train } else { Split::Val }, group: None, objects: vec![Object { class: 0, bbox, quad: None, text: None }], meta: Default::default() }
        })
        .collect();
    Dataset::write(dir, "boxes", &["box".into()], &samples).unwrap();
}

#[brain_testutil::test]
fn a_short_vision_run_stays_pinned() {
    let dir = tempfile::tempdir().unwrap();
    dataset(dir.path());
    let save = dir.path().join("w.safetensors");
    // seed: frozen - the pins below were measured at this seed
    let opts = yolov8::train::TrainOptions { steps: 6, batch: 2, input: 64, seed: 5, workers: 1, eval_every: 0, warmup: 2, augment: false, ..Default::default() };
    let mut losses = Vec::new();
    yolov8::train::run(dir.path(), None, save.to_str().unwrap(), &opts, &mut |_, _, loss| {
        losses.push(loss);
        true
    })
    .unwrap();
    // Every kept tensor, concatenated in name order: one row is enough to show that the weights moved.
    let mut kept = checkpoint::load(save.to_str().unwrap()).tensors;
    kept.sort_by(|a, b| a.name.cmp(&b.name));
    let weights: Vec<f32> = kept.into_iter().flat_map(|t| t.data).collect();
    assert_device_pinned("yolov8 vision run", &[("losses".to_string(), losses), ("weights".to_string(), weights)], RUN, 1e-5);
}

const RUN: &PerBackend = &[
("cpu", Pins {
    bits: 0x9eb2a8e906c5e5ce,
    tensors: &[("losses", 5.627679320344407e2, 3.202226257324219e1), ("weights", 8.884530025239505e1, 7.512517079674171e1)],
}),
("software", Pins {
    bits: 0x0d5685ad0900fd16,
    tensors: &[
        ("losses", 5.62764174301581e2, 3.205235290527344e1),
        ("weights", 8.884213133448809e1, 7.51783481364489e1),
    ],
}),
];
