// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for proving that a text recognizer
// actually learns before it is trained at scale, for its clients. If your team
// needs expertise in ML training verification then you can procure our
// services by sending an email to info@swedishembedded.com.

//! Every recognizer family learns: on the card named on the command line (the
//! CPU without one), each overfits a handful of synthetic lines including a
//! doubled character, keeps its best checkpoint and reads the lines back after
//! a reload. A short run's losses and kept weights are pinned per backend as well
//! (bit for bit with `--param pins=exact`).
//!
//! ```text
//! cargo test -p brain-textrec --test learn -- --device gpu0 --backend cuda
//! cargo test -p brain-textrec --test learn -- --device cpu --param pins=exact
//! cargo test -p brain-textrec --test learn -- --device software --param pins=exact
//! ```

use std::path::Path;

use brain_testutil::pinned::{assert_device_pinned, PerBackend, Pins};
use data::vision::{Dataset, Object, Sample, Split};
use textrec::model::{device, TextRec};
use textrec::train::{evaluate, run, TrainOptions};
use textrec::Arch;

/// A synthetic "font": each digit is a distinct pattern of bars in its cell,
/// plus a frame bar so "0" is not blank.
fn render(text: &str, w: u32, h: u32) -> image::RgbImage {
    let mut img = image::RgbImage::from_pixel(w, h, image::Rgb([230, 230, 230]));
    let cell = w / text.len() as u32;
    for (i, c) in text.chars().enumerate() {
        let code = c as u32 - '0' as u32;
        let x_cell = i as u32 * cell;
        for bit in 0..4u32 {
            if code & (1 << bit) != 0 {
                let x0 = x_cell + 2 + bit * (cell - 4) / 4;
                for x in x0..x0 + (cell - 4) / 4 - 1 {
                    for y in 3..h - 3 {
                        img.put_pixel(x, y, image::Rgb([20, 20, 20]));
                    }
                }
            }
        }
        for y in 3..h - 3 {
            img.put_pixel(x_cell + 1, y, image::Rgb([20, 20, 20]));
        }
    }
    img
}

/// `texts` as train lines and `val` as validation lines, one per image.
fn dataset(dir: &Path, texts: &[&str], val: &[&str]) {
    std::fs::create_dir_all(dir.join("images")).unwrap();
    let mut samples = Vec::new();
    for (i, t) in texts.iter().chain(val).enumerate() {
        let (w, h) = (24 * t.len() as u32, 24);
        let id = format!("l{i}");
        render(t, w, h).save(dir.join(format!("images/{id}.png"))).unwrap();
        samples.push(Sample {
            id: id.clone(),
            image: format!("images/{id}.png"),
            width: w,
            height: h,
            split: if i < texts.len() { Split::Train } else { Split::Val },
            group: None,
            objects: vec![Object { class: 0, bbox: [0.0, 0.0, w as f32, h as f32], quad: None, text: Some(t.to_string()) }],
            meta: Default::default(),
        });
    }
    Dataset::write(dir, "lines", &["text".into()], &samples).unwrap();
}

fn every_architecture_overfits_a_few_lines_and_keeps_its_best_checkpoint() {
    let texts = ["0112", "3456", "7890", "2244"];
    for arch in [Arch::Crnn, Arch::Mixer, Arch::Lcnet] {
        let dir = tempfile::tempdir().unwrap();
        dataset(dir.path(), &texts, &texts);
        let save = dir.path().join("rec.safetensors");
        let opts = TrainOptions { arch, height: 16, width: 64, steps: 300, batch: 4, lr: 3e-3, warmup: 20, seed: 3, workers: 2, augment: false, eval_every: 100, ..TrainOptions::default() };
        let report = run(dir.path(), None, save.to_str().unwrap(), &opts, &mut |_, _, _| true).unwrap();
        assert!(report.last_loss < report.first_loss, "{arch:?}: {report:?}");
        let (_, kept) = report.kept.clone().unwrap();
        assert_eq!(kept.accuracy, 1.0, "{arch:?} did not learn: {report:?}");
        let reloaded = TextRec::load(device(), save.to_str().unwrap(), 4, false).unwrap();
        let ds = Dataset::open(dir.path()).unwrap();
        let (sc, readings) = evaluate(&reloaded, &ds, Split::Val, 4).unwrap();
        assert_eq!(sc.accuracy, 1.0, "{arch:?} reloaded: {readings:?}");
        println!("{arch:?}: {} parameters, loss {:.3} -> {:.3}, kept at step {}", report.params, report.first_loss, report.last_loss, report.kept.as_ref().unwrap().0);
    }
}

/// What a short run produces, pinned (`brain_testutil::pinned`): the loss of every step and the weights it keeps.
/// The run crosses the warmup into the cosine decay, so a change to the learning-rate schedule, the step order or
/// the optimizer has to show what it moved.
fn a_short_run_stays_pinned() {
    let texts = ["0112", "3456", "7890", "2244"];
    let dir = tempfile::tempdir().unwrap();
    dataset(dir.path(), &texts, &texts);
    let save = dir.path().join("rec.safetensors");
    // seed: frozen - the pins below were measured at this seed
    let opts = TrainOptions { arch: Arch::Lcnet, height: 16, width: 64, steps: 8, batch: 4, lr: 3e-3, warmup: 3, seed: 3, workers: 1, augment: false, eval_every: 0, ..TrainOptions::default() };
    let mut losses = Vec::new();
    run(dir.path(), None, save.to_str().unwrap(), &opts, &mut |_, _, loss| {
        losses.push(loss);
        true
    })
    .unwrap();
    // Every kept tensor, concatenated in name order: one row is enough to show that the weights moved.
    let mut kept = checkpoint::load(save.to_str().unwrap()).tensors;
    kept.sort_by(|a, b| a.name.cmp(&b.name));
    let weights: Vec<f32> = kept.into_iter().flat_map(|t| t.data).collect();
    assert_device_pinned("textrec run", &[("losses".to_string(), losses), ("weights".to_string(), weights)], RUN, 1e-5);
}

const RUN: &PerBackend = &[("cpu", Pins {
    bits: 0xccf0db98d287d840,
    tensors: &[("losses", 5.707310225883578e1, 1.1878316879272461e1), ("weights", 1.0255717490901789e2, 1.5724728176387543e1)],
}),
("software", Pins {
    bits: 0x724bae4dd974684c,
    tensors: &[
        ("losses", 5.705972113919286e1, 1.1896413803100586e1),
        ("weights", 1.0256308368768097e2, 1.6113272126791344e1),
    ],
}),
];

brain_testutil::card_tests!(every_architecture_overfits_a_few_lines_and_keeps_its_best_checkpoint, a_short_run_stays_pinned);
