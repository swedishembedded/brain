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
//! a reload.
//!
//! ```text
//! cargo test -p brain-textrec --test learn -- --device gpu0 --backend cuda
//! ```

use std::path::Path;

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

brain_testutil::card_tests!(every_architecture_overfits_a_few_lines_and_keeps_its_best_checkpoint);
