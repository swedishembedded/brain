// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The reading pipeline loads a detector and a recognizer onto one device and
//! reads an image end to end: every detection becomes one reading with its
//! box, scores and text, under a grammar when one is given, and every stage
//! is timed. On the card named on the command line (the CPU without one):
//!
//! ```text
//! cargo test -p brain-textspot --test reader -- --device gpu0 --backend cuda
//! ```

use textrec::grammar::Grammar;
use textspot::reader::{ReadOptions, Reader};

fn a_detector_and_a_recognizer_read_an_image_together() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("boxes");
    data::gen_detect::write_dataset(&data, data::gen_detect::Preset::MultiObject, 4, 64, 64, 1, 7).unwrap();
    let det = dir.path().join("det.safetensors");
    let opts = yolov8::train::TrainOptions { steps: 1, batch: 2, seed: 3, ..Default::default() };
    yolov8::train::run(&data, None, det.to_str().unwrap(), &opts, &mut |_, _, _| true).unwrap();
    let rec = dir.path().join("rec.safetensors");
    let cfg = textrec::TextRecConfig::new(textrec::Arch::Lcnet, 16, 64, "0123456789ABC").unwrap();
    textrec::TextRec::new(textrec::model::device(), cfg, 1, None, 5, false).unwrap().save(rec.to_str().unwrap()).unwrap();

    let reader = Reader::load(det.to_str().unwrap(), rec.to_str().unwrap()).unwrap();
    let img = image::RgbImage::from_fn(96, 64, |x, y| image::Rgb([(x * 2) as u8, (y * 3) as u8, 90]));
    let free = ReadOptions { conf: 0.0, iou: 0.45, beam: 1, pad: 0.1, grammar: None };
    let (plates, timing) = reader.read(&img, &free).unwrap();
    assert!(!plates.is_empty(), "a zero threshold keeps detections");
    assert!(plates.iter().all(|p| p.bbox[2] > 0.0 && p.bbox[3] > 0.0 && p.grammatical));
    assert!(timing.total >= timing.detect && timing.detect > 0.0, "{timing:?}");
    let ruled = ReadOptions { grammar: Some(Grammar::parse("NN").unwrap()), beam: 4, ..free };
    let (plates, _) = reader.read(&img, &ruled).unwrap();
    for p in plates.iter().filter(|p| p.grammatical) {
        assert!(p.text.len() == 2 && p.text.chars().all(|c| c.is_ascii_digit()), "{p:?}");
    }
}

brain_testutil::card_tests!(a_detector_and_a_recognizer_read_an_image_together);
