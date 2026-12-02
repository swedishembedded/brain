// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The scorer's spec ([`textspot::score`]).

use std::path::Path;

use data::vision::{Dataset, Object, Sample, Split};
use serde_json::{json, Value};

const A: &str = "aaaaaaaaaaaaaaaaaaaaaaaa";
const B: &str = "bbbbbbbbbbbbbbbbbbbbbbbb";
const C: &str = "cccccccccccccccccccccccc";

/// One image: its id, split, region and objects (box and text).
type Entry<'a> = (&'a str, Split, &'a str, Vec<([f32; 4], &'a str)>);

/// Two test images (eu with two objects, us with one) and one train image.
fn truth(dir: &Path) -> Dataset {
    let entries: [Entry; 3] = [
        (A, Split::Test, "eu", vec![([10.0, 10.0, 40.0, 20.0], "AB 123"), ([10.0, 40.0, 40.0, 10.0], "ZZ-9")]),
        (B, Split::Test, "us", vec![([20.0, 20.0, 50.0, 30.0], "US1")]),
        (C, Split::Train, "us", vec![([20.0, 20.0, 50.0, 30.0], "TRAIN")]),
    ];
    std::fs::create_dir_all(dir.join("images")).unwrap();
    let samples: Vec<Sample> = entries
        .into_iter()
        .map(|(id, split, region, objects)| {
            let s = Sample {
                id: id.into(),
                image: format!("images/{id}.png"),
                width: 100,
                height: 60,
                split,
                group: None,
                objects: objects.into_iter().map(|(bbox, text)| Object { class: 0, bbox, quad: None, text: Some(text.into()) }).collect(),
                meta: [("region".to_string(), region.to_string())].into(),
            };
            image::RgbImage::new(100, 60).save(s.path(dir)).unwrap();
            s
        })
        .collect();
    Dataset::write(dir, "t", &["plate".into()], &samples).unwrap();
    Dataset::open(dir).unwrap()
}

struct TempDir(tempfile::TempDir);

impl TempDir {
    fn new() -> TempDir {
        TempDir(tempfile::tempdir().unwrap())
    }
    fn path(&self) -> &Path {
        self.0.path()
    }
}

fn run(dir: &TempDir, predictions: &[Value], iou: f32) -> Result<Value, String> {
    let path = dir.path().join("pred.jsonl");
    let lines: Vec<String> = predictions.iter().map(Value::to_string).collect();
    std::fs::write(&path, lines.join("\n")).unwrap();
    let report = textspot::score::score(&truth(&dir.path().join("truth")), Split::Test, &path, iou)?;
    Ok(serde_json::to_value(report).unwrap())
}

fn perfect() -> Vec<Value> {
    vec![
        json!({"id":A,"objects":[
            {"box":[10,10,40,20],"score":0.9,"text":"AB123"},
            {"box":[10,40,40,10],"score":0.8,"text":"ZZ9"}],
            "timing_ms":{"detect":10.0,"ocr":2.0}}),
        json!({"id":B,"objects":[{"box":[20,20,50,30],"score":0.7,"text":"us1"}],
            "timing_ms":{"detect":20.0,"ocr":4.0}}),
    ]
}

#[test]
fn predictions_equal_to_the_truth_score_perfectly_after_text_normalisation() {
    let dir = TempDir::new();
    let r = run(&dir, &perfect(), 0.5).unwrap();
    let o = &r["overall"];
    assert_eq!(r["images"], 2, "only the test split is scored");
    assert_eq!(o["detection"]["truth"], 3);
    for (path, want) in [
        ("/detection/recall", 1.0),
        ("/detection/precision", 1.0),
        ("/detection/recall_legacy_iou_0_4", 1.0),
        ("/map50", 1.0),
        ("/map50_95", 1.0),
        ("/ocr/accuracy_normalised", 1.0),
        ("/end_to_end/recall", 1.0),
        ("/end_to_end/precision", 1.0),
        ("/cer/matched", 0.0),
        ("/cer/end_to_end", 0.0),
        ("/image_exact_match/rate", 1.0),
    ] {
        assert_eq!(
            o.pointer(path).and_then(Value::as_f64),
            Some(want),
            "{path}: {o}"
        );
    }
    // "AB 123" vs "AB123" differs as raw text.
    assert_eq!(o["ocr"]["correct_raw"], 0);
    assert_eq!(r["failures"], json!([]));
    assert_eq!(r["regions"]["eu"]["detection"]["truth"], 2);
    assert_eq!(r["regions"]["us"]["end_to_end"]["recall"], 1.0);
    assert_eq!(r["timing_ms"]["detect"]["max"], 20.0);
    assert_eq!(r["timing_ms"]["detect"]["mean"], 15.0);
    assert_eq!(r["timing_ms"]["detect"]["p50"], 10.0);
}

#[test]
fn no_predictions_means_zero_recall_and_every_plate_missed() {
    let dir = TempDir::new();
    let r = run(&dir, &[], 0.5).unwrap();
    let o = &r["overall"];
    assert_eq!(o["detection"]["recall"], 0.0);
    assert_eq!(o["detection"]["precision"], Value::Null);
    assert_eq!(o["map50"], 0.0);
    assert_eq!(o["end_to_end"]["recall"], 0.0);
    assert_eq!(o["cer"]["end_to_end"], 1.0);
    assert_eq!(r["failures"].as_array().unwrap().len(), 3);
    assert!(r["failures"]
        .as_array()
        .unwrap()
        .iter()
        .all(|f| f["kind"] == "missed"));
    assert_eq!(r["timing_ms"], json!({}));
}

#[test]
fn failures_are_classified_and_matching_is_greedy_one_to_one() {
    let dir = TempDir::new();
    let preds = vec![
        json!({"id":A,"objects":[
            {"box":[10,10,40,20],"score":0.9,"text":"AB124"},      // matched, one char wrong
            {"box":[11,10,40,20],"score":0.5,"text":"AB123"},       // second hit on the same plate: false positive
            {"box":[60,0,10,10],"score":0.4,"text":"QQ"}]}), // nothing there: false positive
                                                             // image B has no line: its plate is missed
    ];
    let r = run(&dir, &preds, 0.5).unwrap();
    let d = &r["overall"]["detection"];
    assert_eq!(
        (
            d["true_positives"].as_u64(),
            d["false_positives"].as_u64(),
            d["false_negatives"].as_u64()
        ),
        (Some(1), Some(2), Some(2))
    );
    let mut kinds: Vec<String> = r["failures"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["kind"].as_str().unwrap().to_string())
        .collect();
    kinds.sort();
    assert_eq!(
        kinds,
        [
            "false_positive",
            "false_positive",
            "misread",
            "missed",
            "missed"
        ]
    );
    let misread = r["failures"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["kind"] == "misread")
        .unwrap();
    assert_eq!(
        (
            misread["id"].as_str(),
            misread["truth_text"].as_str(),
            misread["predicted_text"].as_str()
        ),
        (Some(A), Some("AB 123"), Some("AB124"))
    );
    // One wrong character out of the five of the matched plate "AB123".
    assert_eq!(r["overall"]["cer"]["matched"], 0.2);
    assert_eq!(r["overall"]["ocr"]["accuracy_normalised"], 0.0);
    assert_eq!(r["overall"]["image_exact_match"]["exact"], 0);
}

#[test]
fn the_iou_threshold_decides_matches_and_the_legacy_recall_is_reported_beside_it() {
    let dir = TempDir::new();
    // A 50x30 plate shifted right by dx pixels has IoU (50-dx)/(50+dx) with the truth.
    let shifted = |dx: u32| {
        vec![json!({"id":B,"objects":[{"box":[20 + dx,20,50,30],"score":0.9,"text":"US1"}]})]
    };
    // dx = 17: IoU 0.4925, a match at the legacy 0.4 but not at 0.5.
    let r = run(&dir, &shifted(17), 0.5).unwrap();
    assert_eq!(r["overall"]["detection"]["true_positives"], 0);
    let legacy = r["overall"]["detection"]["recall_legacy_iou_0_4"]
        .as_f64()
        .unwrap();
    assert!((legacy - 1.0 / 3.0).abs() < 1e-9, "{legacy}");
    // dx = 8: IoU 0.724, a match at 0.5 and at 0.7.
    assert_eq!(
        run(&dir, &shifted(8), 0.7).unwrap()["overall"]["detection"]["true_positives"],
        1
    );
    // dx = 12: IoU 0.613, a match at 0.5 but not at 0.7.
    assert_eq!(
        run(&dir, &shifted(12), 0.5).unwrap()["overall"]["detection"]["true_positives"],
        1
    );
    assert_eq!(
        run(&dir, &shifted(12), 0.7).unwrap()["overall"]["detection"]["true_positives"],
        0
    );
}

#[test]
fn map50_uses_101_point_interpolation() {
    let dir = TempDir::new();
    // Ranked by score: true positive (0.9), false positive (0.8). Recall tops out at 1/3.
    let preds = vec![json!({"id":B,"objects":[
        {"box":[20,20,50,30],"score":0.9},
        {"box":[0,0,5,5],"score":0.8}]})];
    let r = run(&dir, &preds, 0.5).unwrap();
    // Precision 1 for recall points 0.00..=0.33 (34 of 101 points), 0 beyond.
    let map = r["overall"]["map50"].as_f64().unwrap();
    assert!((map - 34.0 / 101.0).abs() < 1e-9, "{map}");
}

#[test]
fn bad_predictions_are_errors() {
    let dir = TempDir::new();
    let unknown = run(
        &dir,
        &[json!({"id":"ffffffffffffffffffffffff","objects":[]})],
        0.5,
    );
    assert!(unknown.unwrap_err().contains("unknown id"));
    let dup = run(
        &dir,
        &[json!({"id":A,"objects":[]}), json!({"id":A,"objects":[]})],
        0.5,
    );
    assert!(dup.unwrap_err().contains("twice"));
    let bad_box = run(
        &dir,
        &[json!({"id":A,"objects":[{"box":[0,0,0,5],"score":0.5}]})],
        0.5,
    );
    assert!(bad_box.is_err());
    let extra_key = run(&dir, &[json!({"id":A,"objects":[],"bogus":1})], 0.5);
    assert!(extra_key.is_err());
}

#[test]
fn predictions_for_other_splits_are_ignored() {
    let dir = TempDir::new();
    let mut preds = perfect();
    preds.push(json!({"id":C,"objects":[]}));
    let r = run(&dir, &preds, 0.5).unwrap();
    assert_eq!(r["images"], 2);
    assert_eq!(r["overall"]["detection"]["precision"], 1.0);
}
