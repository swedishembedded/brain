// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! A text recognizer and a detector train as jobs of `brain/train`: the
//! dataset is one shard named by digest, the checkpoint leaves by manifest
//! digest, and a host path is not a param a caller may set.

use serde_json::json;

use crate::support::rig;

/// A packed vision dataset of four lines of digits with their boxes, published to the rig's store.
fn shard(rig: &crate::support::Rig) -> trainjob::Digest {
    use data::vision::{Dataset, Object, Sample, Split};
    let dir = rig.dir.join("fixtures").join("lines");
    std::fs::create_dir_all(rig.dir.join("fixtures")).unwrap();
    std::fs::create_dir_all(dir.join("images")).unwrap();
    let samples: Vec<Sample> = ["0123", "4567", "8901", "2345"]
        .iter()
        .enumerate()
        .map(|(i, text)| {
            let s = Sample { id: format!("l{i}"), image: format!("images/l{i}.png"), width: 64, height: 32, split: if i < 3 { Split::Train } else { Split::Val }, group: None, objects: vec![Object { class: 0, bbox: [4.0, 4.0, 56.0, 24.0], quad: None, text: Some(text.to_string()) }], meta: Default::default() };
            image::RgbImage::from_fn(64, 32, |x, y| image::Rgb([(x * 4 + i as u32 * 30) as u8, (y * 8) as u8, 60])).save(s.path(&dir)).unwrap();
            s
        })
        .collect();
    Dataset::write(&dir, "lines", &["plate".into()], &samples).unwrap();
    let file = rig.dir.join("fixtures").join("lines.vshard");
    data::vision::shard::pack(&Dataset::open(&dir).unwrap(), &file).unwrap();
    rig.store.publish(&file).unwrap().0
}

fn run(rig: &crate::support::Rig, action: &str, params: serde_json::Value) -> Result<capability::Outcome, String> {
    let mut inv = capability::Invocation::new();
    inv.params = params;
    rig.exec.run_blocking(trainjob::MODEL, action, inv, |_| {})
}

#[test]
fn a_recognizer_and_a_detector_train_from_a_shard_by_digest_and_leave_by_digest() {
    let rig = rig("vision-jobs", 8 << 30, true);
    let digest = shard(&rig);
    let rec = run(&rig, "recognizer_train", json!({"dataset_digest": digest.hex(), "arch": "lcnet", "height": 16, "width": 64, "charset": "0123456789", "steps": 2, "batch": 2, "eval_every": 0, "workers": 1, "seed": 3})).unwrap();
    assert_eq!(rec.outputs["status"], "completed", "{:?}", rec.outputs);
    let checkpoint = rec.outputs["checkpoint_digest"].as_str().unwrap().to_string();
    assert!(rig.store.contains(&trainjob::Digest::parse(&checkpoint).unwrap()), "the checkpoint's manifest is in the store");
    let files = rec.outputs["files"].to_string();
    assert!(files.contains("model.safetensors"), "{files}");

    let det = run(&rig, "detector_train", json!({"dataset_digest": digest.hex(), "arch": "tiny", "input": 64, "steps": 2, "batch": 2, "eval_every": 0, "workers": 1, "seed": 3})).unwrap();
    assert_eq!(det.outputs["status"], "completed", "{:?}", det.outputs);
    assert!(det.outputs["checkpoint_digest"].is_string());

    // The two checkpoints read the val split by digest; the predictions come back by digest.
    let weights = |o: &capability::Outcome| o.outputs["files"].as_array().unwrap().iter().find(|f| f["name"] == "model.safetensors").unwrap()["digest"].as_str().unwrap().to_string();
    let eval = run(&rig, "vision_eval", json!({"dataset_digest": digest.hex(), "detector_digest": weights(&det), "recognizer_digest": weights(&rec), "split": "val", "warmup": 0, "conf": 0.0})).unwrap();
    assert_eq!((eval.outputs["status"].as_str(), eval.outputs["images"].as_u64()), (Some("completed"), Some(1)), "{:?}", eval.outputs);
    let predictions = eval.outputs["files"][0]["digest"].as_str().unwrap();
    let path = rig.dir.join("fixtures").join("predictions.jsonl");
    rig.store.fetch(&trainjob::Digest::parse(predictions).unwrap(), &path, 1 << 20).unwrap();
    let line: serde_json::Value = serde_json::from_str(std::fs::read_to_string(&path).unwrap().lines().next().unwrap()).unwrap();
    assert_eq!(line["id"], "l3");
    assert!(line["objects"].is_array() && line["timing_ms"]["total"].as_f64().unwrap() > 0.0, "{line}");
    assert!(eval.outputs["timing_ms"]["total"]["p50"].is_number());

    // The recognizer alone reads the val lines; a fine-tune continues from its checkpoint by digest.
    let read = run(&rig, "recognizer_eval", json!({"dataset_digest": digest.hex(), "recognizer_digest": weights(&rec), "split": "val"})).unwrap();
    assert_eq!(read.outputs["score"]["lines"], 1, "{:?}", read.outputs);
    assert_eq!(read.outputs["files"][0]["name"], "readings.jsonl");
    let tuned = run(&rig, "recognizer_train", json!({"dataset_digest": digest.hex(), "start_digest": weights(&rec), "steps": 1, "batch": 2, "eval_every": 0, "workers": 1})).unwrap();
    assert_eq!(tuned.outputs["start_digest"], weights(&rec));
    assert_eq!(tuned.outputs["arch"], "lcnet", "a continued run keeps the checkpoint's architecture");
}

/// (That no host path is a param of either action is the specs' own unit test; the HTTP door refuses an
/// undeclared param.)
#[test]
fn the_dataset_must_be_a_digest_the_store_holds() {
    let rig = rig("vision-door", 8 << 30, true);
    let e = run(&rig, "detector_train", json!({"dataset_digest": "../../etc/passwd", "steps": 1})).unwrap_err();
    assert!(e.contains("64 lowercase hexadecimal") || e.contains("dataset_digest"), "{e}");
    let e = run(&rig, "recognizer_train", json!({"steps": 1})).unwrap_err();
    assert!(e.contains("dataset_digest"), "{e}");
    let absent = trainjob::store::digest_of(b"never published");
    let e = run(&rig, "recognizer_train", json!({"dataset_digest": absent.hex(), "steps": 1})).unwrap_err();
    assert!(e.contains(&absent.hex()), "{e}");
}

/// A readout edit by digest: the edited lines are read as labelled afterwards,
/// the preserved ones are measured, and the edited checkpoint leaves by digest
/// like a trained one.
#[test]
fn a_recognizer_edit_corrects_its_lines_and_keeps_the_preserved_readings() {
    let rig = rig("vision-edit", 8 << 30, true);
    let digest = shard(&rig);
    let rec = run(&rig, "recognizer_train", json!({"dataset_digest": digest.hex(), "arch": "lcnet", "height": 16, "width": 64, "charset": "0123456789", "steps": 1, "batch": 2, "eval_every": 0, "workers": 1, "seed": 3})).unwrap();
    let weights = rec.outputs["files"].as_array().unwrap().iter().find(|f| f["name"] == "model.safetensors").unwrap()["digest"].as_str().unwrap().to_string();
    let edited = run(&rig, "recognizer_edit", json!({"recognizer_digest": weights, "dataset_digest": digest.hex(), "edit_split": "val", "preserve_split": "train", "batch": 2})).unwrap();
    let o = &edited.outputs;
    assert_eq!(o["status"], "completed", "{o:?}");
    assert_eq!((o["edit_lines"].as_u64(), o["after"]["exact"].as_u64()), (Some(1), Some(1)), "{o:?}");
    // A one-step recognizer's readings are near-ties that any edit moves; that the readings of a trained one are
    // kept is `vision_edit`'s unit test. Here: every preserved line is measured before and after.
    assert_eq!((o["preserved_lines"].as_u64(), o["preserved_after"]["lines"].as_u64()), (Some(3), Some(3)), "{o:?}");
    assert!(o["checkpoint_digest"].is_string() && o["diagnostics"]["asking_rows"].as_u64().unwrap() > 0, "{o:?}");
    let e = run(&rig, "recognizer_edit", json!({"dataset_digest": digest.hex()})).unwrap_err();
    assert!(e.contains("recognizer_digest"), "{e}");
}

/// A dataset directory archived by a standard tar (ustar) packs into the shard
/// the vision actions read, by digest; an archive that is not a dataset is refused.
#[test]
fn a_dataset_archive_packs_into_a_shard_by_digest() {
    let rig = rig("vision-pack", 8 << 30, true);
    shard(&rig);
    let dir = rig.dir.join("fixtures");
    let tar = |out: &str, what: &str| {
        let status = std::process::Command::new("tar").args(["--format=ustar", "-cf"]).arg(dir.join(out)).arg("-C").arg(dir.join(what)).arg(".").status().unwrap();
        assert!(status.success());
        rig.store.publish(&dir.join(out)).unwrap().0
    };
    let packed = run(&rig, "vision_pack", json!({"archive_digest": tar("lines.tar", "lines").hex()})).unwrap();
    assert_eq!((packed.outputs["samples"].as_u64(), packed.outputs["splits"]["val"].as_u64()), (Some(4), Some(1)), "{:?}", packed.outputs);
    let shard = packed.outputs["files"][0]["digest"].as_str().unwrap().to_string();
    let read = run(&rig, "recognizer_eval", json!({"dataset_digest": shard, "recognizer_digest": shard})).unwrap_err();
    assert!(!read.contains("dataset_digest"), "the packed shard is a dataset the vision actions take: {read}");
    std::fs::create_dir_all(dir.join("junk")).unwrap();
    std::fs::write(dir.join("junk").join("notes.txt"), "not a dataset").unwrap();
    let e = run(&rig, "vision_pack", json!({"archive_digest": tar("junk.tar", "junk").hex()})).unwrap_err();
    assert!(e.contains("the dataset"), "{e}");
}

/// Predictions score against a split of a shard by digest: the report leaves
/// by digest with the headline numbers beside it.
#[test]
fn predictions_score_against_a_shard_by_digest() {
    let rig = rig("vision-score", 8 << 30, true);
    let digest = shard(&rig);
    let predictions = rig.dir.join("fixtures").join("pred.jsonl");
    std::fs::write(&predictions, r#"{"id":"l3","objects":[{"box":[4,4,56,24],"score":0.9,"text":"2345"}],"timing_ms":{"total":3.0}}"#).unwrap();
    let pred = rig.store.publish(&predictions).unwrap().0;
    let scored = run(&rig, "vision_score", json!({"dataset_digest": digest.hex(), "predictions_digest": pred.hex(), "split": "val"})).unwrap();
    let o = &scored.outputs;
    assert_eq!((o["images"].as_u64(), o["end_to_end_recall"].as_f64(), o["detection_recall"].as_f64()), (Some(1), Some(1.0), Some(1.0)), "{o:?}");
    assert_eq!(o["files"][0]["name"], "score.json");
    let wrong = run(&rig, "vision_score", json!({"dataset_digest": digest.hex(), "predictions_digest": pred.hex(), "split": "train"})).unwrap();
    assert_eq!(wrong.outputs["ignored_other_split"], 1, "a line of another split is counted and left out");
}

/// Shards merge by digest: each source's named splits, its train records
/// repeated as asked, into one shard by digest.
#[test]
fn shards_merge_by_digest_with_splits_and_repeats() {
    let rig = rig("vision-merge", 8 << 30, true);
    let digest = shard(&rig).hex();
    let clash = run(&rig, "vision_merge", json!({"name": "mix", "sources": format!("{digest}:train {digest}:train")})).unwrap_err();
    assert!(clash.contains("more than one source"), "the same records twice clash: {clash}");
    // Three train lines taken twice, the one val line once.
    let merged = run(&rig, "vision_merge", json!({"name": "mix", "sources": format!("{digest}:train:x2 {digest}:val")})).unwrap();
    let o = &merged.outputs;
    assert_eq!((o["samples"].as_u64(), o["splits"]["train"].as_u64(), o["splits"]["val"].as_u64()), (Some(7), Some(6), Some(1)), "{o:?}");
    assert_eq!(merged.outputs["files"][0]["name"], "dataset.vshard");
    let e = run(&rig, "vision_merge", json!({"name": "mix", "sources": "../etc:train"})).unwrap_err();
    assert!(e.contains("sources"), "{e}");
}

/// An int8 read names its calibration shard, and a server whose device has no int8 forward refuses it by name:
/// a detector never quietly reads in fp32 when int8 was asked for.
#[test]
fn an_int8_read_needs_a_calibration_shard_and_a_device_that_runs_int8() {
    let rig = rig("vision-int8", 8 << 30, true);
    let digest = shard(&rig);
    let rec = run(&rig, "recognizer_train", json!({"dataset_digest": digest.hex(), "arch": "lcnet", "height": 16, "width": 64, "charset": "0123456789", "steps": 1, "batch": 2, "eval_every": 0, "workers": 1, "seed": 3})).unwrap();
    let det = run(&rig, "detector_train", json!({"dataset_digest": digest.hex(), "arch": "tiny", "input": 64, "steps": 1, "batch": 2, "eval_every": 0, "workers": 1, "seed": 3})).unwrap();
    let weights = |o: &capability::Outcome| o.outputs["files"].as_array().unwrap().iter().find(|f| f["name"] == "model.safetensors").unwrap()["digest"].as_str().unwrap().to_string();
    let base = json!({"dataset_digest": digest.hex(), "detector_digest": weights(&det), "recognizer_digest": weights(&rec), "split": "val", "warmup": 0});
    let mut no_shard = base.clone();
    no_shard["int8"] = json!(true);
    let e = run(&rig, "vision_eval", no_shard).unwrap_err();
    assert!(e.contains("calibration_digest"), "{e}");
    let mut on_cpu = base.clone();
    on_cpu["int8"] = json!(true);
    on_cpu["calibration_digest"] = json!(digest.hex());
    let e = run(&rig, "vision_eval", on_cpu).unwrap_err();
    assert!(e.contains("int8"), "{e}");
    let fp32 = run(&rig, "vision_eval", base).unwrap();
    assert_eq!(fp32.outputs["detector_precision"], "fp32", "{:?}", fp32.outputs);
}

/// A read with further recognizers names them by digest; an ensemble of a recognizer with itself reads exactly as
/// that recognizer alone (a tie keeps the first), and a name that is not a digest is refused.
#[test]
fn a_read_takes_further_recognizers_by_digest() {
    let rig = rig("vision-ensemble", 8 << 30, true);
    let digest = shard(&rig);
    let rec = run(&rig, "recognizer_train", json!({"dataset_digest": digest.hex(), "arch": "lcnet", "height": 16, "width": 64, "charset": "0123456789", "steps": 1, "batch": 2, "eval_every": 0, "workers": 1, "seed": 3})).unwrap();
    let det = run(&rig, "detector_train", json!({"dataset_digest": digest.hex(), "arch": "tiny", "input": 64, "steps": 1, "batch": 2, "eval_every": 0, "workers": 1, "seed": 3})).unwrap();
    let weights = |o: &capability::Outcome| o.outputs["files"].as_array().unwrap().iter().find(|f| f["name"] == "model.safetensors").unwrap()["digest"].as_str().unwrap().to_string();
    let base = json!({"dataset_digest": digest.hex(), "detector_digest": weights(&det), "recognizer_digest": weights(&rec), "split": "val", "warmup": 0, "conf": 0.0});
    let predictions = |o: &capability::Outcome, name: &str| {
        let path = rig.dir.join("fixtures").join(name);
        rig.store.fetch(&trainjob::Digest::parse(o.outputs["files"][0]["digest"].as_str().unwrap()).unwrap(), &path, 1 << 20).unwrap();
        std::fs::read_to_string(&path).unwrap().lines().map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap()["objects"].as_array().unwrap().iter().map(|p| p["text"].clone()).collect::<Vec<_>>()).collect::<Vec<_>>()
    };
    let alone = run(&rig, "vision_eval", base.clone()).unwrap();
    let mut pair = base.clone();
    pair["recognizer_also"] = json!(weights(&rec));
    let both = run(&rig, "vision_eval", pair).unwrap();
    assert_eq!(predictions(&alone, "alone.jsonl"), predictions(&both, "both.jsonl"));
    let mut bad = base;
    bad["recognizer_also"] = json!("../model.safetensors");
    assert!(run(&rig, "vision_eval", bad).unwrap_err().contains("recognizer_also"));
}
