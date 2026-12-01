// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements continued pretraining of open-weight chat models
// on an organisation's own documents, for its clients. If your team needs expertise
// in teaching a model a body of text without breaking its chat behaviour, you can
// procure our services by sending an email to info@swedishembedded.com.

//! Raw-text `{"text": ...}` records through the served jobs on the toy `qwen3` base: `check_dataset` lists them as
//! their own kind (and says so in its listing, which is how a client tells the server reads them), the supervised
//! `train` job trains a LoRA adapter on them, and a text record that does not fit the row or a dataset mixing kinds is
//! refused by name.

use serde_json::{json, Value};
use trainjob::dryrun;

use crate::support::{assert_reservation_returned, data_digest, plain, rig_qwen3, run, run_action, work_is_clean, Frames, BASE};

fn documents(texts: &[&str]) -> Vec<u8> {
    texts.iter().map(|t| json!({"text": t}).to_string()).collect::<Vec<_>>().join("\n").into_bytes()
}

const DOCUMENTS: [&str; 4] = ["cab cab cab cab", "bad bad bad bad", "fed fed fed fed", "ace ace ace ace"];

#[test]
fn the_dataset_check_lists_text_as_a_kind_a_client_can_read_from_the_spec() {
    let kinds = dryrun::spec().params.into_iter().find(|p| p.name == "kind").map(|p| p.ty);
    assert!(matches!(kinds, Some(capability::ParamType::Enum(values)) if values.iter().any(|v| v == "text")), "the listing's `kind` values name text");

    let rig = rig_qwen3("text-check", 16 << 30);
    let report = run_action(&rig, dryrun::ACTION, &dryrun::spec(), json!({"base": BASE, "kind": "text", "max_block": 64, "per_record": true}), &[("dataset", documents(&DOCUMENTS))], &Frames::default()).expect("the report").outputs;
    assert_eq!((report["kind"].as_str(), report["records"].as_u64(), report["valid_records"].as_u64(), report["over_max_block"].as_u64()), (Some("text"), Some(4), Some(4), Some(0)), "{report}");
    assert_eq!(report["tokens"]["total"], report["supervised_tokens"]["total"], "every token of a text record is supervised");
    let entry: Vec<u64> = report["per_record"][0].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
    assert_eq!((entry[2], entry[3] == entry[1]), (0, true), "no prompt tokens: the whole record is trained: {entry:?}");

    let as_chat = run_action(&rig, dryrun::ACTION, &dryrun::spec(), json!({"base": BASE, "kind": "chat"}), &[("dataset", documents(&DOCUMENTS))], &Frames::default()).expect("the report").outputs;
    assert_eq!(as_chat["invalid_total"], 4, "text is not a conversation: {as_chat}");
    assert!(work_is_clean(&rig.work_root));
}

#[test]
fn a_supervised_job_trains_an_adapter_on_text_records() {
    let rig = rig_qwen3("text-train", 16 << 30);
    let train = data_digest(&rig, &documents(&DOCUMENTS));
    let data = json!({"train": {"digest": train.hex()}}).to_string();
    let frames = Frames::default();
    let params = json!({"base": BASE, "steps": 20, "rank": 4, "lr": 2e-2, "seed": 3, "max_block": 64, "data": data});
    let outcome = run(&rig, params, &[], &frames).expect("the run");
    let report = &outcome.outputs;
    assert_eq!((report["status"].as_str(), report["records"].as_u64()), (Some("completed"), Some(4)), "{report}");
    assert!(report["final_loss"].as_f64().unwrap() < report["initial_loss"].as_f64().unwrap(), "the text is learned: {report}");
    assert_eq!(frames.steps().len(), 20);
    assert!(work_is_clean(&rig.work_root));
    assert_reservation_returned(&rig);
}

#[test]
fn a_text_record_over_the_row_and_a_dataset_of_mixed_kinds_are_refused_by_name() {
    let rig = rig_qwen3("text-refused", 16 << 30);
    let long = data_digest(&rig, &documents(&[&"cab ".repeat(40)]));
    let params = |digest: &str, block: u32| json!({"base": BASE, "steps": 1, "rank": 2, "seed": 3, "max_block": block, "data": json!({"train": {"digest": digest}}).to_string()});
    let why = run(&rig, params(&long.hex(), 64), &[], &Frames::default()).unwrap_err();
    assert!(why.contains("max_block 64"), "{why}");

    let mixed = [documents(&DOCUMENTS), b"\n".to_vec(), plain()].concat();
    let mixed = data_digest(&rig, &mixed);
    let why = run(&rig, params(&mixed.hex(), 128), &[], &Frames::default()).unwrap_err();
    assert!(why.contains("not both"), "{why}");
    assert!(work_is_clean(&rig.work_root));
}

#[test]
fn a_full_train_job_takes_text_records_too() {
    let rig = rig_qwen3("text-full", 16 << 30);
    let train = data_digest(&rig, &documents(&DOCUMENTS));
    let params = json!({"base": BASE, "steps": 2, "lr": 5e-3, "seed": 3, "max_block": 64, "install_as": "texts-1", "data": json!({"train": {"digest": train.hex()}}).to_string()});
    let out: Value = run_action(&rig, trainjob::consolidate::FULL_ACTION, &trainjob::consolidate::full_spec(), params, &[], &Frames::default()).expect("the run").outputs;
    assert_eq!((out["status"].as_str(), out["installed_as"].as_str()), (Some("completed"), Some("local/texts-1")), "{out}");
    assert!(work_is_clean(&rig.work_root));
}
