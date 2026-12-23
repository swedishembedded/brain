// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for measuring what each training document is worth to a model for its
// clients. If your team needs expertise in data valuation and data selection for pretraining then you can procure
// our services by sending an email to info@swedishembedded.com.

//! `document_utility` through the executor (PT-B15): every candidate document's loss and gradient utility against a
//! target corpus, with the measurement's cost, from a model `init_model` created; nothing is installed or changed.
//! What the measurement has no use for (a path, an unknown param, a missing target, an unbounded setting, a base the
//! store does not hold) is refused by name before any work, and a candidate corpus past the report's bound is refused
//! before the base is loaded.

use serde_json::{json, Value};
use trainjob::utility::{spec, ACTION, MAX_DOCUMENTS};

use crate::create::{corpus, tokenizer, TEMPLATE};
use crate::support::{assert_reservation_returned, data_digest, rig_qwen3, run_action, work_is_clean, Frames, Rig};

/// A tiny qwen3 created by `init_model` and installed as `local/<name>`.
fn created_qwen3(rig: &Rig, name: &str) {
    let digest = data_digest(rig, &corpus(400)).hex();
    let config = json!({"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16, "intermediate_size": 64, "max_position_embeddings": 512, "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "tie_word_embeddings": false});
    let params = json!({"arch": "qwen3", "config": config.to_string(), "tokenizer": tokenizer().to_string(), "chat_template": TEMPLATE, "corpus_digest": digest, "seed": 7, "install_as": name});
    run_action(rig, trainjob::create::ACTION, &trainjob::create::spec(), params, &[], &Frames::default()).expect("the model is created");
}

#[test]
fn document_utility_refuses_what_it_has_no_use_for_before_any_work() {
    let rig = rig_qwen3("utility-door", 16 << 30);
    let frames = Frames::default();
    let docs = data_digest(&rig, &corpus(5)).hex();
    let ask = |patch: Value, blobs: &[(&str, Vec<u8>)]| {
        let mut p = json!({"base": crate::support::BASE, "data": json!({"train": {"digest": docs}, "held_out": {"digest": docs}}).to_string()});
        p.as_object_mut().unwrap().extend(patch.as_object().unwrap().clone());
        run_action(&rig, ACTION, &spec(), p, blobs, &frames).unwrap_err()
    };
    for (patch, needle) in [
        (json!({"data": json!({"train": {"digest": docs}}).to_string()}), "no target corpus"),
        (json!({"data": json!({"train": {"digest": docs}, "held_out": {"digest": docs}, "monitor": {"digest": docs}}).to_string()}), "not corpora of a utility measurement"),
        (json!({"data": json!({"train": {"path": "/etc/passwd"}, "held_out": {"digest": docs}}).to_string()}), "unknown field"),
        (json!({"data": json!({"train": {"digest": "../../etc/passwd"}, "held_out": {"digest": docs}}).to_string()}), "64 lowercase hexadecimal"),
        (json!({"data": json!({"train": {"blob": "dataset"}, "held_out": {"digest": docs}}).to_string()}), "not attached"),
        (json!({"base": "nobody/nothing"}), "not in the model store"),
        (json!({"base": "../../etc"}), "base"),
        (json!({"separator": ""}), "separator"),
        (json!({"rows": 1000}), "rows"),
        (json!({"block": 1}), "block"),
        (json!({"sketch_dim": 1_000_000}), "sketch_dim"),
        (json!({"out": "elsewhere"}), "unknown param"),
        (json!({"install_as": "x"}), "unknown param"),
        (json!({"arch": "../x"}), "arch is"),
    ] {
        let e = ask(patch.clone(), &[]);
        assert!(e.contains(needle), "{patch}: {e}");
    }
    assert!(frames.events().is_empty() && work_is_clean(&rig.work_root));
    assert!(rig.exec.residency().placements.is_empty());
}

#[test]
fn every_candidate_is_measured_with_its_cost_and_nothing_is_installed() {
    let rig = rig_qwen3("utility", 16 << 30);
    created_qwen3(&rig, "q");
    let candidates = data_digest(&rig, &corpus(5)).hex();
    let target = data_digest(&rig, &corpus(3)).hex();
    let params = |train: &str| json!({"base": "local/q", "data": json!({"train": {"digest": train}, "held_out": {"digest": target}}).to_string(), "rows": 2, "block": 16, "sketch_dim": 64, "seed": 5, "allow_cpu": true});
    let out = run_action(&rig, ACTION, &spec(), params(&candidates), &[], &Frames::default()).expect("the measurement").outputs;
    assert_eq!((out["status"].as_str(), out["objective"].as_str(), out["seed"].as_u64(), out["sketch_dim"].as_u64()), (Some("completed"), Some("document_utility"), Some(5), Some(64)), "{out}");
    let documents = out["documents"].as_array().unwrap();
    assert_eq!(documents.iter().map(|d| d["document"].as_u64().unwrap()).collect::<Vec<_>>(), [0, 1, 2, 3, 4]);
    assert!(documents.iter().all(|d| d["nll"].as_f64().unwrap() > 0.0 && d["utility"].is_number() && d["tokens"].as_u64().unwrap() > 0), "{out}");
    assert!(out["cost"]["backwards"].as_u64().unwrap() >= 5 && out["cost"]["seconds"].as_f64().unwrap() > 0.0 && out["target_loss"].as_f64().unwrap() > 0.0, "{out}");
    assert!(out.get("installed_as").is_none() && out.get("checkpoint_digest").is_none());

    let too_many = data_digest(&rig, &corpus(MAX_DOCUMENTS + 1)).hex();
    let e = run_action(&rig, ACTION, &spec(), params(&too_many), &[], &Frames::default()).unwrap_err();
    assert!(e.contains("1 to 256"), "{e}");
    assert!(work_is_clean(&rig.work_root));
    assert_reservation_returned(&rig);
}
