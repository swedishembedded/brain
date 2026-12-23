// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! `score_text` through the executor: every text's per-token log-probabilities under a base, its totals and each
//! domain's in the report, the per-token values in a published `scores.json` that agree with the inference forward;
//! what the action does not take is refused at the door, before any work.

use serde_json::{json, Value};

use crate::support::{assert_reservation_returned, data_digest, rig_qwen3, run_action, work_is_clean, Frames, BASE};

fn texts() -> Vec<u8> {
    [
        json!({"text": "the cat sat on the mat", "domain": "web"}),
        json!({"text": "fn main() { println!(\"hello\"); }", "domain": "code"}),
        json!({"text": "a river under a yellow stone, quickly, in the bright morning of a little winter"}),
    ]
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n")
    .into_bytes()
}

#[test]
fn texts_are_scored_per_token_with_totals_per_domain_and_the_inference_forward_agrees() {
    use trainjob::score_text::{spec, ACTION};
    let rig = rig_qwen3("score-text", 16 << 30);
    let digest = data_digest(&rig, &texts()).hex();
    let ask = |block: u32| {
        let params = json!({"base": BASE, "data": json!({"texts": {"digest": digest}}).to_string(), "per_token": true, "block": block, "rows": 2});
        run_action(&rig, ACTION, &spec(), params, &[], &Frames::default()).expect("scored").outputs
    };
    let out = ask(8);
    let listed = out["texts"].as_array().unwrap();
    assert_eq!(listed.len(), 3, "{out}");
    assert_eq!(listed.iter().map(|t| t["domain"].as_str().unwrap()).collect::<Vec<_>>(), ["web", "code", "text"]);
    assert_eq!(listed[0]["bytes"], "the cat sat on the mat".len());
    let domains = out["domains"].as_object().unwrap();
    assert_eq!(domains.keys().map(String::as_str).collect::<Vec<_>>(), ["code", "text", "web"]);
    for (t, d) in [(&listed[0], &domains["web"]), (&listed[1], &domains["code"])] {
        assert_eq!((&t["tokens"], &t["bytes"]), (&d["tokens"], &d["bytes"]));
        assert!((t["nll"].as_f64().unwrap() - d["nll"].as_f64().unwrap()).abs() < 1e-9);
        let bpb = d["nll"].as_f64().unwrap() / std::f64::consts::LN_2 / d["bytes"].as_f64().unwrap();
        assert!((d["bits_per_byte"].as_f64().unwrap() - bpb).abs() < 1e-9, "{d}");
    }

    // The per-token values are a published file the report lists by digest, one log-probability per token.
    let file = &out["files"][0];
    assert_eq!((file["name"].as_str(), &out["scores_digest"]), (Some("scores.json"), &file["digest"]));
    let scores: Value = serde_json::from_slice(&rig.store.read(&trainjob::Digest::parse(file["digest"].as_str().unwrap()).unwrap(), 1 << 24).unwrap()).unwrap();
    assert_eq!(scores["format"], "brain.text-scores/v1");
    for (t, listed) in scores["texts"].as_array().unwrap().iter().zip(listed) {
        let lp: Vec<f64> = t["token_logprobs"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        assert_eq!((lp.len(), t["token_ids"].as_array().unwrap().len()), (listed["tokens"].as_u64().unwrap() as usize, lp.len()));
        assert!(lp.iter().all(|v| v.is_finite() && *v <= 0.0));
        assert!((-lp.iter().sum::<f64>() - listed["nll"].as_f64().unwrap()).abs() < 1e-3);
        assert_eq!(t["source"], listed["source"]);
    }

    // The first text fits one window of 64: its scores are the inference forward's from the separator on.
    let wide = ask(64);
    let wide_scores: Value = serde_json::from_slice(&rig.store.read(&trainjob::Digest::parse(wide["files"][0]["digest"].as_str().unwrap()).unwrap(), 1 << 24).unwrap()).unwrap();
    let first = &wide_scores["texts"][0];
    let ids: Vec<u32> = first["token_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let tok = data::qwen_tokenizer::QwenBpe::from_file(rig.dir.join("models/local/toy/tokenizer.json").to_str().unwrap()).unwrap();
    let (_, sep) = data::text_record::document_separator(&tok).unwrap();
    let inputs: Vec<u32> = std::iter::once(sep).chain(ids[..ids.len() - 1].iter().copied()).collect();
    let oracle = brain::score_tokens(rig.dir.join("models/local/toy").to_str().unwrap(), None, &inputs, &ids, 1.0, &crate::fixture::cpu()).unwrap();
    for (got, want) in first["token_logprobs"].as_array().unwrap().iter().zip(&oracle) {
        assert!((got.as_f64().unwrap() - f64::from(*want)).abs() < 1e-3, "{got} against {want}");
    }
    // A narrower window scores the same tokens, every one of them once.
    assert_eq!(wide["texts"].as_array().unwrap().iter().map(|t| &t["tokens"]).collect::<Vec<_>>(), listed.iter().map(|t| &t["tokens"]).collect::<Vec<_>>());
    assert!(work_is_clean(&rig.work_root));
    assert_reservation_returned(&rig);
}

#[test]
fn score_text_refuses_what_it_does_not_take_before_any_work() {
    use trainjob::score_text::{spec, ACTION};
    let rig = rig_qwen3("score-text-door", 16 << 30);
    let frames = Frames::default();
    let digest = data_digest(&rig, &texts()).hex();
    let many = data_digest(&rig, &(0..257).map(|i| json!({"text": format!("t{i}")}).to_string()).collect::<Vec<_>>().join("\n").into_bytes()).hex();
    let ask = |patch: Value, blobs: &[(&str, Vec<u8>)]| {
        let mut p = json!({"base": BASE, "data": json!({"texts": {"digest": digest}}).to_string()});
        p.as_object_mut().unwrap().extend(patch.as_object().unwrap().clone());
        run_action(&rig, ACTION, &spec(), p, blobs, &frames).unwrap_err()
    };
    for (patch, needle) in [
        (json!({"data": json!({"texts": {"path": "/etc/passwd"}}).to_string()}), "unknown field"),
        (json!({"data": json!({"texts": {"digest": digest}, "train": {"digest": digest}}).to_string()}), "unknown field"),
        (json!({"data": json!({"texts": {"digest": "../../etc/passwd"}}).to_string()}), "64 lowercase hex"),
        (json!({"data": json!({"texts": {"blob": "texts"}}).to_string()}), "not attached"),
        (json!({"data": json!({"texts": {"blob": "dataset"}}).to_string()}), "not an input"),
        (json!({"data": json!({"texts": {"digest": many}}).to_string()}), "more than 256 texts"),
        (json!({"base": "nobody/nothing"}), "not in the model store"),
        (json!({"base": "../../etc"}), "base"),
        (json!({"block": 100_000_000}), "block"),
        (json!({"block": 4096}), "positions"),
        (json!({"rows": 0}), "rows"),
        (json!({"separator": ""}), "separator"),
        (json!({"separator": "<|no such token|>"}), "special token"),
        (json!({"out": "elsewhere"}), "unknown param"),
        (json!({"install_as": "x"}), "unknown param"),
    ] {
        let e = ask(patch.clone(), &[]);
        assert!(e.contains(needle), "{patch}: {e}");
    }
    assert!(ask(json!({}), &[("texts", texts())]).contains("does not use"));
    assert!(work_is_clean(&rig.work_root));
    assert_reservation_returned(&rig);
}
