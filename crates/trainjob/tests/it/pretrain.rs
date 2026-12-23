// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! `pretrain` through the executor, on a model `init_model` created: every weight trains on raw text with held-out
//! evaluations on the step frames, the checkpoint is published and installed, and a chat full fine-tune trains on it;
//! what pretraining has no use for is refused by name before any work.

use serde_json::{json, Value};

use crate::create::{corpus, init_params};
use crate::support::{assert_reservation_returned, data_digest, rig_qwen3, rig_qwen3_on, run_action, work_is_clean, Frames, Rig};

/// A tiny ouro created by `init_model` and installed as `local/<name>`.
pub fn created(rig: &Rig, name: &str) {
    let digest = data_digest(rig, &corpus(400)).hex();
    run_action(rig, trainjob::create::ACTION, &trainjob::create::spec(), init_params(&digest, name), &[], &Frames::default()).expect("the model is created");
}

/// Tool-call chat records in the generic-messages-v2 shape (OpenAI tool calls, arguments as JSON text).
pub fn tool_records() -> Vec<u8> {
    let tools = json!([{"type": "function", "function": {"name": "read_file", "description": "read a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]);
    (0..3)
        .map(|i| {
            json!({"tools": tools, "messages": [
                {"role": "user", "content": format!("what is in {i}.txt"), "train": false},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "read_file", "arguments": format!("{{\"path\": \"{i}.txt\"}}")}}], "train": true},
                {"role": "tool", "content": format!("{i}"), "tool_call_id": "call_0", "train": false},
                {"role": "assistant", "content": format!("the number is {i}"), "train": true}
            ]})
            .to_string()
        })
        .collect::<Vec<_>>()
        .join("\n")
        .into_bytes()
}

pub fn pretrain_params(rig: &Rig, base: &str, install_as: &str) -> Value {
    let train = data_digest(rig, &corpus(300)).hex();
    let held = data_digest(rig, &corpus(40)).hex();
    json!({"base": base, "data": json!({"train": {"digest": train}, "held_out": {"digest": held}}).to_string(), "steps": 6, "batch": 2, "block": 32, "lr": 5e-3, "eval_every": 3, "eval_batches": 2, "seed": 3, "install_as": install_as})
}

#[test]
fn a_created_model_pretrains_with_evaluations_installs_and_takes_a_chat_fine_tune() {
    use trainjob::pretrain::{spec, ACTION};
    let rig = rig_qwen3("pretrain", 16 << 30);
    created(&rig, "scratch");
    let frames = Frames::default();
    let out = run_action(&rig, ACTION, &spec(), pretrain_params(&rig, "local/scratch", "pre-1"), &[], &frames).expect("the run").outputs;
    assert_eq!((out["status"].as_str(), out["objective"].as_str(), out["steps_completed"].as_u64(), out["separator"].as_str()), (Some("completed"), Some("pretrain"), Some(6), Some("<|endoftext|>")), "{out}");
    assert_eq!(out["evaluations"].as_array().unwrap().iter().map(|e| e["step"].as_u64().unwrap()).collect::<Vec<_>>(), [3, 6]);
    let evaluated: Vec<u64> = frames.steps().iter().filter(|f| f["eval_loss"].is_number()).map(|f| f["step"].as_u64().unwrap()).collect();
    assert_eq!(evaluated, [3, 6], "the step frames of the evaluating steps carry the held-out loss");
    for f in frames.steps() {
        assert_eq!((f["work"]["computed_tokens"].as_u64(), &f["updates"]["applied"], &f["updates"]["skipped_nonfinite"]), (Some(2 * 32), &f["step"], &json!(0)), "every step frame carries its work and the updates so far: {f}");
    }
    assert_eq!(out["updates"]["applied"], 6, "{out}");
    assert_eq!((out["tokens"]["forwarded"].as_u64(), out["resolved"]["block"].as_u64()), (Some(6 * 2 * 32), Some(32)), "{out}");
    assert_eq!(out["installed_as"], "local/pre-1");
    assert!(out["checkpoint_digest"].is_string() && out["documents"] == 300 && out["held_out_documents"] == 40);

    // The pretrained model is a chat base: every weight trains on tool-call records rendered by its own template.
    let chat = data_digest(&rig, &tool_records()).hex();
    let full = json!({"base": "local/pre-1", "steps": 2, "lr": 5e-3, "seed": 3, "max_block": 512, "thinking": false, "install_as": "chat-1", "data": json!({"train": {"digest": chat}}).to_string()});
    let tuned = run_action(&rig, trainjob::consolidate::FULL_ACTION, &trainjob::consolidate::full_spec(), full, &[], &Frames::default()).expect("the chat fine-tune").outputs;
    assert_eq!((tuned["status"].as_str(), tuned["installed_as"].as_str()), (Some("completed"), Some("local/chat-1")), "{tuned}");
    assert!(work_is_clean(&rig.work_root));
    assert_reservation_returned(&rig);
}

#[test]
fn pretrain_refuses_what_it_has_no_use_for_before_any_work() {
    use trainjob::pretrain::{spec, ACTION};
    let rig = rig_qwen3("pretrain-door", 16 << 30);
    let frames = Frames::default();
    let train = data_digest(&rig, &corpus(10)).hex();
    let ask = |patch: Value, blobs: &[(&str, Vec<u8>)]| {
        let mut p = json!({"base": crate::support::BASE, "data": json!({"train": {"digest": train}}).to_string()});
        p.as_object_mut().unwrap().extend(patch.as_object().unwrap().clone());
        run_action(&rig, ACTION, &spec(), p, blobs, &frames).unwrap_err()
    };
    for (patch, needle) in [
        (json!({"eval_every": 2}), "held_out"),
        (json!({"data": json!({"train": {"digest": train}, "monitor": {"digest": train}}).to_string()}), "not corpora of pretraining"),
        (json!({"data": json!({"train": {"path": "/etc/passwd"}}).to_string()}), "unknown field"),
        (json!({"data": json!({"train": {"blob": "dataset"}}).to_string()}), "not attached"),
        (json!({"base": "nobody/nothing"}), "not in the model store"),
        (json!({"base": "../../etc"}), "base"),
        (json!({"install_as": "a/b"}), "install_as"),
        (json!({"separator": ""}), "separator"),
        (json!({"lr": 1e-4, "min_lr": 1e-3}), "min_lr"),
        (json!({"block": 1}), "block"),
        (json!({"batch": 100_000}), "batch"),
        (json!({"out": "elsewhere"}), "unknown param"),
        (json!({"save": "elsewhere"}), "unknown param"),
        (json!({"optimizer": "{not json"}), "optimizer is not a JSON document"),
        (json!({"optimizer": json!({"rule": "rmsprop"}).to_string()}), "rmsprop"),
        (json!({"optimizer": json!({"rule": "muon", "momentum": 1.5}).to_string()}), "momentum"),
        (json!({"optimizer": json!({"rule": "adamw", "groups": [{"role": "bias"}, {"role": "bias"}]}).to_string()}), "twice"),
        (json!({"schedule": json!({"kind": "warmup_cosine", "warmup": 10, "total": 5}).to_string()}), "total"),
        (json!({"schedule": json!({"kind": "constant", "unit": "epochs"}).to_string()}), "unit"),
    ] {
        let e = ask(patch.clone(), &[]);
        assert!(e.contains(needle), "{patch}: {e}");
    }
    assert!(ask(json!({}), &[("held_out", corpus(5))]).contains("does not use"));
    assert!(frames.events().is_empty() && work_is_clean(&rig.work_root));
    assert!(rig.exec.residency().placements.is_empty());
}

/// `pretrain` takes `full_train`'s placement: a check answers what the run would train with and what each card is
/// charged; a run on two cards trains as two data-parallel ranks, streams rank 0's steps once and reports its group;
/// a precision the architecture's trainer does not run, and a sharded stage without a group, are refused at the door.
#[test]
fn pretrain_on_two_cards_trains_as_ranks_and_checks_its_placement_at_the_door() {
    use trainjob::pretrain::{spec, ACTION};
    let rig = rig_qwen3_on("pretrain-cards", 16 << 30, &[0, 1], false);
    // ouro's trainer does not expose its gradients to a data-parallel reduction; a qwen3 created the same way does.
    created(&rig, "scratch");
    let digest = data_digest(&rig, &corpus(400)).hex();
    let mut qwen3 = init_params(&digest, "scratch-qwen3");
    qwen3["arch"] = json!("qwen3");
    qwen3["config"] = json!(json!({"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16, "intermediate_size": 64, "max_position_embeddings": 512, "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "tie_word_embeddings": false}).to_string());
    run_action(&rig, trainjob::create::ACTION, &trainjob::create::spec(), qwen3, &[], &Frames::default()).expect("the qwen3 is created");
    let params = |patch: Value| {
        let mut p = pretrain_params(&rig, "local/scratch-qwen3", "pre-cards");
        p["steps"] = json!(3);
        p.as_object_mut().unwrap().extend(patch.as_object().unwrap().clone());
        p
    };
    let frames = Frames::default();
    let out = run_action(&rig, ACTION, &spec(), params(json!({"cards": 2})), &[], &frames).expect("the two-card run").outputs;
    assert_eq!((out["status"].as_str(), out["steps_completed"].as_u64()), (Some("completed"), Some(3)), "{out}");
    assert_eq!((&out["parallel"]["world_size"], &out["parallel"]["ranks"], &out["parallel"]["sharding"]), (&json!(2), &json!([0, 2]), &json!("replicated")), "{out}");
    assert_eq!(frames.steps().len(), 3, "rank 0 streams each step once");
    assert_reservation_returned(&rig);

    let base = rig.dir.join("models").join("local").join("scratch-qwen3");
    let rank_bytes = brain::Pretrain::from_pretrained(base.to_str().unwrap()).batch(2).block(32).sharding_plan(2, None, Some(brain::Sharding::Replicated)).unwrap().footprint.device_bytes;
    let valid = run_action(&rig, ACTION, &spec(), params(json!({"cards": 2, "validate_only": true})), &[], &Frames::default()).expect("the check").outputs;
    assert_eq!((valid["status"].as_str(), valid["arch"].as_str(), valid["separator"].as_str()), (Some("valid"), Some("qwen3"), Some("<|endoftext|>")), "{valid}");
    assert_eq!((&valid["cards"], &valid["sharding"], &valid["device_bytes"]), (&json!(2), &json!("replicated"), &json!(rank_bytes)), "{valid}");

    let mut ouro = params(json!({"train_precision": "state=int8"}));
    ouro["base"] = json!("local/scratch");
    let e = run_action(&rig, ACTION, &spec(), ouro, &[], &Frames::default()).unwrap_err();
    assert!(e.contains("ouro: train precision 'state=int8:64' is not supported"), "{e}");
    let budgeted = run_action(&rig, ACTION, &spec(), params(json!({"budget": json!({"max_tokens": 100}).to_string(), "install_as": "pre-budget"})), &[], &Frames::default()).expect("the budgeted run").outputs;
    assert_eq!((budgeted["status"].as_str(), budgeted["steps_completed"].as_u64()), (Some("completed"), Some(2)), "two steps of 64 tokens pass 100: {budgeted}");
    assert_eq!(budgeted["budget"]["stopped"], json!({"limit": "max_tokens", "step": 2, "max": 100, "used": 128, "overshoot": 28}), "{budgeted}");
    assert_reservation_returned(&rig);
    for (patch, needle) in [
        (json!({"budget": json!({"max_tokens": 0}).to_string()}), "max_tokens must be at least 1"),
        (json!({"budget": json!({"max_steps": 3}).to_string()}), "unknown field"),
        (json!({"train_precision": "state=nope"}), "train_precision"),
        (json!({"cards": 1, "sharding": "gradients"}), "two or more"),
        (json!({"cards": 3}), "at most 2"),
        (json!({"sharding": "halves"}), "sharding"),
    ] {
        let e = run_action(&rig, ACTION, &spec(), params(patch.clone()), &[], &Frames::default()).unwrap_err();
        assert!(e.contains(needle), "{patch}: {e}");
    }
    assert!(work_is_clean(&rig.work_root));
    assert_reservation_returned(&rig);
}
