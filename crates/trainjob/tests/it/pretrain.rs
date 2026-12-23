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
    // Each step frame's priced work, which over the run's steps is the report's trained work.
    let stepped: u64 = frames.steps().iter().map(|f| f["work"]["flops"].as_u64().unwrap_or_else(|| panic!("a qwen3 step is priced: {f}"))).sum();
    let flops = &out["work"]["flops"];
    let priced = |op: &str| flops[op]["flops"].as_u64().unwrap_or_else(|| panic!("{op}: {flops}"));
    assert_eq!(stepped, priced("forward") + priced("backward") + priced("recompute") + priced("optimizer"), "{flops}");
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

/// `checkpoint_at`: the weights after each step and token milestone are published like the final checkpoint, installed
/// under a derived name and scored on the held-out texts; a kept checkpoint is the base of a new run (a fork), and a
/// milestone the run cannot keep is refused at the door.
#[test]
fn milestone_checkpoints_are_published_installed_scored_and_forked_from() {
    use trainjob::pretrain::{spec, ACTION};
    let rig = rig_qwen3("pretrain-milestones", 16 << 30);
    let train = data_digest(&rig, &corpus(200)).hex();
    let held_out: Vec<u8> = ["the cat sat on the mat", "fn main() {}", "a yellow stone"].iter().zip(["web", "code", "web"]).map(|(t, d)| json!({"text": t, "domain": d}).to_string()).collect::<Vec<_>>().join("\n").into_bytes();
    let held = data_digest(&rig, &held_out).hex();
    let data = json!({"train": {"digest": train}, "held_out": {"digest": held}}).to_string();
    let params = |at: Value| json!({"base": crate::support::BASE, "data": data, "steps": 6, "batch": 2, "block": 32, "lr": 5e-3, "seed": 3, "install_as": "pre-ck", "checkpoint_at": at.to_string()});
    let out = run_action(&rig, ACTION, &spec(), params(json!({"steps": [2, 6], "tokens": [200], "score": true})), &[], &Frames::default()).expect("the run").outputs;
    let kept = out["checkpoints"].as_array().unwrap();
    // 64 tokens a step (2 rows of 32): 200 tokens are first reached after step 4.
    assert_eq!(kept.iter().map(|c| (c["step"].as_u64().unwrap(), c["tokens"].as_u64().unwrap())).collect::<Vec<_>>(), [(2, 128), (4, 256), (6, 384)], "{out}");
    let flops: Vec<u64> = kept.iter().map(|c| c["flops"].as_u64().expect("qwen3 is priced")).collect();
    assert!(flops[0] < flops[1] && flops[1] < flops[2] && flops[2] * 2 == flops[0] * 6, "training FLOPs grow with the steps: {flops:?}");
    assert_eq!(kept[2]["weights_sha256"], out["weights_sha256"], "the last step's milestone holds the final weights");
    assert_ne!(kept[0]["weights_sha256"], kept[1]["weights_sha256"]);
    for c in kept {
        let step = c["step"].as_u64().unwrap();
        assert_eq!(c["installed_as"].as_str(), Some(format!("local/pre-ck-step-{step}").as_str()));
        assert!(rig.store.contains(&trainjob::Digest::parse(c["digest"].as_str().unwrap()).unwrap()));
        assert!(rig.store.contains(&trainjob::Digest::parse(c["scored"]["digest"].as_str().unwrap()).unwrap()));
        assert_eq!(c["scored"]["domains"].as_object().unwrap().keys().map(String::as_str).collect::<Vec<_>>(), ["code", "web"], "{c}");
        assert_eq!(c["scored"]["domains"]["web"]["texts"], 2);
    }
    let bpb = |c: &Value| c["scored"]["domains"]["web"]["bits_per_byte"].as_f64().unwrap();
    assert!(bpb(&kept[2]) < bpb(&kept[0]), "the held-out texts score better as training goes on: {} then {}", bpb(&kept[0]), bpb(&kept[2]));

    // The milestone scores are score_text's on the installed checkpoint.
    let scored = run_action(&rig, trainjob::score_text::ACTION, &trainjob::score_text::spec(), json!({"base": "local/pre-ck-step-2", "data": json!({"texts": {"digest": held}}).to_string(), "block": 32}), &[], &Frames::default()).expect("scored").outputs;
    let (a, b) = (scored["domains"]["code"]["nll"].as_f64().unwrap(), kept[0]["scored"]["domains"]["code"]["nll"].as_f64().unwrap());
    assert!((a - b).abs() <= 1e-4 * a.abs(), "{a} against {b}");

    // A fork: a new run from the kept checkpoint, its own identity, starting from exactly those weights.
    let fork = json!({"base": "local/pre-ck-step-2", "data": data, "steps": 2, "batch": 2, "block": 32, "lr": 5e-3, "seed": 4, "resume_key": "fork-of-step-2"});
    let forked = run_action(&rig, ACTION, &spec(), fork, &[], &Frames::default()).expect("the fork").outputs;
    assert_eq!((forked["status"].as_str(), &forked["base_digest"]), (Some("completed"), &scored["base_digest"]), "{forked}");
    assert_ne!(forked["base_digest"], out["base_digest"], "the fork starts from the milestone, not from the parent's base");

    // Milestones the run cannot keep are refused before any work.
    let refuse = |at: Value| run_action(&rig, ACTION, &spec(), params(at), &[], &Frames::default()).unwrap_err();
    for (at, needle) in [
        (json!({"steps": [0]}), "checkpoint_at step 0"),
        (json!({"steps": [7]}), "checkpoint_at step 7"),
        (json!({"tokens": [10_000]}), "checkpoint_at tokens 10000"),
        (json!({}), "names no milestone"),
        (json!({"steps": [2], "every": 3}), "unknown field"),
        (json!({"steps": (1..=65).collect::<Vec<_>>()}), "at most 64"),
    ] {
        let e = refuse(at.clone());
        assert!(e.contains(needle), "{at}: {e}");
    }
    let no_held = json!({"base": crate::support::BASE, "data": json!({"train": {"digest": train}}).to_string(), "checkpoint_at": json!({"steps": [1], "score": true}).to_string()});
    assert!(run_action(&rig, ACTION, &spec(), no_held, &[], &Frames::default()).unwrap_err().contains("held_out"));
    assert!(work_is_clean(&rig.work_root));
    assert_reservation_returned(&rig);
}

/// `tokenize_corpus` publishes a corpus once as token shards under the base's tokenizer (idempotent under its key), a
/// `pretrain` trains on it by its manifest's digest, drawing only the domains a `mixture` weighs, and the report states
/// the delivered shares and the optimizer's resolved groups; what either action does not take is refused.
#[test]
fn a_tokenized_corpus_trains_by_its_manifest_under_a_domain_mixture() {
    use trainjob::pretrain::{spec, ACTION};
    let rig = rig_qwen3("pretrain-tokens", 16 << 30);
    let docs: Vec<u8> = (0..60).map(|i| json!({"text": format!("document {i} about {}", if i % 3 == 0 { "rust code" } else { "the river" }), "domain": if i % 3 == 0 { "code" } else { "web" }}).to_string()).collect::<Vec<_>>().join("\n").into_bytes();
    let corpus_digest = data_digest(&rig, &docs).hex();
    let tokenize = |patch: Value| {
        let mut p = json!({"base": crate::support::BASE, "data": json!({"train": {"digest": corpus_digest}}).to_string(), "shard_tokens": 64, "resume_key": "tokens-1"});
        p.as_object_mut().unwrap().extend(patch.as_object().unwrap().clone());
        run_action(&rig, trainjob::tokenize::ACTION, &trainjob::tokenize::spec(), p, &[], &Frames::default())
    };
    let made = tokenize(json!({})).expect("tokenized").outputs;
    assert_eq!((made["documents"].as_u64(), made["domains"]["code"]["documents"].as_u64(), made["domains"]["web"]["documents"].as_u64()), (Some(60), Some(20), Some(40)), "{made}");
    assert!(made["shards"].as_u64().unwrap() > 1 && made["tokens"].as_u64().unwrap() > 60);
    for f in made["files"].as_array().unwrap() {
        assert!(rig.store.contains(&trainjob::Digest::parse(f["digest"].as_str().unwrap()).unwrap()), "{f}");
    }
    let again = tokenize(json!({})).expect("answered").outputs;
    assert_eq!((&again["manifest_digest"], &again["resume"]["state"]), (&made["manifest_digest"], &json!("completed")));

    let train = |patch: Value| {
        let mut p = json!({"base": crate::support::BASE, "data": json!({"train": {"digest": made["manifest_digest"]}}).to_string(), "steps": 3, "batch": 2, "block": 16, "lr": 5e-3, "seed": 3, "install_as": "mixed", "mixture": json!({"web": 1.0}).to_string(), "optimizer": json!({"rule": "adamw"}).to_string()});
        p.as_object_mut().unwrap().extend(patch.as_object().unwrap().clone());
        run_action(&rig, ACTION, &spec(), p, &[], &Frames::default())
    };
    let out = train(json!({})).expect("the run").outputs;
    let check = train(json!({"validate_only": true})).expect("validated").outputs;
    assert_eq!((check["status"].as_str(), &check["resolved"]["mixture"]), (Some("valid"), &out["resolved"]["mixture"]), "{check}");
    assert_eq!((out["status"].as_str(), &out["corpus_revision"]), (Some("completed"), &made["corpus_revision"]), "{out}");
    let domain = |name: &str| out["exposure"]["domains"].as_array().unwrap().iter().find(|d| d["name"] == name).unwrap().clone();
    assert_eq!((domain("web")["requested_share"].as_f64(), domain("code")["requested_share"].as_f64(), domain("code")["loss"].as_u64()), (Some(1.0), Some(0.0), Some(0)), "{out}");
    assert_eq!(out["resolved"]["mixture"], json!({"weights": {"web": 1.0}, "exhaustion": "repeat"}));
    let groups = out["resolved"]["optimizer"]["groups"].as_array().expect("the resolved parameter groups");
    assert!(!groups.is_empty() && groups.iter().all(|g| g["tensors"].as_u64().unwrap() > 0 && g["rule"].is_object()), "{groups:?}");

    for (patch, needle) in [
        (json!({"mixture": "{not json"}), "mixture is not a JSON object"),
        (json!({"mixture": json!({"web": "a lot"}).to_string()}), "not a number"),
        (json!({"mixture": json!({"web": 0.0}).to_string()}), "no domain any weight"),
        (json!({"mixture": json!({"web": -1.0}).to_string()}), "at least 0"),
        (json!({"mixture_exhaustion": "sometimes"}), "mixture_exhaustion"),
        (json!({"mixture": json!({"poetry": 1.0}).to_string()}), "poetry"),
    ] {
        let e = train(patch.clone()).unwrap_err();
        assert!(e.contains(needle), "{patch}: {e}");
    }
    for (patch, needle) in [
        (json!({"data": json!({"train": {"path": "/etc/passwd"}}).to_string()}), "unknown field"),
        (json!({"data": json!({"train": {"blob": "dataset"}}).to_string()}), "not attached"),
        (json!({"shard_tokens": 0}), "shard_tokens"),
        (json!({"base": "../../etc"}), "base"),
        (json!({"out": "x"}), "unknown param"),
        (json!({"separator": "<|no such token|>", "resume_key": "tokens-2"}), "special token"),
    ] {
        let e = tokenize(patch.clone()).unwrap_err();
        assert!(e.contains(needle), "{patch}: {e}");
    }
    assert!(work_is_clean(&rig.work_root));
    assert_reservation_returned(&rig);
}

/// `utility`: a probe measured as the run trains, every `every` steps (before the first and on the final weights),
/// each candidate's loss and gradient utility against the target listed with its step; it trains the same weights as
/// a run without it, and a probe the run cannot take is refused at the door.
#[test]
fn a_utility_probe_measures_the_candidates_as_the_run_trains() {
    use trainjob::pretrain::{spec, ACTION};
    let rig = rig_qwen3("pretrain-utility", 16 << 30);
    let train = data_digest(&rig, &corpus(120)).hex();
    let target = data_digest(&rig, &corpus(12)).hex();
    let base = json!({"base": crate::support::BASE, "data": json!({"train": {"digest": train}}).to_string(), "steps": 4, "batch": 2, "block": 16, "lr": 5e-3, "seed": 3});
    let with = |patch: Value| {
        let mut p = base.clone();
        p.as_object_mut().unwrap().extend(patch.as_object().unwrap().clone());
        p
    };
    let probe = json!({"candidates": {"blob": "utility_candidates"}, "target": {"digest": target}, "every": 2, "sketch_dim": 64}).to_string();
    let candidates = corpus(5);
    let out = run_action(&rig, ACTION, &spec(), with(json!({"utility": probe})), &[("utility_candidates", candidates.clone())], &Frames::default()).expect("the probed run").outputs;
    let measured = out["utility"].as_array().unwrap();
    assert_eq!(measured.iter().map(|m| m["step"].as_u64().unwrap()).collect::<Vec<_>>(), [0, 2, 4], "{out}");
    for m in measured {
        assert_eq!((m["documents"].as_array().unwrap().len(), m["sketch_dim"].as_u64()), (5, Some(64)), "{m}");
        assert!(m["documents"].as_array().unwrap().iter().all(|d| d["utility"].as_f64().unwrap().is_finite() && d["nll"].as_f64().unwrap() > 0.0));
    }
    let plain = run_action(&rig, ACTION, &spec(), base.clone(), &[], &Frames::default()).expect("the plain run").outputs;
    assert_eq!(plain["weights_sha256"], out["weights_sha256"], "the probe changes nothing the run trains");

    let refuse = |doc: Value, blobs: &[(&str, Vec<u8>)]| run_action(&rig, ACTION, &spec(), with(json!({"utility": doc.to_string()})), blobs, &Frames::default()).unwrap_err();
    let many = (0..257).map(|i| json!({"text": format!("t{i}")}).to_string()).collect::<Vec<_>>().join("\n").into_bytes();
    for (doc, blobs, needle) in [
        (json!({"candidates": {"digest": target}, "target": {"digest": target}, "every": 0}), vec![], "utility.every"),
        (json!({"candidates": {"digest": target}, "target": {"digest": target}, "every": 1, "sketch_dim": 0}), vec![], "sketch_dim"),
        (json!({"candidates": {"blob": "dataset"}, "target": {"digest": target}, "every": 2}), vec![("dataset", candidates.clone())], "utility_candidates"),
        (json!({"candidates": {"blob": "utility_candidates"}, "target": {"digest": target}, "every": 2}), vec![], "not attached"),
        (json!({"candidates": {"path": "/etc/passwd"}, "target": {"digest": target}, "every": 2}), vec![], "unknown field"),
        (json!({"candidates": {"digest": target}, "target": {"digest": target}, "every": 2, "rows": 4}), vec![], "unknown field"),
        (json!({"candidates": {"blob": "utility_candidates"}, "target": {"digest": target}, "every": 2}), vec![("utility_candidates", many)], "257 documents"),
    ] {
        let e = refuse(doc.clone(), &blobs);
        assert!(e.contains(needle), "{doc}: {e}");
    }
    let too_often = with(json!({"steps": 20, "utility": json!({"candidates": {"digest": target}, "target": {"digest": target}, "every": 2}).to_string()}));
    assert!(run_action(&rig, ACTION, &spec(), too_often, &[], &Frames::default()).unwrap_err().contains("at most 8 measurements"));
    assert!(work_is_clean(&rig.work_root));
    assert_reservation_returned(&rig);
}

/// `ensemble_teachers`: a distill term distils the mean of several teachers' distributions; an ensemble of the teacher
/// with itself is that teacher, another member changes what is learned, and an ensemble the terms cannot read is
/// refused at the door.
#[test]
fn a_distill_term_learns_from_an_ensemble_of_teachers() {
    use trainjob::pretrain::{spec, ACTION};
    let rig = rig_qwen3("pretrain-ensemble", 16 << 30);
    let train = data_digest(&rig, &corpus(120)).hex();
    let base = |patch: Value| {
        let mut p = json!({"base": crate::support::BASE, "data": json!({"train": {"digest": train}}).to_string(), "steps": 3, "batch": 2, "block": 16, "lr": 5e-3, "seed": 3});
        p.as_object_mut().unwrap().extend(patch.as_object().unwrap().clone());
        p
    };
    // A second teacher: the toy base trained a little.
    run_action(&rig, ACTION, &spec(), base(json!({"install_as": "other-teacher"})), &[], &Frames::default()).expect("the second teacher");
    let distill = json!([{"term": {"distill": {"temperature": 2.0}}, "weight": 0.5}]).to_string();
    let run = |patch: Value| run_action(&rig, ACTION, &spec(), base(patch), &[], &Frames::default());
    let single = run(json!({"objectives": distill, "teacher": crate::support::BASE})).expect("one teacher").outputs;
    let twice = run(json!({"objectives": distill, "teacher": crate::support::BASE, "ensemble_teachers": json!([crate::support::BASE]).to_string()})).expect("the teacher twice").outputs;
    let mixed = run(json!({"objectives": distill, "teacher": crate::support::BASE, "ensemble_teachers": json!(["local/other-teacher"]).to_string()})).expect("two teachers").outputs;
    let distilled = |out: &Value| out["terms"].as_array().unwrap().iter().find(|t| t["name"] == "distill").unwrap()["loss"].as_f64().unwrap();
    assert!((distilled(&single) - distilled(&twice)).abs() <= 1e-5 * distilled(&single).abs().max(1.0), "the mean of one distribution is that distribution: {} against {}", distilled(&single), distilled(&twice));
    assert!((distilled(&single) - distilled(&mixed)).abs() > 1e-6, "another teacher changes the target");
    assert_eq!(mixed["resolved"]["ensemble_teachers"], json!(["local/other-teacher"]));

    let align = json!([{"term": {"distill": {}}, "weight": 0.5}, {"term": {"hidden_align": {"layer": 1, "teacher_layer": 1}}, "weight": 0.5}]).to_string();
    for (patch, needle) in [
        (json!({"objectives": align, "teacher": crate::support::BASE, "ensemble_teachers": json!([crate::support::BASE]).to_string()}), "hidden_align"),
        (json!({"objectives": distill, "ensemble_teachers": json!([crate::support::BASE]).to_string()}), "teacher"),
        (json!({"objectives": distill, "teacher": crate::support::BASE, "ensemble_teachers": json!(["../../etc"]).to_string()}), "ensemble_teachers"),
        (json!({"objectives": distill, "teacher": crate::support::BASE, "ensemble_teachers": json!(["nobody/nothing"]).to_string()}), "not in the model store"),
        (json!({"objectives": distill, "teacher": crate::support::BASE, "ensemble_teachers": json!(vec![crate::support::BASE; 8]).to_string()}), "at most 8"),
        (json!({"objectives": distill, "teacher": crate::support::BASE, "ensemble_teachers": "local/toy"}), "not a JSON array"),
    ] {
        let e = run(patch.clone()).unwrap_err();
        assert!(e.contains(needle), "{patch}: {e}");
    }
    assert!(work_is_clean(&rig.work_root));
    assert_reservation_returned(&rig);
}

/// A running pretrain is steered by its owner through the job's `control` input: a learning-rate scale and new domain
/// weights apply at a step boundary, an update on top of a version another update passed is a conflict, what the run
/// cannot honour is refused, and a stop ends it, completed, every update recorded in the report's `control`.
#[test]
fn a_running_pretrain_is_steered_through_its_control_input() {
    use capability::inbox::InputRefusalKind;
    use trainjob::pretrain::{spec, ACTION};
    let rig = rig_qwen3("pretrain-control", 16 << 30);
    let docs: Vec<u8> = (0..60).map(|i| json!({"text": format!("document {i} about {}", if i % 2 == 0 { "rust code" } else { "the river" }), "domain": if i % 2 == 0 { "code" } else { "web" }}).to_string()).collect::<Vec<_>>().join("\n").into_bytes();
    let train = data_digest(&rig, &docs).hex();
    // Long enough that every message is answered while it trains, however slow the machine: the stop ends it.
    let params = json!({"base": crate::support::BASE, "data": json!({"train": {"digest": train}}).to_string(), "steps": 1000, "batch": 2, "block": 16, "lr": 5e-3, "seed": 3, "install_as": "steered", "mixture": json!({"web": 1.0, "code": 0.0}).to_string()});
    let mut inv = capability::Invocation::new();
    inv.params = params;
    let (sender, inbox) = capability::inbox::inbox();
    inv.inbox = inbox;
    let inv = spec().validate_served(inv).unwrap();
    let exec = rig.exec.clone();
    // The job's first frame comes after its admission, where it said it reads control input.
    let (begun, frames) = std::sync::mpsc::channel();
    let job = std::thread::spawn(move || exec.run_blocking(trainjob::MODEL, ACTION, inv, move |_| {
        let _ = begun.send(());
    }));
    frames.recv().expect("the job begins");
    let send = |kind: &str, body: Value| sender.send(kind, json!({}), body.to_string().into_bytes(), capability::inbox::INPUT_WAIT);

    let first = send("control", json!({"lr_scale": 0.5, "domain_weights": {"code": 1.0}})).expect("the first update");
    assert_eq!(first["version"], 1, "{first}");
    let stale = send("control", json!({"if_version": 0, "lr_scale": 2.0})).unwrap_err();
    assert_eq!((stale.kind, &stale.detail["version"]), (InputRefusalKind::Conflict, &json!(1)), "{}", stale.message);
    for (kind, body, needle) in [
        ("control", json!({"checkpoint_now": true}), "resume_key"),
        ("control", json!({"domain_weights": {"poetry": 1.0}}), "poetry"),
        ("control", json!({"lr_scale": -1.0}), "lr_scale"),
        ("control", json!({"stop_after": 0}), "stop_after"),
        ("control", json!({"path": "/etc"}), "unknown field"),
        ("control", json!({}), "asks for nothing"),
        ("records", json!({}), "control input"),
    ] {
        let refused = send(kind, body.clone()).unwrap_err();
        assert!(refused.kind == InputRefusalKind::Invalid && refused.message.contains(needle), "{body}: {}", refused.message);
    }
    let stop = send("control", json!({"if_version": 1, "stop_after": 3})).expect("the stop");
    assert_eq!(stop["version"], 2);
    let out = job.join().unwrap().expect("the steered run").outputs;
    let control = &out["control"];
    assert!(out["steps_completed"].as_u64().unwrap() < 1000 && out["status"] == "completed", "{out}");
    // Updates that arrive before one boundary apply there together, recorded as one.
    let history = control["history"].as_array().unwrap();
    assert_eq!((control["lr_scale"].as_f64(), control["stop_after"].as_u64()), (Some(0.5), Some(3)), "{control}");
    assert!(!history.is_empty() && history.iter().all(|h| h["refused"].is_null()), "{control}");
    assert_eq!(control["domain_weights"], json!([1.0, 0.0]), "code then web, the mixture's domains in order: {control}");
    let code = out["exposure"]["domains"].as_array().unwrap().iter().find(|d| d["name"] == "code").unwrap().clone();
    assert!(code["loss"].as_u64().unwrap() > 0 && code["requested_share"].as_f64() == Some(1.0), "the reweighted mixture drew the domain it had not: {code}");
    assert!(send("control", json!({"lr_scale": 1.0})).unwrap_err().kind == InputRefusalKind::Gone, "an ended run takes no input");
    assert!(work_is_clean(&rig.work_root));
    assert_reservation_returned(&rig);
}
