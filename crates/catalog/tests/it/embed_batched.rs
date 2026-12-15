// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements batched text-embedding services for
// retrieval and search for its clients. If your team needs expertise in
// serving embedding models at throughput then you can procure our services
// by sending an email to info@swedishembedded.com.

//! Batched ragged `embed` for a Qwen3 embedding checkpoint through its resident: inputs of different lengths grouped
//! under one instance key run as batched forwards, and each request's embedding is the one it gets alone and the one
//! the one-at-a-time decode path gives it. Tiny random Qwen3 on the CPU.

use capability::{ActionResult, Invocation, Provider};
use checkpoint::st::ModelCard;
use qwen3::config::QwenConfig;
use residency::Device;
use serde_json::json;

const MODEL: &str = "test/Qwen3-Embedding-tiny";

struct Fixture {
    _dir: brain_testutil::Scratch,
    weights: String,
    tokenizer: String,
}

fn fixture() -> Fixture {
    let dir = brain_testutil::Scratch::dir("qwen-embed-batched");
    let cfg = QwenConfig { vocab: 128, block_size: 64, max_position_embeddings: 64, ..QwenConfig::tiny() };
    let init = qwen3::init::init_weights(&cfg, 23);
    let tensors: Vec<(String, Vec<u64>, Vec<f32>)> = cfg.param_list().into_iter().map(|(name, n)| (name.clone(), vec![n as u64], init[&name].clone())).collect();
    let weights = dir.join("model.safetensors");
    checkpoint::save(weights.to_str().unwrap(), cfg.to_json(), &tensors);
    let tokenizer = brain_testutil::adapters::write_byte_tokenizer(&dir);
    Fixture { weights: weights.to_str().unwrap().to_string(), tokenizer: tokenizer.to_str().unwrap().to_string(), _dir: dir }
}

fn embed(text: &str) -> Invocation {
    Invocation::new().set("text", json!(text))
}

fn vector(result: &ActionResult) -> Vec<f32> {
    let out = result.as_ref().expect("the request succeeds");
    out.outputs["mean"].as_array().expect("a mean vector").iter().map(|v| v.as_f64().unwrap() as f32).collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn a_batched_embedding_equals_the_request_alone_and_the_decode_path() {
    let f = fixture();
    let resident = catalog::resident_qwen_embed::embedding_resident(&f.weights, &ModelCard::new(MODEL, "qwen3"), Some(&f.tokenizer), 2);
    // Five requests of different lengths under one key: three forwards of at most two rows, the last one partial.
    let invs = vec![
        embed("hi"),
        embed("a somewhat longer passage"),
        embed("mid length"),
        Invocation::new().set("text", json!("it")).set("instruction", json!("find")),
        embed("x"),
    ];
    let keys: Vec<_> = invs.iter().map(|inv| resident.instance_key("embed", inv)).collect();
    assert!(keys.iter().all(|k| k.config == "t32"), "every input rounds up to one batched length: {keys:?}");
    assert!(resident.estimate(&keys[0]).vram > 0, "a batched build is charged to the budget");

    let mut instance = resident.activate(&keys[0], Device::Cpu).expect("the batched build activates on the CPU");
    let together = instance.run_batch("embed", &invs, &mut |_, _| {});
    let embed_action = qwen3::caps::QwenProvider::new().with_defaults(Some(f.weights.clone()), Some(f.tokenizer.clone()));
    let embed_action = embed_action.action("embed").expect("the provider embeds");
    for (inv, batched) in invs.iter().zip(&together) {
        let batched = vector(batched);
        let alone = vector(&instance.run_batch("embed", std::slice::from_ref(inv), &mut |_, _| {}).pop().unwrap());
        assert_eq!(batched, alone, "{:?}: what shares the batch changes nothing", inv.params);
        let one_at_a_time = vector(&embed_action.run(inv, &mut |_| {}));
        assert!(max_diff(&batched, &one_at_a_time) < 1e-4, "{:?}: the decode path gives the same vector", inv.params);
        let norm = batched.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "unit norm, got {norm}");
    }
    assert!(max_diff(&vector(&together[0]), &vector(&together[1])) > 1e-3, "different inputs embed differently");
}

#[test]
fn a_request_the_batched_path_does_not_take_is_answered_one_at_a_time() {
    let f = fixture();
    let resident = catalog::resident_qwen_embed::embedding_resident(&f.weights, &ModelCard::new(MODEL, "qwen3"), Some(&f.tokenizer), 2);
    let long = embed(&"y".repeat(63));
    assert_eq!(resident.instance_key("embed", &embed(&"y".repeat(40))).config, "t64");
    let past_context = embed(&"y".repeat(65));
    let host_path = embed("hi").set("weights", json!("/elsewhere/model.safetensors"));
    for inv in [&past_context, &host_path] {
        let key = resident.instance_key("embed", inv);
        assert!(!key.config.starts_with('t'), "{:?} goes to the single path, got {key:?}", inv.params);
        let mut single = resident.activate(&key, Device::Cpu).expect("the single path activates");
        let refused = single.run("embed", inv, &mut |_| {}).expect_err("refused");
        assert!(refused.contains("context") || refused.contains("weights"), "{refused}");
    }
    let mut instance = resident.activate(&resident.instance_key("embed", &long), Device::Cpu).unwrap();
    let refused = instance.run_batch("embed", &[host_path], &mut |_, _| {}).pop().unwrap().expect_err("a host path is refused by the batched build too");
    assert!(refused.contains("weights"), "{refused}");
}
