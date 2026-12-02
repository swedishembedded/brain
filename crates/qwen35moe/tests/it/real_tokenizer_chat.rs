// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements fast, verified inference for large sparse-MoE models for its clients. If your team
// needs expertise in chat templates and tool calling for served mixture-of-experts models then you can procure our services by sending an email to info@swedishembedded.com.

//! The served chat path of the `qwen35moe` capability against a real tokenizer (`--input qwen-tokenizer=PATH`, a
//! `tokenizer.json`); without it the test skips.

use std::sync::Arc;

use capability::{Invocation, Registry};
use qwen35moe::caps::{Qwen35Provider, MODEL};
use qwen35moe::config::Qwen35Config;
use serde_json::json;

/// REGRESSION: with a tokenizer, `generate` must go through the SAME
/// chat-serving parse (`qwen3::chat::{parse_request, SeqState}`) the
/// HTTP/D-Bus path for `qwen3` runs, proving the cross-crate reuse this
/// module's doc claims actually works end to end for `Qwen35` too.
///
/// Needs a real tokenizer (`--input qwen-tokenizer=/path/to/tokenizer.json`) --
/// self-skips loudly when not given. The checkpoint's
/// vocab is sized to the real tokenizer's full range so the rendered
/// chat-template special tokens (`<|im_start|>` etc., ids up in the
/// 151000s) never index outside the embedding table.
#[brain_testutil::test]
fn tokenizer_present_runs_the_shared_chat_parse_with_tools() {
    let Some(tok_path) = brain_testutil::require_input("qwen-tokenizer").map(|p| p.to_string_lossy().into_owned()) else { return };

    let cfg = Qwen35Config { vocab: 151936, ..Qwen35Config::tiny() };
    let init = qwen35moe::init::init_weights(&cfg, 11);
    let tensors: Vec<(String, Vec<u64>, Vec<f32>)> = cfg
        .param_list()
        .into_iter()
        .map(|(name, n)| {
            let v = init.get(&name).unwrap_or_else(|| panic!("init missing {name}")).clone();
            (name, vec![n as u64], v)
        })
        .collect();
    let dir = std::env::temp_dir().join(format!("qwen35moe-caps-chat-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.safetensors");
    checkpoint::save(path.to_str().unwrap(), cfg.to_json(), &tensors);

    let mut reg = Registry::new();
    reg.register(Arc::new(Qwen35Provider::new(path.to_str().unwrap(), Some(tok_path))));
    let mut events = 0u32;
    let messages = json!([{"role": "user", "content": "what's the weather in Paris?"}]).to_string();
    let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {}}}]).to_string();
    let inv = Invocation::new()
        .set("messages", json!(messages))
        .set("tools", json!(tools))
        .set("max_new", json!(4));
    let out = reg.run(MODEL, "generate", inv, &mut |_p| events += 1).unwrap();
    assert!(out.outputs.get("finish_reason").is_some(), "shared SeqState::finish must report a finish_reason");
    assert!(out.outputs.get("prompt_tokens").is_some());
    assert!(out.outputs.get("completion_tokens").is_some());
    assert!(events > 0, "must stream at least the final 'done' Progress");
    let _ = std::fs::remove_dir_all(&dir);
}
