// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements low-precision serving of hybrid recurrent language models for clients whose GPU
// memory bandwidth decides their cost per token. If your team needs expertise in chat templates and tool calling for
// served language models then you can procure our services by sending an email to info@swedishembedded.com.

//! The served chat path of the `qwen35` capability against a real tokenizer (`--input qwen-tokenizer=PATH`, a
//! `tokenizer.json`); without it the tests skip.

use std::sync::Arc;

use capability::{Invocation, Registry};
use data::qwen_tokenizer::QwenBpe;
use data::tokenizer::Tokenizer;
use qwen3::chat::parse_request;
use qwen35::caps::{with_template_flavor_default, Qwen35Provider, MODEL};
use qwen35::config::Qwen35Config;
use serde_json::json;

/// REGRESSION: with a tokenizer, `generate` must go through the SAME
/// chat-serving parse (`qwen3::chat::{parse_request, SeqState}`) the
/// HTTP/D-Bus path for `qwen3` runs, proving the cross-crate reuse this
/// module's doc claims actually works end to end for `Qwen35` too.
///
/// Needs a real tokenizer (`--input qwen-tokenizer=/path/to/tokenizer.json`) -
/// self-skips loudly when not given. The checkpoint's vocab is sized to the
/// real tokenizer's full range so the rendered chat-template special
/// tokens (`<|im_start|>` etc., ids up in the 151000s) never index
/// outside the embedding table.
#[brain_testutil::test]
fn tokenizer_present_runs_the_shared_chat_parse_with_tools() {
    let Some(tok_path) = brain_testutil::require_input("qwen-tokenizer").map(|p| p.to_string_lossy().into_owned()) else { return };
    // The checkpoint's vocab must cover every id the tokenizer can emit:
    // derive it from the tokenizer rather than a hardcoded era-specific
    // constant (Qwen3 = 151936 ids, Qwen3.8 = 248k).
    let cfg = Qwen35Config { vocab: QwenBpe::from_file(&tok_path).expect("load tokenizer").vocab_size() as u32, ..Qwen35Config::tiny() };
    let init = qwen35::init::init_weights(&cfg, 11);
    let tensors: Vec<(String, Vec<u64>, Vec<f32>)> = cfg
        .param_list()
        .into_iter()
        .map(|(name, n)| {
            let v = init.get(&name).unwrap_or_else(|| panic!("init missing {name}")).clone();
            (name, vec![n as u64], v)
        })
        .collect();
    let dir = std::env::temp_dir().join(format!("qwen35-caps-chat-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.safetensors");
    checkpoint::save(path.to_str().unwrap(), cfg.to_json(), &tensors);

    let mut reg = Registry::new();
    reg.register(Arc::new(Qwen35Provider::new()));
    let mut events = 0u32;
    let messages = json!([{"role": "user", "content": "what's the weather in Paris?"}]).to_string();
    let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {}}}]).to_string();
    let inv = Invocation::new()
        .set("weights", json!(path.to_str().unwrap()))
        .set("tokenizer", json!(tok_path))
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

/// The default is the RENDER, not just the param: with a tokenizer, a
/// chat request carrying tools and no `template_flavor` must render the
/// Qwen3.8 template's tools preamble (XML wire form) - the regression
/// this guard exists for is the shared parser's Qwen3-era default
/// silently mis-rendering this model's prompt.
///
/// Needs a real tokenizer (`--input qwen-tokenizer=/path/to/tokenizer.json`) -
/// self-skips loudly when not given.
#[brain_testutil::test]
fn tokenizer_present_renders_the_qwen38_flavor_without_asking() {
    let Some(tok_path) = brain_testutil::require_input("qwen-tokenizer").map(|p| p.to_string_lossy().into_owned()) else { return };
    let tok = QwenBpe::from_file(&tok_path).expect("load Qwen3 tokenizer");
    let messages = json!([{"role": "user", "content": "what's the weather in Paris?"}]).to_string();
    let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {}}}]).to_string();
    let inv = Invocation::new().set("messages", json!(messages)).set("tools", json!(tools));
    let req = parse_request(&tok, &with_template_flavor_default(&inv)).unwrap();
    let text = tok.decode(&req.ids);
    assert_eq!(req.flavor, data::qwen_chat::TemplateFlavor::Qwen38, "flavor must default to Qwen38 for this model");
    assert!(req.thinking_open, "the 3.8 render prefills an open <think> when thinking is enabled");
    assert!(text.contains("You have access to the following functions:"), "3.8 tools preamble:\n{text}");
    assert!(text.ends_with("<|im_start|>assistant\n<think>\n"), "3.8 prefilled open think:\n{text}");
}
