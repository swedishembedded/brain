// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements constrained decoding that makes language
// models answer in machine-readable JSON for its clients. If your team needs
// expertise in structured output from served models then you can procure our
// services by sending an email to info@swedishembedded.com.

//! Constrained decoding through the shared scheduler loop on a real engine (tiny random Qwen3.8 on the CPU backend,
//! a byte-level vocabulary): an answer held to a `response_format` parses and validates however the untrained model
//! samples, a forced tool call is a call to the named function with arguments of its schema, unconstrained requests
//! batched beside constrained ones answer exactly what they answer alone, and a hostile schema is refused before
//! anything is decoded.

use capability::{ActionResult, Invocation};
use data::qwen_tokenizer::QwenBpe;
use llmserve::{run_batch_scheduled, TextFrontend};
use model::serve::Scheduler;
use qwen35::config::Qwen35Config;
use qwen35::serve::Engine;
use serde_json::{json, Value};

/// The end-of-text id of the byte vocabulary below: the one token past the 256 bytes.
const EOS: u32 = 256;

/// Every byte as a token, plus an end-of-text token and the typed-message markers, so any answer the grammar allows is
/// writable in either wire form.
fn byte_tokenizer() -> QwenBpe {
    use data::message_scan::{CONTENT_TEXT, END_MESSAGE, TOOL_JSON};
    let vocab: serde_json::Map<String, Value> = data::bpe::bytes_to_unicode().iter().enumerate().map(|(i, c)| (c.to_string(), json!(i))).collect();
    let tokenizer = json!({
        "model": {"vocab": vocab, "merges": []},
        "added_tokens": [
            {"id": EOS, "content": "<|endoftext|>", "special": true},
            {"id": EOS + 1, "content": CONTENT_TEXT, "special": true},
            {"id": EOS + 2, "content": END_MESSAGE, "special": true},
            {"id": EOS + 3, "content": TOOL_JSON, "special": true},
        ],
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
    });
    let path = brain_testutil::Scratch::file("structured-tok", ".json");
    std::fs::write(&*path, tokenizer.to_string()).unwrap();
    QwenBpe::from_file(path.as_str()).unwrap()
}

pub(crate) fn front() -> TextFrontend {
    TextFrontend::new(byte_tokenizer(), vec![EOS], "test", std::sync::Arc::new(|tok: &QwenBpe, inv: &Invocation| qwen3::chat::parse_request(tok, inv)))
}

/// A front end whose replies are read as typed messages (the wire form of a checkpoint whose template writes them).
fn typed_front() -> TextFrontend {
    TextFrontend::new(
        byte_tokenizer(),
        vec![EOS],
        "test",
        std::sync::Arc::new(|tok: &QwenBpe, inv: &Invocation| qwen3::chat::parse_request(tok, inv).map(|req| llmserve::ParsedRequest { flavor: data::qwen_chat::TemplateFlavor::TypedMessages, ..req })),
    )
}

pub(crate) fn scheduler(max_running: usize) -> Scheduler<Engine> {
    let cfg = Qwen35Config { vocab: 260, ..Qwen35Config::tiny() };
    let weights = qwen35::init::init_weights(&cfg, 11);
    Scheduler::new(Engine::from_map_on(&gpu_core::Gpu::new_cpu(qwen35::model::pipelines()), cfg, &weights, 1536, 8), max_running)
}

pub(crate) fn inv(prompt: &str, max_new: i64, temp: f64, seed: i64) -> Invocation {
    Invocation::new().set("prompt", json!(prompt)).set("chat", json!(false)).set("max_new", json!(max_new)).set("temp", json!(temp)).set("top_k", json!(0)).set("seed", json!(seed))
}

fn with_schema(inv: Invocation, schema: Value) -> Invocation {
    inv.set("response_format", json!(json!({"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}).to_string()))
}

fn text(result: &ActionResult) -> String {
    result.as_ref().expect("request succeeds").outputs["text"].as_str().expect("text output").to_string()
}

fn finish(result: &ActionResult) -> String {
    result.as_ref().expect("request succeeds").outputs["finish_reason"].as_str().unwrap_or_default().to_string()
}

/// A schema every part of which is bounded, so even an untrained model's answer ends well inside the budget.
fn bounded_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "answer": {"enum": ["yes", "no", 3]},
            "confidence": {"type": "integer"},
            "note": {"type": "string", "maxLength": 6},
            "tags": {"type": "array", "items": {"type": "boolean"}, "maxItems": 3}
        },
        "required": ["answer", "tags"],
        "additionalProperties": false
    })
}

fn validates(v: &Value) -> Result<(), String> {
    let o = v.as_object().ok_or("not an object")?;
    if let Some(k) = o.keys().find(|k| !["answer", "confidence", "note", "tags"].contains(&k.as_str())) {
        return Err(format!("unexpected property {k}"));
    }
    if !matches!(&o["answer"], Value::String(s) if s == "yes" || s == "no") && o["answer"] != json!(3) {
        return Err("answer not in the enum".into());
    }
    if o.get("confidence").is_some_and(|c| !c.is_i64() && !c.is_u64()) {
        return Err("confidence not an integer".into());
    }
    if o.get("note").is_some_and(|n| n.as_str().is_none_or(|s| s.chars().count() > 6)) {
        return Err("note not a string of at most 6 characters".into());
    }
    let tags = o.get("tags").and_then(Value::as_array).ok_or("tags missing")?;
    if tags.len() > 3 || !tags.iter().all(Value::is_boolean) {
        return Err("tags not at most 3 booleans".into());
    }
    Ok(())
}

/// Every reply held to a JSON schema ends (stop, not the token budget) and parses and validates, at temperature 1 with
/// nothing cut from the distribution, sixteen seeds decoded together.
#[test]
fn every_answer_held_to_a_schema_parses_and_validates_at_temperature_one() {
    let front = front();
    let invs: Vec<Invocation> = (0..16).map(|seed| with_schema(inv("Answer:", 600, 1.0, 100 + seed), bounded_schema())).collect();
    let results = run_batch_scheduled(&mut scheduler(8), &front, &invs, &mut |_, _| {});
    for (i, r) in results.iter().enumerate() {
        let answer = text(r);
        assert_eq!(finish(r), "stop", "request {i} ended on its budget: {answer}");
        let v: Value = serde_json::from_str(&answer).unwrap_or_else(|e| panic!("request {i}: {e}: {answer}"));
        validates(&v).unwrap_or_else(|why| panic!("request {i}: {why}: {answer}"));
    }
}

/// `json_object`: every reply that ends is a JSON object.
#[test]
fn a_json_object_answer_that_ends_is_an_object() {
    let front = front();
    let invs: Vec<Invocation> = (0..8).map(|seed| inv("Answer:", 400, 0.7, 7 + seed).set("response_format", json!(r#"{"type":"json_object"}"#))).collect();
    let results = run_batch_scheduled(&mut scheduler(8), &front, &invs, &mut |_, _| {});
    for r in &results {
        let answer = text(r);
        if finish(r) == "stop" {
            assert!(serde_json::from_str::<Value>(&answer).unwrap_or_else(|e| panic!("{e}: {answer}")).is_object(), "{answer}");
        } else {
            assert!(answer.trim_start().starts_with('{'), "an unfinished answer is still the start of an object: {answer}");
        }
    }
}

/// Requests with no format answer exactly what they answer alone when constrained requests share their batch (greedy
/// and seeded sampling alike), and a constrained request answers what it answers alone.
#[test]
fn unconstrained_neighbours_answer_what_they_answer_alone() {
    let front = front();
    let plain = [inv("alpha", 9, 0.0, 1), inv("gamma ray", 12, 0.8, 41), inv("d", 7, 0.8, 42)];
    let constrained = [with_schema(inv("Answer:", 600, 1.0, 5), bounded_schema()), with_schema(inv("Q", 600, 0.9, 6), bounded_schema())];
    let alone: Vec<String> = plain.iter().chain(&constrained).map(|i| text(&run_batch_scheduled(&mut scheduler(1), &front, std::slice::from_ref(i), &mut |_, _| {})[0])).collect();
    let mixed: Vec<Invocation> = vec![constrained[0].clone(), plain[0].clone(), plain[1].clone(), constrained[1].clone(), plain[2].clone()];
    let together = run_batch_scheduled(&mut scheduler(8), &front, &mixed, &mut |_, _| {});
    let together: Vec<String> = [1, 2, 4, 0, 3].iter().map(|&i| text(&together[i])).collect();
    assert_eq!(together, alone);
}

/// A forced tool call is a call to the named function, its arguments of the function's parameter schema, framed as
/// the chat format writes calls; the reply ends right after it.
#[test]
fn a_forced_tool_call_is_a_call_to_the_named_function_with_valid_arguments() {
    let front = front();
    let tools = json!([
        {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"enum": ["Paris", "Oslo"]}, "days": {"type": "integer"}}, "required": ["city"]}}},
        {"type": "function", "function": {"name": "noop", "parameters": {"type": "object"}}}
    ]);
    for seed in 0..6 {
        let call = Invocation::new()
            .set("messages", json!(json!([{"role": "user", "content": "weather?"}]).to_string()))
            .set("max_new", json!(300))
            .set("temp", json!(1.0))
            .set("top_k", json!(0))
            .set("seed", json!(seed))
            .set("enable_thinking", json!(false))
            .set("tools", json!(tools.to_string()))
            .set("tool_choice", json!(json!({"type": "function", "function": {"name": "get_weather"}}).to_string()))
            .set("return_raw", json!(true));
        let r = &run_batch_scheduled(&mut scheduler(1), &front, &[call], &mut |_, _| {})[0];
        let outputs = &r.as_ref().expect("request succeeds").outputs;
        let raw = outputs["raw_output"].as_str().unwrap_or_default();
        let body = raw.strip_prefix("<tool_call>\n").and_then(|b| b.split("\n</tool_call>").next()).unwrap_or_else(|| panic!("not a framed call: {raw:?}"));
        let call: Value = serde_json::from_str(body).unwrap_or_else(|e| panic!("{e}: {body}"));
        assert_eq!(call["name"], json!("get_weather"), "{call}");
        assert!(matches!(call["arguments"]["city"].as_str(), Some("Paris" | "Oslo")), "{call}");
        assert!(call["arguments"].get("days").is_none_or(Value::is_i64), "{call}");
        assert_ne!(finish(r), "tool_choice_unmet", "{outputs:?}");
    }
}

/// A schema from a caller is hostile input: a remote reference, an unsupported keyword, nesting past the bound and a
/// format that is not JSON are each refused as an invalid request naming the problem, before anything is decoded.
#[test]
fn a_hostile_answer_format_is_refused_before_decoding() {
    let front = front();
    let deep = (0..40).fold(json!({"type": "integer"}), |inner, _| json!({"type": "array", "items": inner}));
    let cases = [
        (with_schema(inv("x", 8, 1.0, 1), json!({"$ref": "https://example.com/schema.json"})), "$ref"),
        (with_schema(inv("x", 8, 1.0, 1), json!({"anyOf": [{"type": "string"}]})), "anyOf"),
        (with_schema(inv("x", 8, 1.0, 1), deep), "nests deeper"),
        (inv("x", 8, 1.0, 1).set("response_format", json!("{not json")), "not JSON"),
        (with_schema(inv("x", 8, 1.0, 1), bounded_schema()).set("ignore_eos", json!(true)), "ignore_eos"),
    ];
    let invs: Vec<Invocation> = cases.iter().map(|(i, _)| i.clone()).collect();
    let results = run_batch_scheduled(&mut scheduler(4), &front, &invs, &mut |_, _| {});
    for ((_, why), r) in cases.iter().zip(&results) {
        let err = r.as_ref().expect_err(why);
        assert!(err.contains(why), "{why}: {err}");
        assert_eq!(capability::failure::classify(err).map(|(class, _)| class), Some(capability::failure::FailureClass::InvalidRequest), "{err}");
    }
}

/// The weather tools the forced-call tests offer.
fn weather_tools() -> Value {
    json!([
        {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"enum": ["Paris", "Oslo"]}, "days": {"type": "integer"}}, "required": ["city"]}}},
        {"type": "function", "function": {"name": "noop", "parameters": {"type": "object"}}}
    ])
}

fn chat_call(seed: i64) -> Invocation {
    Invocation::new()
        .set("messages", json!(json!([{"role": "user", "content": "weather?"}]).to_string()))
        .set("max_new", json!(300))
        .set("temp", json!(1.0))
        .set("top_k", json!(0))
        .set("seed", json!(seed))
        .set("enable_thinking", json!(false))
        .set("return_raw", json!(true))
}

/// On a typed-message wire form the answer held to a schema is one text message: its content-kind token, the JSON,
/// the message end, then the reply's stop (which the raw output spells); the content a reader takes from it validates.
#[test]
fn a_typed_message_answer_held_to_a_schema_is_one_valid_text_message() {
    use data::message_scan::{CONTENT_TEXT, END_MESSAGE};
    let front = typed_front();
    let invs: Vec<Invocation> = (0..8).map(|seed| with_schema(chat_call(30 + seed), bounded_schema())).collect();
    let results = run_batch_scheduled(&mut scheduler(8), &front, &invs, &mut |_, _| {});
    for (i, r) in results.iter().enumerate() {
        let outputs = &r.as_ref().expect("request succeeds").outputs;
        let raw = outputs["raw_output"].as_str().unwrap_or_default();
        let body = raw.strip_prefix(CONTENT_TEXT).and_then(|b| b.strip_suffix("<|endoftext|>")).and_then(|b| b.strip_suffix(END_MESSAGE)).unwrap_or_else(|| panic!("request {i}: not one text message: {raw:?}"));
        assert_eq!(finish(r), "stop", "request {i}: {raw:?}");
        let v: Value = serde_json::from_str(body).unwrap_or_else(|e| panic!("request {i}: {e}: {body}"));
        validates(&v).unwrap_or_else(|why| panic!("request {i}: {why}: {body}"));
        assert_eq!(text(r), body, "request {i}: the reader's content is the answer");
    }
}

/// On a typed-message wire form a forced tool call is one tool-call message naming the function, its `args` of the
/// function's schema.
#[test]
fn a_typed_message_forced_call_is_one_tool_call_message_with_valid_arguments() {
    use data::message_scan::{END_MESSAGE, TOOL_JSON};
    let front = typed_front();
    for seed in 0..4 {
        let call = chat_call(seed).set("tools", json!(weather_tools().to_string())).set("tool_choice", json!(json!({"type": "function", "function": {"name": "get_weather"}}).to_string()));
        let r = &run_batch_scheduled(&mut scheduler(1), &front, &[call], &mut |_, _| {})[0];
        let outputs = &r.as_ref().expect("request succeeds").outputs;
        let raw = outputs["raw_output"].as_str().unwrap_or_default();
        let body = raw.strip_prefix(TOOL_JSON).and_then(|b| b.strip_suffix("<|endoftext|>")).and_then(|b| b.strip_suffix(END_MESSAGE)).unwrap_or_else(|| panic!("not one tool-call message: {raw:?}"));
        let call: Value = serde_json::from_str(body).unwrap_or_else(|e| panic!("{e}: {body}"));
        assert_eq!(call["name"], json!("get_weather"), "{call}");
        assert!(matches!(call["args"]["city"].as_str(), Some("Paris" | "Oslo")), "{call}");
        assert_ne!(finish(r), "tool_choice_unmet", "{outputs:?}");
    }
}
