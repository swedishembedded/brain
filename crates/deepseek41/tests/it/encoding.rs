// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The conversation encoding against the release's own goldens (`tests/fixtures/encoding/test_{input,output}_N`,
//! copied byte for byte from `encoding/tests/`), against the extra conversations of `reference.json` (what
//! `encode_messages` returned for them, `tools/goldens/deepseek41_encoding_reference.py`), and the cases of the
//! release's `test_encoding.py`, each named after the test it ports.

use deepseek41::encoding::tokens::IMAGE;
use deepseek41::encoding::{encode, EncodeOptions, Encoded, Message, ReasoningEffort, Role, ThinkingMode, Tool};
use deepseek41::reply::parse_reply;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::fixture::{golden_input, golden_output, reference};

/// One golden case, as the reference's `load_cases` reads it.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    messages: Vec<Message>,
    #[serde(default)]
    tools: Option<Vec<Tool>>,
    #[serde(default)]
    context: Option<Vec<Message>>,
    #[serde(default)]
    thinking_mode: Option<ThinkingMode>,
    #[serde(default)]
    reasoning_effort: Option<ReasoningEffort>,
}

/// `encode_case(load_cases(file)[0], thinking_mode="chat")`: an object (case-level `tools` go on the first message)
/// or a bare list of messages.
fn encode_case(text: &str) -> Encoded {
    // Parsed from the text (never through `serde_json::Value`, whose maps sort keys the prompt writes in order).
    let mut case = if text.trim_start().starts_with('[') {
        Case { messages: Message::list_from_json(text).unwrap_or_else(|e| panic!("{e}")), tools: None, context: None, thinking_mode: None, reasoning_effort: None }
    } else {
        serde_json::from_str::<Case>(text).unwrap_or_else(|e| panic!("{e}"))
    };
    if let Some(tools) = case.tools.take() {
        case.messages[0].tools = Some(tools);
    }
    let opts = EncodeOptions { mode: case.thinking_mode.unwrap_or_default(), reasoning_effort: case.reasoning_effort.unwrap_or_default(), ..EncodeOptions::default() };
    encode(&case.messages, case.context.as_deref().unwrap_or(&[]), &opts).unwrap_or_else(|e| panic!("{e}"))
}

fn msgs(v: Value) -> Vec<Message> {
    serde_json::from_value(v).unwrap_or_else(|e| panic!("{e}"))
}

fn prompt(messages: Value, opts: &EncodeOptions) -> String {
    encode(&msgs(messages), &[], opts).unwrap_or_else(|e| panic!("{e}")).prompt
}

fn chat() -> EncodeOptions {
    EncodeOptions::default()
}

fn thinking() -> EncodeOptions {
    EncodeOptions { mode: ThinkingMode::Thinking, ..EncodeOptions::default() }
}

const EFFORT: &str = "<｜System｜>Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n";

fn effort(budget: u8) -> String {
    EFFORT.replace("{budget}", &budget.to_string())
}

pub const V41_TOOL_CALL_OUTPUT: &str = concat!(
    "  reason  </think>summary\n\n",
    "<｜DSML｜ calls>\n",
    "<｜DSML｜ invoke name=\"lookup\">\n",
    "<｜DSML｜ parameter name=\"query\" string=\"true\">value</｜DSML｜ parameter>\n",
    "<｜DSML｜ parameter name=\"limit\" string=\"false\">2</｜DSML｜ parameter>\n",
    "</｜DSML｜ invoke>\n",
    "</｜DSML｜ calls><｜end▁of▁sentence｜>",
);

pub fn make_tool() -> Value {
    json!({"type": "function", "function": {"name": "lookup", "description": "Look up a value",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}}}})
}

pub fn make_tool_call_messages() -> Value {
    json!([
        {"role": "user", "content": "question"},
        {"role": "assistant", "reasoning_content": "  reason  ", "content": "summary",
         "tool_calls": [{"type": "function", "function": {"name": "lookup", "arguments": "{\"query\":\"value\",\"limit\":2}"}}]},
    ])
}

/// `make_tool()` as JSON text (key order kept), its name replaced and a namespace (JSON text) on the tool or inside
/// the function.
fn tool_text(name: &str, tool_namespace: Option<&str>, function_namespace: Option<&str>) -> String {
    let tool_ns = tool_namespace.map(|n| format!(r#", "namespace": {n}"#)).unwrap_or_default();
    let fn_ns = function_namespace.map(|n| format!(r#", "namespace": {n}"#)).unwrap_or_default();
    format!(
        r#"{{"type": "function"{tool_ns}, "function": {{"name": "{name}", "description": "Look up a value", "parameters": {{"type": "object", "properties": {{"query": {{"type": "string"}}, "limit": {{"type": "integer"}}}}}}{fn_ns}}}}}"#
    )
}

/// The chat-mode prompt of messages given as JSON text.
fn prompt_text(messages: &str) -> String {
    encode(&Message::list_from_json(messages).unwrap(), &[], &chat()).unwrap_or_else(|e| panic!("{e}")).prompt
}

/// `render_message(index, messages, ...)`: message `index` rendered after the ones before it.
fn render_message(messages: &[Message], index: usize, opts: &EncodeOptions) -> Result<String, String> {
    encode(&messages[index..=index], &messages[..index], opts).map(|e| e.prompt).map_err(|e| e.to_string())
}

// ---- golden fixtures ----

#[brain_testutil::test]
fn test_examples_encoding_golden_outputs() {
    for n in 1..=5 {
        let encoded = encode_case(golden_input(n));
        assert_eq!(encoded.prompt, golden_output(n), "test_output_{n}.txt");
        for slot in &encoded.images {
            assert!(encoded.prompt[slot.at..].starts_with(IMAGE), "case {n}: image offset {}", slot.at);
        }
    }
    let five = encode_case(golden_input(5));
    let urls: Vec<String> = five.images.iter().map(|s| s.record.to_json()).collect();
    assert_eq!(urls, [r#"{"type": "image", "url": "examples/images/carrots.jpeg"}"#, r#"{"type": "image", "url": "examples/images/corn.jpeg"}"#]);
    assert!(five.images.iter().all(|s| s.message == 1 && s.role == Role::User));
}

#[brain_testutil::test]
fn test_examples_v41_output_uses_v41_format_markers() {
    let out1 = golden_output(1);
    assert!(out1.contains("<｜DSML｜ calls>") && out1.contains("<｜DSML｜ invoke name=\"get_weather\">"));
    assert!(!out1.contains("<｜DSML｜tool_calls>"));
    let out5 = golden_output(5);
    assert!(out5.starts_with(&format!("<｜begin▁of▁sentence｜>{}", effort(100))));
    assert_eq!(out5.matches(IMAGE).count(), 2);
}

/// The extra conversations of `reference.json`: the prompt and image records `encode_messages` returned, or that it
/// refused.
#[brain_testutil::test]
fn reference_conversations_encode_as_the_reference_does() {
    #[derive(Deserialize)]
    struct Args {
        messages: Box<serde_json::value::RawValue>,
        #[serde(default)]
        context: Option<Box<serde_json::value::RawValue>>,
        thinking_mode: ThinkingMode,
        #[serde(default)]
        reasoning_effort: Option<Value>,
        #[serde(default)]
        drop_thinking: Option<bool>,
        #[serde(default)]
        add_default_bos_token: Option<bool>,
    }
    #[derive(Deserialize)]
    struct Record {
        name: String,
        args: Args,
        #[serde(default)]
        prompt: Option<String>,
        #[serde(default)]
        images: Option<Vec<Box<serde_json::value::RawValue>>>,
        #[serde(default)]
        error: Option<String>,
    }
    #[derive(Deserialize)]
    struct Doc {
        encode: Vec<Record>,
    }
    // Read from the text: a `serde_json::Value` would sort the keys the prompt writes in order.
    let doc: Doc = serde_json::from_str(reference()).unwrap();
    let records = doc.encode;
    assert!(records.len() >= 20);
    for r in records {
        let run = || -> Result<Encoded, String> {
            let messages = Message::list_from_json(r.args.messages.get())?;
            let context = r.args.context.as_ref().map(|c| Message::list_from_json(c.get())).transpose()?.unwrap_or_default();
            let reasoning_effort = r.args.reasoning_effort.clone().map(serde_json::from_value::<ReasoningEffort>).transpose().map_err(|e| e.to_string())?.unwrap_or_default();
            let opts = EncodeOptions {
                mode: r.args.thinking_mode,
                reasoning_effort,
                drop_thinking: r.args.drop_thinking.unwrap_or(true),
                add_bos: r.args.add_default_bos_token.unwrap_or(true),
            };
            encode(&messages, &context, &opts).map_err(|e| e.to_string())
        };
        match (run(), &r.prompt) {
            (Ok(encoded), Some(expected)) => {
                assert_eq!(&encoded.prompt, expected, "{}", r.name);
                let want: Vec<String> = r.images.unwrap_or_default().iter().map(|raw| data::pyjson::to_string(&data::pyjson::parse_python(raw.get()).unwrap())).collect();
                let got: Vec<String> = encoded.images.iter().map(|s| s.record.to_json()).collect();
                assert_eq!(got, want, "{}: images", r.name);
            }
            (Err(_), None) => assert!(r.error.is_some(), "{}", r.name),
            (Ok(encoded), None) => panic!("{}: the reference refused ({:?}) but brain encoded {:?}", r.name, r.error, encoded.prompt),
            (Err(e), Some(_)) => panic!("{}: brain refused a conversation the reference encodes: {e}", r.name),
        }
    }
}

// ---- vision ----

#[brain_testutil::test]
fn test_v41_renders_images() {
    let encoded = encode(&msgs(json!([{"role": "user", "content": [{"type": "text", "text": "inspect"}, {"type": "image_url", "image_url": {"url": "/unused/image.png"}}]}])), &[], &chat()).unwrap();
    assert_eq!(encoded.prompt, format!("<｜begin▁of▁sentence｜><｜User｜>inspect\n\n{IMAGE}<｜Assistant｜></think>"));
    assert_eq!(encoded.images.len(), 1);
    assert_eq!(encoded.images[0].record.to_json(), r#"{"type": "image", "url": "/unused/image.png"}"#);
    assert_eq!(encoded.images[0].at, "<｜begin▁of▁sentence｜><｜User｜>inspect\n\n".len());
}

#[brain_testutil::test]
fn test_v41_rejects_image_placeholder_in_text() {
    for role in ["user", "tool"] {
        assert!(encode(&msgs(json!([{"role": role, "content": format!("hi {IMAGE}")}])), &[], &chat()).is_err(), "{role}");
    }
    // Beyond the reference: a placeholder reaching the prompt through a tool schema or a tool result's text.
    let schema = json!([{"role": "system", "content": "s", "tools": [{"type": "function", "function": {"name": "f", "description": IMAGE}}]}]);
    assert!(encode(&msgs(schema), &[], &chat()).is_err());
    let result = json!([{"role": "user", "content_blocks": [{"type": "tool_result", "content": IMAGE}]}]);
    assert!(encode(&msgs(result), &[], &chat()).is_err());
}

#[brain_testutil::test]
fn test_v41_tool_result_images_follow_prompt_order() {
    let history = json!([
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "history.png"}}]},
        {"role": "assistant", "tool_calls": (["a", "b"].iter().map(|n| json!({"id": n, "type": "function", "function": {"name": n, "arguments": "{}"}})).collect::<Vec<_>>())},
    ]);
    let results: Vec<Value> = ["b", "a"]
        .iter()
        .map(|n| json!({"type": "tool_result", "tool_use_id": n, "content": [{"type": "text", "text": format!("result {n}")}, {"type": "image_url", "image_url": {"url": format!("{n}.png")}}]}))
        .collect();
    for format in ["content_blocks", "tool_messages", "tool_content_blocks", "context"] {
        let (messages, context) = match format {
            "tool_messages" | "tool_content_blocks" => {
                let field = if format == "tool_content_blocks" { "content_blocks" } else { "content" };
                let mut m = history.as_array().unwrap().clone();
                m.extend(results.iter().map(|b| json!({"role": "tool", "tool_call_id": b["tool_use_id"], field: b["content"]})));
                (Value::Array(m), json!([]))
            }
            "context" => (json!([{"role": "user", "content_blocks": results}]), history.clone()),
            _ => {
                let mut m = history.as_array().unwrap().clone();
                m.push(json!({"role": "user", "content_blocks": results}));
                (Value::Array(m), json!([]))
            }
        };
        let encoded = encode(&msgs(messages), &msgs(context.clone()), &chat()).unwrap_or_else(|e| panic!("{format}: {e}"));
        assert!(
            encoded.prompt.ends_with(&format!(
                "<｜User｜><tool_result>result a\n\n{IMAGE}</tool_result>\n\n<tool_result>result b\n\n{IMAGE}</tool_result><｜Assistant｜></think>"
            )),
            "{format}: {}",
            encoded.prompt
        );
        let urls: Vec<String> = encoded.images.iter().map(|s| s.record.to_json()).collect();
        let expected: Vec<&str> = if context.as_array().unwrap().is_empty() { vec!["history.png", "a.png", "b.png"] } else { vec!["a.png", "b.png"] };
        assert_eq!(urls, expected.iter().map(|u| format!(r#"{{"type": "image", "url": "{u}"}}"#)).collect::<Vec<_>>(), "{format}");
        for slot in &encoded.images {
            assert!(encoded.prompt[slot.at..].starts_with(IMAGE));
        }
        if format.starts_with("tool_") {
            assert_eq!(encoded.images.last().unwrap().role, Role::Tool, "{format}: an image of a tool result names its tool message");
        }
    }
}

// ---- reasoning effort ----

#[brain_testutil::test]
fn test_v41_maps_reasoning_effort_to_1_100_budget() {
    for (effort_json, budget) in [(Value::Null, 75u8), (json!("low"), 50), (json!("high"), 75), (json!("max"), 100), (json!(1), 1), (json!(42), 42), (json!(100), 100)] {
        let e: Option<ReasoningEffort> = serde_json::from_value(effort_json.clone()).unwrap();
        let opts = EncodeOptions { mode: ThinkingMode::Thinking, reasoning_effort: e.unwrap_or_default(), ..EncodeOptions::default() };
        assert_eq!(prompt(json!([{"role": "user", "content": "question"}]), &opts), format!("<｜begin▁of▁sentence｜>{}<｜User｜>question<｜Assistant｜><think>", effort(budget)), "{effort_json}");
    }
}

#[brain_testutil::test]
fn test_v41_only_adds_reasoning_effort_to_first_thinking_message() {
    let messages = msgs(json!([{"role": "system", "content": "system"}, {"role": "user", "content": "question"}]));
    let max = EncodeOptions { mode: ThinkingMode::Thinking, reasoning_effort: ReasoningEffort::MAX, ..EncodeOptions::default() };
    assert!(!render_message(&messages, 1, &max).unwrap().contains("Reasoning Effort:"));
    let chat_max = EncodeOptions { reasoning_effort: ReasoningEffort::MAX, ..EncodeOptions::default() };
    assert!(!render_message(&messages, 0, &chat_max).unwrap().contains("Reasoning Effort:"));
}

#[brain_testutil::test]
fn test_v41_chat_mode_has_no_reasoning_effort_or_system_token() {
    let opts = EncodeOptions { reasoning_effort: ReasoningEffort::MAX, ..EncodeOptions::default() };
    assert_eq!(prompt(json!([{"role": "user", "content": "hello"}]), &opts), "<｜begin▁of▁sentence｜><｜User｜>hello<｜Assistant｜></think>");
}

#[brain_testutil::test]
fn test_v41_rejects_out_of_range_or_unknown_reasoning_effort() {
    for bad in [json!(-1), json!(0), json!(101), json!("medium"), json!(true), json!(false), json!(1.5), json!("75")] {
        assert!(serde_json::from_value::<ReasoningEffort>(bad.clone()).is_err(), "{bad} was accepted");
    }
    // As a flag: a name or the budget's digits.
    assert_eq!("max".parse::<ReasoningEffort>().unwrap().budget(), 100);
    assert_eq!("33".parse::<ReasoningEffort>().unwrap().budget(), 33);
    for bad in ["0", "101", "medium", "-1", "", "7.5"] {
        assert!(bad.parse::<ReasoningEffort>().is_err(), "{bad:?}");
    }
}

// ---- system token ----

#[brain_testutil::test]
fn test_v41_leading_system_message_uses_system_token() {
    assert_eq!(
        prompt(json!([{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "hello"}]), &chat()),
        "<｜begin▁of▁sentence｜><｜System｜>You are a helpful assistant.<｜User｜>hello<｜Assistant｜></think>"
    );
}

#[brain_testutil::test]
fn test_v41_mid_conversation_system_message() {
    let opts = EncodeOptions { mode: ThinkingMode::Thinking, reasoning_effort: ReasoningEffort::new(88).unwrap(), ..EncodeOptions::default() };
    let got = prompt(
        json!([{"role": "system", "content": "sys"}, {"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1", "reasoning_content": "r1"}, {"role": "system", "content": "mid sys"}]),
        &opts,
    );
    assert_eq!(got, format!("<｜begin▁of▁sentence｜>{}sys<｜User｜>q1<｜Assistant｜></think>a1<｜end▁of▁sentence｜><｜System｜>mid sys<｜Assistant｜><think>", effort(88)));
}

// ---- DSML tool tags ----

#[brain_testutil::test]
fn test_v41_tool_instructions_use_spaced_dsml_tags_in_chat_mode() {
    let p = prompt(json!([{"role": "system", "content": "system", "tools": [make_tool()]}, {"role": "user", "content": "question"}]), &chat());
    assert!(p.contains("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>"));
    for v4 in ["<｜DSML｜tool_calls>", "<｜DSML｜invoke", "<｜DSML｜parameter"] {
        assert!(!p.contains(v4));
    }
}

#[brain_testutil::test]
fn test_v41_renders_spaced_dsml_with_v4_assistant_semantics() {
    assert_eq!(render_message(&msgs(make_tool_call_messages()), 1, &thinking()).unwrap(), V41_TOOL_CALL_OUTPUT);
}

#[brain_testutil::test]
fn test_v41_parses_spaced_dsml_roundtrip() {
    let messages = msgs(make_tool_call_messages());
    let parsed = parse_reply(V41_TOOL_CALL_OUTPUT, ThinkingMode::Thinking).unwrap();
    assert_eq!((parsed.reasoning_content.as_str(), parsed.content.as_str()), ("  reason  ", "summary"));
    assert_eq!(parsed.tool_calls[0].name, "lookup");
    assert_eq!(serde_json::from_str::<Value>(&parsed.tool_calls[0].arguments).unwrap(), json!({"query": "value", "limit": 2}));
    assert_eq!(encode(&[parsed.to_message()], &messages[..1], &thinking()).unwrap().prompt, V41_TOOL_CALL_OUTPUT);
}

#[brain_testutil::test]
fn test_v41_parse_rejects_unspaced_v4_dsml() {
    let v4 = V41_TOOL_CALL_OUTPUT.replace("｜DSML｜ calls", "｜DSML｜tool_calls").replace("｜DSML｜ invoke", "｜DSML｜invoke").replace("｜DSML｜ parameter", "｜DSML｜parameter");
    assert!(parse_reply(&v4, ThinkingMode::Thinking).is_err());
}

// ---- tool namespaces ----

#[brain_testutil::test]
fn test_v41_renders_namespaced_tool_schemas() {
    for location in ["tool", "function"] {
        for namespace in [r#""search""#, r#"{"name": "search", "description": "Search tools."}"#] {
            let tool = if location == "tool" { tool_text("lookup", Some(namespace), None) } else { tool_text("lookup", None, Some(namespace)) };
            let p = prompt_text(&format!(r#"[{{"role": "system", "content": "system", "tools": [{tool}]}}]"#));
            let description = if namespace.starts_with('{') { "Search tools.\\nLook up a value" } else { "Look up a value" };
            let schema = format!(r#"{{"name": "search::lookup", "description": "{description}", "parameters": {{"type": "object", "properties": {{"query": {{"type": "string"}}, "limit": {{"type": "integer"}}}}}}}}"#);
            assert!(p.contains(&schema), "{location} {namespace}: {p}");
            assert!(!p.contains("\"namespace\":"));
        }
    }
}

#[brain_testutil::test]
fn test_v41_namespaced_tool_calls_roundtrip() {
    for mode in [ThinkingMode::Chat, ThinkingMode::Thinking] {
        for location in ["tool", "function", "qualified_name"] {
            let mut messages = make_tool_call_messages();
            let call = &mut messages[1]["tool_calls"][0];
            match location {
                "qualified_name" => call["function"]["name"] = json!("search::lookup"),
                "tool" => call["namespace"] = json!("search"),
                _ => call["function"]["namespace"] = json!("search"),
            }
            let messages = msgs(messages);
            let opts = EncodeOptions { mode, ..EncodeOptions::default() };
            let mut expected = V41_TOOL_CALL_OUTPUT.replace("name=\"lookup\"", "name=\"search::lookup\"");
            if mode == ThinkingMode::Chat {
                expected = expected.split_once("</think>").unwrap().1.to_string();
            }
            assert_eq!(render_message(&messages, 1, &opts).unwrap(), expected, "{location} {mode:?}");
            let parsed = parse_reply(&expected, mode).unwrap();
            assert_eq!(parsed.tool_calls.len(), 1);
            let c = &parsed.tool_calls[0];
            assert_eq!((c.name.as_str(), c.namespace.as_deref(), c.arguments.as_str()), ("lookup", Some("search"), r#"{"query": "value", "limit": 2}"#));
            assert_eq!(encode(&[parsed.to_message()], &messages[..1], &opts).unwrap().prompt, expected);
        }
    }
}

#[brain_testutil::test]
fn test_v41_keeps_same_named_tools_in_separate_namespaces() {
    let (mut tools, mut calls) = (Vec::new(), Vec::new());
    for namespace in [None, Some("search"), Some("files")] {
        let mut tool = make_tool();
        let mut call = json!({"type": "function", "function": {"name": "lookup", "arguments": "{\"query\":\"value\"}"}});
        if let Some(ns) = namespace {
            tool["namespace"] = json!({"name": ns});
            call["namespace"] = json!(ns);
        }
        tools.push(tool);
        calls.push(call);
    }
    let messages = msgs(json!([{"role": "system", "content": "system", "tools": tools}, {"role": "user", "content": "question"}, {"role": "assistant", "content": "summary", "tool_calls": calls}]));
    let p = encode(&messages, &[], &chat()).unwrap().prompt;
    for name in ["lookup", "search::lookup", "files::lookup"] {
        assert!(p.contains(&format!("\"name\": \"{name}\"")) && p.contains(&format!("<｜DSML｜ invoke name=\"{name}\">")), "{name}");
    }
    let completion = render_message(&messages, 2, &chat()).unwrap();
    let parsed = parse_reply(&completion, ThinkingMode::Chat).unwrap();
    assert_eq!(parsed.tool_calls.iter().map(|c| c.namespace.as_deref()).collect::<Vec<_>>(), [None, Some("search"), Some("files")]);
    assert!(parsed.tool_calls.iter().all(|c| c.name == "lookup"));
}

#[brain_testutil::test]
fn test_v41_does_not_duplicate_a_qualified_namespace() {
    let tool = tool_text("search::lookup", Some(r#"{"name": "search", "description": "Search tools."}"#), None);
    let p = prompt_text(&format!(r#"[{{"role": "system", "content": "s", "tools": [{tool}]}}]"#));
    assert!(p.contains(r#"{"name": "search::lookup", "description": "Search tools.\nLook up a value""#), "{p}");

    let mut messages = make_tool_call_messages();
    messages[1]["tool_calls"][0]["function"]["name"] = json!("search::lookup");
    messages[1]["tool_calls"][0]["namespace"] = json!("search");
    assert_eq!(render_message(&msgs(messages), 1, &thinking()).unwrap(), V41_TOOL_CALL_OUTPUT.replace("name=\"lookup\"", "name=\"search::lookup\""));
}

#[brain_testutil::test]
fn test_v41_rejects_ambiguous_tool_namespaces() {
    for (name, namespace, error) in [
        ("search::lookup", json!("files"), "Conflicting tool namespaces"),
        ("search::nested::lookup", Value::Null, "Tool name must not contain"),
        ("lookup", json!("search::nested"), "Tool namespace must not contain"),
    ] {
        let mut tool = make_tool();
        tool["function"]["name"] = json!(name);
        tool["namespace"] = namespace.clone();
        let e = encode(&msgs(json!([{"role": "system", "content": "s", "tools": [tool]}])), &[], &chat()).unwrap_err();
        assert!(e.to_string().contains(error), "tools {name}: {e}");

        let mut messages = make_tool_call_messages();
        messages[1]["tool_calls"][0]["function"]["name"] = json!(name);
        messages[1]["tool_calls"][0]["namespace"] = namespace;
        let e = render_message(&msgs(messages), 1, &thinking()).unwrap_err();
        assert!(e.contains(error), "call {name}: {e}");
    }
}

// ---- multi-turn flow ----

#[brain_testutil::test]
fn test_v41_drop_thinking_without_tools() {
    let messages = json!([
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "reasoning_content": "r2", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "value"},
    ]);
    let p = prompt(messages.clone(), &thinking());
    assert!(p.contains("<｜User｜>q1<｜Assistant｜></think>a1<｜end▁of▁sentence｜>"));
    assert!(!p.contains("r1"));
    assert!(p.contains("<think>r2</think>"));
    assert!(p.ends_with("<tool_result>value</tool_result><｜Assistant｜><think>"));

    let mut next = messages.as_array().unwrap().clone();
    next.push(json!({"role": "user", "content": "q3"}));
    let p = prompt(Value::Array(next), &thinking());
    assert!(!p.contains("r2"));
    assert!(p.ends_with("q3<｜Assistant｜><think>"));
}

#[brain_testutil::test]
fn test_merge_tool_messages_creates_tool_result_blocks() {
    let p = prompt(
        json!([{"role": "assistant", "content": "", "tool_calls": []}, {"role": "tool", "tool_call_id": "a", "content": "r1"}, {"role": "tool", "tool_call_id": "b", "content": "r2"}]),
        &chat(),
    );
    assert_eq!(p, "<｜begin▁of▁sentence｜><｜end▁of▁sentence｜><｜User｜><tool_result>r1</tool_result>\n\n<tool_result>r2</tool_result><｜Assistant｜></think>");
}

#[brain_testutil::test]
fn test_v41_task_sp_token() {
    let p = prompt(json!([{"role": "user", "content": "classify me", "task": "query"}]), &chat());
    assert!(p.ends_with("classify me<｜query｜>") && !p.contains("<｜Assistant｜>"));
}

/// Input is refused at the boundary: an unknown field, role or task, an image with no source.
#[brain_testutil::test]
fn malformed_messages_are_refused_naming_the_problem() {
    assert!(Message::list_from_json(r#"[{"role": "user", "content": "x", "colour": 1}]"#).is_err());
    assert!(Message::list_from_json(r#"[{"role": "developer", "content": "x"}]"#).is_err());
    assert!(Message::list_from_json(r#"[{"role": "user", "content": "x", "task": "summarize"}]"#).is_err());
    let e = encode(&msgs(json!([{"role": "user", "content": "ok"}, {"role": "user", "content": [{"type": "image_url", "image_url": {}}]}])), &[], &chat()).unwrap_err();
    assert!(e.to_string().starts_with("messages[1]"), "{e}");
    let e = encode(&msgs(json!([{"role": "assistant", "content": [{"type": "tool_result", "content": "x"}]}])), &[], &chat()).unwrap_err();
    assert!(e.to_string().contains("text and images only"), "{e}");
    assert!(ThinkingMode::Chat == "chat".parse::<ThinkingMode>().unwrap() && "reasoning".parse::<ThinkingMode>().is_err());
}
