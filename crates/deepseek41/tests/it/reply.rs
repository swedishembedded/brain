// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Replies read back: the strict reader against the reference parser's verdicts (`reference.json`), round trips
//! through the encoder on random conversations, the streaming reader's chunk invariance, and malformed output that
//! never panics.

use data::message_scan::Piece;
use data::pyjson;
use data::qwen_chat::{ChatEvent, ScanAnomaly};
use data::rng::Lcg;
use deepseek41::encoding::{encode, EncodeOptions, Message, ThinkingMode};
use deepseek41::reply::{parse_reply, scanner, ReplyError};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::encoding::V41_TOOL_CALL_OUTPUT;
use crate::fixture::reference;

/// Every completion of `reference.json`: what the reference parsed, the strict reader parses the same; what it
/// refused, the strict reader refuses. One documented exception: a block cut after a complete parameter line.
#[brain_testutil::test]
fn the_strict_reader_agrees_with_the_reference_parser() {
    #[derive(Deserialize)]
    struct Record {
        name: String,
        text: String,
        thinking_mode: ThinkingMode,
        #[serde(default)]
        parsed: Option<Value>,
        #[serde(default)]
        error: Option<String>,
    }
    let doc: Value = serde_json::from_str(reference()).unwrap();
    let records: Vec<Record> = serde_json::from_value(doc["parse"].clone()).unwrap();
    assert!(records.len() >= 20);
    for r in records {
        let got = parse_reply(&r.text, r.thinking_mode);
        if r.name == "truncated_after_param" {
            assert!(r.parsed.is_some(), "the reference's quirk is still in the fixture");
            assert_eq!(got, Err(ReplyError::Malformed(ScanAnomaly::UnfinishedCallBlock)), "brain refuses a cut block");
            continue;
        }
        match (got, r.parsed) {
            (Ok(reply), Some(want)) => {
                assert_eq!(reply.content, want["content"], "{}", r.name);
                assert_eq!(reply.reasoning_content, want["reasoning_content"], "{}", r.name);
                let calls: Vec<Value> = reply
                    .tool_calls
                    .iter()
                    .map(|c| {
                        let mut v = json!({"type": "function", "function": {"name": c.name, "arguments": c.arguments}});
                        if let Some(ns) = &c.namespace {
                            v["namespace"] = json!(ns);
                        }
                        v
                    })
                    .collect();
                assert_eq!(Value::Array(calls), want["tool_calls"], "{}", r.name);
            }
            (Err(_), None) => assert!(r.error.is_some()),
            (Ok(reply), None) => panic!("{}: the reference refused ({:?}), brain read {reply:?}", r.name, r.error),
            (Err(e), Some(want)) => panic!("{}: brain refused ({e}) what the reference read as {want}", r.name),
        }
    }
}

/// The streaming reader reads a reference reply into the events serving sends.
#[brain_testutil::test]
fn the_streaming_reader_reads_a_reply_into_events() {
    let mut s = scanner(ThinkingMode::Thinking);
    let mut events = Vec::new();
    s.push(V41_TOOL_CALL_OUTPUT, &mut events);
    s.finish(&mut events);
    assert_eq!((s.reasoning(), s.content()), ("  reason  ", "summary"));
    assert_eq!(s.tool_calls().len(), 1);
    assert_eq!((s.tool_calls()[0].name.as_str(), s.tool_calls()[0].arguments.as_str()), ("lookup", r#"{"query": "value", "limit": 2}"#));
    assert!(s.anomalies().is_empty());
    assert!(events.iter().any(|e| matches!(e, ChatEvent::ToolCallStart { name, .. } if name == "lookup")));
    let spans: Vec<&str> = s.reasoning_spans().iter().map(|r| &V41_TOOL_CALL_OUTPUT[r.clone()]).collect();
    assert_eq!(spans, ["  reason  "]);
}

const ALPHABET: &[&str] = &["a", "b", " ", "\n", "\"", "\\", "<", ">", "/", "é", "中", "{", "}", ":", ",", "0", "=", "\t"];

fn text(rng: &mut Lcg, max: u32) -> String {
    let n = rng.next_u32() % (max + 1);
    (0..n).map(|_| ALPHABET[(rng.next_u32() as usize) % ALPHABET.len()]).collect()
}

fn value(rng: &mut Lcg) -> Value {
    match rng.next_u32() % 6 {
        0 => json!(rng.next_u32() % 1000),
        1 => json!(f64::from(rng.signed()) * 100.0),
        2 => json!([text(rng, 4), rng.next_u32().is_multiple_of(2), null]),
        3 => json!({"k": text(rng, 3), "n": {"m": 1}}),
        _ => json!(text(rng, 12)),
    }
}

/// A random conversation ending in an assistant turn with reasoning, content and calls.
fn conversation(rng: &mut Lcg) -> (Vec<Message>, Value) {
    let mut turns = vec![json!({"role": "system", "content": text(rng, 20)})];
    for _ in 0..rng.next_u32() % 3 {
        turns.push(json!({"role": "user", "content": text(rng, 20)}));
        turns.push(json!({"role": "assistant", "content": text(rng, 20), "reasoning_content": text(rng, 20)}));
    }
    turns.push(json!({"role": "user", "content": text(rng, 20)}));
    let calls: Vec<Value> = (0..rng.next_u32() % 3)
        .map(|i| {
            let mut args = serde_json::Map::new();
            for j in 0..rng.next_u32() % 4 {
                args.insert(format!("p{j}_{}", ["x", "y"][(rng.next_u32() % 2) as usize]), value(rng));
            }
            let name = if rng.next_u32().is_multiple_of(3) { format!("ns::f{i}") } else { format!("f{i}") };
            json!({"type": "function", "function": {"name": name, "arguments": Value::Object(args).to_string()}})
        })
        .collect();
    let last = json!({"role": "assistant", "content": text(rng, 30), "reasoning_content": text(rng, 30), "tool_calls": calls});
    turns.push(last.clone());
    (serde_json::from_value(Value::Array(turns)).unwrap(), last)
}

/// Encode a conversation; the text the last assistant turn adds to the prompt is a reply, and reading it back gives
/// that turn (its arguments as `json.dumps` writes them), in both modes and through the streaming reader in any
/// chunking.
#[brain_testutil::test]
fn replies_round_trip_through_the_encoder() {
    let seed = data::rng::random_seed();
    let mut rng = Lcg::new(seed);
    for case in 0..300 {
        let (messages, last) = conversation(&mut rng);
        for mode in [ThinkingMode::Chat, ThinkingMode::Thinking] {
            let opts = EncodeOptions { mode, ..EncodeOptions::default() };
            let with = encode(&messages, &[], &opts).unwrap_or_else(|e| panic!("seed {seed} case {case}: {e}")).prompt;
            let without = encode(&messages[..messages.len() - 1], &[], &opts).unwrap().prompt;
            let reply = with.strip_prefix(&without).unwrap_or_else(|| panic!("seed {seed} case {case}: the prompt without the reply is not a prefix"));
            let parsed = parse_reply(reply, mode).unwrap_or_else(|e| panic!("seed {seed} case {case} {mode:?}: {e}\n{reply:?}"));
            assert_eq!(parsed.content, last["content"], "seed {seed} case {case}");
            if mode == ThinkingMode::Thinking {
                assert_eq!(parsed.reasoning_content, last["reasoning_content"], "seed {seed} case {case}");
            }
            let want: Vec<(String, String)> = last["tool_calls"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| {
                    let args = pyjson::to_string(&pyjson::parse_python(c["function"]["arguments"].as_str().unwrap()).unwrap());
                    (c["function"]["name"].as_str().unwrap().to_string(), args)
                })
                .collect();
            let got: Vec<(String, String)> = parsed.tool_calls.iter().map(|c| (c.namespace.as_ref().map_or(c.name.clone(), |ns| format!("{ns}::{}", c.name)), c.arguments.clone())).collect();
            assert_eq!(got, want, "seed {seed} case {case}");
            // The parsed reply encodes back to the same text.
            let again = encode(&[parsed.to_message()], &messages[..messages.len() - 1], &opts).unwrap().prompt;
            assert_eq!(again, reply, "seed {seed} case {case}");
            // Streaming, in a random chunking, reads the same.
            let streamed = stream(reply, mode, 1 + (rng.next_u32() % 9) as usize);
            assert_eq!(streamed, stream(reply, mode, reply.len().max(1)), "seed {seed} case {case}");
            assert!(streamed.3.is_empty(), "seed {seed} case {case}: {:?}", streamed.3);
        }
    }
}

type Read = (String, String, Vec<(String, String)>, Vec<ScanAnomaly>);

fn stream(text: &str, mode: ThinkingMode, chunk: usize) -> Read {
    let mut s = scanner(mode);
    let mut events = Vec::new();
    let mut at = 0;
    while at < text.len() {
        let mut end = (at + chunk).min(text.len());
        while !text.is_char_boundary(end) {
            end += 1;
        }
        s.push(&text[at..end], &mut events);
        at = end;
    }
    s.finish(&mut events);
    let calls = s.tool_calls().iter().map(|c| (c.name.clone(), c.arguments.clone())).collect();
    (s.content().to_string(), s.reasoning().to_string(), calls, s.anomalies().to_vec())
}

/// Random concatenations of the grammar's own fragments: no input panics, chunking never changes the reading, every
/// byte the reader keeps is accounted for, and the strict reader refuses exactly what the streaming one flags.
#[brain_testutil::test]
fn malformed_replies_never_panic_and_read_the_same_in_any_chunking() {
    const PIECES: &[&str] = &[
        "\n\n<｜DSML｜ calls",
        ">\n",
        ">",
        "\n",
        "<｜DSML｜ invoke",
        " name=\"f\">\n",
        " name=\"",
        "\" string=\"true\">",
        "\" string=\"false\">",
        "<｜DSML｜ parameter",
        "</｜DSML｜ parameter",
        "</｜DSML｜ invoke",
        "</｜DSML｜ calls>",
        "</think>",
        "<｜end▁of▁sentence｜>",
        "x",
        "é",
        "1",
        "<",
        "｜DSML｜",
    ];
    let seed = data::rng::random_seed();
    let mut rng = Lcg::new(seed);
    for case in 0..3000 {
        let n = rng.next_u32() % 24;
        let text: String = (0..n).map(|_| PIECES[(rng.next_u32() as usize) % PIECES.len()]).collect();
        for mode in [ThinkingMode::Chat, ThinkingMode::Thinking] {
            let whole = stream(&text, mode, text.len().max(1));
            for chunk in [1, 2, 5] {
                assert_eq!(stream(&text, mode, chunk), whole, "seed {seed} case {case} chunk {chunk}: {text:?}");
            }
            let strict = parse_reply(&text, mode);
            let flagged = whole.3.iter().any(|a| *a != ScanAnomaly::UnparsedArgumentValue);
            if flagged {
                assert!(strict.is_err(), "seed {seed} case {case}: flagged {:?} yet parsed: {text:?}", whole.3);
            }
        }
    }
}

/// The reader holds no more than the reply: a long unterminated block is buffered once and read in linear time.
#[brain_testutil::test]
fn a_long_unterminated_block_is_read_in_linear_time() {
    let mut s = scanner(ThinkingMode::Chat);
    let mut events = Vec::new();
    s.push("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"k\" string=\"true\">", &mut events);
    let start = std::time::Instant::now();
    for _ in 0..200_000 {
        s.push("value text ", &mut events);
    }
    s.finish(&mut events);
    assert!(start.elapsed().as_secs() < 20, "quadratic rescanning");
    assert_eq!(s.anomalies(), [ScanAnomaly::UnfinishedCallBlock]);
    assert!(s.tool_calls().is_empty() && s.content().len() > 2_000_000);
}

/// Pieces the DSML reader emits carry reasoning offsets into the generated text.
#[brain_testutil::test]
fn reasoning_offsets_point_into_the_text() {
    let text = "abc</think>x<｜end▁of▁sentence｜>";
    let mut r = data::dsml_scan::DsmlScanner::new(true);
    let mut pieces = Vec::new();
    for c in text.chars() {
        r.push(&c.to_string(), &mut pieces);
    }
    r.finish(&mut pieces);
    let spans: Vec<(usize, String)> = pieces.iter().filter_map(|p| if let Piece::Reasoning { text, at } = p { Some((*at, text.clone())) } else { None }).collect();
    let joined: String = spans.iter().map(|(_, t)| t.as_str()).collect();
    assert_eq!(joined, "abc");
    assert!(spans.iter().all(|(at, t)| &text[*at..*at + t.len()] == t));
    assert!(r.saw_end_of_sentence() && !r.saw_block());
}
