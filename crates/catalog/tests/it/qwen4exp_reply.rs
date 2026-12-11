// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for reading model replies exactly as the model's release reads them for its
// clients. If your team needs expertise in model serving then you can procure our services by sending an email to
// info@swedishembedded.com.

//! The reply reader of the served Qwen4 chat path against the release's own parser: every reply of
//! `crates/qwen4exp/tests/fixtures/encoding.json` (from the release's SGLang detector and `parse_assistant_response_ids`)
//! is read by the scanner the scheduler streams through and must give the reasoning, content and calls the release reads.
//! Arguments are compared as JSON values: the release prints a repeated parameter once at its first position and the
//! scanner prints every occurrence, which any JSON reader resolves to the same last value.
//!
//! Two malformed replies are read differently on purpose, and pinned as such: text between two calls is kept as content
//! (the release drops it; the scanner reports it with an anomaly instead of losing model output), and a literal think
//! tag inside the answer opens reasoning (the release sees the control token only at the start of the reply).

use data::qwen_chat::{ChatEvent, ChatScanner, TemplateFlavor};
use data::qwen_tokenizer::QwenBpe;
use data::tokenizer::Tokenizer;
use qwen4exp::encoding::{parse_reply, tokens};
use data::pyjson::{self, Node};
use serde::Deserialize;
use serde_json::Value;

const REFERENCE: &str = include_str!("../../../qwen4exp/tests/fixtures/encoding.json");

#[derive(Deserialize)]
struct Reference {
    parse: Vec<ParseCase>,
}

#[derive(Deserialize)]
struct ParseCase {
    name: String,
    ids: Vec<u32>,
    error: Option<String>,
}

/// What a scanner read: reasoning, content and the calls as (name, arguments).
type Read = (String, String, Vec<(String, Value)>);

fn vocabulary() -> Option<QwenBpe> {
    let path = brain_testutil::testdata_path("qwen4exp/slice4/tokenizer.json");
    if !path.is_file() {
        brain_testutil::skip(&format!("{} is absent (scripts/data/fetch-testdata.sh)", path.display()));
        return None;
    }
    Some(QwenBpe::from_file(path.to_str().unwrap()).unwrap_or_else(|e| panic!("{e}")))
}

/// The served reader over `text` fed in pieces of `piece` characters (`usize::MAX`: whole), as the scheduler feeds it.
fn serve_read(text: &str, thinking: bool, piece: usize) -> Read {
    let mut scan = ChatScanner::with_flavor(thinking, TemplateFlavor::Qwen38);
    let mut events: Vec<ChatEvent> = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    for chunk in chars.chunks(piece.min(chars.len().max(1))) {
        scan.push(&chunk.iter().collect::<String>(), &mut events);
    }
    scan.finish(&mut events);
    let calls = scan.tool_calls().iter().map(|c| (c.name.clone(), serde_json::from_str(&c.arguments).unwrap_or_else(|e| panic!("{}: {e}", c.arguments)))).collect();
    (scan.reasoning().to_string(), scan.content().to_string(), calls)
}

#[test]
fn the_served_reader_agrees_with_the_release_on_every_well_formed_fixture_reply() {
    let Some(tok) = vocabulary() else { return };
    let reference: Reference = serde_json::from_str(REFERENCE).unwrap();
    let open = tok.special_id(tokens::THINK_OPEN).unwrap();
    let end = tok.special_id(tokens::IM_END).unwrap();
    let mut compared = 0;
    for case in reference.parse.iter().filter(|c| c.error.is_none()) {
        let want = parse_reply(&tok, &case.ids).unwrap_or_else(|e| panic!("{}: {e}", case.name));
        // The generation prompt opens the think block, so a generated reply continues inside it.
        let (thinking, body) = match case.ids.split_first() {
            Some((&first, rest)) if first == open => (true, rest),
            _ => (false, &case.ids[..]),
        };
        let text = tok.decode(&body[..body.iter().position(|&i| i == end).unwrap_or(body.len())]);
        let want_calls: Vec<(String, Value)> = want
            .tool_calls
            .iter()
            .map(|c| (c.name.clone(), serde_json::from_str(&pyjson::to_string(&Node::Obj(c.arguments.clone()))).unwrap()))
            .collect();
        let whole = serve_read(&text, thinking, usize::MAX);
        if matches!(case.name.as_str(), "text_between_calls_is_dropped" | "think_in_the_middle_is_content") {
            assert_eq!(whole.2, want_calls, "{}: calls", case.name);
            assert_ne!((whole.0.as_str(), whole.1.as_str()), (want.reasoning_content.as_deref().unwrap_or(""), want.content.as_deref().unwrap_or("")), "{}: now agrees, drop it from the list", case.name);
            continue;
        }
        compared += 1;
        assert_eq!(whole.0, want.reasoning_content.unwrap_or_default(), "{}: reasoning", case.name);
        assert_eq!(whole.1, want.content.unwrap_or_default(), "{}: content", case.name);
        assert_eq!(whole.2, want_calls, "{}: calls", case.name);
        for piece in [1, 7] {
            assert_eq!(serve_read(&text, thinking, piece), whole, "{}: streamed in pieces of {piece}", case.name);
        }
    }
    assert!(compared >= 15, "{compared} replies compared");
}
