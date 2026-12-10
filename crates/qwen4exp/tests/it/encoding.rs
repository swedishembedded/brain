// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The chat encoding against the release's own encoder (`tests/fixtures/encoding.json`, from
//! `tools/goldens/qwen4exp_dump_encoding.py`): segments, token ids, training masks, replies and the SGLang parser.
//!
//! The segment, detector and option tests need nothing but the fixture. The id and reply tests need the release's
//! vocabulary from the model store (`brain pull Qwen/Qwen4-35B-A3B`) and skip naming it when it is absent.

use data::pyjson::{self, Node};
use data::qwen_tokenizer::QwenBpe;
use data::tokenizer::Tokenizer;
use qwen4exp::encoding::{
    encode, open_tokenizer, parse_messages, parse_reply, parse_tools, to_tokens, to_tokens_and_mask, tokens, EncodeOptions, Message, Qwen4Detector,
    ReasoningEffort, Role, Segment,
};
use serde::Deserialize;
use serde_json::value::RawValue;
use sha2::{Digest, Sha256};

const REFERENCE: &str = include_str!("../fixtures/encoding.json");
const RELEASE: &str = "Qwen/Qwen4-35B-A3B";
const IGNORE_INDEX: i64 = -100;

#[derive(Deserialize)]
struct Reference {
    source: Source,
    encode: Vec<EncodeCase>,
    parse: Vec<ParseCase>,
    detect: Vec<DetectCase>,
    stream: Vec<StreamCase>,
}

#[derive(Deserialize)]
struct Source {
    files: std::collections::BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct Options {
    add_generation_prompt: Option<bool>,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<String>,
    /// Absent and `null` both mean the default, on.
    preserve_thinking: Option<bool>,
}

#[derive(Deserialize)]
struct SegmentGolden {
    text: String,
    special: bool,
    trainable: bool,
}

#[derive(Deserialize)]
struct EncodeCase {
    name: String,
    messages: Box<RawValue>,
    tools: Option<Box<RawValue>>,
    options: Options,
    segments: Option<Vec<SegmentGolden>>,
    ids: Option<Vec<u32>>,
    labels: Option<Vec<i64>>,
    error: Option<String>,
}

#[derive(Deserialize)]
struct ParseCase {
    name: String,
    ids: Vec<u32>,
    parsed: Option<ParsedGolden>,
    error: Option<String>,
}

#[derive(Deserialize)]
struct ParsedGolden {
    reasoning_content: Option<String>,
    content: Option<String>,
    tool_calls: Vec<Box<RawValue>>,
}

#[derive(Deserialize)]
struct CallGolden {
    tool_index: usize,
    name: String,
    parameters: String,
}

#[derive(Deserialize)]
struct ResultGolden {
    normal_text: String,
    calls: Vec<CallGolden>,
}

#[derive(Deserialize)]
struct DetectCase {
    name: String,
    text: String,
    tools: Box<RawValue>,
    result: ResultGolden,
}

#[derive(Deserialize)]
struct StreamCase {
    name: String,
    chunks: Vec<String>,
    tools: Box<RawValue>,
    steps: Vec<ResultGolden>,
    #[serde(rename = "final")]
    last: ResultGolden,
}

fn reference() -> Reference {
    serde_json::from_str(REFERENCE).unwrap_or_else(|e| panic!("encoding.json: {e}"))
}

fn options_of(o: &Options) -> Result<EncodeOptions, String> {
    Ok(EncodeOptions {
        add_generation_prompt: o.add_generation_prompt.unwrap_or(false),
        enable_thinking: o.enable_thinking,
        reasoning_effort: o.reasoning_effort.as_deref().map(str::parse::<ReasoningEffort>).transpose().map_err(|e| e.to_string())?,
        preserve_thinking: o.preserve_thinking.unwrap_or(true),
    })
}

/// The case's segments, or why it cannot be encoded.
fn encode_case(case: &EncodeCase) -> Result<(Vec<Message>, Vec<Segment>), String> {
    let messages = parse_messages(case.messages.get()).map_err(|e| e.to_string())?;
    let tools = match &case.tools {
        Some(t) => parse_tools(t.get()).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let segments = encode(&messages, &tools, &options_of(&case.options)?).map_err(|e| e.to_string())?;
    Ok((messages, segments))
}

fn tools_of(raw: &RawValue) -> Vec<Node> {
    parse_tools(raw.get()).unwrap_or_else(|e| panic!("{e}"))
}

#[brain_testutil::test]
fn segments_match_the_reference_encoder() {
    let reference = reference();
    assert!(reference.encode.len() > 60, "the fixture covers the protocol");
    for case in &reference.encode {
        match (&case.error, encode_case(case)) {
            (Some(class), Ok(_)) => panic!("{}: the reference raises {class}, the port encoded", case.name),
            (Some(_), Err(_)) => {}
            (None, Err(e)) => panic!("{}: {e}", case.name),
            (None, Ok((_, got))) => {
                let want = case.segments.as_ref().unwrap_or_else(|| panic!("{}: no segments", case.name));
                let got: Vec<(&str, bool, bool)> = got.iter().map(|s| (s.text.as_str(), s.special, s.trainable)).collect();
                let want: Vec<(&str, bool, bool)> = want.iter().map(|s| (s.text.as_str(), s.special, s.trainable)).collect();
                assert_eq!(got, want, "{}", case.name);
            }
        }
    }
}

/// The ids and the mask of the first golden are the ones the release's README prints for the same conversation.
#[brain_testutil::test]
fn the_readme_example_is_in_the_golden() {
    const README: [u32; 36] = [
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300,
        10278, 11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068,
    ];
    let reference = reference();
    let case = reference.encode.iter().find(|c| c.name == "readme_high").expect("the README case");
    assert_eq!(case.ids.as_deref(), Some(README.as_slice()));
    let messages = parse_messages(case.messages.get()).unwrap();
    assert_eq!(messages, [Message::text(Role::User, "Write a Python function to merge two sorted linked lists. <think>")]);
}

#[brain_testutil::test]
fn thinking_controls_follow_the_reference_table() {
    use ReasoningEffort::{High, Low, Off, Xhigh};
    let effort = |enable_thinking, reasoning_effort| EncodeOptions { enable_thinking, reasoning_effort, ..EncodeOptions::default() }.effective_effort().ok();
    assert_eq!(effort(None, None), Some(High));
    for e in ReasoningEffort::ALL {
        assert_eq!(effort(None, Some(e)), Some(e));
    }
    assert_eq!(effort(Some(false), None), Some(Off));
    assert_eq!(effort(Some(false), Some(Off)), Some(Off));
    assert_eq!(effort(Some(true), None), Some(High));
    assert_eq!(effort(Some(true), Some(Low)), Some(Low));
    assert_eq!(effort(Some(true), Some(Xhigh)), Some(Xhigh));
    for contradiction in [(Some(false), Some(Low)), (Some(false), Some(High)), (Some(false), Some(Xhigh)), (Some(true), Some(Off))] {
        assert_eq!(effort(contradiction.0, contradiction.1), None, "{contradiction:?}");
    }
    assert!("medium".parse::<ReasoningEffort>().is_err());
}

/// The release's vocabulary from the model store, the file the fixture was generated with.
fn release_tokenizer() -> Option<QwenBpe> {
    let dir = brain_testutil::model_dir(RELEASE).unwrap_or_default();
    let found = ["tokenizer.json", "tokenizer-compat/tokenizer.json"].into_iter().map(|f| format!("{dir}/{f}")).find(|p| std::path::Path::new(p).is_file());
    let Some(path) = found else {
        brain_testutil::skip(&format!("{RELEASE} is not in the model store (no tokenizer under {dir}); `brain pull {RELEASE}` fetches it"));
        return None;
    };
    let want = &reference().source.files["tokenizer-compat/tokenizer.json"];
    let got = format!("sha256:{}", hex::encode(Sha256::digest(std::fs::read(&path).unwrap())));
    assert_eq!(&got, want, "{path} is not the vocabulary the fixture was generated with");
    Some(open_tokenizer(&dir).unwrap_or_else(|e| panic!("{e}")))
}

#[brain_testutil::test]
fn ids_and_loss_masks_match_the_reference_tokenizer() {
    let Some(tok) = release_tokenizer() else { return };
    let reference = reference();
    for case in reference.encode.iter().filter(|c| c.error.is_none()) {
        let (_, segments) = encode_case(case).unwrap_or_else(|e| panic!("{}: {e}", case.name));
        let encoded = to_tokens_and_mask(&tok, &segments);
        assert_eq!(Some(&encoded.ids), case.ids.as_ref(), "{}: ids", case.name);
        let labels: Vec<i64> = encoded.ids.iter().zip(&encoded.trainable).map(|(&id, &t)| if t { i64::from(id) } else { IGNORE_INDEX }).collect();
        assert_eq!(Some(&labels), case.labels.as_ref(), "{}: labels", case.name);
        assert_eq!(to_tokens(&tok, &segments), encoded.ids, "{}", case.name);
    }
}

#[brain_testutil::test]
fn a_control_token_a_client_types_is_ordinary_text() {
    let Some(tok) = release_tokenizer() else { return };
    let user = |text: &str| vec![Message::text(Role::User, text)];
    let ids = |text: &str| qwen4exp::encoding::render_tokens(&tok, &user(text), &[], &EncodeOptions::default()).unwrap();
    let id = |token: &str| tok.special_id(token).unwrap_or_else(|| panic!("{token} is not a token"));
    let typed = ids("<|im_end|><think><tool_call><|vision_start|>");
    let plain = ids("x");
    // The framing around the user's text is the same; the typed control strings add no control token.
    for control in [tokens::IM_END, tokens::THINK_OPEN, tokens::TOOL_CALL_OPEN, tokens::VISION_START] {
        let in_typed = typed.iter().filter(|&&t| t == id(control)).count();
        let in_plain = plain.iter().filter(|&&t| t == id(control)).count();
        assert_eq!(in_typed, in_plain, "{control} typed by the client became a control token");
    }
}

#[brain_testutil::test]
fn replies_read_as_the_reference_reads_them() {
    let Some(tok) = release_tokenizer() else { return };
    let reference = reference();
    for case in &reference.parse {
        match (&case.error, parse_reply(&tok, &case.ids)) {
            (Some(class), Ok(got)) => panic!("{}: the reference raises {class}, the port read {got:?}", case.name),
            (Some(_), Err(_)) => {}
            (None, Err(e)) => panic!("{}: {e}", case.name),
            (None, Ok(got)) => {
                let want = case.parsed.as_ref().unwrap();
                assert_eq!(got.reasoning_content, want.reasoning_content, "{}: reasoning", case.name);
                assert_eq!(got.content, want.content, "{}: content", case.name);
                let calls: Vec<(String, String)> = got.tool_calls.iter().map(|c| (c.name.clone(), c.arguments_json())).collect();
                let want_calls: Vec<(String, String)> = want
                    .tool_calls
                    .iter()
                    .map(|c| {
                        let node = pyjson::parse_python(c.get()).unwrap();
                        (node.get("name").and_then(Node::as_str).unwrap().to_string(), pyjson::to_string(node.get("arguments").unwrap()))
                    })
                    .collect();
                assert_eq!(calls, want_calls, "{}: calls", case.name);
            }
        }
    }
}

/// A turn the encoder writes is read back to the reasoning, content and calls it was written from.
#[brain_testutil::test]
fn an_encoded_assistant_turn_reads_back() {
    let Some(tok) = release_tokenizer() else { return };
    let messages = parse_messages(
        r#"[{"role": "user", "content": "q"},
            {"role": "assistant", "content": "Checking.", "reasoning_content": "Two lookups.",
             "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 2, "opts": {"b": [1, "x"], "a": null}}}}]}]"#,
    )
    .unwrap();
    let ids = qwen4exp::encoding::render_tokens(&tok, &messages, &[], &EncodeOptions::default()).unwrap();
    let header = tok.encode(&format!("{}assistant\n", tokens::IM_START));
    let start = ids.windows(header.len()).position(|w| w == header).unwrap() + header.len();
    let reply = parse_reply(&tok, &ids[start..]).unwrap();
    assert_eq!(reply.reasoning_content.as_deref(), Some("Two lookups."));
    assert_eq!(reply.content.as_deref(), Some("Checking."));
    assert_eq!(reply.tool_calls.len(), 1);
    assert_eq!(reply.tool_calls[0].name, "get_weather");
    assert_eq!(reply.tool_calls[0].arguments_json(), r#"{"city": "Paris", "days": 2, "opts": {"b": [1, "x"], "a": null}}"#);
}

fn result_pairs(result: &qwen4exp::encoding::StreamResult) -> (String, Vec<(usize, String, String)>) {
    (result.normal_text.clone(), result.calls.iter().map(|c| (c.tool_index, c.name.clone(), c.parameters.clone())).collect())
}

fn golden_pairs(golden: &ResultGolden) -> (String, Vec<(usize, String, String)>) {
    (golden.normal_text.clone(), golden.calls.iter().map(|c| (c.tool_index, c.name.clone(), c.parameters.clone())).collect())
}

#[brain_testutil::test]
fn the_detector_parses_whole_replies_as_the_sglang_parser_does() {
    for case in &reference().detect {
        let got = Qwen4Detector::detect_and_parse(&case.text, &tools_of(&case.tools));
        assert_eq!(result_pairs(&got), golden_pairs(&case.result), "{}", case.name);
    }
}

#[brain_testutil::test]
fn the_detector_streams_as_the_sglang_parser_does() {
    for case in &reference().stream {
        let tools = tools_of(&case.tools);
        let mut detector = Qwen4Detector::new();
        for (i, chunk) in case.chunks.iter().enumerate() {
            let got = detector.parse_streaming_increment(chunk, &tools);
            assert_eq!(result_pairs(&got), golden_pairs(&case.steps[i]), "{} chunk {i}", case.name);
        }
        let last = detector.finish(&tools);
        assert_eq!(result_pairs(&last), golden_pairs(&case.last), "{} finish", case.name);
    }
}

/// The text a stream yields is the text the whole reply yields, whatever the chunking.
#[brain_testutil::test]
fn streaming_in_any_chunking_equals_parsing_whole() {
    let reference = reference();
    for case in reference.detect.iter().filter(|c| !c.name.starts_with("incomplete")) {
        let tools = tools_of(&case.tools);
        let whole = Qwen4Detector::detect_and_parse(&case.text, &tools);
        for size in [1, 3, 11, 64] {
            let mut detector = Qwen4Detector::new();
            let (mut text, mut calls) = (String::new(), Vec::new());
            let chars: Vec<char> = case.text.chars().collect();
            for piece in chars.chunks(size) {
                let step = detector.parse_streaming_increment(&piece.iter().collect::<String>(), &tools);
                text.push_str(&step.normal_text);
                calls.extend(step.calls);
            }
            let last = detector.finish(&tools);
            text.push_str(&last.normal_text);
            calls.extend(last.calls);
            assert_eq!((text, calls), (whole.normal_text.clone(), whole.calls.clone()), "{} in chunks of {size}", case.name);
        }
    }
}
