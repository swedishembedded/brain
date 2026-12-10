// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The text-level tool-call parser of the release's SGLang integration (`qwen4_detector.py`), whole and streaming.
//!
//! Unlike [`super::parse_reply`] it reads decoded text, so it serves a stream of text deltas: text before the first
//! `<tool_call>` is normal text (the last few characters of a delta that could begin the marker are held back until
//! the next delta shows what they are), and each call is reported once, complete. Parameter values are converted by
//! the declared JSON-Schema type of the parameter: `75001` stays a string where the schema says `string` and becomes
//! an integer where it says `integer`; where the declared type is missing or the value does not fit it, the value is
//! the JSON it parses as, else its text.

use data::pyjson::{self, Node};

use super::markup::{group, CALLS, PARAMETERS};
use super::tokens::TOOL_CALL_OPEN;

/// One complete call: its position in the reply, the function and the arguments as a JSON object's text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCallItem {
    pub tool_index: usize,
    pub name: String,
    pub parameters: String,
}

/// What one step of parsing yields.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamResult {
    pub normal_text: String,
    pub calls: Vec<ToolCallItem>,
    /// Set by [`Qwen4Detector::finish`] when the stream ended inside a call that never closed (the reference logs a
    /// warning); the text of that call is dropped.
    pub truncated_call: bool,
}

/// The type a parameter schema declares, as the reference infers it (`_schema_type`).
fn schema_type(schema: &Node) -> Option<String> {
    if !matches!(schema, Node::Obj(_)) {
        return None;
    }
    match schema.get("type") {
        Some(Node::Str(kind)) => return Some(kind.to_lowercase()),
        Some(Node::Arr(kinds)) => {
            let named = kinds.iter().find(|k| !matches!(k, Node::Str(s) if s == "null"));
            return Some(named.map_or_else(|| "null".to_string(), as_lower));
        }
        _ => {}
    }
    for union in ["anyOf", "oneOf"] {
        if let Some(Node::Arr(choices)) = schema.get(union) {
            return choices.iter().filter_map(schema_type).find(|t| t != "null");
        }
    }
    if schema.get("properties").is_some() {
        return Some("object".into());
    }
    if schema.get("items").is_some() {
        return Some("array".into());
    }
    if let Some(Node::Arr(values)) = schema.get("enum") {
        let values: Vec<&Node> = values.iter().filter(|v| !matches!(v, Node::Null)).collect();
        if values.is_empty() {
            return Some("null".into());
        }
        if values.iter().all(|v| matches!(v, Node::Str(_))) {
            return Some("string".into());
        }
        if values.iter().all(|v| matches!(v, Node::Bool(_))) {
            return Some("boolean".into());
        }
        if values.iter().all(|v| is_int(v)) {
            return Some("integer".into());
        }
        if values.iter().all(|v| matches!(v, Node::Num(_))) {
            return Some("number".into());
        }
    }
    None
}

fn as_lower(node: &Node) -> String {
    match node {
        Node::Str(s) => s.to_lowercase(),
        other => pyjson::to_string(other).to_lowercase(),
    }
}

/// A number written as an integer (Python `int`, as `json.loads` gives it).
fn is_int(node: &Node) -> bool {
    matches!(node, Node::Num(n) if n.strip_prefix('-').unwrap_or(n).bytes().all(|b| b.is_ascii_digit()))
}

/// `_decode_value`: the value of a parameter given its schema.
fn decode_value(raw: &str, schema: Option<&Node>) -> Node {
    let kind = schema.and_then(schema_type);
    if kind.as_deref() == Some("string") {
        return Node::Str(raw.to_string());
    }
    let Ok(value) = pyjson::parse_python(raw) else { return Node::Str(raw.to_string()) };
    let fits = |ok: bool| if ok { value.clone() } else { Node::Str(raw.to_string()) };
    match kind.as_deref() {
        Some("integer") => match &value {
            _ if is_int(&value) => value,
            Node::Num(n) => match n.parse::<f64>() {
                // A float with no fraction is the integer it spells; the exact digits of its value.
                Ok(f) if f.is_finite() && f.fract() == 0.0 => Node::Num(format!("{f:.0}")),
                _ => Node::Str(raw.to_string()),
            },
            _ => Node::Str(raw.to_string()),
        },
        Some("number") => fits(matches!(value, Node::Num(_))),
        Some("boolean") => fits(matches!(value, Node::Bool(_))),
        Some("object") => fits(matches!(value, Node::Obj(_))),
        Some("array") => fits(matches!(value, Node::Arr(_))),
        Some("null") => fits(matches!(value, Node::Null)),
        _ => value,
    }
}

/// The declared parameter schemas of function `name` (`_properties`): from the first function tool of that name.
fn properties<'a>(name: &str, tools: &'a [Node]) -> Option<&'a Node> {
    let tool = tools.iter().find(|t| {
        t.get("type").and_then(Node::as_str) == Some("function") && t.get("function").and_then(|f| f.get("name")).and_then(Node::as_str) == Some(name)
    })?;
    tool.get("function")?.get("parameters")?.get("properties").filter(|p| matches!(p, Node::Obj(_)))
}

/// `_decode_call`: a complete call, or `None` when its name is empty.
fn decode_call(name: &str, body: &str, tools: &[Node]) -> Option<(String, Vec<(String, Node)>)> {
    let body = body.replace("\r\n", "\n");
    let name = super::pystr::strip(name);
    if name.is_empty() {
        return None;
    }
    let schemas = properties(name, tools);
    let mut arguments = Node::Obj(Vec::new());
    for found in PARAMETERS.captures_iter(body.as_str()).flatten() {
        let key = group(&found, "key");
        arguments.set(key, decode_value(group(&found, "value"), schemas.and_then(|s| s.get(key))));
    }
    let Node::Obj(fields) = arguments else { return None };
    Some((name.to_string(), fields))
}

/// Every complete call in `text`, in order.
fn calls(text: &str, tools: &[Node]) -> Vec<(String, String)> {
    CALLS.captures_iter(text)
        .flatten()
        .filter_map(|found| decode_call(group(&found, "name"), group(&found, "body"), tools))
        .map(|(name, fields)| (name, pyjson::to_string(&Node::Obj(fields))))
        .collect()
}

/// How many bytes at the end of `text` are a proper prefix of `<tool_call>`.
fn partial_open_suffix(text: &str) -> usize {
    let bytes = text.as_bytes();
    (1..TOOL_CALL_OPEN.len().min(bytes.len() + 1)).rev().find(|&size| TOOL_CALL_OPEN.as_bytes().starts_with(&bytes[bytes.len() - size..])).unwrap_or(0)
}

/// Streaming and whole-text parser of a Qwen4 reply's text (`Qwen4Detector`).
#[derive(Debug, Default)]
pub struct Qwen4Detector {
    buffer: String,
    /// Bytes of `buffer` already returned as normal text.
    normal_pos: usize,
    /// Calls already returned.
    emitted: usize,
}

impl Qwen4Detector {
    pub fn new() -> Qwen4Detector {
        Qwen4Detector::default()
    }

    pub fn has_tool_call(text: &str) -> bool {
        text.contains(TOOL_CALL_OPEN)
    }

    /// The whole reply at once: the text before the first call, and every complete call.
    pub fn detect_and_parse(text: &str, tools: &[Node]) -> StreamResult {
        let Some(open) = text.find(TOOL_CALL_OPEN) else {
            return StreamResult { normal_text: text.to_string(), ..StreamResult::default() };
        };
        let calls = calls(text, tools)
            .into_iter()
            .enumerate()
            .map(|(tool_index, (name, parameters))| ToolCallItem { tool_index, name, parameters })
            .collect();
        StreamResult { normal_text: text[..open].to_string(), calls, truncated_call: false }
    }

    /// The text up to `limit` not yet returned (up to the end less a possible start of the marker when `None`).
    fn normal(&mut self, limit: Option<usize>) -> String {
        let limit = limit.unwrap_or_else(|| self.buffer.len() - partial_open_suffix(&self.buffer));
        if limit <= self.normal_pos {
            return String::new();
        }
        let text = self.buffer[self.normal_pos..limit].to_string();
        self.normal_pos = limit;
        text
    }

    /// Feed the next delta of the reply's text: the normal text it completes and the calls it completes.
    pub fn parse_streaming_increment(&mut self, new_text: &str, tools: &[Node]) -> StreamResult {
        self.buffer.push_str(new_text);
        let Some(open) = self.buffer.find(TOOL_CALL_OPEN) else {
            return StreamResult { normal_text: self.normal(None), ..StreamResult::default() };
        };
        let normal_text = self.normal(Some(open));
        let parsed = calls(&self.buffer[open..], tools);
        let fresh: Vec<ToolCallItem> = parsed
            .into_iter()
            .enumerate()
            .skip(self.emitted)
            .map(|(tool_index, (name, parameters))| ToolCallItem { tool_index, name, parameters })
            .collect();
        self.emitted += fresh.len();
        StreamResult { normal_text, calls: fresh, truncated_call: false }
    }

    /// The stream is over: release the held-back text, and report a call that never closed.
    pub fn finish(&mut self, tools: &[Node]) -> StreamResult {
        let mut result = self.parse_streaming_increment("", tools);
        match self.buffer.rfind(TOOL_CALL_OPEN) {
            None => {
                result.normal_text.push_str(&self.buffer[self.normal_pos..]);
                self.normal_pos = self.buffer.len();
            }
            Some(last_open) => {
                let last_close = CALLS.find_iter(&self.buffer).flatten().map(|m| m.end()).max();
                result.truncated_call = last_close.is_none_or(|end| last_open > end);
            }
        }
        result
    }
}
