// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! A generated reply, as token ids, read back into reasoning, content and tool calls: the reference's
//! `parse_assistant_response_ids`.
//!
//! Boundaries are control-token ids, never text: `<think>` and `</think>` bound the reasoning, `<tool_call>` and
//! `</tool_call>` each call, `<|im_end|>` the reply. What lies between is decoded (`QwenBpe::decode`) and read as
//! the function/parameter markup the protocol writes. A reply the reference refuses (a think or call block that
//! never closes, markup that is not a function call) is an error here.

use data::pyjson::{self, Node};
use data::qwen_tokenizer::QwenBpe;
use data::tokenizer::Tokenizer;

use super::markup::{group, PARAMETERS, WHOLE_CALL};
use super::tokens::{IM_END, THINK_CLOSE, THINK_OPEN, TOOL_CALL_CLOSE, TOOL_CALL_OPEN};

/// Why a reply could not be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplyError(String);

impl std::fmt::Display for ReplyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "qwen4exp reply: {}", self.0)
    }
}

impl std::error::Error for ReplyError {}

fn refuse<T>(message: impl Into<String>) -> Result<T, ReplyError> {
    Err(ReplyError(message.into()))
}

/// One call of a reply.
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedCall {
    pub name: String,
    /// The parameters in written order. A value that is JSON (`2`, `true`, `{"a": 1}`, `"x"`) is the parsed value, any
    /// other text stays the string it is; a repeated name keeps its first position and its last value.
    pub arguments: Vec<(String, Node)>,
}

impl ParsedCall {
    /// The arguments as the JSON text of an object (`json.dumps(arguments, ensure_ascii=False)`).
    pub fn arguments_json(&self) -> String {
        pyjson::to_string(&Node::Obj(self.arguments.clone()))
    }
}

/// A reply read strictly.
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedReply {
    /// The text of a leading think block (empty for `<think></think>`); `None` when the reply has none.
    pub reasoning_content: Option<String>,
    /// The text before the first call, `None` when there is none.
    pub content: Option<String>,
    pub tool_calls: Vec<ParsedCall>,
}

/// The ids the protocol's control tokens have in this vocabulary.
struct Controls {
    think_open: u32,
    think_close: u32,
    call_open: u32,
    call_close: u32,
    im_end: u32,
}

impl Controls {
    fn of(tok: &QwenBpe) -> Result<Controls, ReplyError> {
        let id = |tag: &str| tok.special_id(tag).map_or_else(|| refuse(format!("{tag:?} must encode to one control token id")), Ok);
        let controls = Controls {
            think_open: id(THINK_OPEN)?,
            think_close: id(THINK_CLOSE)?,
            call_open: id(TOOL_CALL_OPEN)?,
            call_close: id(TOOL_CALL_CLOSE)?,
            im_end: id(IM_END)?,
        };
        let all = [controls.think_open, controls.think_close, controls.call_open, controls.call_close, controls.im_end];
        if (1..all.len()).any(|i| all[..i].contains(&all[i])) {
            return refuse("protocol control token ids must be distinct");
        }
        Ok(controls)
    }
}

/// The parameters of a call body: each value is JSON when it parses as JSON (`json.loads`), else its text.
fn parameters(body: &str) -> Result<Vec<(String, Node)>, ReplyError> {
    let mut args = Node::Obj(Vec::new());
    for found in PARAMETERS.captures_iter(body) {
        let found = found.map_err(|e| ReplyError(format!("parameter markup: {e}")))?;
        let value = group(&found, "value");
        args.set(group(&found, "key"), pyjson::parse_python(value).unwrap_or_else(|_| Node::Str(value.to_string())));
    }
    match args {
        Node::Obj(fields) => Ok(fields),
        _ => unreachable!("an object stays an object"),
    }
}

/// Read a reply: the ids from the first token of the turn's body (a leading `<think>` is read as the prefilled
/// opening of the reasoning), up to the first `<|im_end|>` (optional; later ids are ignored).
pub fn parse_reply(tok: &QwenBpe, ids: &[u32]) -> Result<ParsedReply, ReplyError> {
    let controls = Controls::of(tok)?;
    let ids = ids.iter().position(|&id| id == controls.im_end).map_or(ids, |end| &ids[..end]);
    let close_after = |tag: &str, id: u32, start: usize| {
        ids[start..].iter().position(|&i| i == id).map(|at| start + at).map_or_else(|| refuse(format!("incomplete assistant block: missing {tag} control id")), Ok)
    };

    let (reasoning_content, start) = if ids.first() == Some(&controls.think_open) {
        let close = close_after(THINK_CLOSE, controls.think_close, 1)?;
        (Some(tok.decode(&ids[1..close])), close + 1)
    } else {
        (None, 0)
    };

    let next_call = |from: usize| ids[from..].iter().position(|&i| i == controls.call_open).map_or(ids.len(), |at| from + at);
    let first = next_call(start);
    let prefix = tok.decode(&ids[start..first]);
    let mut reply = ParsedReply { reasoning_content, content: (!prefix.is_empty()).then_some(prefix), tool_calls: Vec::new() };

    let mut at = first;
    while at < ids.len() {
        let close = close_after(TOOL_CALL_CLOSE, controls.call_close, at + 1)?;
        // The ids delimit the call; the text between them is the function/parameter markup.
        let text = format!("{TOOL_CALL_OPEN}{}{TOOL_CALL_CLOSE}", tok.decode(&ids[at + 1..close]));
        let call = WHOLE_CALL.captures(text.as_str()).map_err(|e| ReplyError(format!("call markup: {e}")))?;
        let Some(call) = call else { return refuse("invalid tool-call function/parameter markup") };
        reply.tool_calls.push(ParsedCall { name: group(&call, "name").to_string(), arguments: parameters(group(&call, "body"))? });
        at = next_call(close + 1);
    }
    Ok(reply)
}
