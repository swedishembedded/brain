// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The conversation an encoder reads: OpenAI-format messages and tool definitions, read the way the reference reads
//! them. JSON goes through `pyjson::parse_python` (`json.loads`, key order and number spelling as Python keeps them);
//! what the reference accepts in several shapes (content as text, as parts or as any JSON value; tool-call
//! arguments as an object, as JSON text or as a list of objects) is folded to one typed form here, and what it
//! refuses is refused here with an [`EncodeError`].

use data::pyjson::{self, Node};

use super::pystr;
use super::EncodeError;

/// Who speaks. The reference renders `developer` as `system`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    fn parse(name: &str) -> Result<Role, EncodeError> {
        match name {
            "system" | "developer" => Ok(Role::System),
            "user" => Ok(Role::User),
            "assistant" => Ok(Role::Assistant),
            "tool" => Ok(Role::Tool),
            other => Err(EncodeError::new(format!("unsupported message role {other:?}: expected system, user, assistant or tool"))),
        }
    }
}

/// One piece of a message's content. Text is client data; a media part is a placeholder whose payload travels
/// beside the token ids.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Part {
    Text(String),
    Image,
    Video,
    Audio,
}

/// A call the assistant made: the function and its arguments in call order. A value is a parsed JSON value; the
/// encoding writes a string as it is and anything else as `json.dumps` prints it.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    /// The opaque id a tool message refers to, as the reference compares it (`str(id)`).
    pub id: Option<String>,
    pub name: String,
    pub arguments: Vec<(String, Node)>,
}

/// One message.
#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub role: Role,
    /// Empty parts and a missing or `null` content are the same: nothing.
    pub content: Vec<Part>,
    /// The inner text of the think block this assistant turn is written with (`reasoning_content`, else
    /// `reasoning`); empty when the turn has none.
    pub reasoning: String,
    pub tool_calls: Vec<ToolCall>,
    /// What a tool message answers (`tool_call_id`, else `id`).
    pub tool_call_id: Option<String>,
}

impl Message {
    /// A message of plain text.
    pub fn text(role: Role, text: impl Into<String>) -> Message {
        let text = text.into();
        let content = if text.is_empty() { Vec::new() } else { vec![Part::Text(text)] };
        Message { role, content, reasoning: String::new(), tool_calls: Vec::new(), tool_call_id: None }
    }

    /// An assistant message with its reasoning, text and calls.
    pub fn assistant(reasoning: impl Into<String>, content: impl Into<String>, tool_calls: Vec<ToolCall>) -> Message {
        Message { reasoning: reasoning.into(), tool_calls, ..Message::text(Role::Assistant, content) }
    }

    fn from_node(node: &Node) -> Result<Message, EncodeError> {
        let Node::Obj(_) = node else { return Err(EncodeError::new("a message must be a JSON object")) };
        let role = node.get("role").and_then(Node::as_str).ok_or_else(|| EncodeError::new("a message needs a string `role`"))?;
        let reasoning = match (node.get("reasoning_content"), node.get("reasoning")) {
            (Some(value), _) | (None, Some(value)) => reasoning_text(value)?,
            (None, None) => String::new(),
        };
        let tool_call_id = match node.get("tool_call_id").or_else(|| node.get("id")) {
            Some(id) => id_text(id),
            None => None,
        };
        Ok(Message {
            role: Role::parse(role)?,
            content: node.get("content").map_or(Ok(Vec::new()), content_parts)?,
            reasoning,
            tool_calls: tool_calls(node.get("tool_calls"))?,
            tool_call_id,
        })
    }
}

/// `str(id)` for a call id; `None` for a missing id (`null`).
fn id_text(id: &Node) -> Option<String> {
    match id {
        Node::Null => None,
        Node::Str(s) => Some(s.clone()),
        Node::Bool(b) => Some(if *b { "True" } else { "False" }.to_string()),
        other => Some(pyjson::to_string(other)),
    }
}

/// `_as_text`: a string as it is, any other value as `json.dumps` prints it.
pub(super) fn as_text(value: &Node) -> String {
    match value {
        Node::Str(s) => s.clone(),
        other => pyjson::to_string(other),
    }
}

fn content_parts(content: &Node) -> Result<Vec<Part>, EncodeError> {
    let mut parts = Vec::new();
    match content {
        Node::Null => {}
        Node::Arr(items) => {
            for item in items {
                match item {
                    Node::Str(s) => push_text(&mut parts, s),
                    Node::Obj(_) => match item.get("type").and_then(Node::as_str) {
                        Some("text") => match item.get("text") {
                            None | Some(Node::Null) => {}
                            Some(Node::Str(s)) => push_text(&mut parts, s),
                            Some(_) => return Err(EncodeError::new("a text part's `text` must be a string")),
                        },
                        Some("image" | "image_url") => parts.push(Part::Image),
                        Some("video" | "video_url") => parts.push(Part::Video),
                        Some("audio" | "audio_url") => parts.push(Part::Audio),
                        other => return Err(EncodeError::new(format!("unsupported content part type {other:?}"))),
                    },
                    _ => return Err(EncodeError::new("a content part must be a string or an object")),
                }
            }
        }
        other => push_text(&mut parts, &as_text(other)),
    }
    Ok(parts)
}

fn push_text(parts: &mut Vec<Part>, text: &str) {
    if !text.is_empty() {
        parts.push(Part::Text(text.to_string()));
    }
}

/// `_reasoning_to_text` plus the surrounding `strip` is applied by the encoder; this folds the accepted shapes (text,
/// or a list of text and parts) to the one string.
fn reasoning_text(reasoning: &Node) -> Result<String, EncodeError> {
    Ok(match reasoning {
        Node::Null => String::new(),
        Node::Str(s) => s.clone(),
        Node::Arr(items) => items
            .iter()
            .map(|part| match part {
                Node::Str(s) => s.clone(),
                Node::Obj(_) if matches!(part.get("type"), None | Some(Node::Null)) || part.get("type").and_then(Node::as_str) == Some("text") => {
                    part.get("text").map_or_else(String::new, as_text)
                }
                other => as_text(other),
            })
            .collect(),
        other => as_text(other),
    })
}

fn tool_calls(calls: Option<&Node>) -> Result<Vec<ToolCall>, EncodeError> {
    let items = match calls {
        None => return Ok(Vec::new()),
        Some(node) if !node.is_truthy() => return Ok(Vec::new()),
        Some(Node::Arr(items)) => items,
        Some(_) => return Err(EncodeError::new("`tool_calls` must be a list")),
    };
    items.iter().map(tool_call).collect()
}

fn tool_call(call: &Node) -> Result<ToolCall, EncodeError> {
    let Node::Obj(_) = call else { return Err(EncodeError::new("a tool call must be a JSON object")) };
    // `_tc_fields`: the OpenAI nesting when `function` is an object, else the flat form.
    let function = call.get("function").filter(|f| matches!(f, Node::Obj(_))).unwrap_or(call);
    let name = match function.get("name") {
        None => String::new(),
        Some(Node::Str(s)) => s.clone(),
        Some(_) => return Err(EncodeError::new("a tool call's `name` must be a string")),
    };
    Ok(ToolCall {
        id: call.get("id").and_then(id_text),
        name,
        arguments: arguments(function.get("arguments"))?,
    })
}

/// `_normalize_arguments` with `strict_arguments` on: an object, JSON text of an object, or a list of objects, whose
/// items are kept in order (a repeated key stays repeated); anything else is refused.
fn arguments(arguments: Option<&Node>) -> Result<Vec<(String, Node)>, EncodeError> {
    let parsed;
    let node = match arguments {
        None | Some(Node::Null) => return Ok(Vec::new()),
        Some(Node::Str(s)) => {
            let text = pystr::strip(s);
            if text.is_empty() {
                return Ok(Vec::new());
            }
            parsed = pyjson::parse_python(text).map_err(|e| EncodeError::new(format!("tool arguments are not valid JSON: {e}")))?;
            &parsed
        }
        Some(other) => other,
    };
    match node {
        Node::Obj(fields) => Ok(fields.clone()),
        Node::Arr(items) => {
            let mut pairs = Vec::new();
            for item in items {
                let Node::Obj(fields) = item else { return Err(EncodeError::new("a list of tool arguments must hold objects")) };
                pairs.extend(fields.iter().cloned());
            }
            Ok(pairs)
        }
        _ => Err(EncodeError::new("tool arguments must be an object, JSON text of one, or a list of objects")),
    }
}

/// Read a JSON list of messages (`json.loads` of the request's `messages`).
pub fn parse_messages(json: &str) -> Result<Vec<Message>, EncodeError> {
    match pyjson::parse_python(json).map_err(|e| EncodeError::new(format!("messages: {e}")))? {
        Node::Arr(items) => items.iter().map(Message::from_node).collect(),
        _ => Err(EncodeError::new("messages must be a JSON list")),
    }
}

/// Read a JSON list of tool definitions (`json.loads` of the request's `tools`; `null` is none). [`super::encode`]
/// accepts the forms the reference does (the full OpenAI object, `{"function": ...}`, a bare function schema).
pub fn parse_tools(json: &str) -> Result<Vec<Node>, EncodeError> {
    match pyjson::parse_python(json).map_err(|e| EncodeError::new(format!("tools: {e}")))? {
        Node::Arr(items) => Ok(items),
        Node::Null => Ok(Vec::new()),
        _ => Err(EncodeError::new("tools must be a JSON list")),
    }
}
