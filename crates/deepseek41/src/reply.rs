// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! A generated reply read back into reasoning, content and tool calls.
//!
//! Two readers over one grammar (`data::dsml_scan`, the DSML form V4.1 writes):
//!
//! * [`scanner`]: the streaming reader serving uses (`data::qwen_chat::ChatScanner` under the DSML flavor). It never
//!   fails: what is not a clean reply is kept as content or reasoning and reported as an anomaly.
//! * [`parse_reply`]: the strict reading of a whole completion, the reference's
//!   `parse_message_from_completion_text`: a reply that parser refuses is an error here, a reply it accepts reads the
//!   same here (names split into namespace and name), with one exception: the reference accepts a calls block cut
//!   right after a complete call header or parameter line (its reader stops at the end of the text without checking
//!   for the closing tags); this reader refuses it as unfinished.
//!
//! Both are bounded by the reply: no recursion, each byte searched a bounded number of times.

use data::dsml_scan::{DsmlScanner, END_OF_SENTENCE};
use data::message_scan::Piece;
use data::qwen_chat::{ChatScanner, ScanAnomaly, TemplateFlavor};

use crate::encoding::tokens::{BOS, DSML, EOS, THINK_END, THINK_START};
use crate::encoding::{Content, FunctionCall, Message, Namespace, Role, ThinkingMode, ToolCall};

/// The streaming reader for a reply to a prompt encoded in `mode` (a thinking prompt ends inside the think block).
pub fn scanner(mode: ThinkingMode) -> ChatScanner {
    ChatScanner::with_flavor(mode == ThinkingMode::Thinking, TemplateFlavor::Dsml)
}

/// One call of a reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedCall {
    pub name: String,
    pub namespace: Option<String>,
    /// The JSON text of the arguments object, as the reference writes it.
    pub arguments: String,
}

/// A reply read strictly ([`parse_reply`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParsedReply {
    pub content: String,
    pub reasoning_content: String,
    pub tool_calls: Vec<ParsedCall>,
}

impl ParsedReply {
    /// The reply as an assistant message, ready to be encoded as history (it encodes back to the text it was read
    /// from).
    pub fn to_message(&self) -> Message {
        let tool_calls = self
            .tool_calls
            .iter()
            .map(|c| ToolCall {
                id: None,
                kind: Some("function".into()),
                function: FunctionCall {
                    name: c.name.clone(),
                    arguments: serde_json::value::RawValue::from_string(serde_json::to_string(&c.arguments).expect("a string serializes"))
                        .expect("a JSON string literal is JSON"),
                    namespace: None,
                    id: None,
                },
                namespace: c.namespace.clone().map(Namespace::Name),
            })
            .collect::<Vec<_>>();
        Message {
            role: Role::Assistant,
            content: Some(Content::Text(self.content.clone())),
            reasoning_content: Some(self.reasoning_content.clone()),
            tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
            ..Message::default()
        }
    }
}

/// Why a reply is not a clean V4.1 reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReplyError {
    /// The reader kept text where the reference refuses it (the anomaly says how).
    Malformed(ScanAnomaly),
    /// A reply without calls must end with the end-of-sentence token.
    MissingEndOfSentence,
    /// Content or reasoning holds a special token the grammar reserves.
    SpecialTokenInText(&'static str),
    /// A call's name has more than one `::`.
    InvalidToolName(String),
}

impl std::fmt::Display for ReplyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReplyError::Malformed(a) => write!(f, "malformed reply: {}", a.name()),
            ReplyError::MissingEndOfSentence => write!(f, "malformed reply: missing {END_OF_SENTENCE}"),
            ReplyError::SpecialTokenInText(t) => write!(f, "malformed reply: special token {t} in content or reasoning"),
            ReplyError::InvalidToolName(n) => write!(f, "malformed reply: tool name {n:?} has more than one '::'"),
        }
    }
}

impl std::error::Error for ReplyError {}

/// Read a whole completion strictly (module doc). `text` is the decoded generation, special tokens spelled out.
pub fn parse_reply(text: &str, mode: ThinkingMode) -> Result<ParsedReply, ReplyError> {
    let mut reader = DsmlScanner::new(mode == ThinkingMode::Thinking);
    let mut pieces = Vec::new();
    reader.push(text, &mut pieces);
    reader.finish(&mut pieces);
    let mut reply = ParsedReply::default();
    for piece in pieces {
        match piece {
            Piece::Content(t) => reply.content.push_str(&t),
            Piece::Reasoning { text, .. } => reply.reasoning_content.push_str(&text),
            // The reference copies a non-JSON value verbatim too.
            Piece::Anomaly(ScanAnomaly::UnparsedArgumentValue) => {}
            Piece::Anomaly(a) => return Err(ReplyError::Malformed(a)),
            Piece::Call { name, arguments } => {
                let (namespace, bare) = match name.split_once("::") {
                    Some((ns, bare)) => (Some(ns.to_string()), bare.to_string()),
                    None => (None, name.clone()),
                };
                if bare.contains("::") {
                    return Err(ReplyError::InvalidToolName(name));
                }
                reply.tool_calls.push(ParsedCall { name: bare, namespace, arguments });
            }
        }
    }
    if !reader.saw_block() && !reader.saw_end_of_sentence() {
        return Err(ReplyError::MissingEndOfSentence);
    }
    for token in [BOS, EOS, THINK_START, THINK_END, DSML] {
        if reply.content.contains(token) || reply.reasoning_content.contains(token) {
            return Err(ReplyError::SpecialTokenInText(token));
        }
    }
    Ok(reply)
}
