// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for byte-exact chat encodings of new model families for its clients.
// If your team needs expertise in tokenizer and chat-protocol porting then you can procure our services by
// sending an email to info@swedishembedded.com.

//! Qwen4's chat encoding: messages and tool definitions to the token ids the model was trained on, and a generated
//! reply back to reasoning, content and tool calls.
//!
//! The release defines the protocol in `encoding_qwen4.py` (the authority; `tokenizer-compat/chat_template.jinja`
//! renders the same text but cannot reproduce its token ids), its reply reader in `parse_assistant_response_ids`
//! and the SGLang parser in `qwen4_detector.py`. This module ports all three:
//!
//! ```text
//! <|im_start|>system\nReasoning effort is set to high.[\n\n# Tools ...]<|im_end|>\n
//! <|im_start|>user\n{user text}<|im_end|>\n
//! <|im_start|>assistant\n<think>{reasoning}</think>{content}[<tool_call>\n<function=f>\n...</function>\n</tool_call>]<|im_end|>\n
//! <|im_start|>assistant\n<think>[</think>]            <- the generation prompt; thinking off closes the block
//! ```
//!
//! What sets it apart from a chat template is that the conversation is cut into [`Segment`]s and each is tokenized
//! on its own: the protocol's delimiters are tokenized with special tokens recognized and everything a client
//! wrote (message text, reasoning, tool schemas, call arguments) with them switched off, so a user who types
//! `<think>` or `<|im_end|>` gets the ordinary tokens that spell it and cannot open a block or end a turn
//! ([`to_tokens`]). The one place delimiters and data share a segment is a call's body, tokenized as one run so
//! its ids are those of the continuous text.
//!
//! The reasoning effort (`off`, `low`, `high`, `xhigh`) is told to the model in a system turn that precedes the
//! conversation, always; tool definitions go into that same turn. Every historical assistant turn is written with
//! exactly one tight think block, empty when the turn has no reasoning. With `preserve_thinking` off, the reasoning
//! of the turns before the last user message is dropped.
//!
//! One departure from the reference's shape, none from its output: the reference synthesizes a tool-carrying system
//! turn when the conversation has none, but the effort turn is always first, so that branch never runs and is not
//! ported.
//!
//! The vocabulary is the Qwen3.5 BPE: [`open_tokenizer`] reads it from a model directory as
//! `data::qwen_tokenizer::QwenBpe`.

mod detector;
mod markup;
mod message;
mod pystr;
mod records;
mod render;
mod reply;

use std::fmt;
use std::str::FromStr;

use data::qwen_tokenizer::QwenBpe;
use data::tokenizer::Tokenizer;

pub use detector::{Qwen4Detector, StreamResult, ToolCallItem};
pub use message::{parse_messages, parse_tools, Message, Part, Role, ToolCall};
pub use records::{open_chat_protocol, RecordEncoder};
pub use render::encode;
pub use reply::{parse_reply, ParsedCall, ParsedReply, ReplyError};

/// The control tokens the protocol is written with.
pub mod tokens {
    pub const IM_START: &str = "<|im_start|>";
    pub const IM_END: &str = "<|im_end|>";
    pub const TOOL_CALL_OPEN: &str = "<tool_call>";
    pub const TOOL_CALL_CLOSE: &str = "</tool_call>";
    pub const THINK_OPEN: &str = "<think>";
    pub const THINK_CLOSE: &str = "</think>";
    pub const VISION_START: &str = "<|vision_start|>";
    pub const VISION_END: &str = "<|vision_end|>";
    pub const IMAGE_PAD: &str = "<|image_pad|>";
    pub const VIDEO_PAD: &str = "<|video_pad|>";
    pub const AUDIO_START: &str = "<|audio_start|>";
    pub const AUDIO_END: &str = "<|audio_end|>";
    pub const AUDIO_PAD: &str = "<|audio_pad|>";
}

/// Why a conversation cannot be encoded. The reference raises `ValueError` for every one of these.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodeError(String);

impl EncodeError {
    pub(crate) fn new(message: impl Into<String>) -> EncodeError {
        EncodeError(message.into())
    }
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "qwen4exp encoding: {}", self.0)
    }
}

impl std::error::Error for EncodeError {}

/// How much the model is asked to reason, told to it in the first system turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningEffort {
    /// No reasoning: the generation prompt closes the think block itself.
    Off,
    Low,
    High,
    Xhigh,
}

impl ReasoningEffort {
    pub const ALL: [ReasoningEffort; 4] = [ReasoningEffort::Off, ReasoningEffort::Low, ReasoningEffort::High, ReasoningEffort::Xhigh];

    pub fn as_str(self) -> &'static str {
        match self {
            ReasoningEffort::Off => "off",
            ReasoningEffort::Low => "low",
            ReasoningEffort::High => "high",
            ReasoningEffort::Xhigh => "xhigh",
        }
    }
}

impl FromStr for ReasoningEffort {
    type Err = EncodeError;
    fn from_str(s: &str) -> Result<ReasoningEffort, EncodeError> {
        ReasoningEffort::ALL
            .into_iter()
            .find(|e| e.as_str() == s)
            .ok_or_else(|| EncodeError::new(format!("unsupported reasoning_effort value {s:?}: expected one of xhigh, high, low, off")))
    }
}

impl fmt::Display for ReasoningEffort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What the caller asks of one encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodeOptions {
    /// Append the assistant header and the open think block, for the model to continue from.
    pub add_generation_prompt: bool,
    /// The chat-template switch: `Some(false)` means effort `off`, `Some(true)` the given effort or `high`. A value
    /// that contradicts `reasoning_effort` (`Some(false)` with an effort above `off`, `Some(true)` with `off`) is
    /// refused.
    pub enable_thinking: Option<bool>,
    /// `None` is `high`.
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Keep the reasoning of the turns before the last user message (the default); off drops it.
    pub preserve_thinking: bool,
}

impl Default for EncodeOptions {
    fn default() -> EncodeOptions {
        EncodeOptions { add_generation_prompt: false, enable_thinking: None, reasoning_effort: None, preserve_thinking: true }
    }
}

impl EncodeOptions {
    /// The effort the conversation is encoded with (`normalize_thinking_controls`).
    pub fn effective_effort(&self) -> Result<ReasoningEffort, EncodeError> {
        use ReasoningEffort::{High, Off};
        match (self.enable_thinking, self.reasoning_effort) {
            (None, None) | (Some(true), None) => Ok(High),
            (None, Some(effort)) => Ok(effort),
            (Some(false), None) | (Some(false), Some(Off)) => Ok(Off),
            (Some(true), Some(effort)) if effort != Off => Ok(effort),
            (enable, effort) => Err(EncodeError::new(format!("conflicting thinking settings: enable_thinking={enable:?} reasoning_effort={effort:?}"))),
        }
    }
}

/// One contiguous chunk of the rendered conversation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    /// Control-token strings in `text` are control tokens. False for everything a client wrote.
    pub special: bool,
    /// The chunk counts toward a training loss: the assistant's reasoning, content, calls and closing `<|im_end|>`
    /// (the opening think tag, and the closing one when thinking is off and the block is empty, are prefilled).
    pub trainable: bool,
}

/// The ids of `segments` and which of them a training loss covers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Encoded {
    pub ids: Vec<u32>,
    /// `trainable[i]` is whether `ids[i]` is a target; the reference's labels are `ids[i]` there and -100 elsewhere.
    pub trainable: Vec<bool>,
}

/// The ids of `segments`, each tokenized on its own: control tokens recognized in a [`Segment::special`] one and
/// never in the others.
pub fn to_tokens(tok: &dyn Tokenizer, segments: &[Segment]) -> Vec<u32> {
    to_tokens_and_mask(tok, segments).ids
}

/// [`to_tokens`] with the training mask.
pub fn to_tokens_and_mask(tok: &dyn Tokenizer, segments: &[Segment]) -> Encoded {
    let mut encoded = Encoded { ids: Vec::new(), trainable: Vec::new() };
    for segment in segments.iter().filter(|s| !s.text.is_empty()) {
        if segment.special {
            encoded.ids.extend(tok.encode(&segment.text));
        } else {
            encoded.ids.extend(tok.encode_literal(&segment.text));
        }
        encoded.trainable.resize(encoded.ids.len(), segment.trainable);
    }
    encoded
}

/// Encode a conversation to the ids the model reads ([`encode`] then [`to_tokens`]).
pub fn render_tokens(tok: &QwenBpe, messages: &[Message], tools: &[data::pyjson::Node], options: &EncodeOptions) -> Result<Vec<u32>, EncodeError> {
    Ok(to_tokens(tok, &encode(messages, tools, options)?))
}

/// The vocabulary of a Qwen4 model directory: its `tokenizer.json`, or, for a release that ships the vocabulary
/// beside a Jinja chat template, `tokenizer-compat/tokenizer.json` (the same vocabulary the `tiktoken.model` file
/// holds). A GGUF carries the vocabulary itself (`QwenBpe::from_gguf`).
pub fn open_tokenizer(dir: &str) -> Result<QwenBpe, String> {
    let direct = format!("{dir}/tokenizer.json");
    let compat = format!("{dir}/tokenizer-compat/tokenizer.json");
    let path = [direct, compat].into_iter().find(|p| std::path::Path::new(p).is_file());
    match path {
        Some(path) => QwenBpe::from_file(&path),
        None => Err(format!("{dir} holds neither tokenizer.json nor tokenizer-compat/tokenizer.json")),
    }
}
