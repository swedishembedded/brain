// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! DeepSeek V4.1's conversation encoding: messages to the prompt text the model was trained on.
//!
//! The release defines the format in `encoding/encoding.py` (DeepSeek, MIT; the authority) and ships a
//! `chat_template.jinja` that differs from it (its default mode is thinking, it knows more effort names, writes no
//! generation header unless asked, refuses call arguments given as JSON text and records no images); this module
//! follows `encoding.py`, and its tests hold it to the release's five golden prompts byte for byte.
//!
//! ```text
//! <｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, ...)\n\n{system}[\n\n## Tools ...]
//! <｜User｜>{user}<｜Assistant｜><think>{reasoning}</think>{answer}[\n\n<｜DSML｜ calls>...]<｜end▁of▁sentence｜>
//! <｜User｜><tool_result>{result}</tool_result><｜Assistant｜><think>
//! ```
//!
//! What it does, in the reference's order: tool messages fold into a user turn as `<tool_result>` blocks (ordered as
//! the preceding assistant called them); consecutive user messages join; images become `<｜deepseek_image｜>`
//! placeholders, reported in prompt order with their byte offset and the message they came from ([`ImageSlot`]); the
//! numeric reasoning effort ([`ReasoningEffort`]) opens a thinking conversation; reasoning of turns before the latest
//! user turn is dropped unless tools are declared or `drop_thinking` is off; a mid-conversation system message is a
//! turn of its own; quick-instruction tasks append their token.
//!
//! Where `encoding.py` mangles input instead of refusing it, this port refuses (every refusal is an
//! [`EncodeError`] naming the message): `null` content reads as empty text (the reference prints `None` or fails);
//! content blocks other than text and images on a system, assistant or reminder message are refused (the reference
//! drops them); a placeholder reaching the prompt by any route other than an image block (a tool schema, a tool
//! result's text) is refused, so every placeholder in a prompt is one of [`Encoded::images`].

mod message;
mod render;

pub use message::{Block, Content, DescribedNamespace, FunctionCall, ImageUrl, ImageUrlObject, Message, Namespace, ReasoningEffort, Role, Task, ThinkingMode, Tool, ToolCall};
pub use render::{encode, EncodeError, EncodeOptions, Encoded, ImageRecord, ImageSlot};

/// The special tokens the encoding writes, with their ids in the release's `tokenizer.json`.
pub mod tokens {
    pub const BOS: &str = "<｜begin▁of▁sentence｜>";
    pub const EOS: &str = "<｜end▁of▁sentence｜>";
    /// The tokenizer's own pad token. `tokenizer_config.json` names EOS (id 1) as pad, `config.json` names id 2; the
    /// encoding never writes a pad, and brain pads with `config.json`'s id 2 (what `pad_token_id` and the Engram pad
    /// id say), never with EOS.
    pub const PAD: &str = "<｜▁pad▁｜>";
    pub const SYSTEM: &str = "<｜System｜>";
    pub const USER: &str = "<｜User｜>";
    pub const ASSISTANT: &str = "<｜Assistant｜>";
    pub const LATEST_REMINDER: &str = "<｜latest_reminder｜>";
    pub const THINK_START: &str = "<think>";
    pub const THINK_END: &str = "</think>";
    pub const DSML: &str = "｜DSML｜";
    pub const IMAGE: &str = "<｜deepseek_image｜>";

    /// `(token, id)` for every token above and the task tokens.
    pub const IDS: [(&str, u32); 17] = [
        (BOS, 0),
        (EOS, 1),
        (PAD, 2),
        (SYSTEM, 128_799),
        (USER, 128_803),
        (ASSISTANT, 128_804),
        (THINK_START, 128_821),
        (THINK_END, 128_822),
        (DSML, 128_825),
        (LATEST_REMINDER, 128_828),
        ("<｜action｜>", 128_829),
        ("<｜query｜>", 128_830),
        ("<｜authority｜>", 128_831),
        ("<｜domain｜>", 128_832),
        ("<｜title｜>", 128_836),
        ("<｜read_url｜>", 128_845),
        (IMAGE, 129_264),
    ];
}
