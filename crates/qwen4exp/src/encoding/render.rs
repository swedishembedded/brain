// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Messages to segments: `Qwen4ChatEncoder.encode` of the reference, step for step.

use data::pyjson::{self, Node};

use super::message::{as_text, Message, Part, Role, ToolCall};
use super::pystr;
use super::tokens::{
    AUDIO_END, AUDIO_PAD, AUDIO_START, IMAGE_PAD, IM_END, IM_START, THINK_CLOSE, THINK_OPEN, TOOL_CALL_CLOSE, TOOL_CALL_OPEN, VIDEO_PAD,
    VISION_END, VISION_START,
};
use super::{EncodeError, EncodeOptions, ReasoningEffort, Segment};

/// The segments of a conversation: scaffolding (special tokens recognized) around data (never).
///
/// `tools` are tool definitions as [`super::parse_tools`] returns them, or any list of objects the reference accepts
/// (a bare function schema, a `{"function": ...}` object, the full OpenAI form); they are listed in the first system
/// turn. The conversation is not modified.
pub fn encode(messages: &[Message], tools: &[Node], options: &EncodeOptions) -> Result<Vec<Segment>, EncodeError> {
    let effort = options.effective_effort()?;
    let tools = tools.iter().map(normalize_tool).collect::<Result<Vec<_>, _>>()?;
    let messages = prepare(messages, options.preserve_thinking);

    let mut out = Out(Vec::new());
    out.system(&[Part::Text(format!("Reasoning effort is set to {effort}."))], &tools);
    for message in &messages {
        match message.role {
            Role::System => out.system(&message.content, &[]),
            Role::User => {
                out.scaffold(&format!("{IM_START}user\n"));
                out.content(&message.content, false);
                out.scaffold(&format!("{IM_END}\n"));
            }
            Role::Assistant => out.assistant(message, effort == ReasoningEffort::Off),
            Role::Tool => {
                out.scaffold(&format!("{IM_START}tool\n"));
                out.content(&message.content, false);
                out.scaffold(&format!("\n{IM_END}\n"));
            }
        }
    }
    if options.add_generation_prompt {
        out.scaffold(&format!("{IM_START}assistant\n"));
        // Adaptive mode: the next token may be `</think>` (no reasoning) or reasoning. With thinking off the empty
        // block is prefilled; there is deliberately no padding newline.
        out.scaffold(THINK_OPEN);
        if effort == ReasoningEffort::Off {
            out.scaffold(THINK_CLOSE);
        }
    }
    Ok(out.0)
}

/// `normalize_messages` after the role and alias folding the parser did: reasoning before the last user message is
/// dropped when it is not preserved (with no user message there is no history boundary, so all is kept), then each
/// run of tool results is put in the order of the calls it answers.
fn prepare(messages: &[Message], preserve_thinking: bool) -> Vec<Message> {
    let mut messages = messages.to_vec();
    if !preserve_thinking {
        if let Some(last_user) = messages.iter().rposition(|m| m.role == Role::User) {
            for m in messages[..last_user].iter_mut().filter(|m| m.role == Role::Assistant) {
                m.reasoning.clear();
            }
        }
    }
    reorder_tool_results(messages)
}

/// Each run of consecutive tool messages in the order of the preceding assistant's calls, matched by id. A run with
/// a result that names no call of that assistant (or none at all) keeps its order; the sort is stable.
fn reorder_tool_results(messages: Vec<Message>) -> Vec<Message> {
    let mut out = Vec::with_capacity(messages.len());
    // The 1-based position of each call id of the latest assistant message; the first of a repeated id wins.
    let mut positions: Vec<(String, usize)> = Vec::new();
    let mut iter = messages.into_iter().peekable();
    while let Some(message) = iter.next() {
        match message.role {
            Role::Assistant => {
                positions.clear();
                for (index, call) in message.tool_calls.iter().enumerate() {
                    if let Some(id) = &call.id {
                        if !positions.iter().any(|(known, _)| known == id) {
                            positions.push((id.clone(), index + 1));
                        }
                    }
                }
                out.push(message);
            }
            Role::Tool => {
                let mut run = vec![message];
                while let Some(next) = iter.next_if(|m| m.role == Role::Tool) {
                    run.push(next);
                }
                let position = |m: &Message| {
                    let id = m.tool_call_id.as_ref()?;
                    positions.iter().find(|(known, _)| known == id).map(|(_, at)| *at)
                };
                let order: Option<Vec<usize>> = run.iter().map(position).collect();
                match order {
                    Some(order) => {
                        let mut keyed: Vec<(usize, Message)> = order.into_iter().zip(run).collect();
                        keyed.sort_by_key(|(at, _)| *at);
                        out.extend(keyed.into_iter().map(|(_, m)| m));
                    }
                    None => out.extend(run),
                }
            }
            _ => out.push(message),
        }
    }
    out
}

/// `_normalize_tools` for one definition.
fn normalize_tool(tool: &Node) -> Result<Node, EncodeError> {
    let Node::Obj(_) = tool else { return Err(EncodeError::new("a tool definition must be a JSON object")) };
    let wrap = |function: Node| Node::Obj(vec![("type".into(), Node::Str("function".into())), ("function".into(), function)]);
    Ok(match (tool.get("type"), tool.get("function")) {
        (Some(Node::Str(kind)), Some(_)) if kind == "function" => tool.clone(),
        (_, Some(function)) => wrap(function.clone()),
        (_, None) => wrap(tool.clone()),
    })
}

struct Out(Vec<Segment>);

impl Out {
    fn push(&mut self, text: &str, special: bool, trainable: bool) {
        if !text.is_empty() {
            self.0.push(Segment { text: text.to_string(), special, trainable });
        }
    }

    /// Protocol text: control tokens recognized.
    fn scaffold(&mut self, text: &str) {
        self.push(text, true, false);
    }

    /// Protocol text a loss covers.
    fn scaffold_trained(&mut self, text: &str) {
        self.push(text, true, true);
    }

    /// Client text: control tokens are just characters.
    fn data(&mut self, text: &str, trainable: bool) {
        self.push(text, false, trainable);
    }

    /// Message content: text as data, media as their placeholder tokens.
    fn content(&mut self, parts: &[Part], trainable: bool) {
        for part in parts {
            match part {
                Part::Text(text) => self.data(text, trainable),
                Part::Image => self.scaffold(&format!("{VISION_START}{IMAGE_PAD}{VISION_END}")),
                Part::Video => self.scaffold(&format!("{VISION_START}{VIDEO_PAD}{VISION_END}")),
                Part::Audio => self.scaffold(&format!("{AUDIO_START}{AUDIO_PAD}{AUDIO_END}")),
            }
        }
    }

    fn system(&mut self, content: &[Part], tools: &[Node]) {
        self.scaffold(&format!("{IM_START}system\n"));
        let before = self.0.len();
        self.content(content, false);
        let has_text = self.0[before..].iter().any(|s| !s.text.is_empty());
        if !tools.is_empty() {
            if has_text {
                self.scaffold("\n\n");
            }
            self.tools(tools);
        }
        self.scaffold(&format!("{IM_END}\n"));
    }

    fn tools(&mut self, tools: &[Node]) {
        self.scaffold(
            "# Tools\n\n\
             You may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n\
             <tools>\n",
        );
        for tool in tools {
            self.data(&pyjson::to_string(tool), false);
            self.scaffold("\n");
        }
        self.scaffold("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        self.scaffold(&format!("{TOOL_CALL_OPEN}\n"));
        self.data(
            "<function={function-name}>\n\
             <parameter={parameter-name}>\n\
             {parameter-value}\n\
             </parameter>\n\
             </function>\n",
            false,
        );
        self.scaffold(TOOL_CALL_CLOSE);
    }

    fn assistant(&mut self, message: &Message, thinking_off: bool) {
        self.scaffold(&format!("{IM_START}assistant\n"));

        let start = self.0.len();
        self.content(&message.content, true);
        trim_outer_data(&mut self.0[start..]);
        let content: Vec<Segment> = self.0.drain(start..).collect();

        // Every historical turn has exactly one tight think block; its text is trimmed as the content is so the
        // block is stable across re-encodes of the same history.
        let reasoning = pystr::strip(&message.reasoning);
        self.scaffold(THINK_OPEN);
        self.data(reasoning, true);
        // With thinking off the generation prompt prefills the empty block, so a turn without reasoning carries no
        // loss on its closing tag.
        self.push(THINK_CLOSE, true, !(thinking_off && reasoning.is_empty()));

        self.0.extend(content);
        for call in &message.tool_calls {
            self.tool_call(call);
        }
        self.scaffold_trained(IM_END);
        self.scaffold("\n");
    }

    /// `<tool_call>\n<function=name>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>`. The body between
    /// the two control tokens is one data segment so its ids are those of the continuous text (`=b` + `ash`, never
    /// `=` + `bash`).
    fn tool_call(&mut self, call: &ToolCall) {
        let mut body = format!("<function={}>\n", call.name);
        for (key, value) in &call.arguments {
            body.push_str(&format!("<parameter={key}>\n{}\n</parameter>\n", as_text(value)));
        }
        body.push_str("</function>\n");
        self.scaffold_trained(&format!("{TOOL_CALL_OPEN}\n"));
        self.data(&body, true);
        self.scaffold_trained(TOOL_CALL_CLOSE);
    }
}

/// Trim the data text at both outer edges of a content block, stopping at the first media placeholder, so a
/// historical turn's generation-time padding does not change the ids a cache keyed on its prefix. Emptied segments
/// stay in the list.
fn trim_outer_data(block: &mut [Segment]) {
    for segment in block.iter_mut().filter(|s| !s.text.is_empty()) {
        if segment.special {
            break;
        }
        segment.text = pystr::lstrip(&segment.text).to_string();
        if !segment.text.is_empty() {
            break;
        }
    }
    for segment in block.iter_mut().rev().filter(|s| !s.text.is_empty()) {
        if segment.special {
            break;
        }
        segment.text = pystr::rstrip(&segment.text).to_string();
        if !segment.text.is_empty() {
            break;
        }
    }
}
