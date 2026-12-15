// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Chat / tool-call fine-tuning data pipeline.
//!
//! Turns structured chat examples (system/user prompt + the assistant response
//! we want the model to learn) into brain's token-dataset layout with
//! **token-level supervision masking**: the prompt is masked (IGNORE targets)
//! and only the assistant span is trained — the correct recipe for function-call
//! and reasoning fine-tuning, where training on the (given) prompt would teach
//! the model to hallucinate user turns.
//!
//! Output (consumed unchanged by `model::fit` / `brain qwen3 lora_train`), per
//! split ([`write_split`]):
//!   * `train.u32.bin` / `val.u32.bin` — `u32` token ids.
//!   * `train.mask.bin` / `val.mask.bin` — `u8` per-token mask (1 = trainable).
//!   * `train.ex.bin` / `val.ex.bin` — `u64` start offset of every example, so
//!     a trainer can give each example a row of its own.
//!   * `meta.json` — `{ vocab_size, token_width: 32 }`.
//!
//! Every conversation is rendered through the checkpoint's own chat template
//! and encoded message by message, so framing, the BOS the template writes
//! and the end-of-turn token after each assistant turn are the checkpoint's
//! own. Examples are delimited out of band: the stream holds nothing but the
//! conversations' tokens, whatever the vocabulary.

use std::io;
use std::path::Path;

use crate::binio;
use crate::chat_rollout::{self, BehaviorSupport, BehaviorTop, PerMessage, Provenance, RecordError, RecordFault, RecordRule, Rollout, SampledIds, Teacher, WireSupport, WireTop};
pub use crate::chat_spans::LossSpan;
use crate::chat_spans;
use crate::chat_template::{ChatTemplate, TemplateError};
use crate::tokenizer::Tokenizer;

/// The in-band separator (Qwen's `<|endoftext|>`) that closed every example of
/// a dataset written before examples were indexed out of band. Only a trainer
/// reading such a dataset needs it; nothing writes it any more.
pub const LEGACY_EXAMPLE_SEPARATOR: u32 = 151643;

/// One supervised chat example: a prompt (system optional + user) and the
/// assistant response the model must learn to produce.
#[derive(Clone, Debug)]
pub struct ChatExample {
    pub system: Option<String>,
    pub user: String,
    /// The assistant turn content to train on (e.g. a `<tool_call>…</tool_call>`
    /// block, or a `<think>…</think>` + answer). The chat template closes the
    /// turn with the checkpoint's own end-of-turn token.
    pub assistant: String,
}

impl ChatExample {
    pub fn new(user: impl Into<String>, assistant: impl Into<String>) -> ChatExample {
        ChatExample { system: None, user: user.into(), assistant: assistant.into() }
    }
    pub fn with_system(system: impl Into<String>, user: impl Into<String>, assistant: impl Into<String>) -> ChatExample {
        ChatExample { system: Some(system.into()), user: user.into(), assistant: assistant.into() }
    }

    /// This example as a conversation: the optional system turn and the
    /// user turn as context, the assistant turn trained.
    pub fn to_sample(&self) -> ChatSample {
        let mut messages: Vec<ChatMessage> = self.system.iter().map(ChatMessage::system).collect();
        messages.push(ChatMessage::user(self.user.clone()));
        messages.push(ChatMessage::assistant(self.assistant.clone(), true));
        ChatSample { messages, tools: Vec::new(), rendered: None, media: Vec::new(), rollout: None }
    }
}

/// A tool call within an assistant turn. `arguments` is the RAW JSON text (a
/// JSON-encoded string, the OpenAI wire convention) -- never re-parsed into
/// an object and reserialized, which would risk losing key order or
/// diverging from what the model actually emitted. The chat template itself
/// takes this same "already a string" path
/// (`{%- if tool_call.arguments is string %}{{- tool_call.arguments }}`),
/// matching `data::qwen_chat::ToolCallMsg`'s convention exactly.
#[derive(Clone, Debug)]
pub struct ToolCall {
    pub id: Option<String>,
    pub name: String,
    pub arguments: String,
}

/// One message in a multi-turn chat sample. Unlike [`ChatExample`] (one
/// fixed system/user/assistant boundary), a [`ChatSample`] can carry many
/// trainable assistant turns interleaved with tool results in one packed
/// conversation -- `train` is per-message, not implied by position, which is
/// what lets a whole trajectory be one sample instead of N nested-prefix
/// samples repeating the same context (see bench's `extract_packed_sample`).
///
/// `role` can be `"system"`, `"user"`, `"assistant"`, or `"tool"` --
/// rendering (via [`ChatSample::encode`]) hands every message straight to
/// the checkpoint's own chat template, which knows how to merge consecutive
/// `"tool"` turns and where think-blocks go; this struct does not
/// pre-render or pre-fold anything.
#[derive(Clone, Debug)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    /// Only meaningful when `role == "tool"`: which tool call this result
    /// answers.
    pub tool_call_id: Option<String>,
    /// Only meaningful when `role == "assistant"`: the reasoning the model
    /// produced before this turn. It reaches the template as
    /// `reasoning_content`, the field a reasoning model's template renders as
    /// its think block (the same field inference sends back), so a trained
    /// turn shows the reasoning where the model is asked to produce it. A
    /// turn with none keeps the shape it always had.
    pub reasoning_content: Option<String>,
    /// Whether this message's tokens are supervised (assistant decision
    /// turns the model should learn) or masked context (system/user/tool-
    /// result turns, and any assistant turn a producer excluded from
    /// training).
    pub train: bool,
    /// The weight of this message's supervised tokens in the loss (`1.0`, the
    /// default, is plain cross-entropy). Meaningful only when `train` is set;
    /// the wire format refuses it anywhere else.
    pub loss_weight: f32,
    /// Stretches of a supervised message's content that weigh differently in the loss, a weight of 0 making a stretch
    /// context ([`crate::chat_spans`]); empty for none. Byte offsets into `content`, sorted and disjoint.
    pub loss_spans: Vec<LossSpan>,
    /// Only on a supervised assistant answer: the champion's log-probability of each token the answer trains, as the
    /// template renders it after its prompt (its end-of-turn marker and what the template writes after it included).
    /// Those tokens are rehearsal tokens, trained by the KL-to-champion term instead of cross-entropy
    /// ([`crate::loader::split_champion_path`]). `None` for an ordinary answer.
    pub champion_logprobs: Option<Vec<f32>>,
    /// This (unsupervised) message is the summary an agent runtime put in place of the conversation before it, all
    /// but the leading system messages, when it compacted its context: an answer after it was asked after the system
    /// messages, this summary and what followed it ([`ChatSample::compacted_views`]).
    pub compaction: bool,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> ChatMessage {
        ChatMessage { role: "system".into(), content: content.into(), tool_calls: Vec::new(), tool_call_id: None, reasoning_content: None, train: false, loss_weight: 1.0, loss_spans: Vec::new(), champion_logprobs: None, compaction: false }
    }
    pub fn user(content: impl Into<String>) -> ChatMessage {
        ChatMessage { role: "user".into(), content: content.into(), tool_calls: Vec::new(), tool_call_id: None, reasoning_content: None, train: false, loss_weight: 1.0, loss_spans: Vec::new(), champion_logprobs: None, compaction: false }
    }
    pub fn assistant(content: impl Into<String>, train: bool) -> ChatMessage {
        ChatMessage { role: "assistant".into(), content: content.into(), tool_calls: Vec::new(), tool_call_id: None, reasoning_content: None, train, loss_weight: 1.0, loss_spans: Vec::new(), champion_logprobs: None, compaction: false }
    }
    pub fn assistant_tool_calls(content: impl Into<String>, tool_calls: Vec<ToolCall>, train: bool) -> ChatMessage {
        ChatMessage { role: "assistant".into(), content: content.into(), tool_calls, tool_call_id: None, reasoning_content: None, train, loss_weight: 1.0, loss_spans: Vec::new(), champion_logprobs: None, compaction: false }
    }
    /// A tool result. Never trainable; the template merges consecutive
    /// `"tool"`-role messages into one wrapping turn on its own.
    pub fn tool_result(content: impl Into<String>) -> ChatMessage {
        ChatMessage { role: "tool".into(), content: content.into(), tool_calls: Vec::new(), tool_call_id: None, reasoning_content: None, train: false, loss_weight: 1.0, loss_spans: Vec::new(), champion_logprobs: None, compaction: false }
    }

    /// This message as the JSON-shaped value a chat template reads
    /// (`message.role`, `message.content`, `message.tool_calls`, …). A call's
    /// arguments are the raw JSON text, or, for a template that iterates them
    /// ([`ChatTemplate::reads_argument_objects`]), that text parsed with its key
    /// order kept; text that does not parse stays text.
    fn to_template_value(&self, argument_objects: bool) -> minijinja::Value {
        #[derive(serde::Serialize)]
        struct TplFunction<'a> {
            name: &'a str,
            arguments: minijinja::Value,
        }
        #[derive(serde::Serialize)]
        struct TplToolCall<'a> {
            #[serde(skip_serializing_if = "Option::is_none")]
            id: Option<&'a str>,
            r#type: &'a str,
            function: TplFunction<'a>,
        }
        #[derive(serde::Serialize)]
        struct TplMessage<'a> {
            role: &'a str,
            content: &'a str,
            #[serde(skip_serializing_if = "Vec::is_empty")]
            tool_calls: Vec<TplToolCall<'a>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            tool_call_id: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            reasoning_content: Option<&'a str>,
        }
        minijinja::Value::from(minijinja::value::Serde(TplMessage {
            role: &self.role,
            content: &self.content,
            tool_calls: self
                .tool_calls
                .iter()
                .map(|tc| TplToolCall { id: tc.id.as_deref(), r#type: "function", function: TplFunction { name: &tc.name, arguments: template_arguments(&tc.arguments, argument_objects) } })
                .collect(),
            tool_call_id: self.tool_call_id.as_deref(),
            reasoning_content: self.reasoning_content.as_deref(),
        }))
    }
}

/// The conversation `messages` as the JSON list a [`crate::chat_template::ConversationEncoder`] reads: the OpenAI wire
/// shape, each message with its `train` flag, a call's arguments as the raw JSON text.
fn wire_messages(messages: &[ChatMessage]) -> String {
    #[derive(serde::Serialize)]
    struct WireFunction<'a> {
        name: &'a str,
        arguments: &'a str,
    }
    #[derive(serde::Serialize)]
    struct WireToolCall<'a> {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<&'a str>,
        r#type: &'a str,
        function: WireFunction<'a>,
    }
    #[derive(serde::Serialize)]
    struct WireMessage<'a> {
        role: &'a str,
        content: &'a str,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        tool_calls: Vec<WireToolCall<'a>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        tool_call_id: Option<&'a str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        reasoning_content: Option<&'a str>,
        train: bool,
    }
    let wire: Vec<WireMessage<'_>> = messages
        .iter()
        .map(|m| WireMessage {
            role: &m.role,
            content: &m.content,
            tool_calls: m.tool_calls.iter().map(|c| WireToolCall { id: c.id.as_deref(), r#type: "function", function: WireFunction { name: &c.name, arguments: &c.arguments } }).collect(),
            tool_call_id: m.tool_call_id.as_deref(),
            reasoning_content: m.reasoning_content.as_deref(),
            train: m.train,
        })
        .collect();
    serde_json::to_string(&wire).expect("a list of strings and flags serializes")
}

/// A call's arguments as a template reads them: the parsed object when the
/// template iterates them and the text is JSON, else the text itself.
fn template_arguments(raw: &str, as_object: bool) -> minijinja::Value {
    if as_object {
        if let Ok(parsed) = serde_json::from_str::<minijinja::Value>(raw) {
            return parsed;
        }
    }
    minijinja::Value::from(raw)
}

/// A packed multi-turn chat sample: a full conversation, encoded and masked
/// message-by-message. See [`ChatMessage`] for why `train` lives per-message.
#[derive(Clone, Debug, Default)]
pub struct ChatSample {
    pub messages: Vec<ChatMessage>,
    /// The tool JSON-schema array, if any (drives the template's tools
    /// preamble). Order-preserving `minijinja::Value`s, never
    /// `serde_json::Value` -- see `chat_template`'s module doc.
    pub tools: Vec<minijinja::Value>,
    /// Set on a sample made by [`ChatSample::answers_as_asked`]: the text to
    /// encode, which `messages` then no longer describe.
    pub rendered: Option<Rendered>,
    /// The images the conversation's `image_url` parts carried, in the order the prompt places them, as supplied
    /// (encoded files). Each stands in the text as the placeholder block the [`ImageReader`] wrote for it. A sample
    /// made from a longer conversation may hold more images than its text places; the trainer's preparation keeps the
    /// first as many as the text holds (see [`ChatSample::keep_images_placed_in`]).
    pub media: Vec<ImageBytes>,
    /// What the collector of the rollout this sample is one call of recorded ([`crate::chat_rollout`]); `None` for
    /// an ordinary supervised sample, which is an imitation example.
    pub rollout: Option<Rollout>,
}

/// Text already rendered through a chat template, in order, each stretch
/// either context or supervised. A sample made by
/// [`ChatSample::answers_as_asked`] holds one answer as a model is asked for
/// it (the prompt its template renders for the conversation so far, then the
/// answer after it); one made by [`ChatSample::answers_packed`] holds several.
#[derive(Clone, Debug, PartialEq)]
pub struct Rendered {
    pub segments: Vec<RenderedSegment>,
}

/// One stretch of a [`Rendered`] text and whether it is supervised.
#[derive(Clone, Debug, PartialEq)]
pub struct RenderedSegment {
    pub text: String,
    pub supervised: bool,
    /// The log-probabilities the sampler gave the tokens of this supervised answer, when the collector recorded them.
    pub behavior_logprobs: Option<Vec<f32>>,
    /// The sampler's top-k at each token of this supervised answer, when the collector recorded it.
    pub behavior_top: Option<BehaviorTop>,
    /// The support a cut sampler drew each token of this supervised answer from, when the collector recorded it.
    pub behavior_support: Option<BehaviorSupport>,
    /// The ids the sampler generated for this supervised answer (trained instead of the text's encoding) and the ids
    /// it was given before it ([`crate::chat_rollout`]).
    pub token_ids: Option<SampledIds>,
    /// A teacher model's log-probability of each token of this supervised answer, when the record carries them.
    pub teacher_logprobs: Option<Vec<f32>>,
    /// The champion's log-probability of each token of this supervised answer, when it is a rehearsal answer
    /// ([`ChatMessage::champion_logprobs`]).
    pub champion_logprobs: Option<Vec<f32>>,
    /// The index of the record's message this supervised segment renders (0 for context), so a refusal names the
    /// field (`messages[i].behavior_logprobs`).
    pub message: usize,
    /// The loss weight of this segment's supervised tokens: its message's `loss_weight` (1.0 for context).
    pub loss_weight: f32,
}

impl From<chat_spans::SpanFault> for TemplateError {
    fn from(fault: chat_spans::SpanFault) -> TemplateError {
        TemplateError::new(fault.to_string())
    }
}

impl RenderedSegment {
    fn context(text: &str) -> RenderedSegment {
        RenderedSegment { text: text.to_string(), supervised: false, behavior_logprobs: None, behavior_top: None, behavior_support: None, token_ids: None, teacher_logprobs: None, champion_logprobs: None, message: 0, loss_weight: 1.0 }
    }

    /// The supervised rendering `text` of message `at`, whose content starts at byte `offset` of it, cut at the
    /// message's loss spans ([`chat_spans::pieces`]): a span of weight 0 is context.
    fn weighted(text: &str, offset: usize, message: &ChatMessage, at: usize) -> Vec<RenderedSegment> {
        chat_spans::pieces(text, offset, &message.loss_spans, message.loss_weight)
            .into_iter()
            .map(|(piece, weight)| match weight {
                Some(loss_weight) => RenderedSegment { text: piece.to_string(), supervised: true, behavior_logprobs: None, behavior_top: None, behavior_support: None, token_ids: None, teacher_logprobs: None, champion_logprobs: None, message: at, loss_weight },
                None => RenderedSegment::context(piece),
            })
            .collect()
    }
}

/// The first position at which two id sequences differ, if they do (a sequence that ends first differs there).
fn first_difference(a: &[u32], b: &[u32]) -> Option<usize> {
    (0..a.len().max(b.len())).find(|&i| a.get(i) != b.get(i))
}

/// Admit the ids a sampler generated for supervised answer `answer` (message `message`), rendered as `text` after the
/// example's ids so far, `before` ([`crate::chat_rollout`]): the context must be the prompt the sampler was given when the
/// record names it, and the ids must be the template's rendering of the answer or read back as the same answer.
#[allow(clippy::too_many_arguments)]
fn check_sampled(tok: &dyn Tokenizer, tmpl: &ChatTemplate, before: &[u32], text: &str, sampled: &SampledIds, thinking_open: bool, message: usize, answer: usize) -> Result<(), TemplateError> {
    let show = |ids: &[u32], at: usize| ids.get(at).map_or("nothing (the sequence ended)".to_string(), |t| t.to_string());
    if let Some(prompt) = &sampled.prompt {
        if let Some(at) = first_difference(prompt, before) {
            let field = format!("messages[{message}].prompt_token_ids");
            if answer > 0 {
                // A later answer of a session-merged record: its context is the session so far, the earlier answers as
                // they were sampled. A request that differs from it was re-rendered or compacted after an earlier call.
                return Err(TemplateError::of_record(RecordFault::new(RecordRule::SessionNotAppendOnly, &field), format!(
                    "{field}: the session is not append-only: the request of supervised answer {answer} ({} ids) does not extend the session so far ({} ids: the earlier requests, the answers as they were sampled and the turns between); they first differ at position {at}, where the request holds {} and the session {}. The request was rendered otherwise than the session it continues (an earlier answer re-rendered, its reasoning dropped, a compaction), so the merged sample would score later answers in a context their sampler never saw; send the session as one record per call",
                    prompt.len(),
                    before.len(),
                    show(prompt, at),
                    show(before, at)
                )));
            }
            return Err(TemplateError::of_record(RecordFault::new(RecordRule::PromptTokenIdsMismatch, &field), format!(
                "{field}: the sampler was given {} ids before supervised answer {answer} and the context the chat template renders encodes to {}: they first differ at position {at}, where the sampler was given {} and the context holds {}; the behaviour log-probabilities were taken in another context than the one the trainer would score them in",
                prompt.len(),
                before.len(),
                show(prompt, at),
                show(before, at)
            )));
        }
    }
    let rendered = tok.encode(text);
    let Some(at) = first_difference(&sampled.answer, &rendered) else { return Ok(()) };
    if tmpl.reads_as_same_reply(text, &tok.decode(&sampled.answer), thinking_open) {
        return Ok(());
    }
    let field = format!("messages[{message}].token_ids");
    Err(TemplateError::of_record(RecordFault::new(RecordRule::TokenIdsMismatch, &field), format!(
        "{field}: \"token_ids\" of supervised answer {answer} ({} ids) are not the tokens the chat template renders for the answer ({} tokens) and do not read back as the same answer: they first differ at position {at}, where the sampler generated {} and the answer renders {}; the ids do not belong to the message the record holds",
        sampled.answer.len(),
        rendered.len(),
        show(&sampled.answer, at),
        show(&rendered, at)
    )))
}

/// What a collector recorded about one answer's sampled tokens: their log-probabilities and ids.
#[derive(Clone)]
struct Sampled {
    behavior_logprobs: Option<Vec<f32>>,
    behavior_top: Option<BehaviorTop>,
    behavior_support: Option<BehaviorSupport>,
    token_ids: Option<SampledIds>,
    teacher_logprobs: Option<Vec<f32>>,
    champion_logprobs: Option<Vec<f32>>,
    /// The index of the message the answer is.
    message: usize,
    /// The answer's loss weight.
    loss_weight: f32,
}

impl Rendered {
    fn answer(prompt: &str, completion: &str, sampled: Sampled) -> Self {
        Self { segments: vec![RenderedSegment::context(prompt), RenderedSegment { text: completion.to_string(), supervised: true, behavior_logprobs: sampled.behavior_logprobs, behavior_top: sampled.behavior_top, behavior_support: sampled.behavior_support, token_ids: sampled.token_ids, teacher_logprobs: sampled.teacher_logprobs, champion_logprobs: sampled.champion_logprobs, message: sampled.message, loss_weight: sampled.loss_weight }] }
    }

    /// [`Self::answer`] for a rollout: the whitespace the template writes after the end-of-turn marker (Qwen's
    /// `<|im_end|>` then a newline) is context, not action. The sampler stops at the marker, so that text is never
    /// sampled: it has no behaviour log-probability, and training it would move the policy on tokens it did not choose.
    fn rollout_answer(prompt: &str, completion: &str, sampled: Sampled, end: &str) -> Self {
        let tail = &end[end.trim_end().len()..];
        match completion.strip_suffix(tail).filter(|_| !tail.is_empty()) {
            Some(answer) => {
                let mut rendered = Self::answer(prompt, answer, sampled);
                rendered.segments.push(RenderedSegment::context(tail));
                rendered
            }
            None => Self::answer(prompt, completion, sampled),
        }
    }
}

impl ChatSample {
    /// This sample for a model asked not to reason: each supervised answer
    /// that has no reasoning block of its own starts with `block` (the
    /// template's [`ChatTemplate::no_think_block`]), so the model trains on the
    /// state its no-think prompt leaves it in. Encode it with
    /// [`RenderOpts::keep_reasoning`], or a reasoning model's template drops
    /// the block. Turns that are not supervised, that call a tool or that
    /// carry their own `</think>` are left as they are.
    #[must_use]
    pub fn answering_without_thinking(&self, block: &str) -> ChatSample {
        let messages = self
            .messages
            .iter()
            .map(|m| {
                let answer = m.role == "assistant" && m.train && m.tool_calls.is_empty() && !m.content.contains(THINK_END);
                if answer {
                    let loss_spans = m.loss_spans.iter().map(|s| LossSpan { start: s.start + block.len(), end: s.end + block.len(), weight: s.weight }).collect();
                    ChatMessage { content: format!("{block}{}", m.content), loss_spans, ..m.clone() }
                } else {
                    m.clone()
                }
            })
            .collect();
        let rollout = self.rollout.as_ref().map(|r| Rollout { teacher: r.teacher.as_ref().map(|t| Teacher { sample: Box::new(t.sample.answering_without_thinking(block)), inserted: t.inserted }), ..r.clone() });
        ChatSample { messages, tools: self.tools.clone(), rendered: None, media: self.media.clone(), rollout }
    }

    /// Drop the images the sample's text does not place: a sample made from a longer conversation (one answer of
    /// several, each rendered after its own context) holds the whole conversation's images, and its text places the
    /// first `placed` of them. Refuses a text that places more images than the conversation has.
    pub fn keep_images_placed_in(&mut self, placed: usize) -> Result<(), String> {
        if placed > self.media.len() {
            return Err(format!("the text places {placed} image(s), the record carries {}", self.media.len()));
        }
        self.media.truncate(placed);
        Ok(())
    }

    /// Whether a supervised assistant turn calls a tool. Such a turn is not
    /// prefix-stable under a template that renders only the last assistant
    /// turn of a conversation differently, so it can only be trained through
    /// [`ChatSample::answers_as_asked`].
    #[must_use]
    pub fn supervises_tool_calls(&self) -> bool {
        self.messages.iter().any(|m| m.train && !m.tool_calls.is_empty())
    }

    /// This sample as one example per supervised answer, each the way the
    /// model is asked for it: the prompt its template renders for the
    /// conversation so far (with reasoning off when `thinking` is `false`),
    /// then the answer as the template renders it after that prompt, so a
    /// dialogue trains each reply on the prompt it will be given. An answer
    /// may call tools: a turn that does is the same kind of example, and a
    /// conversation of several calls and their results trains turn by turn.
    ///
    /// A template renders an earlier turn of a dialogue without its reasoning
    /// and an answer that is last with it, so one rendering of the whole
    /// conversation cannot show every answer the way it is asked for; and its
    /// message boundaries are refused as not prefix-stable. `None` when a
    /// supervised message is not an assistant turn: such a record trains
    /// through [`ChatSample::observations_in_place`].
    ///
    /// # Errors
    /// The template renders an answer that does not follow its prompt.
    pub fn answers_as_asked(&self, tmpl: &ChatTemplate, thinking: bool) -> Result<Option<Vec<ChatSample>>, TemplateError> {
        self.refuse_compaction()?;
        if tmpl.encoder().is_some() {
            return Ok(None);
        }
        if self.messages.iter().any(|m| m.train && m.role != "assistant") {
            return Ok(None);
        }
        let mut out = Vec::new();
        for at in (0..self.messages.len()).filter(|&at| self.messages[at].train) {
            out.push(self.until(at + 1).rendered_final_turn(tmpl, thinking, self.rollout.is_some())?);
        }
        Ok(Some(out))
    }

    /// The supervised `completion` of this sample's last message `at`, as the template renders it, cut at the
    /// message's loss spans; `render` renders the same completion for the messages given (the content replaced by a
    /// sentinel), which locates the content in it ([`chat_spans::locate`]).
    fn answer_spans(&self, tmpl: &ChatTemplate, at: usize, completion: &str, render: impl FnOnce(&[minijinja::Value]) -> Result<String, TemplateError>) -> Result<Vec<RenderedSegment>, TemplateError> {
        let message = &self.messages[at];
        chat_spans::check_message(at, &message.content, &message.loss_spans)?;
        let offset = chat_spans::locate::<TemplateError>(at, &message.content, completion, |sentinel| {
            let mut probed = self.messages.clone();
            probed[at].content = sentinel.to_string();
            render(&probed.iter().map(|m| m.to_template_value(tmpl.reads_argument_objects())).collect::<Vec<_>>())
        })?;
        Ok(RenderedSegment::weighted(completion, offset, message, at))
    }

    /// The first `len` messages as a sample of their own.
    fn until(&self, len: usize) -> ChatSample {
        ChatSample { messages: self.messages[..len].to_vec(), tools: self.tools.clone(), rendered: None, media: self.media.clone(), rollout: self.rollout.as_ref().map(|r| r.derived(r.first_messages(len), r.teacher.as_ref().map(|t| Teacher { sample: Box::new(t.sample.until(len + t.inserted)), inserted: t.inserted }))) }
    }

    /// This sample's last message as one example the way the model is asked
    /// for it ([`ChatTemplate::render_with_supervised_suffix`]): the prompt is
    /// context and only what the template renders for that message is
    /// supervised.
    fn rendered_final_turn(&self, tmpl: &ChatTemplate, thinking: bool, is_rollout: bool) -> Result<ChatSample, TemplateError> {
        let values: Vec<minijinja::Value> = self.messages.iter().map(|m| m.to_template_value(tmpl.reads_argument_objects())).collect();
        let tools = (!self.tools.is_empty()).then(|| minijinja::Value::from(self.tools.clone()));
        let (full, answer) = tmpl.render_with_supervised_suffix(&values, tools.clone(), thinking)?;
        let (prompt, completion) = full.split_at(answer.start);
        if self.messages.last().is_some_and(|m| !m.loss_spans.is_empty()) {
            let at = self.messages.len() - 1;
            if is_rollout {
                return Err(TemplateError::new(format!("messages[{at}].loss_spans: a rollout's answer is weighed by its advantage, never by spans")));
            }
            let segments = self.answer_spans(tmpl, at, completion, |probed| {
                let (full, answer) = tmpl.render_with_supervised_suffix(probed, tools.clone(), thinking)?;
                Ok(full[answer.start..].to_string())
            })?;
            let mut rendered = Rendered { segments: vec![RenderedSegment::context(prompt)] };
            rendered.segments.extend(segments);
            return Ok(ChatSample { messages: Vec::new(), tools: self.tools.clone(), rendered: Some(rendered), media: self.media.clone(), rollout: None });
        }
        let sampled = Sampled {
            behavior_logprobs: self.rollout.as_ref().and_then(|r| r.behavior_logprobs.last().cloned().flatten()),
            behavior_top: self.rollout.as_ref().and_then(|r| r.behavior_top.last().cloned().flatten()),
            behavior_support: self.rollout.as_ref().and_then(|r| r.behavior_support.last().cloned().flatten()),
            token_ids: self.rollout.as_ref().and_then(|r| r.token_ids.last().cloned().flatten()),
            teacher_logprobs: self.rollout.as_ref().and_then(|r| r.teacher_logprobs.last().cloned().flatten()),
            champion_logprobs: self.messages.last().and_then(|m| m.champion_logprobs.clone()),
            message: self.messages.len().saturating_sub(1), loss_weight: self.messages.last().map_or(1.0, |m| m.loss_weight) };
        let teacher = match self.rollout.as_ref().and_then(|r| r.teacher.as_ref()) {
            Some(t) => Some(Teacher { sample: Box::new(t.sample.rendered_final_turn(tmpl, thinking, is_rollout)?), inserted: t.inserted }),
            None => None,
        };
        let rollout = self.rollout.as_ref().map(|r| r.derived(PerMessage::none(), teacher));
        Ok(ChatSample { messages: Vec::new(), tools: self.tools.clone(), rendered: Some(if is_rollout { Rendered::rollout_answer(prompt, completion, sampled, &tmpl.assistant_turn_end()?) } else { Rendered::answer(prompt, completion, sampled) }), media: self.media.clone(), rollout })
    }

    /// This sample as ONE example in which every supervised answer is
    /// trained the way [`ChatSample::answers_as_asked`] trains it alone, and
    /// everything else is context: the conversation is rendered once instead
    /// of once per answer, so a dialogue of `n` answers costs one sequence
    /// where `answers_as_asked` costs `n` growing prefixes.
    ///
    /// The supervised text of each answer is byte-for-byte what its
    /// `answers_as_asked` example supervises (the template's rendering of the
    /// answer as the last turn, end-of-turn token included). The context
    /// before the first answer is its prompt; the context between two answers
    /// is the next answer's prompt from the point where the template's
    /// rendering of the earlier answer as a middle turn ends. An earlier
    /// answer is therefore shown to the later ones in the form it was
    /// trained in, which a template that renders a last turn differently
    /// (Qwen3's reasoning block) shows a model asked at a later turn without
    /// that block; the targets are exact, the history is the one difference.
    ///
    /// `None` when nothing is supervised or a supervised message is not an
    /// assistant turn.
    ///
    /// # Errors
    /// The template has no recognisable end-of-turn marker, an answer holds
    /// that marker anywhere but at its end, or an earlier answer is not
    /// rendered with an end-of-turn marker in the next answer's prompt: no
    /// boundary is guessed.
    pub fn answers_packed(&self, tmpl: &ChatTemplate, thinking: bool) -> Result<Option<ChatSample>, TemplateError> {
        self.refuse_compaction()?;
        if tmpl.encoder().is_some() {
            return Ok(None);
        }
        if !self.messages.iter().any(|m| m.train) || self.messages.iter().any(|m| m.train && m.role != "assistant") {
            return Ok(None);
        }
        let end = tmpl.assistant_turn_end()?;
        let mut segments: Vec<RenderedSegment> = Vec::new();
        let mut previous_prompt = String::new();
        for at in (0..self.messages.len()).filter(|&at| self.messages[at].train) {
            let values: Vec<minijinja::Value> = self.messages[..=at].iter().map(|m| m.to_template_value(tmpl.reads_argument_objects())).collect();
            let tools = (!self.tools.is_empty()).then(|| minijinja::Value::from(self.tools.clone()));
            let (full, answer) = tmpl.render_with_supervised_suffix(&values, tools, thinking)?;
            let (prompt, completion) = full.split_at(answer.start);
            if completion.matches(end.as_str()).count() != 1 || !completion.ends_with(end.as_str()) {
                return Err(TemplateError::new(format!("message {at} is not a single answer closed by the template's end-of-turn marker {end:?}")));
            }
            let context = if segments.is_empty() {
                prompt
            } else {
                // The earlier answer starts where the two prompts part and,
                // rendered as a middle turn, ends at its first end-of-turn marker.
                let shared = previous_prompt.bytes().zip(prompt.bytes()).take_while(|(a, b)| a == b).count();
                let shared = (0..=shared).rev().find(|&n| prompt.is_char_boundary(n)).unwrap_or(0);
                let after = prompt[shared..]
                    .find(end.as_str())
                    .ok_or_else(|| TemplateError::new(format!("the prompt of message {at} does not render the earlier answer closed by the end-of-turn marker {end:?}")))?;
                &prompt[shared + after + end.len()..]
            };
            segments.push(RenderedSegment::context(context));
            let behavior = self.rollout.as_ref().and_then(|r| r.behavior_logprobs[at].clone());
            let behavior_top = self.rollout.as_ref().and_then(|r| r.behavior_top[at].clone());
            let behavior_support = self.rollout.as_ref().and_then(|r| r.behavior_support[at].clone());
            let token_ids = self.rollout.as_ref().and_then(|r| r.token_ids[at].clone());
            let teacher_logprobs = self.rollout.as_ref().and_then(|r| r.teacher_logprobs[at].clone());
            if self.rollout.is_some() {
                // The text after the marker is context (see `Rendered::rollout_answer`).
                let tail = &end[end.trim_end().len()..];
                let sampled = completion.strip_suffix(tail).unwrap_or(completion);
                segments.push(RenderedSegment { text: sampled.to_string(), supervised: true, behavior_logprobs: behavior, behavior_top: behavior_top.clone(), behavior_support: behavior_support.clone(), token_ids, teacher_logprobs, champion_logprobs: self.messages[at].champion_logprobs.clone(), message: at, loss_weight: self.messages[at].loss_weight });
                if !tail.is_empty() {
                    segments.push(RenderedSegment::context(tail));
                }
            } else if !self.messages[at].loss_spans.is_empty() {
                let probe_tools = (!self.tools.is_empty()).then(|| minijinja::Value::from(self.tools.clone()));
                segments.extend(self.until(at + 1).answer_spans(tmpl, at, completion, |probed| {
                    let (full, answer) = tmpl.render_with_supervised_suffix(probed, probe_tools, thinking)?;
                    Ok(full[answer.start..].to_string())
                })?);
            } else {
                segments.push(RenderedSegment { text: completion.to_string(), supervised: true, behavior_logprobs: behavior, behavior_top: behavior_top.clone(), behavior_support: behavior_support.clone(), token_ids, teacher_logprobs, champion_logprobs: self.messages[at].champion_logprobs.clone(), message: at, loss_weight: self.messages[at].loss_weight });
            }
            previous_prompt = prompt.to_string();
        }
        let teacher = match self.rollout.as_ref().and_then(|r| r.teacher.as_ref()) {
            Some(t) => {
                let packed = t.sample.answers_packed(tmpl, thinking)?.ok_or_else(|| TemplateError::new("the teacher's conversation supervises no assistant answer".to_string()))?;
                Some(Teacher { sample: Box::new(packed), inserted: t.inserted })
            }
            None => None,
        };
        let rollout = self.rollout.as_ref().map(|r| r.derived(PerMessage::none(), teacher));
        Ok(Some(ChatSample { messages: Vec::new(), tools: self.tools.clone(), rendered: Some(Rendered { segments }), media: self.media.clone(), rollout }))
    }

    /// This sample as ONE example that supervises messages other than
    /// assistant answers (a tool's observations, a user turn): the
    /// conversation through the last supervised message is rendered once
    /// (without a generation prompt, under the no-think switches when
    /// `thinking` is `false`), and exactly each supervised message's content,
    /// where the template places it, is trained. The template's framing of the
    /// message (its role header, a `<tool_response>` wrapper) is context, so
    /// is everything before, and nothing after the last supervised content is
    /// kept. Earlier assistant turns are context in the form the template
    /// gives a middle turn.
    ///
    /// A template's framing of a message can depend on its neighbours
    /// (Qwen3's joins consecutive tool results into one turn), so no message
    /// boundary is probed. Each content is found by rendering the conversation
    /// with a unique sentinel in its place; the real contents substituted back
    /// must reproduce the real rendering byte for byte.
    ///
    /// `None` when no supervised message is a non-assistant one.
    ///
    /// # Errors
    /// The record also supervises an assistant answer (a record supervises
    /// one or the other), carries rollout data (a policy gradient trains only
    /// the actions a policy sampled), a supervised message is empty, or the
    /// template does not place a supervised content verbatim and exactly once:
    /// no boundary is guessed.
    pub fn observations_in_place(&self, tmpl: &ChatTemplate, thinking: bool) -> Result<Option<ChatSample>, TemplateError> {
        self.refuse_compaction()?;
        if tmpl.encoder().is_some() {
            return Ok(None);
        }
        let supervised: Vec<usize> = (0..self.messages.len()).filter(|&at| self.messages[at].train).collect();
        let Some(&observation) = supervised.iter().find(|&&at| self.messages[at].role != "assistant") else { return Ok(None) };
        let role = &self.messages[observation].role;
        if let Some(&answer) = supervised.iter().find(|&&at| self.messages[at].role == "assistant") {
            return Err(TemplateError::new(format!(
                "messages[{observation}] is a supervised \"{role}\" message and messages[{answer}] a supervised \"assistant\" answer: a record supervises its assistant answers or other messages, not both; split it into two records"
            )));
        }
        if self.rollout.is_some() {
            return Err(TemplateError::new(format!(
                "messages[{observation}]: the record supervises a \"{role}\" message and carries rollout data (a reward, a teacher context, behaviour log-probabilities or sampled ids); a policy gradient trains only the actions a policy sampled, never another message"
            )));
        }
        self.validate().map_err(TemplateError::new)?;
        if let Some(&empty) = supervised.iter().find(|&&at| self.messages[at].content.is_empty()) {
            return Err(TemplateError::new(format!("messages[{empty}]: a supervised message has no content to train")));
        }
        let last = *supervised.last().expect("a supervised message was found");
        let messages = &self.messages[..=last];
        let tools = (!self.tools.is_empty()).then(|| minijinja::Value::from(self.tools.clone()));
        let render = |messages: &[ChatMessage]| {
            let values: Vec<minijinja::Value> = messages.iter().map(|m| m.to_template_value(tmpl.reads_argument_objects())).collect();
            tmpl.render_conversation(minijinja::Value::from(values), tools.clone(), thinking)
        };
        let real = render(messages)?;
        // Sentinels that occur nowhere the record's text or the template's own text could put them.
        let sentinels: Vec<String> = (0u64..)
            .map(|salt| supervised.iter().map(|at| format!("\u{F8FF}brain-supervised-{at}-{salt}\u{F8FF}")).collect::<Vec<_>>())
            .find(|candidates| !candidates.iter().any(|c| real.contains(c.as_str()) || messages.iter().any(|m| m.content.contains(c.as_str()))))
            .expect("some salt is absent from a finite text");
        let mut probed = messages.to_vec();
        for (&at, sentinel) in supervised.iter().zip(&sentinels) {
            probed[at].content = sentinel.clone();
        }
        let probe = render(&probed)?;
        let not_verbatim = |at: usize| TemplateError::new(format!("messages[{at}]: the template does not place the message's content verbatim (unchanged and exactly once) in the conversation it renders, so its supervised span cannot be located; no boundary is guessed"));
        let (mut segments, mut rebuilt, mut from) = (Vec::with_capacity(2 * supervised.len()), String::with_capacity(real.len()), 0);
        for (&at, sentinel) in supervised.iter().zip(&sentinels) {
            if probe.matches(sentinel.as_str()).count() != 1 {
                return Err(not_verbatim(at));
            }
            let start = from + probe[from..].find(sentinel.as_str()).ok_or_else(|| not_verbatim(at))?;
            let (context, content) = (&probe[from..start], &messages[at].content);
            rebuilt.push_str(context);
            rebuilt.push_str(content);
            segments.push(RenderedSegment::context(context));
            chat_spans::check_message(at, content, &messages[at].loss_spans)?;
            segments.extend(RenderedSegment::weighted(content, 0, &messages[at], at));
            from = start + sentinel.len();
        }
        rebuilt.push_str(&probe[from..]);
        if rebuilt != real {
            return Err(not_verbatim(supervised.iter().copied().find(|&at| !real.contains(messages[at].content.as_str())).unwrap_or(observation)));
        }
        Ok(Some(ChatSample { messages: Vec::new(), tools: self.tools.clone(), rendered: Some(Rendered { segments }), media: self.media.clone(), rollout: None }))
    }

    /// Whether the last message is the only supervised one and it is an
    /// assistant turn: the shape [`ChatSample::final_turn_as_asked`] masks
    /// exactly whatever the context holds.
    #[must_use]
    pub fn supervises_only_final_turn(&self) -> bool {
        self.messages.last().is_some_and(|m| m.train && m.role == "assistant") && self.messages.iter().filter(|m| m.train).count() == 1
    }

    /// Whether the context before the last message holds a tool call or a tool
    /// result, which a template may render differently there than when it is
    /// the whole conversation.
    #[must_use]
    pub fn context_holds_tool_turns(&self) -> bool {
        self.messages.split_last().is_some_and(|(_, context)| context.iter().any(|m| m.role == "tool" || !m.tool_calls.is_empty()))
    }

    /// This sample as a single example when only its last message is
    /// supervised (see [`ChatSample::supervises_only_final_turn`]), masked at
    /// the one boundary between the prompt its context renders and the answer
    /// ([`ChatTemplate::render_with_supervised_suffix`]); `None` for any other
    /// record, which keeps the whole-conversation mask (and its refusals) or
    /// [`ChatSample::answers_as_asked`].
    ///
    /// # Errors
    /// The template renders the answer so that it does not follow its prompt.
    pub fn final_turn_as_asked(&self, tmpl: &ChatTemplate, thinking: bool) -> Result<Option<ChatSample>, TemplateError> {
        self.refuse_compaction()?;
        if tmpl.encoder().is_some() {
            return Ok(None);
        }
        if !self.supervises_only_final_turn() {
            return Ok(None);
        }
        self.rendered_final_turn(tmpl, thinking, self.rollout.is_some()).map(Some)
    }

    /// A raw-text record (`{"text": ...}`): one supervised stretch of text and no conversation. It encodes as
    /// [`crate::text_record::encode_document`] says, whatever the chat template.
    #[must_use]
    pub fn document(text: impl Into<String>) -> ChatSample {
        let segment = RenderedSegment { text: text.into(), supervised: true, behavior_logprobs: None, behavior_top: None, behavior_support: None, token_ids: None, teacher_logprobs: None, champion_logprobs: None, message: 0, loss_weight: 1.0 };
        ChatSample { rendered: Some(Rendered { segments: vec![segment] }), ..ChatSample::default() }
    }

    /// The text of a raw-text record ([`Self::document`]); `None` for a conversation.
    #[must_use]
    pub fn document_text(&self) -> Option<&str> {
        match (&self.rendered, self.messages.is_empty(), &self.rollout) {
            (Some(Rendered { segments }), true, None) => match segments.as_slice() {
                [only] if only.supervised => Some(&only.text),
                _ => None,
            },
            _ => None,
        }
    }

    /// The conversation obeys [`check_tool_pairing`].
    pub fn validate(&self) -> Result<(), String> {
        check_tool_pairing(&self.messages)
    }

    /// [`ChatSample::encode_with`] at the default [`RenderOpts`].
    pub fn encode(&self, tok: &dyn Tokenizer, tmpl: &ChatTemplate) -> Result<(Vec<u32>, Vec<bool>), TemplateError> {
        self.encode_with(tok, tmpl, RenderOpts::default())
    }

    /// Encode to `(ids, mask)` by rendering the WHOLE conversation through
    /// `tmpl` once (via [`ChatTemplate::render_with_message_boundaries`]),
    /// then encoding each message's own byte range of that single rendered
    /// text and concatenating -- so tool-call/tool-response framing,
    /// think-block placement, the BOS the template writes and the end-of-turn
    /// token closing each assistant turn all come from the checkpoint's OWN
    /// template, not an ad-hoc approximation. A message's whole range is
    /// masked by its `train` flag, so a trained assistant turn trains its
    /// end-of-turn token too: that token is how the model learns to stop.
    /// Refuses a conversation that breaks [`check_tool_pairing`], so no
    /// training path can encode corrupt tool pairing. Fails (does not silently mismask) if the template's rendering of some
    /// message is not prefix-stable -- see `render_with_message_boundaries`'s
    /// doc for exactly when that happens.
    /// How a preference candidate or a feedback completion is trained. A continuation (more than one supervised turn,
    /// or assistant turns in its context) is trained the way packed SFT trains a dialogue: each answer as the model was
    /// asked for it ([`Self::answers_packed`], thinking mode), so the reasoning a template strips from history is never
    /// asked to be prefix-stable. A single answer after a plain prompt keeps [`Self::encode_with`]'s whole-record
    /// rendering, and with it [`RenderOpts::keep_reasoning`].
    ///
    /// # Errors
    /// As [`Self::answers_packed`] and [`Self::encode_with`].
    pub fn encode_candidate(&self, tok: &dyn Tokenizer, tmpl: &ChatTemplate, opts: RenderOpts) -> Result<(Vec<u32>, Vec<bool>), TemplateError> {
        let continuation = self.messages.iter().filter(|m| m.train).count() > 1 || self.messages.iter().any(|m| !m.train && m.role == "assistant");
        if continuation {
            if let Some(packed) = self.answers_packed(tmpl, true)? {
                return packed.encode_with(tok, tmpl, opts);
            }
        }
        self.encode_with(tok, tmpl, opts)
    }

    pub fn encode_with(&self, tok: &dyn Tokenizer, tmpl: &ChatTemplate, opts: RenderOpts) -> Result<(Vec<u32>, Vec<bool>), TemplateError> {
        self.encode_rollout(tok, tmpl, opts).map(|e| (e.ids, e.mask))
    }

    /// [`ChatSample::encode_with`] that also places the behaviour log-probabilities the collector recorded
    /// ([`Rollout`]): `behavior[t]` is token `t`'s, NaN where none was recorded.
    ///
    /// A supervised answer's log-probabilities are placed on the tokens of the answer as the template renders it after
    /// its prompt ([`ChatSample::answers_as_asked`], [`ChatSample::answers_packed`]), and there must be exactly one
    /// per token. The whole-conversation mask also supervises the header of an assistant turn, which no sampler
    /// sampled, so a sample that still holds its messages and carries log-probabilities is refused.
    ///
    /// # Errors
    /// As [`ChatSample::encode_with`]; the log-probabilities of an answer do not number its tokens; a sample of whole
    /// messages carries log-probabilities.
    pub fn encode_rollout(&self, tok: &dyn Tokenizer, tmpl: &ChatTemplate, opts: RenderOpts) -> Result<EncodedSample, TemplateError> {
        let mut encoded = self.encode_own(tok, tmpl, opts)?;
        if let Some(teacher) = self.rollout.as_ref().and_then(|r| r.teacher.as_ref()) {
            let (t_ids, t_mask) = teacher.sample.encode_with(tok, tmpl, opts)?;
            let student: Vec<u32> = encoded.ids.iter().zip(&encoded.mask).filter(|(_, m)| **m).map(|(i, _)| *i).collect();
            let seen: Vec<u32> = t_ids.iter().zip(&t_mask).filter(|(_, m)| **m).map(|(i, _)| *i).collect();
            if student != seen {
                return Err(TemplateError::new(format!(
                    "\"teacher_context\": the teacher's rendering supervises {} tokens and the student's {}, and the assistant tokens differ between the two renderings (the chat template renders an answer differently once the teacher's messages are in the conversation); the teacher's log-probabilities would not be those of the student's tokens",
                    seen.len(),
                    student.len()
                )));
            }
            encoded.teacher = Some((t_ids, t_mask));
        }
        Ok(encoded)
    }

    /// [`ChatSample::encode_rollout`] of this sample's own conversation, without its teacher.
    fn encode_own(&self, tok: &dyn Tokenizer, tmpl: &ChatTemplate, opts: RenderOpts) -> Result<EncodedSample, TemplateError> {
        if let Some(text) = self.document_text() {
            // No template and no turn: the document as `pretrain` encodes it, every position supervised.
            let ids = crate::text_record::encode_document(tok, text).map_err(TemplateError::new)?;
            let (mask, behavior) = (vec![true; ids.len()], vec![f32::NAN; ids.len()]);
            return Ok(EncodedSample { ids, mask, behavior, ..EncodedSample::default() });
        }
        if let Some(Rendered { segments }) = &self.rendered {
            let (mut ids, mut mask, mut behavior, mut weights, mut teacher, mut champion) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut top_parts: Vec<(usize, Option<&BehaviorTop>)> = Vec::new();
            let mut support_parts: Vec<(usize, Option<&BehaviorSupport>)> = Vec::new();
            let mut answer = 0;
            let mut context = "";
            // A record of several answers that names the ids a request held is a session-merged record: every later
            // answer is exact only in the context its sampler saw, which only its request's own ids can show (the
            // template may render the session otherwise than it was sent), so each must name them.
            let merged_session = segments.iter().any(|s| s.supervised && s.token_ids.as_ref().is_some_and(|t| t.prompt.is_some()));
            for RenderedSegment { text, supervised, behavior_logprobs, behavior_top, behavior_support, token_ids, teacher_logprobs, champion_logprobs, message, loss_weight } in segments {
                if merged_session && *supervised && answer > 0 && behavior_logprobs.is_some() && token_ids.as_ref().is_none_or(|s| s.prompt.is_none()) {
                    let field = format!("messages[{message}].prompt_token_ids");
                    return Err(TemplateError::of_record(RecordFault::new(RecordRule::SessionNotAppendOnly, &field), format!(
                        "{field}: supervised answer {answer} of a session-merged record carries behaviour log-probabilities without \"token_ids\" and \"prompt_token_ids\", so nothing shows that its request extended the session so far (the context the trainer would score it in); name both on every answer of a merged session, or send the session as one record per call"
                    )));
                }
                let encoded = match token_ids {
                    Some(sampled) => {
                        let thinking_open = context.ends_with("<think>\n");
                        check_sampled(tok, tmpl, &ids, text, sampled, thinking_open, *message, answer)?;
                        sampled.answer.clone()
                    }
                    None => tok.encode(text),
                };
                match behavior_logprobs {
                    Some(lps) if lps.len() == encoded.len() => behavior.extend_from_slice(lps),
                    Some(lps) => {
                        let field = format!("messages[{message}].behavior_logprobs");
                        let what = if token_ids.is_some() { "the sampled \"token_ids\" number" } else { "the answer encodes to (the answer as the chat template renders it after its prompt, with its end-of-turn marker and not the whitespace after it)" };
                        return Err(TemplateError::of_record(RecordFault::new(RecordRule::BehaviorLogprobCount, &field), format!(
                            "{field}: \"behavior_logprobs\" of supervised answer {answer} holds {} values, and {what} {} tokens",
                            lps.len(),
                            encoded.len()
                        )))
                    }
                    None => behavior.extend(std::iter::repeat_n(f32::NAN, encoded.len())),
                }
                // The top-k numbers the same tokens as `behavior_logprobs`, which were just checked against them.
                top_parts.push((encoded.len(), behavior_top.as_ref()));
                support_parts.push((encoded.len(), behavior_support.as_ref()));
                match teacher_logprobs {
                    Some(lps) if lps.len() == encoded.len() => teacher.extend_from_slice(lps),
                    Some(lps) => {
                        let field = format!("messages[{message}].teacher_logprobs");
                        return Err(TemplateError::of_record(RecordFault::new(RecordRule::TeacherLogprobCount, &field), format!(
                            "{field}: \"teacher_logprobs\" of supervised answer {answer} holds {} values, and the answer is {} tokens (the sampled \"token_ids\", or the answer as the chat template renders it after its prompt with its end-of-turn marker); a teacher scores the tokens the student sampled, one log-probability each",
                            lps.len(),
                            encoded.len()
                        )));
                    }
                    None => teacher.extend(std::iter::repeat_n(f32::NAN, encoded.len())),
                }
                match champion_logprobs {
                    Some(lps) if lps.len() == encoded.len() => champion.extend_from_slice(lps),
                    Some(lps) => {
                        let field = format!("messages[{message}].champion_logprobs");
                        return Err(TemplateError::of_record(RecordFault::new(RecordRule::ChampionLogprobs, &field), format!(
                            "{field}: \"champion_logprobs\" of supervised answer {answer} holds {} values, and the answer trains {} tokens (the answer as the chat template renders it after its prompt, its end-of-turn marker and what follows it included); the champion scores each token the answer trains, one log-probability each",
                            lps.len(),
                            encoded.len()
                        )));
                    }
                    None => champion.extend(std::iter::repeat_n(f32::NAN, encoded.len())),
                }
                if !*supervised {
                    context = text;
                }
                answer += usize::from(*supervised);
                mask.extend(std::iter::repeat_n(*supervised, encoded.len()));
                weights.extend(std::iter::repeat_n(if *supervised { *loss_weight } else { 1.0 }, encoded.len()));
                ids.extend(encoded);
            }
            let loss_weights = weights.iter().any(|&w| w != 1.0).then_some(weights);
            let teacher_logprobs = if teacher.iter().any(|t| !t.is_nan()) { teacher } else { Vec::new() };
            let champion_logprobs = if champion.iter().any(|c| !c.is_nan()) { champion } else { Vec::new() };
            let behavior_top = BehaviorTop::assemble(&top_parts).map_err(TemplateError::new)?;
            let behavior_support = BehaviorSupport::assemble(&support_parts);
            return Ok(EncodedSample { ids, mask, behavior, loss_weights, teacher: None, teacher_logprobs, champion_logprobs, truncated: self.rollout.as_ref().is_some_and(|r| r.truncated), behavior_top, behavior_support, provenance: self.provenance() });
        }
        self.refuse_compaction()?;
        if let Some(at) = self.messages.iter().position(|m| m.champion_logprobs.is_some()) {
            let field = format!("messages[{at}].champion_logprobs");
            return Err(TemplateError::of_record(RecordFault::new(RecordRule::ChampionLogprobs, &field), format!(
                "{field}: \"champion_logprobs\" are placed on an answer rendered as the model is asked for it; this sample still holds whole messages, whose mask also covers each turn's header (render it with answers_as_asked or answers_packed)"
            )));
        }
        if self.rollout.as_ref().is_some_and(|r| r.has_behavior() || r.has_teacher_logprobs()) {
            return Err(TemplateError::new("\"behavior_logprobs\" and \"teacher_logprobs\" are placed on an answer rendered as the model is asked for it; this sample still holds whole messages (render it with answers_as_asked or answers_packed)".to_string()));
        }
        self.validate().map_err(TemplateError::new)?;
        if let Some(encoder) = tmpl.encoder() {
            if let Some(at) = self.messages.iter().position(|m| m.loss_weight != 1.0) {
                return Err(TemplateError::new(format!("messages[{at}]: this family's own chat encoding does not weight the loss per message; drop \"loss_weight\"")));
            }
            if let Some(at) = self.messages.iter().position(|m| !m.loss_spans.is_empty()) {
                return Err(TemplateError::new(format!("messages[{at}]: this family's own chat encoding does not weight stretches of a message; drop \"loss_spans\"")));
            }
            let tools = serde_json::to_string(&self.tools).map_err(|e| TemplateError::new(format!("tools: {e}")))?;
            let (ids, mask) = encoder.encode(tok, &wire_messages(&self.messages), &tools).map_err(TemplateError::new)?;
            let behavior = vec![f32::NAN; ids.len()];
            return Ok(EncodedSample { ids, mask, behavior, loss_weights: None, teacher: None, teacher_logprobs: Vec::new(), champion_logprobs: Vec::new(), truncated: self.rollout.as_ref().is_some_and(|r| r.truncated), behavior_top: None, behavior_support: None, provenance: self.provenance() });
        }
        let messages: Vec<ChatMessage> = if opts.keep_reasoning {
            self.messages
                .iter()
                .map(|m| if m.role == "assistant" && m.train { ChatMessage { content: m.content.replace(THINK_END, THINK_END_SENTINEL), ..m.clone() } } else { m.clone() })
                .collect()
        } else {
            self.messages.clone()
        };
        let values: Vec<minijinja::Value> = messages.iter().map(|m| m.to_template_value(tmpl.reads_argument_objects())).collect();
        let tools = (!self.tools.is_empty()).then(|| minijinja::Value::from(self.tools.clone()));
        let (full, ranges) = tmpl.render_with_message_boundaries(&values, tools.clone())?;
        let restore = |text: &str| if opts.keep_reasoning { text.replace(THINK_END_SENTINEL, THINK_END) } else { text.to_string() };

        let mut ids = Vec::new();
        let mut mask = Vec::new();
        let mut weights = Vec::new();
        for (at, (m, range)) in self.messages.iter().zip(ranges).enumerate() {
            let text = restore(&full[range]);
            if m.train && !m.loss_spans.is_empty() {
                chat_spans::check_message(at, &m.content, &m.loss_spans)?;
                let offset = chat_spans::locate::<TemplateError>(at, &m.content, &text, |sentinel| {
                    let mut probed = values.clone();
                    probed[at] = ChatMessage { content: sentinel.to_string(), ..messages[at].clone() }.to_template_value(tmpl.reads_argument_objects());
                    let (full, ranges) = tmpl.render_with_message_boundaries(&probed, tools.clone())?;
                    Ok(restore(&full[ranges[at].clone()]))
                })?;
                for (piece, weight) in chat_spans::pieces(&text, offset, &m.loss_spans, m.loss_weight) {
                    let tid = tok.encode(piece);
                    mask.extend(std::iter::repeat_n(weight.is_some(), tid.len()));
                    weights.extend(std::iter::repeat_n(weight.unwrap_or(1.0), tid.len()));
                    ids.extend(tid);
                }
                continue;
            }
            let tid = tok.encode(&text);
            mask.extend(std::iter::repeat_n(m.train, tid.len()));
            weights.extend(std::iter::repeat_n(if m.train { m.loss_weight } else { 1.0 }, tid.len()));
            ids.extend(tid);
        }
        let behavior = vec![f32::NAN; ids.len()];
        let loss_weights = weights.iter().any(|&w| w != 1.0).then_some(weights);
        Ok(EncodedSample { ids, mask, behavior, loss_weights, teacher: None, teacher_logprobs: Vec::new(), champion_logprobs: Vec::new(), truncated: self.rollout.as_ref().is_some_and(|r| r.truncated), behavior_top: None, behavior_support: None, provenance: self.provenance() })
    }

    /// Where the sample's rollout came from (nothing for an imitation sample).
    fn provenance(&self) -> Provenance {
        self.rollout.as_ref().map(Rollout::provenance).unwrap_or_default()
    }

    /// This record as the contexts its answers were asked in ([`ChatMessage::compaction`]): one sample per context
    /// that supervises something, in order. Before the first compaction the context is the history from the start;
    /// after a compaction it is the leading system messages, the compaction's summary and what follows it up to the
    /// next one, never the conversation the summary replaced. A rollout's per-answer data travels with its answer and
    /// every sample is the same rollout. A record without a compaction is its own one sample.
    ///
    /// # Errors
    /// The record carries a teacher context, which is inserted at an index into the whole record (the record
    /// boundary refuses it; a sample built by hand is refused here too).
    pub fn compacted_views(&self) -> Result<Vec<ChatSample>, String> {
        if !self.messages.iter().any(|m| m.compaction) {
            return Ok(vec![self.clone()]);
        }
        if self.rollout.as_ref().is_some_and(|r| r.teacher.is_some()) {
            return Err("a compacted trajectory carries a teacher context, which is inserted at an index into the whole record".to_string());
        }
        Ok(compaction_contexts(&self.messages)
            .into_iter()
            .filter(|context| context.iter().any(|&i| self.messages[i].train))
            .map(|context| {
                let messages = context.iter().map(|&i| ChatMessage { compaction: false, ..self.messages[i].clone() }).collect();
                let rollout = self.rollout.as_ref().map(|r| r.derived(r.messages(&context), None));
                ChatSample { messages, tools: self.tools.clone(), rendered: None, media: self.media.clone(), rollout }
            })
            .collect())
    }

    /// Refuse to render a record that still holds a compaction as one conversation: its later answers were asked
    /// after the summary, not after the history it replaced ([`Self::compacted_views`] cuts it first).
    fn refuse_compaction(&self) -> Result<(), TemplateError> {
        match self.messages.iter().position(|m| m.compaction) {
            Some(at) => Err(TemplateError::of_record(
                RecordFault::new(RecordRule::Compaction, &format!("messages[{at}].compaction")),
                format!("messages[{at}].compaction: the record is a compacted trajectory, whose answers were asked in different contexts; cut it into them first (compacted_views)"),
            )),
            None => Ok(()),
        }
    }

    /// Whether an answer is a rehearsal answer ([`ChatMessage::champion_logprobs`]), which only an answer rendered as
    /// asked can place.
    #[must_use]
    pub fn carries_champion_logprobs(&self) -> bool {
        self.messages.iter().any(|m| m.champion_logprobs.is_some())
    }

    /// Whether any message carries behaviour log-probabilities, which only an answer rendered as asked can place.
    #[must_use]
    pub fn carries_behavior_logprobs(&self) -> bool {
        self.rollout.as_ref().is_some_and(Rollout::has_behavior)
    }

    /// Parse bench's `generic-messages-v2` JSONL export: one packed sample
    /// per line, `{"messages":[{"role","content","train",...}], "tools":[...]}`.
    /// Deserializes DIRECTLY into the strict, `deny_unknown_fields` wire
    /// structs below (never through an intermediate `serde_json::Value` --
    /// that would both permit `.unwrap_or(default)`-style silent coercion
    /// AND lose `tools`' JSON key order, since the workspace's `serde_json`
    /// does not build with `preserve_order`; `WireRecord.tools` is typed
    /// `minijinja::Value` specifically so serde deserializes it order-
    /// preservingly on its own, independent of that). A missing/mistyped/
    /// unexpected field is a hard parse error naming the exact line and
    /// field, not a silent default that only produces a wrong answer
    /// downstream when some particular record happens to hit the gap.
    /// `messages[].train` is REQUIRED on every message -- a record with no
    /// explicit supervision boundary is rejected rather than silently
    /// treated as all-context or all-trained (either would be a silent
    /// no-op or a silent prompt-leak into the loss). bench independently
    /// enforces the SAME schema before writing
    /// (`benchlib/datasets/formats/schema.py`, `validate_record`), so a
    /// malformed export fails the bench build, not just the brain read.
    ///
    /// `train` may mark any message, not only an assistant answer: a record
    /// that supervises other messages (a tool's results, a user turn) trains
    /// their contents where the template places them
    /// ([`ChatSample::observations_in_place`]), and may not also supervise an
    /// answer. `messages[].loss_weight` (optional, only on a message whose
    /// `train` is true, a finite number above 0, default 1.0) weighs that
    /// message's supervised tokens in the loss: the run's loss is
    /// `sum(w * CE)` over the supervised tokens divided by their count, so 0.3
    /// gives the message 0.3 of the gradient it would otherwise get. It is
    /// refused elsewhere and on a rollout record (rule `loss_weight`).
    /// A supervised assistant answer of an imitation record may carry
    /// `champion_logprobs`, the champion's log-probability of each token it
    /// trains, which makes those tokens rehearsal tokens
    /// ([`ChatMessage::champion_logprobs`], rule `champion_logprobs`). An
    /// unsupervised message marked `"compaction": true` is the summary that
    /// replaced the conversation before it ([`ChatMessage::compaction`],
    /// [`ChatSample::compacted_views`], rule `compaction`).
    ///
    /// A line may instead be a raw-text record, `{"text": ...}` ([`crate::text_record`], [`Self::document`]): a
    /// document trained whole with no conversation. A file holds one kind of line, never both.
    pub fn from_jsonl(path: &Path) -> io::Result<Vec<ChatSample>> {
        Self::from_jsonl_with(path, &TextOnly::TRAINER)
    }

    /// [`Self::from_jsonl`] for a model that may read images: a message's `content` may also be a list of parts,
    /// `{"type": "text", "text": ...}` and `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`
    /// (the OpenAI shape the serving API takes), and `reader` turns each image part into the prompt text that stands
    /// for it. The decoded files travel on the sample ([`ChatSample::media`]). A reader that reads no images
    /// ([`TextOnly`]) refuses a record with an image part, naming the line.
    pub fn from_jsonl_with(path: &Path, reader: &dyn ImageReader) -> io::Result<Vec<ChatSample>> {
        let text = std::fs::read_to_string(path)?;
        let mut out: Vec<ChatSample> = Vec::new();
        for (lineno, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let refuse = |why: String| io::Error::new(io::ErrorKind::InvalidData, format!("{}:{}: {why}", path.display(), lineno + 1));
            let sample = Self::from_json_line_with(line, reader).map_err(|e| refuse(e.to_string()))?;
            if let Some(first) = out.first() {
                if first.document_text().is_some() != sample.document_text().is_some() {
                    return Err(refuse(MIXED_KINDS.to_string()));
                }
            }
            out.push(sample);
        }
        Ok(out)
    }

    /// One record of a dataset file, as [`Self::from_jsonl_with`] reads each line of it.
    /// A refusal that breaks a rule of the training-record contract carries it typed ([`RecordError::fault`]).
    pub fn from_json_line_with(line: &str, reader: &dyn ImageReader) -> Result<ChatSample, RecordError> {
        if crate::text_record::is_text_line(line) {
            let text = crate::text_record::parse_line(line)?;
            if text.trim().is_empty() {
                return Err("\"text\" is empty".to_string().into());
            }
            return Ok(ChatSample::document(text));
        }
        let record: WireRecord = serde_json::from_str(line).map_err(|e| e.to_string())?;
        sample_from_wire(record, reader)
    }
}

/// Why a dataset of conversations and raw-text records is refused: a dataset trains as one kind.
pub const MIXED_KINDS: &str = "a dataset holds either chat records (\"messages\") or raw-text records (\"text\"), not both; this line is not the kind of the first record";

// ===================== strict wire schema =====================
//
// bench's generic-messages-v2 export is the one true wire contract this
// parses; the shape lives in bench's benchlib/datasets/formats/messages.py
// (render_generic_messages_v2) and benchlib/datasets/segment.py
// (extract_packed_sample). Deserializing into typed, `deny_unknown_fields`
// structs (rather than indexing a raw serde_json::Value with `.unwrap_or(..)`
// fallbacks) means a missing/mistyped/unexpected field is a hard parse error
// naming exactly which field and line, not a silent default that only shows
// up as a wrong answer downstream when some particular record happens to hit
// the gap -- matching the precedent in checkpoint::st::ModelCard (required
// fields are plain, non-Option types; only genuinely optional fields are
// `Option<T>`).

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct WireRecord {
    messages: Vec<WireMessage>,
    /// `minijinja::Value`, not `serde_json::Value` -- see `from_jsonl`'s doc.
    #[serde(default)]
    tools: Vec<minijinja::Value>,
    #[allow(dead_code)]
    #[serde(default)]
    metadata: serde_json::Value,
    /// Version 1's precomputed advantage, read only to refuse it by name ([`crate::chat_rollout`]).
    #[serde(default)]
    advantage: Option<serde_json::Value>,
    /// The verifier's reward for the rollout this record is one call of ([`crate::chat_rollout`]).
    #[serde(default)]
    reward: Option<serde_json::Value>,
    /// The group of rollouts the reward is compared within ([`crate::chat_rollout`]).
    #[serde(default)]
    group: Option<String>,
    /// Which rollout of the group the record is one call of ([`crate::chat_rollout`]).
    #[serde(default)]
    rollout: Option<String>,
    /// The tokenizer the sampler encoded the rollout with ([`crate::chat_rollout`]).
    #[serde(default)]
    tokenizer_digest: Option<String>,
    /// The rollout did not reach an outcome ([`crate::chat_rollout`]).
    #[serde(default)]
    truncated: bool,
    /// The record only sets its group's baseline ([`crate::chat_rollout`]).
    #[serde(default)]
    baseline_only: bool,
    /// Messages only the teacher of a self-distillation run is shown ([`crate::chat_rollout`]).
    #[serde(default)]
    teacher_context: Option<WireTeacherContext>,
    /// The oldest policy version behind the record ([`crate::chat_rollout`]).
    #[serde(default)]
    policy_version: Option<serde_json::Value>,
    /// The sampling controls the decoder applied ([`crate::chat_rollout`]).
    #[serde(default)]
    sampler: Option<serde_json::Value>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct WireTeacherContext {
    /// The index of the record's message the privileged messages are inserted before.
    at: usize,
    messages: Vec<WireTeacherMessage>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct WireTeacherMessage {
    role: WireRole,
    content: String,
}

#[derive(Clone, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum WireRole {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WireMessage {
    pub(crate) role: WireRole,
    /// Required: bench's exporter always writes this key (possibly `""`),
    /// never omits it -- an absent `content` is a real shape violation, not
    /// something to paper over with a default.
    pub(crate) content: WireContent,
    #[serde(default)]
    pub(crate) tool_calls: Vec<WireToolCall>,
    /// Only meaningful on `WireRole::Tool`.
    #[serde(default)]
    pub(crate) tool_call_id: Option<String>,
    /// Only meaningful on `WireRole::Assistant`: the reasoning before the turn.
    #[serde(default)]
    pub(crate) reasoning_content: Option<String>,
    /// No default: a message with no explicit supervision boundary is
    /// rejected rather than silently treated as all-context or all-trained.
    pub(crate) train: bool,
    /// Only on a supervised assistant message: what the sampler gave each token of the answer
    /// ([`crate::chat_rollout`]).
    #[serde(default)]
    pub(crate) behavior_logprobs: Option<serde_json::Value>,
    /// Only beside `behavior_logprobs`: the sampler's top-k ids and log-probabilities at each token of the answer
    /// ([`crate::chat_rollout`]).
    #[serde(default)]
    pub(crate) behavior_top_ids: Option<serde_json::Value>,
    #[serde(default)]
    pub(crate) behavior_top_logprobs: Option<serde_json::Value>,
    /// Only beside `behavior_logprobs`: the support a cut sampler drew each token of the answer from and the token's
    /// log-probability within it ([`crate::chat_rollout`]).
    #[serde(default)]
    pub(crate) behavior_support_offsets: Option<serde_json::Value>,
    #[serde(default)]
    pub(crate) behavior_support_ids: Option<serde_json::Value>,
    #[serde(default)]
    pub(crate) behavior_support_logprobs: Option<serde_json::Value>,
    /// Only on a supervised assistant message: the ids the sampler generated for the answer ([`crate::chat_rollout`]).
    #[serde(default)]
    pub(crate) token_ids: Option<Vec<u32>>,
    /// Only beside `token_ids`: the ids the sampler was given before the answer ([`crate::chat_rollout`]).
    #[serde(default)]
    pub(crate) prompt_token_ids: Option<Vec<u32>>,
    /// Only on a supervised message: the weight of its tokens in the loss ([`ChatMessage::loss_weight`]).
    #[serde(default)]
    pub(crate) loss_weight: Option<f32>,
    /// Only on a supervised message with a string content: stretches of it that weigh differently in the loss
    /// ([`ChatMessage::loss_spans`]), offsets in characters.
    #[serde(default)]
    pub(crate) loss_spans: Option<Vec<chat_spans::WireLossSpan>>,
    /// Only on a supervised assistant message: a teacher model's log-probability of each token of the answer, for
    /// token-level distillation ([`crate::chat_rollout`]).
    #[serde(default)]
    pub(crate) teacher_logprobs: Option<serde_json::Value>,
    /// Only on a supervised assistant message: a teacher model's log-probability of the answer's text, for
    /// sequence-level distillation ([`crate::chat_rollout`]).
    #[serde(default)]
    pub(crate) teacher_logprob: Option<serde_json::Value>,
    /// Only on a supervised assistant message of a supervised (imitation) record: the champion's log-probability of
    /// each token the answer trains, for rehearsal ([`ChatMessage::champion_logprobs`]).
    #[serde(default)]
    pub(crate) champion_logprobs: Option<serde_json::Value>,
    /// Only on an unsupervised message of a supervised or rollout record: the message is the summary that replaced
    /// the conversation before it ([`ChatMessage::compaction`]).
    #[serde(default)]
    pub(crate) compaction: bool,
}

#[derive(Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WireToolCall {
    #[serde(default)]
    id: Option<String>,
    #[allow(dead_code)]
    #[serde(default)]
    r#type: Option<String>,
    pub(crate) function: WireFunction,
}

#[derive(Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WireFunction {
    pub(crate) name: String,
    /// OpenAI wire format requires a JSON-ENCODED STRING here, not a nested
    /// object -- bench's `_stringify_tool_call_arguments` (messages.py)
    /// writes it that way. Typed as `String` so serde itself rejects a
    /// record that regresses to the old (pre-fix) object shape, instead of
    /// silently accepting it and later double-encoding it into the rendered
    /// <tool_call> block.
    pub(crate) arguments: String,
}

/// `deny_unknown_fields` typed parsing (above) is STRUCTURAL validation only
/// -- the right fields, the right types. It cannot catch a well-typed field
/// that is still nonsense: `arguments` that types-check as a string but
/// isn't actually valid JSON, or a tool response whose `tool_call_id` names
/// no tool call anyone ever made. Both are semantically malformed input a
/// permissive parser would happily pass through to training as garbled
/// `<tool_call>` text or a tool response in the wrong place -- the "only
/// shows up when a particular field takes some particular value" failure
/// mode. See AGENTS.md "Validate everything crossing into brain from
/// outside" -- this is that rule's brain-side half for bench's export;
/// `benchlib/datasets/formats/schema.py`'s `validate_record` (structural)
/// plus `build.py`'s automatic tool-call-resolution check (semantic) are the
/// bench-side half.
fn sample_from_wire(mut record: WireRecord, reader: &dyn ImageReader) -> Result<ChatSample, RecordError> {
    if record.messages.is_empty() {
        return Err("\"messages\" is empty".to_string().into());
    }
    let mut weighted = check_loss_weights(&record.messages)?.map(|at| format!("messages[{at}].loss_weight"));
    let mut spans = Vec::with_capacity(record.messages.len());
    let mut champions = Vec::with_capacity(record.messages.len());
    let mut compactions = Vec::with_capacity(record.messages.len());
    for (at, m) in record.messages.iter_mut().enumerate() {
        let content = match &m.content {
            WireContent::Text(text) => Some(text.as_str()),
            WireContent::Parts(_) => None,
        };
        let given = m
            .loss_spans
            .take()
            .map(|wire| chat_spans::from_wire(at, m.train, content, &wire))
            .transpose()
            .map_err(|fault| RecordError::of(RecordFault::new(RecordRule::LossWeight, &fault.field), fault.to_string()))?;
        let champion = m.champion_logprobs.take().map(|values| check_champion(at, m, given.is_some(), &values)).transpose()?;
        champions.push(champion);
        compactions.push(std::mem::take(&mut m.compaction));
        if given.is_some() && weighted.is_none() {
            weighted = Some(format!("messages[{at}].loss_spans"));
        }
        spans.push(given.unwrap_or_default());
    }
    let WireConversation { mut messages, media, top, support, mut sampled, teacher_logprob } = messages_from_wire_with(record.messages, reader)?;
    for (((m, spans), champion), compaction) in messages.iter_mut().zip(spans).zip(champions).zip(compactions) {
        m.loss_spans = spans;
        m.champion_logprobs = champion;
        m.compaction = compaction;
    }
    check_compactions(&messages, record.teacher_context.is_some(), !media.is_empty())?;
    reader.check_record(&media)?;
    let teacher = record.teacher_context.map(|context| teacher_view(&messages, &record.tools, &media, context)).transpose()?;
    if record.advantage.is_some() {
        return Err(RecordError::of(
            RecordFault::new(RecordRule::AdvantageRemoved, "advantage"),
            "advantage: training-record contract v2 removed the precomputed \"advantage\"; give the rollout's \"reward\" and its \"group\" (the rollouts it is compared with) and the trainer computes the advantage of each rollout in its group, by the run's advantage normalisation".to_string(),
        ));
    }
    let named_rollout = record.rollout.is_some();
    let mut outcome = match (&record.reward, record.group) {
        (Some(reward), Some(group)) => {
            let reward = chat_rollout::check_reward(reward)?;
            chat_rollout::check_key("group", &group)?;
            let member = match record.rollout {
                Some(key) => {
                    chat_rollout::check_key("rollout", &key)?;
                    chat_rollout::Member::Named(key)
                }
                None => chat_rollout::Member::of_record(),
            };
            Some(chat_rollout::Outcome { reward, group, member, teacher_log_ratio: None })
        }
        (Some(_), None) => return Err(RecordError::of(RecordFault::new(RecordRule::MissingGroup, "group"), "group: the record has a \"reward\" and no \"group\"; a reward is compared with the other rollouts of its group".to_string())),
        (None, Some(_)) => return Err(RecordError::of(RecordFault::new(RecordRule::MissingReward, "reward"), "reward: the record has a \"group\" and no \"reward\"".to_string())),
        (None, None) if record.rollout.is_some() => return Err(RecordError::of(RecordFault::new(RecordRule::MissingGroup, "group"), "group: \"rollout\" names a rollout of a group, and the record has no \"group\"".to_string())),
        (None, None) => None,
    };
    if let Some(digest) = &record.tokenizer_digest {
        chat_rollout::check_tokenizer_digest(digest)?;
    }
    let policy_version = record.policy_version.as_ref().map(chat_rollout::check_policy_version).transpose()?;
    let sampler = record.sampler.as_ref().map(chat_rollout::SamplerDecl::from_wire).transpose()?;
    let token_scores = check_teacher_scores(&messages, &sampled, &teacher_logprob, teacher.is_some(), outcome.as_mut(), named_rollout)?;
    let truncated = record.truncated;
    if record.baseline_only {
        let baseline = |field: String, why: &str| Err(RecordError::of(RecordFault::new(RecordRule::BaselineTrains, &field), format!("{field}: the record is baseline_only, so {why}")));
        if outcome.is_none() {
            return Err(RecordError::of(RecordFault::new(RecordRule::MissingReward, "baseline_only"), "baseline_only: a baseline sets its group's baseline with its \"reward\", and the record has no \"reward\" and \"group\"".to_string()));
        }
        if let Some(at) = messages.iter().position(|m| m.train) {
            return baseline(format!("messages[{at}].train"), "no message of it is trained");
        }
        if let Some(at) = sampled.behavior_logprobs.iter().position(Option::is_some) {
            return baseline(format!("messages[{at}].behavior_logprobs"), "it carries no sampled answer's log-probabilities");
        }
        if let Some(at) = sampled.token_ids.iter().position(Option::is_some) {
            return baseline(format!("messages[{at}].token_ids"), "it carries no sampled answer's ids");
        }
        if let Some(at) = top.iter().position(|t| t.ids.is_some() || t.logprobs.is_some()) {
            return baseline(format!("messages[{at}].behavior_top_ids"), "it carries no sampled answer's top-k");
        }
        if let Some(at) = support.iter().position(|s| s.offsets.is_some() || s.ids.is_some() || s.logprobs.is_some()) {
            return baseline(format!("messages[{at}].behavior_support_offsets"), "it carries no sampled answer's support");
        }
        if teacher.is_some() {
            return baseline("teacher_context".to_string(), "no teacher scores it");
        }
        if truncated {
            return baseline("truncated".to_string(), "a truncated rollout's reward says nothing about its group; leave the record out");
        }
    }
    let supervised: Vec<bool> = messages.iter().map(|m| m.role == "assistant" && m.train).collect();
    sampled.behavior_top = chat_rollout::check_behavior_top(&top, &supervised, &sampled.behavior_logprobs)?;
    sampled.behavior_support = chat_rollout::check_behavior_support(&support, &supervised, &sampled.behavior_logprobs, &sampled.token_ids)?;
    // A rollout field on a record with no outcome: the record cannot say what its tokens earned.
    let without_outcome = |field: String, what: &str| Err(RecordError::of(RecordFault::new(RecordRule::MissingReward, &field), format!("{field}: {what} to a rollout, and the record has no \"reward\" and \"group\", \"teacher_context\" or \"teacher_logprobs\"")));
    let rollout = match (outcome, teacher) {
        (None, None) if !token_scores && truncated => return without_outcome("truncated".to_string(), "\"truncated\" belongs"),
        (None, None) if !token_scores && record.tokenizer_digest.is_some() => return without_outcome("tokenizer_digest".to_string(), "\"tokenizer_digest\" belongs"),
        (None, None) if !token_scores && policy_version.is_some() => return without_outcome("policy_version".to_string(), "\"policy_version\" belongs"),
        (None, None) if !token_scores && sampler.is_some() => return without_outcome("sampler".to_string(), "\"sampler\" belongs"),
        (None, None) if !token_scores => match (sampled.token_ids.iter().position(Option::is_some), sampled.behavior_logprobs.iter().position(Option::is_some)) {
            (Some(at), _) => return without_outcome(format!("messages[{at}].token_ids"), "\"token_ids\" belong"),
            (None, Some(at)) => return without_outcome(format!("messages[{at}].behavior_logprobs"), "\"behavior_logprobs\" belong"),
            (None, None) => None,
        },
        // A teacher context, or a teacher model's per-token scores, alone trains on its per-token advantage: the
        // scalar part is 0.
        (outcome, teacher) => {
            let PerMessage { behavior_logprobs, behavior_top, behavior_support, token_ids, teacher_logprobs } = sampled;
            Some(Rollout { outcome, truncated, behavior_logprobs, token_ids, teacher, teacher_logprobs, tokenizer_digest: record.tokenizer_digest, baseline_only: record.baseline_only, behavior_top, behavior_support, policy_version, sampler })
        }
    };
    if let (Some(_), Some(at)) = (&rollout, messages.iter().position(|m| m.champion_logprobs.is_some())) {
        let field = format!("messages[{at}].champion_logprobs");
        return Err(RecordError::of(RecordFault::new(RecordRule::ChampionLogprobs, &field), format!("{field}: the record is a rollout, whose answers the policy sampled; a rehearsal answer is one the champion produced, in a supervised (imitation) record")));
    }
    if let (Some(_), Some(field)) = (&rollout, weighted) {
        return Err(RecordError::of(RecordFault::new(RecordRule::LossWeight, &field), format!("{field}: the record is a rollout, whose supervised tokens a policy gradient weighs by the rollout's advantage; a loss weight belongs to a supervised (imitation) record")));
    }
    Ok(ChatSample { messages, tools: record.tools, rendered: None, media, rollout })
}

/// The contexts a compacted trajectory's answers were asked in, as indexes into `messages`: before the first
/// compaction, the history from the start; after each compaction, the leading system messages, the compaction's
/// summary and what follows it up to the next. A record without a compaction is one context of every message.
fn compaction_contexts(messages: &[ChatMessage]) -> Vec<Vec<usize>> {
    let marks: Vec<usize> = (0..messages.len()).filter(|&i| messages[i].compaction).collect();
    if marks.is_empty() {
        return vec![(0..messages.len()).collect()];
    }
    let leading = messages.iter().take_while(|m| m.role == "system").count();
    let mut contexts = vec![(0..marks[0]).collect::<Vec<_>>()];
    for (k, &mark) in marks.iter().enumerate() {
        let end = marks.get(k + 1).copied().unwrap_or(messages.len());
        contexts.push((0..leading).chain(mark..end).collect());
    }
    contexts
}

/// Refuse a `"compaction": true` mark that cannot stand for a compaction (rule `compaction`): on a supervised
/// message or a tool result, with nothing before it to replace but the leading system messages, in a record with a
/// `teacher_context` (inserted by an index into the whole record) or images (a context would not know which of them
/// it places), or followed by a tool result answering a call the summary replaced.
fn check_compactions(messages: &[ChatMessage], teacher_context: bool, images: bool) -> Result<(), RecordError> {
    let leading = messages.iter().take_while(|m| m.role == "system").count();
    let refuse = |at: usize, why: &str| {
        let field = format!("messages[{at}].compaction");
        Err(RecordError::of(RecordFault::new(RecordRule::Compaction, &field), format!("{field}: {why}")))
    };
    for (at, m) in messages.iter().enumerate().filter(|(_, m)| m.compaction) {
        if m.train {
            return refuse(at, "a compaction's summary is context the answers after it read; it is not supervised");
        }
        if m.role == "tool" {
            return refuse(at, "a compaction's summary is a message of its own, never a tool result");
        }
        if at <= leading {
            return refuse(at, "nothing but system messages comes before it, so it replaces nothing; drop the mark");
        }
        if teacher_context {
            return refuse(at, "a teacher context is inserted at an index into the whole record, which a compacted trajectory does not train as one conversation");
        }
        if images {
            return refuse(at, "a compacted trajectory with images is not trained: its contexts would not know which images each places; send one record per context");
        }
    }
    let marks: Vec<usize> = (0..messages.len()).filter(|&i| messages[i].compaction).collect();
    for (context, mark) in compaction_contexts(messages).iter().skip(1).zip(marks) {
        let seen: Vec<ChatMessage> = context.iter().map(|&i| messages[i].clone()).collect();
        if let Err(why) = check_tool_pairing(&seen) {
            return refuse(mark, &format!("the conversation after this compaction does not stand on its own: {why}"));
        }
    }
    Ok(())
}

/// A message's `champion_logprobs` as the wire gives them, refused by rule `champion_logprobs` unless the message is a
/// supervised assistant answer without a `loss_weight` or `loss_spans` (`spans`) and every value is a log-probability.
/// Whether they number the answer's tokens is checked where the answer is encoded.
fn check_champion(at: usize, m: &WireMessage, spans: bool, values: &serde_json::Value) -> Result<Vec<f32>, RecordError> {
    let field = format!("messages[{at}].champion_logprobs");
    let refuse = |why: String| Err(RecordError::of(RecordFault::new(RecordRule::ChampionLogprobs, &field), format!("{field}: {why}")));
    if !(matches!(m.role, WireRole::Assistant) && m.train) {
        return refuse("only a supervised \"assistant\" answer (its \"train\" is true) carries the champion's scores of its tokens".to_string());
    }
    if m.loss_weight.is_some() || spans {
        return refuse("a rehearsal answer is trained by the KL-to-champion term, which reads no \"loss_weight\" or \"loss_spans\"; drop them, or the scores".to_string());
    }
    match chat_rollout::check_logprobs("champion_logprobs", values) {
        Ok(values) => Ok(values),
        Err(e) => refuse(e),
    }
}

/// The contract of a teacher model's scores of a record's answers ([`crate::chat_rollout`], rule `teacher_scores`):
/// one form per record, on every supervised answer, never beside a `teacher_context`; the per-answer form also needs
/// the answers' `behavior_logprobs`, an `outcome` (`reward` and `group`) and a record that is its whole rollout (not
/// `named_rollout`), and sets the outcome's [`chat_rollout::Outcome::teacher_log_ratio`]. Whether the record carries
/// the per-token form.
fn check_teacher_scores(messages: &[ChatMessage], sampled: &PerMessage, teacher_logprob: &[Option<serde_json::Value>], teacher_context: bool, outcome: Option<&mut chat_rollout::Outcome>, named_rollout: bool) -> Result<bool, RecordError> {
    let refuse = |field: String, why: &str| Err(RecordError::of(RecordFault::new(RecordRule::TeacherScores, &field), format!("{field}: {why}")));
    let per_token = sampled.teacher_logprobs.iter().position(Option::is_some);
    let per_answer = teacher_logprob.iter().position(Option::is_some);
    if let (Some(_), Some(at)) = (per_token, per_answer) {
        return refuse(format!("messages[{at}].teacher_logprob"), "the record carries a teacher's per-token scores (\"teacher_logprobs\") and per-answer scores (\"teacher_logprob\"); one record trains one distillation estimator");
    }
    let (first, name) = match (per_token, per_answer) {
        (Some(at), _) => (at, "teacher_logprobs"),
        (None, Some(at)) => (at, "teacher_logprob"),
        (None, None) => return Ok(false),
    };
    if teacher_context {
        return refuse(format!("messages[{first}].{name}"), "the record carries a \"teacher_context\", whose teacher is the student shown privileged messages; a teacher model's scores belong to a record without one");
    }
    let answers: Vec<usize> = (0..messages.len()).filter(|&i| messages[i].train && messages[i].role == "assistant").collect();
    let carries = |i: usize| if per_token.is_some() { sampled.teacher_logprobs[i].is_some() } else { teacher_logprob[i].is_some() };
    if let Some(&at) = answers.iter().find(|&&i| !carries(i)) {
        return refuse(format!("messages[{at}]"), &format!("a supervised answer without \"{name}\" in a record whose other answers carry it; the teacher scores every answer the record trains, or none"));
    }
    if per_token.is_some() {
        return Ok(true);
    }
    let mut ratio = 0.0f64;
    for &i in &answers {
        let field = format!("messages[{i}].teacher_logprob");
        let teacher = match chat_rollout::check_logprob("teacher_logprob", teacher_logprob[i].as_ref().expect("checked above")) {
            Ok(value) => value,
            Err(why) => return refuse(field, &why),
        };
        let Some(student) = &sampled.behavior_logprobs[i] else {
            return refuse(field, "the sequence-level estimator takes the teacher's log-probability of the answer less the student's, and the answer carries no \"behavior_logprobs\"");
        };
        ratio += teacher - student.iter().map(|&b| f64::from(b)).sum::<f64>();
    }
    if named_rollout {
        return refuse("rollout".to_string(), "a per-answer teacher score is compared within the record's group as one whole rollout, and \"rollout\" makes the record one call of a rollout of several records; score the rollout's calls per token (\"teacher_logprobs\") or make each record its own rollout");
    }
    let Some(outcome) = outcome else {
        return refuse(format!("messages[{first}].teacher_logprob"), "the sequence-level estimator compares a completion with the other completions of its prompt, and the record has no \"reward\" and \"group\" (give the verifier's reward, or 0 for every completion when there is none)");
    };
    outcome.teacher_log_ratio = Some(ratio);
    Ok(false)
}

/// Refuse a `loss_weight` that is not a finite number above 0 or that sits on a message that is not supervised; the
/// index of the first message that carries one, if any.
fn check_loss_weights(messages: &[WireMessage]) -> Result<Option<usize>, RecordError> {
    let mut first = None;
    for (at, m) in messages.iter().enumerate() {
        let Some(weight) = m.loss_weight else { continue };
        let field = format!("messages[{at}].loss_weight");
        let refuse = |why: String| Err(RecordError::of(RecordFault::new(RecordRule::LossWeight, &field), format!("{field}: {why}")));
        if !m.train {
            return refuse("the message is not supervised (\"train\" is false), so it has no loss to weigh".to_string());
        }
        if !(weight.is_finite() && weight > 0.0) {
            return refuse(format!("{weight} is not a finite number above 0; leave a message out of the loss with \"train\": false"));
        }
        first.get_or_insert(at);
    }
    Ok(first)
}

/// The teacher's view of a record: its conversation with the privileged messages inserted before message `at`.
fn teacher_view(messages: &[ChatMessage], tools: &[minijinja::Value], media: &[ImageBytes], context: WireTeacherContext) -> Result<Teacher, String> {
    let refuse = |why: String| Err(format!("\"teacher_context\": {why}"));
    if context.messages.is_empty() {
        return refuse("\"messages\" is empty; omit the teacher context when there is nothing privileged to show".to_string());
    }
    if !media.is_empty() {
        return refuse("the record holds images, and the teacher's rendering is text only".to_string());
    }
    let first_supervised = messages.iter().position(|m| m.train).unwrap_or(messages.len());
    if context.at > first_supervised {
        return refuse(format!("\"at\" is {}, after the first supervised message (messages[{first_supervised}]); the privileged messages must precede every answer the teacher scores", context.at));
    }
    let mut inserted = Vec::with_capacity(context.messages.len());
    for (k, m) in context.messages.into_iter().enumerate() {
        let role = match m.role {
            WireRole::System => "system",
            WireRole::User => "user",
            WireRole::Assistant | WireRole::Tool => return refuse(format!("messages[{k}] has the role \"assistant\" or \"tool\"; privileged messages are \"system\" or \"user\" turns")),
        };
        if m.content.trim().is_empty() {
            return refuse(format!("messages[{k}]: \"content\" is empty"));
        }
        inserted.push(ChatMessage { role: role.to_string(), content: m.content, tool_calls: Vec::new(), tool_call_id: None, reasoning_content: None, train: false, loss_weight: 1.0, loss_spans: Vec::new(), champion_logprobs: None, compaction: false });
    }
    let count = inserted.len();
    let mut seen = messages.to_vec();
    seen.splice(context.at..context.at, inserted);
    check_tool_pairing(&seen).map_err(|e| format!("\"teacher_context\": {e}"))?;
    Ok(Teacher { sample: Box::new(ChatSample { messages: seen, tools: tools.to_vec(), rendered: None, media: Vec::new(), rollout: None }), inserted: count })
}

/// One conversation's wire messages as [`ChatMessage`]s, with the semantic
/// checks [`sample_from_wire`] documents: tool-call arguments that are valid
/// JSON, a `tool_call_id` on every tool result, and every tool result answering a call made earlier in the same
/// conversation ([`check_tool_pairing`]). `messages[i]` in an error is the
/// index into `wire`.
pub(crate) fn messages_from_wire(wire: Vec<WireMessage>) -> Result<Vec<ChatMessage>, String> {
    messages_from_wire_with(wire, &TextOnly::TRAINER).map(|wire| wire.messages)
}

/// A record's messages as [`messages_from_wire_with`] reads them.
struct WireConversation {
    messages: Vec<ChatMessage>,
    /// What each message carried of a top-k, unchecked ([`chat_rollout::check_behavior_top`]).
    top: Vec<WireTop>,
    /// What each message carried of a sampler's support, unchecked ([`chat_rollout::check_behavior_support`]).
    support: Vec<WireSupport>,
    /// The images, in the order the text places them.
    media: Vec<ImageBytes>,
    /// What each message carried of its sampling and of a teacher's per-token scores.
    sampled: PerMessage,
    /// A teacher model's log-probability of each message's answer text (`teacher_logprob`) as the wire gives it,
    /// checked by [`sample_from_wire`] with the rest of the sequence-level contract.
    teacher_logprob: Vec<Option<serde_json::Value>>,
}

/// [`messages_from_wire`] for a reader of images: the conversation's messages, its images in the order its text
/// places them, and what each message carried of its sampling and of a teacher's scores.
fn messages_from_wire_with(wire: Vec<WireMessage>, reader: &dyn ImageReader) -> Result<WireConversation, String> {
    let mut messages = Vec::with_capacity(wire.len());
    let mut behavior = Vec::with_capacity(wire.len());
    let mut top = Vec::with_capacity(wire.len());
    let mut support = Vec::with_capacity(wire.len());
    let mut token_ids = Vec::with_capacity(wire.len());
    let mut teacher_logprobs = Vec::with_capacity(wire.len());
    let mut teacher_logprob = Vec::with_capacity(wire.len());
    let mut media = Vec::new();

    for (i, mut m) in wire.into_iter().enumerate() {
        let role = match m.role {
            WireRole::System => "system",
            WireRole::User => "user",
            WireRole::Assistant => "assistant",
            WireRole::Tool => "tool",
        };

        let mut tool_calls = Vec::with_capacity(m.tool_calls.len());
        for (j, tc) in m.tool_calls.into_iter().enumerate() {
            serde_json::from_str::<serde_json::Value>(&tc.function.arguments)
                .map_err(|e| format!("messages[{i}].tool_calls[{j}]: function.arguments is not valid JSON: {e}"))?;
            tool_calls.push(ToolCall { id: tc.id, name: tc.function.name, arguments: tc.function.arguments });
        }

        if m.loss_spans.is_some() {
            return Err(format!("messages[{i}]: \"loss_spans\" weigh a supervised chat record's message; this record kind does not read them"));
        }
        if m.champion_logprobs.is_some() {
            return Err(format!("messages[{i}]: \"champion_logprobs\" mark a supervised chat record's rehearsal answer; this record kind does not read them"));
        }
        if m.compaction {
            return Err(format!("messages[{i}]: \"compaction\" marks a compacted trajectory's summary in a chat record; this record kind does not read it"));
        }
        if m.reasoning_content.is_some() && !matches!(m.role, WireRole::Assistant) {
            return Err(format!("messages[{i}]: only an \"assistant\" message carries \"reasoning_content\""));
        }
        if matches!(m.role, WireRole::Tool) && m.tool_call_id.is_none() {
            return Err(format!("messages[{i}]: a \"tool\"-role message must carry \"tool_call_id\""));
        }

        let lps = match &m.behavior_logprobs {
            Some(_) if !(matches!(m.role, WireRole::Assistant) && m.train) => return Err(format!("messages[{i}]: only a supervised \"assistant\" message carries \"behavior_logprobs\" (its \"train\" is true)")),
            Some(values) => Some(chat_rollout::check_logprobs("behavior_logprobs", values).map_err(|e| format!("messages[{i}]: {e}"))?),
            None => None,
        };
        behavior.push(lps);
        top.push(WireTop { ids: m.behavior_top_ids.take(), logprobs: m.behavior_top_logprobs.take() });
        support.push(WireSupport { offsets: m.behavior_support_offsets.take(), ids: m.behavior_support_ids.take(), logprobs: m.behavior_support_logprobs.take() });
        let answer = matches!(m.role, WireRole::Assistant) && m.train;
        for (name, given) in [("teacher_logprobs", m.teacher_logprobs.is_some()), ("teacher_logprob", m.teacher_logprob.is_some())] {
            if given && !answer {
                return Err(format!("messages[{i}]: only a supervised \"assistant\" message carries \"{name}\" (its \"train\" is true)"));
            }
        }
        teacher_logprobs.push(m.teacher_logprobs.as_ref().map(|values| chat_rollout::check_logprobs("teacher_logprobs", values).map_err(|e| format!("messages[{i}]: {e}"))).transpose()?);
        teacher_logprob.push(m.teacher_logprob.clone());
        if m.token_ids.is_some() && !(matches!(m.role, WireRole::Assistant) && m.train) {
            return Err(format!("messages[{i}]: only a supervised \"assistant\" message carries \"token_ids\" (its \"train\" is true)"));
        }
        if m.token_ids.as_ref().is_some_and(Vec::is_empty) {
            return Err(format!("messages[{i}]: \"token_ids\" is empty; omit it when the sampler did not record any"));
        }
        if m.prompt_token_ids.is_some() && m.token_ids.is_none() {
            return Err(format!("messages[{i}]: \"prompt_token_ids\" come with the \"token_ids\" the sampler generated after them"));
        }
        if m.prompt_token_ids.as_ref().is_some_and(Vec::is_empty) {
            return Err(format!("messages[{i}]: \"prompt_token_ids\" is empty; omit it when the sampler did not record any"));
        }
        token_ids.push(m.token_ids.clone().map(|answer| SampledIds { answer, prompt: m.prompt_token_ids.clone() }));
        let content = m.content.into_text(reader, m.train, &mut media).map_err(|e| format!("messages[{i}]: {e}"))?;
        messages.push(ChatMessage { role: role.to_string(), content, tool_calls, tool_call_id: m.tool_call_id, reasoning_content: m.reasoning_content, train: m.train, loss_weight: m.loss_weight.unwrap_or(1.0), loss_spans: Vec::new(), champion_logprobs: None, compaction: false });
    }
    check_tool_pairing(&messages)?;
    Ok(WireConversation { messages, media, top, support, sampled: PerMessage { behavior_logprobs: behavior, behavior_top: Vec::new(), behavior_support: Vec::new(), token_ids, teacher_logprobs }, teacher_logprob })
}

/// The lengths of the runs of `token` in `ids`, in order: how many images a text places, and how many rows each takes.
pub fn token_runs(ids: &[u32], token: u32) -> Vec<usize> {
    let mut runs = Vec::new();
    let mut inside = false;
    for &id in ids {
        match (id == token, inside) {
            (true, true) => *runs.last_mut().expect("a run is open") += 1,
            (true, false) => runs.push(1),
            _ => {}
        }
        inside = id == token;
    }
    runs
}

/// A decoded image file as the record supplied it (PNG, JPEG, ...), shared by every sample made from the record.
pub type ImageBytes = std::sync::Arc<[u8]>;

/// How a model that reads images turns a record's image parts into training text. The model's side decides what an
/// image becomes in the prompt (its run of placeholder tokens) and what text it refuses; this module only parses the
/// record and keeps the files.
pub trait ImageReader {
    /// The image at `url` (a `data:` URL) and the prompt text that stands for it, or why it cannot be trained on.
    fn image(&self, url: &str) -> Result<(ImageBytes, String), String>;
    /// Refuse message text the model's placeholders would corrupt (a hand-typed placeholder token has no row).
    fn check_text(&self, text: &str) -> Result<(), String>;
    /// The token id standing at every row an image contributes, to count the images a text places.
    fn placeholder_token(&self) -> Option<u32>;
    /// Refuse a conversation whose images, together, exceed what the model trains on.
    fn check_record(&self, _media: &[ImageBytes]) -> Result<(), String> {
        Ok(())
    }
}

/// The reader of a trainer that reads text only: an image part is refused, with the reason it carries.
pub struct TextOnly(pub &'static str);

impl TextOnly {
    /// A trainer that reads no images.
    pub const TRAINER: TextOnly = TextOnly("this trainer reads text only; images are read by the LoRA fine-tune of a model whose checkpoint has a vision tower");
    /// A base model with no vision tower.
    pub const NO_TOWER: TextOnly = TextOnly("the base model has no vision tower to read images with");
}

impl ImageReader for TextOnly {
    fn image(&self, _url: &str) -> Result<(ImageBytes, String), String> {
        Err(format!("an image part cannot be trained on: {}", self.0))
    }
    fn check_text(&self, _text: &str) -> Result<(), String> {
        Ok(())
    }
    fn placeholder_token(&self) -> Option<u32> {
        None
    }
}

/// A message's `content` on the wire: a string, or a list of typed parts.
pub(crate) enum WireContent {
    Text(String),
    Parts(Vec<WirePart>),
}

impl From<String> for WireContent {
    fn from(text: String) -> Self {
        WireContent::Text(text)
    }
}

#[derive(serde::Deserialize)]
#[serde(tag = "type", deny_unknown_fields)]
pub(crate) enum WirePart {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "image_url")]
    ImageUrl { image_url: WireImageUrl },
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WireImageUrl {
    url: String,
    /// The OpenAI resolution hint. Accepted, and ignored exactly as the serving API ignores it.
    #[allow(dead_code)]
    #[serde(default)]
    detail: Option<String>,
}

impl<'de> serde::Deserialize<'de> for WireContent {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = WireContent;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a string, or a list of {\"type\": \"text\"} and {\"type\": \"image_url\"} parts")
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<WireContent, E> {
                Ok(WireContent::Text(v.to_string()))
            }
            fn visit_string<E: serde::de::Error>(self, v: String) -> Result<WireContent, E> {
                Ok(WireContent::Text(v))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<WireContent, A::Error> {
                let mut parts = Vec::new();
                while let Some(part) = seq.next_element()? {
                    parts.push(part);
                }
                Ok(WireContent::Parts(parts))
            }
        }
        d.deserialize_any(V)
    }
}

impl WireContent {
    /// The message's text, its image parts replaced by what `reader` writes for them (their files pushed on
    /// `media`). An image in a supervised turn is refused: the model is trained to write text.
    fn into_text(self, reader: &dyn ImageReader, train: bool, media: &mut Vec<ImageBytes>) -> Result<String, String> {
        let parts = match self {
            WireContent::Text(text) => {
                reader.check_text(&text)?;
                return Ok(text);
            }
            WireContent::Parts(parts) => parts,
        };
        let mut text = String::new();
        for (j, part) in parts.into_iter().enumerate() {
            match part {
                WirePart::Text { text: t } => {
                    reader.check_text(&t).map_err(|e| format!("content[{j}]: {e}"))?;
                    text.push_str(&t);
                }
                WirePart::ImageUrl { image_url } => {
                    if train {
                        return Err(format!("content[{j}]: an image part in a supervised turn - the model is trained to write text, not to read images it writes"));
                    }
                    let (bytes, stands_for) = reader.image(&image_url.url).map_err(|e| format!("content[{j}]: {e}"))?;
                    media.push(bytes);
                    text.push_str(&stands_for);
                }
            }
        }
        Ok(text)
    }
}

/// The pairing rules every conversation that reaches training obeys, whatever
/// produced it (a wire record, a recorded trajectory, an SDK caller):
/// * every assistant tool call id is unique within the conversation;
/// * a tool message naming a `tool_call_id` answers exactly one EARLIER call
///   that no earlier tool message answered;
/// * a tool message without an id answers the earliest call still unanswered
///   (the order the chat template renders consecutive results in); there must
///   be one.
///
/// A repeated id is the failure this exists for: results pair to calls by id,
/// so a trajectory whose calls are all named alike gives every call every
/// result - duplicated, reordered and future results in the context, which
/// nothing downstream can detect. Errors name the message index (`messages[i]`).
pub fn check_tool_pairing(messages: &[ChatMessage]) -> Result<(), String> {
    use std::collections::HashSet;
    let mut seen: HashSet<&str> = HashSet::new();
    let mut unanswered: Vec<Option<&str>> = Vec::new();
    for (i, m) in messages.iter().enumerate() {
        for (j, tc) in m.tool_calls.iter().enumerate() {
            if let Some(id) = tc.id.as_deref() {
                if !seen.insert(id) {
                    return Err(format!(
                        "messages[{i}].tool_calls[{j}]: tool call id {id:?} is used more than once in this conversation -- \
                         results cannot be paired to calls by id, so the record is refused"
                    ));
                }
            }
            unanswered.push(tc.id.as_deref());
        }
        if m.role != "tool" {
            continue;
        }
        let at = match m.tool_call_id.as_deref() {
            Some(id) => unanswered.iter().position(|c| *c == Some(id)).ok_or_else(|| {
                let why = if seen.contains(id) {
                    "that call was already answered"
                } else {
                    "it does not match any tool_calls id from an earlier assistant message in this sample"
                };
                format!("messages[{i}]: tool_call_id {id:?}: {why} -- a tool response must answer one earlier, unanswered call")
            })?,
            None if unanswered.is_empty() => return Err(format!("messages[{i}]: a tool message without an id has no unanswered call to answer")),
            None => 0,
        };
        unanswered.remove(at);
    }
    Ok(())
}

/// How a sample renders for training.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderOpts {
    /// Train the reasoning of trained assistant turns. A reasoning model's
    /// template drops `<think>...</think>` from the assistant turns it
    /// renders as history - DeepSeek-R1's keeps only what follows the last
    /// `</think>` - which is right at inference and wrong for reasoning SFT,
    /// where the reasoning is what is being taught. With this set, a trained
    /// assistant turn's `</think>` is hidden from the template and restored
    /// in its rendered text, whatever the template's own rule.
    pub keep_reasoning: bool,
}

const THINK_END: &str = "</think>";
/// Stands in for `</think>` while the template renders: private-use code
/// points no tokenizer maps and no template matches.
const THINK_END_SENTINEL: &str = "\u{F8FF}brain-think-end\u{F8FF}";

/// One sample encoded: its token ids, which of them are supervised, and the behaviour log-probability of each
/// (NaN where none was recorded).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EncodedSample {
    pub ids: Vec<u32>,
    pub mask: Vec<bool>,
    pub behavior: Vec<f32>,
    /// The loss weight of each token, aligned with `ids`: its message's `loss_weight` on a supervised token, 1.0
    /// elsewhere. `None` when every weight is 1.0, the plain cross-entropy a run without weights trains.
    pub loss_weights: Option<Vec<f32>>,
    /// The teacher's rendering of the same conversation (tokens and supervision mask), when the record carries a
    /// teacher context ([`crate::chat_rollout`]).
    pub teacher: Option<(Vec<u32>, Vec<bool>)>,
    /// A teacher model's log-probability of each token, aligned with `ids` (NaN where none was recorded); empty when
    /// the record carries none ([`crate::chat_rollout`]).
    pub teacher_logprobs: Vec<f32>,
    /// The champion's log-probability of each token, aligned with `ids` (NaN off the rehearsal tokens); empty when no
    /// answer of the sample is a rehearsal answer ([`ChatMessage::champion_logprobs`]).
    pub champion_logprobs: Vec<f32>,
    /// The rollout the example came from did not reach an outcome ([`crate::chat_rollout`]).
    pub truncated: bool,
    /// The sampler's top-k at each token, aligned with `ids` (`NO_TOP_ID` and NaN where none was recorded); `None` when
    /// no answer of the sample carries one ([`crate::chat_rollout`]).
    pub behavior_top: Option<BehaviorTop>,
    /// The support a cut sampler drew each token from, aligned with `ids` (an empty range where none was recorded);
    /// `None` when no answer of the sample carries one ([`crate::chat_rollout`]).
    pub behavior_support: Option<BehaviorSupport>,
    /// Where the rollout came from ([`crate::chat_rollout`]).
    pub provenance: Provenance,
}

/// A split's token stream, supervision mask and the start offset of each
/// example in it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EncodedSplit {
    pub ids: Vec<u32>,
    pub mask: Vec<bool>,
    pub starts: Vec<usize>,
    /// The images of each example, aligned with `starts` ([`crate::chat_media`]).
    pub media: Vec<Vec<ImageBytes>>,
    /// The rollout of each example, aligned with `starts` ([`crate::chat_rollout`]): `None` for an imitation example,
    /// `Some(None)` for a rollout without a reward of its own (a teacher context alone).
    pub rollouts: Vec<Option<Option<chat_rollout::Outcome>>>,
    /// The behaviour log-probability of each token, aligned with `ids`; NaN where none was recorded.
    pub behavior: Vec<f32>,
    /// The loss weight of each token, aligned with `ids` (1.0 unless a supervised message carries a `loss_weight`).
    pub loss_weights: Vec<f32>,
    /// The teacher's rendering of each example, aligned with `starts`; `None` for an example without a teacher context.
    pub teacher: Vec<Option<(Vec<u32>, Vec<bool>)>>,
    /// A teacher model's log-probability of each token, aligned with `ids`; NaN where none was recorded.
    pub teacher_logprobs: Vec<f32>,
    /// The champion's log-probability of each token, aligned with `ids`; NaN off the rehearsal tokens. Written as
    /// `<split>.champion.bin` ([`crate::loader::split_champion_path`]).
    pub champion: Vec<f32>,
    /// Whether each example's rollout did not reach an outcome, aligned with `starts`.
    pub truncated: Vec<bool>,
    /// The outcomes of the baseline-only records the split read: in their groups, never examples.
    pub baselines: Vec<chat_rollout::Outcome>,
    /// The sampler's top-k at each token, aligned with `ids`; `None` when no example carries one. One `K` per split.
    pub behavior_top: Option<BehaviorTop>,
    /// The support a cut sampler drew each token from, aligned with `ids`; `None` when no example carries one.
    pub behavior_support: Option<BehaviorSupport>,
    /// Where each example's rollout came from, aligned with `starts`.
    pub provenance: Vec<Provenance>,
}

impl EncodedSplit {
    /// Append one example.
    pub fn push(&mut self, ids: &[u32], mask: &[bool]) {
        self.push_with_media(ids, mask, &[]);
    }

    /// [`Self::push`] for an example that also reads `media`, in the order its text places them.
    pub fn push_with_media(&mut self, ids: &[u32], mask: &[bool], media: &[ImageBytes]) {
        let behavior = vec![f32::NAN; ids.len()];
        self.push_rollout(&EncodedSample { ids: ids.to_vec(), mask: mask.to_vec(), behavior, ..Default::default() }, media, None);
    }

    /// [`Self::push_with_media`] for an example of a rollout: its `rollout` (`None` for an imitation example,
    /// `Some(None)` for one without a reward of its own) and the behaviour log-probabilities `encoded` carries.
    pub fn push_rollout(&mut self, encoded: &EncodedSample, media: &[ImageBytes], rollout: Option<Option<chat_rollout::Outcome>>) {
        let EncodedSample { ids, mask, behavior, loss_weights, teacher, teacher_logprobs, champion_logprobs, truncated, behavior_top, behavior_support, provenance } = encoded;
        assert_eq!(ids.len(), mask.len(), "EncodedSplit::push: ids and mask differ in length");
        assert!(teacher_logprobs.is_empty() || teacher_logprobs.len() == ids.len(), "EncodedSplit::push: ids and teacher log-probabilities differ in length");
        assert!(champion_logprobs.is_empty() || champion_logprobs.len() == ids.len(), "EncodedSplit::push: ids and champion log-probabilities differ in length");
        assert_eq!(ids.len(), behavior.len(), "EncodedSplit::push: ids and behaviour log-probabilities differ in length");
        assert!(loss_weights.as_ref().is_none_or(|w| w.len() == ids.len()), "EncodedSplit::push: ids and loss weights differ in length");
        assert!(behavior_top.as_ref().is_none_or(|t| t.tokens() == ids.len()), "EncodedSplit::push: ids and top-k rows differ in length");
        assert!(behavior_top.as_ref().zip(self.behavior_top.as_ref()).is_none_or(|(a, b)| a.k == b.k), "EncodedSplit::push: a split holds one top-k width");
        assert!(behavior_support.as_ref().is_none_or(|s| s.tokens() == ids.len()), "EncodedSplit::push: ids and support rows differ in length");
        if ids.is_empty() {
            return;
        }
        self.media.push(media.to_vec());
        self.rollouts.push(rollout);
        self.teacher.push(teacher.clone());
        self.truncated.push(*truncated);
        self.provenance.push(*provenance);
        if let (Some(top), None) = (behavior_top, &self.behavior_top) {
            // The tokens pushed so far have none.
            let mut earlier = BehaviorTop { k: top.k, ids: Vec::new(), logprobs: Vec::new() };
            earlier.extend_none(self.ids.len());
            self.behavior_top = Some(earlier);
        }
        if let Some(own) = &mut self.behavior_top {
            match behavior_top {
                Some(top) => own.extend(top),
                None => own.extend_none(ids.len()),
            }
        }
        if let (Some(_), None) = (behavior_support, &self.behavior_support) {
            // The tokens pushed so far have none.
            self.behavior_support = Some(BehaviorSupport::none(self.ids.len()));
        }
        if let Some(own) = &mut self.behavior_support {
            match behavior_support {
                Some(support) => own.extend(support),
                None => own.extend_none(ids.len()),
            }
        }
        self.starts.push(self.ids.len());
        self.ids.extend_from_slice(ids);
        self.mask.extend_from_slice(mask);
        self.behavior.extend_from_slice(behavior);
        if teacher_logprobs.is_empty() {
            self.teacher_logprobs.extend(std::iter::repeat_n(f32::NAN, ids.len()));
        } else {
            self.teacher_logprobs.extend_from_slice(teacher_logprobs);
        }
        if champion_logprobs.is_empty() {
            self.champion.extend(std::iter::repeat_n(f32::NAN, ids.len()));
        } else {
            self.champion.extend_from_slice(champion_logprobs);
        }
        match loss_weights {
            Some(weights) => self.loss_weights.extend_from_slice(weights),
            None => self.loss_weights.extend(std::iter::repeat_n(1.0, ids.len())),
        }
    }

    /// The longest example, in tokens; a teacher's rendering counts, since the row must hold it too.
    pub fn longest_example(&self) -> usize {
        let own = self.starts.iter().enumerate().map(|(i, &a)| self.starts.get(i + 1).copied().unwrap_or(self.ids.len()) - a).max().unwrap_or(0);
        own.max(self.teacher.iter().flatten().map(|(ids, _)| ids.len()).max().unwrap_or(0))
    }
}

/// Encode a set of packed samples into one split, asking `keep_going` before
/// each sample: `None` when it said stop.
pub fn encode_sample_split_while(samples: &[ChatSample], tok: &dyn Tokenizer, tmpl: &ChatTemplate, opts: RenderOpts, keep_going: &mut dyn FnMut() -> bool) -> Result<Option<EncodedSplit>, TemplateError> {
    let mut out = EncodedSplit::default();
    for s in samples {
        if !keep_going() {
            return Ok(None);
        }
        if let Some(outcome) = s.rollout.as_ref().filter(|r| r.baseline_only).and_then(|r| r.outcome.clone()) {
            out.baselines.push(outcome);
            continue;
        }
        let encoded = s.encode_rollout(tok, tmpl, opts)?;
        if let (Some(top), Some(split)) = (&encoded.behavior_top, &out.behavior_top) {
            if top.k != split.k {
                let example = out.starts.len();
                return Err(TemplateError::of_record(RecordFault::new(RecordRule::BehaviorTop, "behavior_top_ids"), format!(
                    "behavior_top_ids: example {example} carries a top-{} and the split's earlier examples a top-{}; the examples of one split are trained together, so they share one K",
                    top.k, split.k
                )));
            }
        }
        out.push_rollout(&encoded, &s.media, s.rollout.as_ref().map(|r| r.outcome.clone()));
    }
    Ok(Some(out))
}

/// Write one split - `<split>.u32.bin`, `<split>.mask.bin` and the example
/// index `<split>.ex.bin` - into `dir`: the one layout every chat dataset
/// writer produces.
pub fn write_split(dir: &Path, split: &str, data: &EncodedSplit) -> io::Result<()> {
    binio::write_u32_bin(&dir.join(format!("{split}.u32.bin")), &data.ids)?;
    binio::write_mask_bin(&dir.join(format!("{split}.mask.bin")), &data.mask)?;
    let starts: Vec<u64> = data.starts.iter().map(|&s| s as u64).collect();
    binio::write_u64_bin(&dir.join(format!("{split}.ex.bin")), &starts)?;
    chat_rollout::write(dir, split, &data.rollouts, &data.baselines, &data.behavior, &data.truncated, &data.provenance, data.behavior_top.as_ref(), data.behavior_support.as_ref())?;
    // A split whose every weight is 1.0 writes no weight file, so its run trains the plain loss, as before weights.
    let weighted = data.loss_weights.iter().any(|&w| w != 1.0);
    crate::loader::write_split_weights(dir, split, weighted.then_some(data.loss_weights.as_slice()))?;
    chat_rollout::write_teacher(dir, split, &data.teacher)?;
    chat_rollout::write_teacher_logprobs(dir, split, &data.teacher_logprobs)?;
    // A split without a rehearsal token writes no champion file (`write_split_champion` removes a stale one).
    crate::loader::write_split_champion(dir, split, Some(&data.champion))?;
    crate::chat_media::write(dir, split, &data.media)
}

/// Write a train/val split of packed [`ChatSample`]s to `dir` (see the
/// module doc for the layout). `tmpl` is the checkpoint's OWN chat template
/// (compiled once by the caller; see `chat_template`).
pub fn prepare_chat_samples(
    train: &[ChatSample],
    val: &[ChatSample],
    tok: &dyn Tokenizer,
    tmpl: &ChatTemplate,
    opts: RenderOpts,
    vocab: usize,
    dir: &Path,
) -> Result<Prepared, PrepareError> {
    let train = encode_while(train, tok, tmpl, opts, &mut || true)?;
    let val = encode_while(val, tok, tmpl, opts, &mut || true)?;
    write_prepared(dir, vocab, &train, &val)
}

/// The samples encoded through `tmpl`, asking `keep_going` before each one:
/// `false` is [`PrepareError::Stopped`].
fn encode_while(samples: &[ChatSample], tok: &dyn Tokenizer, tmpl: &ChatTemplate, opts: RenderOpts, keep_going: &mut dyn FnMut() -> bool) -> Result<EncodedSplit, PrepareError> {
    encode_sample_split_while(samples, tok, tmpl, opts, keep_going).map_err(PrepareError::Template)?.ok_or(PrepareError::Stopped)
}

/// Write both encoded splits and the metadata into `dir`, made only now, so a
/// run stopped while encoding leaves no directory behind.
fn write_prepared(dir: &Path, vocab: usize, train: &EncodedSplit, val: &EncodedSplit) -> Result<Prepared, PrepareError> {
    std::fs::create_dir_all(dir).map_err(PrepareError::Io)?;
    write_split(dir, "train", train).map_err(PrepareError::Io)?;
    write_split(dir, "val", val).map_err(PrepareError::Io)?;
    std::fs::write(dir.join("meta.json"), binio::Meta::vocab_only(vocab)).map_err(PrepareError::Io)?;
    Ok(Prepared { longest_example: train.longest_example().max(val.longest_example()) })
}

/// What [`prepare_chat_samples`] measured while writing, so a caller can size
/// a training row to the data instead of guessing. A row shorter than
/// `longest_example` cannot hold its example, and one much longer than it is
/// mostly padding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Prepared {
    pub longest_example: usize,
}

#[derive(Debug)]
pub enum PrepareError {
    Io(io::Error),
    Template(TemplateError),
    /// The caller's `keep_going` said stop before every sample was encoded.
    Stopped,
}

impl std::fmt::Display for PrepareError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PrepareError::Io(e) => write!(f, "{e}"),
            PrepareError::Template(e) => write!(f, "{e}"),
            PrepareError::Stopped => f.write_str("stopped before the dataset was written"),
        }
    }
}

impl std::error::Error for PrepareError {}

/// Write a train/val split of single-turn [`ChatExample`]s to `dir`, through
/// the checkpoint's own chat template - [`prepare_chat_samples`] over
/// [`ChatExample::to_sample`]. `vocab` is the MODEL's vocabulary (from its
/// `config.json`, matching its `lm_head`), not the tokenizer's derived size.
pub fn prepare_chat(train: &[ChatExample], val: &[ChatExample], tok: &dyn Tokenizer, tmpl: &ChatTemplate, vocab: usize, dir: &Path) -> Result<Prepared, PrepareError> {
    prepare_chat_while(train, val, tok, tmpl, vocab, dir, &mut || true)
}

/// [`prepare_chat`] that asks `keep_going` before each example it encodes:
/// `false` ends the run with [`PrepareError::Stopped`] before any file is
/// written, so a stopped run leaves `dir` as it found it.
pub fn prepare_chat_while(train: &[ChatExample], val: &[ChatExample], tok: &dyn Tokenizer, tmpl: &ChatTemplate, vocab: usize, dir: &Path, keep_going: &mut dyn FnMut() -> bool) -> Result<Prepared, PrepareError> {
    let train: Vec<ChatSample> = train.iter().map(ChatExample::to_sample).collect();
    let val: Vec<ChatSample> = val.iter().map(ChatExample::to_sample).collect();
    let train = encode_while(&train, tok, tmpl, RenderOpts::default(), keep_going)?;
    let val = encode_while(&val, tok, tmpl, RenderOpts::default(), keep_going)?;
    write_prepared(dir, vocab, &train, &val)
}

#[cfg(test)]
mod tests {
    use super::*;


    fn answering(content: &str, train: bool) -> ChatMessage {
        ChatMessage { role: "assistant".into(), content: content.into(), tool_calls: Vec::new(), tool_call_id: None, reasoning_content: None, train, loss_weight: 1.0, loss_spans: Vec::new(), champion_logprobs: None, compaction: false }
    }

    /// A model asked not to reason is trained on what it is asked from: each
    /// supervised answer follows the no-think block. An answer not supervised,
    /// one that already closes a reasoning block, and a turn that calls a tool
    /// are not touched.
    #[test]
    fn a_supervised_answer_follows_the_no_think_block() {
        let call = ChatMessage { tool_calls: vec![ToolCall { id: Some("c".into()), name: "f".into(), arguments: "{}".into() }], ..answering("", true) };
        let sample = ChatSample {
            messages: vec![ChatMessage::user("q"), answering("first", true), answering("context", false), answering("<think>x</think>done", true), call.clone()],
            tools: Vec::new(),
            rendered: None,
            media: Vec::new(),
            rollout: None,
        };
        let out = sample.answering_without_thinking("<think>\n\n</think>\n\n");
        let said: Vec<&str> = out.messages.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(said, ["q", "<think>\n\n</think>\n\nfirst", "context", "<think>x</think>done", ""]);
        assert_eq!(out.messages[4].tool_calls.len(), 1, "the call is kept");
    }

    /// A dialogue of several supervised answers trains for no-think mode under
    /// Qwen3's own template: it is not refused, and each answer is trained as
    /// the model is asked for it - after the prompt a no-think request renders
    /// for the conversation so far, whose earlier answers carry no reasoning
    /// block - with only the answer supervised.
    #[test]
    fn each_answer_of_a_dialogue_is_trained_as_the_model_is_asked_for_it() {
        let tmpl = ChatTemplate::compile(&std::fs::read_to_string(brain_testutil::testdata("qwen3/chat_template.jinja")).unwrap()).unwrap();
        let turn = |role: &str, text: &str, train: bool| ChatMessage { role: role.into(), content: text.into(), tool_calls: Vec::new(), tool_call_id: None, reasoning_content: None, train, loss_weight: 1.0, loss_spans: Vec::new(), champion_logprobs: None, compaction: false };
        let dialogue = ChatSample {
            messages: vec![turn("system", "s", false), turn("user", "q1", false), turn("assistant", "a1", true), turn("user", "q2", false), turn("assistant", "a2", true)],
            ..ChatSample::default()
        };
        let chars: String = (32u8..127).map(char::from).chain(['\n']).collect();
        let tok = crate::tokenizer::CharTokenizer::from_corpus(&chars);
        let samples = dialogue.answers_as_asked(&tmpl, false).unwrap().expect("plain answers");
        assert_eq!(samples.len(), 2);
        let supervised = |sample: &ChatSample| {
            let (ids, mask) = sample.encode(&tok, &tmpl).expect("encodes");
            let said: String = ids.iter().zip(&mask).filter(|(_, m)| **m).map(|(i, _)| tok.decode(&[*i])).collect();
            let shown: String = ids.iter().zip(&mask).filter(|(_, m)| !**m).map(|(i, _)| tok.decode(&[*i])).collect();
            (shown, said)
        };
        let (shown, said) = supervised(&samples[0]);
        assert!(shown.ends_with("<think>\n\n</think>\n\n"), "{shown:?}");
        assert_eq!(said, "a1<|im_end|>\n");
        let (shown, said) = supervised(&samples[1]);
        assert!(shown.contains("a1") && !shown.contains("<think>\n\n</think>\n\na1"), "an earlier answer has no reasoning block: {shown:?}");
        assert!(shown.ends_with("<think>\n\n</think>\n\n"), "{shown:?}");
        assert_eq!(said, "a2<|im_end|>\n");
    }

    /// A conversation in which the model calls a tool twice before it answers
    /// trains under Qwen3's own template, in either thinking mode, with every
    /// assistant turn supervised: one example per turn, whose prompt and
    /// completion are what the serving renderer gives for the same prefix with
    /// its generation prompt - the completion being the turn as the template
    /// writes it after that prompt.
    #[test]
    fn every_turn_of_a_tool_conversation_is_trained_as_serving_renders_it() {
        use crate::qwen_chat::{self, ChatMessage as Served, TemplateOpts, ToolCallMsg};
        let tmpl = ChatTemplate::compile(&std::fs::read_to_string(brain_testutil::testdata("qwen3/chat_template.jinja")).unwrap()).unwrap();
        let schema = r#"{"type":"function","function":{"name":"get_weather","description":"Get the weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}"#;
        let call = |id: &str, city: &str| ToolCall { id: Some(id.into()), name: "get_weather".into(), arguments: format!(r#"{{"city": "{city}"}}"#) };
        let served_call = |id: &str, city: &str| ToolCallMsg { id: id.into(), name: "get_weather".into(), arguments: format!(r#"{{"city": "{city}"}}"#) };
        let conversation = ChatSample {
            messages: vec![
                ChatMessage::user("Weather in Paris and Rome?"),
                ChatMessage::assistant_tool_calls("", vec![call("c1", "Paris")], true),
                ChatMessage::tool_result("18C"),
                ChatMessage::assistant_tool_calls("", vec![call("c2", "Rome")], true),
                ChatMessage::tool_result("22C"),
                ChatMessage::assistant("Paris 18C, Rome 22C.", true),
            ],
            tools: vec![crate::chat_template::parse_json_ordered(schema).unwrap()],
            rendered: None,
            media: Vec::new(),
            rollout: None,
        };
        let served = [
            Served::user("Weather in Paris and Rome?"),
            Served::assistant("").with_tool_calls(vec![served_call("c1", "Paris")]),
            Served::tool("18C"),
            Served::assistant("").with_tool_calls(vec![served_call("c2", "Rome")]),
            Served::tool("22C"),
            Served::assistant("Paris 18C, Rome 22C."),
        ];
        for thinking in [false, true] {
            let opts = TemplateOpts { enable_thinking: thinking, ..TemplateOpts::default() };
            let samples = conversation.answers_as_asked(&tmpl, thinking).unwrap().expect("every turn is an assistant turn");
            assert_eq!(samples.len(), 3);
            for (sample, at) in samples.iter().zip([1, 3, 5]) {
                let prompt = qwen_chat::render_for_generation(&served[..at], &[schema.to_string()], opts.clone()).unwrap();
                let full = qwen_chat::render(&served[..=at], &[schema.to_string()], TemplateOpts { add_generation_prompt: false, ..opts.clone() }).unwrap();
                let rendered = sample.rendered.as_ref().expect("a rendered example");
                assert_eq!(rendered.segments[0].text, prompt, "thinking={thinking}, turn {at}");
                assert_eq!(rendered.segments[1].text, full.strip_prefix(prompt.as_str()).unwrap(), "thinking={thinking}, turn {at}");
            }
            assert!(samples[0].rendered.as_ref().unwrap().segments[1].text.contains("<tool_call>"));
        }
    }

    /// A turn's reasoning travels as `reasoning_content`, the field serving
    /// sends back and the template renders as the turn's think block, so a
    /// trained turn is the turn as serving renders it, reasoning included, in
    /// either thinking mode; the same turn without it keeps its empty block.
    #[test]
    fn a_turns_reasoning_is_trained_as_serving_renders_it() {
        use crate::qwen_chat::{self, ChatMessage as Served, TemplateOpts, ToolCallMsg};
        let tmpl = ChatTemplate::compile(&std::fs::read_to_string(brain_testutil::testdata("qwen3/chat_template.jinja")).unwrap()).unwrap();
        let schema = r#"{"type":"function","function":{"name":"get_weather","description":"Get the weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}"#;
        let call = ToolCall { id: Some("c1".into()), name: "get_weather".into(), arguments: r#"{"city": "Paris"}"#.into() };
        let reasoned = |m: ChatMessage, reasoning: &str| ChatMessage { reasoning_content: Some(reasoning.into()), ..m };
        let conversation = ChatSample {
            messages: vec![
                ChatMessage::user("Weather in Paris?"),
                reasoned(ChatMessage::assistant_tool_calls("", vec![call], true), "I should ask the tool."),
                ChatMessage::tool_result("18C"),
                reasoned(ChatMessage::assistant("Paris is 18C.", true), "The tool said 18C."),
            ],
            tools: vec![crate::chat_template::parse_json_ordered(schema).unwrap()],
            rendered: None,
            media: Vec::new(),
            rollout: None,
        };
        let served = [
            Served::user("Weather in Paris?"),
            Served { reasoning_content: Some("I should ask the tool.".into()), ..Served::assistant("") }.with_tool_calls(vec![ToolCallMsg { id: "c1".into(), name: "get_weather".into(), arguments: r#"{"city": "Paris"}"#.into() }]),
            Served::tool("18C"),
            Served { reasoning_content: Some("The tool said 18C.".into()), ..Served::assistant("Paris is 18C.") },
        ];
        let opts = TemplateOpts { enable_thinking: true, ..TemplateOpts::default() };
        let samples = conversation.answers_as_asked(&tmpl, true).unwrap().expect("every turn is an assistant turn");
        assert_eq!(samples.len(), 2);
        for (sample, at) in samples.iter().zip([1, 3]) {
            let prompt = qwen_chat::render_for_generation(&served[..at], &[schema.to_string()], opts.clone()).unwrap();
            let full = qwen_chat::render(&served[..=at], &[schema.to_string()], TemplateOpts { add_generation_prompt: false, ..opts.clone() }).unwrap();
            let rendered = sample.rendered.as_ref().expect("a rendered example");
            assert_eq!(rendered.segments[0].text, prompt, "turn {at}");
            assert_eq!(rendered.segments[1].text, full.strip_prefix(prompt.as_str()).unwrap(), "turn {at}");
        }
        assert!(samples[0].rendered.as_ref().unwrap().segments[1].text.contains("I should ask the tool.\n</think>"));
        assert!(samples[1].rendered.as_ref().unwrap().segments[1].text.contains("The tool said 18C.\n</think>\n\nParis is 18C."));
    }

    #[test]
    fn reasoning_content_is_read_from_the_wire_on_an_assistant_turn_only() {
        let line = |role: &str| format!(r#"{{"messages":[{{"role":"{role}","content":"x","reasoning_content":"r","train":false}}]}}"#);
        let dir = std::env::temp_dir().join(format!("brain-reasoning-wire-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("d.jsonl");
        std::fs::write(&path, line("assistant")).unwrap();
        let samples = ChatSample::from_jsonl(&path).unwrap();
        assert_eq!(samples[0].messages[0].reasoning_content.as_deref(), Some("r"));
        std::fs::write(&path, line("user")).unwrap();
        let err = ChatSample::from_jsonl(&path).expect_err("refused").to_string();
        assert!(err.contains("reasoning_content"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn from_jsonl_parses_a_packed_multi_turn_sample() {
        let samples = ChatSample::from_jsonl(std::path::Path::new("testdata/chat_sample_packed.jsonl")).expect("parses");
        assert_eq!(samples.len(), 1);
        let s = &samples[0];
        assert_eq!(s.messages.len(), 5);
        assert_eq!(s.messages[0].role, "system");
        assert!(!s.messages[0].train);
        assert_eq!(s.messages[2].role, "assistant");
        assert!(s.messages[2].train);
        assert_eq!(s.messages[2].tool_calls.len(), 1);
        assert_eq!(s.messages[2].tool_calls[0].name, "get_weather");
        // role: "tool" passes through as-is -- the chat template merges
        // consecutive tool-role turns and wraps them, not this parser.
        assert_eq!(s.messages[3].role, "tool");
        assert_eq!(s.messages[3].content, "18C, sunny");
        assert!(!s.messages[3].train);
        assert!(s.messages[4].train);
    }

    #[test]
    fn from_jsonl_rejects_a_message_with_no_train_field() {
        let dir = std::env::temp_dir().join(format!("brain-chat-jsonl-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("no_train.jsonl");
        std::fs::write(&path, r#"{"messages":[{"role":"user","content":"hi","train":false},{"role":"assistant","content":"hey"}]}"#).unwrap();
        let err = ChatSample::from_jsonl(&path).unwrap_err();
        assert!(err.to_string().contains("train"), "error should mention the missing train field: {err}");
    }

    #[test]
    fn from_jsonl_rejects_empty_messages() {
        let dir = std::env::temp_dir().join(format!("brain-chat-jsonl-empty-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("empty.jsonl");
        std::fs::write(&path, r#"{"messages":[]}"#).unwrap();
        assert!(ChatSample::from_jsonl(&path).is_err());
    }

    /// This is the exact bug class the strict wire schema exists to catch:
    /// `arguments` as a raw nested object (the shape before bench's export
    /// fix) instead of a JSON-encoded string. A permissive `Value`-indexing
    /// parser accepts this silently and only breaks later, when
    /// `rendered_content` double-encodes it into garbled `<tool_call>` text
    /// -- a problem that "only appears when a data field is set to some
    /// particular value" instead of failing at parse time.
    #[test]
    fn from_jsonl_rejects_tool_call_arguments_as_a_raw_object() {
        let dir = std::env::temp_dir().join(format!("brain-chat-jsonl-badargs-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bad_args.jsonl");
        std::fs::write(
            &path,
            r#"{"messages":[{"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"get_weather","arguments":{"location":"Paris"}}}],"train":true}]}"#,
        )
        .unwrap();
        let err = ChatSample::from_jsonl(&path).unwrap_err();
        assert!(
            err.to_string().contains("expected a string"),
            "error should flag the type mismatch (object where a JSON-encoded string was required), got: {err}"
        );
    }

    /// SEMANTIC malformation, not structural: `arguments` type-checks as a
    /// string (satisfying `deny_unknown_fields` + the required-String type),
    /// but the string itself is not valid JSON syntax. A parser that only
    /// checks shape, never content, would pass this straight through as
    /// literal garbled text in a rendered `<tool_call>` block.
    #[test]
    fn from_jsonl_rejects_syntactically_invalid_json_in_tool_call_arguments() {
        let dir = std::env::temp_dir().join(format!("brain-chat-jsonl-badjson-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bad_json.jsonl");
        std::fs::write(
            &path,
            r#"{"messages":[{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{not valid json"}}],"train":true}]}"#,
        )
        .unwrap();
        let err = ChatSample::from_jsonl(&path).unwrap_err();
        assert!(err.to_string().contains("not valid JSON"), "got: {err}");
    }

    /// SEMANTIC malformation: every field individually type-checks (role is
    /// a real role, content is a string, train is a bool), but the
    /// CONVERSATION is nonsense -- a tool response that answers no tool call
    /// anyone ever made. Exactly "tool responses in the right places" from
    /// AGENTS.md's validate-at-the-boundary rule.
    #[test]
    fn from_jsonl_rejects_a_tool_message_with_no_tool_call_id() {
        let dir = std::env::temp_dir().join(format!("brain-chat-jsonl-notoolid-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("no_tool_id.jsonl");
        std::fs::write(&path, r#"{"messages":[{"role":"tool","content":"18C, sunny","train":false}]}"#).unwrap();
        let err = ChatSample::from_jsonl(&path).unwrap_err();
        assert!(err.to_string().contains("tool_call_id"), "got: {err}");
    }

    #[test]
    fn from_jsonl_rejects_a_tool_message_whose_tool_call_id_matches_no_prior_call() {
        let dir = std::env::temp_dir().join(format!("brain-chat-jsonl-orphantoolid-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("orphan_tool_id.jsonl");
        std::fs::write(
            &path,
            r#"{"messages":[{"role":"user","content":"hi","train":false},{"role":"tool","content":"18C, sunny","tool_call_id":"does-not-exist","train":false}]}"#,
        )
        .unwrap();
        let err = ChatSample::from_jsonl(&path).unwrap_err();
        assert!(err.to_string().contains("does not match any tool_calls id"), "got: {err}");
    }

    fn jsonl_error(name: &str, body: &str) -> String {
        let dir = std::env::temp_dir().join(format!("brain-chat-jsonl-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("record.jsonl");
        std::fs::write(&path, body).unwrap();
        ChatSample::from_jsonl(&path).unwrap_err().to_string()
    }

    const CALL_0: &str = r#"{"role":"assistant","content":"","tool_calls":[{"id":"call_0","type":"function","function":{"name":"sh","arguments":"{}"}}],"train":true}"#;
    const RESULT_0: &str = r#"{"role":"tool","content":"out","tool_call_id":"call_0","train":false}"#;

    /// The corruption this rule exists for: a recorded agent run in which every
    /// call is named `call_0`. Pairing results to calls by id then gives each
    /// call every result; the record must be refused, naming the line and id.
    #[test]
    fn from_jsonl_rejects_a_tool_call_id_used_twice_in_a_conversation() {
        let body = format!(r#"{{"messages":[{CALL_0},{RESULT_0},{CALL_0},{RESULT_0}]}}"#);
        let err = jsonl_error("dupcall", &body);
        assert!(err.contains(":1:") && err.contains("call_0") && err.contains("more than once"), "names line and id: {err}");
    }

    #[test]
    fn from_jsonl_rejects_a_tool_call_answered_twice() {
        let body = format!(r#"{{"messages":[{CALL_0},{RESULT_0},{RESULT_0}]}}"#);
        let err = jsonl_error("answeredtwice", &body);
        assert!(err.contains("call_0") && err.contains("already answered"), "got: {err}");
    }

    /// A result placed before the call it names is a future result.
    #[test]
    fn from_jsonl_rejects_a_tool_result_that_precedes_its_call() {
        let body = format!(r#"{{"messages":[{RESULT_0},{CALL_0}]}}"#);
        let err = jsonl_error("future", &body);
        assert!(err.contains("call_0") && err.contains("does not match"), "got: {err}");
    }

    #[test]
    fn a_tool_message_without_an_id_answers_the_next_unanswered_call_in_order() {
        let call = |id: &str| ToolCall { id: Some(id.into()), name: "f".into(), arguments: "{}".into() };
        let sample = |messages| ChatSample { messages, tools: Vec::new(), rendered: None, media: Vec::new(), rollout: None };
        let calls = ChatMessage::assistant_tool_calls("", vec![call("a"), call("b")], true);
        sample(vec![ChatMessage::user("q"), calls.clone(), ChatMessage::tool_result("1"), ChatMessage::tool_result("2")]).validate().expect("in order");
        let err = sample(vec![ChatMessage::user("q"), calls, ChatMessage::tool_result("1"), ChatMessage::tool_result("2"), ChatMessage::tool_result("3")]).validate().unwrap_err();
        assert!(err.contains("no unanswered call"), "got: {err}");
    }

    #[test]
    fn from_jsonl_rejects_a_non_bool_train_value() {
        let dir = std::env::temp_dir().join(format!("brain-chat-jsonl-badtrain-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bad_train.jsonl");
        std::fs::write(&path, r#"{"messages":[{"role":"user","content":"hi","train":"yes"}]}"#).unwrap();
        assert!(ChatSample::from_jsonl(&path).is_err());
    }

    #[test]
    fn from_jsonl_rejects_an_unrecognized_role() {
        let dir = std::env::temp_dir().join(format!("brain-chat-jsonl-badrole-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bad_role.jsonl");
        std::fs::write(&path, r#"{"messages":[{"role":"developer","content":"hi","train":false}]}"#).unwrap();
        assert!(ChatSample::from_jsonl(&path).is_err());
    }

    #[test]
    fn from_jsonl_rejects_a_missing_content_field() {
        let dir = std::env::temp_dir().join(format!("brain-chat-jsonl-nocontent-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("no_content.jsonl");
        std::fs::write(&path, r#"{"messages":[{"role":"user","train":false}]}"#).unwrap();
        assert!(ChatSample::from_jsonl(&path).is_err());
    }

    #[test]
    fn from_jsonl_rejects_an_unexpected_top_level_field() {
        let dir = std::env::temp_dir().join(format!("brain-chat-jsonl-extrafield-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("extra_field.jsonl");
        std::fs::write(
            &path,
            r#"{"messages":[{"role":"user","content":"hi","train":false}],"unexpected_new_field":123}"#,
        )
        .unwrap();
        assert!(ChatSample::from_jsonl(&path).is_err());
    }

    /// Qwen3.8's template iterates a call's arguments (`arguments|items`), so a
    /// record's JSON text must reach it parsed and in its key order; Qwen3's
    /// passes the text through, and still gets it verbatim.
    #[test]
    fn tool_call_arguments_reach_the_template_in_the_shape_it_reads() {
        let call = ChatMessage::assistant_tool_calls("", vec![ToolCall { id: Some("c".into()), name: "f".into(), arguments: r#"{"b": 2, "a": "x"}"#.into() }], true);
        let render = |template: &str| {
            let tmpl = ChatTemplate::compile(template).unwrap();
            let messages = minijinja::Value::from(vec![call.to_template_value(tmpl.reads_argument_objects())]);
            tmpl.render(messages, None, false, &std::collections::BTreeMap::new()).unwrap()
        };
        let iterating = "{%- for m in messages %}{%- for tc in m.tool_calls %}{%- for k, v in tc.function.arguments|items %}{{ k }}={{ v }};{%- endfor %}{%- endfor %}{%- endfor %}";
        assert_eq!(render(iterating), "b=2;a=x;");
        let passing = "{%- for m in messages %}{%- for tc in m.tool_calls %}{{ tc.function.arguments }}{%- endfor %}{%- endfor %}";
        assert_eq!(render(passing), r#"{"b": 2, "a": "x"}"#);
    }

    #[test]
    fn to_template_value_omits_empty_tool_calls_and_tool_call_id() {
        // Fields the template checks with `is defined`/truthiness must be
        // genuinely ABSENT when empty, not present-but-empty -- an empty
        // `tool_calls: []` vs. a missing key can take different branches in
        // a real template (`{%- if message.tool_calls %}`).
        let m = ChatMessage::user("hi");
        let v = m.to_template_value(false);
        assert_eq!(v.get_attr("tool_calls").unwrap().kind(), minijinja::value::ValueKind::Undefined);
        assert_eq!(v.get_attr("tool_call_id").unwrap().kind(), minijinja::value::ValueKind::Undefined);
    }
}
