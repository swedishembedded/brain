// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The conversation an encoder reads: OpenAI-format messages with the fields the reference encoder reads, typed and
//! strict (an unknown field is refused), plus the numeric reasoning effort and the quick-instruction tasks.

use std::fmt;
use std::str::FromStr;

use serde::de::{self, IgnoredAny, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::value::RawValue;

/// Whether the model reasons before it answers: the prompt ends with `<think>` (thinking) or `</think>` (chat).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ThinkingMode {
    #[default]
    Chat,
    Thinking,
}

impl FromStr for ThinkingMode {
    type Err = String;
    fn from_str(s: &str) -> Result<ThinkingMode, String> {
        match s {
            "chat" => Ok(ThinkingMode::Chat),
            "thinking" => Ok(ThinkingMode::Thinking),
            other => Err(format!("invalid thinking mode {other:?}: chat or thinking")),
        }
    }
}

impl<'de> Deserialize<'de> for ThinkingMode {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<ThinkingMode, D::Error> {
        String::deserialize(d)?.parse().map_err(de::Error::custom)
    }
}

/// The reasoning budget V4.1 is told at the start of a thinking conversation: an integer from 1 to 100, written as
/// `Reasoning Effort: {budget} (range 1-100, ...)`. The names `low`, `high` and `max` are 50, 75 and 100; the default
/// is `high`. Values between the trained points are accepted, as the reference allows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReasoningEffort(u8);

impl ReasoningEffort {
    pub const LOW: ReasoningEffort = ReasoningEffort(50);
    pub const HIGH: ReasoningEffort = ReasoningEffort(75);
    pub const MAX: ReasoningEffort = ReasoningEffort(100);
    /// The named levels and the budget each stands for.
    pub const NAMES: [(&'static str, ReasoningEffort); 3] = [("low", Self::LOW), ("high", Self::HIGH), ("max", Self::MAX)];

    /// A budget from 1 to 100.
    pub fn new(budget: i64) -> Result<ReasoningEffort, String> {
        match u8::try_from(budget) {
            Ok(b) if (1..=100).contains(&b) => Ok(ReasoningEffort(b)),
            _ => Err(format!("invalid reasoning effort {budget}: an integer within [1,100] or one of low, high, max")),
        }
    }

    /// A named level (`low`, `high`, `max`).
    pub fn named(name: &str) -> Result<ReasoningEffort, String> {
        Self::NAMES
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, e)| *e)
            .ok_or_else(|| format!("invalid reasoning effort {name:?}: an integer within [1,100] or one of low, high, max"))
    }

    pub fn budget(self) -> u8 {
        self.0
    }
}

impl Default for ReasoningEffort {
    fn default() -> ReasoningEffort {
        ReasoningEffort::HIGH
    }
}

/// A flag's value: a name or the budget's digits.
impl FromStr for ReasoningEffort {
    type Err = String;
    fn from_str(s: &str) -> Result<ReasoningEffort, String> {
        if !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) {
            return s.parse::<i64>().map_err(|e| e.to_string()).and_then(ReasoningEffort::new);
        }
        ReasoningEffort::named(s)
    }
}

impl fmt::Display for ReasoningEffort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// JSON: an integer (not a boolean, not a float) or a name, as the reference accepts.
impl<'de> Deserialize<'de> for ReasoningEffort {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<ReasoningEffort, D::Error> {
        struct V;
        impl Visitor<'_> for V {
            type Value = ReasoningEffort;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an integer within [1,100] or one of \"low\", \"high\", \"max\"")
            }
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<ReasoningEffort, E> {
                ReasoningEffort::new(v).map_err(E::custom)
            }
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<ReasoningEffort, E> {
                ReasoningEffort::new(i64::try_from(v).unwrap_or(i64::MAX)).map_err(E::custom)
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<ReasoningEffort, E> {
                ReasoningEffort::named(v).map_err(E::custom)
            }
        }
        d.deserialize_any(V)
    }
}

/// Who speaks. A `tool` message is folded into the user turn after the call it answers; `latest_reminder` carries
/// context such as the date and locale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    System,
    #[default]
    User,
    Assistant,
    Tool,
    LatestReminder,
}

/// A quick-instruction task: a special token that asks for a short auxiliary output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Task {
    /// After the user turn: `<｜Assistant｜>` + the think token + `<｜action｜>` (search or answer).
    Action,
    Query,
    Authority,
    Domain,
    /// On an assistant message: `<｜title｜>` after its end-of-sentence.
    Title,
    ReadUrl,
}

impl Task {
    pub fn token(self) -> &'static str {
        match self {
            Task::Action => "<｜action｜>",
            Task::Query => "<｜query｜>",
            Task::Authority => "<｜authority｜>",
            Task::Domain => "<｜domain｜>",
            Task::Title => "<｜title｜>",
            Task::ReadUrl => "<｜read_url｜>",
        }
    }
}

/// A message's content: text, or a list of content blocks.
#[derive(Clone, Debug)]
pub enum Content {
    Text(String),
    Blocks(Vec<Block>),
}

/// Read without buffering (an untagged enum buffers, which the raw JSON a block keeps cannot pass through).
impl<'de> Deserialize<'de> for Content {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Content, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Content;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a string or a list of content blocks")
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Content, E> {
                Ok(Content::Text(v.to_string()))
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Content, E> {
                Ok(Content::Text(v))
            }
            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Content, A::Error> {
                let mut blocks = Vec::new();
                while let Some(b) = seq.next_element::<Block>()? {
                    blocks.push(b);
                }
                Ok(Content::Blocks(blocks))
            }
        }
        d.deserialize_any(V)
    }
}

/// An `image_url` block's target: a URL, or `{"url": ..}`.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum ImageUrl {
    Url(String),
    Object(ImageUrlObject),
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageUrlObject {
    #[serde(default)]
    pub url: Option<String>,
    /// OpenAI's resolution hint; the encoding does not read it.
    #[serde(default)]
    pub detail: Option<IgnoredAny>,
}

/// One content block. `kind` is the block's `type`: `text`, `image_url` (OpenAI), `image` (`source`, `url` or `data`,
/// any JSON), `tool_result` (`tool_use_id`, `content`); a user turn writes any other kind as `[Unsupported {kind}]`, as
/// the reference does.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Block {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub image_url: Option<ImageUrl>,
    #[serde(default)]
    pub source: Option<Box<RawValue>>,
    #[serde(default)]
    pub url: Option<Box<RawValue>>,
    #[serde(default)]
    pub data: Option<Box<RawValue>>,
    #[serde(default)]
    pub tool_use_id: Option<String>,
    #[serde(default)]
    pub content: Option<Content>,
}

impl Block {
    pub fn text(text: impl Into<String>) -> Block {
        Block { kind: "text".into(), text: Some(text.into()), ..Block::default() }
    }

    pub fn image_url(url: impl Into<String>) -> Block {
        Block { kind: "image_url".into(), image_url: Some(ImageUrl::Url(url.into())), ..Block::default() }
    }
}

/// A tool namespace: a name, or `{"name", "description"?}` (the description is prepended to the tool's own).
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum Namespace {
    Name(String),
    Described(DescribedNamespace),
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DescribedNamespace {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
}

impl Namespace {
    pub fn name(&self) -> &str {
        match self {
            Namespace::Name(n) => n,
            Namespace::Described(d) => &d.name,
        }
    }
}

/// A tool definition (OpenAI format) on a system message: `function` is the JSON schema object written into the
/// prompt (key order kept), `namespace` qualifies its name.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tool {
    #[serde(rename = "type", default)]
    pub kind: Option<String>,
    pub function: Box<RawValue>,
    #[serde(default)]
    pub namespace: Option<Namespace>,
}

/// A call an assistant made (OpenAI format).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolCall {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(rename = "type", default)]
    pub kind: Option<String>,
    pub function: FunctionCall,
    #[serde(default)]
    pub namespace: Option<Namespace>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FunctionCall {
    /// `name` or `ns::name`.
    pub name: String,
    /// A JSON object, or the JSON text of one (a string, possibly encoded twice); anything else is passed as one
    /// parameter named `arguments`.
    pub arguments: Box<RawValue>,
    #[serde(default)]
    pub namespace: Option<Namespace>,
    #[serde(default)]
    pub id: Option<String>,
}

/// One message. Which fields matter depends on the role; the rest are accepted where the reference accepts them and
/// left unread.
///
/// Deserialize from JSON text ([`Message::list_from_json`], `serde_json::from_str`), not from a
/// `serde_json::Value`: the workspace's `Value` sorts object keys, and tool schemas, call arguments and the response
/// format are written into the prompt in the order the client gave them.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Message {
    pub role: Role,
    /// Text or content blocks; `null` and absent read as empty text.
    #[serde(default)]
    pub content: Option<Content>,
    /// Content blocks given directly (the internal form): a user's take precedence over `content`.
    #[serde(default)]
    pub content_blocks: Option<Vec<Block>>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// The call a tool message answers.
    #[serde(default)]
    pub tool_call_id: Option<String>,
    /// Tool definitions (written on a system message; on any message they keep every turn's reasoning).
    #[serde(default)]
    pub tools: Option<Vec<Tool>>,
    /// A JSON schema the reply must follow (system messages).
    #[serde(default)]
    pub response_format: Option<Box<RawValue>>,
    /// An assistant message without its end-of-sentence token (a prefix to continue).
    #[serde(default)]
    pub wo_eos: bool,
    #[serde(default)]
    pub task: Option<Task>,
    /// A training loss mask some datasets carry beside a message; the encoding does not read it.
    #[serde(default)]
    pub mask: Option<IgnoredAny>,
}

impl Message {
    pub fn new(role: Role, content: impl Into<String>) -> Message {
        Message { role, content: Some(Content::Text(content.into())), ..Message::default() }
    }

    /// A JSON array of messages.
    pub fn list_from_json(json: &str) -> Result<Vec<Message>, String> {
        serde_json::from_str(json).map_err(|e| format!("messages: {e}"))
    }
}
