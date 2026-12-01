// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Messages to prompt text. The prompt strings (the tools preamble, the effort line, the response-format line, the
//! DSML call layout) and the order of the passes are transcribed from the release's `encoding/encoding.py`
//! (DeepSeek-V4.1-Flash-1017 @ 08c8657f, MIT; see `NOTICE.md`).

use std::collections::HashMap;
use std::fmt;

use data::pyjson::{self, Node};

use super::message::{Block, Content, ImageUrl, Message, Namespace, ReasoningEffort, Role, Task, ThinkingMode, Tool, ToolCall};
use super::tokens::{ASSISTANT, BOS, DSML, EOS, IMAGE, LATEST_REMINDER, SYSTEM, THINK_END, THINK_START, USER};

/// Why a conversation could not be encoded, naming the message (its index in the list it came from) where there is
/// one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodeError(pub String);

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EncodeError {}

fn err<T>(msg: impl Into<String>) -> Result<T, EncodeError> {
    Err(EncodeError(msg.into()))
}

/// The encoder's settings; the defaults are the reference's (`drop_thinking` and BOS on, effort `high`). The thinking
/// mode has no default in the reference: [`ThinkingMode::Chat`] here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodeOptions {
    pub mode: ThinkingMode,
    /// Written only in thinking mode, at the start of the conversation.
    pub reasoning_effort: ReasoningEffort,
    /// Drop the reasoning of turns before the latest user turn (ignored when any message declares tools).
    pub drop_thinking: bool,
    /// Start with BOS (only when there is no context).
    pub add_bos: bool,
}

impl Default for EncodeOptions {
    fn default() -> EncodeOptions {
        EncodeOptions { mode: ThinkingMode::Chat, reasoning_effort: ReasoningEffort::HIGH, drop_thinking: true, add_bos: true }
    }
}

impl EncodeOptions {
    pub fn thinking(effort: ReasoningEffort) -> EncodeOptions {
        EncodeOptions { mode: ThinkingMode::Thinking, reasoning_effort: effort, ..EncodeOptions::default() }
    }
}

/// Where an image came from, as the reference records it: `{"type": "image", "url"|"source"|"data": ...}`.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageRecord {
    pub source: Option<Node>,
    pub url: Option<Node>,
    pub data: Option<Node>,
}

impl ImageRecord {
    /// The record as the reference's `media["images"]` entry, in `json.dumps` form.
    pub fn to_json(&self) -> String {
        let mut fields = vec![("type".to_string(), Node::Str("image".into()))];
        for (key, value) in [("source", &self.source), ("url", &self.url), ("data", &self.data)] {
            if let Some(v) = value {
                fields.push((key.to_string(), v.clone()));
            }
        }
        pyjson::to_string(&Node::Obj(fields))
    }
}

/// One image placeholder of a prompt.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageSlot {
    pub record: ImageRecord,
    /// Byte offset of its `<｜deepseek_image｜>` in [`Encoded::prompt`].
    pub at: usize,
    /// Index of the message it came from, in the `messages` passed to [`encode`].
    pub message: usize,
    /// That message's role (a tool result's image comes from a `tool` message, or a user's `tool_result` block).
    pub role: Role,
}

/// An encoded conversation.
#[derive(Clone, Debug, PartialEq)]
pub struct Encoded {
    pub prompt: String,
    /// The images of `messages` (not of the context) in prompt order.
    pub images: Vec<ImageSlot>,
}

#[derive(Clone, Debug)]
struct Image {
    record: ImageRecord,
    message: usize,
    role: Role,
}

#[derive(Clone, Debug)]
enum Part {
    Text(String),
    Image(Box<Image>),
    ToolResult { id: String, content: ToolContent },
    /// A block of a kind the prompt has no form for: written `[Unsupported {kind}]`.
    Other(String),
}

#[derive(Clone, Debug)]
enum ToolContent {
    Text(String),
    Parts(Vec<Part>),
}

/// A message after tool results are folded into user turns.
#[derive(Clone, Debug)]
struct Turn<'m> {
    role: Role,
    /// The message it came from (the first, for a merged turn).
    msg: &'m Message,
    /// A user's blocks; a list body of any other role.
    parts: Option<Vec<Part>>,
    /// A body given as text.
    text: String,
    task: Option<Task>,
    declares_tools: bool,
}

const TOOLS_TEMPLATE_HEAD: &str = "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n";
const TOOLS_TEMPLATE_TAIL: &str = "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
const RESPONSE_FORMAT: &str = "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n";

fn effort_line(effort: ReasoningEffort) -> String {
    format!("Reasoning Effort: {} (range 1-100, the higher the value, the more thorough the reasoning)\n\n", effort.budget())
}

/// Encode `messages` after `context` (earlier turns already in the model's cache: not written, but read for the
/// turn structure and tool-call order).
pub fn encode(messages: &[Message], context: &[Message], opts: &EncodeOptions) -> Result<Encoded, EncodeError> {
    for (side, list) in [("context", context), ("messages", messages)] {
        for (i, m) in list.iter().enumerate() {
            let has_image = |s: &Option<String>| s.as_deref().is_some_and(|s| s.contains(IMAGE));
            if matches!(&m.content, Some(Content::Text(t)) if t.contains(IMAGE)) || has_image(&m.reasoning_content) {
                return err(format!("{side}[{i}]: text contains the image token {IMAGE}; images are image content blocks"));
            }
        }
    }
    let mut turns = merge(context, "context")?;
    let context_len = turns.len();
    turns.extend(merge(messages, "messages")?);
    sort_tool_results(&mut turns);

    let drop = opts.drop_thinking && !turns.iter().any(|t| t.declares_tools);
    let last_user = last_user_index(&turns);
    let mut w = Writer { prompt: String::new(), images: Vec::new() };
    if opts.add_bos && context.is_empty() {
        w.prompt.push_str(BOS);
    }
    for idx in context_len..turns.len() {
        render_turn(&mut w, &turns, idx, last_user, drop, opts).map_err(|e| EncodeError(format!("{}: {}", where_is(&turns[idx], messages, context), e.0)))?;
    }
    let placeholders = w.prompt.matches(IMAGE).count();
    if placeholders != w.images.len() {
        return err(format!("the prompt holds {placeholders} image tokens but {} images: text (a tool schema or result) spells {IMAGE}", w.images.len()));
    }
    Ok(Encoded { prompt: w.prompt, images: w.images })
}

fn where_is(turn: &Turn<'_>, messages: &[Message], context: &[Message]) -> String {
    let find = |list: &[Message]| list.iter().position(|m| std::ptr::eq(m, turn.msg));
    match (find(messages), find(context)) {
        (Some(i), _) => format!("messages[{i}]"),
        (None, Some(i)) => format!("context[{i}]"),
        _ => "a message".to_string(),
    }
}

/// Fold tool messages into user turns and join consecutive user messages (the reference's `merge_tool_messages`).
fn merge<'m>(list: &'m [Message], side: &str) -> Result<Vec<Turn<'m>>, EncodeError> {
    let mut turns: Vec<Turn<'m>> = Vec::new();
    for (i, m) in list.iter().enumerate() {
        let at = |e: EncodeError| EncodeError(format!("{side}[{i}]: {}", e.0));
        let declares_tools = m.tools.as_ref().is_some_and(|t| !t.is_empty());
        match m.role {
            Role::Tool => {
                let content = match (&m.content, &m.content_blocks) {
                    (Some(Content::Text(t)), _) => ToolContent::Text(t.clone()),
                    (_, Some(blocks)) if !blocks.is_empty() => ToolContent::Parts(parts(blocks, i, m.role).map_err(at)?),
                    (Some(Content::Blocks(blocks)), _) => ToolContent::Parts(parts(blocks, i, m.role).map_err(at)?),
                    _ => ToolContent::Text(String::new()),
                };
                let block = Part::ToolResult { id: m.tool_call_id.clone().unwrap_or_default(), content };
                match turns.last_mut() {
                    Some(last) if last.role == Role::User => last.parts.get_or_insert_with(Vec::new).push(block),
                    _ => turns.push(Turn { role: Role::User, msg: m, parts: Some(vec![block]), text: String::new(), task: None, declares_tools: false }),
                }
            }
            Role::User => {
                let blocks = match (&m.content_blocks, &m.content) {
                    (Some(b), _) => parts(b, i, m.role).map_err(at)?,
                    (None, Some(Content::Blocks(b))) => parts(b, i, m.role).map_err(at)?,
                    (None, Some(Content::Text(t))) => vec![Part::Text(t.clone())],
                    (None, None) => vec![Part::Text(String::new())],
                };
                match turns.last_mut() {
                    Some(last) if last.role == Role::User && last.task.is_none() => last.parts.get_or_insert_with(Vec::new).extend(blocks),
                    _ => {
                        let text = match &m.content {
                            Some(Content::Text(t)) => t.clone(),
                            _ => String::new(),
                        };
                        turns.push(Turn { role: Role::User, msg: m, parts: Some(blocks), text, task: m.task, declares_tools });
                    }
                }
            }
            role => {
                if m.content_blocks.is_some() {
                    return Err(at(EncodeError("content_blocks is read on user and tool messages only".into())));
                }
                let (parts, text) = match &m.content {
                    Some(Content::Text(t)) => (None, t.clone()),
                    Some(Content::Blocks(b)) => {
                        let p = parts(b, i, role).map_err(at)?;
                        if p.iter().any(|p| !matches!(p, Part::Text(_) | Part::Image(_))) {
                            return Err(at(EncodeError(format!("a {role:?} message's content blocks are text and images only"))));
                        }
                        (Some(p), String::new())
                    }
                    None => (None, String::new()),
                };
                turns.push(Turn { role, msg: m, parts, text, task: m.task, declares_tools });
            }
        }
    }
    Ok(turns)
}

/// Content blocks as prompt parts: images become placeholders (their source checked), text may not spell one.
fn parts(blocks: &[Block], message: usize, role: Role) -> Result<Vec<Part>, EncodeError> {
    blocks.iter().map(|b| part(b, message, role, true)).collect()
}

fn part(b: &Block, message: usize, role: Role, top: bool) -> Result<Part, EncodeError> {
    match b.kind.as_str() {
        "text" => {
            let text = b.text.clone().unwrap_or_default();
            if text.contains(IMAGE) {
                return err(format!("a text block contains the image token {IMAGE}; images are image content blocks"));
            }
            Ok(Part::Text(text))
        }
        "image" | "image_url" => Ok(Part::Image(Box::new(Image { record: image_record(b)?, message, role }))),
        "tool_result" if top => {
            let content = match &b.content {
                Some(Content::Text(t)) => ToolContent::Text(t.clone()),
                Some(Content::Blocks(inner)) => ToolContent::Parts(inner.iter().map(|x| part(x, message, role, false)).collect::<Result<_, _>>()?),
                None => ToolContent::Text(String::new()),
            };
            Ok(Part::ToolResult { id: b.tool_use_id.clone().unwrap_or_default(), content })
        }
        other => Ok(Part::Other(other.to_string())),
    }
}

fn image_record(b: &Block) -> Result<ImageRecord, EncodeError> {
    let mut record = ImageRecord { source: None, url: None, data: None };
    if b.kind == "image_url" {
        let url = match &b.image_url {
            Some(ImageUrl::Url(u)) => u.clone(),
            Some(ImageUrl::Object(o)) => o.url.clone().unwrap_or_default(),
            None => String::new(),
        };
        record.url = Some(Node::Str(url));
    } else {
        let read = |raw: &Option<Box<serde_json::value::RawValue>>| raw.as_ref().map(|r| pyjson::parse_python(r.get()).map_err(EncodeError)).transpose();
        record.source = read(&b.source)?;
        record.url = read(&b.url)?;
        record.data = read(&b.data)?;
    }
    if ![&record.source, &record.url, &record.data].iter().any(|v| v.as_ref().is_some_and(Node::is_truthy)) {
        return err("an image block has no source, url or data");
    }
    Ok(record)
}

/// Order the tool results of each user turn as the latest assistant turn with calls ordered its calls (by call id;
/// an unknown id sorts as the first call, stably).
fn sort_tool_results(turns: &mut [Turn<'_>]) {
    let mut order: HashMap<String, usize> = HashMap::new();
    for turn in turns.iter_mut() {
        match turn.role {
            Role::Assistant => {
                if let Some(calls) = turn.msg.tool_calls.as_ref().filter(|c| !c.is_empty()) {
                    order.clear();
                    for (i, c) in calls.iter().enumerate() {
                        let id = c.id.as_deref().filter(|s| !s.is_empty()).or(c.function.id.as_deref()).unwrap_or("");
                        if !id.is_empty() {
                            order.insert(id.to_string(), i);
                        }
                    }
                }
            }
            Role::User if !order.is_empty() => {
                let Some(parts) = turn.parts.as_mut() else { continue };
                let rank = |p: &Part| match p {
                    Part::ToolResult { id, .. } => order.get(id).copied().unwrap_or(0),
                    _ => 0,
                };
                let mut results: Vec<Part> = parts.iter().filter(|p| matches!(p, Part::ToolResult { .. })).cloned().collect();
                if results.len() < 2 {
                    continue;
                }
                results.sort_by_key(rank);
                let mut sorted = results.into_iter();
                for p in parts.iter_mut().filter(|p| matches!(p, Part::ToolResult { .. })) {
                    *p = sorted.next().expect("as many sorted results as results");
                }
            }
            _ => {}
        }
    }
}

/// The latest turn that asks for a reply: a user turn with text or an image (not only tool results), or a system
/// message after the first. `-1` when there is none.
fn last_user_index(turns: &[Turn<'_>]) -> isize {
    for (idx, t) in turns.iter().enumerate().rev() {
        if t.role == Role::User || (t.role == Role::System && idx > 0) {
            if let Some(parts) = &t.parts {
                if !parts.is_empty() && !parts.iter().any(|p| matches!(p, Part::Text(_) | Part::Image(_))) {
                    continue;
                }
            }
            return idx as isize;
        }
    }
    -1
}

struct Writer {
    prompt: String,
    images: Vec<ImageSlot>,
}

impl Writer {
    fn image(&mut self, image: &Image) {
        self.images.push(ImageSlot { record: image.record.clone(), at: self.prompt.len(), message: image.message, role: image.role });
        self.prompt.push_str(IMAGE);
    }

    /// Parts joined by blank lines.
    fn parts(&mut self, parts: &[Part]) {
        for (i, p) in parts.iter().enumerate() {
            if i > 0 {
                self.prompt.push_str("\n\n");
            }
            match p {
                Part::Text(t) => self.prompt.push_str(t),
                Part::Image(image) => self.image(image),
                Part::ToolResult { content, .. } => {
                    self.prompt.push_str("<tool_result>");
                    match content {
                        ToolContent::Text(t) => self.prompt.push_str(t),
                        ToolContent::Parts(inner) => {
                            for (j, q) in inner.iter().enumerate() {
                                if j > 0 {
                                    self.prompt.push_str("\n\n");
                                }
                                match q {
                                    Part::Text(t) => self.prompt.push_str(t),
                                    Part::Image(image) => self.image(image),
                                    Part::ToolResult { .. } => self.prompt.push_str("[Unsupported tool_result]"),
                                    Part::Other(kind) => self.prompt.push_str(&format!("[Unsupported {kind}]")),
                                }
                            }
                        }
                    }
                    self.prompt.push_str("</tool_result>");
                }
                Part::Other(kind) => self.prompt.push_str(&format!("[Unsupported {kind}]")),
            }
        }
    }

    /// A non-user body: its text, or its blocks joined.
    fn body(&mut self, turn: &Turn<'_>) {
        match &turn.parts {
            Some(parts) => self.parts(parts),
            None => self.prompt.push_str(&turn.text),
        }
    }
}

fn render_turn(w: &mut Writer, turns: &[Turn<'_>], idx: usize, last_user: isize, drop: bool, opts: &EncodeOptions) -> Result<(), EncodeError> {
    let turn = &turns[idx];
    let m = turn.msg;
    let thinking = opts.mode == ThinkingMode::Thinking;
    let effort = if idx == 0 && thinking { effort_line(opts.reasoning_effort) } else { String::new() };
    if idx == 0 && (!effort.is_empty() || turn.role == Role::System) {
        w.prompt.push_str(SYSTEM);
    }
    w.prompt.push_str(&effort);

    match turn.role {
        Role::System => {
            if idx > 0 {
                w.prompt.push_str(SYSTEM);
            }
            w.body(turn);
            if let Some(tools) = m.tools.as_ref().filter(|t| !t.is_empty()) {
                w.prompt.push_str("\n\n");
                w.prompt.push_str(&render_tools(tools)?);
            }
            if let Some(raw) = &m.response_format {
                let schema = pyjson::parse_python(raw.get()).map_err(|e| EncodeError(format!("response_format: {e}")))?;
                if schema.is_truthy() {
                    w.prompt.push_str("\n\n");
                    w.prompt.push_str(RESPONSE_FORMAT);
                    w.prompt.push_str(&pyjson::to_string(&schema));
                }
            }
        }
        Role::User => {
            w.prompt.push_str(USER);
            match &turn.parts {
                Some(parts) if !parts.is_empty() => w.parts(parts),
                _ => w.prompt.push_str(&turn.text),
            }
        }
        Role::LatestReminder => {
            w.prompt.push_str(LATEST_REMINDER);
            w.body(turn);
        }
        Role::Assistant => {
            let prev_has_task = idx > 0 && turns[idx - 1].task.is_some();
            if thinking && !prev_has_task && (!drop || idx as isize > last_user) {
                w.prompt.push_str(m.reasoning_content.as_deref().unwrap_or(""));
                w.prompt.push_str(THINK_END);
            }
            w.body(turn);
            if let Some(calls) = m.tool_calls.as_ref().filter(|c| !c.is_empty()) {
                let invokes = calls.iter().map(render_call).collect::<Result<Vec<_>, _>>()?;
                w.prompt.push_str(&format!("\n\n<{DSML} calls>\n{}\n</{DSML} calls>", invokes.join("\n")));
            }
            if !m.wo_eos {
                w.prompt.push_str(EOS);
            }
        }
        Role::Tool => unreachable!("tool messages are folded into user turns"),
    }

    if idx + 1 < turns.len() && !matches!(turns[idx + 1].role, Role::Assistant | Role::LatestReminder) {
        return Ok(());
    }
    if let Some(task) = turn.task {
        if task == Task::Action {
            w.prompt.push_str(ASSISTANT);
            w.prompt.push_str(if thinking { THINK_START } else { THINK_END });
        }
        w.prompt.push_str(task.token());
    } else if turn.role == Role::User || (turn.role == Role::System && idx > 0) {
        w.prompt.push_str(ASSISTANT);
        let open = thinking && (!drop || idx as isize >= last_user);
        w.prompt.push_str(if open { THINK_START } else { THINK_END });
    }
    Ok(())
}

/// `name` qualified by `namespace` (`ns::name`), the reference's `_split_tool_name`: a qualified name must agree with
/// an explicit namespace, and `::` separates exactly one namespace from the name.
fn split_name(name: &str, namespace: Option<&str>) -> Result<(Option<String>, String), EncodeError> {
    let (namespace, name) = match name.split_once("::") {
        Some((prefix, bare)) => {
            if namespace.is_some_and(|n| n != prefix) {
                return err(format!("Conflicting tool namespaces: {} != {prefix}", namespace.unwrap_or_default()));
            }
            (Some(prefix.to_string()), bare.to_string())
        }
        None => (namespace.map(str::to_string), name.to_string()),
    };
    if name.contains("::") {
        return err(format!("Tool name must not contain '::': {name}"));
    }
    if namespace.as_deref().is_some_and(|n| n.contains("::")) {
        return err(format!("Tool namespace must not contain '::': {}", namespace.unwrap_or_default()));
    }
    Ok((namespace, name))
}

fn qualified(namespace: Option<String>, name: String) -> String {
    match namespace {
        Some(ns) => format!("{ns}::{name}"),
        None => name,
    }
}

/// A namespace inside a function object.
fn namespace_of(node: Option<&Node>) -> Result<Option<Namespace>, EncodeError> {
    match node {
        None | Some(Node::Null) => Ok(None),
        Some(Node::Str(s)) => Ok(Some(Namespace::Name(s.clone()))),
        Some(Node::Obj(fields)) => {
            let mut name = None;
            let mut description = None;
            for (k, v) in fields {
                match (k.as_str(), v) {
                    ("name", Node::Str(s)) => name = Some(s.clone()),
                    ("description", Node::Str(s)) => description = Some(s.clone()),
                    ("description", Node::Null) => {}
                    (k, _) => return err(format!("namespace: unexpected field {k:?} (name, description)")),
                }
            }
            let name = name.ok_or_else(|| EncodeError("namespace: no name".into()))?;
            Ok(Some(Namespace::Described(super::message::DescribedNamespace { name, description })))
        }
        Some(_) => err("namespace: a string or {name, description}"),
    }
}

/// The tools preamble: one schema per line, each the function object with its name qualified and its namespace's
/// description prepended to its own.
fn render_tools(tools: &[Tool]) -> Result<String, EncodeError> {
    let mut schemas = Vec::with_capacity(tools.len());
    for (i, tool) in tools.iter().enumerate() {
        let at = |e: String| EncodeError(format!("tools[{i}]: {e}"));
        let mut function = pyjson::parse_python(tool.function.get()).map_err(at)?;
        if !matches!(function, Node::Obj(_)) {
            return Err(at("function is not an object".into()));
        }
        let namespace = match &tool.namespace {
            Some(ns) => Some(ns.clone()),
            None => namespace_of(function.get("namespace")).map_err(|e| at(e.0))?,
        };
        let name = function.get("name").and_then(Node::as_str).ok_or_else(|| at("function has no name".into()))?;
        let (ns, bare) = split_name(name, namespace.as_ref().map(Namespace::name)).map_err(|e| at(e.0))?;
        function.set("name", Node::Str(qualified(ns, bare)));
        function.remove("namespace");
        if let Some(Namespace::Described(d)) = &namespace {
            if let Some(desc) = d.description.as_deref().filter(|d| !d.is_empty()) {
                let own = match function.get("description") {
                    None | Some(Node::Null) => "",
                    Some(Node::Str(s)) => s.as_str(),
                    Some(_) => return Err(at("function description is not a string".into())),
                };
                function.set("description", Node::Str(format!("{desc}\n{own}")));
            }
        }
        schemas.push(pyjson::to_string(&function));
    }
    Ok(format!("{TOOLS_TEMPLATE_HEAD}{}{TOOLS_TEMPLATE_TAIL}", schemas.join("\n")))
}

/// One `<｜DSML｜ invoke>` of an assistant turn.
fn render_call(call: &ToolCall) -> Result<String, EncodeError> {
    let f = &call.function;
    let truthy = |ns: &Option<Namespace>| match ns {
        Some(Namespace::Name(s)) => !s.is_empty(),
        Some(Namespace::Described(_)) => true,
        None => false,
    };
    let namespace = if truthy(&call.namespace) { &call.namespace } else { &f.namespace };
    // A described namespace on a call agrees with no qualified name (the reference compares the object to the prefix).
    if matches!(namespace, Some(Namespace::Described(_))) && f.name.contains("::") {
        return err(format!("Conflicting tool namespaces: {:?} != {}", namespace.as_ref().map(Namespace::name), f.name.split("::").next().unwrap_or("")));
    }
    let (ns, bare) = split_name(&f.name, namespace.as_ref().map(Namespace::name))?;
    let name = qualified(ns, bare);

    let original = pyjson::parse_python(f.arguments.get()).map_err(|e| EncodeError(format!("arguments: {e}")))?;
    let mut arguments = original.clone();
    for _ in 0..2 {
        let Node::Str(text) = &arguments else { break };
        match pyjson::parse_python(text) {
            Ok(parsed) => arguments = parsed,
            Err(_) => break,
        }
    }
    let fields = match arguments {
        Node::Obj(fields) => fields,
        _ => vec![("arguments".to_string(), original)],
    };
    let params: Vec<String> = fields
        .iter()
        .map(|(k, v)| {
            let (is_string, value) = match v {
                Node::Str(s) => (true, s.clone()),
                other => (false, pyjson::to_string(other)),
            };
            format!("<{DSML} parameter name=\"{k}\" string=\"{is_string}\">{value}</{DSML} parameter>")
        })
        .collect();
    Ok(format!("<{DSML} invoke name=\"{name}\">\n{}\n</{DSML} invoke>", params.join("\n")))
}
